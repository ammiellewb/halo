"""The live demo on Modal: the MedGemma 2 E4B policy-compilation checkpoint as an OpenAI-compatible endpoint (Halo's
vLLM image with the Gemma 4 tool-call and reasoning parsers, one L40S, scaling to zero when idle) and the Gradio front
end in competition/policy/demo on a CPU container beside it. The bearer key is POLICY_DEMO_API_KEY and the endpoint's
base URL POLICY_DEMO_BASE_URL, both from the repo-root .env. Deploy through jobs/publish_demo.sh, which builds the
policy file first; the demo's public URL is the one the deploy prints for `ui`."""

import os
import subprocess
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_ROOT = "/mnt/halo"
MODEL_PATH = f"{VOLUME_ROOT}/checkpoints/when2call/policy-medgemma-dpo5/merged"
PORT = 8000
SERVED_NAME = "policy"
IDLE_SECONDS = 900
UI_IDLE_SECONDS = 300
UI_DIR = "/app/demo"
UI_FILES = ("demo/app.py", "demo/policies.json", "spec.py", "tasks.py", "score.py")
GEMMA4_FLAGS = [
    "--tool-call-parser", "gemma4",
    "--reasoning-parser", "gemma4",
    "--chat-template", "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
]  # fmt: skip

app = modal.App("policy-demo")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{VOLUME_ROOT}/hf"})
    .add_local_dir(REPO_ROOT / "jinja-templates/gemma4", remote_path="/jinja-templates/gemma4")
)
ui_image = modal.Image.debian_slim(python_version="3.12").pip_install("gradio==5.49.1", "openai==1.109.1")
for _name in UI_FILES:
    ui_image = ui_image.add_local_file(
        REPO_ROOT / "competition/policy" / _name, remote_path=f"{UI_DIR}/{Path(_name).name}"
    )


def _load_env_file() -> dict[str, str]:
    values = {}
    path = REPO_ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


# Built on both sides so the functions' dependency lists match; the container has no .env and reads empty values.
_env = _load_env_file()
secrets = [modal.Secret.from_dict({"POLICY_DEMO_API_KEY": _env.get("POLICY_DEMO_API_KEY", "")})]
ui_secrets = [modal.Secret.from_dict({k: _env.get(k, "") for k in ("POLICY_DEMO_API_KEY", "POLICY_DEMO_BASE_URL")})]


@app.cls(
    image=image,
    gpu="L40S",
    volumes={VOLUME_ROOT: volume},
    secrets=secrets,
    scaledown_window=IDLE_SECONDS,
    timeout=3600,
)
@modal.concurrent(max_inputs=32)
class PolicyServer:
    @modal.web_server(PORT, startup_timeout=1500)
    def serve(self) -> None:
        subprocess.Popen(
            [
                "vllm", "serve", MODEL_PATH,
                "--served-model-name", SERVED_NAME,
                "--host", "0.0.0.0",
                "--port", str(PORT),
                "--dtype", "auto",
                "--max-model-len", "16384",
                "--gpu-memory-utilization", "0.9",
                "--enable-prefix-caching",
                "--enable-auto-tool-choice",
                "--api-key", os.environ["POLICY_DEMO_API_KEY"],
                *GEMMA4_FLAGS,
            ]
        )  # fmt: skip


@app.function(image=ui_image, secrets=ui_secrets, scaledown_window=UI_IDLE_SECONDS, timeout=1800)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def ui():
    sys.path.insert(0, UI_DIR)
    import app as demo_app  # noqa: PLC0415 - the demo module, present in the UI image only
    import gradio as gr  # noqa: PLC0415 - present in the UI image only
    from fastapi import FastAPI  # noqa: PLC0415 - present in the UI image only

    return gr.mount_gradio_app(FastAPI(), demo_app.demo.queue(default_concurrency_limit=4), path="/")
