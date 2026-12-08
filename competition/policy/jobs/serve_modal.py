"""Serve a base model or checkpoint with Halo's vLLM image on Modal and sample the policy tasks against it: training
rollouts (8 samples at temperature 1) or a greedy eval with its report. From the root of the checkout:

    modal run competition/policy/jobs/serve_modal.py --model-path google/medgemma-2-E4B-it --family gemma4 --prompts competition/policy/data/prompts_train.jsonl --mode rollouts --tag medgemma-base
    modal run competition/policy/jobs/serve_modal.py --model-path unsloth/gpt-oss-20b-BF16 --family gptoss --prompts competition/policy/data/prompts_heldout.jsonl --mode eval --tag gptoss-base

Outputs land on the halo-runs Volume under policy/<tag>/; the server flags follow Halo's compose files per family."""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_ROOT = "/mnt/halo"
PORT = 8000
SERVED_NAME = "policy"
FAMILY_FLAGS = {
    "gptoss": [
        "--moe-backend", "triton",
        "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser", "gpt_oss_text",
        "--chat-template", "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
    ],
    "gemma4": [
        "--tool-call-parser", "gemma4",
        "--reasoning-parser", "gemma4",
        "--chat-template", "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    ],
}  # fmt: skip
MESSAGE_SHAPE = {"gptoss": "gptoss", "gemma4": "gemma4"}

app = modal.App("policy-serve")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "W2C_API_BASE_URL": f"http://localhost:{PORT}/v1",
            "W2C_API_KEY_ENV": "VLLM_API_KEY",
            "VLLM_API_KEY": "none",
        }
    )
    .add_local_dir(REPO_ROOT / "jinja-templates", remote_path="/jinja-templates")
    .add_local_dir(
        REPO_ROOT / "competition/policy", remote_path="/work/policy", ignore=["data", "jobs", "__pycache__", "*.log"]
    )
    .add_local_file(
        REPO_ROOT / "competition/when2call/generate_rollouts.py", remote_path="/work/when2call/generate_rollouts.py"
    )
    .add_local_file(REPO_ROOT / "competition/when2call/settings.py", remote_path="/work/when2call/settings.py")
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


# Built on both sides so the function's dependency list matches; the container has no .env and reads an empty value.
secrets = [modal.Secret.from_dict({"HF_TOKEN": _load_env_file().get("HF_TOKEN", "")})]


def _wait_for_server(server: subprocess.Popen, timeout_s: int = 1800) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {server.returncode} before it was healthy")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:  # noqa: BLE001 - the port refuses connections until the model has loaded
            time.sleep(10)
    raise TimeoutError("vllm serve did not become healthy in time")


def run(
    model_path: str,
    family: str,
    prompts: bytes,
    mode: str,
    tag: str,
    max_model_len: int,
    n: int,
    max_tokens: int,
    limit: int,
) -> dict:
    out_dir = Path(VOLUME_ROOT, "policy", tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = Path("/work/prompts.jsonl")
    prompts_path.write_bytes(prompts)
    server = subprocess.Popen(
        [
            "vllm", "serve", model_path,
            "--served-model-name", SERVED_NAME,
            "--port", str(PORT),
            "--dtype", "auto",
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", "0.85",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            *FAMILY_FLAGS[family],
        ]
    )  # fmt: skip
    try:
        _wait_for_server(server)
        rollouts = out_dir / ("rollouts.jsonl" if mode == "rollouts" else "eval_rollouts.jsonl")
        sampling = (
            ["--n", str(n), "--temperature", "1.0"]
            if mode == "rollouts"
            else ["--n", "1", "--temperature", "0", "--min_samples", "1"]
        )
        subprocess.run(
            [
                "python3", "/work/when2call/generate_rollouts.py",
                "--prompts", str(prompts_path),
                "--output", str(rollouts),
                "--model", SERVED_NAME,
                "--max_tokens", str(max_tokens),
                "--message_shape", MESSAGE_SHAPE[family],
                "--concurrency", "48",
                "--limit", str(limit),
                *sampling,
            ],
            check=True,
            cwd="/work/when2call",
        )  # fmt: skip
        result = {"rollouts": str(rollouts)}
        if mode == "eval":
            report = out_dir / "report.json"
            subprocess.run(
                [
                    "python3",
                    "/work/policy/report_policy.py",
                    "--rollouts",
                    str(rollouts),
                    "--output",
                    str(report),
                    "--tag",
                    tag,
                ],
                check=True,
                cwd="/work/policy",
            )
            result["metrics"] = json.loads(report.read_text())["metrics"]
        volume.commit()
        return result
    finally:
        server.terminate()


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=4 * 3600)
def run_h100(
    model_path: str,
    family: str,
    prompts: bytes,
    mode: str,
    tag: str,
    max_model_len: int,
    n: int,
    max_tokens: int,
    limit: int,
) -> dict:
    return run(model_path, family, prompts, mode, tag, max_model_len, n, max_tokens, limit)


@app.local_entrypoint()
def main(
    model_path: str,
    family: str,
    prompts: str,
    mode: str = "rollouts",
    tag: str = "run",
    max_model_len: int = 16384,
    n: int = 8,
    max_tokens: int = 6000,
    limit: int = 0,
) -> None:
    if mode not in ("rollouts", "eval"):
        raise SystemExit("mode is rollouts or eval")
    result = run_h100.remote(
        model_path, family, Path(prompts).read_bytes(), mode, tag, max_model_len, n, max_tokens, limit
    )
    print(json.dumps(result))  # noqa: T201
