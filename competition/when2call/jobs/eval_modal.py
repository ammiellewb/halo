"""Score a gpt-oss-20b checkpoint on Modal: serve it with Halo's vLLM image, then run the project's eval suites
against the server, once per seed. From the root of the checkout:

    modal run competition/when2call/jobs/eval_modal.py --model-path unsloth/gpt-oss-20b-BF16 --tag base
    modal run competition/when2call/jobs/eval_modal.py --model-path /mnt/halo/checkpoints/when2call/<run>/checkpoint-<n> --tag tuned
    modal run competition/when2call/jobs/eval_modal.py --model-path ... --tag base --suites intake,general   # a subset

The suites: `when2call` (the 3,652-item test set), `intake` (the project's generated intake test items) and `general`
(a GSM8K slice). The server takes the flags Halo's compose file gives a gpt-oss server (the text tool parser and the
reasoning parser from the image, the harmony chat template), so base and tuned are scored on one serving setup.
Reports land on the halo-runs Volume under evals/. The judge calls go to OpenRouter with the key from the repo-root
.env."""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
PROJECT = Path("competition/when2call")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_ROOT = "/mnt/halo"
PORT = 8000
SERVED_NAME = "policy"
SUITES = ("when2call", "intake", "general")

app = modal.App("w2c-eval-gptoss-20b")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    # The 1.3.0 server image has no bare `python`, which Modal's builder probes, and Modal's own startup needs its client
    # in the image, since the image's PYTHONPATH loads Halo's sitecustomize first.
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'pyarrow>=17,<22'",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "W2C_API_BASE_URL": "https://openrouter.ai/api/v1",
            "W2C_API_KEY_ENV": "OPENROUTER_API_KEY",
        }
    )
    .add_local_dir(REPO_ROOT / "jinja-templates", remote_path="/jinja-templates")
    .add_local_dir(
        REPO_ROOT / PROJECT, remote_path="/eval", ignore=["data", "jobs", "results", "__pycache__", "*.log"]
    )
    .add_local_file(REPO_ROOT / PROJECT / "data/intake_test_items.jsonl", remote_path="/eval/intake_test_items.jsonl")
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
secrets = [modal.Secret.from_dict({"OPENROUTER_API_KEY": _load_env_file().get("OPENROUTER_API_KEY", "")})]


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


def _run_eval(script: str, seed: int, limit: int, output: Path, extra: tuple[str, ...] = ()) -> dict:
    subprocess.run(
        [
            "python3", f"/eval/{script}",
            *extra,
            "--base_url", f"http://localhost:{PORT}/v1",
            "--api_key_env", "VLLM_API_KEY",
            "--model", SERVED_NAME,
            "--seed", str(seed),
            "--limit", str(limit),
            "--concurrency", "32",
            "--output", str(output),
        ],
        check=True,
        cwd="/eval",
    )  # fmt: skip
    return json.loads(output.read_text())["metrics"]


def evaluate(
    model_path: str, tag: str, seeds: list[int], limit: int, max_model_len: int, general_limit: int, suites: list[str]
) -> list[dict]:
    unknown = set(suites) - set(SUITES)
    if unknown:
        raise ValueError(f"unknown suites {sorted(unknown)}; choose from {SUITES}")
    Path(VOLUME_ROOT, "evals").mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(
        [
            "vllm", "serve", model_path,
            "--served-model-name", SERVED_NAME,
            "--port", str(PORT),
            "--dtype", "auto",
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", "0.85",
            "--moe-backend", "triton",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
            "--tool-call-parser", "gpt_oss_text",
            "--chat-template", "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser", "openai_gptoss",
        ]
    )  # fmt: skip
    try:
        _wait_for_server(server)
        reports = []
        for seed in seeds:
            report = {}
            if "when2call" in suites:
                report["when2call"] = _run_eval(
                    "eval_when2call.py", seed, limit, Path(VOLUME_ROOT, "evals", f"{tag}-seed{seed}.json")
                )
            if "intake" in suites:
                report["intake"] = _run_eval(
                    "eval_when2call.py",
                    seed,
                    0,
                    Path(VOLUME_ROOT, "evals", f"{tag}-intake-seed{seed}.json"),
                    ("--items", "/eval/intake_test_items.jsonl"),
                )
            if "general" in suites:
                report["general"] = _run_eval(
                    "eval_general.py",
                    seed,
                    general_limit,
                    Path(VOLUME_ROOT, "evals", f"{tag}-general-seed{seed}.json"),
                )
            reports.append(report)
            volume.commit()
        return reports
    finally:
        server.terminate()


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=3 * 3600)
def evaluate_h100(
    model_path: str, tag: str, seeds: list[int], limit: int, max_model_len: int, general_limit: int, suites: list[str]
) -> list[dict]:
    return evaluate(model_path, tag, seeds, limit, max_model_len, general_limit, suites)


@app.function(image=image, gpu="H200", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=3 * 3600)
def evaluate_h200(
    model_path: str, tag: str, seeds: list[int], limit: int, max_model_len: int, general_limit: int, suites: list[str]
) -> list[dict]:
    return evaluate(model_path, tag, seeds, limit, max_model_len, general_limit, suites)


@app.local_entrypoint()
def main(
    model_path: str,
    tag: str,
    seeds: str = "0",
    limit: int = 0,
    max_model_len: int = 16384,
    gpu: str = "H100",
    general_limit: int = 300,
    suites: str = "when2call,intake,general",
) -> None:
    runner = {"H100": evaluate_h100, "H200": evaluate_h200}[gpu]
    reports = runner.remote(
        model_path,
        tag,
        [int(seed) for seed in seeds.split(",")],
        limit,
        max_model_len,
        general_limit,
        suites.split(","),
    )
    for seed, report in zip(seeds.split(","), reports, strict=True):
        for suite, metrics in report.items():
            print(f"seed {seed} {suite}: " + json.dumps({k: v for k, v in metrics.items() if k != "confusion"}))  # noqa: T201
