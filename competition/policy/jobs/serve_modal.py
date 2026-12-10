"""Serve a base model or checkpoint with Halo's vLLM image on Modal and sample the policy tasks against it: training
rollouts (8 samples at temperature 1), an eval with its report (greedy unless --eval-temperature is set), or both in one
server session. From the root of the checkout:

    modal run competition/policy/jobs/serve_modal.py --model-path google/medgemma-2-E4B-it --family gemma4 --prompts competition/policy/data/prompts_train.jsonl --mode rollouts --tag medgemma-base
    modal run competition/policy/jobs/serve_modal.py --model-path unsloth/gpt-oss-20b-BF16 --family gptoss --prompts competition/policy/data/prompts_heldout.jsonl --mode eval --tag gptoss-base

Outputs land on the halo-runs Volume under policy/<tag>/; the server flags follow Halo's compose files per family."""

import json
import os
import shutil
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


def _sample(prompts_path: Path, output: Path, family: str, max_tokens: int, limit: int, sampling: list[str]) -> None:
    subprocess.run(
        [
            "python3", "/work/when2call/generate_rollouts.py",
            "--prompts", str(prompts_path),
            "--output", str(output),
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
    eval_prompts: bytes | None,
    eval_temperature: float,
    eval_repeats: int,
) -> dict:
    # Written on local disk and copied to the Volume once complete: a reader can see a Volume file mid-write.
    out_dir = Path(VOLUME_ROOT, "policy", tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/work/out")
    work_dir.mkdir(parents=True, exist_ok=True)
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
        result = {}
        if mode == "extract":
            # The policies file is read under the source name "fresh"; the served model is the extractor.
            policies = Path("/work/policy/data/policies_fresh.jsonl")
            policies.parent.mkdir(parents=True, exist_ok=True)
            policies.write_bytes(prompts)
            subprocess.run(
                ["python3", "/work/policy/extract_specs.py", "--source", "fresh"],
                check=True,
                cwd="/work/policy",
                env={**os.environ, "POL_API_BASE_URL": f"http://localhost:{PORT}/v1", "POL_API_KEY_ENV": "VLLM_API_KEY", "POL_EXTRACTOR_MODEL": SERVED_NAME},
            )  # fmt: skip
            for name in ("specs_fresh.jsonl", "specs_fresh_rejected.jsonl"):
                source = policies.parent / name
                if source.exists():
                    shutil.copy(source, out_dir / name)
                    result[name] = str(out_dir / name)
            volume.commit()
            return result
        if mode in ("rollouts", "both"):
            rollouts = work_dir / "rollouts.jsonl"
            _sample(prompts_path, rollouts, family, max_tokens, limit, ["--n", str(n), "--temperature", "1.0"])
            shutil.copy(rollouts, out_dir / rollouts.name)
            result["rollouts"] = str(out_dir / rollouts.name)
            volume.commit()
        if mode in ("eval", "both"):
            eval_path = Path("/work/eval_prompts.jsonl")
            eval_path.write_bytes(eval_prompts or prompts)
            result["metrics"] = []
            for repeat in range(eval_repeats):
                suffix = "" if eval_repeats == 1 else f"_{repeat}"
                rollouts = work_dir / f"eval_rollouts{suffix}.jsonl"
                _sample(
                    eval_path,
                    rollouts,
                    family,
                    max_tokens,
                    limit,
                    ["--n", "1", "--temperature", str(eval_temperature), "--min_samples", "1"],
                )
                report = work_dir / f"report{suffix}.json"
                subprocess.run(
                    ["python3", "/work/policy/report_policy.py", "--rollouts", str(rollouts), "--output", str(report), "--tag", tag],
                    check=True,
                    cwd="/work/policy",
                )  # fmt: skip
                result["metrics"].append(json.loads(report.read_text())["metrics"])
                shutil.copy(rollouts, out_dir / rollouts.name)
                shutil.copy(report, out_dir / report.name)
                volume.commit()
        return result
    finally:
        server.terminate()


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=8 * 3600)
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
    eval_prompts: bytes | None,
    eval_temperature: float,
    eval_repeats: int,
) -> dict:
    return run(
        model_path,
        family,
        prompts,
        mode,
        tag,
        max_model_len,
        n,
        max_tokens,
        limit,
        eval_prompts,
        eval_temperature,
        eval_repeats,
    )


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
    eval_prompts: str = "",
    eval_temperature: float = 0.0,
    eval_repeats: int = 1,
) -> None:
    if mode not in ("rollouts", "eval", "both", "extract"):
        raise SystemExit(
            "mode is rollouts, eval, both (rollouts on --prompts, then an eval on --eval-prompts) or extract "
            "(--prompts is a policies file; the served model extracts specs through extract_specs.py)"
        )
    result = run_h100.remote(
        model_path,
        family,
        Path(prompts).read_bytes(),
        mode,
        tag,
        max_model_len,
        n,
        max_tokens,
        limit,
        Path(eval_prompts).read_bytes() if eval_prompts else None,
        eval_temperature,
        eval_repeats,
    )
    print(json.dumps(result))  # noqa: T201
