"""Run the When2Call offline-GRPO LoRA job on Modal, one GPU, from the root of the checkout.

    W2C_ROWS=<scored rows> W2C_RUN=<run name> [W2C_CONFIG=<recipe>] [W2C_SCRIPT=scripts/training/sft.py] modal run competition/when2call/jobs/train_modal.py [--smoke] [--gpu H200] [--extra "--save_steps=1092 --eval_steps=546"]

The container runs the public Halo image with this checkout's halo/, scripts/, jinja-templates/ and the project's
configs mounted over the image's copies, the scored rows added as a file, and a Modal Volume for the Hub cache and
the checkpoints. HF_TOKEN from the repo-root .env reaches the container for a gated base such as MedGemma 2."""

import os
import subprocess
from pathlib import Path

import modal

# The module is imported in the container too, where the file sits alone under /root.
REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
PROJECT = Path("competition/when2call")
# Read on the host, where the image is defined: the recipe, the rows file to train on and the run's name under checkpoints/.
CONFIG = Path(os.environ.get("W2C_CONFIG", PROJECT / "configs/offline-grpo-gptoss-20b-when2call-lora-1gpu.yaml"))
SCRIPT = os.environ.get("W2C_SCRIPT", "scripts/training/grpo/offline.py")
ROWS = Path(os.environ.get("W2C_ROWS", REPO_ROOT / PROJECT / "data/offline_grpo_train.jsonl"))
RUN_NAME = os.environ.get("W2C_RUN", "offline-grpo-gptoss-20b-lora")
# One image per architecture: the Hopper image for H100/H200, the Blackwell image (FA4, which carries gpt-oss's sinks) for B200.
IMAGES = {
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}
VOLUME_ROOT = "/mnt/halo"

app = modal.App("w2c-offline-grpo-gptoss-20b")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _image(base: str) -> modal.Image:
    return (
        modal.Image.from_registry(base)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{VOLUME_ROOT}/hf",
                "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
                "TMPDIR": f"{VOLUME_ROOT}/tmp",
                "HALO_DATA_ROOT": VOLUME_ROOT,
            }
        )
        .add_local_dir(REPO_ROOT / "halo", remote_path="/workspace/halo")
        .add_local_dir(REPO_ROOT / "scripts", remote_path="/workspace/scripts")
        .add_local_dir(REPO_ROOT / "jinja-templates", remote_path="/workspace/jinja-templates")
        .add_local_dir(REPO_ROOT / PROJECT / "configs", remote_path=f"/workspace/{PROJECT}/configs")
        .add_local_dir(REPO_ROOT / "competition/policy/configs", remote_path="/workspace/competition/policy/configs")
        .add_local_file(ROWS, remote_path="/data/when2call/offline_grpo_train.jsonl")
    )


hopper_image = _image(IMAGES["H200"])
blackwell_image = _image(IMAGES["B200"])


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


def train(smoke: bool, run_name: str, config: str, script: str, extra: list[str]) -> int:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        Path(VOLUME_ROOT, subdir).mkdir(parents=True, exist_ok=True)
    run_name = run_name + ("-smoke" if smoke else "")
    command = [
        "python",
        script,
        config,
        f"--output_dir={VOLUME_ROOT}/checkpoints/when2call/{run_name}",
    ]
    if smoke:
        command += ["--max_steps=10", "--save_strategy=no", "--eval_strategy=no"]
    command += extra
    result = subprocess.run(command, cwd="/workspace", check=False)
    volume.commit()
    return result.returncode


@app.function(image=hopper_image, gpu="H200", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=4 * 3600)
def train_h200(smoke: bool, run_name: str, config: str, script: str, extra: list[str]) -> int:
    return train(smoke, run_name, config, script, extra)


@app.function(image=hopper_image, gpu="H100", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=4 * 3600)
def train_h100(smoke: bool, run_name: str, config: str, script: str, extra: list[str]) -> int:
    return train(smoke, run_name, config, script, extra)


@app.function(image=blackwell_image, gpu="B200", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=4 * 3600)
def train_b200(smoke: bool, run_name: str, config: str, script: str, extra: list[str]) -> int:
    return train(smoke, run_name, config, script, extra)


@app.local_entrypoint()
def main(smoke: bool = False, gpu: str = "H200", extra: str = "") -> None:
    runner = {"H200": train_h200, "H100": train_h100, "B200": train_b200}[gpu]
    # The run name and recipe are read on the host and travel as arguments: the container has no W2C_* variables.
    returncode = runner.remote(smoke, RUN_NAME, str(CONFIG), SCRIPT, extra.split())
    if returncode != 0:
        raise SystemExit(returncode)
