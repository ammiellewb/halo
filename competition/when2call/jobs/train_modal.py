"""Run the When2Call offline-GRPO LoRA job on Modal, one GPU, from the root of the checkout.

    W2C_ROWS=<scored rows> W2C_RUN=<run name> modal run competition/when2call/jobs/train_modal.py [--smoke] [--gpu H200] [--extra "--save_steps=1092 --eval_steps=546"]

The container runs the public Halo image with this checkout's halo/, scripts/, jinja-templates/ and the project's
configs mounted over the image's copies, the scored rows added as a file, and a Modal Volume for the Hub cache and
the checkpoints. The base model is public, so no Hub token is needed."""

import os
import subprocess
from pathlib import Path

import modal

# The module is imported in the container too, where the file sits alone under /root.
REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
PROJECT = Path("competition/when2call")
CONFIG = PROJECT / "configs/offline-grpo-gptoss-20b-when2call-lora-1gpu.yaml"
# Read on the host, where the image is defined: the rows file to train on and the run's name under checkpoints/.
ROWS = Path(os.environ.get("W2C_ROWS", REPO_ROOT / PROJECT / "data/offline_grpo_train.jsonl"))
RUN_NAME = os.environ.get("W2C_RUN", "offline-grpo-gptoss-20b-lora")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_ROOT = "/mnt/halo"

app = modal.App("w2c-offline-grpo-gptoss-20b")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(IMAGE)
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
    .add_local_file(ROWS, remote_path="/data/when2call/offline_grpo_train.jsonl")
)


def train(smoke: bool, run_name: str, extra: list[str]) -> int:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        Path(VOLUME_ROOT, subdir).mkdir(parents=True, exist_ok=True)
    run_name = run_name + ("-smoke" if smoke else "")
    command = [
        "python",
        "scripts/training/grpo/offline.py",
        str(CONFIG),
        f"--output_dir={VOLUME_ROOT}/checkpoints/when2call/{run_name}",
    ]
    if smoke:
        command += ["--max_steps=10", "--save_strategy=no", "--eval_strategy=no"]
    command += extra
    result = subprocess.run(command, cwd="/workspace", check=False)
    volume.commit()
    return result.returncode


@app.function(image=image, gpu="H200", volumes={VOLUME_ROOT: volume}, timeout=4 * 3600)
def train_h200(smoke: bool, run_name: str, extra: list[str]) -> int:
    return train(smoke, run_name, extra)


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=4 * 3600)
def train_h100(smoke: bool, run_name: str, extra: list[str]) -> int:
    return train(smoke, run_name, extra)


@app.local_entrypoint()
def main(smoke: bool = False, gpu: str = "H200", extra: str = "") -> None:
    runner = {"H200": train_h200, "H100": train_h100}[gpu]
    # The run name is read on the host and travels as an argument: the container has no W2C_RUN.
    returncode = runner.remote(smoke, RUN_NAME, extra.split())
    if returncode != 0:
        raise SystemExit(returncode)
