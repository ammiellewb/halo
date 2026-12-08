"""Run one shell command inside the public Halo image on Modal with this checkout mounted, as a judge's rerun would.

    modal run competition/when2call/jobs/repro_modal.py --command "bash competition/when2call/jobs/train.sh /mnt/halo/checkpoints/when2call/repro --max_steps=5 --save_strategy=no --eval_strategy=no"

The checkout's halo/, scripts/, jinja-templates/ and competition/when2call/ ride over the image's copies; the Volume
holds the Hub cache and outputs; HF_TOKEN from the repo-root .env lets `hf download` read the dataset while it is
private."""

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/workspace")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_ROOT = "/mnt/halo"

app = modal.App("w2c-repro")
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
    .add_local_dir(
        REPO_ROOT / "competition/when2call",
        remote_path="/workspace/competition/when2call",
        ignore=["data", "results", "__pycache__", "*.log"],
    )
    .add_local_dir(
        REPO_ROOT / "competition/policy",
        remote_path="/workspace/competition/policy",
        ignore=["data", "results", "__pycache__", "*.log"],
    )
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


@app.function(image=image, gpu="H200", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=4 * 3600)
def run_command(command: str) -> int:
    import subprocess  # noqa: PLC0415 - the module is imported on the host too, where this body never runs

    result = subprocess.run(["bash", "-lc", command], cwd="/workspace", check=False)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(command: str) -> None:
    returncode = run_command.remote(command)
    if returncode != 0:
        raise SystemExit(returncode)
