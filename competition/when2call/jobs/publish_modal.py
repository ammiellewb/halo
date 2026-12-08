"""Upload a checkpoint from the halo-runs Volume to a HuggingFace model repository, from inside Modal's network.

    modal run competition/when2call/jobs/publish_modal.py --checkpoint /mnt/halo/checkpoints/when2call/<run>/checkpoint-<n> --repo <user>/<model>

The repository is created private when it does not exist. HF_TOKEN comes from the repo-root .env."""

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/root")
VOLUME_ROOT = "/mnt/halo"

app = modal.App("w2c-publish")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.8.0")

with image.imports():
    from huggingface_hub import HfApi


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


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=4 * 3600, cpu=4)
def publish(checkpoint: str, repo: str, private: bool) -> str:
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=checkpoint, commit_message="merged checkpoint")
    return f"https://huggingface.co/{repo}"


@app.local_entrypoint()
def main(checkpoint: str, repo: str, private: bool = True) -> None:
    print(publish.remote(checkpoint, repo, private))  # noqa: T201
