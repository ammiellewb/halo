"""Shared settings for the When2Call tool-call-economy project: the repo-root .env, the sampling API and paths."""

import logging
import os
from pathlib import Path

from openai import AsyncOpenAI

PROJECT_DIR = Path(__file__).resolve().parent
# The checkout root on the host; in a container the project is mounted alone, and its .env lookup finds nothing.
REPO_ROOT = next((parent for parent in PROJECT_DIR.parents if (parent / "pyproject.toml").exists()), PROJECT_DIR)
DATA_DIR = PROJECT_DIR / "data"
# The HuggingFace inference router is OpenAI-compatible, serves both gpt-oss sizes and bills HF credits.
API_BASE_URL = os.environ.get("W2C_API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY_ENV = os.environ.get("W2C_API_KEY_ENV", "HF_TOKEN")
POLICY_MODEL = "openai/gpt-oss-20b"
JUDGE_MODEL = "openai/gpt-oss-120b"
CATEGORIES = ("tool_call", "request_for_info", "cannot_answer", "direct")


def configure_logging() -> None:
    """INFO lines from the project's scripts, with the HTTP client's per-request lines kept out."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in ("httpx", "openai", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


def load_env_file(path: Path = REPO_ROOT / ".env") -> None:
    """Export the KEY=VALUE lines of .env that the process does not already carry; quotes around a value are stripped."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def api_client() -> AsyncOpenAI:
    """An async client on the OpenAI-compatible endpoint W2C_API_BASE_URL, keyed from the variable W2C_API_KEY_ENV names."""
    load_env_file()
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise SystemExit(f"{API_KEY_ENV} is not set: put it in the repo-root .env or export it.")
    return AsyncOpenAI(base_url=API_BASE_URL, api_key=key, max_retries=5, timeout=180.0)
