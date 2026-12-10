"""Paths, model names and the OpenAI-compatible client shared by the policy project's scripts."""

import json
import logging
import os
from pathlib import Path

from openai import AsyncOpenAI

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
API_BASE_URL = os.environ.get("POL_API_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY_ENV = os.environ.get("POL_API_KEY_ENV", "OPENROUTER_API_KEY")
EXTRACTOR_MODEL = os.environ.get("POL_EXTRACTOR_MODEL", "openai/gpt-oss-120b")
POLICY_MODEL = "openai/gpt-oss-20b"


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)


def load_env_file() -> None:
    """Load the repo-root .env into the environment without overriding variables already set."""
    for parent in PROJECT_DIR.parents:
        path = parent / ".env"
        if path.exists():
            for line in path.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip("'\""))
            return


def api_client() -> AsyncOpenAI:
    load_env_file()
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise SystemExit(f"{API_KEY_ENV} is not set; put it in the repo-root .env or export it")
    return AsyncOpenAI(base_url=API_BASE_URL, api_key=key)


def read_jsonl(path: Path) -> list[dict]:
    """The file's rows. Lines end at a newline alone: a model reply can carry U+2028 or another separator that
    `str.splitlines` would split on."""
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
