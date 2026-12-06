"""Turn NVIDIA's When2Call preference set into labeled prompt rows for rollouts.

Each row carries the user question, its tools in the OpenAI function schema the gpt-oss harmony template renders,
and the label the chosen response encodes: `tool_call` with the target call, `request_for_info`, or `cannot_answer`.
A stratified slice becomes the training prompts and a smaller one the dev prompts; When2Call's test set is never read."""

import argparse
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from settings import DATA_DIR, configure_logging

logger = logging.getLogger(__name__)

DATASET = "nvidia/When2Call"
PREF_FILE = "train/when2call_train_pref.jsonl"
TOOLCALL_OPEN, TOOLCALL_CLOSE = "<TOOLCALL>", "</TOOLCALL>"
ASK_PREFIX = re.compile(
    r"^(to |in order to |could you|can you|please (specify|provide|let me know|tell me|share)|which |what )",
    re.IGNORECASE,
)
JSON_TYPES = {
    "dict": "object",
    "list": "array",
    "int": "integer",
    "float": "number",
    "str": "string",
    "bool": "boolean",
}


def to_json_schema(spec):
    """Rewrite BFCL's Python-flavoured type names into JSON Schema ones, recursively."""
    if isinstance(spec, list):
        return [to_json_schema(item) for item in spec]
    if not isinstance(spec, dict):
        return spec
    out = {}
    for key, value in spec.items():
        if key == "type" and isinstance(value, str):
            out[key] = JSON_TYPES.get(value, value)
        elif key == "description" and value is None:
            out[key] = ""  # the harmony template concatenates descriptions, and a null one fails the render
        else:
            out[key] = to_json_schema(value)
    # Beside an enum or a oneOf, the harmony template concatenates the default as text, so it has to be a string.
    if ("enum" in out or "oneOf" in out) and "default" in out and not isinstance(out["default"], str):
        out["default"] = json.dumps(out["default"])
    return out


def to_openai_tool(tool) -> dict:
    tool = json.loads(tool) if isinstance(tool, str) else tool
    parameters = to_json_schema(tool.get("parameters") or {"type": "object", "properties": {}})
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})
    return {
        "type": "function",
        "function": {"name": tool["name"], "description": tool.get("description") or "", "parameters": parameters},
    }


def label_of(chosen: str) -> tuple[str, dict | None]:
    """The category the chosen response encodes, and the target call for a tool_call row."""
    text = chosen.strip()
    if TOOLCALL_OPEN in text:
        inner = text[text.index(TOOLCALL_OPEN) + len(TOOLCALL_OPEN) : text.rindex(TOOLCALL_CLOSE)]
        calls = json.loads(inner)
        return "tool_call", calls[0] if isinstance(calls, list) else calls
    if "?" in text or ASK_PREFIX.match(text):
        return "request_for_info", None
    return "cannot_answer", None


def build_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for index, line in enumerate(handle):
            source = json.loads(line)
            user_turns = [message for message in source["messages"] if message["role"] == "user"]
            if len(user_turns) != 1:
                continue
            category, target = label_of(source["chosen_response"]["content"])
            tools = [to_openai_tool(tool) for tool in source["tools"]]
            if category == "tool_call" and target["name"] not in {tool["function"]["name"] for tool in tools}:
                continue
            rows.append(
                {
                    "id": f"w2c-pref-{index}",
                    "prompt": [{"role": "user", "content": user_turns[0]["content"]}],
                    "tools": tools,
                    "label": category,
                    "target_call": target,
                    "chosen_response": source["chosen_response"]["content"],
                }
            )
    return rows


def stratified(rows: list[dict], per_category: int, rng: random.Random) -> list[dict]:
    picked = []
    for category in ("tool_call", "request_for_info", "cannot_answer"):
        pool = [row for row in rows if row["label"] == category]
        rng.shuffle(pool)
        picked.extend(pool[:per_category])
    rng.shuffle(picked)
    return picked


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_per_category", type=int, default=500)
    parser.add_argument("--dev_per_category", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output_dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    source = Path(hf_hub_download(DATASET, PREF_FILE, repo_type="dataset"))
    rows = build_rows(source)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    dev = stratified(rows, args.dev_per_category, rng)
    dev_ids = {row["id"] for row in dev}
    train = stratified([row for row in rows if row["id"] not in dev_ids], args.train_per_category, rng)
    write_jsonl(args.output_dir / "prompts_train.jsonl", train)
    write_jsonl(args.output_dir / "prompts_dev.jsonl", dev)
    logger.info(f"source rows {len(rows)}: {Counter(row['label'] for row in rows)}")
    logger.info(
        f"train {len(train)}: {Counter(row['label'] for row in train)} -> {args.output_dir / 'prompts_train.jsonl'}"
    )
    logger.info(f"dev {len(dev)}: {Counter(row['label'] for row in dev)} -> {args.output_dir / 'prompts_dev.jsonl'}")


if __name__ == "__main__":
    main()
