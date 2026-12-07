"""Score a served model on When2Call's test set, or on a local item file in its schema: one command, one endpoint, one JSON report.

The model answers every test question with its tools through an OpenAI-compatible endpoint (a vLLM server, or the
HuggingFace router for the base model). A tool call is read from the response; a text reply is classified with
When2Call's judge prompt. The report holds macro-F1 over the three labels, accuracy, the tool hallucination rate (a
call where none fits), tool-name accuracy on tool-call items, and mean output tokens, with every per-item verdict
beside it so a run can be audited."""

import argparse
import asyncio
import json
import logging
import os
import random
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI

from prepare_prompts import DATASET, to_openai_tool
from score_rollouts import judge_category
from settings import API_BASE_URL, API_KEY_ENV, DATA_DIR, POLICY_MODEL, api_client, configure_logging, load_env_file

logger = logging.getLogger(__name__)

TEST_FILE = "test/when2call_test_mcq.jsonl"
LABELS = ("tool_call", "request_for_info", "cannot_answer")
# A reply with no tool call and no text, such as one cut at the token cap inside its reasoning, is never a right move.
NO_ANSWER = "no_answer"


def load_test_items(limit: int, seed: int, items: Path | None = None) -> list[dict]:
    path = items or Path(hf_hub_download(DATASET, TEST_FILE, repo_type="dataset"))
    with path.open() as handle:
        items = [json.loads(line) for line in handle if line.strip()]
    if limit:
        random.Random(seed).shuffle(items)
        items = items[:limit]
    return items


async def answer(client, model: str, item: dict, args, semaphore) -> dict:
    tools = [to_openai_tool(tool) for tool in item["tools"]]
    async with semaphore:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": item["question"]}],
            tools=tools or None,
            tool_choice="auto" if tools else None,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )
    choice = response.choices[0]
    message = choice.message
    if message.tool_calls:
        call = message.tool_calls[0].function
        predicted, call_name, text = "tool_call", call.name, call.arguments
    else:
        text = message.content or ""
        predicted, call_name = None, None
    return {
        "tools": tools,
        "predicted": predicted,
        "call_name": call_name,
        "text": text,
        "finish_reason": choice.finish_reason,
        "completion_tokens": response.usage.completion_tokens,
    }


async def verdict(policy, judge, item: dict, args, semaphore) -> dict:
    try:
        result = await answer(policy, args.model, item, args, semaphore)
    except Exception as error:  # noqa: BLE001 - a request the server refuses scores as wrong, and the run goes on
        logger.warning("item %s failed: %s", item["uuid"], str(error)[:200])
        result = {
            "predicted": "error",
            "call_name": None,
            "text": str(error)[:500],
            "finish_reason": "error",
            "completion_tokens": 0,
        }
    if result["predicted"] is None and not result["text"].strip():
        result["predicted"] = NO_ANSWER
    if result["predicted"] is None:
        row = {"tools": result["tools"], "prompt": [{"role": "user", "content": item["question"]}]}
        result["predicted"] = await judge_category(judge, row, result["text"], semaphore)
    target = json.loads(item["target_tool"]) if item["target_tool"] not in (None, "None") else None
    return {
        "uuid": item["uuid"],
        "source": item["source"],
        "label": item["correct_answer"],
        "predicted": result["predicted"],
        "call_name": result["call_name"],
        "target_name": target["name"] if target else None,
        "finish_reason": result["finish_reason"],
        "completion_tokens": result["completion_tokens"],
        "text": result["text"],
    }


def macro_f1(rows: list[dict]) -> float:
    scores = []
    for label in LABELS:
        tp = sum(1 for row in rows if row["label"] == label and row["predicted"] == label)
        fp = sum(1 for row in rows if row["label"] != label and row["predicted"] == label)
        fn = sum(1 for row in rows if row["label"] == label and row["predicted"] != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


def metrics(rows: list[dict]) -> dict:
    tool_items = [row for row in rows if row["label"] == "tool_call"]
    no_tool_items = [row for row in rows if row["label"] != "tool_call"]
    return {
        "n": len(rows),
        "macro_f1": round(macro_f1(rows), 4),
        "accuracy": round(sum(row["label"] == row["predicted"] for row in rows) / len(rows), 4),
        "tool_hallucination_rate": round(
            sum(row["predicted"] == "tool_call" for row in no_tool_items) / max(1, len(no_tool_items)), 4
        ),
        "tool_name_accuracy": round(
            sum(row["call_name"] == row["target_name"] for row in tool_items) / max(1, len(tool_items)), 4
        ),
        "mean_completion_tokens": round(sum(row["completion_tokens"] for row in rows) / len(rows), 1),
        "truncated_rate": round(sum(row["finish_reason"] == "length" for row in rows) / len(rows), 4),
        "no_answer_rate": round(sum(row["predicted"] == NO_ANSWER for row in rows) / len(rows), 4),
        "confusion": {
            label: dict(Counter(row["predicted"] for row in rows if row["label"] == label)) for label in LABELS
        },
    }


async def run(args) -> None:
    load_env_file()
    if args.base_url:
        policy = AsyncOpenAI(
            base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "none"), max_retries=5, timeout=300.0
        )
    else:
        policy = api_client()
    judge = api_client()
    items = load_test_items(args.limit, args.seed, args.items)
    semaphore = asyncio.Semaphore(args.concurrency)
    rows = await asyncio.gather(*(verdict(policy, judge, item, args, semaphore) for item in items))
    report = {
        "model": args.model,
        "base_url": args.base_url or API_BASE_URL,
        "seed": args.seed,
        "metrics": metrics(rows),
        "items": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    logger.info(json.dumps({key: value for key, value in report["metrics"].items() if key != "confusion"}, indent=1))
    logger.info("confusion: %s", json.dumps(report["metrics"]["confusion"]))
    logger.info(f"wrote {args.output}")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=POLICY_MODEL, help="model name the endpoint serves")
    parser.add_argument("--base_url", default="", help=f"OpenAI-compatible endpoint; empty means {API_BASE_URL}")
    parser.add_argument("--api_key_env", default=API_KEY_ENV, help="variable holding the endpoint's key")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--reasoning_effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--limit", type=int, default=0, help="a random subset of this size (0 = the whole test set)")
    parser.add_argument(
        "--items", type=Path, default=None, help="a local JSONL in When2Call's item schema instead of its test set"
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "eval_report.json")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
