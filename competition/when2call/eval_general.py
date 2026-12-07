"""A short general-capability check for a served model: GSM8K accuracy on a fixed slice of the test split.

The When2Call training never shows the model arithmetic, so a drop here would mean the post-training cost it general
ability. The model answers each question in one turn and is asked to end with the answer in \\boxed{}; the last boxed
number is compared with GSM8K's after commas and dollar signs are stripped. The report holds every item."""

import argparse
import asyncio
import json
import logging
import os
import re
from pathlib import Path

from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI

from settings import API_BASE_URL, API_KEY_ENV, DATA_DIR, POLICY_MODEL, api_client, configure_logging, load_env_file

logger = logging.getLogger(__name__)

GSM8K = ("openai/gsm8k", "main/test-00000-of-00001.parquet")
INSTRUCTION = "Solve the problem step by step. End with the final numeric answer in \\boxed{}."
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def load_items(limit: int) -> list[dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415 - the Hub client pulls pyarrow in only where datasets are read

    path = Path(hf_hub_download(GSM8K[0], GSM8K[1], repo_type="dataset"))
    table = pq.read_table(path).to_pylist()
    return table[:limit] if limit else table


def normalize_number(text: str) -> str:
    return re.sub(r"[,$\s]", "", text).rstrip(".").lower()


def gold_answer(item: dict) -> str:
    return normalize_number(item["answer"].split("####")[-1])


def predicted_answer(text: str) -> str | None:
    boxes = BOXED.findall(text)
    return normalize_number(boxes[-1]) if boxes else None


async def solve(client, model: str, item: dict, args, semaphore) -> dict:
    try:
        async with semaphore:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": f"{item['question']}\n\n{INSTRUCTION}"}],
                temperature=args.temperature,
                seed=args.seed,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
            )
        choice = response.choices[0]
        message = choice.message
        text, finish, tokens = message.content or "", choice.finish_reason, response.usage.completion_tokens
        reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""
    except Exception as error:  # noqa: BLE001 - a refused item scores as wrong, and the run goes on
        logger.warning("item failed: %s", str(error)[:200])
        text, finish, tokens, reasoning = str(error)[:500], "error", 0, ""
    predicted = predicted_answer(text)
    return {
        "question": item["question"],
        "gold": gold_answer(item),
        "predicted": predicted,
        "correct": predicted == gold_answer(item),
        "finish_reason": finish,
        "completion_tokens": tokens,
        "text": text,
        "reasoning": reasoning[:4000],
    }


async def run(args) -> None:
    load_env_file()
    if args.base_url:
        client = AsyncOpenAI(
            base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "none"), max_retries=5, timeout=300.0
        )
    else:
        client = api_client()
    items = load_items(args.limit)
    semaphore = asyncio.Semaphore(args.concurrency)
    rows = await asyncio.gather(*(solve(client, args.model, item, args, semaphore) for item in items))
    metrics = {
        "n": len(rows),
        "gsm8k_accuracy": round(sum(row["correct"] for row in rows) / len(rows), 4),
        "boxed_answer_rate": round(sum(row["predicted"] is not None for row in rows) / len(rows), 4),
        "mean_completion_tokens": round(sum(row["completion_tokens"] for row in rows) / len(rows), 1),
        "truncated_rate": round(sum(row["finish_reason"] == "length" for row in rows) / len(rows), 4),
    }
    report = {
        "model": args.model,
        "base_url": args.base_url or API_BASE_URL,
        "seed": args.seed,
        "metrics": metrics,
        "items": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    logger.info(json.dumps(metrics))
    logger.info(f"wrote {args.output}")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=POLICY_MODEL)
    parser.add_argument("--base_url", default="", help=f"OpenAI-compatible endpoint; empty means {API_BASE_URL}")
    parser.add_argument("--api_key_env", default=API_KEY_ENV)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--reasoning_effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--limit", type=int, default=300, help="the first N test items (0 = all 1,319)")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "general_report.json")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
