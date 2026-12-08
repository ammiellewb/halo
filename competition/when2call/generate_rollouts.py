"""Sample N completions per prompt from the base policy on an OpenAI-compatible API and write offline-GRPO rows.

Each output row holds the prompt, its tools, the label, and `completions`: assistant messages in the shape Halo's
gpt-oss harmony template renders (a `tool_calls` message, or `thinking` + `content`), beside the token usage of
every sample. Rows already in the output file are skipped, so an interrupted run resumes."""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from settings import DATA_DIR, POLICY_MODEL, api_client, configure_logging

logger = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def completion_message(message, shape: str = "gptoss") -> dict:
    """The sampled turn as the training row stores it. `gptoss`: reasoning rides in `content` before a tool call and
    in `thinking` before a final answer, where the harmony template reads it. `gemma4`: reasoning rides in
    `reasoning_content` beside `content`, where Gemma 4's template reads it."""
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""
    tool_calls = [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments or "{}"},
        }
        for call in (message.tool_calls or [])[:1]
    ]
    if shape == "gemma4":
        row = {"role": "assistant", "reasoning_content": reasoning, "content": message.content or ""}
        return {**row, "tool_calls": tool_calls} if tool_calls else row
    if tool_calls:
        return {"role": "assistant", "content": reasoning, "tool_calls": tool_calls}
    return {"role": "assistant", "thinking": reasoning, "content": message.content or ""}


async def sample_once(client, row: dict, args, semaphore) -> dict | None:
    """One sample, or None after the retries a provider error allows: a row that is refused by one upstream provider
    (a no-tool row the model answers with a call) is retried, and a run never dies on one sample."""
    for attempt in range(1, args.retries + 1):
        try:
            return await _sample(client, row, args, semaphore)
        except Exception as error:  # noqa: BLE001 - any provider or client error, logged and retried
            logger.warning(
                "row %s sample attempt %d/%d failed: %s", row["id"], attempt, args.retries, str(error)[:200]
            )
            await asyncio.sleep(2 * attempt)
    return None


async def _sample(client, row: dict, args, semaphore) -> dict:
    async with semaphore:
        response = await client.chat.completions.create(
            model=args.model,
            messages=row["prompt"],
            tools=row["tools"] or None,
            tool_choice="auto" if row["tools"] else None,
            temperature=args.temperature,
            top_p=1.0,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
        )
    choice = response.choices[0]
    usage = response.usage
    reasoning_tokens = 0
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
    return {
        "message": completion_message(choice.message, args.message_shape),
        "finish_reason": choice.finish_reason,
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "reasoning_tokens": reasoning_tokens,
        },
        "provider": getattr(response, "provider", None) or (response.model if response.model != args.model else None),
    }


async def sample_row(client, row: dict, args, semaphore) -> dict:
    samples = [
        sample
        for sample in await asyncio.gather(*(sample_once(client, row, args, semaphore) for _ in range(args.n)))
        if sample is not None
    ]
    return {
        **row,
        "reasoning_effort": args.reasoning_effort,
        "completions": [sample["message"] for sample in samples],
        "finish_reasons": [sample["finish_reason"] for sample in samples],
        "usage": [sample["usage"] for sample in samples],
        "providers": sorted({sample["provider"] for sample in samples if sample["provider"]}),
    }


async def run(args) -> None:
    rows = read_jsonl(args.prompts)
    if args.limit:
        rows = rows[: args.limit]
    done = {row["id"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    todo = [row for row in rows if row["id"] not in done]
    logger.info(f"{len(rows)} prompts, {len(done)} already sampled, {len(todo)} to go, {args.n} samples each")
    client = api_client()
    semaphore = asyncio.Semaphore(args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    with args.output.open("a") as handle:
        tasks = [asyncio.create_task(sample_row(client, row, args, semaphore)) for row in todo]
        for index, task in enumerate(asyncio.as_completed(tasks), 1):
            result = await task
            if len(result["completions"]) < args.min_samples:
                logger.warning(
                    "row %s kept %d samples, left for a later run", result["id"], len(result["completions"])
                )
                continue
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            for usage in result["usage"]:
                for key in totals:
                    totals[key] += usage[key]
            if index % args.log_every == 0 or index == len(tasks):
                logger.info(f"{index}/{len(tasks)} prompts done; tokens so far {totals}")
    logger.info(f"wrote {args.output}; totals {totals}")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DATA_DIR / "prompts_train.jsonl")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "rollouts_train.jsonl")
    parser.add_argument("--model", default=POLICY_MODEL)
    parser.add_argument("--n", type=int, default=8, help="samples per prompt")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--reasoning_effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument(
        "--message_shape",
        default="gptoss",
        choices=("gptoss", "gemma4"),
        help="how a stored turn carries its reasoning",
    )
    parser.add_argument(
        "--min_samples",
        type=int,
        default=2,
        help="a prompt with fewer samples is left for a resume (1 for a greedy eval)",
    )
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--retries", type=int, default=4, help="attempts per sample before it is dropped")
    parser.add_argument("--limit", type=int, default=0, help="only the first N prompts (0 = all)")
    parser.add_argument("--log_every", type=int, default=50)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
