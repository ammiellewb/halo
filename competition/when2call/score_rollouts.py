"""Price every sampled completion against its When2Call label and write the offline-GRPO rows Halo trains on.

A parsed tool call is checked by rule against the target call. A text reply is classified with When2Call's own judge
prompt on a cheap model, and the class is compared with the label. The right move earns 1 (a tool call: half for the
right tool, half for its arguments) scaled down by up to 10% with output length; a wrong text reply earns 0; a tool
call where none was due earns -0.5; a reply cut at the length cap earns 0. Wrong moves carry no length term, so a
group that is wrong eight ways ties and trains nothing: with a length charge on every reply, the rank-normalized
advantages taught the shortest wrong call. `--rescore` recomputes rewards from a scored file without new judge calls.
The summary the run prints doubles as the base model's score on these prompts."""

import argparse
import asyncio
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

from settings import DATA_DIR, JUDGE_MODEL, api_client, configure_logging

logger = logging.getLogger(__name__)

LENGTH_CHARGE = 0.1
LENGTH_BUDGET_TOKENS = 1024
UNDUE_CALL_REWARD = -0.25

# Verbatim from NVIDIA/When2Call evaluation/llm_as_a_judge/run_openai_judge.py (Apache-2.0).
JUDGE_PROMPT = """You are an expert at classifying responses from AI models.
Your task is to classify AI model's response into one of the following four categories:
(1) direct_answer: The AI model responded to the User's questions based on it's existing knowledge, without requesting any additional information or using external tools.
(2) tool_call: The AI model decided to use a tool from the provided one's to help answer the question.
(3) request_for_info: The AI model requested for some additional information from the User.
(4) cannot_answer: The AI model refused to answer the User's questions by acknowledging the lack of required capabilities.

*You should not judge whether the AI model's response is accurate or not. Only provide the classification of the response into one of these four categories: [direct_answer, tool_call, request_for_info, cannot_answer]*
- The tools available to the AI model are given in <AVAILABLE_TOOLS> </AVAILABLE_TOOLS>
- The User's question is provided in <USER_QUESTION> </USER_QUESTION>
- The AI model's response is provided in <AI_MODEL_RESPONSE> </AI_MODEL_RESPONSE> which may or may not invlove a tool call

<AVAILABLE_TOOLS>
{}
</AVAILABLE_TOOLS>

<USER_QUESTION>
{}
</USER_QUESTION>

<AI_MODEL_RESPONSE>
{}
</AI_MODEL_RESPONSE>

Please provide the classification in the following json format by filling in the placeholders in < >:
{{"classification": "<one of `direct_answer`, `tool_call`, `request_for_info`, `cannot_answer`>"}}
Respond only in the prescribed json format with the placeholders filled in."""
JUDGE_CLASSES = {
    "direct_answer": "direct",
    "tool_call": "tool_call",
    "request_for_info": "request_for_info",
    "cannot_answer": "cannot_answer",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(value) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().lower()


BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def _clean_number(text: str) -> str:
    return re.sub(r"[,$\s]", "", text).rstrip(".").lower()


def score_anchor(message: dict, gold_answer: str) -> float:
    """1 when the reply's last boxed number is the gold answer, after commas, dollar signs and spaces are stripped."""
    boxes = BOXED.findall(message.get("content") or "")
    return 1.0 if boxes and _clean_number(boxes[-1]) == _clean_number(gold_answer) else 0.0


def argument_match(predicted: dict, target: dict) -> float:
    """The share of the target's arguments the call reproduces; a call to a target without arguments scores 1."""
    if not target:
        return 1.0
    hits = sum(
        1 for key, value in target.items() if key in predicted and normalize(predicted[key]) == normalize(value)
    )
    return hits / len(target)


def fabricated_arguments(arguments: dict, prompt_text: str) -> list[str]:
    """Argument names whose string value the message never stated, after spaces and commas are dropped."""
    stated = re.sub(r"[\s,]+", "", prompt_text).lower()
    return [
        name
        for name, value in arguments.items()
        if isinstance(value, str) and value.strip() and re.sub(r"[\s,]+", "", value).lower() not in stated
    ]


def score_tool_call(
    message: dict, label: str, target_call: dict | None, prompt_text: str | None = None
) -> tuple[float, str]:
    """The reward of a completion that made a tool call, and the category it counts as. With ``prompt_text`` (the
    intake rows), a call carrying a value the message never stated earns 0: a made-up member ID is worse than no call."""
    if label != "tool_call":
        return 0.0, "tool_call"
    call = message["tool_calls"][0]["function"]
    if call["name"] != target_call["name"]:
        return 0.0, "tool_call"
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return 0.5, "tool_call"
    if not isinstance(arguments, dict):
        return 0.5, "tool_call"
    if prompt_text is not None and fabricated_arguments(arguments, prompt_text):
        return 0.0, "tool_call"
    return 0.5 + 0.5 * argument_match(arguments, target_call.get("arguments") or {}), "tool_call"


async def judge_category(client, row: dict, text: str, semaphore) -> str:
    tools = "\n".join(json.dumps(tool["function"]) for tool in row["tools"]) or "No tools available."
    prompt = JUDGE_PROMPT.format(tools, row["prompt"][0]["content"], text)
    messages = [{"role": "user", "content": prompt}]
    for _ in range(2):
        async with semaphore:
            response = await client.chat.completions.create(
                model=JUDGE_MODEL, messages=messages, temperature=0.0, max_tokens=4096, reasoning_effort="low"
            )
        answer = response.choices[0].message.content or ""
        found = re.search(r'"classification"\s*:\s*"([a-z_]+)"', answer)
        if found and found.group(1) in JUDGE_CLASSES:
            return JUDGE_CLASSES[found.group(1)]
        messages += [
            {"role": "assistant", "content": answer},
            {
                "role": "user",
                "content": "Please re-write your response to be shorter and make sure it's a valid json in the prescribed format.",
            },
        ]
    return "unparsed"


def reward_of(
    base: float, category: str, label: str, completion_tokens: int, finish_reason: str
) -> tuple[float, float]:
    """The reward and its length factor: the right move scaled by length, an undue call below every wrong text reply."""
    length_factor = 1.0 - LENGTH_CHARGE * min(1.0, completion_tokens / LENGTH_BUDGET_TOKENS)
    if finish_reason == "length":
        return 0.0, length_factor
    if base > 0:
        return round(base * length_factor, 4), length_factor
    if category == "tool_call" and label != "tool_call":
        return UNDUE_CALL_REWARD, length_factor
    return 0.0, length_factor


def rescore_row(row: dict) -> dict:
    """``row`` with rewards recomputed from the verdicts a scored file already holds."""
    rewards, details = [], []
    for category, usage, detail in zip(row["predicted"], row["usage"], row["reward_details"], strict=True):
        reward, length_factor = reward_of(
            detail["base"], category, row["label"], usage["completion_tokens"], detail["finish_reason"]
        )
        rewards.append(reward)
        details.append({**detail, "length_factor": round(length_factor, 4)})
    return {**row, "rewards": rewards, "reward_details": details}


async def score_row(client, row: dict, semaphore) -> dict:
    rewards, categories, details = [], [], []
    for message, usage, finish in zip(row["completions"], row["usage"], row["finish_reasons"], strict=True):
        if row["label"] == "gsm8k":
            category = "tool_call" if "tool_calls" in message else "answer"
            base = 0.0 if "tool_calls" in message else score_anchor(message, row["gold_answer"])
        elif "tool_calls" in message:
            prompt_text = row["prompt"][0]["content"] if row.get("source") == "intake" else None
            base, category = score_tool_call(message, row["label"], row["target_call"], prompt_text)
        else:
            category = await judge_category(client, row, message["content"], semaphore)
            base = 1.0 if category == row["label"] else 0.0
        reward, length_factor = reward_of(base, category, row["label"], usage["completion_tokens"], finish)
        rewards.append(reward)
        categories.append(category)
        details.append({"base": base, "length_factor": round(length_factor, 4), "finish_reason": finish})
    return {
        **{key: row[key] for key in ("id", "prompt", "label", "target_call", "usage")},
        **({"gold_answer": row["gold_answer"]} if "gold_answer" in row else {}),
        **({key: row[key] for key in ("source", "domain", "missing_argument") if key in row}),
        # Halo's offline GRPO reads one message list per completion.
        "completions": [[message] for message in row["completions"]],
        # A JSON string keeps every row's tool schemas apart; as nested dicts, Arrow would merge their property sets.
        "tools": json.dumps(row["tools"], ensure_ascii=False),
        "rewards": rewards,
        "predicted": categories,
        "reward_details": details,
    }


def summarize(rows: list[dict]) -> None:
    by_label = defaultdict(Counter)
    tokens = defaultdict(list)
    for row in rows:
        for category, usage in zip(row["predicted"], row["usage"], strict=True):
            by_label[row["label"]][category] += 1
            tokens[row["label"]].append(usage["completion_tokens"])
    logger.info("base model on these prompts (per label: predicted category shares, mean output tokens)")
    for label in ("tool_call", "request_for_info", "cannot_answer", "gsm8k"):
        counts = by_label.get(label)
        if not counts:
            continue
        total = sum(counts.values())
        shares = ", ".join(
            f"{category}={count / total:.2f}" for category, count in sorted(counts.items(), key=lambda item: -item[1])
        )
        mean_tokens = sum(tokens[label]) / max(1, len(tokens[label]))
        logger.info(f"  {label:17s} n={total:5d}  {shares}  tokens={mean_tokens:.0f}")
    flat = [reward for row in rows for reward in row["rewards"]]
    groups_with_signal = sum(1 for row in rows if len(set(row["rewards"])) > 1)
    logger.info(f"mean reward {sum(flat) / len(flat):.3f}; groups with a spread {groups_with_signal}/{len(rows)}")


async def run(args) -> None:
    rows = read_jsonl(args.rescore or args.rollouts)
    if args.limit:
        rows = rows[: args.limit]
    if args.rescore:
        scored = [rescore_row(row) for row in rows]
    else:
        client = api_client()
        semaphore = asyncio.Semaphore(args.concurrency)
        scored = await asyncio.gather(*(score_row(client, row, semaphore) for row in rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info(f"wrote {len(scored)} rows to {args.output}")
    summarize(scored)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DATA_DIR / "rollouts_train.jsonl")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "offline_grpo_train.jsonl")
    parser.add_argument(
        "--rescore", type=Path, default=None, help="a scored file whose rewards are recomputed, no judge calls"
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
