"""Score sampled completions for the policy tasks and write Halo offline-GRPO rows: prompt, tools, one message per
completion and a reward per completion. Compile completions run against the prompt's hidden cases in a sandbox;
apply completions are checked against the case's target call. Groups whose rewards all tie carry no signal and are
dropped, and groups that differ only by the length factor are thinned to a share, so the update is driven by real
errors rather than by brevity alone."""

import argparse
import json
import logging
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from prepare_prompts import case_of
from score import LENGTH_BUDGET_TOKENS, LENGTH_CHARGE, length_factor, score_apply, score_compile
from settings import DATA_DIR, configure_logging
from spec import PolicySpec

logger = logging.getLogger(__name__)

BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
ERROR_SPREAD = 0.2
LENGTH_ONLY_SHARE = 0.33
# The recipe's sequence budget: a prompt or completion past it is left out rather than truncated mid-thought.
MAX_PROMPT_TOKENS = 3000
MAX_COMPLETION_TOKENS = 3000
MIN_GROUP = 4


def score_anchor(message: dict, gold_answer: str, finish_reason: str) -> tuple[float, dict]:
    """A GSM8K anchor: 1 when the reply's last boxed number is the gold answer, 0 otherwise or when truncated."""
    if finish_reason == "length":
        return 0.0, {"error": "truncated"}
    boxed = BOXED.findall(message.get("content") or "")
    predicted = boxed[-1].replace(",", "").replace("$", "").strip() if boxed else None
    return float(predicted == str(gold_answer).replace(",", "").strip()), {"predicted": predicted}


def reward_of(
    row: dict, message: dict, finish_reason: str, tokens: int, length_charge: float = LENGTH_CHARGE
) -> tuple[float, dict]:
    if row.get("label") == "gsm8k":
        base, details = score_anchor(message, row["gold_answer"], finish_reason)
        reward = base * length_factor(tokens, LENGTH_BUDGET_TOKENS, length_charge) if base > 0 else base
    elif row["source"] == "policy_compile":
        spec = PolicySpec.from_dict(row["spec"])
        cases = [case_of(c) for c in row["hidden_cases"]]
        base, details = score_compile(message.get("content") or "", spec, cases, finish_reason)
        reward = base
    else:
        # Only the apply task is charged for length: a checker's worth is its verdicts, not its brevity.
        base, details = score_apply(message, case_of(row["case"]), finish_reason)
        reward = base * length_factor(tokens, LENGTH_BUDGET_TOKENS, length_charge) if base > 0 else base
    return round(reward, 4), details


def score_row(
    row: dict, max_completion_tokens: int = MAX_COMPLETION_TOKENS, length_charge: float = LENGTH_CHARGE
) -> dict | None:
    """The group's Halo row, or None when it carries no signal. A completion past the token budget is kept only when
    it was cut off by the sampler: its reward is 0 whatever the trainer sees of it, while a finished answer cut by the
    trainer would reward a prefix."""
    usage = row.get("usage") or [{}] * len(row["completions"])
    if usage and usage[0] and usage[0].get("prompt_tokens", 0) > MAX_PROMPT_TOKENS:
        return None
    kept = [
        (message, finish, use)
        for message, finish, use in zip(row["completions"], row["finish_reasons"], usage, strict=True)
        if (use or {}).get("completion_tokens", 0) <= max_completion_tokens or finish == "length"
    ]
    if len(kept) < MIN_GROUP:
        return None
    completions = [message for message, _, _ in kept]
    rewards, details = [], []
    for message, finish, use in kept:
        reward, detail = reward_of(row, message, finish, (use or {}).get("completion_tokens", 0), length_charge)
        rewards.append(reward)
        details.append(detail)
    if len(set(rewards)) == 1:
        return None
    return {
        "id": row["id"],
        "source": row.get("source") or "anchor",
        "policy_id": row.get("policy_id", ""),
        "label": row["label"],
        "prompt": row["prompt"],
        "tools": json.dumps(row["tools"]),
        "completions": [[message] for message in completions],
        "rewards": rewards,
        "reward_details": details,
    }


def anchor_row(row: dict) -> dict:
    """An anchor group in the policy rows' shape, so every row carries the same keys."""
    return {
        "id": row["id"],
        "source": "anchor",
        "policy_id": "",
        "label": row["label"],
        "prompt": row["prompt"],
        "tools": row["tools"] if isinstance(row["tools"], str) else json.dumps(row["tools"]),
        "completions": row["completions"],
        "rewards": row["rewards"],
        "reward_details": [{} for _ in row["rewards"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DATA_DIR / "rollouts_train.jsonl")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "offline_grpo_train.jsonl")
    parser.add_argument("--length_only_share", type=float, default=LENGTH_ONLY_SHARE)
    parser.add_argument(
        "--anchors",
        type=Path,
        help="scored rows of a general task (GSM8K groups from the When2Call project) appended as anchors",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_completion_tokens", type=int, default=MAX_COMPLETION_TOKENS)
    parser.add_argument("--length_charge", type=float, default=LENGTH_CHARGE, help="0 trains on errors alone")
    args = parser.parse_args()
    configure_logging()
    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in args.rollouts.read_text().splitlines()]
    kept, dropped = [], Counter()
    by_source = {}
    for row in rows:
        scored = score_row(row, args.max_completion_tokens, args.length_charge)
        if scored is None:
            dropped[row.get("source") or "anchor"] += 1
            continue
        length_only = max(scored["rewards"]) - min(scored["rewards"]) < ERROR_SPREAD
        if length_only and rng.random() >= args.length_only_share:
            dropped[(row.get("source") or "anchor") + " (length-only)"] += 1
            continue
        kept.append(scored)
        by_source.setdefault(scored["source"], []).extend(scored["rewards"])
    if args.anchors:
        anchors = [anchor_row(json.loads(line)) for line in args.anchors.read_text().splitlines()]
        anchors = [a for a in anchors if a["label"] == "gsm8k"]
        kept += anchors
        rng.shuffle(kept)
        logger.info("%d anchor groups appended", len(anchors))
    with open(args.output, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    for source, rewards in by_source.items():
        logger.info(
            "%s: %d groups kept, %d dropped (tied or short), %d dropped (length-only), mean reward %.3f, share positive %.2f",
            source,
            sum(r["source"] == source for r in kept),
            dropped[source],
            dropped[source + " (length-only)"],
            statistics.mean(rewards),
            sum(r > 0 for r in rewards) / len(rewards),
        )
    logger.info("%d groups -> %s", len(kept), args.output)


if __name__ == "__main__":
    main()
