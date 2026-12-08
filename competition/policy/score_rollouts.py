"""Score sampled completions for the policy tasks and write Halo offline-GRPO rows: prompt, tools, one message per
completion and a reward per completion. Compile completions run against the prompt's hidden cases in a sandbox;
apply completions are checked against the case's target call. Groups whose rewards all tie carry no signal and are
dropped."""

import argparse
import json
import logging
import statistics
from collections import Counter
from pathlib import Path

from prepare_prompts import case_of
from score import LENGTH_BUDGET_TOKENS, LENGTH_CHARGE, length_factor, score_apply, score_compile
from settings import DATA_DIR, configure_logging
from spec import PolicySpec

logger = logging.getLogger(__name__)

ROW_KEYS = ("id", "source", "policy_id", "label", "prompt", "tools", "completions", "rewards", "reward_details")


def reward_of(row: dict, message: dict, finish_reason: str, tokens: int) -> tuple[float, dict]:
    if row["source"] == "policy_compile":
        spec = PolicySpec.from_dict(row["spec"])
        cases = [case_of(c) for c in row["hidden_cases"]]
        base, details = score_compile(message.get("content") or "", spec, cases, finish_reason)
    else:
        base, details = score_apply(message, case_of(row["case"]), finish_reason)
    reward = base * length_factor(tokens, LENGTH_BUDGET_TOKENS, LENGTH_CHARGE) if base > 0 else base
    return round(reward, 4), details


def score_row(row: dict) -> dict | None:
    completions = row["completions"]
    if len(completions) < 2:
        return None
    usage = row.get("usage") or [{}] * len(completions)
    rewards, details = [], []
    for message, finish, use in zip(completions, row["finish_reasons"], usage, strict=True):
        reward, detail = reward_of(row, message, finish, (use or {}).get("completion_tokens", 0))
        rewards.append(reward)
        details.append(detail)
    if len(set(rewards)) == 1:
        return None
    return {
        "id": row["id"],
        "source": row["source"],
        "policy_id": row["policy_id"],
        "label": row["label"],
        "prompt": row["prompt"],
        "tools": json.dumps(row["tools"]),
        "completions": [[message] for message in completions],
        "rewards": rewards,
        "reward_details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DATA_DIR / "rollouts_train.jsonl")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "offline_grpo_train.jsonl")
    args = parser.parse_args()
    configure_logging()
    rows = [json.loads(line) for line in args.rollouts.read_text().splitlines()]
    kept, dropped = [], Counter()
    by_source = {}
    for row in rows:
        scored = score_row(row)
        if scored is None:
            dropped[row["source"]] += 1
            continue
        kept.append(scored)
        by_source.setdefault(row["source"], []).extend(scored["rewards"])
    with open(args.output, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    for source, rewards in by_source.items():
        logger.info(
            "%s: %d groups kept, %d dropped (tied or short), mean reward %.3f, share positive %.2f",
            source,
            sum(r["source"] == source for r in kept),
            dropped[source],
            statistics.mean(rewards),
            sum(r > 0 for r in rewards) / len(rewards),
        )
    logger.info("%d groups -> %s", len(kept), args.output)


if __name__ == "__main__":
    main()
