"""Rejection-sampling fine-tuning rows from scored offline-GRPO groups: for each prompt the best-rewarded completion
(ties broken by brevity), kept only when it is correct, written as one SFT conversation with its tools. A likelihood
objective on the model's own good replies carries no negative update, so it cannot flatten the sampling distribution."""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from score_rollouts import reward_of
from settings import DATA_DIR, configure_logging, read_jsonl

logger = logging.getLogger(__name__)

MIN_REWARD = 0.9


def best_completion(row: dict) -> dict | None:
    """The best-rewarded completion of a scored group (`completions` wrap one message each) or of a raw rollout row
    (scored here, every sampled completion included, so groups whose rewards tied are not lost)."""
    if "rewards" in row:
        pairs = [
            (reward, completion[0]) for reward, completion in zip(row["rewards"], row["completions"], strict=True)
        ]
    else:
        pairs = [
            (reward_of(row, message, finish, 0, length_charge=0.0)[0], message)
            for message, finish in zip(row["completions"], row["finish_reasons"], strict=True)
        ]
    ranked = sorted(pairs, key=lambda pair: (-pair[0], len(json.dumps(pair[1]))))
    reward, completion = ranked[0]
    return completion if reward >= MIN_REWARD else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, nargs="+", required=True, help="scored offline-GRPO rows or raw rollouts")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "sft_train.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    configure_logging()
    kept, dropped = [], Counter()
    for row in (r for path in args.rows for r in read_jsonl(path)):
        message = best_completion(row)
        if message is None:
            dropped[row.get("source") or "anchor"] += 1
            continue
        row.setdefault("source", "anchor")
        tools = row["tools"] if isinstance(row["tools"], list) else json.loads(row["tools"])
        kept.append({"id": row["id"], "source": row["source"], "prompt": [*row["prompt"], message], "tools": tools})
    random.Random(args.seed).shuffle(kept)
    with open(args.output, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    logger.info(
        "%d rows kept %s; dropped (no correct completion) %s -> %s",
        len(kept),
        dict(Counter(r["source"] for r in kept)),
        dict(dropped),
        args.output,
    )


if __name__ == "__main__":
    main()
