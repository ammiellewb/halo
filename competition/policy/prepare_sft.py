"""Rejection-sampling fine-tuning rows from scored offline-GRPO groups: for each prompt the best-rewarded completion
(ties broken by brevity), kept only when it is correct, written as one SFT conversation with its tools. A likelihood
objective on the model's own good replies carries no negative update, so it cannot flatten the sampling distribution."""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from settings import DATA_DIR, configure_logging, read_jsonl

logger = logging.getLogger(__name__)

MIN_REWARD = 0.9


def best_completion(row: dict) -> dict | None:
    ranked = sorted(
        zip(row["rewards"], row["completions"], strict=True),
        key=lambda pair: (-pair[0], len(json.dumps(pair[1]))),
    )
    reward, completion = ranked[0]
    return completion[0] if reward >= MIN_REWARD else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="scored offline-GRPO rows")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "sft_train.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    configure_logging()
    kept, dropped = [], Counter()
    for row in read_jsonl(args.rows):
        message = best_completion(row)
        if message is None:
            dropped[row["source"]] += 1
            continue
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
