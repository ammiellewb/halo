"""Preference pairs from scored rollouts: per prompt, the shortest correct completion against a wrong one, with the
prompt's tools. A pair teaches the move itself (asking instead of deciding, finishing a checker); prompts with no
correct or no wrong sample contribute nothing."""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from score_rollouts import reward_of
from settings import DATA_DIR, configure_logging, read_jsonl

logger = logging.getLogger(__name__)

CHOSEN_MIN = 0.9
REJECTED_MAX = 0.5
REJECTED_MAX_TOKENS = 3500


def is_undue_determination(row: dict, message: dict) -> bool:
    """An apply reply that recorded a determination on a case whose needed fact was missing."""
    calls = message.get("tool_calls") or []
    return (
        row.get("source") == "policy_apply"
        and row["label"] == "needs_info"
        and bool(calls)
        and calls[0].get("function", {}).get("name") == "record_determination"
    )


def pair_of(row: dict, undue_only: bool = False) -> tuple[dict, dict] | None:
    scored = []
    for message, finish, use in zip(row["completions"], row["finish_reasons"], row["usage"], strict=True):
        reward = reward_of(row, message, finish, 0, length_charge=0.0)[0]
        scored.append((reward, message, finish, use["completion_tokens"]))
    chosen = sorted((s for s in scored if s[0] >= CHOSEN_MIN), key=lambda s: s[3])
    rejected = [s for s in scored if s[0] <= REJECTED_MAX and s[3] <= REJECTED_MAX_TOKENS]
    if undue_only:
        rejected = [s for s in rejected if is_undue_determination(row, s[1])]
    if not chosen or not rejected:
        return None
    # The wrong reply that finished is the sharper lesson; a cut-off one is a lesson about length instead.
    rejected.sort(key=lambda s: (s[2] == "length", -s[3]))
    return chosen[0][1], rejected[0][1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, nargs="+", required=True, help="raw rollouts")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "dpo_train.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--undue_only", action="store_true", help="pairs whose rejected reply decided on a missing-fact case"
    )
    args = parser.parse_args()
    configure_logging()
    pairs, skipped = [], Counter()
    for row in (r for path in args.rows for r in read_jsonl(path)):
        source = row.get("source") or "anchor"
        pair = pair_of(row, args.undue_only)
        if pair is None:
            skipped[source] += 1
            continue
        tools = row["tools"] if isinstance(row["tools"], list) else json.loads(row["tools"])
        pairs.append(
            {
                "id": row["id"],
                "source": source,
                "prompt": row["prompt"],
                "chosen": [pair[0]],
                "rejected": [pair[1]],
                "tools": tools,
            }
        )
    random.Random(args.seed).shuffle(pairs)
    with open(args.output, "w") as f:
        for row in pairs:
            f.write(json.dumps(row) + "\n")
    logger.info(
        "%d pairs %s; prompts without a pair %s -> %s",
        len(pairs),
        dict(Counter(p["source"] for p in pairs)),
        dict(skipped),
        args.output,
    )


if __name__ == "__main__":
    main()
