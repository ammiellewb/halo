"""GSM8K accuracy of a served model from single-sample rollouts of the GSM8K test prompts: boxed-answer match, the
share of replies that ran out of tokens, and the mean reply length."""

import argparse
import json
import logging
import statistics
from pathlib import Path

from score_rollouts import score_anchor
from settings import configure_logging, read_jsonl

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    configure_logging()
    rows = [r for r in read_jsonl(args.rollouts) if r.get("label") == "gsm8k" and r["completions"]]
    verdicts = [score_anchor(r["completions"][0], r["gold_answer"], r["finish_reasons"][0])[0] for r in rows]
    metrics = {
        "n": len(rows),
        "gsm8k_accuracy": round(statistics.mean(verdicts), 4) if verdicts else None,
        "truncated_rate": round(sum(r["finish_reasons"][0] == "length" for r in rows) / len(rows), 4)
        if rows
        else None,
        "mean_completion_tokens": round(statistics.mean(r["usage"][0]["completion_tokens"] for r in rows), 1)
        if rows
        else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"tag": args.tag, "rollouts": str(args.rollouts), "metrics": metrics}, indent=1))
    logger.info("%s: %s", args.tag or args.rollouts.name, json.dumps(metrics))


if __name__ == "__main__":
    main()
