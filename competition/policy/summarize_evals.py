"""Split a serve job's repeated eval rollouts into the held-out and transfer sets, write one report per repeat and
split under results/, and print each metric's mean and spread over the repeats."""

import argparse
import json
import logging
import statistics
import subprocess
import sys
from pathlib import Path

from report_policy import read_rows
from settings import PROJECT_DIR, configure_logging

logger = logging.getLogger(__name__)

METRICS = (
    "compile_case_accuracy",
    "compile_runnable_rate",
    "compile_mean_tokens",
    "apply_accuracy",
    "apply_macro_f1",
    "apply_undue_determination_rate",
    "apply_mean_tokens",
    "truncated_rate",
)
SPLITS = {
    "heldout": lambda r: not r["policy_id"].startswith(("tau2", "wa-")),
    "transfer": lambda r: r["policy_id"].startswith("tau2"),
    "fresh": lambda r: r["policy_id"].startswith("wa-"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True, help="one eval rollouts file per repeat")
    parser.add_argument("--tag", required=True, help="results file prefix, e.g. gptoss-v3-t1")
    args = parser.parse_args()
    configure_logging()
    results = PROJECT_DIR / "results"
    results.mkdir(exist_ok=True)
    per_split: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for repeat, path in enumerate(args.rollouts):
        rows = read_rows(path)
        for split, keep in SPLITS.items():
            split_path = path.with_name(f"{path.stem}_{split}.jsonl")
            split_path.write_text("".join(json.dumps(r) + "\n" for r in rows if keep(r)))
            report = results / f"{args.tag}-{split}-rep{repeat}.json"
            subprocess.run(
                [sys.executable, str(PROJECT_DIR / "report_policy.py"), "--rollouts", str(split_path), "--output", str(report), "--tag", report.stem],
                check=True,
                capture_output=True,
            )  # fmt: skip
            per_split[split].append(json.loads(report.read_text())["metrics"])
    for split, reports in per_split.items():
        summary = {}
        for key in METRICS:
            values = [m[key] for m in reports if m.get(key) is not None]
            if values:
                summary[key] = {
                    "mean": round(statistics.mean(values), 4),
                    "min": min(values),
                    "max": max(values),
                    "n": len(values),
                }
        (results / f"{args.tag}-{split}-summary.json").write_text(json.dumps(summary, indent=1))
        logger.info("%s %s: %s", args.tag, split, {k: v["mean"] for k, v in summary.items()})


if __name__ == "__main__":
    main()
