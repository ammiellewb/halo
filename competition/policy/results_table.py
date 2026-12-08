"""A markdown table of the policy-task results: one row per summarized eval tag, the held-out metrics' means over
repeats and the GSM8K mean, for the submission description and the writeup."""

import argparse
import json
import statistics
from pathlib import Path

from settings import PROJECT_DIR

COLUMNS = (
    ("compile_runnable_rate", "compile runs", "{:.0%}"),
    ("compile_case_accuracy", "compile acc", "{:.3f}"),
    ("compile_mean_tokens", "compile tok", "{:,.0f}"),
    ("apply_accuracy", "apply acc", "{:.3f}"),
    ("apply_macro_f1", "apply F1", "{:.3f}"),
    ("apply_undue_determination_rate", "undue det.", "{:.0%}"),
    ("apply_mean_tokens", "apply tok", "{:,.0f}"),
    ("truncated_rate", "cut off", "{:.1%}"),
)


def gsm8k_mean(results: Path, tag: str) -> float | None:
    family = tag.rsplit("-t1", 1)[0].rsplit("-greedy", 1)[0]
    values = [
        json.loads(p.read_text())["metrics"]["gsm8k_accuracy"]
        for p in results.glob(f"{family}-gsm8k-*.json")
        if ("-t1" in tag) == ("-t1" in p.name)
    ]
    return statistics.mean(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tags", nargs="+", required=True, help="summary tags in row order, e.g. medgemma-base-t1 medgemma-rft1-t1"
    )
    parser.add_argument("--split", default="heldout")
    args = parser.parse_args()
    results = PROJECT_DIR / "results"
    header = "| model | " + " | ".join(label for _, label, _ in COLUMNS) + " | GSM8K |"
    lines = [header, "|" + "---|" * (len(COLUMNS) + 2)]
    for tag in args.tags:
        summary = json.loads((results / f"{tag}-{args.split}-summary.json").read_text())
        cells = [fmt.format(summary[key]["mean"]) if key in summary else "" for key, _, fmt in COLUMNS]
        gsm = gsm8k_mean(results, tag)
        lines.append(
            f"| {tag} | " + " | ".join(cells) + f" | {gsm:.3f} |"
            if gsm is not None
            else f"| {tag} | " + " | ".join(cells) + " | |"
        )
    print("\n".join(lines))  # noqa: T201


if __name__ == "__main__":
    main()
