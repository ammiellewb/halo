"""Metrics for a served model on the policy tasks, from greedy single-sample rollouts of a prompt file: the compile
task's case accuracy and runnable share, the apply task's accuracy, macro-F1 and undue determinations, and the token
cost of each. Writes a JSON report with every item's verdict beside the metrics."""

import argparse
import json
import logging
import statistics
from collections import Counter
from pathlib import Path

from score_rollouts import reward_of
from settings import configure_logging

logger = logging.getLogger(__name__)

DECISIONS = ("approve", "deny", "needs_info")


def macro_f1(pairs: list[tuple[str, str]]) -> float:
    scores = []
    for label in DECISIONS:
        tp = sum(1 for g, p in pairs if g == label and p == label)
        fp = sum(1 for g, p in pairs if g != label and p == label)
        fn = sum(1 for g, p in pairs if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return statistics.mean(scores)


def predicted_decision(details: dict) -> str:
    """The apply task's predicted move: the recorded decision, needs_info for a request, else `none`."""
    if details.get("tool") == "request_additional_info":
        return "needs_info"
    if details.get("tool") == "record_determination":
        return details.get("decision") or "none"
    return "none"


def read_rows(path: Path) -> list[dict]:
    """The file's rows; a line that does not parse is skipped with a warning rather than failing the report."""
    rows = []
    for number, line in enumerate(path.read_text().split("\n"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            logger.warning("%s line %d skipped: %s", path.name, number, e)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True, help="single-sample greedy rollouts of a prompt file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    configure_logging()
    rows = read_rows(args.rollouts)
    items, compile_acc, compile_runs, apply_pairs, undue, tokens = (
        [],
        [],
        [],
        [],
        0,
        {"policy_compile": [], "policy_apply": []},
    )
    for row in rows:
        if not row["completions"] or row.get("source") not in tokens:
            continue
        message, finish = row["completions"][0], row["finish_reasons"][0]
        used = (row.get("usage") or [{}])[0].get("completion_tokens", 0)
        reward, details = reward_of(row, message, finish, used)
        tokens[row["source"]].append(used)
        if row["source"] == "policy_compile":
            verdicts = details.get("verdicts") or []
            compile_runs.append(details.get("error") is None and bool(verdicts))
            compile_acc.append(statistics.mean(verdicts) if verdicts else 0.0)
        else:
            predicted = predicted_decision(details)
            apply_pairs.append((row["label"], predicted))
            undue += row["label"] == "needs_info" and details.get("tool") == "record_determination"
        items.append(
            {
                "id": row["id"],
                "source": row["source"],
                "label": row["label"],
                "reward": reward,
                "finish_reason": finish,
                "details": details,
            }
        )
    metrics = {
        "n_compile": len(compile_acc),
        "compile_case_accuracy": round(statistics.mean(compile_acc), 4) if compile_acc else None,
        "compile_runnable_rate": round(statistics.mean(compile_runs), 4) if compile_runs else None,
        "compile_mean_tokens": round(statistics.mean(tokens["policy_compile"]), 1)
        if tokens["policy_compile"]
        else None,
        "n_apply": len(apply_pairs),
        "apply_accuracy": round(sum(g == p for g, p in apply_pairs) / len(apply_pairs), 4) if apply_pairs else None,
        "apply_macro_f1": round(macro_f1(apply_pairs), 4) if apply_pairs else None,
        "apply_undue_determination_rate": round(undue / sum(g == "needs_info" for g, _ in apply_pairs), 4)
        if any(g == "needs_info" for g, _ in apply_pairs)
        else None,
        "apply_mean_tokens": round(statistics.mean(tokens["policy_apply"]), 1) if tokens["policy_apply"] else None,
        "apply_confusion": {g: dict(Counter(p for gg, p in apply_pairs if gg == g)) for g in DECISIONS},
        "truncated_rate": round(sum(i["finish_reason"] == "length" for i in items) / len(items), 4) if items else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"tag": args.tag, "rollouts": str(args.rollouts), "metrics": metrics, "items": items}, indent=1)
    )
    logger.info(
        "%s: %s",
        args.tag or args.rollouts.name,
        json.dumps({k: v for k, v in metrics.items() if k != "apply_confusion"}),
    )


if __name__ == "__main__":
    main()
