"""Recompute an eval report's metrics under the current rules without serving the model again.

A reply with no tool call and no text is re-labelled `no_answer`, which no label matches; everything else keeps the
verdict the report stored. The report is rewritten in place with the new metrics, and the old ones kept under
`metrics_before_rescore` the first time."""

import argparse
import json
import logging
from pathlib import Path

from eval_when2call import NO_ANSWER, metrics
from settings import configure_logging

logger = logging.getLogger(__name__)


def rescore(path: Path) -> dict:
    report = json.loads(path.read_text())
    for item in report["items"]:
        if (
            item.get("call_name") is None
            and not (item.get("text") or "").strip()
            and item["predicted"] not in ("error",)
        ):
            item["predicted"] = NO_ANSWER
    report.setdefault("metrics_before_rescore", report["metrics"])
    report["metrics"] = metrics(report["items"])
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report["metrics"]


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    for path in parser.parse_args().reports:
        result = rescore(path)
        logger.info(f"{path.name}: " + json.dumps({k: v for k, v in result.items() if k != "confusion"}))


if __name__ == "__main__":
    main()
