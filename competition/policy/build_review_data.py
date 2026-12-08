"""Bundle the extracted specs into data/review/specs.json for the review page, cases included, newest sources first."""

import json
import logging
import random

from prepare_prompts import split_of
from settings import DATA_DIR, configure_logging

logger = logging.getLogger(__name__)

SOURCES = ("cms_lcd", "cms_ncd", "tau2")
REVIEW_CASES = 3


def main() -> None:
    configure_logging()
    rng = random.Random(0)
    bundle = []
    for source in SOURCES:
        path = DATA_DIR / f"specs_{source}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            spec = json.loads(line)
            cases = spec["cases"]
            picked = [
                c
                for d in ("approve", "deny", "needs_info")
                for c in rng.sample([x for x in cases if x["decision"] == d] or [None], 1)
                if c
            ]
            bundle.append(
                {
                    **{k: v for k, v in spec.items() if k != "cases"},
                    "source": source,
                    "split": "transfer" if source == "tau2" else split_of(spec["policy_id"]),
                    "review_cases": picked[:REVIEW_CASES],
                }
            )
    # Held-out and transfer policies first: their verdicts define the test set.
    bundle.sort(key=lambda s: {"heldout": 0, "transfer": 1}.get(s["split"], 2))
    out = DATA_DIR / "review/specs.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(bundle))
    logger.info("%d specs -> %s (%.1f MB)", len(bundle), out, out.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
