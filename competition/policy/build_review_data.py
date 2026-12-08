"""Bundle the extracted specs into data/review/specs.json for the review page, cases included, newest sources first."""

import json
import random

from settings import DATA_DIR

SOURCES = ("cms_lcd", "cms_ncd", "tau2")
REVIEW_CASES = 3


def main() -> None:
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
                    "review_cases": picked[:REVIEW_CASES],
                }
            )
    out = DATA_DIR / "review/specs.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(bundle))
    print(len(bundle), "specs ->", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
