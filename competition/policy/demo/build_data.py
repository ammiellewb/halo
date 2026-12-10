"""Assemble the demo Space's policy file: the held-out CMS policies (public-domain Medicare coverage text) with their
extracted specs and gate cases. Run from competition/policy; writes demo/policies.json."""

import json
from pathlib import Path

from prepare_prompts import SOURCES, load_specs, split_of

KEEP = ("policy_id", "title", "source_url", "domain", "text", "scope", "notes", "fields", "criteria", "cases")


def main() -> None:
    records = [r for r in load_specs(SOURCES, {}) if split_of(r["policy_id"]) == "heldout"]
    records.sort(key=lambda r: r["title"])
    out = Path(__file__).with_name("policies.json")
    out.write_text(json.dumps([{k: r[k] for k in KEEP if k in r} for r in records], ensure_ascii=False))
    print(f"{len(records)} held-out policies -> {out}")  # noqa: T201


if __name__ == "__main__":
    main()
