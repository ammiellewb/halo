"""Turn the extracted specs into rollout prompts for the two tasks. Policies are split by id hash into train and
held-out sets; every held-out policy's cases form the test items. Writes data/prompts_<split>.jsonl in the shape
the rollout generator reads: prompt, tools, label, source, policy_id and the fields the scorer needs."""

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path

from settings import DATA_DIR, configure_logging
from spec import Case, PolicySpec
from tasks import APPLY_TOOLS, build_apply_prompt, build_compile_prompt, target_apply_call

logger = logging.getLogger(__name__)

SOURCES = ("cms_lcd", "cms_ncd")
TRANSFER_SOURCES = ("tau2",)
HELDOUT_SHARE = 0.15
APPLY_CASES_PER_POLICY = 3
COMPILE_HIDDEN_CASES = 8


def split_of(policy_id: str) -> str:
    digest = int(hashlib.sha256(policy_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "heldout" if digest < HELDOUT_SHARE else "train"


def load_specs(sources: tuple[str, ...], verdicts: dict[str, str]) -> list[dict]:
    specs = []
    for source in sources:
        path = DATA_DIR / f"specs_{source}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if verdicts.get(record["policy_id"], "matches") == "matches":
                specs.append(record)
    return specs


def compile_row(record: dict, spec: PolicySpec, cases: list[Case], rng: random.Random) -> dict:
    hidden = rng.sample(cases, min(COMPILE_HIDDEN_CASES, len(cases)))
    return {
        "id": f"{record['policy_id']}-compile",
        "source": "policy_compile",
        "policy_id": record["policy_id"],
        "label": "compile",
        "prompt": build_compile_prompt(spec),
        "tools": [],
        "spec": record,
        "hidden_cases": [case_dict(c) for c in hidden],
    }


def apply_rows(record: dict, spec: PolicySpec, cases: list[Case], rng: random.Random, count: int) -> list[dict]:
    by_decision = {d: [c for c in cases if c.decision == d] for d in ("approve", "deny", "needs_info")}
    picked = []
    for decision in ("approve", "deny", "needs_info"):
        if by_decision[decision]:
            picked.append(rng.choice(by_decision[decision]))
    while len(picked) < count and cases:
        picked.append(rng.choice(cases))
    rows = []
    for i, case in enumerate(picked[:count]):
        rows.append(
            {
                "id": f"{record['policy_id']}-apply-{i}",
                "source": "policy_apply",
                "policy_id": record["policy_id"],
                "label": case.decision,
                "prompt": build_apply_prompt(spec, case, rng),
                "tools": APPLY_TOOLS,
                "case": case_dict(case),
                "target_call": target_apply_call(case),
            }
        )
    return rows


def case_dict(case: Case) -> dict:
    return {
        "values": case.values,
        "decision": case.decision,
        "criterion": case.criterion,
        "missing_field": case.missing_field,
    }


def case_of(data: dict) -> Case:
    return Case(data["values"], data["decision"], data.get("criterion"), data.get("missing_field"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verdicts", help="JSON file of policy_id -> verdict from the review page; a fix or drop excludes the policy"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    configure_logging()
    verdicts = json.loads(Path(args.verdicts).read_text()) if args.verdicts else {}
    rng = random.Random(args.seed)
    rows = {"train": [], "heldout": [], "transfer": []}
    for split_sources, forced in ((SOURCES, None), (TRANSFER_SOURCES, "transfer")):
        for record in load_specs(split_sources, verdicts):
            spec = PolicySpec.from_dict(record)
            cases = [case_of(c) for c in record["cases"]]
            split = forced or split_of(record["policy_id"])
            apply_count = APPLY_CASES_PER_POLICY if split == "train" else len(cases)
            rows[split].append(compile_row(record, spec, cases, rng))
            rows[split] += apply_rows(record, spec, cases, rng, apply_count)
    for split, split_rows in rows.items():
        rng.shuffle(split_rows)
        out = DATA_DIR / f"prompts_{split}.jsonl"
        with open(out, "w") as f:
            for row in split_rows:
                f.write(json.dumps(row) + "\n")
        policies = len({r["policy_id"] for r in split_rows})
        compile_n = sum(r["source"] == "policy_compile" for r in split_rows)
        print(
            f"{split}: {policies} policies, {compile_n} compile prompts, {len(split_rows) - compile_n} apply prompts -> {out}"
        )


if __name__ == "__main__":
    main()
