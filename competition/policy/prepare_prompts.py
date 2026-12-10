"""Turn the extracted specs into rollout prompts for the two tasks. Policies are split by id hash into train and
held-out sets; every held-out policy's cases form the test items. Writes data/prompts_<split>.jsonl in the shape
the rollout generator reads: prompt, tools, label, source, policy_id and the fields the scorer needs."""

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path

from settings import DATA_DIR, configure_logging, read_jsonl
from spec import Case, PolicySpec, SpecError, generate_cases
from tasks import APPLY_TOOLS, build_apply_prompt, build_compile_prompt, target_apply_call, with_distractors

logger = logging.getLogger(__name__)

SOURCES = ("cms_lcd", "cms_ncd")
TRANSFER_SOURCES = ("tau2",)
FRESH_SOURCES = ("fresh",)
HELDOUT_SHARE = 0.15
APPLY_CASES_PER_POLICY = 4
HELDOUT_APPLY_CASES_PER_POLICY = 8
CASES_PER_DECISION = 4
COMPILE_HIDDEN_CASES = 10


def split_of(policy_id: str) -> str:
    digest = int(hashlib.sha256(policy_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "heldout" if digest < HELDOUT_SHARE else "train"


def load_specs(sources: tuple[str, ...], verdicts: dict[str, str]) -> list[dict]:
    specs = []
    for source in sources:
        path = DATA_DIR / f"specs_{source}.jsonl"
        if not path.exists():
            continue
        for record in read_jsonl(path):
            if verdicts.get(record["policy_id"], "matches") == "matches":
                specs.append(record)
    return specs


def compile_row(record: dict, spec: PolicySpec, cases: list[Case], rng: random.Random) -> dict:
    hidden = [
        Case(with_distractors(spec, c.values, rng), c.decision, c.criterion, c.missing_field, c.kind)
        for c in rng.sample(cases, min(COMPILE_HIDDEN_CASES, len(cases)))
    ]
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
    order = [c for c in cases if c.kind == "order"]
    picked = []
    for group in (by_decision["approve"], by_decision["deny"], by_decision["needs_info"], order):
        if group:
            picked.append(rng.choice(group))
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
        "kind": case.kind,
    }


def case_of(data: dict) -> Case:
    return Case(
        data["values"], data["decision"], data.get("criterion"), data.get("missing_field"), data.get("kind", "plain")
    )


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
    rows = {"train": [], "heldout": [], "transfer": [], "fresh": []}
    for split_sources, forced in ((SOURCES, None), (TRANSFER_SOURCES, "transfer"), (FRESH_SOURCES, "fresh")):
        for record in load_specs(split_sources, verdicts):
            spec = PolicySpec.from_dict(record)
            # Fresh cases, not the gate's: these carry threshold values and order cases.
            try:
                cases = generate_cases(spec, random.Random(f"{args.seed}:{record['policy_id']}"), CASES_PER_DECISION)
            except SpecError as e:
                logger.warning("%s: %s; using the gate's cases", record["policy_id"], e)
                cases = [case_of(c) for c in record["cases"]]
            split = forced or split_of(record["policy_id"])
            apply_count = APPLY_CASES_PER_POLICY if split == "train" else HELDOUT_APPLY_CASES_PER_POLICY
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
        logger.info(
            "%s: %d policies, %d compile prompts, %d apply prompts -> %s",
            split,
            policies,
            compile_n,
            len(split_rows) - compile_n,
            out,
        )


if __name__ == "__main__":
    main()
