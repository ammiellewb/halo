"""Extract a structured criteria spec from each policy text with a strong open model, validate it against the spec
model, generate labeled cases from it, and keep it only when the same model, reading the text alone, agrees with the
generated labels. Writes data/specs_<source>.jsonl; rejected policies go to data/specs_<source>_rejected.jsonl."""

import argparse
import asyncio
import json
import logging
import random
import traceback

from settings import DATA_DIR, EXTRACTOR_MODEL, api_client, configure_logging
from spec import Case, PolicySpec, SpecError, generate_cases

logger = logging.getLogger(__name__)

CONCURRENCY = 8
GATE_CASES = 6
GATE_MIN_AGREEMENT = 5
CASES_PER_DECISION = 4

EXTRACTION_PROMPT = """You turn a coverage policy or service procedure into a precise, checkable criteria spec.

Read the policy below. Choose ONE requested item, service or action the policy sets explicit conditions for (if the
policy covers several, pick the one with the clearest and most numerous conditions). Then write a JSON object with:

- "scope": one sentence naming the requested item/service/action the spec decides, as a request would state it.
- "fields": 4 to 9 facts a request record would carry, each {{"name": lowercase_identifier, "type": one of
  "bool" | "number" | "enum" | "string" | "date", "description": short plain description, "enum_values": [..] for
  enum only, "unit": "" or the unit for numbers}}. Fields are facts about the patient/customer/request, never the
  decision itself.
- "criteria": 3 to 7 conditions, in the order the policy states them, each {{"id": short_snake_case, "text": the
  condition as the policy states it (quote or close paraphrase), "predicate": a Python boolean expression over the
  field names using only comparisons (<, <=, ==, !=, >=, >, in, not in), and/or/not, numbers, quoted strings,
  true/false as True/False and tuples of literals, "kind": "required" or "exclusion"}}. A "required" criterion
  must hold for approval; an "exclusion" criterion denies when it holds (contraindications, excluded uses).
  When the policy lists alternative indications of which ANY ONE qualifies, encode them as ONE criterion joined
  with `or`, never as separate required criteria. Every field must be read by at least one criterion. Do not
  encode the same condition twice, and do not add an exclusion that merely negates a required criterion.
- "notes": anything a reviewer should know about what you left out.

Only conditions the text states. If the policy gives no checkable conditions for any item, return {{"scope": null}}.
Return only the JSON object.

POLICY TITLE: {title}

POLICY TEXT:
{text}"""

REPAIR_PROMPT = """Your spec was rejected by the validator with this error:

{error}

Return the corrected JSON object only."""

GATE_PROMPT = """You are a careful reviewer applying a policy to requests. Read the policy, then decide each request
record below. For every request answer one of:
- "approve": the policy's conditions for the requested item are all met,
- "deny": a stated condition is not met or an exclusion applies,
- "needs_info": a fact the decision depends on is absent from the record, and name that fact's field.

Decide strictly from the record: do not assume facts it does not state. If a condition cannot be checked because a
fact is missing while every earlier condition is met, the answer is needs_info for that fact.

POLICY TITLE: {title}

POLICY TEXT:
{text}

REQUEST: {scope}

RECORD FIELDS (name: description):
{schema}

REQUESTS:
{records}

Return a JSON object {{"decisions": [{{"id": <request id>, "decision": "approve"|"deny"|"needs_info",
"missing_field": <field name or null>}}, ...]}} and nothing else."""


def _record(spec: PolicySpec, case: Case) -> str:
    lines = []
    for f in spec.fields:
        if f.name in case.values:
            value = case.values[f.name]
            if f.type == "bool":
                value = "yes" if value else "no"
            unit = f" {f.unit}" if f.unit and f.type == "number" else ""
            lines.append(f"  {f.name}: {value}{unit}")
    return "\n".join(lines)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.partition("\n")[2].rpartition("```")[0]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("reply holds no JSON object")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    return data


async def _chat(client, messages: list[dict], max_tokens: int) -> str:
    # max_tokens covers the reasoning tokens too on the OpenAI-compatible routers.
    response = await client.chat.completions.create(
        model=EXTRACTOR_MODEL, messages=messages, temperature=0.2, max_tokens=max_tokens, reasoning_effort="medium"
    )
    if not response.choices:
        raise ValueError("empty reply")
    return response.choices[0].message.content or ""


async def extract(client, policy: dict, rng: random.Random) -> tuple[dict | None, str]:
    """Returns (record, reason). The record holds the spec, its cases and the gate agreement; reason explains a None."""
    messages = [{"role": "user", "content": EXTRACTION_PROMPT.format(title=policy["title"], text=policy["text"])}]
    spec = cases = None
    error = ""
    for attempt in range(2):
        reply = await _chat(client, messages, max_tokens=12000)
        try:
            data = _parse_json(reply)
            if not data.get("scope"):
                return None, "no checkable conditions"
            spec = PolicySpec.from_dict(
                {
                    **policy,
                    "fields": data["fields"],
                    "criteria": data["criteria"],
                    "scope": data["scope"],
                    "notes": data.get("notes", ""),
                }
            )
            cases = generate_cases(spec, rng, CASES_PER_DECISION)
            scope = data["scope"]
            break
        except (ValueError, KeyError, TypeError, SpecError) as e:
            error = f"{type(e).__name__}: {e}"
            if attempt == 1:
                return None, f"invalid spec: {error}"
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": REPAIR_PROMPT.format(error=error)},
            ]
    gate_cases = rng.sample(cases, min(GATE_CASES, len(cases)))
    records = "\n".join(f"Request {i + 1}:\n" + _record(spec, c) for i, c in enumerate(gate_cases))
    schema = "\n".join(f"  {f.name}: {f.description}" for f in spec.fields)
    reply = await _chat(
        client,
        [
            {
                "role": "user",
                "content": GATE_PROMPT.format(
                    title=policy["title"], text=policy["text"], scope=scope, schema=schema, records=records
                ),
            }
        ],
        max_tokens=8000,
    )
    try:
        decisions = {int(d["id"]): d for d in _parse_json(reply)["decisions"]}
    except (ValueError, KeyError, TypeError):
        return None, f"gate reply unreadable: {reply[:200]!r}"
    agreed = 0
    for i, case in enumerate(gate_cases):
        d = decisions.get(i + 1, {})
        same = d.get("decision") == case.decision and (
            case.decision != "needs_info" or d.get("missing_field") == case.missing_field
        )
        agreed += same
    if agreed < min(GATE_MIN_AGREEMENT, len(gate_cases) - 1):
        expected = [(c.decision, c.criterion, c.missing_field) for c in gate_cases]
        got = [
            (decisions.get(i + 1, {}).get("decision"), decisions.get(i + 1, {}).get("missing_field"))
            for i in range(len(gate_cases))
        ]
        return None, f"gate agreement {agreed}/{len(gate_cases)}; expected {expected}; gate {got}"
    return {
        **spec.to_dict(),
        "cases": [
            {"values": c.values, "decision": c.decision, "criterion": c.criterion, "missing_field": c.missing_field}
            for c in cases
        ],
        "gate_agreement": f"{agreed}/{len(gate_cases)}",
    }, "ok"


async def run(source: str, limit: int | None, seed: int) -> None:
    policies = [json.loads(line) for line in (DATA_DIR / f"policies_{source}.jsonl").read_text().splitlines()]
    out = DATA_DIR / f"specs_{source}.jsonl"
    rejected_out = DATA_DIR / f"specs_{source}_rejected.jsonl"
    done = set()
    for path in (out, rejected_out):
        if path.exists():
            done |= {json.loads(line)["policy_id"] for line in path.read_text().splitlines()}
    todo = [p for p in policies if p["policy_id"] not in done][:limit]
    logger.info("%s: %d policies, %d done, %d to extract", source, len(policies), len(done), len(todo))
    client = api_client()
    semaphore = asyncio.Semaphore(CONCURRENCY)
    counts = {"ok": 0, "rejected": 0}

    async def one(policy: dict, index: int) -> None:
        async with semaphore:
            try:
                record, reason = await extract(client, policy, random.Random(f"{seed}:{policy['policy_id']}"))
            except Exception as e:  # noqa: BLE001 - one policy's API failure must not stop the batch
                where = traceback.format_exc().strip().splitlines()[-3].strip()
                record, reason = None, f"error: {type(e).__name__}: {str(e)[:120]} at {where}"
        if record:
            counts["ok"] += 1
            with open(out, "a") as f:
                f.write(json.dumps(record) + "\n")
        else:
            counts["rejected"] += 1
            with open(rejected_out, "a") as f:
                f.write(json.dumps({"policy_id": policy["policy_id"], "reason": reason}) + "\n")
        if (index + 1) % 25 == 0:
            logger.info("%d/%d done: %s", index + 1, len(todo), counts)

    await asyncio.gather(*(one(p, i) for i, p in enumerate(todo)))
    logger.info("finished: %s", counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    configure_logging()
    asyncio.run(run(args.source, args.limit, args.seed))


if __name__ == "__main__":
    main()
