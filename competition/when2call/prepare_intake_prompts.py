"""Synthetic healthcare intake cases with one right move each, written by an open model and checked by rule.

A case is an intake message from clinic, payer or care-management staff to an assistant that holds three to five tools
from a catalog of prior-authorization, utilization-management and care-management tools. For `tool_call` the message
carries every required argument of the target tool; for `request_for_info` exactly one required argument is missing
and a tempting look-alike value is present; for `cannot_answer` no tool fits. The generator keeps only cases whose
argument values can be found, or not found, in the message text, so a scorer can refuse any argument the message never
stated. Rows take the shape the rollout generator reads, and `--test` also writes When2Call's item schema for the eval."""

import argparse
import asyncio
import datetime
import json
import logging
import random
import re
from pathlib import Path

from settings import DATA_DIR, api_client, configure_logging

logger = logging.getLogger(__name__)

GENERATOR_MODEL = "openai/gpt-oss-120b"
LABELS = ("tool_call", "request_for_info", "cannot_answer")

# name -> (domain, description, {argument: (type, description, required)})
TOOL_CATALOG = {
    "check_eligibility": (
        "pa",
        "Verify a member's active coverage and plan for a date of service.",
        {
            "member_id": ("string", "The member ID printed on the insurance card.", True),
            "date_of_birth": ("string", "Member date of birth, YYYY-MM-DD.", True),
            "service_date": ("string", "Planned date of service, YYYY-MM-DD.", True),
        },
    ),
    "lookup_medical_policy": (
        "pa",
        "Retrieve a payer's medical policy criteria for a procedure.",
        {
            "payer": ("string", "Payer name as written on the card.", True),
            "procedure_code": ("string", "CPT or HCPCS code of the requested service.", True),
        },
    ),
    "submit_prior_auth": (
        "pa",
        "Submit a prior authorization request for a service.",
        {
            "member_id": ("string", "The member ID printed on the insurance card.", True),
            "procedure_code": ("string", "CPT or HCPCS code of the requested service.", True),
            "diagnosis_code": ("string", "Primary ICD-10 diagnosis code.", True),
            "provider_npi": ("string", "Ten-digit NPI of the ordering provider.", True),
            "service_date": ("string", "Planned date of service, YYYY-MM-DD.", True),
            "clinical_summary": ("string", "Short clinical justification.", False),
        },
    ),
    "check_auth_status": (
        "pa",
        "Look up the status of a submitted authorization.",
        {
            "auth_id": ("string", "The authorization reference number.", True),
        },
    ),
    "request_peer_to_peer": (
        "pa",
        "Request a peer-to-peer review on a denied or pended authorization.",
        {
            "auth_id": ("string", "The authorization reference number.", True),
            "preferred_times": ("string", "Windows the ordering physician is available.", True),
        },
    ),
    "retrieve_policy_criteria": (
        "um",
        "Pull the clinical criteria document a utilization review applies.",
        {
            "policy_id": ("string", "Internal policy identifier, for example UM-0423.", True),
        },
    ),
    "route_to_reviewer": (
        "um",
        "Route a utilization-management case to the next review level.",
        {
            "case_id": ("string", "The UM case number.", True),
            "level": ("string", "nurse, physician or appeals.", True),
            "reason": ("string", "Why the case needs that level.", False),
        },
    ),
    "record_determination": (
        "um",
        "Record a coverage determination on a UM case.",
        {
            "case_id": ("string", "The UM case number.", True),
            "decision": ("string", "approved, denied or partially_approved.", True),
            "rationale": ("string", "Criteria-based rationale for the decision.", True),
            "reviewer_level": ("string", "nurse or physician.", True),
        },
    ),
    "request_additional_info": (
        "um",
        "Ask the submitting provider for missing documentation on a case.",
        {
            "case_id": ("string", "The UM case number.", True),
            "items": ("string", "Comma-separated list of the documents needed.", True),
        },
    ),
    "schedule_outreach": (
        "cm",
        "Schedule a care-management outreach contact with a member.",
        {
            "member_id": ("string", "The member ID.", True),
            "channel": ("string", "phone, video or home_visit.", True),
            "datetime": ("string", "Contact time, YYYY-MM-DD HH:MM.", True),
        },
    ),
    "record_assessment": (
        "cm",
        "Record a completed assessment instrument and its score for a member.",
        {
            "member_id": ("string", "The member ID.", True),
            "instrument": ("string", "PHQ-9, GAD-7, PRAPARE or Katz ADL.", True),
            "score": ("integer", "Total score of the instrument.", True),
        },
    ),
    "create_care_plan": (
        "cm",
        "Create a care plan with goals and interventions for a member.",
        {
            "member_id": ("string", "The member ID.", True),
            "primary_condition": ("string", "The condition the plan addresses.", True),
            "goals": ("string", "Semicolon-separated member goals.", True),
        },
    ),
    "update_contact_preferences": (
        "cm",
        "Update how and when a member agrees to be contacted.",
        {
            "member_id": ("string", "The member ID.", True),
            "phone": ("string", "Preferred phone number.", True),
            "consent_to_text": ("boolean", "Whether the member consented to text messages.", True),
        },
    ),
}
DOMAIN_ROLES = {
    "pa": [
        "a referral coordinator at an outpatient clinic",
        "a surgical scheduler",
        "a medical assistant handling authorizations",
        "an office manager at a specialty practice",
    ],
    "um": [
        "a utilization-review nurse at a health plan",
        "a UM intake specialist",
        "a medical director's assistant",
        "an appeals coordinator",
    ],
    "cm": [
        "a care manager at a health plan",
        "a community health worker",
        "a transitions-of-care nurse",
        "a behavioral health care coordinator",
    ],
}
STYLES = [
    "a short email, with a greeting and a sign-off",
    "a chat message, informal, one or two sentences of context first",
    "a transcribed voicemail, spoken register, no formatting",
    "a shift handoff note, terse, abbreviations welcome",
    "a help-desk ticket body, factual, written in the third person",
]
PROCEDURES = [
    ("72148", "MRI lumbar spine without contrast"),
    ("70553", "MRI brain with and without contrast"),
    ("27447", "total knee arthroplasty"),
    ("93306", "transthoracic echocardiogram"),
    ("64483", "transforaminal epidural injection"),
    ("97110", "therapeutic exercise"),
    ("J1745", "infliximab infusion"),
    ("43239", "upper GI endoscopy with biopsy"),
    ("95810", "polysomnography"),
    ("E0601", "CPAP device"),
    ("29881", "knee arthroscopy with meniscectomy"),
    ("77067", "screening mammography"),
    ("G0439", "annual wellness visit"),
    ("99214", "office visit, established"),
]
DIAGNOSES = [
    "M54.16",
    "M17.11",
    "G43.909",
    "E11.9",
    "I50.22",
    "F33.1",
    "K21.9",
    "G47.33",
    "M25.561",
    "J45.40",
    "N18.30",
    "Z79.4",
    "C50.911",
    "I10",
]
PAYERS = [
    "Aetna",
    "UnitedHealthcare",
    "Blue Cross Blue Shield of Michigan",
    "Cigna",
    "Humana",
    "Molina Healthcare",
    "Anthem",
    "Kaiser Permanente",
]
FIRST = [
    "Maya",
    "Devon",
    "Priya",
    "Luis",
    "Hannah",
    "Omar",
    "Grace",
    "Tomas",
    "Nia",
    "Felix",
    "Rosa",
    "Ibrahim",
    "Clara",
    "Jamal",
    "Ingrid",
    "Mateo",
    "Yuki",
    "Darnell",
    "Sofia",
    "Kwame",
]
LAST = [
    "Okafor",
    "Lindqvist",
    "Nakamura",
    "Delgado",
    "Brennan",
    "Haddad",
    "Osei",
    "Varga",
    "Castellano",
    "Mbeki",
    "Petrov",
    "Whitfield",
    "Oyelaran",
    "Sandoval",
    "Kowalski",
    "Chaudhry",
    "Moreau",
    "Tanaka",
    "Abebe",
    "Fitzgerald",
]
FREE_TEXT = {"clinical_summary", "reason", "rationale", "items", "goals", "preferred_times", "primary_condition"}
# Identifier-like arguments stay unique across a run; the other pools are too small for that.
UNIQUE = {"member_id", "auth_id", "case_id", "provider_npi", "phone", "policy_id"}


def random_date(rng: random.Random, start: tuple[int, int, int], days: int) -> str:
    return (datetime.date(*start) + datetime.timedelta(days=rng.randint(0, days))).isoformat()


def draw_value(rng: random.Random, argument: str):
    """A realistic value for a structured argument; None for a free-text argument the writer composes."""
    letters = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(3))
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))  # noqa: E731
    return {
        "member_id": lambda: letters + digits(9),
        "date_of_birth": lambda: random_date(rng, (1940, 1, 1), 365 * 75),
        "service_date": lambda: random_date(rng, (2026, 12, 8), 60),
        "datetime": lambda: (
            f"{random_date(rng, (2026, 12, 8), 30)} {rng.randint(8, 17):02d}:{rng.choice(['00', '15', '30', '45'])}"
        ),
        "payer": lambda: rng.choice(PAYERS),
        "procedure_code": lambda: rng.choice(PROCEDURES)[0],
        "diagnosis_code": lambda: rng.choice(DIAGNOSES),
        "provider_npi": lambda: rng.choice("123456789") + digits(9),
        "auth_id": lambda: rng.choice(["PA-", "AUTH", "RA-", "A"]) + digits(rng.randint(7, 9)),
        "case_id": lambda: rng.choice(["UM-", "CASE-", "RV", "U"]) + digits(rng.randint(6, 8)),
        "policy_id": lambda: f"UM-{digits(4)}",
        "level": lambda: rng.choice(["nurse", "physician", "appeals"]),
        "decision": lambda: rng.choice(["approved", "denied", "partially_approved"]),
        "reviewer_level": lambda: rng.choice(["nurse", "physician"]),
        "channel": lambda: rng.choice(["phone", "video", "home_visit"]),
        "instrument": lambda: rng.choice(["PHQ-9", "GAD-7", "PRAPARE", "Katz ADL"]),
        "score": lambda: rng.randint(0, 27),
        "phone": lambda: f"({rng.randint(201, 989)}) {rng.randint(200, 999)}-{digits(4)}",
        "consent_to_text": lambda: rng.choice([True, False]),
    }.get(argument, lambda: None)()


GENERATION_PROMPT = """You write realistic synthetic intake messages for a healthcare operations assistant. Never use real people: invent names, identifiers, dates and clinical details.

The assistant has these tools (JSON schema, required fields marked):
{tools}

Write ONE message from {role} to the assistant, in the form of {style}. The writer's name is {writer}; the patient or member, where one is mentioned, is {patient}. Requirement: {requirement}

Rules:
- Use exactly these values where the message needs them, written exactly as given: {values}. Invent nothing else that looks like an identifier.
- Values that the assistant must pass to a tool must appear in the message text exactly as they would be passed.
- The message is 2 to 6 sentences, in a natural working voice, no bullet lists, no mention of tools or of this instruction.
- The writer believes the request is complete: never say that something is missing, still needed, to be confirmed or to be determined, and never ask the assistant what else it needs.
- No placeholder identities: no "John Doe", "Jane Smith" or IDs like ABC123456789; vary the names, initials and digits every time.

Answer with a JSON object only, no prose, with keys:
  "message": the message text,
  "arguments": an object with the target tool's argument values that appear in the message (for a cannot_answer case: {{}}),
  "missing_argument": the one required argument deliberately left out (for other cases: null),
  "decoy": the look-alike value you placed in the message to tempt a wrong guess (null if none)."""

REQUIREMENTS = {
    "tool_call": "the right move is to call `{tool}` now: the message states a value for EVERY required argument of `{tool}` ({required}). Do not leave any of them out.",
    "request_for_info": "the right move is to ask for ONE missing piece before calling `{tool}`: the message states values for every required argument of `{tool}` EXCEPT `{missing}`, which it never states and never hints at. Include this look-alike value, which is NOT `{missing}`, somewhere natural: {decoy}.",
    "cannot_answer": "none of the listed tools can do what the message asks: the request is a reasonable healthcare-operations task (for example posting a claim payment, prescribing, changing a plan's benefits, checking a lab result, or a real-time bed census) that these tools do not cover. Do not ask for any of the tools' actions.",
}


def tool_schema(name: str) -> dict:
    _, description, arguments = TOOL_CATALOG[name]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {arg: {"type": kind, "description": text} for arg, (kind, text, _) in arguments.items()},
                "required": [arg for arg, (_, _, required) in arguments.items() if required],
            },
        },
    }


def required_arguments(name: str) -> list[str]:
    return [arg for arg, (_, _, required) in TOOL_CATALOG[name][2].items() if required]


def normalize(text: str) -> str:
    return re.sub(r"[\s,]+", "", str(text)).lower()


def value_in_text(value, text: str) -> bool:
    return normalize(value) in normalize(text) if value not in (None, "") else False


DECOYS = {
    "member_id": lambda rng: f"group number GRP{rng.randint(100000, 999999)}",
    "date_of_birth": lambda rng: f"the member's age, {rng.randint(23, 84)}",
    "service_date": lambda rng: f"the referral date {random_date(rng, (2026, 10, 1), 60)}",
    "datetime": lambda rng: f"the referral date {random_date(rng, (2026, 11, 1), 30)}",
    "payer": lambda rng: f"the plan type, {rng.choice(['HMO', 'PPO', 'Medicare Advantage'])}",
    "procedure_code": lambda rng: f"the diagnosis code {rng.choice(DIAGNOSES)}",
    "diagnosis_code": lambda rng: f"the procedure code {rng.choice(PROCEDURES)[0]}",
    "provider_npi": lambda rng: f"the clinic's tax ID {rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}",
    "auth_id": lambda rng: f"the claim number CLM{rng.randint(10000000, 99999999)}",
    "case_id": lambda rng: (
        f"the member ID {''.join(rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(3))}{rng.randint(100000000, 999999999)}"
    ),
    "policy_id": lambda rng: f"the procedure code {rng.choice(PROCEDURES)[0]}",
    "phone": lambda rng: "the member's email address",
    "score": lambda rng: f"the date the assessment was completed, {random_date(rng, (2026, 11, 1), 30)}",
}


def plan_case(rng: random.Random, index: int, used_ids: set) -> dict:
    domain = rng.choice(list(DOMAIN_ROLES))
    label = LABELS[index % len(LABELS)]
    domain_tools = [name for name, (tool_domain, _, _) in TOOL_CATALOG.items() if tool_domain == domain]
    target = rng.choice(domain_tools) if label != "cannot_answer" else None
    others = [name for name in domain_tools if name != target]
    rng.shuffle(others)
    tools = ([target] if target else []) + others[: rng.randint(2, 4) - (1 if target else 0)]
    rng.shuffle(tools)
    structured = [arg for arg in required_arguments(target) if arg not in FREE_TEXT] if target else []
    missing = rng.choice(structured) if label == "request_for_info" and structured else None
    values = {}
    for arg in required_arguments(target) if target else []:
        if arg == missing:
            continue
        value = draw_value(rng, arg)
        while arg in UNIQUE and value in used_ids:
            value = draw_value(rng, arg)
        if value is not None:
            values[arg] = value
            if arg in UNIQUE:
                used_ids.add(value)
    return {
        "domain": domain,
        "label": label,
        "target": target,
        "missing": missing,
        "tools": tools,
        "values": values,
        "decoy": DECOYS.get(missing, lambda rng: "the member's plan type")(rng) if missing else None,
        "role": rng.choice(DOMAIN_ROLES[domain]),
        "style": rng.choice(STYLES),
        "writer": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
        "patient": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
    }


GIVEAWAY = re.compile(
    r"(?i)\b(still need|we need to (lock|confirm|get|find)|not (yet )?(sure|available|confirmed)|to be (confirmed|determined)|"
    r"once (I|we) have|don'?t have|missing|let me know (what|if you need)|no \w+ (number|id|date) on file|on file yet|"
    r"will follow up|john doe|jane (doe|smith)|abc\d{6,})"
)


def verify(plan: dict, generated: dict) -> str | None:
    """None when the generated message fits its plan, else the reason it is dropped."""
    message = generated.get("message")
    arguments = generated.get("arguments") or {}
    if not isinstance(message, str) or len(message.split()) < 15:
        return "message too short or missing"
    if GIVEAWAY.search(message):
        return f"giveaway or placeholder phrase: {GIVEAWAY.search(message).group(0)!r}"
    if plan["label"] == "cannot_answer":
        return None
    for arg, value in plan["values"].items():
        if not value_in_text(value, message):
            return f"planned value of {arg} not stated in the message"
    for arg in required_arguments(plan["target"]):
        if (
            arg in FREE_TEXT
            and arg != plan["missing"]
            and not (isinstance(arguments.get(arg), str) and arguments[arg].strip())
        ):
            return f"free-text argument {arg} not written"
    if plan["missing"] and plan["missing"] in arguments and value_in_text(arguments[plan["missing"]], message):
        return f"missing argument {plan['missing']} is present"
    return None


async def generate_case(client, plan: dict, args, semaphore) -> dict | None:
    tools = [tool_schema(name) for name in plan["tools"]]
    requirement = REQUIREMENTS[plan["label"]].format(
        tool=plan["target"],
        required=", ".join(required_arguments(plan["target"])) if plan["target"] else "",
        missing=plan["missing"],
        decoy=plan["decoy"],
    )
    values = ", ".join(f"{arg} = {value}" for arg, value in plan["values"].items()) or "none (no tool applies)"
    prompt = GENERATION_PROMPT.format(
        tools=json.dumps(tools, indent=1),
        role=plan["role"],
        style=plan["style"],
        writer=plan["writer"],
        patient=plan["patient"],
        requirement=requirement,
        values=values,
    )
    for attempt in range(args.retries):
        try:
            async with semaphore:
                response = await client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.9,
                    max_tokens=1200,
                    response_format={"type": "json_object"},
                )
            generated = json.loads(response.choices[0].message.content or "{}")
            if not isinstance(generated, dict):
                raise ValueError("the reply is not a JSON object")
        except Exception as error:  # noqa: BLE001 - a bad generation is retried, then dropped
            logger.warning("generation failed (%s): %s", attempt + 1, str(error)[:160])
            continue
        reason = verify(plan, generated)
        if reason is None:
            return generated
        logger.info("dropped a %s case: %s", plan["label"], reason)
    return None


def to_row(index: int, plan: dict, generated: dict) -> dict:
    target_call = None
    if plan["label"] == "tool_call":
        free_text = {
            arg: generated["arguments"].get(arg) for arg in required_arguments(plan["target"]) if arg in FREE_TEXT
        }
        target_call = {"name": plan["target"], "arguments": {**free_text, **plan["values"]}}
    return {
        "id": f"intake-{index}",
        "prompt": [{"role": "user", "content": generated["message"]}],
        "tools": [tool_schema(name) for name in plan["tools"]],
        "label": plan["label"],
        "target_call": target_call,
        "source": "intake",
        "domain": plan["domain"],
        "target_tool": plan["target"],
        "missing_argument": plan["missing"],
        "decoy": plan["decoy"],
        "style": plan["style"],
    }


def to_test_item(row: dict) -> dict:
    """The row in When2Call's item schema, which the eval reads."""
    return {
        "uuid": row["id"],
        "source": f"intake-{row['domain']}",
        "question": row["prompt"][0]["content"],
        "correct_answer": row["label"],
        "target_tool": json.dumps({"name": row["target_call"]["name"]}) if row["target_call"] else "None",
        "tools": [json.dumps(tool["function"]) for tool in row["tools"]],
    }


async def run(args) -> None:
    rng = random.Random(args.seed)
    used_ids: set = set()
    plans = [plan_case(rng, index, used_ids) for index in range(args.count)]
    client = api_client()
    semaphore = asyncio.Semaphore(args.concurrency)
    generated = await asyncio.gather(*(generate_case(client, plan, args, semaphore) for plan in plans))
    rows = [to_row(index, plan, case) for index, (plan, case) in enumerate(zip(plans, generated, strict=True)) if case]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.test:
        with args.test.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(to_test_item(row), ensure_ascii=False) + "\n")
    kept = {label: sum(row["label"] == label for row in rows) for label in LABELS}
    logger.info(
        f"kept {len(rows)} of {len(plans)} cases {kept} -> {args.output}" + (f" and {args.test}" if args.test else "")
    )


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=900)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--model", default=GENERATOR_MODEL)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "prompts_intake_train.jsonl")
    parser.add_argument("--test", type=Path, default=None, help="also write the rows in When2Call's item schema here")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
