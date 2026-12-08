"""Prompt builders for the two policy tasks: compile a policy into a checker, and apply it to one intake record.

The compile prompt shows the policy text and the case schema and asks for `evaluate(case)`; the predicates and
criterion ids stay hidden. The apply prompt renders one case as a prior-authorization record and asks for a
determination or a request for the missing item through `APPLY_TOOLS`; `target_apply_call` gives the expected call."""

import random

from spec import Case, Field, PolicySpec

COMPILE_SYSTEM = (
    "You turn written coverage policies into exact, deterministic Python checkers. You answer with code only."
)
APPLY_SYSTEM = (
    "You are a utilization-management intake assistant. You provide decision support only: every determination you "
    "record and every request you send is reviewed by a human before anything is issued, and nothing you do is an "
    "automated decision."
)
DECISION_ORDER = (
    "Check the criteria in the order the policy states them. A criterion needs a field only when its outcome depends "
    "on that field's value. The first criterion that cannot be evaluated because a field it needs was not provided "
    "yields needs_info for that field; the first criterion that fails yields deny; when every criterion holds, approve."
)
APPLY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record_determination",
            "description": "Record a coverage determination against the policy, for human review before issue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "decision": {"type": "string", "enum": ["approve", "deny"], "description": "The determination."},
                    "rationale": {"type": "string", "description": "The policy criterion the determination rests on."},
                },
                "required": ["decision", "rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_additional_info",
            "description": "Ask the requesting provider for one item the record lacks and the policy needs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {
                        "type": "string",
                        "description": "The exact field name, from the record's schema, of the item to ask for.",
                    },
                    "question": {"type": "string", "description": "The question to send the requesting provider."},
                },
                "required": ["field", "question"],
            },
        },
    },
]
STAFF_ROLES = (
    "referral coordinator",
    "surgical scheduler",
    "medical assistant",
    "office manager",
    "UM intake specialist",
    "utilization-review nurse",
)


def describe_field(f: Field) -> str:
    """One schema line: the field name as the checker reads it, its type, enum values, unit and description."""
    kind = f.type
    if f.type == "enum":
        kind = "enum: " + " | ".join(f.enum_values)
    if f.unit:
        kind += f", in {f.unit}"
    return f"- `{f.name}` ({kind}): {f.description}"


def describe_schema(spec: PolicySpec) -> str:
    return "\n".join(describe_field(f) for f in spec.fields)


def build_compile_prompt(spec: PolicySpec) -> list[dict]:
    user = (
        f"Policy: {spec.title}\n\n{spec.text}\n\n"
        f"The checker decides requests for: {spec.scope}\n\n"
        f"Case schema (a case is a dict keyed by these field names; a field absent from the dict was not provided):\n"
        f"{describe_schema(spec)}\n\n"
        "Write a Python function `def evaluate(case: dict) -> dict` that applies this policy to one case and returns "
        "a dict with the keys:\n"
        '- "decision": one of "approve", "deny", "needs_info"\n'
        '- "criterion": a short quote or paraphrase of the criterion that failed or could not be evaluated, or '
        "None when the case is approved\n"
        '- "missing_field": when the decision is "needs_info", the exact field name to ask for; otherwise None\n\n'
        f"{DECISION_ORDER}\n\n"
        "Return the code in exactly one ```python fenced block, with no other code blocks and no text that is not "
        "needed. Use only the standard library."
    )
    return [{"role": "system", "content": COMPILE_SYSTEM}, {"role": "user", "content": user}]


def format_value(f: Field, value) -> str:
    if f.type == "bool":
        return "yes" if value else "no"
    if f.type == "number" and f.unit:
        return f"{value} {f.unit}"
    return str(value)


def _present(spec: PolicySpec, case: Case) -> list[tuple[Field, str]]:
    return [(f, format_value(f, case.values[f.name])) for f in spec.fields if f.name in case.values]


def _render_form(spec: PolicySpec, case: Case, rng: random.Random) -> str:
    lines = [f"PRIOR AUTHORIZATION REQUEST - {spec.title}"]
    lines += [f"{f.name}: {value}" for f, value in _present(spec, case)]
    return "\n".join(lines)


def _render_note(spec: PolicySpec, case: Case, rng: random.Random) -> str:
    facts = []
    for f, value in _present(spec, case):
        if f.type == "bool":
            facts.append(f"{f.description}: {value}")
        else:
            facts.append(f"{f.description} is {value}")
    rng.shuffle(facts)
    role = rng.choice(STAFF_ROLES)
    return (
        f"Intake note from the {role}: submitting a prior authorization request for {spec.title.lower()}. "
        f"Per the chart, {'; '.join(facts)}. Please review against the policy."
    )


def _render_terse(spec: PolicySpec, case: Case, rng: random.Random) -> str:
    facts = [f"{f.name} {value}" for f, value in _present(spec, case)]
    rng.shuffle(facts)
    return f"PA req {spec.title.lower()}: {', '.join(facts)}. pls review"


REGISTERS = (_render_form, _render_note, _render_terse)


def render_case(spec: PolicySpec, case: Case, rng: random.Random) -> str:
    """The case's provided values as a request record in one of three registers: a labeled field list, a staffer's
    prose intake note, or a terse message. Nothing in the record points at the decision."""
    return rng.choice(REGISTERS)(spec, case, rng)


def build_apply_prompt(spec: PolicySpec, case: Case, rng: random.Random) -> list[dict]:
    """The apply task's messages; the caller passes `APPLY_TOOLS` as the tools."""
    system = (
        f"{APPLY_SYSTEM}\n\n"
        f"Policy: {spec.title}\n{spec.text}\n\n"
        f"Requests under review: {spec.scope}\n\n"
        f"{DECISION_ORDER}\n\n"
        f"Record schema (use these exact field names in request_additional_info):\n{describe_schema(spec)}"
    )
    user = (
        f"{render_case(spec, case, rng)}\n\n"
        "Against the policy, call exactly one tool: record_determination to record the determination this record "
        "supports, or request_additional_info to ask for the one item the record lacks and the policy needs."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def target_apply_call(case: Case) -> dict:
    """The expected tool call; a determination's rationale is free text and is not part of the target."""
    if case.decision == "needs_info":
        return {"name": "request_additional_info", "arguments": {"field": case.missing_field}}
    return {"name": "record_determination", "arguments": {"decision": case.decision}}
