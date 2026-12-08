"""Pins what the prompts show and hide: the schema and policy in, the predicates and ids out, the decision never
rendered into a case record."""

import random
import re
from dataclasses import replace

from spec import Case, Criterion, Field, PolicySpec, generate_cases
from tasks import APPLY_TOOLS, build_apply_prompt, build_compile_prompt, render_case, target_apply_call
from tests_spec import SPEC

# SPEC's criterion ids ("age", "bmi") double as field names and its exclusion predicate is a bare field name, so the
# leak check runs on a copy whose ids and predicates share no token with the schema or the policy text.
HIDDEN = PolicySpec(
    "t1-hidden",
    SPEC.title,
    "",
    "test",
    SPEC.text,
    SPEC.fields,
    [
        Criterion("crit_age_floor", "member is 18 or older", "age >= 18"),
        Criterion(
            "crit_bmi_band", "BMI 40+, or 35+ with a comorbidity", "bmi >= 40 or (bmi >= 35 and has_comorbidity)"
        ),
        Criterion("crit_program_len", "six-month supervised program completed", "program_months >= 6"),
        Criterion("crit_sud", "no active substance use", "active_substance_use == True", kind="exclusion"),
    ],
)
UNITS = PolicySpec(
    "t2",
    "Infusion",
    "",
    "test",
    "Covered at an outpatient site for a dose of 500 mg or less.",
    [
        Field("site", "enum", "site of care", ("inpatient", "outpatient", "home")),
        Field("dose", "number", "dose per infusion", unit="mg"),
    ],
    [Criterion("site", "outpatient", "site == 'outpatient'"), Criterion("dose", "dose cap", "dose <= 500")],
)
DECISION_HINT = re.compile(
    r"\b(approv\w*|den(y|ied|ial|ies)|needs_info|needs info|missing|incomplete|lacking)\b", re.I
)


def word(name: str) -> re.Pattern:
    return re.compile(rf"(?<![a-z0-9_]){re.escape(name)}(?![a-z0-9_])", re.I)


def test_compile_prompt_shows_policy_and_schema():
    messages = build_compile_prompt(UNITS)
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert UNITS.text in user
    for f in UNITS.fields:
        assert f"`{f.name}`" in user
        assert f.description in user
    assert "inpatient | outpatient | home" in user
    assert "in mg" in user
    assert "def evaluate(case: dict) -> dict" in user
    for key in ("approve", "deny", "needs_info", "missing_field", "criterion", "```python", "standard library"):
        assert key in user
    assert "absent" in user and "order the policy states" in user


def test_compile_prompt_hides_predicates_and_ids():
    text = "\n".join(m["content"] for m in build_compile_prompt(HIDDEN))
    for criterion in HIDDEN.criteria:
        assert criterion.predicate not in text, criterion.predicate
        assert not word(criterion.id).search(text), criterion.id
        assert criterion.text not in text, criterion.text
    text = "\n".join(m["content"] for m in build_compile_prompt(SPEC))
    for criterion in SPEC.criteria:
        if any(op in criterion.predicate for op in ("<", ">", "==", " or ", " and ")):
            assert criterion.predicate not in text


def _check_render(spec: PolicySpec, case: Case, rendered: str) -> None:
    assert not DECISION_HINT.search(rendered), rendered
    for f in spec.fields:
        value = case.values.get(f.name)
        if value is None:
            assert not word(f.name).search(rendered), (f.name, rendered)
            assert f.description not in rendered, (f.description, rendered)
        elif f.type == "bool":
            assert word("yes" if value else "no").search(rendered), rendered
        else:
            assert str(value) in rendered, (value, rendered)


def test_render_case_registers_cover_values_and_omit_the_missing_field():
    for spec in (SPEC, UNITS):
        cases = generate_cases(spec, random.Random(1))
        assert any(c.decision == "needs_info" for c in cases)
        for case in cases:
            renders = {render_case(spec, case, random.Random(seed)) for seed in range(12)}
            assert len(renders) >= 3, renders
            for rendered in renders:
                _check_render(spec, case, rendered)
    dosed = Case({"site": "home", "dose": 250}, "deny", "site")
    assert any("250 mg" in render_case(UNITS, dosed, random.Random(seed)) for seed in range(6))


def test_render_case_keeps_the_rng_in_charge():
    case = SPEC.evaluate({"age": 45, "bmi": 42, "has_comorbidity": False, "program_months": 6})
    assert render_case(SPEC, case, random.Random(5)) == render_case(SPEC, case, random.Random(5))
    assert "active_substance_use" not in render_case(SPEC, case, random.Random(5))


def test_apply_prompt_carries_policy_record_and_field_names():
    case = SPEC.evaluate({"age": 45, "bmi": 36, "program_months": 6, "active_substance_use": False})
    assert case == replace(case, decision="needs_info", criterion="bmi", missing_field="has_comorbidity")
    messages = build_apply_prompt(SPEC, case, random.Random(3))
    assert [m["role"] for m in messages] == ["system", "user"]
    system, user = messages[0]["content"], messages[1]["content"]
    assert "reviewed by a human" in system and "automated decision" in system
    assert SPEC.text in system
    for f in SPEC.fields:
        assert f"`{f.name}`" in system
    assert render_case(SPEC, case, random.Random(3)) in user
    assert "record_determination" in user and "request_additional_info" in user
    assert not DECISION_HINT.search(user.split("\n\n")[0])


def test_apply_tools_schema():
    by_name = {tool["function"]["name"]: tool["function"]["parameters"] for tool in APPLY_TOOLS}
    assert set(by_name) == {"record_determination", "request_additional_info"}
    assert all(tool["type"] == "function" for tool in APPLY_TOOLS)
    assert by_name["record_determination"]["required"] == ["decision", "rationale"]
    assert by_name["record_determination"]["properties"]["decision"]["enum"] == ["approve", "deny"]
    assert by_name["request_additional_info"]["required"] == ["field", "question"]
    assert "exact field name" in by_name["request_additional_info"]["properties"]["field"]["description"]


def test_target_apply_call():
    values = {"age": 45, "bmi": 42, "has_comorbidity": False, "program_months": 6, "active_substance_use": False}
    assert target_apply_call(Case(values, "approve")) == {
        "name": "record_determination",
        "arguments": {"decision": "approve"},
    }
    assert target_apply_call(Case(values, "deny", "age")) == {
        "name": "record_determination",
        "arguments": {"decision": "deny"},
    }
    assert target_apply_call(Case(values, "needs_info", "bmi", "has_comorbidity")) == {
        "name": "request_additional_info",
        "arguments": {"field": "has_comorbidity"},
    }


if __name__ == "__main__":
    test_compile_prompt_shows_policy_and_schema()
    test_compile_prompt_hides_predicates_and_ids()
    test_render_case_registers_cover_values_and_omit_the_missing_field()
    test_render_case_keeps_the_rng_in_charge()
    test_apply_prompt_carries_policy_record_and_field_names()
    test_apply_tools_schema()
    test_target_apply_call()
    print("ok")
