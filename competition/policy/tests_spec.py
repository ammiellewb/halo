"""Pins the spec's decision order, the missing-field propagation and the case generator's labels."""

import random

from spec import Case, Criterion, Field, PolicySpec, SpecError, generate_cases

SPEC = PolicySpec(
    policy_id="t1",
    title="Bariatric surgery",
    source_url="",
    domain="test",
    text="Covered when BMI is 40 or more, or 35 or more with a comorbidity, for members 18 or older who completed a six-month supervised program. Not covered with active substance use.",
    fields=[
        Field("age", "number", "age in years"),
        Field("bmi", "number", "body mass index"),
        Field("has_comorbidity", "bool", "obesity-related comorbidity documented"),
        Field("program_months", "number", "months of supervised weight program completed"),
        Field("active_substance_use", "bool", "active substance use disorder"),
    ],
    criteria=[
        Criterion("age", "member is 18 or older", "age >= 18"),
        Criterion("bmi", "BMI 40+, or 35+ with a comorbidity", "bmi >= 40 or (bmi >= 35 and has_comorbidity)"),
        Criterion("program", "six-month supervised program completed", "program_months >= 6"),
        Criterion("substance", "no active substance use", "active_substance_use", kind="exclusion"),
    ],
)


def test_decisions():
    base = {"age": 45, "bmi": 42, "has_comorbidity": False, "program_months": 6, "active_substance_use": False}
    assert SPEC.evaluate(base) == Case(base, "approve")
    assert SPEC.evaluate({**base, "age": 17}).criterion == "age"
    assert SPEC.evaluate({**base, "bmi": 36}).criterion == "bmi"
    assert SPEC.evaluate({**base, "bmi": 36, "has_comorbidity": True}).decision == "approve"
    assert SPEC.evaluate({**base, "active_substance_use": True}) == Case(
        {**base, "active_substance_use": True}, "deny", "substance"
    )
    # A missing field is undetermined only if the criterion needs it: bmi 42 passes without the comorbidity flag.
    no_flag = {k: v for k, v in base.items() if k != "has_comorbidity"}
    assert SPEC.evaluate(no_flag).decision == "approve"
    no_flag_36 = {**no_flag, "bmi": 36}
    assert SPEC.evaluate(no_flag_36) == Case(no_flag_36, "needs_info", "bmi", "has_comorbidity")
    # An earlier failing criterion denies before a later missing one asks.
    assert SPEC.evaluate({"age": 12, "bmi": 36}).decision == "deny"
    assert SPEC.evaluate({"bmi": 36}).missing_field == "age"


def test_generated_labels_match_evaluation():
    cases = generate_cases(SPEC, random.Random(0))
    assert {c.decision for c in cases} == {"approve", "deny", "needs_info"}
    order = [c for c in cases if c.kind == "order"]
    assert order, "no order cases drawn"
    # Threshold draws: some BMI values land exactly on 35 or 40, which the policy compares against.
    assert any(c.values.get("bmi") in (35, 40) for c in cases)
    assert SPEC.anchors["bmi"] == [40, 35] and SPEC.anchors["age"] == [18]
    assert {c.criterion for c in cases if c.decision == "deny"} >= {"age", "bmi", "program", "substance"}
    for case in cases:
        assert SPEC.evaluate(case.values) == case


def test_bad_specs_raise():
    try:
        PolicySpec("x", "x", "", "", "t", [Field("a", "number", "")], [Criterion("c", "t", "b > 1")])
    except SpecError as e:
        assert "unknown fields" in str(e)
    else:
        raise AssertionError("unknown field accepted")
    for bad in ("__import__('os')", "a + 1 > 2", "a.real > 1", "a if a else 1"):
        try:
            PolicySpec("x", "x", "", "", "t", [Field("a", "number", "")], [Criterion("c", "t", bad)])
        except SpecError:
            pass
        else:
            raise AssertionError(f"{bad} accepted")
    negative = PolicySpec("x", "x", "", "", "t", [Field("a", "number", "")], [Criterion("c", "t", "a > -1")])
    assert negative.evaluate({"a": 0}).decision == "approve"
    contradictory = PolicySpec(
        "x",
        "x",
        "",
        "",
        "t",
        [Field("a", "number", "")],
        [Criterion("c1", "t", "a > 5"), Criterion("c2", "t", "a < 3")],
    )
    try:
        generate_cases(contradictory, random.Random(0))
    except SpecError as e:
        assert "contradict" in str(e)
    else:
        raise AssertionError("contradiction accepted")


if __name__ == "__main__":
    test_decisions()
    test_generated_labels_match_evaluation()
    test_bad_specs_raise()
