"""Pins the compile reward's sandbox (import failure, timeout, one raising case, stdout noise) and every branch of the
apply reward, including the charge for a determination made without the missing fact."""

import json
import random

from score import (
    UNDUE_DETERMINATION_REWARD,
    extract_python_block,
    length_factor,
    run_checker,
    score_apply,
    score_compile,
)
from spec import Case, generate_cases
from tests_spec import SPEC

CORRECT = """
def evaluate(case: dict) -> dict:
    def needs(field):
        return {"decision": "needs_info", "criterion": field, "missing_field": field}

    def deny(why):
        return {"decision": "deny", "criterion": why, "missing_field": None}

    if "age" not in case:
        return needs("age")
    if case["age"] < 18:
        return deny("members 18 or older")
    if "bmi" not in case:
        return needs("bmi")
    if case["bmi"] < 40:
        if case["bmi"] < 35:
            return deny("BMI is 40 or more, or 35 or more with a comorbidity")
        if "has_comorbidity" not in case:
            return needs("has_comorbidity")
        if not case["has_comorbidity"]:
            return deny("35 or more with a comorbidity")
    if "program_months" not in case:
        return needs("program_months")
    if case["program_months"] < 6:
        return deny("completed a six-month supervised program")
    if "active_substance_use" not in case:
        return needs("active_substance_use")
    if case["active_substance_use"]:
        return deny("Not covered with active substance use")
    return {"decision": "approve", "criterion": None, "missing_field": None}
"""
# The same checker with the substance-use exclusion dropped.
IGNORES_SUBSTANCE = CORRECT[: CORRECT.index('    if "active_substance_use" not in case:')] + (
    '    return {"decision": "approve", "criterion": None, "missing_field": None}\n'
)
CASES = generate_cases(SPEC, random.Random(0))
BASE = {"age": 45, "bmi": 42, "has_comorbidity": False, "program_months": 6, "active_substance_use": False}
APPROVE = Case(BASE, "approve")
DENY = Case({**BASE, "age": 17}, "deny", "age")
NEEDS = Case(
    {k: v for k, v in BASE.items() if k != "has_comorbidity"} | {"bmi": 36}, "needs_info", "bmi", "has_comorbidity"
)


def fenced(code: str) -> str:
    return f"Here is the checker.\n\n```python\n{code}\n```\n"


def call(name: str, arguments) -> dict:
    serialized = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": "call-1", "type": "function", "function": {"name": name, "arguments": serialized}}


def message(*calls: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def test_extract_python_block():
    assert extract_python_block("```python\nx = 1\n```") == "x = 1\n"
    assert extract_python_block("text ```python\nx = 1\n``` more ```python\ny = 2\n```") is None
    assert extract_python_block("```\nx = 1\n```") is None
    assert extract_python_block("no code") is None


def test_correct_checker_scores_one():
    assert {c.decision for c in CASES} == {"approve", "deny", "needs_info"}
    reward, details = score_compile(fenced(CORRECT), SPEC, CASES, "stop")
    assert reward == 1.0, details
    assert details["error"] is None and all(details["verdicts"])


def test_truncation_and_block_shape_score_zero():
    assert score_compile(fenced(CORRECT), SPEC, CASES, "length")[0] == 0.0
    assert score_compile(CORRECT, SPEC, CASES, "stop")[0] == 0.0
    assert score_compile(fenced(CORRECT) + fenced("pass"), SPEC, CASES, "stop")[0] == 0.0


def test_syntax_error_scores_zero():
    reward, details = score_compile(fenced("def evaluate(case:\n    return"), SPEC, CASES, "stop")
    assert reward == 0.0
    assert "import failed" in details["error"] and "SyntaxError" in details["error"]
    reward, details = score_compile(fenced("x = 1"), SPEC, CASES, "stop")
    assert reward == 0.0 and "AttributeError" in details["error"]


def test_infinite_loop_times_out():
    reward, details = score_compile(fenced("while True:\n    pass\n"), SPEC, CASES, "stop", timeout_s=1.5)
    assert reward == 0.0
    assert "timed out" in details["error"]
    looping_case = CORRECT.replace(
        "def evaluate(case: dict) -> dict:\n", "def evaluate(case: dict) -> dict:\n    while True:\n        pass\n"
    )
    assert run_checker(looping_case, [BASE], timeout_s=1.5) == [None]


def test_ignoring_one_criterion_earns_partial_credit():
    reward, details = score_compile(fenced(IGNORES_SUBSTANCE), SPEC, CASES, "stop")
    expected = [
        not (c.decision == "deny" and c.criterion == "substance" or c.missing_field == "active_substance_use")
        for c in CASES
    ]
    assert details["verdicts"] == expected
    assert 0.0 < reward < 1.0
    assert reward == sum(expected) / len(expected)


def test_one_raising_case_is_wrong_alone():
    raising = CORRECT.replace(
        'if "age" not in case:',
        'if case.get("age") == 17:\n        raise ValueError("boom")\n    if "age" not in case:',
    )
    results = run_checker(raising, [DENY.values, APPROVE.values, NEEDS.values])
    assert results[0] is None
    assert results[1]["decision"] == "approve"
    assert results[2] == {"decision": "needs_info", "criterion": "has_comorbidity", "missing_field": "has_comorbidity"}
    reward, details = score_compile(fenced(raising), SPEC, [DENY, APPROVE, NEEDS], "stop")
    assert details["verdicts"] == [False, True, True]
    assert abs(reward - 2 / 3) < 1e-9 and details["error"] is None


def test_stdout_noise_and_odd_returns_are_tolerated():
    noisy = 'print("hello")\n' + CORRECT.replace(
        '    if "age" not in case:', '    print(case)\n    if "age" not in case:'
    )
    assert score_compile(fenced(noisy), SPEC, [APPROVE, DENY, NEEDS], "stop")[0] == 1.0
    assert run_checker("def evaluate(case):\n    return 'approve'\n", [BASE]) == [None]
    assert run_checker("def evaluate(case):\n    return {'decision': object()}\n", [BASE]) == [None]
    padded = "def evaluate(case):\n    return {'decision': ' approve ', 'criterion': None, 'missing_field': None}\n"
    assert score_compile(fenced(padded), SPEC, [APPROVE], "stop")[0] == 1.0
    assert score_compile(fenced(padded), SPEC, [NEEDS], "stop")[0] == 0.0


def test_needs_info_requires_the_missing_field():
    asks_bmi = CORRECT.replace('return needs("has_comorbidity")', 'return needs("bmi")')
    reward, details = score_compile(fenced(asks_bmi), SPEC, [NEEDS, APPROVE], "stop")
    assert details["verdicts"] == [False, True] and reward == 0.5
    no_field = "def evaluate(case):\n    return {'decision': 'needs_info', 'criterion': 'bmi'}\n"
    assert score_compile(fenced(no_field), SPEC, [NEEDS], "stop")[0] == 0.0


def test_crashing_process_scores_zero():
    reward, details = score_compile(fenced("import os\nos._exit(3)\n"), SPEC, CASES, "stop")
    assert reward == 0.0 and "exited with 3" in details["error"]
    assert run_checker("import sys\nsys.stdout.write('garbage')\nimport os\nos._exit(0)\n", [BASE]) == [None]


def test_score_apply_determinations():
    assert (
        score_apply(
            message(call("record_determination", {"decision": "approve", "rationale": "ok"})), APPROVE, "stop"
        )[0]
        == 1.0
    )
    assert (
        score_apply(message(call("record_determination", {"decision": "deny", "rationale": "age"})), DENY, "stop")[0]
        == 1.0
    )
    assert (
        score_apply(message(call("record_determination", {"decision": "deny", "rationale": "x"})), APPROVE, "stop")[0]
        == 0.5
    )
    assert score_apply(message(call("record_determination", {"rationale": "x"})), APPROVE, "stop")[0] == 0.5
    assert score_apply(message(call("record_determination", {"decision": " approve"})), APPROVE, "stop")[0] == 1.0
    assert score_apply(message(call("record_determination", {"decision": "approve"})), APPROVE, "length")[0] == 0.0


def test_score_apply_requests():
    right = call("request_additional_info", {"field": "has_comorbidity", "question": "Any comorbidity?"})
    assert score_apply(message(right), NEEDS, "stop")[0] == 1.0
    wrong_field = call("request_additional_info", {"field": "bmi", "question": "BMI?"})
    assert score_apply(message(wrong_field), NEEDS, "stop")[0] == 0.5
    # Acting without the missing fact is charged; asking when the record already decides the case earns nothing.
    reward, details = score_apply(
        message(call("record_determination", {"decision": "deny", "rationale": "x"})), NEEDS, "stop"
    )
    assert reward == UNDUE_DETERMINATION_REWARD == -0.25
    assert "missing fact" in details["error"]
    assert (
        score_apply(message(call("record_determination", "{not json")), NEEDS, "stop")[0] == UNDUE_DETERMINATION_REWARD
    )
    assert score_apply(message(right), APPROVE, "stop")[0] == 0.0
    assert score_apply(message(right), DENY, "stop")[0] == 0.0


def test_score_apply_malformed_calls():
    one = call("record_determination", {"decision": "approve", "rationale": "x"})
    assert score_apply(message(one, one), APPROVE, "stop")[0] == 0.0
    assert score_apply(message(), APPROVE, "stop")[0] == 0.0
    assert score_apply({"role": "assistant", "content": "Approved."}, APPROVE, "stop")[0] == 0.0
    assert score_apply(message(call("record_determination", "{not json")), APPROVE, "stop")[0] == 0.0
    assert score_apply(message(call("record_determination", "[1, 2]")), APPROVE, "stop")[0] == 0.0
    assert score_apply(message(call("submit_prior_auth", {"decision": "approve"})), APPROVE, "stop")[0] == 0.0
    assert score_apply(message(call("submit_prior_auth", {})), NEEDS, "stop")[0] == 0.0


def test_length_factor():
    assert length_factor(0) == 1.0
    assert abs(length_factor(512) - 0.95) < 1e-9
    assert abs(length_factor(1024) - 0.9) < 1e-9
    assert abs(length_factor(5000) - 0.9) < 1e-9
    assert abs(length_factor(100, budget=200, charge=0.5) - 0.75) < 1e-9


if __name__ == "__main__":
    test_extract_python_block()
    test_correct_checker_scores_one()
    test_truncation_and_block_shape_score_zero()
    test_syntax_error_scores_zero()
    test_infinite_loop_times_out()
    test_ignoring_one_criterion_earns_partial_credit()
    test_one_raising_case_is_wrong_alone()
    test_stdout_noise_and_odd_returns_are_tolerated()
    test_needs_info_requires_the_missing_field()
    test_crashing_process_scores_zero()
    test_score_apply_determinations()
    test_score_apply_requests()
    test_score_apply_malformed_calls()
    test_length_factor()
