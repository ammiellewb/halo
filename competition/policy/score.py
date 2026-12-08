"""Rewards for the two policy tasks.

`score_compile` runs the model's checker in an isolated subprocess over labeled cases and pays the share it labels as
the spec does; `score_apply` checks the apply task's single tool call by rule, and charges a determination made
without the missing fact. `length_factor` is the output-length discount the caller applies to positive rewards."""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from spec import Case, PolicySpec
from tasks import target_apply_call

UNDUE_DETERMINATION_REWARD = -0.25
LENGTH_BUDGET_TOKENS = 1024
LENGTH_CHARGE = 0.1
CHECKER_MEMORY_BYTES = 1 << 30

PYTHON_BLOCK = re.compile(r"```python[ \t]*\n(.*?)```", re.DOTALL)

# Runs in a child interpreter: imports the submission from a file, calls evaluate on each case and writes one JSON
# object on the real stdout. The submission's own prints go to stderr so they cannot corrupt that object.
HARNESS = """\
import importlib.util
import json
import sys

submission, cases_path, memory_bytes = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
except (ImportError, ValueError, OSError):
    pass
with open(cases_path) as handle:
    cases = json.load(handle)
out = {"results": [None] * len(cases), "error": None}
stdout, sys.stdout = sys.stdout, sys.stderr
try:
    spec = importlib.util.spec_from_file_location("submission", submission)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluate = module.evaluate
except BaseException as e:
    out["error"] = f"import failed: {type(e).__name__}: {e}"
else:
    for i, case in enumerate(cases):
        try:
            result = evaluate(dict(case))
            out["results"][i] = json.loads(json.dumps(result)) if isinstance(result, dict) else None
        except BaseException:
            pass
stdout.write(json.dumps(out))
"""


def extract_python_block(text: str) -> str | None:
    """The body of the one ```python block in `text`; None when there is no such block or more than one."""
    blocks = PYTHON_BLOCK.findall(text)
    return blocks[0] if len(blocks) == 1 else None


def _execute(code: str, cases: list[dict], timeout_s: float) -> tuple[list[dict | None], str | None]:
    nothing = [None] * len(cases)
    with tempfile.TemporaryDirectory() as workdir:
        root = Path(workdir)
        (root / "harness.py").write_text(HARNESS)
        (root / "submission.py").write_text(code)
        (root / "cases.json").write_text(json.dumps(cases))
        command = [
            sys.executable,
            "-I",
            str(root / "harness.py"),
            str(root / "submission.py"),
            str(root / "cases.json"),
            str(CHECKER_MEMORY_BYTES),
        ]
        try:
            run = subprocess.run(command, cwd=workdir, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return nothing, f"timed out after {timeout_s}s"
    if run.returncode != 0:
        return nothing, f"checker process exited with {run.returncode}: {run.stderr.strip()[-500:]}"
    try:
        out = json.loads(run.stdout)
        results, error = out["results"], out["error"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return nothing, "checker process wrote malformed output"
    if not isinstance(results, list) or len(results) != len(cases):
        return nothing, "checker process wrote malformed output"
    return [r if isinstance(r, dict) else None for r in results], error


def run_checker(code: str, cases: list[dict], timeout_s: float = 10.0) -> list[dict | None]:
    """`evaluate(case)` of the submitted code on each case dict, run in an isolated child interpreter in a fresh
    temporary directory. A case whose call raises gives None; a crash, timeout or malformed output gives all None."""
    return _execute(code, cases, timeout_s)[0]


def _matches(result: dict | None, case: Case) -> bool:
    if result is None:
        return False
    decision = result.get("decision")
    if not isinstance(decision, str) or decision.strip() != case.decision:
        return False
    if case.decision != "needs_info":
        return True
    missing = result.get("missing_field")
    return isinstance(missing, str) and missing.strip() == case.missing_field


def score_compile(
    completion_text: str, spec: PolicySpec, cases: list[Case], finish_reason: str, timeout_s: float = 10.0
) -> tuple[float, dict]:
    """The share of cases the compiled checker labels as the spec does, or 0 for a truncated reply, a reply without
    exactly one python block, or code that does not import."""
    details = {"policy_id": spec.policy_id, "verdicts": [], "error": None}
    if finish_reason == "length":
        return 0.0, {**details, "error": "truncated"}
    code = extract_python_block(completion_text)
    if code is None:
        return 0.0, {**details, "error": "no single python block"}
    if not cases:
        return 0.0, {**details, "error": "no cases"}
    results, error = _execute(code, [case.values for case in cases], timeout_s)
    verdicts = [_matches(result, case) for result, case in zip(results, cases, strict=True)]
    details = {**details, "verdicts": verdicts, "error": error}
    if error is not None:
        return 0.0, details
    return sum(verdicts) / len(verdicts), details


def score_apply(message: dict, case: Case, finish_reason: str) -> tuple[float, dict]:
    """The reward of an apply-task assistant message: half for the right tool, half for the right decision or field.
    A determination recorded where the case needed one more fact is charged `UNDUE_DETERMINATION_REWARD`."""
    target = target_apply_call(case)
    details = {"target": target, "tool": None, "error": None}
    if finish_reason == "length":
        return 0.0, {**details, "error": "truncated"}
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return 0.0, {**details, "error": f"{len(calls)} tool calls"}
    function = calls[0].get("function") or {}
    name = function.get("name")
    details["tool"] = name
    if name != target["name"]:
        if name == "record_determination":
            return UNDUE_DETERMINATION_REWARD, {**details, "error": "determination without the missing fact"}
        return 0.0, {**details, "error": "wrong tool"}
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError:
        return 0.0, {**details, "error": "unparseable arguments"}
    if not isinstance(arguments, dict):
        return 0.0, {**details, "error": "unparseable arguments"}
    key, expected = next(iter(target["arguments"].items()))
    value = arguments.get(key)
    hit = isinstance(value, str) and value.strip() == expected
    return 0.5 + 0.5 * hit, {**details, key: value}


def length_factor(tokens: int, budget: int = LENGTH_BUDGET_TOKENS, charge: float = LENGTH_CHARGE) -> float:
    """The discount a positive reward takes for output length, down to `1 - charge` at the budget."""
    return 1.0 - charge * min(1.0, tokens / budget)
