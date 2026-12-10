"""Gradio front end for the policy-compilation checkpoint: pick a held-out Medicare policy, compile it into a checker and
run that checker against labeled cases, or render one intake record and ask the model for its tool call.

Reads POLICY_DEMO_BASE_URL and POLICY_DEMO_API_KEY (the Modal endpoint); the policy file comes from build_data.py."""

import json
import os
import random
from pathlib import Path

import gradio as gr
from openai import OpenAI
from score import extract_python_block, run_checker
from spec import Case, PolicySpec, generate_cases
from tasks import APPLY_TOOLS, build_apply_prompt, build_compile_prompt, render_case, target_apply_call

MODEL = "policy"
MAX_TOKENS = 6000
REASONING_EFFORT = "medium"
CASES_PER_DECISION = 3
NOTICE = (
    "**Decision support only.** Every determination the model records and every request it drafts is reviewed by a "
    "person before anything is issued; nothing here is an automated decision. Research demo on public Medicare coverage "
    "policies, not a coverage or clinical tool."
)

RECORDS = {r["policy_id"]: r for r in json.loads(Path(__file__).with_name("policies.json").read_text())}
TITLES = {f"{r['title']} ({pid})": pid for pid, r in RECORDS.items()}
client = OpenAI(
    base_url=os.environ["POLICY_DEMO_BASE_URL"], api_key=os.environ["POLICY_DEMO_API_KEY"], timeout=1500, max_retries=0
)


def spec_of(pid: str) -> PolicySpec:
    return PolicySpec.from_dict(RECORDS[pid])


def case_of(data: dict) -> Case:
    return Case(
        data["values"], data["decision"], data.get("criterion"), data.get("missing_field"), data.get("kind", "plain")
    )


def cases_of(pid: str) -> list[Case]:
    """The policy's gate cases plus a fresh draw, so the checker meets cases the extractor never saw."""
    spec = spec_of(pid)
    cases = [case_of(c) for c in RECORDS[pid].get("cases", [])]
    cases += generate_cases(spec, random.Random(pid), per_decision=CASES_PER_DECISION)
    seen, unique = set(), []
    for c in cases:
        key = json.dumps(c.values, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def complete(messages: list[dict], tools: list[dict] | None, temperature: float):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools or None,
        temperature=temperature,
        max_tokens=MAX_TOKENS,
        extra_body={"reasoning_effort": REASONING_EFFORT},
    )
    choice = response.choices[0]
    reasoning = getattr(choice.message, "reasoning", None) or getattr(choice.message, "reasoning_content", None) or ""
    return choice.message, choice.finish_reason, reasoning, response.usage.completion_tokens


def describe(title: str):
    pid = TITLES[title]
    spec = spec_of(pid)
    schema = "\n".join(
        f"| `{f.name}` | {f.type}{' (' + ', '.join(f.enum_values) + ')' if f.enum_values else ''}"
        f"{' in ' + f.unit if f.unit else ''} | {f.description} |"
        for f in spec.fields
    )
    criteria = "\n".join(f"{i}. **{c.kind}** — {c.text}" for i, c in enumerate(spec.criteria, 1))
    body = (
        f"### {spec.title}\n[Source]({spec.source_url})\n\n{spec.text}\n\n**Requests under review:** {spec.scope}\n\n"
        f"#### Record schema\n| field | type | meaning |\n|---|---|---|\n{schema}\n\n"
        f"#### Criteria the hidden label follows\n{criteria}"
    )
    cases = cases_of(pid)
    choices = [
        f"{i + 1}. {c.decision}" + (f" ({c.missing_field})" if c.missing_field else "") for i, c in enumerate(cases)
    ]
    return body, gr.Dropdown(choices=choices, value=choices[0]), json.dumps(cases[0].values, indent=1)


def compile_policy(title: str, temperature: float):
    pid = TITLES[title]
    spec = spec_of(pid)
    cases = cases_of(pid)
    message, finish, reasoning, tokens = complete(build_compile_prompt(spec), None, temperature)
    text = message.content or ""
    if finish == "length":
        return reasoning, "", f"The reply ran past {MAX_TOKENS} tokens and was cut off.", None
    code = extract_python_block(text)
    if code is None:
        return reasoning, text, "The reply did not contain exactly one ```python block.", None
    results = run_checker(code, [c.values for c in cases])
    rows, hits = [], 0
    for case, result in zip(cases, results, strict=True):
        got = result.get("decision") if isinstance(result, dict) else None
        got_field = result.get("missing_field") if isinstance(result, dict) else None
        ok = got == case.decision and (case.decision != "needs_info" or got_field == case.missing_field)
        hits += ok
        expected = case.decision + (f" ({case.missing_field})" if case.missing_field else "")
        actual = (got or "error") + (f" ({got_field})" if got_field else "")
        rows.append([json.dumps(case.values, default=str), expected, actual, "✓" if ok else "✗"])
    summary = f"{hits}/{len(cases)} cases decided as labeled · {tokens} completion tokens"
    if all(r is None for r in results):
        summary = "The checker failed to import or crashed on every case. " + summary
    return reasoning, code, summary, rows


def render(title: str, case_index: str, values_json: str, seed: int):
    pid = TITLES[title]
    spec = spec_of(pid)
    try:
        values = json.loads(values_json)
    except json.JSONDecodeError as e:
        return f"The values are not valid JSON: {e}", ""
    labeled = spec.evaluate(values)
    rng = random.Random(f"{pid}-{case_index}-{seed}")
    record = render_case(spec, labeled, rng)
    target = target_apply_call(labeled)
    return record, f"{target['name']} {json.dumps(target['arguments'])}"


def pick_case(title: str, case_index: str):
    cases = cases_of(TITLES[title])
    case = cases[int(case_index.split(".")[0]) - 1]
    return json.dumps(case.values, indent=1)


def apply_policy(title: str, record: str, values_json: str, temperature: float):
    pid = TITLES[title]
    spec = spec_of(pid)
    if not record.strip():
        return "", "Render a record first.", ""
    values = json.loads(values_json)
    labeled = spec.evaluate(values)
    messages = build_apply_prompt(spec, labeled, random.Random(0))
    messages[-1]["content"] = (
        f"{record}\n\n"
        "Against the policy, call exactly one tool: record_determination to record the determination this record "
        "supports, or request_additional_info to ask for the one item the record lacks and the policy needs."
    )
    message, finish, reasoning, tokens = complete(messages, APPLY_TOOLS, temperature)
    calls = message.tool_calls or []
    if finish == "length":
        verdict = f"The reply ran past {MAX_TOKENS} tokens and was cut off."
    elif len(calls) != 1:
        verdict = f"Expected one tool call, got {len(calls)}."
    else:
        target = target_apply_call(labeled)
        function = calls[0].function
        try:
            arguments = json.loads(function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {}
        key, expected = next(iter(target["arguments"].items()))
        if function.name != target["name"]:
            verdict = (
                "Undue determination: the record lacked a fact the policy needs, and the model decided anyway."
                if function.name == "record_determination"
                else "Asked for information where the record supported a determination."
            )
        elif str(arguments.get(key, "")).strip() == expected:
            verdict = "Matches the label."
        else:
            verdict = f"Right tool, wrong {key}: expected {expected}."
    shown = "\n".join(f"{c.function.name}({c.function.arguments})" for c in calls) or (
        message.content or "(no tool call)"
    )
    return reasoning, shown, f"{verdict} · {tokens} completion tokens"


with gr.Blocks(title="Policy compilation demo") as demo:
    gr.Markdown("# Policy compilation with MedGemma 2 E4B\n" + NOTICE)
    with gr.Row():
        policy = gr.Dropdown(choices=list(TITLES), value=next(iter(TITLES)), label="Held-out Medicare coverage policy")
        temperature = gr.Slider(0.0, 1.0, value=1.0, step=0.1, label="Sampling temperature")
    policy_view = gr.Markdown()
    with gr.Tab("Compile into a checker"):
        compile_button = gr.Button("Compile", variant="primary")
        compile_summary = gr.Markdown()
        compile_code = gr.Code(language="python", label="evaluate(case)")
        compile_table = gr.Dataframe(
            headers=["case", "label", "checker", ""], label="Checker against labeled cases", wrap=True
        )
        compile_reasoning = gr.Textbox(label="Model reasoning", lines=6)
    with gr.Tab("Apply to one record"):
        with gr.Row():
            case_pick = gr.Dropdown(label="Labeled case")
            seed = gr.Number(value=0, precision=0, label="Rendering seed")
        values = gr.Code(language="json", label="Record values (edit; remove a key to withhold a fact)")
        render_button = gr.Button("Render record")
        record = gr.Textbox(label="Intake record as the model sees it", lines=8)
        label = gr.Textbox(label="Expected call from the hidden criteria")
        apply_button = gr.Button("Ask the model", variant="primary")
        apply_verdict = gr.Markdown()
        apply_call = gr.Textbox(label="Model tool call", lines=3)
        apply_reasoning = gr.Textbox(label="Model reasoning", lines=6)

    demo.load(describe, [policy], [policy_view, case_pick, values])
    policy.change(describe, [policy], [policy_view, case_pick, values])
    case_pick.change(pick_case, [policy, case_pick], [values])
    compile_button.click(
        compile_policy, [policy, temperature], [compile_reasoning, compile_code, compile_summary, compile_table]
    )
    render_button.click(render, [policy, case_pick, values, seed], [record, label])
    apply_button.click(
        apply_policy, [policy, record, values, temperature], [apply_reasoning, apply_call, apply_verdict]
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch()
