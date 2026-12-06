# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: none yet
- Team lead: @ammiellewb
- Branch of the public fork that holds the final code: work

## What changed and why

gpt-oss-20b is a local-agent model, and the base release decides badly when a tool call is not the right move: on When2Call it calls a tool on 31% of the prompts that lack a required argument and makes up an answer on 25% of the prompts no tool can serve. The project post-trains it with Halo's offline GRPO (LoRA on attention and experts, one GPU) on 1,500 When2Call prompts with 8 completions each sampled from the base model. A tool call is rewarded by rule against the target call; a text reply is classified with When2Call's own judge prompt and rewarded when its class matches the label; a correct move is scaled down by up to 10% with output length, a wrong text reply earns 0 and an undue tool call earns -0.5. Nothing in Halo changed: the work is the data pipeline, the reward, the recipe and the eval under `competition/when2call/`.

## Result

On the full When2Call test set (3,652 items, greedy, one seed, served by vllm 0.32.0 from Halo's image on one H100 with the gpt-oss parsers and the harmony template), macro-F1 over the three decisions rises from 0.601 (base) to 0.679 (checkpoint-728 of the first epoch), accuracy from 0.605 to 0.682, and mean output length falls from 362 to 163 tokens.

- correct on tool-call items: 0.91 → 0.96
- correct on missing-argument items (asks the user): 0.66 → 0.61
- correct on unanswerable items (declines): 0.26 → 0.47
- made-up direct answers on unanswerable items: 0.25 → 0.09
- tool call where none was due: 0.233 → 0.289 (the one regression)
- mean output tokens: 362 → 163

Training: one H200, 728 optimizer steps of 16 completions, 41.5 minutes. Reports with every item's verdict: `competition/when2call/results/`.

## How to reproduce

```bash
bash competition/when2call/jobs/train.sh
```

One GPU; measured on an H200, about 50 minutes with the model download. The eval serves a checkpoint with Halo's vLLM image and scores it with `VLLM_SERVER_URL=http://localhost:8000/v1 bash competition/when2call/jobs/eval.sh <served model name> <seed>`; the server launch line is

```bash
vllm serve <checkpoint or unsloth/gpt-oss-20b-BF16> --served-model-name policy --port 8000 --dtype auto --max-model-len 16384 \
  --moe-backend triton --enable-prefix-caching --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
```

## What it builds on

- [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call): the prompts, tools and labels of the training set, the test set, the judge prompt and the evaluation design (Ross, Mahabaleshwarkar, Suhara, NAACL 2025; CC-BY-4.0 data, Apache-2.0 code)
- [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), the source of When2Call's training prompts, and BFCL v2 live, the source of its test prompts

## Limits

One seed and one training run so far. The first epoch's checkpoint calls a tool where none is due more often than the base (0.289 against 0.233), while every other decision improved; the second run corrects the reward that caused it. The general check on unrelated tasks has not been run. The eval classifies text replies with a judge model, so its text categories carry that judge's noise; tool calls are checked by rule.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ammiellewb, 2026-12-05
