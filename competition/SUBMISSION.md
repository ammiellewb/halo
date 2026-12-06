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

gpt-oss-20b is a local-agent model, and the base release decides badly when a tool call is not the right move. On When2Call it calls a tool on 31% of the prompts that lack a required argument, and it makes up an answer on 25% of the prompts no tool can serve.

The project post-trains it with Halo's offline GRPO: LoRA on attention and experts, one GPU, 1,500 When2Call prompts with 8 completions each sampled from the base model. A tool call is rewarded by rule against the target call. A text reply is classified with When2Call's own judge prompt and rewarded when its class matches the label. A correct move is scaled down by up to 10% with output length, a wrong text reply earns 0, and an undue tool call earns -0.5. Nothing in Halo changed: the work is the data pipeline, the reward, the recipe and the eval under `competition/when2call/`.

## Result

The eval is the full When2Call test set of 3,652 items, greedy decoding, one seed. Both sides are served by vllm 0.32.0 from Halo's image on one H100 with the gpt-oss parsers and the harmony template. Macro-F1 over the three decisions rises from 0.601 for the base to 0.732 for the tuned model, accuracy from 0.605 to 0.731, and mean output length falls from 362 to 274 tokens.

- correct on tool-call items: from 0.91 to 0.86
- correct on missing-argument items, where the right move is to ask: from 0.66 to 0.70
- correct on unanswerable items, where the right move is to decline: from 0.26 to 0.62
- made-up direct answers on unanswerable items: from 0.25 to 0.03
- tool call where none was due: from 0.233 to 0.160
- mean output tokens: from 362 to 274
- replies cut at the 3,072-token cap: from 0.036 to 0.063

Training took 40 minutes on one H200, 728 optimizer steps of 16 completions. An earlier run whose reward charged every reply for length, wrong ones included, reached 0.679 but called a tool where none was due more often than the base; its report is kept beside the others. The reports with every item's verdict are under `competition/when2call/results/`.

## How to reproduce

```bash
bash competition/when2call/jobs/train.sh
```

One GPU; measured on an H200, about 50 minutes with the model download. The eval serves a checkpoint with Halo's vLLM image and scores it with `VLLM_SERVER_URL=http://localhost:8000/v1 bash competition/when2call/jobs/eval.sh <served model name> <seed>`. The server launch line is

```bash
vllm serve <checkpoint or unsloth/gpt-oss-20b-BF16> --served-model-name policy --port 8000 --dtype auto --max-model-len 16384 \
  --moe-backend triton --enable-prefix-caching --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
```

## What it builds on

- [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) by Ross, Mahabaleshwarkar and Suhara, NAACL 2025: the prompts, tools and labels of the training set, the test set, the judge prompt and the evaluation design. The data is CC-BY-4.0 and the code Apache-2.0.
- [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), the source of When2Call's training prompts, and BFCL v2 live, the source of its test prompts

## Limits

One seed. The tuned model is more cautious than the base: on items where the call is right it calls 86% of the time against 91%, and it reasons longer on unanswerable prompts, so 6.3% of replies hit the 3,072-token cap against 3.6%. The general check on unrelated tasks has not been run. The eval classifies text replies with a judge model, so its text categories carry that judge's noise; tool calls are checked by rule.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ammiellewb, 2026-12-05
