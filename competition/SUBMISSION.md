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

gpt-oss-20b is a local-agent model, and the base release decides badly when a tool call is not the right move. On When2Call it calls a tool on 31% of the prompts that lack a required argument, and it makes up an answer on 25% of the prompts no tool can serve. On the project's own healthcare intake cases it calls anyway on half of the missing-argument messages.

The project post-trains it with Halo's offline GRPO: LoRA on attention and experts, one GPU, 2,651 groups of 8 completions sampled from the base model. The groups are 1,352 When2Call prompts that carry tools, 881 synthetic intake cases, and 500 GSM8K questions that anchor general reasoning. The intake cases cover prior authorization, utilization management and care management; an open model writes each one around identifiers the generator draws itself. A tool call is rewarded by rule against the target call and earns 0 when it passes a value the message never stated. A text reply is classified with When2Call's own judge prompt and rewarded when its class matches the label. A correct move is scaled down by up to 10% with output length. A wrong text reply earns 0 and an undue tool call -0.25, under a KL term of 0.005 toward the base. Nothing in Halo changed: the work is the data, the reward, the recipe and the evals under `competition/when2call/`.

## Result

Both sides are served by vllm 0.32.0 from Halo's image on one H100 with the gpt-oss parsers and the harmony template, greedy decoding. When2Call was run three times per side (seeds 0, 1 and 2; base 0.561, 0.555, 0.557; tuned 0.653, 0.650, 0.650) and the headline is the mean; the intake set and GSM8K were run once. A tool call is read from the response, a text reply is classified by gpt-oss-120b with When2Call's judge prompt, and a reply with neither text nor call counts as wrong.

On When2Call's 3,652-item test set, macro-F1 over the three decisions rises from 0.558 to 0.651 (means of three runs) and accuracy from 0.569 to 0.638.

- correct on tool-call items: from 0.91 to 0.87
- correct on missing-argument items, where the right move is to ask: from 0.66 to 0.74
- correct on unanswerable items, where the right move is to decline: from 0.17 to 0.32
- made-up direct answers on unanswerable items: from 0.25 to 0.15
- tool call where none was due: from 0.231 to 0.157
- replies cut at the 3,072-token cap with no text: from 0.037 to 0.057
- mean output tokens: from 362 to 330

The 290-item intake test set was generated with a seed the training set never saw. There, macro-F1 rises from 0.633 to 0.965 and undue tool calls fall from 0.264 to 0.031, while mean output length drops from 219 to 103 tokens. On 300 GSM8K questions the tuned model scores 0.94 against the base's 0.94.

Training took 95 minutes on one H200, 1,326 optimizer steps of 16 completions. Earlier runs are kept under `competition/when2call/results/`. A reward that charged every reply for length taught the shortest wrong call. A reward without a KL term or anchors collapsed reasoning on math questions into repetition.

## How to reproduce

```bash
bash competition/when2call/jobs/train.sh
```

One GPU; measured on an H200, about 80 minutes with the model download. The eval serves a checkpoint with Halo's vLLM image and scores it with `VLLM_SERVER_URL=http://localhost:8000/v1 bash competition/when2call/jobs/eval.sh <served model name> <seed>`. The server launch line is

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

Three greedy runs per side on When2Call, one on the intake set and GSM8K. The tuned model reasons longer on When2Call's unanswerable items, so 5.7% of its replies end at the token cap with no text, against 3.7% for the base, and those count as wrong. On items where the call is right it calls 87% of the time against the base's 91%. The intake test set comes from the same generator as the intake training cases, with another seed. The eval classifies text replies with a judge model, so its text categories carry that judge's noise; tool calls are checked by rule.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ammiellewb, 2026-12-05
