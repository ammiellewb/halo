# Submission

Track: ft-gemma (MedGemma 2 E4B, a Gemma 4 model under the HAI-DEF terms; ft-hf if the judges rule it outside the Gemma track)
Model: google/medgemma-2-E4B-it
Team lead: @ammiellewb
Branch: work-medgemma

Acknowledgment: @ammiellewb, 2026-12-05

## What it does

A utilization-management intake assistant that reads a real Medicare coverage policy. It either compiles the policy
into an executable checker or applies it to one request, where it records the determination the record supports or
asks for the one fact the record lacks and the policy needs. Every output is decision support for a human reviewer; the model never
issues a determination.

The base model does both jobs badly for one reason: it does not stop. Sampling at its recommended temperature, 29% of
its checkers finish and run, its replies to a request average 2,300 tokens, and one reply in eight runs out of tokens.
After post-training on its own shortest correct replies, 52% of its checkers run, replies average 1,694
tokens, 6.9% run out, and GSM8K is unchanged or better.

## Data

641 policies: 490 Medicare Local Coverage Determinations and 143 National Coverage Determinations (public domain,
CMS exports), plus 8 tau2-bench service-policy sections (MIT) as a transfer set. `openai/gpt-oss-120b` extracted a
structured spec from each policy text. A spec is a request schema and the criteria as predicates, in the order the
policy states them. A spec is kept only when the same model, reading the policy alone, decides five of six generated cases the way
the spec does; 30% of policies were dropped by that gate. Cases are generated from the spec by code, so every label is
correct by construction. Values sit on the policy's thresholds, "order" cases pit a missing fact against a failing
criterion, and records carry form fields no criterion reads. Policies are split into 538 train and 95 held-out.

Training rows are rejection-sampling SFT rows. For each of 2,690 training prompts, 8 replies were sampled from the base
at temperature 1 and scored by rule: a checker on hidden cases in a sandbox, a tool call against the expected move.
The shortest correct reply was kept. 855 policy rows plus 445 GSM8K anchors, then DPO on 575 correct-versus-wrong pairs from the same samples.

## Results

Held-out policies (95), temperature 1, three repeats per side, served by vllm 0.32.0 from Halo's image with the
Gemma 4 tool and reasoning parsers. Compile: the share of checkers that run, and their accuracy on 10 hidden cases.
Apply: accuracy over approve, deny and needs-information, with the exact field named.

| | base | tuned |
|---|---|---|
| Compile: checkers that run | 29% | 52% |
| Compile: hidden-case accuracy | 0.261 | 0.422 |
| Apply: accuracy / macro-F1 | 0.747 / 0.812 | 0.782 / 0.829 |
| Apply: determination recorded on a case missing a needed fact | 31% | 29% |
| Apply: mean output tokens | 2,337 | 1,694 |
| Replies that ran out of tokens | 12.6% | 6.9% |
| GSM8K, 300 test items | 0.863 | 0.899 |

Offline GRPO on the same rollouts is reported beside it. A conservative run matches these gains at its step-300
checkpoint (KL to base 0.006 nats) and loses them all by the end; every faster run collapsed under sampling.
The reports are under `competition/policy/results/`.

## Limits

Three sampled runs per side on the held-out set; the transfer set is 8 policies. The behavior that moved least
is recording a determination when a fact is missing: 29% of those cases, against 31% before. The held-out
cases come from the same generator as the training cases, on other policies. The judges' fresh items can come from the
generator on policies of their choice, or from any policy they paste in. The checker task is scored by a
sandbox and needs no judge.

## Reproduce

`bash competition/policy/jobs/train.sh` inside the Halo image on one GPU downloads the rows, trains the LoRA and
merges it (55 minutes on a B200; HF_TOKEN must grant the gated base). Serve the merged checkpoint:

```bash
vllm serve <checkpoint> --served-model-name policy --dtype auto --max-model-len 16384 --enable-auto-tool-choice \
  --tool-call-parser gemma4 --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja
```

then `VLLM_SERVER_URL=http://localhost:8000/v1 bash competition/policy/jobs/eval.sh policy <seed>`.
