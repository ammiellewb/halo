#!/usr/bin/env bash
# Score a served model on the policy tasks and the GSM8K check, from the root of the checkout:
#
#   VLLM_SERVER_URL=http://<host>:8000/v1 bash competition/policy/jobs/eval.sh <served model name> <seed> [<out dir>]
#
# The server is a vLLM instance of Halo's image serving the base release or the tuned checkpoint with the Gemma 4
# flags (competition/SUBMISSION.md gives the launch line). One sample per item at temperature 1, the sampling both
# model cards recommend; the seed names the repeat. Rewards are rule-based: no judge or API key is needed. Prints
# the held-out and transfer metrics and the GSM8K accuracy and writes the per-item reports under results/.
set -euo pipefail

MODEL=${1:?served model name}
SEED=${2:?seed}
OUT=${3:-${HALO_DATA_ROOT:-/data}/policy/evals/${MODEL//\//_}}
: "${VLLM_SERVER_URL:?VLLM_SERVER_URL is the OpenAI-compatible base URL of the server, such as http://localhost:8000/v1}"
export W2C_API_BASE_URL=$VLLM_SERVER_URL W2C_API_KEY_ENV=VLLM_API_KEY VLLM_API_KEY=${VLLM_API_KEY:-none}

mkdir -p "$OUT"
cd competition/policy
cat data/prompts_heldout.jsonl data/prompts_transfer.jsonl data/prompts_gsm8k_test.jsonl > "$OUT/prompts.jsonl"
python ../when2call/generate_rollouts.py --prompts "$OUT/prompts.jsonl" --output "$OUT/eval_rollouts_seed$SEED.jsonl" \
  --model "$MODEL" --n 1 --min_samples 1 --temperature 1.0 --max_tokens 6000 --concurrency 32 --message_shape gemma4
python summarize_evals.py --rollouts "$OUT/eval_rollouts_seed$SEED.jsonl" --tag "${MODEL//\//_}-seed$SEED"
python gsm8k_report.py --rollouts "$OUT/eval_rollouts_seed$SEED.jsonl" --output "results/${MODEL//\//_}-gsm8k-seed$SEED.json" --tag "${MODEL//\//_}-gsm8k-seed$SEED"
