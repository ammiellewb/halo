#!/usr/bin/env bash
# Score a served model on When2Call's test set, from the root of the checkout:
#
#   VLLM_SERVER_URL=http://<host>:8000/v1 bash competition/when2call/jobs/eval.sh <served model name> <seed> [<report path>]
#
# The server is a vLLM instance of Halo's image serving the base release or the tuned checkpoint with the gpt-oss
# flags (competition/SUBMISSION.md gives the launch line). Text replies are classified by openai/gpt-oss-120b through
# OpenRouter: OPENROUTER_API_KEY must be set. Prints the metrics and writes the full report with every item's verdict.
set -euo pipefail

MODEL=${1:?served model name}
SEED=${2:?seed}
REPORT=${3:-${HALO_DATA_ROOT:-/data}/when2call/evals/${MODEL//\//_}-seed${SEED}.json}
: "${VLLM_SERVER_URL:?VLLM_SERVER_URL is the server's OpenAI-compatible base URL, such as http://localhost:8000/v1}"
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY is needed for the judge}"

export W2C_API_BASE_URL=https://openrouter.ai/api/v1 W2C_API_KEY_ENV=OPENROUTER_API_KEY
cd competition/when2call
python eval_when2call.py --base_url "$VLLM_SERVER_URL" --api_key_env VLLM_API_KEY --model "$MODEL" \
  --seed "$SEED" --concurrency 32 --output "$REPORT"
