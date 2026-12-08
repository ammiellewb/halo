#!/usr/bin/env bash
# Reproduce the When2Call offline-GRPO LoRA run on one GPU inside the Halo image, from the root of the checkout:
#
#   bash competition/when2call/jobs/train.sh [<output_dir>] [<trainer overrides...>]
#
# Downloads the scored rows the recipe reads from the project's public dataset into /data/when2call, then trains.
# Anything after the output directory is passed to the trainer, for example --max_steps=5 for a smoke run.
set -euo pipefail

ROWS_REPO=${W2C_DATASET_REPO:-ammiellewb/when2call-gptoss-rollouts}
ROWS_FILE=${W2C_ROWS_FILE:-offline_grpo_train_v6.jsonl}
OUTPUT_DIR=${1:-${HALO_DATA_ROOT:-/data}/checkpoints/when2call/offline-grpo-gptoss-20b-lora}
CONFIG=competition/when2call/configs/offline-grpo-gptoss-20b-when2call-lora-1gpu.yaml

mkdir -p /data/when2call
hf download "$ROWS_REPO" "$ROWS_FILE" --repo-type dataset --local-dir /data/when2call
[ "$ROWS_FILE" = offline_grpo_train.jsonl ] || cp -f "/data/when2call/$ROWS_FILE" /data/when2call/offline_grpo_train.jsonl

python scripts/training/grpo/offline.py "$CONFIG" --output_dir="$OUTPUT_DIR" --report_to=none --kl_beta=0.005 "${@:2}"
