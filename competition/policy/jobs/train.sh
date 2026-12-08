#!/usr/bin/env bash
# Reproduce the MedGemma 2 E4B rejection-sampling SFT run on one GPU inside the Halo image, from the root of the
# checkout, then fold the adapter into a servable checkpoint:
#
#   bash competition/policy/jobs/train.sh [<output_dir>] [<trainer overrides...>]
#
# Downloads the SFT rows the recipe reads from the project's dataset into /data/when2call (the path the recipes
# share), trains the LoRA, and merges it into <output_dir>/merged. HF_TOKEN must grant the gated base model.
set -euo pipefail

ROWS_REPO=${POL_DATASET_REPO:-ammiellewb/medicare-policy-compilation}
ROWS_FILE=${POL_ROWS_FILE:-medgemma_sft_train_v1.jsonl}
OUTPUT_DIR=${1:-${HALO_DATA_ROOT:-/data}/checkpoints/policy/sft-medgemma2-e4b-lora}
CONFIG=competition/policy/configs/sft-medgemma2-e4b-policy-lora-1gpu.yaml

mkdir -p /data/when2call
hf download "$ROWS_REPO" "$ROWS_FILE" --repo-type dataset --local-dir /data/when2call
cp -f "/data/when2call/$ROWS_FILE" /data/when2call/offline_grpo_train.jsonl

python scripts/training/sft.py "$CONFIG" --output_dir="$OUTPUT_DIR" --report_to=none "${@:2}"
LAST=$(ls -d "$OUTPUT_DIR"/checkpoint-* | sort -t- -k2 -n | tail -1)
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$LAST" --output_dir "$OUTPUT_DIR/merged"
