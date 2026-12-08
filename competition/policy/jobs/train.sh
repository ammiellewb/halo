#!/usr/bin/env bash
# Reproduce the MedGemma 2 E4B run on one GPU inside the Halo image, from the root of the checkout: rejection-sampling
# SFT on the model's own best replies, a merge, then DPO on its correct-versus-wrong pairs and a second merge:
#
#   bash competition/policy/jobs/train.sh [<output_dir>] [<trainer overrides...>]
#
# Downloads the rows from the project's dataset into /data/when2call (the path the recipes share). The servable
# checkpoint is <output_dir>/dpo/merged. HF_TOKEN must grant the gated base model.
set -euo pipefail

ROWS_REPO=${POL_DATASET_REPO:-ammiellewb/medicare-policy-compilation}
SFT_ROWS=${POL_SFT_ROWS:-medgemma_sft_train_v1.jsonl}
DPO_ROWS=${POL_DPO_ROWS:-medgemma_dpo_train_v1.jsonl}
OUTPUT_DIR=${1:-${HALO_DATA_ROOT:-/data}/checkpoints/policy/medgemma2-e4b-policy}
SFT_CONFIG=competition/policy/configs/sft-medgemma2-e4b-policy-lora-1gpu.yaml
DPO_CONFIG=competition/policy/configs/dpo-medgemma2-e4b-policy-lora-1gpu.yaml

last_checkpoint() { ls -d "$1"/checkpoint-* | sort -t- -k2 -n | tail -1; }

mkdir -p /data/when2call
hf download "$ROWS_REPO" "$SFT_ROWS" "$DPO_ROWS" --repo-type dataset --local-dir /data/when2call

cp -f "/data/when2call/$SFT_ROWS" /data/when2call/offline_grpo_train.jsonl
python scripts/training/sft.py "$SFT_CONFIG" --output_dir="$OUTPUT_DIR/sft" --report_to=none "${@:2}"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$(last_checkpoint "$OUTPUT_DIR/sft")" --output_dir "$OUTPUT_DIR/sft/merged"

cp -f "/data/when2call/$DPO_ROWS" /data/when2call/offline_grpo_train.jsonl
python scripts/training/preference/dpo.py "$DPO_CONFIG" --model_name_or_path="$OUTPUT_DIR/sft/merged" \
  --output_dir="$OUTPUT_DIR/dpo" --report_to=none --learning_rate=5e-6 --num_train_epochs=2 "${@:2}"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$(last_checkpoint "$OUTPUT_DIR/dpo")" --output_dir "$OUTPUT_DIR/dpo/merged"
