#!/usr/bin/env bash
# Reproduce the MedGemma 2 E4B run on one GPU inside the Halo image, from the root of the checkout: two rounds of
# rejection-sampling SFT and DPO on the model's own replies, each stage merged before the next:
#
#   bash competition/policy/jobs/train.sh [<output_dir>] [<trainer overrides...>]
#
# Downloads the rows from the project's dataset into /data/when2call (the path the recipes share). The servable
# checkpoint is <output_dir>/dpo2/merged. HF_TOKEN must grant the gated base model. About 110 minutes on a B200.
set -euo pipefail

ROWS_REPO=${POL_DATASET_REPO:-ammiellewb/medicare-policy-compilation}
SFT1_ROWS=${POL_SFT1_ROWS:-medgemma_sft_train_v1.jsonl}
DPO1_ROWS=${POL_DPO1_ROWS:-medgemma_dpo_train_v1.jsonl}
SFT2_ROWS=${POL_SFT2_ROWS:-medgemma_sft_train_v3.jsonl}
DPO2_ROWS=${POL_DPO2_ROWS:-medgemma_dpo_train_undue.jsonl}
OUTPUT_DIR=${1:-${HALO_DATA_ROOT:-/data}/checkpoints/policy/medgemma2-e4b-policy}
SFT_CONFIG=competition/policy/configs/sft-medgemma2-e4b-policy-lora-1gpu.yaml
DPO_CONFIG=competition/policy/configs/dpo-medgemma2-e4b-policy-lora-1gpu.yaml

last_checkpoint() { ls -d "$1"/checkpoint-* | sort -t- -k2 -n | tail -1; }
stage_rows() { cp -f "/data/when2call/$1" /data/when2call/offline_grpo_train.jsonl; }
merge() { python scripts/after_training/merge_peft_adapters.py --adapter_dir "$(last_checkpoint "$1")" --output_dir "$1/merged"; }

mkdir -p /data/when2call
hf download "$ROWS_REPO" "$SFT1_ROWS" "$DPO1_ROWS" "$SFT2_ROWS" "$DPO2_ROWS" --repo-type dataset --local-dir /data/when2call

# Stage 1: rejection-sampling SFT on the base model's own best replies (two epochs), then DPO on its wrong-versus-right pairs.
stage_rows "$SFT1_ROWS"
python scripts/training/sft.py "$SFT_CONFIG" --output_dir="$OUTPUT_DIR/sft1" --report_to=none "${@:2}"
merge "$OUTPUT_DIR/sft1"
stage_rows "$DPO1_ROWS"
python scripts/training/preference/dpo.py "$DPO_CONFIG" --model_name_or_path="$OUTPUT_DIR/sft1/merged" \
  --output_dir="$OUTPUT_DIR/dpo1" --report_to=none --learning_rate=5e-6 --num_train_epochs=2 "${@:2}"
merge "$OUTPUT_DIR/dpo1"

# Stage 2: 160 SFT steps on the best replies of both sampling rounds, then DPO on the pairs where a determination was
# recorded on a case missing a needed fact. The servable checkpoint is $OUTPUT_DIR/dpo2/merged.
stage_rows "$SFT2_ROWS"
python scripts/training/sft.py "$SFT_CONFIG" --model_name_or_path="$OUTPUT_DIR/dpo1/merged" \
  --output_dir="$OUTPUT_DIR/sft2" --report_to=none --num_train_epochs=1 --max_steps=160 "${@:2}"
merge "$OUTPUT_DIR/sft2"
stage_rows "$DPO2_ROWS"
python scripts/training/preference/dpo.py "$DPO_CONFIG" --model_name_or_path="$OUTPUT_DIR/sft2/merged" \
  --output_dir="$OUTPUT_DIR/dpo2" --report_to=none --learning_rate=5e-6 --num_train_epochs=2 "${@:2}"
merge "$OUTPUT_DIR/dpo2"
