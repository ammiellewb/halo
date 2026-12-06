#!/usr/bin/env bash
# Launch the When2Call offline-GRPO LoRA run on HuggingFace Jobs, one H200, from the root of the checkout.
#
#   bash competition/when2call/jobs/train_hf_job.sh [--smoke] [--dry-run]
#
# The job runs the public Hopper image with this checkout's halo/, scripts/ and jinja-templates/ mounted over the
# image's copies, the scored rows from the private dataset repo, and writes to the halo-runs bucket. The .env at the
# repo root provides HF_TOKEN; HF Jobs needs the token to carry job.write.
set -euo pipefail

IMAGE=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
FLAVOR=${HALO_FLAVOR:-h200}
DATASET_REPO=${W2C_DATASET_REPO:-ammiellewb/when2call-gptoss-rollouts}
BUCKET=${W2C_BUCKET:-ammiellewb/halo-runs}
CONFIG=/workspace/competition/when2call/configs/offline-grpo-gptoss-20b-when2call-lora-1gpu.yaml
NAME=w2c-offline-grpo-gptoss-20b
TIMEOUT=4h
extra=()
mode=run
for arg in "$@"; do
  case "$arg" in
    --smoke) NAME=$NAME-smoke; TIMEOUT=1h; extra+=(--max_steps=10 --save_strategy=no --eval_strategy=no) ;;
    --dry-run) mode=dry-run ;;
    *) echo "unknown option $arg" >&2; exit 2 ;;
  esac
done

set -a; [ -f .env ] && . ./.env; set +a
: "${HF_TOKEN:?HF_TOKEN is not set: put it in the repo-root .env}"

flag=--detach
[ "$mode" = dry-run ] && flag=--dry-run
hf jobs run "$flag" \
  --name "$NAME" \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/outputs/hf \
  -e HF_DATASETS_CACHE=/outputs/hf/datasets \
  -e HALO_DATA_ROOT=/outputs \
  -v ./halo:/workspace/halo:ro \
  -v ./scripts:/workspace/scripts:ro \
  -v ./jinja-templates:/workspace/jinja-templates:ro \
  -v ./competition/when2call/configs:/workspace/competition/when2call/configs:ro \
  -v "hf://datasets/$DATASET_REPO:/data/when2call:ro" \
  -v "hf://buckets/$BUCKET:/outputs" \
  "$IMAGE" -- \
  halo launch grpo/offline "$CONFIG" -n 1 -- "${extra[@]}"
