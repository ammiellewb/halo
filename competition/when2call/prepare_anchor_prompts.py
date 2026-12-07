"""Anchor prompts that keep the model's general reasoning in place: GSM8K training questions with no tools.

Each row has the shape the rollout generator and the scorer read, with the label `gsm8k` and the gold answer as the
target, so a sampled reply is rewarded by its boxed answer alone. Training on When2Call prompts without such an anchor
taught the model to deliberate without end on any question that arrived without tools."""

import argparse
import json
import logging
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from settings import DATA_DIR, configure_logging

logger = logging.getLogger(__name__)

GSM8K_TRAIN = ("openai/gsm8k", "main/train-00000-of-00001.parquet")
INSTRUCTION = "Solve the problem step by step. End with the final numeric answer in \\boxed{}."


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "prompts_anchor_gsm8k.jsonl")
    args = parser.parse_args()

    table = pq.read_table(hf_hub_download(GSM8K_TRAIN[0], GSM8K_TRAIN[1], repo_type="dataset")).to_pylist()
    random.Random(args.seed).shuffle(table)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for index, item in enumerate(table[: args.count]):
            row = {
                "id": f"gsm8k-train-{index}",
                "prompt": [{"role": "user", "content": f"{item['question']}\n\n{INSTRUCTION}"}],
                "tools": [],
                "label": "gsm8k",
                "target_call": None,
                "gold_answer": item["answer"].split("####")[-1].strip(),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info(f"wrote {min(args.count, len(table))} anchor prompts to {args.output}")


if __name__ == "__main__":
    main()
