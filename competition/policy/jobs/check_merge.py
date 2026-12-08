"""Compare a merged MedGemma checkpoint with its base-plus-adapter on a few greedy generations, inside the Halo image:
    python competition/policy/jobs/check_merge.py <adapter_dir> <merged_dir>
Identical texts mean the merge preserved the adapter; differing texts mean the merge or the adapter mapping is off."""

import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE = "google/medgemma-2-E4B-it"
PROMPTS = [
    "A member requests a knee MRI. The policy covers MRI after six weeks of failed conservative therapy. The record says therapy lasted three weeks. Decide and explain briefly.",
    "Write a Python function evaluate(case: dict) -> dict that returns approve when case['age'] >= 18 and deny otherwise.",
]


def generate(model, processor, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    return processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False)


def main() -> None:
    adapter_dir, merged_dir = sys.argv[1], sys.argv[2]
    processor = AutoProcessor.from_pretrained(BASE)
    base = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
    with_adapter = PeftModel.from_pretrained(base, adapter_dir)
    adapter_texts = [generate(with_adapter, processor, p) for p in PROMPTS]
    del with_adapter, base
    torch.cuda.empty_cache()
    merged = AutoModelForImageTextToText.from_pretrained(merged_dir, dtype=torch.bfloat16, device_map="cuda")
    merged_texts = [generate(merged, processor, p) for p in PROMPTS]
    del merged
    torch.cuda.empty_cache()
    plain = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
    base_texts = [generate(plain, processor, p) for p in PROMPTS]
    for i, (a, m, b) in enumerate(zip(adapter_texts, merged_texts, base_texts, strict=True)):
        print(f"=== prompt {i}: adapter==merged: {a == m} | adapter==base: {a == b}")  # noqa: T201
        print("adapter:", a[:300].replace("\n", " | "))  # noqa: T201
        print("merged: ", m[:300].replace("\n", " | "))  # noqa: T201
        print("base:   ", b[:300].replace("\n", " | "))  # noqa: T201


if __name__ == "__main__":
    main()
