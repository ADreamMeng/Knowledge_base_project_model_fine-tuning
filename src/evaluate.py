"""Compare the base model and its LoRA adapter on one test set."""

import argparse
import csv
import gc
import json
import re
from collections import Counter
from pathlib import Path


def score(answer, reference):
    answer_chars, reference_chars = list(answer.replace(" ", "")), list(reference.replace(" ", ""))
    overlap = sum((Counter(answer_chars) & Counter(reference_chars)).values())
    precision = overlap / len(answer_chars) if answer_chars else 0.0
    recall = overlap / len(reference_chars) if reference_chars else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    expected, predicted = set(re.findall(r"\[S\d+\]", reference)), set(re.findall(r"\[S\d+\]", answer))
    citation = len(expected & predicted) / len(expected) if expected else float(not predicted)
    return f1, citation


def load_model(model_path, adapter_path=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype),
    )
    return (PeftModel.from_pretrained(model, adapter_path) if adapter_path else model), tokenizer


def generate_all(model, tokenizer, rows, max_new_tokens):
    import torch

    answers = []
    for row in rows:
        inputs = tokenizer.apply_chat_template(row["messages"][:-1], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answers.append(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    return answers


def main():
    parser = argparse.ArgumentParser(description="Compare base and QLoRA models.")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--adapter", default="outputs/qlora")
    parser.add_argument("--test-file", default="data/custom/test.jsonl")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--tensorboard-dir", default="logs/tensorboard/evaluation")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import torch
    from torch.utils.tensorboard import SummaryWriter

    rows = [json.loads(line) for line in Path(args.test_file).read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError("Test file is empty.")
    model, tokenizer = load_model(args.model)
    base_answers = generate_all(model, tokenizer, rows, args.max_new_tokens)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    model, tokenizer = load_model(args.model, args.adapter)
    tuned_answers = generate_all(model, tokenizer, rows, args.max_new_tokens)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    totals = [0.0, 0.0, 0.0, 0.0]
    with (output_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "reference", "base_answer", "tuned_answer", "base_f1", "tuned_f1", "base_citation", "tuned_citation"])
        for index, (row, base, tuned) in enumerate(zip(rows, base_answers, tuned_answers), 1):
            reference = row["messages"][-1]["content"]
            base_f1, base_citation = score(base, reference)
            tuned_f1, tuned_citation = score(tuned, reference)
            writer.writerow([row.get("id", index), reference, base, tuned, base_f1, tuned_f1, base_citation, tuned_citation])
            totals = [a + b for a, b in zip(totals, [base_f1, tuned_f1, base_citation, tuned_citation])]
    keys = ["base_f1", "tuned_f1", "base_citation", "tuned_citation"]
    metrics = {key: value / len(rows) for key, value in zip(keys, totals)}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    writer = SummaryWriter(args.tensorboard_dir)
    writer.add_scalar("ability/character_f1", metrics["base_f1"], 0)
    writer.add_scalar("ability/character_f1", metrics["tuned_f1"], 1)
    writer.add_scalar("ability/citation_recall", metrics["base_citation"], 0)
    writer.add_scalar("ability/citation_recall", metrics["tuned_citation"], 1)
    writer.add_text("ability/step_meaning", "step 0 = 基座模型；step 1 = QLoRA 微调模型")
    for index, (row, base, tuned) in enumerate(zip(rows[:5], base_answers[:5], tuned_answers[:5]), 1):
        reference = row["messages"][-1]["content"]
        text = f"**参考答案**\n\n{reference}\n\n**基座模型**\n\n{base}\n\n**微调模型**\n\n{tuned}"
        writer.add_text(f"examples/example_{index}", text)
    writer.close()
    x = [0, 1]
    plt.bar([-0.18, 0.82], [metrics["base_f1"], metrics["base_citation"]], 0.36, label="Base")
    plt.bar([0.18, 1.18], [metrics["tuned_f1"], metrics["tuned_citation"]], 0.36, label="QLoRA")
    plt.xticks(x, ["Character F1", "Citation recall"])
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "before_after.png", dpi=160)


if __name__ == "__main__":
    main()
