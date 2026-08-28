import argparse
from pathlib import Path

from datasets import load_dataset


parser = argparse.ArgumentParser(description="Download a sample from a Hugging Face dataset.")
parser.add_argument("--dataset-id", required=True)
parser.add_argument("--config")
parser.add_argument("--split", default="train")
parser.add_argument("--limit", type=int, default=100)
parser.add_argument("--output", default="data/huggingface/raw.jsonl")
args = parser.parse_args()

dataset = load_dataset(args.dataset_id, args.config, split=args.split)
dataset = dataset.select(range(min(args.limit, len(dataset))))
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
dataset.to_json(output, force_ascii=False)
print(f"Saved {len(dataset)} rows to {output.resolve()}")
