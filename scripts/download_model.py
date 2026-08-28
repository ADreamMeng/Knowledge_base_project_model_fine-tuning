import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


parser = argparse.ArgumentParser(description="Download a Hugging Face model locally.")
parser.add_argument("--repo-id", default="Qwen/Qwen3-8B")
parser.add_argument("--output-dir", default="models/Qwen3-8B")
args = parser.parse_args()

output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id=args.repo_id, local_dir=output_dir)
print(f"Model saved to {output_dir.resolve()}")
