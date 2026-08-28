#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/root/autodl-tmp/finetune_proj}"

mkdir -p \
  "$PROJECT_DIR/data/custom" \
  "$PROJECT_DIR/data/huggingface" \
  "$PROJECT_DIR/models/Qwen3-8B" \
  "$PROJECT_DIR/outputs/smoke" \
  "$PROJECT_DIR/outputs/qlora" \
  "$PROJECT_DIR/outputs/evaluation" \
  "$PROJECT_DIR/logs/tensorboard"

if [ -e /root/tf-logs ] && [ ! -L /root/tf-logs ]; then
  echo "/root/tf-logs 已存在且不是软连接，请先确认其中数据后再处理。" >&2
  exit 1
fi

ln -sfn "$PROJECT_DIR/logs/tensorboard" /root/tf-logs
echo "项目目录：$PROJECT_DIR"
ls -ld /root/tf-logs
