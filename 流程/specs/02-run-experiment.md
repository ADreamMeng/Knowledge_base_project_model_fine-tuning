# Spec 02：运行并检查一日实验

## 目标

按照根目录 `README.md` 运行现有脚本，不重新搭建框架：

1. `scripts/init_cloud.sh`；
2. `scripts/download_model.py`；
3. `src/train_qlora.py --smoke`；
4. `src/train_qlora.py`；
5. `src/evaluate.py`。

## 验收

- 冒烟和正式训练产生 LoRA Adapter；
- `/root/tf-logs` 下存在 TensorBoard event 文件；
- Scalars 中存在训练 loss 和前后能力指标；
- Text 中存在微调前后回答样例；
- `outputs/evaluation` 中存在 CSV、JSON 和 PNG。

只有脚本报错或输出不符合验收时才修改代码，并保持最小改动。
