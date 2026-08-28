# Qwen3-8B 旅游知识库 QLoRA 微调实践

这是一个在一天内完成的 QLoRA 学习项目：使用30份旅游知识库 Markdown 文档构造小规模监督微调数据，在 AutoDL 的 RTX 5090 上对 Qwen3-8B 进行4-bit QLoRA 微调，并用同一测试集比较基座模型和微调模型。

本项目面向“完整走通一次微调流程”，不是生产级训练框架。

## 实验结果

测试集包含12条未参与训练的旅游问答。基座模型和 LoRA 模型使用相同输入与生成参数。

| 指标 | Qwen3-8B 基座模型 | Qwen3-8B + LoRA | 绝对提升 |
|---|---:|---:|---:|
| Character F1 | 0.2352 | **0.7458** | +0.5106 |
| 引用召回率 | 0.2500 | **0.8333** | +0.5833 |

正式训练结果：

| 项目 | 结果 |
|---|---:|
| 训练样本 | 60 |
| 验证样本 | 12 |
| 测试样本 | 12 |
| Epoch | 2 |
| 优化步数 | 16 |
| 可训练参数 | 43,646,976 |
| 可训练参数占比 | 0.5301% |
| 平均 train loss | 0.3319 |
| 最终 eval loss | 0.1879 |
| 最终 eval token accuracy | 0.9546 |
| 训练耗时 | 约26秒 |
| LoRA Adapter 大小 | 约84MB |

结果表明，模型在这批小型测试题上更能按照检索资料回答并输出 `[S1]` 引用。由于测试集只有12条，且答案来自同领域资料，这些数字适合验证流程和观察趋势，不代表通用能力或生产效果。

训练与评测结果截图：

![模型微调后各项指标变化](图片/1.模型微调后各项参数的能力提升.png)

微调后模型能够依据给定 context 回答并标注证据：

![模型依据 context 做出引用回答](图片/2.模型依据context做出索引回答.png)

当 context 中没有答案时，模型能够拒绝编造：

![context 中没有答案时模型拒答](图片/3.context知识库中没有的拒答.png)

## 技术方案

- 基座模型：Qwen3-8B
- 训练方法：SFT + QLoRA
- 量化：4-bit NF4 + double quantization
- LoRA：rank 16、alpha 32、dropout 0.05、`all-linear`
- 训练精度：BF16（不支持时回退 FP16）
- batch size：1
- gradient accumulation：8
- learning rate：`1e-4`
- max length：2048
- 数据格式：TRL conversational `messages`
- 训练监控：TensorBoard

本次实际环境：

- AutoDL
- NVIDIA GeForce RTX 5090，31.4GB 显存
- PyTorch 2.8.0 + CUDA 12.8
- NVIDIA Driver 580.76.05

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── data/
│   ├── context.example.txt         # 交互测试用检索资料示例
│   └── custom/
│       ├── train.jsonl             # 60条训练数据
│       ├── validation.jsonl        # 12条验证数据
│       ├── test.jsonl              # 12条独立测试数据
│       └── test.example.jsonl
├── scripts/
│   ├── init_cloud.sh               # AutoDL目录和TensorBoard软连接
│   ├── download_model.py           # 下载Qwen3-8B
│   ├── download_hf_data.py         # 可选：下载HF数据集样本
│   └── build_tourism_data.py       # 从旅游Markdown生成三份JSONL
├── src/
│   ├── train_qlora.py              # 冒烟/正式QLoRA训练
│   ├── evaluate.py                 # 基座与LoRA前后对比
│   ├── chat.py                     # 单条命令行测试
│   └── interactive_chat.py         # 连续提问并流式观察生成
├── 流程/
│   ├── specs/
│   └── prompts/
└── 图片/
    ├── 1.模型微调后各项参数的能力提升.png
    ├── 2.模型依据context做出索引回答.png
    └── 3.context知识库中没有的拒答.png
```

以下目录由 `.gitignore` 排除，不应直接提交 GitHub：

```text
models/                              # 约18GB基座模型
outputs/                             # Adapter、checkpoint和评测结果
logs/                                # TensorBoard events
```

## 当前本地训练产物

本地已经从 AutoDL 拉取以下远程实验数据：

```text
logs/tensorboard/
├── smoke/events.out.tfevents.*      # 冒烟训练日志
├── qlora/events.out.tfevents.*      # 正式训练日志
└── evaluation/events.out.tfevents.* # 微调前后评测日志

outputs/smoke/checkpoint-3/           # 部分冒烟检查点文件
```

当前本地的 `outputs/smoke/checkpoint-3/adapter_model.safetensors` 只有约2.1MB，而完整 Adapter 约84MB，因此该文件是未完整拉取的截断文件，不能用于推理或恢复训练。`outputs/qlora` 目前只是空目录，`outputs/evaluation` 尚未拉取；README 中的正式训练与评测数据来自 AutoDL 实际运行结果、TensorBoard 日志和保留的截图。

这些目录仍由 `.gitignore` 排除，避免误将训练权重、checkpoint 和日志提交到 GitHub。若要在本地运行微调后模型，需要从 AutoDL 重新完整下载 `outputs/qlora`。

## 数据构建

原始知识库包含30份 Markdown，覆盖：

- 城市：成都、杭州、三亚、厦门、云南、张家界；
- 类型：交通指南、景点攻略、线路推荐、美食推荐、酒店信息。

数据生成命令：

```bash
python scripts/build_tourism_data.py \
  --source-dir /path/to/tourism-markdown \
  --output-dir data/custom
```

每条数据使用 conversational messages：

```json
{"messages":[{"role":"system","content":"只能依据检索资料回答；资料不足时说明无法确认；回答末尾必须标注证据编号。"},{"role":"user","content":"问题：……\n\n检索资料：\n[S1] ……"},{"role":"assistant","content":"…… [S1]"}]}
```

生成器按 Markdown 小节抽取证据，固定随机种子为42，并将证据小节隔离到训练、验证和测试集合。测试集不参与训练。

## 在 AutoDL 复现实验

### 1. 上传代码

将仓库上传或克隆到 AutoDL 数据盘：

```bash
cd /root/autodl-tmp
git clone <YOUR_GITHUB_REPOSITORY_URL> finetune_proj
cd finetune_proj
```

也可以上传 ZIP 后解压到 `/root/autodl-tmp/finetune_proj`。

### 2. 初始化 TensorBoard

```bash
bash scripts/init_cloud.sh
```

脚本创建：

```text
/root/tf-logs -> /root/autodl-tmp/finetune_proj/logs/tensorboard
```

AutoDL 默认从 `/root/tf-logs` 读取 event 文件。若该路径已经是空目录：

```bash
rmdir /root/tf-logs
bash scripts/init_cloud.sh
```

`rmdir` 只能删除空目录，不会误删已有日志。

### 3. 在无卡模式安装依赖

AutoDL 无卡模式中 `nvidia-smi` 显示 `No devices were found`、`torch.cuda.is_available()` 为 `False` 是正常现象。

```bash
pip install --upgrade pip -i https://pypi.org/simple
pip install -r requirements.txt -i https://pypi.org/simple
```

显式指定官方 PyPI 是因为本次 AutoDL 默认阿里云镜像曾出现：

```text
No matching distribution found for accelerate
```

验证依赖：

```bash
python -c "import torch, transformers, datasets, peft, trl, bitsandbytes; print('dependencies ok')"
```

### 4. 下载基座模型

```bash
source /etc/network_turbo
hf auth login
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=600
python scripts/download_model.py
```

本次环境中 Hugging Face Xet/CAS 通道即使登录后仍返回 `401 Unauthorized`，因此禁用 Xet，改用普通 HTTP。网络不稳定或无卡模式内存较小时，可单并发断点续传：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-8B', local_dir='models/Qwen3-8B', max_workers=1)"
```

长时间下载建议放进 `screen`：

```bash
screen -S model_download
# 在screen内执行下载命令
# 按 Ctrl+A，再按 D，退出但保持后台运行
screen -ls
screen -r model_download
```

完整模型应包含 `model-00001-of-00005.safetensors` 至 `model-00005-of-00005.safetensors`，本次下载后约18GB。

### 5. 检查数据

```bash
wc -l data/custom/train.jsonl
wc -l data/custom/validation.jsonl
wc -l data/custom/test.jsonl
```

预期分别为60、12、12。

```bash
python -c "import json,pathlib; files=['train.jsonl','validation.jsonl','test.jsonl']; [json.loads(line) for f in files for line in (pathlib.Path('data/custom')/f).read_text(encoding='utf-8').splitlines()]; print('data ok')"
```

### 6. 切换有卡模式并检查 GPU

```bash
cd /root/autodl-tmp/finetune_proj
nvidia-smi
export OMP_NUM_THREADS=4
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

设置 `OMP_NUM_THREADS=4` 是因为本次环境原值无效，曾出现 `libgomp: Invalid value for environment variable OMP_NUM_THREADS`。

### 7. 冒烟训练

```bash
python src/train_qlora.py --smoke
```

冒烟训练最多读取20条训练数据，输出到 `outputs/smoke`。本次完成6步，平均 train loss 为0.7013，eval loss 从1.414下降到0.8992。

成功标准：

- 仅约0.53%参数可训练；
- loss 无 NaN/Inf；
- `outputs/smoke/adapter_model.safetensors` 存在；
- `logs/tensorboard/smoke` 中存在 event 文件。

显存不足时：

```bash
python src/train_qlora.py --smoke --gradient-checkpointing --max-length 1024
```

### 8. 正式微调

```bash
python src/train_qlora.py
```

正式 Adapter 保存到 `outputs/qlora`，TensorBoard 日志写到 `logs/tensorboard/qlora`。

当前脚本显式使用 `TensorBoardCallback`，兼容不再接受 `logging_dir` 参数的新版 `SFTConfig`。本次调试前的旧写法曾报错：

```text
TypeError: SFTConfig.__init__() got an unexpected keyword argument 'logging_dir'
```

### 9. 微调前后评测

```bash
python src/evaluate.py
```

评测脚本按以下顺序执行：

1. 4-bit加载 `models/Qwen3-8B`，生成基座回答；
2. 释放显存；
3. 重新加载基座并挂载 `outputs/qlora`；
4. 在同一 `test.jsonl` 上生成 LoRA 回答；
5. 输出指标、逐题对比、图表和 TensorBoard events。

输出文件：

```text
outputs/evaluation/comparison.csv
outputs/evaluation/metrics.json
outputs/evaluation/before_after.png
logs/tensorboard/evaluation/events.out.tfevents.*
```

## 如何阅读 TensorBoard

左侧三个 run：

- `smoke`：冒烟训练；
- `qlora`：正式微调；
- `evaluation`：基座与 LoRA 能力对比。

查看正式训练时只勾选 `qlora`：

- `eval/loss`：越低越好，本次最终为0.1879；
- `eval/mean_token_accuracy`：越高越好，本次最终为0.9546；
- `eval/entropy`：本次从约0.23降至0.1675，表示输出更加确定；
- runtime、tokens、samples/sec 反映性能，不代表答案质量。

查看前后能力时只勾选 `evaluation`：

- `ability/character_f1`：step 0 为基座0.2352，step 1 为 LoRA 0.7458；
- `ability/citation_recall`：step 0 为基座0.25，step 1 为 LoRA 0.8333；
- `Text` 页签：查看最多5条参考答案、基座回答和 LoRA 回答。

只有两个对比点时，将 TensorBoard Smoothing 调为0，并查看 `Value` 而不是 `Smoothed`。训练结束后右上角显示 `INACTIVE` 只代表没有新日志写入，不是故障。

## 基座模型与 LoRA Adapter

QLoRA 不会修改18GB基座权重：

```text
微调前 = models/Qwen3-8B
微调后 = models/Qwen3-8B + outputs/qlora
```

`outputs/smoke` 只用于流程验证，最终 Adapter 是 `outputs/qlora`。

## 单条测试

仓库已经提供包含检索资料的示例文件 `data/context.example.txt`，内容格式如下：

```text
[S1] 三亚湾更偏到达便利和城市生活，亚龙湾更偏成熟海滨度假，海棠湾更偏高端酒店和免税购物。
```

基座模型：

```bash
python src/chat.py --question "第一次去三亚住哪个湾区更合适？" --context-file data/context.example.txt
```

微调后的 LoRA 模型：

```bash
python src/chat.py --adapter outputs/qlora --question "第一次去三亚住哪个湾区更合适？" --context-file data/context.example.txt
```

## 交互式自回归测试

`interactive_chat.py` 只加载一次模型，可以连续输入任意问题，并将生成结果逐 Token 流式打印出来。

测试微调后的正式 LoRA：

```bash
python src/interactive_chat.py --context-file data/context.example.txt
```

测试微调前的基座模型：

```bash
python src/interactive_chat.py --no-adapter --context-file data/context.example.txt
```

进入后直接输入问题。内置命令：

```text
/context data/another_context.txt   更换检索资料
/show                               查看当前检索资料
/clear                              清空资料，测试拒答
/exit                               退出
```

可针对五类能力观察回答：

1. 术语与格式：是否使用旅游知识库的口径，答案结构是否稳定；
2. 忠实回答：是否只使用当前检索资料，不增加资料外事实；
3. 多片段整合：上下文包含 `[S1]`、`[S2]` 时是否完整合并并区分条件；
4. 证据引用：答案是否标注正确的证据编号；
5. 资料不足拒答：执行 `/clear` 后提问，是否说明无法确认并指出缺少的资料。

该脚本用于人工观察自回归生成过程，不代替 `evaluate.py` 的固定测试集量化比较。

## 本次调试记录

| 问题 | 原因 | 解决方法 |
|---|---|---|
| `/root/tf-logs` 已存在且不是软连接 | AutoDL 预先创建空目录 | 确认为空后 `rmdir`，再运行初始化脚本 |
| 无卡模式 CUDA 不可用 | 无卡模式没有挂载 GPU | 无卡阶段只安装依赖、下载模型和准备数据 |
| pip 找不到 `accelerate` | 默认镜像没有返回兼容包 | 使用 `-i https://pypi.org/simple` |
| Xet/CAS 返回401 | 当前网络与 Xet 通道不兼容 | 登录 HF、禁用 Xet、普通 HTTP 断点续传 |
| SSH 断开导致下载中止 | 下载在前台运行 | 使用 `screen` 后台会话 |
| 多个下载会话同时存在 | 重复创建同名 screen | `screen -ls` 检查，只保留一个下载进程 |
| 下载进程被 `Killed` | 无卡模式内存小且并发过高 | 降低到 `max_workers=1` |
| `logging_dir` 参数报错 | 新版 TRL API 变化 | 使用显式 `TensorBoardCallback` |
| `OMP_NUM_THREADS` 无效 | 环境变量值异常 | 设置 `export OMP_NUM_THREADS=4` |
| TensorBoard 显示 `INACTIVE` | 训练已经结束 | 正常状态；确认 event 文件并刷新页面 |

## 局限与下一步

- 数据量小，仅用于教学和流程验证；
- Character F1 偏向字面重合，不是完整语义评测；
- 引用召回率只检查引用编号是否出现，不检查引用内容是否真正支持答案；
- 训练与测试资料来自同一旅游领域，不能推断模型通用能力；
- 若用于真实项目，应扩大独立测试集、加入人工评分和事实一致性评估，并锁定依赖版本。

## 上传到 GitHub

大型模型、Adapter、checkpoint 和日志已由 `.gitignore` 排除。首次上传：

```bash
git init
git add .
git commit -m "Add Qwen3-8B tourism QLoRA experiment"
git branch -M main
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

不要提交 Hugging Face Token。若要发布84MB Adapter，可将 `outputs/qlora` 单独上传到 Hugging Face，或压缩后作为 GitHub Release 附件。
