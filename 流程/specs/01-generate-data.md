# Spec 01：生成一天实验数据

## 目标

根据 `<旅游知识库目录>` 中的旅游知识库 Markdown 文件，生成三个相互隔离的 JSONL 文件。`<旅游知识库目录>` 是占位符，使用时请替换为你实际存放旅游知识库的目录，例如云服务器上的 `/root/autodl-tmp/tourism_data`：

- `data/custom/train.jsonl`：60 条；
- `data/custom/validation.jsonl`：12 条；
- `data/custom/test.jsonl`：12 条。

## 格式与验收

每行包含依次为 system、user、assistant 的 `messages`。user 中包含问题和带 `[S1]`、`[S2]` 编号的检索资料；assistant 只能依据资料回答并引用编号。

- 三个文件均可逐行解析；
- 测试题及其直接改写不进入训练集；
- 引用编号存在于当前样本资料中；
- 覆盖普通问答、多片段、资料不足和格式遵循；
- 不增加知识资料之外的事实。
