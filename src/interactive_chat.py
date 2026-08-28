"""Interactive, token-streaming chat for the base or QLoRA model."""

import argparse
from pathlib import Path
from threading import Thread


SYSTEM_PROMPT = (
    "你是旅游知识库助手。严格依据检索资料回答，不得补充资料外的事实、数字或结论；"
    "需要整合多段资料时说明条件和适用范围；回答末尾标注使用的证据编号；"
    "资料不足、无关或冲突时明确说明无法确认，并指出缺少的信息。"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Interactively test Qwen3-8B token by token.")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--adapter", default="outputs/qlora")
    parser.add_argument("--no-adapter", action="store_true", help="Test the base model.")
    parser.add_argument("--context-file", help="Optional UTF-8 retrieval context file.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser.parse_args()


def read_context(path):
    if not path:
        return ""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Context file not found: {file}")
    return file.read_text(encoding="utf-8").strip()


def main():
    args = parse_args()

    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TextIteratorStreamer,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Interactive 4-bit inference requires a CUDA GPU.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        ),
    )
    if not args.no_adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    context = read_context(args.context_file)
    model_name = "基座模型" if args.no_adapter else "QLoRA 微调模型"

    print(f"\n已加载：{model_name}")
    print("命令：/context <文件>  /show  /clear  /exit")
    print("没有检索资料时，模型应说明无法确认。\n")

    while True:
        question = input("你：").strip()
        if not question:
            continue
        if question == "/exit":
            break
        if question == "/show":
            print(f"\n当前检索资料：\n{context or '（空）'}\n")
            continue
        if question == "/clear":
            context = ""
            print("已清空检索资料。\n")
            continue
        if question.startswith("/context "):
            try:
                context = read_context(question.removeprefix("/context ").strip())
                print("已更新检索资料。\n")
            except (FileNotFoundError, OSError) as error:
                print(f"加载失败：{error}\n")
            continue

        retrieval = context or "（没有提供检索资料）"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"问题：{question}\n\n检索资料：\n{retrieval}"},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.eos_token_id,
        }
        thread = Thread(target=model.generate, kwargs=generation)
        thread.start()
        print("模型：", end="", flush=True)
        for text in streamer:
            print(text, end="", flush=True)
        thread.join()
        print("\n")


if __name__ == "__main__":
    main()
