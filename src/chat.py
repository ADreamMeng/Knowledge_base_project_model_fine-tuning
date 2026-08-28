import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Test the base model or a LoRA adapter.")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--adapter")
    parser.add_argument("--question", required=True)
    parser.add_argument("--context-file", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    context = Path(args.context_file).read_text(encoding="utf-8")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        ),
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    messages = [
        {"role": "system", "content": "只能依据检索资料回答；资料不足时说明无法确认。"},
        {"role": "user", "content": f"问题：{args.question}\n\n检索资料：\n{context}"},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    answer_tokens = output[0, inputs["input_ids"].shape[1] :]
    print(tokenizer.decode(answer_tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
