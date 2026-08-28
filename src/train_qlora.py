"""Minimal one-day QLoRA training entry point."""

import argparse
import json
import math
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a local Qwen3-8B with QLoRA.")
    parser.add_argument("--model", default="models/Qwen3-8B")
    parser.add_argument("--train-file", default="data/custom/train.jsonl")
    parser.add_argument("--validation-file", default="data/custom/validation.jsonl")
    parser.add_argument("--output-dir")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from transformers.integrations import TensorBoardCallback
    from torch.utils.tensorboard import SummaryWriter
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU.")
    train_file = Path(args.train_file)
    validation_file = Path(args.validation_file)
    model_path = Path(args.model)
    if not train_file.is_file():
        raise FileNotFoundError(train_file)
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)

    output_dir = Path(args.output_dir or ("outputs/smoke" if args.smoke else "outputs/qlora"))
    files = {"train": str(train_file)}
    if validation_file.is_file():
        files["validation"] = str(validation_file)
    dataset = load_dataset("json", data_files=files)
    if args.smoke:
        dataset["train"] = dataset["train"].select(range(min(20, len(dataset["train"]))))

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=dtype,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        ),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model.config.use_cache = not args.gradient_checkpointing

    config = SFTConfig(
        output_dir=str(output_dir),
        report_to="none",
        logging_steps=1,
        eval_strategy="epoch" if "validation" in dataset else "no",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=args.gradient_checkpointing,
        max_length=args.max_length,
        assistant_only_loss=True,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
        callbacks=[
            TensorBoardCallback(
                tb_writer=SummaryWriter(log_dir=f"logs/tensorboard/{output_dir.name}")
            )
        ],
    )
    trainer.model.print_trainable_parameters()
    result = trainer.train()
    if not math.isfinite(result.training_loss):
        raise RuntimeError(f"Non-finite training loss: {result.training_loss}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
