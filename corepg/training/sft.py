"""Supervised fine-tuning of the dual-field generator."""
import argparse
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    AutoConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

def build_sft_text(example):
    return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

    You are a process model extractor. Given a natural language description of a business process, output a structured JSON containing the process graph (PRG) and its textual representation (ORG).<|eot_id|><|start_header_id|>user<|end_header_id|>
    
    {example['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    
    {example['target']}<|eot_id|>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--output", required=True)
    cli = parser.parse_args()
    model_name = cli.base
    train_path, dev_path, output_dir = cli.train, cli.dev, cli.output
    Path(output_dir).mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    num_epochs      = 4
    per_device_bs   = 1
    gradient_accum  = 16
    lr              = 3.0e-5
    max_seq_len     = 2048
    eval_steps      = 50
    save_steps      = 50

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, legacy=True)
    tokenizer.pad_token = tokenizer.eos_token

    nf4_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    config = AutoConfig.from_pretrained(model_name, local_files_only=True)
    if hasattr(config, 'rope_scaling') and config.rope_scaling is not None:
        if 'rope_type' in config.rope_scaling:
            config.rope_scaling = {"type": "dynamic", "factor": config.rope_scaling.get("factor", 8.0)}

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=config,
        quantization_config=nf4_config,
        device_map="auto",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    def format_tokenize(example):
        text = build_sft_text(example)
        return tokenizer(
            text,
            truncation=True,
            max_length=max_seq_len,
            padding=False,
        )

    data_files = {"train": train_path, "dev": dev_path}
    raw_datasets = load_dataset("json", data_files=data_files)
    train_half_size = len(raw_datasets["train"]) // 2
    dev_half_size = len(raw_datasets["dev"]) // 2
    train_data = (raw_datasets["train"]
                  .shuffle(seed=42)
                  .select(range(train_half_size))
                  .map(format_tokenize, remove_columns=raw_datasets["train"].column_names))
    dev_data = (raw_datasets["dev"]
                .shuffle(seed=42)
                .select(range(dev_half_size))
                .map(format_tokenize, remove_columns=raw_datasets["dev"].column_names))

    args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=False,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        gradient_accumulation_steps=gradient_accum,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_steps=save_steps,
        learning_rate=lr,
        bf16=True,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=dev_data,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    config.to_json_file(str(Path(output_dir) / "resolved_training_config.json"), use_diff=False)
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
