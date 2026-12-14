"""Train FULL or one reward ablation on the merged SFT generator."""
import argparse
import os
from functools import partial
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, AutoConfig, BitsAndBytesConfig, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from corepg.prompts.dual import format_dataset
from corepg.rewards.ablations import MODES
from corepg.rewards.fusion import make_reward
from corepg.rewards.org import evaluate_flowchart


class SaveComparisonStep(TrainerCallback):
    """Save the comparison step without shortening the learning rate schedule."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 25:
            control.should_save = True
        return control


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, help="Merged SFT model directory")
    p.add_argument("--org", help="Local ORG-v2 model directory")
    p.add_argument("--train", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=MODES, default="full")
    p.add_argument("--resume", help="Complete trainer checkpoint, including optimizer state")
    args = p.parse_args()
    if args.mode != "prg_only" and not args.org:
        p.error("--org is required for this configuration")
    if args.mode != "prg_only" and not (Path(args.org) / "config.json").is_file():
        p.error("--org must point to a local model directory containing config.json")
    output_dir, model_name = args.output, args.base
    train_path, dev_path = args.train, args.dev
    Path(output_dir).mkdir(parents=True, exist_ok=bool(args.resume))
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:128")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    scorer = None if args.mode == "prg_only" else partial(evaluate_flowchart, model_path=args.org)
    reward_func = make_reward(scorer, args.mode, Path(output_dir) / "rewards_log.jsonl")
    num_epochs = 1
    per_device_bs = 1
    gradient_accum = 16
    lr = 3e-5
    max_completion_len = 1000
    num_generations = 4
    beta = 0.001
    save_steps = 20
    logging_steps = 10

    # ==================== Tokenizer ====================
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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

    peft_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    raw_train = load_dataset("json", data_files={"train": train_path})["train"].map(format_dataset)
    raw_dev = load_dataset("json", data_files={"dev": dev_path})["dev"].map(format_dataset)

    training_args = GRPOConfig(
        output_dir=output_dir,
        overwrite_output_dir=False,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=gradient_accum,
        learning_rate=lr,
        num_generations=num_generations,
        max_completion_length=max_completion_len,
        beta=beta,
        generation_kwargs={"eos_token_id": tokenizer.eos_token_id},
        logging_steps=logging_steps,
        save_steps=save_steps,
        bf16=False,
        fp16=False,
        eval_steps=20,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        warmup_ratio=0.1,
        report_to="none",
    )

    model_init_kwargs = {
        "config": config,
        "quantization_config": nf4_config,
        "device_map": "auto",
        "local_files_only": True,
        "torch_dtype": torch.float32,
        "low_cpu_mem_usage": True,
    }

    training_args.model_init_kwargs = model_init_kwargs

    trainer = GRPOTrainer(
        model=model_name,
        reward_funcs=reward_func,
        args=training_args,
        train_dataset=raw_train,
        eval_dataset=raw_dev,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[SaveComparisonStep()],
    )

    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
