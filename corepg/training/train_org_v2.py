"""Train ORG-v2 with five-dimensional regression plus pairwise ranking.

The model input uses org_contract.build_org_input for every example, exactly the
same contract used by the drop-in GRPO scorer.  The supplied 1-5 labels remain
normalized by /5 for source comparability.  Ranking uses a continuous raw-score
proxy during optimization; all acceptance decisions use the actual post-remap
scalar reward consumed by GRPO.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from .org_contract import DIMENSIONS, MAX_LENGTH, build_org_input


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MixedOrgCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        better = [
            {"input_ids": row["better_input_ids"], "attention_mask": row["better_attention_mask"]}
            for row in features
        ]
        worse = [
            {"input_ids": row["worse_input_ids"], "attention_mask": row["worse_attention_mask"]}
            for row in features
        ]
        better_batch = self.tokenizer.pad(better, padding=True, return_tensors="pt")
        worse_batch = self.tokenizer.pad(worse, padding=True, return_tensors="pt")
        return {
            "better_input_ids": better_batch["input_ids"],
            "better_attention_mask": better_batch["attention_mask"],
            "worse_input_ids": worse_batch["input_ids"],
            "worse_attention_mask": worse_batch["attention_mask"],
            "labels_5d": torch.tensor([row["labels_5d"] for row in features], dtype=torch.float32),
            "regression_mask": torch.tensor(
                [row["regression_mask"] for row in features], dtype=torch.float32
            ),
            "pair_mask": torch.tensor([row["pair_mask"] for row in features], dtype=torch.bool),
        }


class OrgV2Trainer(Trainer):
    def __init__(self, *args, regression_weight=1.0, ranking_weight=1.0,
                 ranking_margin=0.10, ranking_temperature=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.regression_weight = regression_weight
        self.ranking_weight = ranking_weight
        self.ranking_margin = ranking_margin
        self.ranking_temperature = ranking_temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels_5d")
        regression_mask = inputs.pop("regression_mask")
        pair_mask = inputs.pop("pair_mask")
        better_logits = model(
            input_ids=inputs.pop("better_input_ids"),
            attention_mask=inputs.pop("better_attention_mask"),
        ).logits.float()

        zero = better_logits.sum() * 0.0
        if regression_mask.sum().item() > 0:
            per_example_mse = (better_logits - labels).pow(2).mean(dim=-1)
            regression_loss = (per_example_mse * regression_mask).sum() / regression_mask.sum()
        else:
            regression_loss = zero

        if pair_mask.any().item():
            worse_logits = model(
                input_ids=inputs.pop("worse_input_ids")[pair_mask],
                attention_mask=inputs.pop("worse_attention_mask")[pair_mask],
            ).logits.float()
            # Use the continuous raw five-dimensional mean as the training proxy.
            # The original piecewise remap has zero gradients below its thresholds,
            # which would disable ranking while the newly initialized head is still
            # near zero.  Development/test acceptance always uses the real remapped
            # GRPO reward, so this proxy cannot hide deployment saturation.
            better_reward = better_logits[pair_mask].mean(dim=-1)
            worse_reward = worse_logits.mean(dim=-1)
            scaled = (self.ranking_margin - (better_reward - worse_reward)) \
                / self.ranking_temperature
            ranking_loss = F.softplus(scaled).mean() * self.ranking_temperature
        else:
            ranking_loss = zero

        loss = self.regression_weight * regression_loss + self.ranking_weight * ranking_loss
        if return_outputs:
            return loss, {
                "logits": better_logits,
                "regression_loss": regression_loss.detach(),
                "ranking_loss": ranking_loss.detach(),
            }
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Evaluate the custom mixed batch through the same loss path as training.

        The batch deliberately uses better_input_ids/worse_input_ids rather than
        the model's native input_ids field.  The base Trainer therefore cannot
        call model(**inputs) during evaluation; doing so leaves both input_ids
        and inputs_embeds unset.  No prediction tensors are needed because model
        selection uses eval_loss only.
        """
        del prediction_loss_only, ignore_keys
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, return_outputs=False)
        return loss.mean().detach(), None, None


def read_manifest(data_dir: Path) -> dict:
    manifest_path = data_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("status") != "org_v2_group_split_and_ranking_data_prepared":
        raise ValueError("Unexpected ORG-v2 data manifest")
    for split in ("train", "dev"):
        path = data_dir / f"{split}.jsonl"
        if sha256_file(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"Data checksum mismatch: {path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--regression-weight", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.10)
    parser.add_argument("--ranking-temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run one mixed train forward/backward and a two-record eval, then exit without training.",
    )
    args = parser.parse_args()
    positive = (
        args.epochs, args.learning_rate, args.batch_size, args.eval_batch_size,
        args.gradient_accumulation, args.max_length, args.regression_weight,
        args.ranking_weight, args.ranking_margin, args.ranking_temperature,
    )
    if not all(value > 0 for value in positive):
        raise ValueError("All numeric training parameters must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for ORG-v2 training")
    required = [args.base_model_dir / "config.json", args.data_dir / "MANIFEST.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")
    if args.output_dir.exists() and args.resume_from_checkpoint is None:
        raise FileExistsError(
            f"Output exists; choose a new directory or explicitly resume: {args.output_dir}"
        )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    manifest = read_manifest(args.data_dir.resolve())

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.base_model_dir),
        num_labels=len(DIMENSIONS),
        problem_type="regression",
        dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    data = load_dataset(
        "json",
        data_files={
            "train": str(args.data_dir / "train.jsonl"),
            "dev": str(args.data_dir / "dev.jsonl"),
        },
    )

    def tokenize(batch):
        better_texts = [
            build_org_input(prompt, output)
            for prompt, output in zip(batch["evaluator_prompt"], batch["better_output"])
        ]
        worse_texts = [
            build_org_input(prompt, output)
            for prompt, output in zip(batch["evaluator_prompt"], batch["worse_output"])
        ]
        better = tokenizer(
            better_texts, truncation=True, max_length=args.max_length, padding=False
        )
        worse = tokenizer(
            worse_texts, truncation=True, max_length=args.max_length, padding=False
        )
        labels = [value if value is not None else [0.0] * len(DIMENSIONS) for value in batch["label"]]
        return {
            "better_input_ids": better["input_ids"],
            "better_attention_mask": better["attention_mask"],
            "worse_input_ids": worse["input_ids"],
            "worse_attention_mask": worse["attention_mask"],
            "labels_5d": labels,
            "regression_mask": [1.0 if kind == "regression" else 0.0 for kind in batch["kind"]],
            "pair_mask": [kind != "regression" for kind in batch["kind"]],
        }

    tokenized = data.map(
        tokenize,
        batched=True,
        remove_columns=data["train"].column_names,
        desc="Tokenizing exact ORG deployment inputs",
    )
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=False,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = OrgV2Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["dev"],
        processing_class=tokenizer,
        data_collator=MixedOrgCollator(tokenizer),
        regression_weight=args.regression_weight,
        ranking_weight=args.ranking_weight,
        ranking_margin=args.ranking_margin,
        ranking_temperature=args.ranking_temperature,
    )
    if args.preflight:
        def find_mixed_indices(dataset):
            regression_index = None
            pair_index = None
            for index in range(len(dataset)):
                row = dataset[index]
                if regression_index is None and float(row["regression_mask"]) == 1.0:
                    regression_index = index
                if pair_index is None and bool(row["pair_mask"]):
                    pair_index = index
                if regression_index is not None and pair_index is not None:
                    return [regression_index, pair_index]
            raise RuntimeError("Preflight requires at least one regression and one ranking record")

        train_indices = find_mixed_indices(tokenized["train"])
        dev_indices = find_mixed_indices(tokenized["dev"])
        train_batch = trainer.data_collator([tokenized["train"][i] for i in train_indices])
        train_batch = trainer._prepare_inputs(train_batch)
        model.train()
        with trainer.compute_loss_context_manager():
            preflight_train_loss = trainer.compute_loss(
                model, train_batch, return_outputs=False
            )
        if not torch.isfinite(preflight_train_loss).item():
            raise FloatingPointError(f"Non-finite preflight train loss: {preflight_train_loss}")
        preflight_train_loss.backward()
        model.zero_grad(set_to_none=True)
        model.eval()
        preflight_eval = trainer.evaluate(
            eval_dataset=tokenized["dev"].select(dev_indices),
            metric_key_prefix="preflight_eval",
        )
        eval_loss = preflight_eval.get("preflight_eval_loss")
        if eval_loss is None or not torch.isfinite(torch.tensor(eval_loss)).item():
            raise FloatingPointError(f"Missing or non-finite preflight eval loss: {eval_loss}")
        print(json.dumps({
            "status": "org_v2_preflight_passed_not_training",
            "train_records": len(train_indices),
            "dev_records": len(dev_indices),
            "mixed_kinds_exercised": ["regression", "ranking"],
            "train_loss": float(preflight_train_loss.detach().cpu()),
            "eval_loss": float(eval_loss),
            "model_saved": False,
            "training_started": False,
        }, ensure_ascii=False, indent=2, allow_nan=False))
        return

    result = trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint)
        if args.resume_from_checkpoint else None
    )
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    completion = {
        "status": "org_v2_training_completed_needs_independent_acceptance",
        "base_model_dir": str(args.base_model_dir.resolve()),
        "base_config_sha256": sha256_file(args.base_model_dir / "config.json"),
        "data_dir": str(args.data_dir.resolve()),
        "data_manifest_sha256": sha256_file(args.data_dir / "MANIFEST.json"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
        "train_metrics": result.metrics,
        "hyperparameters": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "max_length": args.max_length,
            "regression_weight": args.regression_weight,
            "ranking_weight": args.ranking_weight,
            "ranking_margin": args.ranking_margin,
            "ranking_temperature": args.ranking_temperature,
            "seed": args.seed,
        },
        "dimensions": list(DIMENSIONS),
        "input_contract": "org_contract.build_org_input; exact original GRPO ORG evaluator text",
        "score_contract": (
            "raw five-dimensional /5 regression plus continuous raw-mean ranking proxy; "
            "acceptance uses original post-remap reward"
        ),
        "real_training_run": True,
        "accepted_for_grpo": False,
    }
    completion_path = args.output_dir / "ORG_V2_TRAINING_COMPLETED.json"
    completion_path.write_text(
        json.dumps(completion, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "saved": str(args.output_dir.resolve()),
        "completion": str(completion_path.resolve()),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "next": "Evaluate on development split; do not open test yet.",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
