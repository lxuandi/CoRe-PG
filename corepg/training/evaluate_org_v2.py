"""Evaluate one ORG model on a prepared development or sealed test split.

This measures five-dimensional regression, supplied-label pair ordering and
controlled-mutation ranking through the exact GRPO deployment input and original
post-remap reward contract.  It never trains or changes model weights.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .org_contract import DIMENSIONS, MAX_LENGTH, build_org_input, remap_scores


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_split_file(path: Path, expected_split: str) -> None:
    rows = read_jsonl(path)
    if not rows or any(row.get("split") != expected_split for row in rows):
        raise ValueError(f"Data file is not the declared {expected_split!r} split: {path}")


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def correlation(left: np.ndarray, right: np.ndarray, spearman=False):
    if spearman:
        left, right = average_ranks(left), average_ranks(right)
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


class OrgScorer:
    def __init__(self, model_dir: Path, max_length: int):
        self.model_dir = model_dir
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map="auto", local_files_only=True
        )
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.cache = {}

    def score_requests(self, requests: list[tuple[str, str]], batch_size: int):
        missing = []
        seen = set()
        for request in requests:
            if request not in self.cache and request not in seen:
                missing.append(request)
                seen.add(request)
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            texts = [build_org_input(prompt, output) for prompt, output in batch]
            tokens = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**tokens).logits.float().cpu().numpy()
            for key, raw in zip(batch, logits):
                if not np.all(np.isfinite(raw)):
                    raise RuntimeError(f"Non-finite ORG logits for request hash {hash(key)}")
                mapped = remap_scores(raw.tolist())
                self.cache[key] = {
                    "raw_dimensions": {name: float(value) for name, value in zip(DIMENSIONS, raw)},
                    "mapped_dimensions": mapped,
                    "reward": sum(mapped.values()) / len(mapped),
                }
            print(f"scored {min(start + len(batch), len(missing))}/{len(missing)} unique inputs", flush=True)
        return [self.cache[request] for request in requests]

    def close(self):
        del self.model, self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def regression_metrics(rows: list[dict], predictions: list[dict]) -> dict:
    labels = np.asarray([row["label"] for row in rows], dtype=np.float64)
    raw = np.asarray([
        [prediction["raw_dimensions"][name] for name in DIMENSIONS]
        for prediction in predictions
    ], dtype=np.float64)
    clipped = np.clip(raw, 0.0, 1.0)
    result = {}
    for index, name in enumerate(DIMENSIONS):
        error = clipped[:, index] - labels[:, index]
        result[name] = {
            "mse": float(np.mean(error ** 2)),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))),
            "bias": float(np.mean(error)),
            "pearson_r": correlation(labels[:, index], clipped[:, index]),
            "spearman_rho": correlation(labels[:, index], clipped[:, index], spearman=True),
            "target_mean": float(np.mean(labels[:, index])),
            "prediction_mean": float(np.mean(clipped[:, index])),
            "raw_below_zero_fraction": float(np.mean(raw[:, index] < 0)),
            "raw_above_one_fraction": float(np.mean(raw[:, index] > 1)),
        }
    rmses = [result[name]["rmse"] for name in DIMENSIONS]
    spearman_values = [result[name]["spearman_rho"] for name in DIMENSIONS
                       if result[name]["spearman_rho"] is not None]
    return {
        "samples": len(rows),
        "macro_rmse": float(np.mean(rmses)),
        "macro_mae": float(np.mean([result[name]["mae"] for name in DIMENSIONS])),
        "macro_spearman": float(np.mean(spearman_values)) if spearman_values else None,
        "dimensions": result,
    }


def ranking_metrics(rows: list[dict], better: list[dict], worse: list[dict]) -> dict:
    details, by_type = [], defaultdict(list)
    for row, good, bad in zip(rows, better, worse):
        delta = good["reward"] - bad["reward"]
        item = {
            "kind": row["kind"],
            "group_id": row["group_id"],
            "mutation": row["mutation"],
            "better_reward": good["reward"],
            "worse_reward": bad["reward"],
            "delta": delta,
            "win": delta > 1e-8,
            "tie": abs(delta) <= 1e-8,
        }
        details.append(item)
        by_type[row["mutation"]].append(item)

    def summarize(items):
        return {
            "pairs": len(items),
            "better_win_fraction": sum(item["win"] for item in items) / len(items),
            "tie_fraction": sum(item["tie"] for item in items) / len(items),
            "mean_reward_margin": sum(item["delta"] for item in items) / len(items),
            "median_reward_margin": float(np.median([item["delta"] for item in items])),
        }

    natural = [item for item in details if item["kind"] == "rank_natural"]
    mutations = [item for item in details if item["kind"] == "rank_mutation"]
    group_mutations = defaultdict(list)
    for item in mutations:
        group_mutations[item["group_id"]].append(item)
    strict_top = [all(item["win"] for item in items) for items in group_mutations.values()]
    return {
        "all": summarize(details),
        "natural": summarize(natural) if natural else None,
        "controlled_mutations": {
            **summarize(mutations),
            "groups": len(group_mutations),
            "anchor_strict_top_fraction": sum(strict_top) / len(strict_top) if strict_top else None,
        } if mutations else None,
        "by_mutation": {name: summarize(items) for name, items in sorted(by_type.items())},
        "details": details,
    }


def saturation_metrics(regression_predictions, better_predictions, worse_predictions):
    all_predictions = regression_predictions + better_predictions + worse_predictions
    mapped = [list(item["mapped_dimensions"].values()) for item in all_predictions]
    rewards = [item["reward"] for item in all_predictions]
    return {
        "predictions": len(all_predictions),
        "all_dimensions_zero_fraction": sum(all(value == 0 for value in row) for row in mapped) / len(mapped),
        "all_dimensions_one_fraction": sum(all(value == 1 for value in row) for row in mapped) / len(mapped),
        "reward_zero_fraction": sum(value == 0 for value in rewards) / len(rewards),
        "reward_one_fraction": sum(value == 1 for value in rewards) / len(rewards),
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
    }


def evaluate_model(model_name: str, model_dir: Path, data_file: Path, batch_size: int,
                   max_length: int, include_details: bool = True) -> dict:
    rows = read_jsonl(data_file)
    regression_rows = [row for row in rows if row["kind"] == "regression"]
    pair_rows = [row for row in rows if row["kind"] != "regression"]
    scorer = OrgScorer(model_dir, max_length)
    regression_requests = [(row["evaluator_prompt"], row["better_output"])
                           for row in regression_rows]
    better_requests = [(row["evaluator_prompt"], row["better_output"]) for row in pair_rows]
    worse_requests = [(row["evaluator_prompt"], row["worse_output"]) for row in pair_rows]
    regression_predictions = scorer.score_requests(regression_requests, batch_size)
    better_predictions = scorer.score_requests(better_requests, batch_size)
    worse_predictions = scorer.score_requests(worse_requests, batch_size)
    regression = regression_metrics(regression_rows, regression_predictions)
    ranking = ranking_metrics(pair_rows, better_predictions, worse_predictions)
    saturation = saturation_metrics(regression_predictions, better_predictions, worse_predictions)
    scorer.close()
    if not include_details:
        ranking.pop("details", None)
    return {
        "model_name": model_name,
        "model_dir": str(model_dir.resolve()),
        "config_sha256": sha256_file(model_dir / "config.json"),
        "data_file": str(data_file.resolve()),
        "data_sha256": sha256_file(data_file),
        "input_contract": "exact original GRPO ORG evaluator text",
        "score_contract": "original clamp and dimension-specific remap",
        "regression": regression,
        "ranking": ranking,
        "saturation": saturation,
    }


def acceptance(result: dict, args) -> dict:
    regression = result["regression"]
    controlled = result["ranking"]["controlled_mutations"]
    checks = {
        "macro_rmse_at_most_threshold": regression["macro_rmse"] <= args.max_macro_rmse,
        "macro_spearman_at_least_threshold": regression["macro_spearman"] is not None
        and regression["macro_spearman"] >= args.min_macro_spearman,
        "mutation_pairwise_win_at_least_threshold": controlled is not None
        and controlled["better_win_fraction"] >= args.min_mutation_win,
        "anchor_strict_top_at_least_threshold": controlled is not None
        and controlled["anchor_strict_top_fraction"] >= args.min_strict_top,
        "reward_not_collapsed": result["saturation"]["reward_std"] >= args.min_reward_std,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "max_macro_rmse": args.max_macro_rmse,
            "min_macro_spearman": args.min_macro_spearman,
            "min_mutation_win": args.min_mutation_win,
            "min_strict_top": args.min_strict_top,
            "min_reward_std": args.min_reward_std,
        },
        "note": "Project acceptance gate, not a universal benchmark or human validation substitute.",
    }


def add_acceptance_args(parser):
    parser.add_argument("--max-macro-rmse", type=float, default=0.15)
    parser.add_argument("--min-macro-spearman", type=float, default=0.60)
    parser.add_argument("--min-mutation-win", type=float, default=0.90)
    parser.add_argument("--min-strict-top", type=float, default=0.80)
    parser.add_argument("--min-reward-std", type=float, default=0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--output", type=Path, required=True)
    add_acceptance_args(parser)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    if args.batch_size <= 0 or args.max_length <= 0:
        raise ValueError("Batch size and max length must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for ORG model evaluation")
    validate_split_file(args.data_file, args.split)
    result = evaluate_model(
        args.model_dir.name, args.model_dir, args.data_file, args.batch_size, args.max_length
    )
    result["status"] = "org_v2_development_evaluation" if args.split == "dev" \
        else "org_v2_sealed_test_opened"
    result["split"] = args.split
    result["acceptance"] = acceptance(result, args)
    result["claims_boundary"] = (
        "Supplied labels have unverified origin; controlled mutations test ordering but are not human labels."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    compact = {
        "saved": str(args.output.resolve()),
        "split": args.split,
        "accepted": result["acceptance"]["passed"],
        "regression": {
            key: result["regression"][key]
            for key in ("samples", "macro_rmse", "macro_mae", "macro_spearman")
        },
        "ranking": {
            "natural": result["ranking"]["natural"],
            "controlled_mutations": result["ranking"]["controlled_mutations"],
            "by_mutation": result["ranking"]["by_mutation"],
        },
        "saturation": result["saturation"],
        "acceptance": result["acceptance"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
