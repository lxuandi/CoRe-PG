"""Group LIEC rows by process and build regression and pairwise preference splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .org_contract import DIMENSIONS
from corepg.prompts import dual
from corepg.prompts.dual import format_dataset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_prompt(text: str) -> str:
    return " ".join(text.split()).casefold()


def prompt_id(text: str) -> str:
    return hashlib.sha256(normalized_prompt(text).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def parse_scores(value, line_number: int) -> list[float]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid score JSON at source row {line_number}") from exc
    if not isinstance(value, dict) or set(value) != set(DIMENSIONS):
        raise ValueError(f"Invalid score keys at source row {line_number}")
    numbers = [float(value[name]) for name in DIMENSIONS]
    if not all(1.0 <= number <= 5.0 for number in numbers):
        raise ValueError(f"Score outside [1,5] at source row {line_number}")
    return [number / 5.0 for number in numbers]


def stable_group_rng(seed: int, group_id: str, purpose: str) -> random.Random:
    material = f"{seed}:{group_id}:{purpose}".encode("utf-8")
    return random.Random(int(hashlib.sha256(material).hexdigest()[:16], 16))


def best_candidate(group: list[dict]) -> dict:
    return max(
        group,
        key=lambda row: (sum(row["label"]) / len(row["label"]), row["model_output"]),
    )


def mutate_flowchart(reference: str, mismatch: str) -> dict[str, str]:
    lines = reference.splitlines()
    edge_positions = [index for index, line in enumerate(lines) if "->" in line]
    candidates = {}

    if len(edge_positions) >= 2:
        remove = set(edge_positions[1::2])
        candidates["half_edges_removed"] = "\n".join(
            line for index, line in enumerate(lines) if index not in remove
        )
        keep_through = edge_positions[max(0, len(edge_positions) // 2 - 1)]
        candidates["truncated_half"] = "\n".join(lines[:keep_through + 1])

    reversed_lines, reversed_count = [], 0
    for line in lines:
        if line.count("->") == 1:
            left, right = line.split("->", 1)
            if left.strip() and right.strip() and left.strip() != right.strip():
                reversed_lines.append(f"{right.strip()} -> {left.strip()}")
                reversed_count += 1
                continue
        reversed_lines.append(line)
    if reversed_count:
        candidates["reversed_edges"] = "\n".join(reversed_lines)

    gateway_pattern = re.compile(r"(?<![A-Za-z0-9_])(XOR|OR|AND)(\d*)(?![A-Za-z0-9_])")
    gateway_map = {"XOR": "AND", "AND": "OR", "OR": "XOR"}
    wrong_gateway, changed = gateway_pattern.subn(
        lambda match: gateway_map[match.group(1)] + match.group(2), reference
    )
    if changed:
        candidates["wrong_gateway_types"] = wrong_gateway

    no_conditions, changed = re.subn(
        r"(->\s*)\([^\n)]{1,500}\)\s*", r"\1", reference
    )
    if changed:
        candidates["conditions_removed"] = no_conditions

    no_actor_lines = [line for line in lines if not re.match(r"^\s*For\s+.+:\s*$", line, re.I)]
    if len(no_actor_lines) != len(lines):
        candidates["actors_removed"] = "\n".join(no_actor_lines)

    no_boundaries = [
        line for line in lines
        if not re.search(r"(?<![A-Za-z])(StartNode|EndNode|Start|End)(?![A-Za-z])", line)
    ]
    if no_boundaries and len(no_boundaries) != len(lines):
        candidates["start_end_removed"] = "\n".join(no_boundaries)

    candidates["mismatched_org"] = mismatch
    candidates["generic_minimal"] = "Start -> Review request\nReview request -> End"
    candidates["empty_org"] = ""
    return {
        name: text
        for name, text in candidates.items()
        if text != reference and (text or name == "empty_org")
    }


def split_group_ids(group_ids: list[str], seed: int, dev_ratio: float, test_ratio: float):
    ordered = sorted(group_ids)
    random.Random(seed).shuffle(ordered)
    total = len(ordered)
    dev_count = max(1, round(total * dev_ratio))
    test_count = max(1, round(total * test_ratio))
    if dev_count + test_count >= total:
        raise ValueError("Development and test ratios leave no training groups")
    return {
        "test": sorted(ordered[:test_count]),
        "dev": sorted(ordered[test_count:test_count + dev_count]),
        "train": sorted(ordered[test_count + dev_count:]),
    }


def build_split(
    split_name: str,
    split_ids: list[str],
    groups: dict[str, list[dict]],
    grpo_prompts: dict[str, str],
    seed: int,
    minimum_pair_delta: float,
    natural_pairs_per_prompt: int,
) -> list[dict]:
    records = []
    split_id_set = set(split_ids)
    ordered_ids = sorted(split_ids)
    anchors = {group_id: best_candidate(groups[group_id]) for group_id in split_ids}

    for group_id in ordered_ids:
        group = groups[group_id]
        evaluator_prompt = grpo_prompts[group_id]
        for row in sorted(group, key=lambda item: item["source_row_index"]):
            records.append({
                "kind": "regression",
                "split": split_name,
                "group_id": group_id,
                "source_row_indices": row["source_row_indices"],
                "prompt": row["prompt"],
                "evaluator_prompt": evaluator_prompt,
                "better_output": row["model_output"],
                "worse_output": "",
                "label": row["label"],
                "mutation": None,
                "label_mean_delta": None,
                "anchor_note": None,
            })

        possible_pairs = []
        for better in group:
            for worse in group:
                delta = (sum(better["label"]) - sum(worse["label"])) / len(DIMENSIONS)
                if delta >= minimum_pair_delta:
                    possible_pairs.append((delta, better, worse))
        pair_rng = stable_group_rng(seed, group_id, "natural-pairs")
        pair_rng.shuffle(possible_pairs)
        possible_pairs.sort(key=lambda item: item[0], reverse=True)
        for delta, better, worse in possible_pairs[:natural_pairs_per_prompt]:
            records.append({
                "kind": "rank_natural",
                "split": split_name,
                "group_id": group_id,
                "source_row_indices": sorted(set(
                    better["source_row_indices"] + worse["source_row_indices"]
                )),
                "prompt": better["prompt"],
                "evaluator_prompt": evaluator_prompt,
                "better_output": better["model_output"],
                "worse_output": worse["model_output"],
                "label": None,
                "label_mean_delta": delta,
                "mutation": "natural_label_order",
                "anchor_note": None,
            })

    if len(ordered_ids) >= 2:
        for position, group_id in enumerate(ordered_ids):
            anchor = anchors[group_id]
            mismatch_id = next(
                candidate_id
                for offset in range(1, len(ordered_ids))
                for candidate_id in [ordered_ids[(position + offset) % len(ordered_ids)]]
                if candidate_id in split_id_set
                and anchors[candidate_id]["model_output"] != anchor["model_output"]
            )
            seen_outputs = set()
            for mutation, negative in mutate_flowchart(
                anchor["model_output"], anchors[mismatch_id]["model_output"]
            ).items():
                if negative in seen_outputs:
                    continue
                seen_outputs.add(negative)
                records.append({
                    "kind": "rank_mutation",
                    "split": split_name,
                    "group_id": group_id,
                    "source_row_indices": anchor["source_row_indices"],
                    "prompt": anchor["prompt"],
                    "evaluator_prompt": grpo_prompts[group_id],
                    "better_output": anchor["model_output"],
                    "worse_output": negative,
                    "label": None,
                    "label_mean_delta": None,
                    "mutation": mutation,
                    "anchor_note": "Highest mean supplied label; not newly human-verified gold.",
                })

    stable_rng = random.Random(seed + {"train": 1, "dev": 2, "test": 3}[split_name])
    stable_rng.shuffle(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--dev-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--minimum-pair-delta", type=float, default=0.20)
    parser.add_argument("--natural-pairs-per-prompt", type=int, default=8)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {args.output_dir}")
    if not 0 < args.dev_ratio < 1 or not 0 < args.test_ratio < 1:
        raise ValueError("Split ratios must be between zero and one")
    if args.dev_ratio + args.test_ratio >= 1:
        raise ValueError("Development and test ratios leave no training data")
    if args.minimum_pair_delta <= 0 or args.natural_pairs_per_prompt <= 0:
        raise ValueError("Pair delta and pair limit must be positive")

    grpo_hash = sha256_file(Path(dual.__file__))
    source_rows = load_jsonl(args.source_data.resolve())
    groups = defaultdict(list)
    prompt_text = {}
    pair_accumulator = {}
    duplicate_pair_rows = 0
    for source_index, source in enumerate(source_rows):
        prompt = source.get("prompt")
        output = source.get("model_output")
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(output, str):
            raise ValueError(f"Invalid prompt/model_output at source row {source_index}")
        group_id = prompt_id(prompt)
        if group_id in prompt_text and normalized_prompt(prompt_text[group_id]) != normalized_prompt(prompt):
            raise RuntimeError("SHA256 prompt identity collision")
        prompt_text[group_id] = prompt
        label = parse_scores(source.get("score"), source_index)
        pair_id = (group_id, output)
        if pair_id in pair_accumulator:
            duplicate_pair_rows += 1
            pair_accumulator[pair_id]["source_row_indices"].append(source_index)
            pair_accumulator[pair_id]["labels"].append(label)
        else:
            pair_accumulator[pair_id] = {
                "prompt": prompt,
                "model_output": output,
                "source_row_indices": [source_index],
                "labels": [label],
            }

    duplicate_pairs_with_label_disagreement = 0
    for (group_id, _), item in pair_accumulator.items():
        labels = item.pop("labels")
        if any(label != labels[0] for label in labels[1:]):
            duplicate_pairs_with_label_disagreement += 1
        averaged_label = [
            sum(label[index] for label in labels) / len(labels)
            for index in range(len(DIMENSIONS))
        ]
        groups[group_id].append({
            "source_row_index": min(item["source_row_indices"]),
            "source_row_indices": sorted(item["source_row_indices"]),
            "prompt": item["prompt"],
            "model_output": item["model_output"],
            "label": averaged_label,
        })

    splits = split_group_ids(list(groups), args.seed, args.dev_ratio, args.test_ratio)
    if set(splits["train"]) & set(splits["dev"]) \
            or set(splits["train"]) & set(splits["test"]) \
            or set(splits["dev"]) & set(splits["test"]):
        raise RuntimeError("Prompt-level split overlap")
    if set().union(*map(set, splits.values())) != set(groups):
        raise RuntimeError("Prompt-level split does not cover all groups")

    grpo_prompts = {
        group_id: format_dataset({"input": prompt, "target": {}})["prompt"]
        for group_id, prompt in prompt_text.items()
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    split_records = {}
    for split_name in ("train", "dev", "test"):
        records = build_split(
            split_name,
            splits[split_name],
            groups,
            grpo_prompts,
            args.seed,
            args.minimum_pair_delta,
            args.natural_pairs_per_prompt,
        )
        path = args.output_dir / f"{split_name}.jsonl"
        write_jsonl(path, records)
        split_records[split_name] = records

    files = {
        f"{name}.jsonl": {
            "sha256": sha256_file(args.output_dir / f"{name}.jsonl"),
            "rows": len(split_records[name]),
            "kinds": dict(Counter(row["kind"] for row in split_records[name])),
            "mutations": dict(Counter(
                row["mutation"] for row in split_records[name]
                if row["kind"] == "rank_mutation"
            )),
        }
        for name in ("train", "dev", "test")
    }
    manifest = {
        "status": "org_v2_group_split_and_ranking_data_prepared",
        "source": {
            "path": str(args.source_data.resolve()),
            "sha256": sha256_file(args.source_data.resolve()),
            "rows": len(source_rows),
            "unique_normalized_prompts": len(groups),
            "unique_prompt_output_pairs": len(pair_accumulator),
            "duplicate_prompt_output_rows_collapsed": duplicate_pair_rows,
            "duplicate_pairs_with_label_disagreement": duplicate_pairs_with_label_disagreement,
            "duplicate_label_policy": "dimension-wise arithmetic mean; all source row indices retained",
            "label_origin_verified": False,
        },
        "grpo_prompt_source": {
            "path": "corepg/prompts/dual.py",
            "sha256": grpo_hash,
            "function": "corepg.prompts.dual.format_dataset",
        },
        "split": {
            "unit": "normalized prompt",
            "seed": args.seed,
            "dev_ratio": args.dev_ratio,
            "test_ratio": args.test_ratio,
            "group_counts": {name: len(ids) for name, ids in splits.items()},
            "group_ids": splits,
            "cross_split_prompt_overlap": 0,
            "test_policy": "sealed until model and acceptance rules are locked on development data",
        },
        "ranking": {
            "minimum_natural_mean_label_delta": args.minimum_pair_delta,
            "maximum_natural_pairs_per_prompt": args.natural_pairs_per_prompt,
            "synthetic_anchor": "highest supplied mean-label candidate in each prompt group",
            "warning": "Synthetic ordering is controlled, but anchors and supplied labels are not newly human-verified.",
        },
        "files": files,
    }
    write_json(args.output_dir / "MANIFEST.json", manifest)
    print(json.dumps({
        "saved": str(args.output_dir.resolve()),
        "group_counts": manifest["split"]["group_counts"],
        "files": files,
        "next": "Run validate_org_v2_data.py before training.",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
