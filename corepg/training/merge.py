"""Merge the chosen SFT adapter into the FP16 generator before GRPO."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run = args.adapter.parent
    cfg = json.loads((run / "resolved_training_config.json").read_text(encoding="utf8"))
    for key in ("quantization_config", "_pre_quantization_dtype", "_name_or_path"):
        cfg.pop(key, None)
    config = AutoConfig.for_model(cfg.pop("model_type"), **cfg)
    tok = AutoTokenizer.from_pretrained(run, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, config=config, torch_dtype=torch.float16, device_map="auto",
        low_cpu_mem_usage=True, local_files_only=True,
    )
    adapter = PeftModel.from_pretrained(base, str(args.adapter), local_files_only=True)
    merged = adapter.merge_and_unload(safe_merge=True)
    merged.save_pretrained(args.output, safe_serialization=True, max_shard_size="2GB")
    tok.save_pretrained(args.output)


if __name__ == "__main__":
    main()
