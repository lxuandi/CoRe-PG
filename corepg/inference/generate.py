"""Generate one dual-field candidate or an isolated four-view intervention record."""
import argparse
import hashlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from corepg.files import read, save
from corepg.prompts.dual import balanced_object, format_dataset
from corepg.evaluation.intervention.dvic_protocol import make_receipt
from corepg.evaluation.intervention.jobs import jobs_for


def fingerprint(base, adapter):
    """Hash local parameter files in a stable order, without recording host paths."""
    result = hashlib.sha256()
    for root in filter(None, (base, adapter)):
        paths = sorted(root.glob("*.safetensors")) or sorted(root.glob("*.bin"))
        if not paths:
            raise FileNotFoundError("No local weights under " + str(root))
        for file in paths:
            result.update(file.name.encode())
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    result.update(chunk)
    return result.hexdigest()


def load(args):
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base, local_files_only=True, device_map="auto", dtype=torch.float16,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
    model.eval()
    return tok, model


def generate(tok, model, prompt, independent):
    if independent:
        limit = 4096
        prompt = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
        ends = model.generation_config.eos_token_id
        stop = set(ends if isinstance(ends, (list, tuple)) else [ends])
        stop.update([tok.eos_token_id, tok.get_added_vocab().get("<|eot_id|>")])
        stop.discard(None)
        if not stop:
            raise ValueError("No native termination token")
        if inputs.input_ids.size(1) + limit > model.config.max_position_embeddings:
            raise ValueError("Input plus output budget exceeds model context")
        settings = dict(do_sample=False, num_beams=1, max_new_tokens=limit,
                        eos_token_id=sorted(stop), pad_token_id=tok.pad_token_id)
        truncated = False
    else:
        limit = 1000
        truncated = len(tok(prompt)["input_ids"]) > 2048
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
        stop = {tok.eos_token_id}
        settings = dict(do_sample=False, max_new_tokens=limit, eos_token_id=tok.eos_token_id,
                        pad_token_id=tok.pad_token_id)
    with torch.inference_mode():
        output = model.generate(**inputs.to(model.device), **settings)
    tokens = output[0, inputs.input_ids.size(1):].tolist()
    hit = len(tokens) >= limit and not any(token in stop for token in tokens)
    text = tok.decode(tokens, skip_special_tokens=True)
    return text, settings, truncated, hit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("dual", "change"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--name", default="candidate")
    p.add_argument("--input", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file")
    row = read(args.input)
    tok, model = load(args)
    if args.kind == "dual":
        prompt = format_dataset({"input": row["source"], "target": {}})["prompt"]
        text, cfg, truncated, hit = generate(tok, model, prompt, False)
        obj, parser = balanced_object(text)
        org = obj.get("org") if obj else None
        save(args.output, {"id": row["id"], "source": row["source"], "model": args.name,
             "completion": text, "raw_prediction": org.strip() if isinstance(org, str) else "",
             "parser": parser, "input_truncated": truncated, "hit_output_limit": hit,
             "generation_parameters": cfg})
        return
    identity = {"model_id": args.name, "weights_fingerprint": fingerprint(args.base, args.adapter)}
    records = {}
    for job in jobs_for(row).values():
        # Every call has a new context and sees exactly one version and one view.
        text, cfg, _, hit = generate(tok, model, job["messages"], True)
        receipt = make_receipt(job, text, identity, cfg, hit_output_limit=hit)
        receipt["finish_reason"] = "length" if hit else "eos"
        records[job["version"] + "_" + job["view"]] = {"raw": text, "receipt": receipt}
    save(args.output, records)


if __name__ == "__main__":
    main()
