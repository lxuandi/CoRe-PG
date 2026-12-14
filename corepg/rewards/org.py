"""Frozen five-output reward model shared by all applicable configurations."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from corepg.training.org_contract import MAX_LENGTH, build_org_input, remap_scores


def evaluate_flowchart(prompt: str, flowchart: str, model_path: str):
    if getattr(evaluate_flowchart, "path", None) != model_path:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        model.eval()
        evaluate_flowchart.tokenizer = tokenizer
        evaluate_flowchart.model = model
        evaluate_flowchart.path = model_path

    tokenizer = evaluate_flowchart.tokenizer
    model = evaluate_flowchart.model

    input_text = build_org_input(prompt, flowchart)
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True
    ).to(model.device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits.squeeze().cpu().float().tolist()

    return remap_scores(logits)
