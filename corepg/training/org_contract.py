"""Shared ORG-v2 input and score contract.

The input text and post-processing intentionally match the original
``org_reward.py`` contract.  Training, evaluation and GRPO inference import this
single module so the v1 train/deployment template mismatch cannot recur.
"""
from __future__ import annotations


DIMENSIONS = ("Faithfulness", "Correctness", "Complexity", "Readability", "Start/End")
MIN_SCORES = {
    "Faithfulness": 0.6,
    "Correctness": 0.3,
    "Complexity": 0.4,
    "Readability": 0.5,
    "Start/End": 0.3,
}
MAX_LENGTH = 2048


def build_org_input(prompt: str, flowchart: str) -> str:
    """Exact text construction used by the original GRPO ORG evaluator."""
    return (
        f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"You are an expert evaluator for business process flowcharts. "
        f"Given the following instruction and the generated flowchart, "
        f"please rate the flowchart on five dimensions: "
        f"Faithfulness, Correctness, Complexity, Readability, and Start/End Clarity. "
        f"Each dimension should be scored from 0 to 1.\n\n"
        f"Please output a JSON object with the five scores, for example:\n"
        f'{{"Faithfulness": 0.8, "Correctness": 0.7, "Complexity": 0.9, '
        f'"Readability": 0.6, "Start/End": 0.8}}\n\n'
        f"Instruction: {prompt}\n\n"
        f"Flowchart: {flowchart}\n"
        f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{{"
    )


def remap_score(raw_score: float, low: float) -> float:
    raw = max(0.0, min(1.0, float(raw_score)))
    if raw <= low:
        return 0.0
    if raw >= 1.0:
        return 1.0
    return (raw - low) / (1.0 - low)


def remap_scores(raw_scores) -> dict[str, float]:
    values = list(raw_scores)
    if len(values) != len(DIMENSIONS):
        raise ValueError(f"Expected {len(DIMENSIONS)} scores, received {len(values)}")
    return {
        name: remap_score(value, MIN_SCORES[name])
        for name, value in zip(DIMENSIONS, values)
    }


def remap_tensor(logits):
    """Differentiable form of the original clamp + piecewise-linear remap."""
    lows = logits.new_tensor([MIN_SCORES[name] for name in DIMENSIONS])
    raw = logits.float().clamp(0.0, 1.0)
    return ((raw - lows) / (1.0 - lows)).clamp(0.0, 1.0)


def reward_from_raw_scores(raw_scores) -> float:
    values = remap_scores(raw_scores)
    return sum(values.values()) / len(values)
