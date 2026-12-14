"""Compute one candidate reward, with an injectable frozen ORG evaluator."""
import ast
import json
import re
import warnings

from .ablations import PRG_MODES, aggregate_org, mask_prg, validate_mode
from .prg import compute_prg_reward


def extract_json_from_text(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError, SyntaxError, RecursionError):
        pass

    patterns = [r'\{.*\}']
    for p in patterns:
        matches = re.findall(p, text, re.DOTALL)
        for m in matches:
            try:
                return json.loads(m)
            except (TypeError, ValueError, SyntaxError, RecursionError):
                try:
                    return ast.literal_eval(m)
                except (TypeError, ValueError, SyntaxError, RecursionError):
                    continue
    return None


def detect_garbage(text):
    if not text or len(text.strip()) < 10:
        return -0.5

    non_ascii = sum(1 for c in text if ord(c) > 127)
    ratio_non_ascii = non_ascii / len(text)

    weird_chars = re.findall(r'[^\w\s\{\}\[\]\:\,\.\-\">]', text)
    weird_ratio = len(weird_chars) / len(text)

    long_noise = re.search(r'[^\x00-\x7F]{5,}', text)

    penalty = 0.0
    if ratio_non_ascii > 0.2:
        penalty -= 0.3
    if weird_ratio > 0.1:
        penalty -= 0.3
    if long_noise:
        penalty -= 0.4

    return penalty


def candidate_reward(prompt, completion, target, evaluate_flowchart, mode="full"):
    """Return an auditable breakdown. The scorer receives the formatted GRPO prompt."""
    validate_mode(mode)
    if mode != "prg_only" and evaluate_flowchart is None:
        raise ValueError("The ORG reward model is required for this configuration.")
    tgt = target
    if isinstance(tgt, str):
        try:
            tgt_dict = json.loads(tgt)
        except (KeyError, ValueError, TypeError, AttributeError):
            tgt_dict = {"prg": {}, "org": ""}
    else:
        tgt_dict = tgt

    gold_prg = tgt_dict.get("prg", {})

    pred_json = extract_json_from_text(completion)
    json_valid = pred_json is not None

    if mode == "org_only":
        prg_reward = None
    elif (pred_json and isinstance(pred_json, dict)
            and isinstance(pred_json.get("prg"), dict) and gold_prg):
        try:
            prg_result = compute_prg_reward(pred_json["prg"], gold_prg)
            if mode in PRG_MODES:
                prg_result = mask_prg(prg_result, mode)
            prg_reward = prg_result.get("reward", 0.0)
        except (KeyError, ValueError, TypeError, AttributeError):
            prg_reward = 0.0
    else:
        prg_reward = -0.5

    org_text = ""
    if pred_json and isinstance(pred_json, dict):
        org_text = pred_json.get("org", "").strip() if mode != "prg_only" else ""

    if mode == "prg_only":
        org_reward = None
    elif org_text:
        try:
            org_scores = evaluate_flowchart(prompt, org_text)
            org_reward = aggregate_org(org_scores, mode)
            org_reward += detect_garbage(org_text)
        except Exception as e:
            org_reward = -0.5
            warnings.warn(f"ORG scorer failed, applying the configured fallback: {e}", RuntimeWarning)
    else:
        org_reward = -1.0

    prg_norm = 0.0 if prg_reward is None else max(min((prg_reward + 1) / 2, 1.0), 0.0)
    org_norm = 0.0 if org_reward is None else max(min((org_reward + 1) / 2, 1.0), 0.0)

    format_reward = 0.0
    if json_valid:
        format_reward += 0.2
    else:
        format_reward -= 0.5

    tail = ""
    if "}" in completion:
        tail = completion[completion.rfind("}") + 1:]
    if len(tail.strip()) > 5:
        format_penalty = -0.3
    else:
        format_penalty = 0.0
        format_reward += 0.1

    length_penalty = -0.2 if len(completion) > 300 else 0.0

    if mode == "full_minus_format":
        format_reward = format_penalty = 0.0

    total_reward = (
        0.4 * prg_norm +
        0.4 * org_norm +
        0.2 * format_reward +
        format_penalty +
        length_penalty
    )
    total_reward = max(min(total_reward, 1.0), -1.0)
    return {
        "prg_reward": prg_reward, "org_reward": org_reward,
        "prg": prg_norm, "org": org_norm, "format": format_reward,
        "tail": format_penalty, "length": length_penalty,
        "total": total_reward, "json_valid": json_valid,
    }


def make_reward(scorer, mode, log_path):
    validate_mode(mode)

    def reward_func(prompts, completions, target, **kwargs):
        rewards = []
        with open(log_path, "a", encoding="utf-8") as log:
            for i, (prompt, completion, tgt) in enumerate(zip(prompts, completions, target)):
                try:
                    item = candidate_reward(prompt, completion, tgt, scorer, mode)
                except (AttributeError, TypeError, ValueError, KeyError, RecursionError) as exc:
                    warnings.warn(f"Invalid candidate {i}: {type(exc).__name__}", RuntimeWarning)
                    item = {"total": 0.0, "error": type(exc).__name__}
                rewards.append(item["total"])
                log.write(json.dumps({"idx": i, **item}, ensure_ascii=False) + "\n")
        return rewards

    return reward_func
