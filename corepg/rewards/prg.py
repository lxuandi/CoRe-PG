import re

def normalize(text):
    """Normalize a field for literal matching."""
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9 ]', '', text)
    return text


def set_f1(pred_set, gold_set):
    """Compute F1 on two sets."""
    if len(pred_set) == 0 and len(gold_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(gold_set) == 0:
        return 0.0

    inter = len(pred_set & gold_set)
    precision = inter / len(pred_set)
    recall = inter / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def edge_f1(pred_edges, gold_edges):
    """Preserve edge direction."""
    pred = set((normalize(a), normalize(b)) for a, b in pred_edges)
    gold = set((normalize(a), normalize(b)) for a, b in gold_edges)
    return set_f1(pred, gold)


def list_f1(pred_list, gold_list):
    pred = set(normalize(x) for x in pred_list)
    gold = set(normalize(x) for x in gold_list)
    return set_f1(pred, gold)


def structure_score(pred_struct, gold_struct):
    """Compare loop, branch and parallel counts."""
    keys = ["loops", "branches", "parallel"]
    scores = []
    for k in keys:
        p = pred_struct.get(k, 0)
        g = gold_struct.get(k, 0)
        if g == 0:
            score = 1.0 if p == 0 else 0.0
        else:
            score = 1 - abs(p - g) / max(g, 1)
        scores.append(max(0.0, score))
    return sum(scores) / len(scores)


def compute_prg_reward(pred_prg, gold_prg):
    """Return component scores and their weighted sum."""

    action_score = list_f1(pred_prg.get("actions", []), gold_prg.get("actions", []))
    condition_score = list_f1(pred_prg.get("conditions", []), gold_prg.get("conditions", []))
    edge_score = edge_f1(pred_prg.get("edges", []), gold_prg.get("edges", []))
    struct_score = structure_score(pred_prg.get("structure", {}), gold_prg.get("structure", {}))

    w_action = 0.2
    w_edge = 0.5
    w_structure = 0.2
    w_condition = 0.1

    reward = (
        w_action * action_score +
        w_edge * edge_score +
        w_structure * struct_score +
        w_condition * condition_score
    )

    return {
        "reward": reward,
        "action_score": action_score,
        "edge_score": edge_score,
        "structure_score": struct_score,
        "condition_score": condition_score
    }
