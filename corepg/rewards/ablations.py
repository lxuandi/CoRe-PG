"""Single-stream, single-component and output-constraint ablations."""
import math

WEIGHTS = {'action_score': 0.2, 'edge_score': 0.5,
           'structure_score': 0.2, 'condition_score': 0.1}

ORG_KEYS = ('Faithfulness', 'Correctness', 'Complexity', 'Readability', 'Start/End')
REMOVED_BY_MODE = {
    'full_minus_org_faithfulness': 'Faithfulness',
    'full_minus_org_correctness': 'Correctness',
    'full_minus_org_complexity': 'Complexity',
    'full_minus_org_readability': 'Readability',
    'full_minus_org_start_end': 'Start/End',
}

PRG_MODES = tuple("full_minus_" + key.removesuffix("_score") for key in WEIGHTS)
MODES = ("full", "prg_only", "org_only", *PRG_MODES, *REMOVED_BY_MODE, "full_minus_format")


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown CoRe-PG configuration: {mode}")


def effective_prg_weights(mode):
    validate_mode(mode)
    removed = mode.removeprefix('full_minus_') + '_score'
    remaining = sum(weight for name, weight in WEIGHTS.items() if name != removed)
    return {name: 0.0 if name == removed else weight / remaining
            for name, weight in WEIGHTS.items()}


def mask_prg(result, mode):
    weights = effective_prg_weights(mode)
    removed = mode.removeprefix('full_minus_') + '_score'
    remaining = sum(weight for name, weight in WEIGHTS.items() if name != removed)
    # Keep original component scores for audit. Change only the weighted sum.
    effective = dict(result)
    effective.update(original_reward=result['reward'], removed_component=removed,
                     removed_weight=WEIGHTS[removed], remaining_original_weight_sum=remaining,
                     effective_weights=weights, weight_policy='PRG_remaining_weights_sum1')
    effective['reward'] = sum(weight * result[name] for name, weight in weights.items() if name != removed)
    return effective


def aggregate_org(scores, mode):
    if mode not in REMOVED_BY_MODE:
        return sum(scores.values()) / len(scores) if scores else 0.0
    if not scores:
        return 0.0  # Preserve the original empty-score-dictionary fallback.
    # A nonempty malformed output must not silently become a different ablation.
    # The original caller catches this exception and applies its ORG -0.5 fallback.
    if set(scores) != set(ORG_KEYS):
        raise ValueError('Expected the original five remapped ORG-v2 dimensions')
    if any(not isinstance(value, (int, float)) or not math.isfinite(value)
           or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError('Expected finite remapped ORG scores within [0,1]')
    removed = REMOVED_BY_MODE[mode]
    return sum(scores[key] for key in ORG_KEYS if key != removed) / 4
