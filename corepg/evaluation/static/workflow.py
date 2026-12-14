"""Prepare blinded static review batches and score validated judgments locally."""
import copy
import random

from .common import digest, require
from .compat import normalize_judgments
from .frozen_protocol import VERSION
from .scoring import metric_error, score_one

JUDGMENT_ERRORS = (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError)
EMPTY = {'facts_status': 'empty', 'graph_status': 'empty', 'fact_issues': [], 'graph_issues': [],
         'facts': [], 'graph': None, 'audit': None, 'alignment': None}


def target_payload(sample, seed):
    return {'protocol': VERSION, 'stage': 'target', 'id': sample['id'], 'source': sample['source'],
            'reference_graph': sample['reference_graph'],
            'previous_targets': [v['target'] for v in seed.get('saved_variants', [])]}


def prediction_payloads(sample, target, models):
    # Stable randomized aliases prevent the same label/order identifying a model to the judge.
    order = list(models)
    random.Random('frozen-ablation-v1:' + sample['id']).shuffle(order)
    result = []
    for start in range(0, len(order), 4):
        mapping = {a: m for a, m in zip('ABCD', order[start:start+4]) if sample['predictions'][m]['raw_prediction'].strip()}
        if not mapping:
            continue  # Empty outputs are deterministically scored locally under the existing policy.
        payload = {'protocol': VERSION, 'stage': 'prediction', 'id': sample['id'], 'source': sample['source'],
            'reference_graph': sample['reference_graph'], 'frozen_target': target, 'target_digest': digest(target),
            'predictions': {a: sample['predictions'][m] for a, m in mapping.items()}}
        result.append((start // 4 + 1, payload, mapping))
    return result


def score_predictions(sample, payload, mapping, value, models):
    # The authoritative target comes from the frozen local input, never a prediction reply.
    target = copy.deepcopy(payload['frozen_target'])
    require(digest(target) == payload['target_digest'] == value['target_digest'], 'Frozen target changed before scoring')
    view = {'id': sample['id'], 'source': sample['source'], 'reference_graph': sample['reference_graph'],
            'predictions': payload['predictions']}
    rows = []
    for alias, model in mapping.items():
        prediction = copy.deepcopy(value['predictions'][alias])
        # Only normalize this prediction. The frozen target never enters the normalizer,
        # including any historical provenance/resolution metadata it contains.
        result = {'id': sample['id'], 'target': {}, 'predictions': {alias: prediction}}
        try:
            normalized, changes = normalize_judgments({'samples': [result]}, {'samples': [view]})
            prediction = normalized['samples'][0]['predictions'][alias]
        except JUDGMENT_ERRORS as exc:
            changes = [{'id': sample['id'], 'alias': alias, 'operation': 'normalization_failed',
                        'reason': str(exc), 'fallback': 'validate_original_prediction'}]
        try:
            row = score_one(view, alias, prediction, target, None, model, models[model])
        except JUDGMENT_ERRORS as exc:
            reason = 'Local judgment validation: ' + str(exc)
            row = {'id': sample['id'], 'alias': alias, 'model': model, 'label': models[model],
                   'EPF1': metric_error(reason), 'GLBI': metric_error(reason),
                   'validation_errors': [reason], 'human_validated': False,
                   'raw_prediction_hash': digest(view['predictions'][alias]['raw_prediction'])}
        row.update(shared_target_digest=payload['target_digest'], shared_target_status=target['status'],
                   joint_protocol=VERSION, evaluation_protocol=VERSION, local_changes=changes)
        rows.append(row)
    require(digest(target) == payload['target_digest'], 'Frozen target mutated during local scoring')
    return rows
