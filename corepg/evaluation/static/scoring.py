"""Independent metric validation; unchanged EPF1/GLBI arithmetic."""
from .compat import VERSION, POLICY, validate_facts, validate_graph, validate_alignment, normalize_judgments
import copy
import json
from .common import require, index_by_id, digest
from .compact import decode
from .epf import score_epf
from .logic import canonical, regions, score_glbi
from .fallback import zero, pending
from .validation import validate_target, validate_audit
from .protocol import PROTOCOL


def strict_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)


def envelope(value, payload, input_digest):
    obj = decode(value)
    require(isinstance(obj, dict), 'response must be an object')
    require(obj.get('protocol') == PROTOCOL, 'joint protocol mismatch')
    require(obj.get('input_digest') == input_digest, 'response belongs to a different input')
    samples = index_by_id(obj.get('samples'), 'response samples')
    require(set(samples) == {s['id'] for s in payload['samples']}, 'missing/extra sample IDs')
    for sid, sample in samples.items():
        preds = sample.get('predictions')
        require(isinstance(preds, dict) and set(preds) == {'A'}, 'missing/extra prediction aliases: '+sid)
        require('target' in sample, 'target missing: '+sid)
        require(all(isinstance(v, dict) for v in preds.values()), 'prediction results must be objects: '+sid)
    return obj, samples


def normalize_returned_graph(graph):
    """Preserve semantic graph; map caller edge IDs to scorer canonical edge IDs."""
    require(isinstance(graph, dict), 'returned graph must be object')
    index_by_id(graph.get('nodes'), 'returned graph nodes')
    edges = index_by_id(graph.get('edges'), 'returned graph edges')
    normalized = canonical(graph)
    def signature(e):
        return e['source'], e['target'], e['kind'], e.get('condition', '')
    canonical_edges = {signature(e): e['id'] for e in normalized['edges']}
    signatures = [signature(e) for e in edges.values()]
    require(len(signatures) == len(set(signatures)), 'duplicate returned edges would collapse identities')
    mapping = {eid: canonical_edges[signature(edge)] for eid, edge in edges.items()}
    return normalized, mapping


def metric_error(message):
    return {'status': 'validation_error', 'score': None, 'reason': str(message)}


def score_one(sample, alias, prediction, target, target_error, model, label):
    source_pred = sample['predictions'][alias]
    raw, candidate = source_pred['raw_prediction'], source_pred['candidate_graph']
    reference = sample['reference_graph']
    errors = []
    try:
        gold_regions = regions(reference)
        scope = {'status': 'ok', 'eligible': bool(gold_regions), 'regions': len(gold_regions)}
    except (ValueError, KeyError, TypeError) as exc:
        gold_regions = []
        scope = {'status': 'unsupported_reference', 'eligible': False, 'reason': str(exc)}
    row = {'id': sample['id'], 'alias': alias, 'model': model, 'label': label,
           'raw_prediction_hash': digest(raw), 'reference_scope': scope,
           'EPF1': pending('not_scored'), 'GLBI': pending('not_scored'),
           'human_validated': False, 'joint_protocol': PROTOCOL}
    if not raw.strip():
        try:
            require(prediction.get('facts_status') == prediction.get('graph_status') == 'empty', 'empty input requires empty statuses')
            require(prediction.get('facts') == [] and prediction.get('fact_issues') == []
                    and prediction.get('graph_issues') == [], 'empty prediction must not contain facts/issues')
            require(all(k in prediction and prediction[k] is None for k in ('graph','audit','alignment')), 'empty output must use null judgments')
            row['EPF1'] = zero('empty_prediction')
            row['GLBI'] = zero('empty_prediction', eligible=scope['eligible']) if scope['status']=='ok' else {
                'status': 'unsupported_reference', 'score': None, 'reason': scope['reason']}
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
            row['EPF1'] = row['GLBI'] = metric_error(exc)
        row['validation_errors'] = errors
        return row
    fs, gs = prediction.get('facts_status'), prediction.get('graph_status')
    row.update(facts_status=fs, graph_status=gs, validation_policy=POLICY)
    try:
        require(all(k in prediction for k in ('facts_status','fact_issues','facts','audit')), 'missing fact judgment fields')
        validate_facts(prediction, raw, candidate)
        if fs == 'invalid':
            require(prediction['audit'] is None, 'invalid prediction must have audit=null')
            row['EPF1'] = zero('invalid_prediction_by_judge')
        elif target_error:
            row['EPF1'] = metric_error('target: '+target_error)
            errors.append('target: '+target_error)
        elif target['status'] != 'ok':
            require(prediction['audit'] is None, 'uncertain target requires audit=null')
            row['EPF1'] = {'status': 'needs_review', 'score': None, 'reason': target['issues']}
        elif fs != 'ok':
            require(prediction['audit'] is None, 'incomplete facts require audit=null')
            row['EPF1'] = {'status': 'needs_review', 'score': None, 'reason': prediction['fact_issues']}
        else:
            validate_audit(prediction['audit'], {'source': sample['source'], 'prediction_facts': prediction['facts'],
                                               'target_facts': target['facts']})
            row['EPF1'] = score_epf(prediction['facts'], target['facts'], prediction['audit']['items'])
    except (ValueError, KeyError, TypeError) as exc:
        errors.append('EPF1: '+str(exc))
        row['EPF1'] = metric_error(exc)

    try:
        require(all(k in prediction for k in ('graph_status','graph_issues','graph','alignment')), 'missing graph judgment fields')
        validate_graph(prediction, raw, candidate)
        pg, edge_ids = candidate, None
        if prediction['graph'] is not None:
            pg, edge_ids = normalize_returned_graph(prediction['graph'])
        alignment = prediction['alignment']
        if gs == 'ok':
            original_graph = prediction['graph'] if prediction['graph'] is not None else candidate
            validate_alignment(alignment, {'prediction_graph': original_graph, 'reference_graph': reference})
            alignment = copy.deepcopy(alignment)
            if edge_ids is not None:
                for record in alignment['guards']:
                    record['prediction_id'] = edge_ids[record['prediction_id']]
            validate_alignment(alignment, {'prediction_graph': pg, 'reference_graph': reference})
        else:
            require(alignment is None, 'unresolved graph requires alignment=null')
        if scope['status'] != 'ok':
            row['GLBI'] = {'status': 'unsupported_reference', 'score': None, 'reason': scope['reason']}
        elif gs == 'invalid':
            row['GLBI'] = zero('invalid_prediction_by_judge', eligible=scope['eligible'])
        elif gs != 'ok':
            row['GLBI'] = {'status': 'needs_review', 'score': None, 'reason': prediction['graph_issues']}
        else:
            try:
                pred_regions = regions(pg)
            except (ValueError, KeyError, TypeError) as exc:
                row['GLBI'] = {'status': 'unsupported_prediction', 'score': None, 'reason': str(exc),
                               'reference_eligible': scope['eligible']}
            else:
                if not pred_regions or not gold_regions:
                    row['GLBI'] = ({'status': 'not_applicable', 'score': None, 'reference_eligible': False}
                                   if not pred_regions and not gold_regions else
                                   zero('missing_or_extra_regions', eligible=scope['eligible']))
                else:
                    row['GLBI'] = score_glbi(pg, reference, alignment)
    except (ValueError, KeyError, TypeError) as exc:
        errors.append('GLBI: '+str(exc))
        row['GLBI'] = metric_error(exc)
    row['validation_errors'] = errors
    return row
