"""Evidence precision and supported, one-to-one target coverage."""
from collections import Counter
from .common import harmonic, require, index_by_id
from corepg.evaluation.graph.core import assignment


def score_epf(prediction_facts, target_facts, audit_items):
    p = index_by_id(prediction_facts, 'prediction facts')
    t = index_by_id(target_facts, 'target facts')
    a = index_by_id(audit_items, 'audit items')
    require(set(a) == set(p), 'incomplete evidence audit')
    require(bool(t), 'target fact inventory must be nonempty')
    decisions = Counter(item['decision'] for item in a.values())
    supported = [key for key in p if a[key]['decision'] == 'supported']
    tids = list(t)
    weights = [[float(tid in a[key]['covers']) for tid in tids] for key in supported]
    matches = [(supported[i], tids[j]) for i, j, w in assignment(weights) if w > 0]
    precision = len(supported)/len(p) if p else 0.0
    recall = len(matches)/len(t)
    lower = harmonic(precision, recall)
    pending = decisions['uncertain'] > 0
    uncertain_ids = [key for key in p if a[key]['decision'] == 'uncertain']
    # These bounds require COMPLETE, fixed fact inventories. Unknown audits are not zeros.
    upper_p = (len(supported)+len(uncertain_ids))/len(p) if p else 0.0
    upper_r = min(len(t), len(matches)+len(uncertain_ids))/len(t)
    return {'status': 'needs_review' if pending else 'ok', 'score': None if pending else lower,
            'precision': None if pending else precision, 'recall': None if pending else recall,
            'conservative_lower_bound': lower, 'predicted_facts': len(p), 'target_facts': len(t),
            'possible_upper_bound': harmonic(upper_p, upper_r), 'uncertain_fact_ids': uncertain_ids,
            'reason': ['uncertain evidence audit: '+key for key in uncertain_ids],
            'supported_facts': len(supported), 'covered_targets': len(matches),
            'decisions': dict(decisions), 'matches': [{'prediction_id': x, 'target_id': y} for x,y in matches],
            'uncovered_target_ids': sorted(set(t)-{y for _,y in matches}),
            'estimator': 'LLM-evidence-estimated; not human-validated'}
