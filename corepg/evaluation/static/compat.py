"""Versioned validation fixes; never change facts, graph topology, or metric formulas."""
import copy
import re
from collections import Counter

from .common import require, quotes, index_by_id
from .validation import status, facts, validate_alignment as legacy_alignment
from corepg.evaluation.graph.graph import parse_graph, GATEWAYS

VERSION = 'paged-judge-repair/2.0'
POLICY = 'substantive-activity-boundary/1'


def activity_boundary(a, b):
    if {a['kind'], b['kind']} not in ({'action', 'start'}, {'action', 'end'}):
        return False
    boundary = b if a['kind'] == 'action' else a
    label = boundary.get('label', '').strip()
    # A non-neutral label is only an eligibility condition, never a semantic matcher.
    neutral = r'(?:start|end|begin|beginning|finish|stop|terminate|termination|initial|final|开始|结束|终止)(?:\s*(?:event|node|process|流程|节点))?(?:[\s_:#-]*\d+)?'
    words = re.findall(r'[a-z]+', label.lower())
    generic = {'start','starts','started','end','ends','ended','begin','begins','beginning',
               'finish','finishes','finished','stop','stops','stopped','terminate','terminates',
               'terminated','termination','initial','final','complete','completed','completion',
               'event','node','process','workflow','the','this','a','an','is','has','been','will',
               'startevent','endevent','startnode','endnode'}
    generic_only = bool(words) and set(words) <= generic and not re.search(r'[^\x00-\x7f]', label)
    chinese_neutral = re.fullmatch(r'(?:流程|过程|节点)?(?:开始|结束|终止)(?:节点|事件)?\d*', label)
    return bool(label) and not (re.fullmatch(neutral, label, re.I) or generic_only or chinese_neutral)


def compatible(a, b):
    return a['kind'] == b['kind'] or (a['kind'] in GATEWAYS and b['kind'] in GATEWAYS) or activity_boundary(a, b)


def validate_alignment(obj, payload):
    # Validate all old identity, coverage, decision and one-to-one constraints. Only
    # the validation COPY treats an already judge-matched substantive boundary as
    # an activity. Real graphs, including start/end semantics, never change.
    shadow = copy.deepcopy(payload)
    pn = {n['id']: n for n in shadow['prediction_graph']['nodes']}
    rn = {n['id']: n for n in shadow['reference_graph']['nodes']}
    for item in obj.get('nodes', []) if isinstance(obj, dict) else []:
        a, b = pn.get(item.get('prediction_id')), rn.get(item.get('reference_id'))
        if item.get('decision') == 'matched' and a and b and activity_boundary(a, b):
            a['kind'] = b['kind'] = 'action'
    return legacy_alignment(obj, shadow)


def validate_facts(prediction, raw, candidate):
    status({'status': prediction.get('facts_status'), 'issues': prediction.get('fact_issues')}, {'ok','needs_review','invalid'})
    facts(prediction.get('facts'), raw)
    if prediction['facts_status'] == 'ok':
        require(bool(prediction['facts']), 'ok fact extraction must be nonempty and complete')
    if candidate is not None:
        require(prediction['facts_status'] != 'invalid', 'parsed prediction cannot be discarded as invalid')


def validate_graph(prediction, raw, candidate):
    status({'status': prediction.get('graph_status'), 'issues': prediction.get('graph_issues')}, {'ok','needs_review','invalid'})
    require(not (candidate is not None and prediction['graph_status'] == 'invalid'), 'parsed prediction cannot be discarded as invalid')
    graph = prediction.get('graph')
    if graph is not None:
        require(isinstance(graph, dict), 'review graph must be object')
        index_by_id(graph.get('nodes'), 'review nodes')
        index_by_id(graph.get('edges'), 'review edges')
        parse_graph(graph)
        for item in graph['nodes'] + graph['edges']:
            quotes(item.get('quotes'), raw)
    if prediction['graph_status'] == 'ok':
        require(graph is not None or candidate is not None, 'ok graph review requires a graph')


def normalize_judgments(value, payload):
    result, events = copy.deepcopy(value), []
    inputs = {s['id']: s for s in payload['samples']}

    def record(sid, alias, path, before, after, reason):
        events.append({'id': sid, 'alias': alias, 'path': path, 'before': copy.deepcopy(before),
                       'after': copy.deepcopy(after), 'reason': reason})

    def quote_whitespace(obj, text, sid, alias, path):
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key == 'quotes' and isinstance(val, list):
                    for i, q in enumerate(val):
                        if not isinstance(q, str) or not q.strip() or q in text:
                            continue
                        # Only whitespace differences, exact characters/case otherwise.
                        pattern = r'\s+'.join(re.escape(w) for w in q.split())
                        matches = list(re.finditer(pattern, text))
                        if len(matches) == 1:
                            exact = matches[0].group()
                            record(sid, alias, path + f'.quotes[{i}]', q, exact, 'unique whitespace-only source span')
                            val[i] = exact
                else:
                    quote_whitespace(val, text, sid, alias, path + '.' + key)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                quote_whitespace(item, text, sid, alias, path + f'[{i}]')

    for sample in result['samples']:
        sid, source = sample['id'], inputs[sample['id']]
        quote_whitespace(sample['target'], source['source'], sid, None, 'target')
        for alias, pred in sample['predictions'].items():
            raw = source['predictions'][alias]['raw_prediction']
            for key in ('facts', 'graph'):
                quote_whitespace(pred.get(key), raw, sid, alias, key)
            quote_whitespace(pred.get('audit'), source['source'], sid, alias, 'audit')
            graph = pred.get('graph') or source['predictions'][alias]['candidate_graph']
            alignment = pred.get('alignment')
            if not graph or not isinstance(alignment, dict):
                continue
            ref = source['reference_graph']
            for group in ('nodes', 'guards'):
                entities = lambda g: g['nodes'] if group == 'nodes' else [e for e in g['edges'] if e['kind']=='sequence' and e['condition'].strip()]
                pn, rn = ({n['id']: n for n in entities(g)} for g in (graph, ref))
                items = alignment.get(group)
                if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
                    continue
                pred_ids = [x.get('prediction_id') for x in items]
                if not all(isinstance(x, str) for x in pred_ids) or len(set(pred_ids)) != len(pred_ids) or not set(pred_ids) <= set(pn):
                    continue  # Unknown/duplicate prediction IDs cannot safely be rewritten.
                refs = Counter(x.get('reference_id') for x in items if x.get('decision')=='matched' and isinstance(x.get('reference_id'),str))
                for item in items:
                    old = copy.deepcopy(item)
                    rid, decision = item.get('reference_id'), item.get('decision')
                    problem = None
                    if decision in ('unmatched', 'uncertain') and rid is not None:
                        item['reference_id'] = None
                        record(sid, alias, group, old, item, 'null required by the existing explicit decision')
                    elif decision == 'matched':
                        if not isinstance(rid, str) or rid not in rn:
                            problem = 'unknown reference ID; correspondence needs review'
                        elif refs[rid] > 1:
                            problem = 'many-to-one conflict; no arbitrary winner selected'
                        elif group == 'nodes' and not compatible(pn[item['prediction_id']], rn[rid]):
                            problem = 'incompatible node kinds; semantic correspondence needs review'
                        elif group == 'nodes' and activity_boundary(pn[item['prediction_id']], rn[rid]):
                            record(sid, alias, group, old, item, 'accepted existing semantic match under ' + POLICY)
                        if problem:
                            item.update(decision='uncertain', reference_id=None, reason=problem + '; previous reason: ' + str(item.get('reason','')))
                            record(sid, alias, group, old, item, problem)
                for missing in sorted(set(pn) - set(pred_ids)):
                    item = {'prediction_id': missing, 'reference_id': None, 'decision': 'uncertain',
                            'reason': 'Judge omitted this entity; no match inferred locally.'}
                    items.append(item)
                    record(sid, alias, group, None, item, 'missing entity explicitly queued for review')
    return result, events
