"""Reject incomplete audits, non-verbatim evidence and inconsistent alignments."""
from .common import require, quotes, index_by_id, digest
from corepg.evaluation.graph.graph import parse_graph, GATEWAYS

KINDS = {'action', 'sequence', 'condition', 'constraint', 'message', 'boundary', 'control'}


def facts(value, text):
    items = index_by_id(value, 'facts')
    seen = set()
    for fact in items.values():
        require(fact.get('kind') in KINDS, 'unsupported fact kind')
        for key in ('statement', 'actor', 'condition', 'polarity', 'modality', 'occurrence'):
            require(isinstance(fact.get(key), str), 'fact missing '+key)
        require(fact['statement'].strip() and fact['occurrence'].strip(), 'blank fact/occurrence')
        require(fact['polarity'] in ('positive', 'negative'), 'invalid polarity')
        signature = digest({k: fact[k].casefold().strip() for k in
                            ('kind', 'statement', 'actor', 'condition', 'polarity', 'modality', 'occurrence')})
        require(signature not in seen, 'duplicate fact in same occurrence')
        seen.add(signature)
        quotes(fact.get('quotes'), text)
    return value


def status(obj, allowed):
    require(isinstance(obj, dict) and obj.get('status') in allowed, 'invalid response status')
    require(isinstance(obj.get('issues'), list) and all(isinstance(x, str) for x in obj['issues']), 'issues must be strings')
    if obj['status'] != 'ok':
        require(bool(obj['issues']), 'non-ok response requires explanation')
    else:
        require(not obj['issues'], 'unresolved issues must use needs_review')


def validate_target(obj, payload):
    status(obj, {'ok', 'needs_review'})
    facts(obj.get('facts'), payload['source'])
    if obj['status'] == 'ok':
        require(bool(obj['facts']), 'empty target inventory cannot be frozen')
    return obj


def validate_prediction(obj, payload):
    status(obj, {'ok', 'needs_review', 'invalid'})
    facts(obj.get('facts'), payload['raw_prediction'])
    if obj['status'] == 'ok':
        require(bool(obj['facts']), 'nonempty prediction has no extracted facts')
    if payload.get('candidate_graph') is not None:
        require(obj.get('graph') is None, 'LLM cannot overwrite deterministic graph')
        require(obj['status'] != 'invalid', 'a parsed graph must be audited or marked needs_review, not discarded as invalid')
    elif obj['status'] == 'ok':
        graph = obj.get('graph')
        require(isinstance(graph, dict), 'fallback canonical graph required')
        index_by_id(graph.get('nodes'), 'graph nodes')
        parse_graph(graph)
        for record in graph['nodes'] + graph.get('edges', []):
            quotes(record.get('quotes'), payload['raw_prediction'])
    return obj


def validate_audit(obj, payload):
    require(isinstance(obj, dict), 'audit must be an object')
    p = index_by_id(payload['prediction_facts'], 'prediction facts')
    t = index_by_id(payload['target_facts'], 'target facts')
    reviewed = index_by_id(obj.get('items'), 'audit items')
    require(set(reviewed) == set(p), 'audit must cover every supplied fact exactly once')
    for item in reviewed.values():
        decision = item.get('decision')
        require(decision in {'supported', 'contradicted', 'unsupported', 'uncertain'}, 'invalid audit decision')
        quotes(item.get('quotes'), payload['source'], required=decision in {'supported', 'contradicted'})
        covers = item.get('covers')
        require(isinstance(covers, list) and all(isinstance(x, str) for x in covers), 'covers must be string ids')
        require(len(covers) == len(set(covers)) and set(covers) <= set(t), 'unknown/duplicate target id')
        require(decision == 'supported' or not covers, 'only supported facts may receive coverage')
        require(isinstance(item.get('reason'), str) and item['reason'].strip(), 'missing audit reason')
    return obj


def validate_alignment(obj, payload):
    require(isinstance(obj, dict), 'alignment must be an object')
    pg, rg = payload['prediction_graph'], payload['reference_graph']
    pn, rn = {n['id']: n for n in pg['nodes']}, {n['id']: n for n in rg['nodes']}
    pe = {e['id']: e for e in pg['edges'] if e['kind'] == 'sequence' and e['condition'].strip()}
    re = {e['id']: e for e in rg['edges'] if e['kind'] == 'sequence' and e['condition'].strip()}
    for key, pred, ref in [('nodes', pn, rn), ('guards', pe, re)]:
        records = obj.get(key)
        require(isinstance(records, list), 'missing alignment '+key)
        seen_p, seen_r = set(), set()
        for item in records:
            require(isinstance(item, dict), 'alignment record must be an object')
            p, r, d = item.get('prediction_id'), item.get('reference_id'), item.get('decision')
            require(isinstance(p, str) and p in pred and p not in seen_p, 'unknown/duplicate prediction id')
            seen_p.add(p)
            require(d in {'matched', 'unmatched', 'uncertain'}, 'invalid alignment decision')
            require(isinstance(item.get('reason'), str) and item['reason'].strip(), 'missing alignment reason')
            if d == 'matched':
                require(isinstance(r, str) and r in ref and r not in seen_r, 'unknown/many-to-one reference alignment')
                seen_r.add(r)
                if key == 'nodes':
                    a, b = pred[p]['kind'], ref[r]['kind']
                    require(a == b or (a in GATEWAYS and b in GATEWAYS), 'incompatible node kinds')
            else:
                require(r is None, 'unmatched/uncertain reference must be null')
        require(seen_p == set(pred), 'alignment must explicitly address every prediction entity')
    return obj


VALIDATORS = {'target': validate_target, 'prediction': validate_prediction,
              'audit': validate_audit, 'alignment': validate_alignment}


def resolutions(obj, payload, text, required_quotes):
    items = obj.get('resolutions')
    require(isinstance(items, list), 'resolutions must be an array')
    previous = payload['previous_analysis']['issues']
    require(len(items) == len(previous), 'each previous issue needs a disposition')
    for item, issue in zip(items, previous):
        require(isinstance(item, dict) and item.get('issue') == issue, 'resolution issue mismatch')
        require(isinstance(item.get('decision'), str) and item['decision'].strip(), 'missing resolution decision')
        quotes(item.get('quotes'), text, required=required_quotes)


def validate_target_review(obj, payload):
    validate_target(obj, payload)
    resolutions(obj, payload, payload['source'], False)
    return obj


def validate_prediction_review(obj, payload):
    require(isinstance(obj, dict), 'prediction review must be an object')
    for prefix in ('facts', 'graph'):
        key = 'fact_issues' if prefix == 'facts' else 'graph_issues'
        status({'status': obj.get(prefix+'_status'), 'issues': obj.get(key)},
               {'ok', 'needs_review', 'invalid'})
    facts(obj.get('facts'), payload['raw_prediction'])
    if obj['facts_status'] == 'ok':
        require(bool(obj['facts']), 'ok fact extraction must be nonempty and complete')
    # A previously parsed meaningful graph is never discarded as wholly invalid by review.
    if payload.get('candidate_graph') is not None:
        require(obj['facts_status'] != 'invalid' and obj['graph_status'] != 'invalid',
                'parsed prediction cannot be discarded as invalid')
    graph = obj.get('graph')
    if graph is not None:
        require(isinstance(graph, dict), 'review graph must be an object')
        index_by_id(graph.get('nodes'), 'review graph nodes')
        require(isinstance(graph.get('edges'), list), 'review graph edges required')
        parse_graph(graph)
        for item in graph['nodes'] + graph['edges']:
            quotes(item.get('quotes'), payload['raw_prediction'])
    if obj['graph_status'] == 'ok':
        require(graph is not None or payload.get('candidate_graph') is not None,
                'ok graph review requires a graph')
    resolutions(obj, payload, payload['raw_prediction'], True)
    return obj


VALIDATORS.update(target_review=validate_target_review,
                  prediction_review=validate_prediction_review,
                  alignment_review=validate_alignment)
