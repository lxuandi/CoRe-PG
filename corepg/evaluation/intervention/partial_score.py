"""Known facts retain credit; opaque local contributions never match anything."""
import copy
from collections import Counter, defaultdict
from .partial_parse import BASE, POLICY, canonical, sha, require
from .alignment_reuse import choose, labeled_identity
from .dvic_protocol import PROTOCOL
from ..graph.graph import parse_graph, norm, CONTROL
from ..graph.core import atoms, CAPE_FAMILIES, harmonic, signed_edits

FOUR = ('before_org', 'after_org', 'before_prg', 'after_prg')
ORG = FOUR[:2]


def verify_receipts(records, jobs, sample_id, model_id):
    require(set(records) == set(FOUR), 'four_original_generations_required')
    calls, identities, parameters = set(), set(), set()
    for slot, row in records.items():
        r, raw = row['receipt'], row['raw']
        require(r.get('schema') == PROTOCOL and r.get('job_id') in jobs, 'unknown_generation_protocol_or_job')
        job = jobs[r['job_id']]
        require(slot == job['version'] + '_' + job['view'], 'generation_slot_mismatch')
        require(r.get('sample_id') == sample_id, 'generation_sample_mismatch')
        for field in ('sample_id', 'version', 'view', 'source_sha256'):
            require(r.get(field) == job[field], 'generation_metadata_mismatch:' + field)
        require(r.get('messages_sha256') == sha(canonical(job['messages'])) and r.get('raw_completion_sha256') == sha(raw), 'generation_hash_mismatch')
        require(r.get('context_mode') == 'fresh_single_source_single_view' and r.get('parent_call_ids') == [] and r.get('derived_from_prediction') is False, 'generation_not_independent')
        require(r.get('input_truncated') is False, 'input_truncated')
        # Output truncation is now a local failure, not a provenance failure.
        require(r.get('finish_reason') in ('eos', 'length', 'max_new_tokens'), 'unknown_generation_termination')
        call = r.get('call_id')
        require(isinstance(call, str) and call and call not in calls, 'reused_or_missing_call_id')
        identity = r.get('model_identity')
        require(isinstance(identity, dict) and identity.get('model_id') == model_id and identity.get('weights_fingerprint'), 'model_identity_mismatch')
        require(isinstance(r.get('generation_parameters'), dict) and r['generation_parameters'], 'missing_generation_parameters')
        calls.add(call)
        identities.add(canonical(identity))
        parameters.add(canonical(r['generation_parameters']))
    require(len(identities) == len(parameters) == 1, 'mixed_weights_or_parameters')
    return {'verified': True, 'call_ids': sorted(calls), 'weights_fingerprint': records[FOUR[0]]['receipt']['model_identity']['weights_fingerprint'],
            'independence': 'verified runtime receipts, not an independent cryptographic proof'}


def normalized_node(node):
    # Preserve the exact label normalization already used by the frozen metrics.
    return next(iter(parse_graph({'nodes': [node], 'edges': []}).nodes.values()))


def signature(node):
    n = normalized_node(node)
    return n.kind, norm(n.label), norm(n.actor)


def effect(mapping):
    return mapping['key'], mapping.get('equivalent_label')


def align(graph, version, pair, bank, preferred=None):
    if preferred:
        donor = next((x for x in bank if x['graph_id'] == preferred and version in x['versions']), None)
        if donor and labeled_identity(donor['graph']) != labeled_identity(graph):
            preferred = None
    mapping, donor, method = choose(graph, version, bank, preferred)
    if mapping is not None:
        return dict(mapping, method=method, node_methods={n['id']: method for n in graph['nodes']}, unresolved_nodes=[],
                    semantic_complete=True, donor_graphs=[donor['graph_id']], guard_notes=[], conflicts=[])

    # Local lexical evidence cannot certify arbitrary paraphrases.
    nodes, methods, donors, conflicts = {}, {}, set(), []
    refs = {}
    for side in ('reference_before', 'reference_after'):
        for n in pair[side]['nodes']:
            refs.setdefault(n['key'], []).append(n)
    ref_text, ref_kind = defaultdict(set), defaultdict(set)
    for key, declarations in refs.items():
        for row in declarations:
            n = normalized_node(row)
            ref_text[(n.kind, norm(n.label))].add(key)
            ref_kind[n.kind].add(key)
    counts = Counter(signature(n) for n in graph['nodes'])
    kind_counts = Counter(n['kind'] for n in graph['nodes'])
    source_records = defaultdict(list)
    for source in bank:
        if source['status'] != 'reviewed' or version not in source['versions']:
            continue
        count = Counter(signature(n) for n in source['graph']['nodes'])
        answers = {n['id']: n for n in source['answer']['nodes']}
        for n in source['graph']['nodes']:
            sig = signature(n)
            if count[sig] == 1:
                a = answers[n['id']]
                record = {'key': a['key'], 'reason': 'Unique identical declared node in validated judgment ' + source['graph_id']}
                if a['equivalent_label'] is not None:
                    record['equivalent_label'] = a['equivalent_label']
                source_records[sig].append((record, source['graph_id']))
    for n in graph['nodes']:
        nid, sig = n['id'], signature(n)
        candidates = source_records[sig] if counts[sig] == 1 else []
        effects = {canonical(effect(x[0])) for x in candidates}
        if len(effects) == 1:
            nodes[nid] = copy.deepcopy(candidates[0][0])
            methods[nid] = 'reviewed_unique_node_reuse'
            donors.update(x[1] for x in candidates)
            continue
        if len(effects) > 1:
            conflicts.append({'node': nid, 'reason': 'conflicting_reviewed_node_mappings', 'candidates': [x[0] for x in candidates]})
        candidates = ref_text[(sig[0], sig[1])]
        if len(candidates) == 1:
            nodes[nid] = {'key': next(iter(candidates)), 'reason': 'Unique reference kind and normalized literal label; no paraphrase inferred'}
            methods[nid] = 'unique_literal_reference'
        elif n['kind'] in ('start', 'end') and kind_counts[n['kind']] == 1 and len(ref_kind[n['kind']]) == 1:
            nodes[nid] = {'key': next(iter(ref_kind[n['kind']])), 'reason': 'Unique boundary role only; original named trigger/outcome preserved'}
            methods[nid] = 'unique_boundary_role_preserve_label'
    by_key = defaultdict(list)
    for nid, m in nodes.items():
        by_key[m['key']].append(nid)
    for key, claimants in by_key.items():
        if len(claimants) > 1:
            conflicts.append({'key': key, 'nodes': claimants, 'reason': 'multiple_nodes_claim_same_entity'})
            for nid in claimants:
                nodes.pop(nid)
                methods.pop(nid)

    # A condition normalization needs identical original endpoints AND guard.
    # This also carries the prediction's explicit gateway question, so the gold
    # question cannot be used to turn an unqualified Yes/No into a new guard.
    conditions, guard_notes = [], []
    target_nodes = {n['id']: n for n in graph['nodes']}
    for e in graph['edges']:
        if not e['condition'].strip() or not all(x in nodes for x in (e['source'], e['target'])):
            continue
        candidates = []
        for source in bank:
            if source['status'] != 'reviewed' or version not in source['versions']:
                continue
            sn = {n['id']: n for n in source['graph']['nodes']}
            sm = {n['id']: n for n in source['answer']['nodes']}
            for change in source['answer']['conditions']:
                se = source['graph']['edges'][int(change['edge_id'][1:]) - 1]
                if (se['kind'], se['condition']) != (e['kind'], e['condition']):
                    continue
                if all(signature(sn[se[f]]) == signature(target_nodes[e[f]]) and sm[se[f]]['key'] == nodes[e[f]]['key'] for f in ('source', 'target')):
                    candidates.append((change, source['graph_id']))
        equivalents = {x[0]['equivalent'] for x in candidates}
        if len(equivalents) == 1:
            change = candidates[0][0]
            conditions.append({'source': e['source'], 'target': e['target'], 'original': e['condition'],
                               'equivalent': change['equivalent'], 'reason': 'Exact endpoint and guard reuse from ' + candidates[0][1]})
            donors.update(x[1] for x in candidates)
        elif len(equivalents) > 1:
            guard_notes.append({'edge': e, 'reason': 'conflicting_condition_mappings_preserved_original'})
    return dict(nodes=nodes, conditions=conditions, method='local_partial_alignment', node_methods=methods,
                unresolved_nodes=[n['id'] for n in graph['nodes'] if n['id'] not in nodes], semantic_complete=False,
                donor_graphs=sorted(donors), guard_notes=guard_notes, conflicts=conflicts,
                previous_whole_graph_status=method)


def atomize(parsed, alignment):
    graph = parsed['graph']
    mappings = alignment['nodes']
    nodes, errors = [], []
    condition_map = {(x['source'], x['target'], x['original']): x['equivalent'] for x in alignment['conditions']}
    for n in graph['nodes']:
        if n['kind'] not in CONTROL:
            continue
        if n['id'] not in mappings:
            errors.append({'component': 'node', 'units': 1, 'reason': 'semantic_identity_unresolved', 'record': n})
            continue
        m = mappings[n['id']]
        nodes.append(dict(n, key=m['key'], label=m.get('equivalent_label', n['label'])))
    ids = {n['id'] for n in nodes}
    edges = []
    for e in graph['edges']:
        if e['source'] not in ids or e['target'] not in ids:
            errors.append({'component': 'edge', 'units': 1 + int(bool(e['condition'].strip())),
                           'reason': 'endpoint_semantic_identity_unresolved', 'record': e})
        else:
            edges.append(dict(e, condition=condition_map.get((e['source'], e['target'], e['condition']), e['condition'])))
    value = atoms(parse_graph({'nodes': nodes, 'edges': edges}), strict=True, families=CAPE_FAMILIES)
    return {'facts': sorted(value), 'error_units': parsed['error_units'] + sum(e['units'] for e in errors),
            'semantic_errors': errors, 'known_atom_count': len(value), 'retained_node_count': len(nodes),
            'retained_edge_count': len(edges), 'semantic_complete': alignment['semantic_complete'],
            'truncated': parsed['truncated'], 'parser_status': parsed['status']}


def f1(predicted, reference, extra_units=0):
    p, g = set(predicted), set(reference)
    tp, denominator = len(p & g), len(p) + len(g) + extra_units
    return dict(score=2 * tp / denominator if denominator else None, matched=tp,
                known_predicted=len(p), reference=len(g), unmatched_units=extra_units,
                denominator=denominator, matched_facts=sorted(p & g), missed=sorted(g - p), extra_known=sorted(p - g))


def score_pair(pair, slots):
    gold = [atoms(parse_graph(pair['reference_' + version]), strict=True, families=CAPE_FAMILIES) for version in ('before', 'after')]
    edits, stable = signed_edits(*gold), gold[0] & gold[1]
    require(edits and stable, 'reference_requires_real_edit_and_invariants')
    details, deltas, uncertainty = {}, {}, {}
    for view in ('org', 'prg'):
        before, after = [slots[v + '_' + view] for v in ('before', 'after')]
        b, a = set(map(tuple, before['facts'])), set(map(tuple, after['facts']))
        delta, invariant = signed_edits(b, a), b & a
        u = before['error_units'] + after['error_units']
        deltas[view], uncertainty[view] = delta, u
        details['SPEF_' + view] = f1(delta, edits, u)
        details['CIP_' + view] = f1(invariant, stable, u)
    agreement = f1(deltas['prg'], deltas['org'], uncertainty['prg'] + uncertainty['org'])
    parts = {'prg_correctness': details['SPEF_prg'], 'org_correctness': details['SPEF_org'], 'view_agreement': agreement}
    dvic = 0.0 if not deltas['prg'] or not deltas['org'] else harmonic([x['score'] for x in parts.values()])
    details['DVIC'] = {'score': dvic, 'components': parts}
    metrics = {}
    for metric, key in [('SPEF', 'SPEF_org'), ('CIP', 'CIP_org'), ('DVIC', 'DVIC')]:
        needed = FOUR if metric == 'DVIC' else ORG
        if any(slots[s]['truncated'] or not slots[s]['semantic_complete'] for s in needed):
            status = 'local_estimate'
        elif any(slots[s]['error_units'] for s in needed):
            status = 'partial_aligned'
        else:
            status = 'complete_aligned'
        metrics[metric] = {'status': status, 'score': details[key]['score'], 'unmatched_units': sum(slots[s]['error_units'] for s in needed)}
    return metrics, details
