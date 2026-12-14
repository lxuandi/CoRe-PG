"""Seven-component structural GLBI with fixed semantic node/guard identities.

Finite graph postdominators and reachability are used. This does NOT implement a
BPMN token simulator, theorem prover, SMT condition solver or execution equivalence.
"""
from collections import Counter
from .common import require
from corepg.evaluation.graph.graph import Graph, Node, Edge, GATEWAYS, parse_graph, parse_output, ProtocolError
from corepg.evaluation.graph.core import assignment

NAMES = ('type', 'entry', 'branch', 'guard', 'join', 'following', 'order')


def canonical(value):
    graph = parse_graph(value) if isinstance(value, (Graph, dict)) and (isinstance(value, Graph) or 'nodes' in value or 'step_nodes' in value) else parse_output({'org': value}, view='org')
    return {'nodes': [{'id': n.id, 'kind': n.kind, 'label': n.label, 'actor': n.actor}
                      for n in sorted(graph.nodes.values(), key=lambda n: n.id)],
            'edges': [{'id': 'e'+str(i), 'source': e.source, 'target': e.target,
                       'kind': e.kind, 'condition': e.condition}
                      for i, e in enumerate(sorted(graph.edges))], 'warnings': list(graph.warnings)}


def component_f1(p, r):
    p, r = set(p), set(r)
    return 2*len(p&r)/(len(p)+len(r)) if p or r else 1.0


def regions(value):
    """Build regions in local IDs; no labels or reference-guided graph repairs."""
    g = parse_graph(value)
    require(len(g.nodes) <= 1000, 'graph node limit exceeded')
    nodes = dict(g.nodes)
    edges = [dict(e) for e in value['edges'] if e['kind'] == 'sequence']
    # Expose implicit splits without guessing the control type.
    for node in list(nodes.values()):
        outs = [e for e in edges if e['source'] == node.id]
        if node.kind not in GATEWAYS and len(outs) > 1:
            fork = '__implicit__'+node.id
            while fork in nodes:
                fork = '_'+fork
            nodes[fork] = Node(fork, 'unspecified_gateway')
            for edge in outs:
                edge['source'] = fork
            edges.append({'id': '__link__'+fork, 'source': node.id, 'target': fork,
                          'kind': 'sequence', 'condition': ''})
    ctrl = {k for k, n in nodes.items() if n.kind in GATEWAYS | {'action', 'start', 'end'}}
    adj, rev = {k: set() for k in ctrl}, {k: set() for k in ctrl}
    for e in edges:
        if e['source'] not in ctrl or e['target'] not in ctrl:
            raise ProtocolError('sequence_edge_with_noncontrol_endpoint')
        adj[e['source']].add(e['target'])
        rev[e['target']].add(e['source'])
    splits = [k for k in sorted(ctrl) if nodes[k].kind in GATEWAYS and len(adj[k]) > 1]
    if not splits:
        return []
    starts = {k for k in ctrl if nodes[k].kind == 'start' or not rev[k]}
    ends = {k for k in ctrl if not adj[k]}
    if any(adj[k] for k in ctrl if nodes[k].kind == 'end') or any(rev[k] for k in ctrl if nodes[k].kind == 'start'):
        raise ProtocolError('boundary_direction_invalid')

    def reachable(initial, adjacency, stop=frozenset()):
        seen, pending = set(), list(initial)
        while pending:
            key = pending.pop()
            if key in seen or key in stop:
                continue
            seen.add(key)
            pending.extend(adjacency[key])
        return seen

    if not starts or not ends or reachable(starts, adj) != ctrl or reachable(ends, rev) != ctrl:
        raise ProtocolError('disconnected_or_no_finite_exit')
    exit_id = object()
    universe = set(ctrl) | {exit_id}
    post = {k: set(universe) for k in ctrl}
    post[exit_id] = {exit_id}
    for _ in range(len(ctrl)**2+1):
        update = {k: {k} | set.intersection(*(post[x] for x in (adj[k] or {exit_id}))) for k in ctrl}
        if all(update[k] == post[k] for k in ctrl):
            break
        post.update(update)
    else:
        raise ProtocolError('postdom_failed')

    def frontier(initial, adjacency, stop=frozenset()):
        seen, result, pending = set(), set(), list(initial)
        while pending:
            key = pending.pop()
            if key in seen or key in stop:
                continue
            seen.add(key)
            if nodes[key].kind not in GATEWAYS:
                result.add(key)
            else:
                pending.extend(adjacency[key])
        return result

    out = []
    for split in splits:
        common = post[split]-{split, exit_id}
        # Immediate postdominator precedes every other strict postdominator.
        nearest = [x for x in common if all(y in post[x] for y in common-{x})]
        if common and len(nearest) != 1:
            raise ProtocolError('ambiguous_postdominator')
        join = nearest[0] if nearest else None
        stop = {split} | ({join} if join else set())
        branches = []
        internal = set()
        for edge in sorted((e for e in edges if e['source'] == split), key=lambda e:e['id']):
            visited = reachable([edge['target']], adj, stop)
            members = {x for x in visited if nodes[x].kind == 'action'}
            internal |= visited
            branches.append({'id': edge['id'], 'members': members,
                             'first': frontier([edge['target']], adj, stop),
                             'guard_id': edge['id'] if edge['condition'].strip() else None})
        actions = {x for x in internal if nodes[x].kind == 'action'}
        order = {(a, b) for a in actions for b in reachable(adj[a], adj, stop) if b in actions and b != a}
        if join:
            join_kind = nodes[join].kind if nodes[join].kind in GATEWAYS else 'implicit_merge'
            join_frontier = frontier(rev[join], rev, {split})
            following = frontier(adj[join], adj) if nodes[join].kind in GATEWAYS else {join}
        else:
            join_kind, join_frontier, following = 'separate_ends', internal & ends, set()
        out.append({'id': split, 'kind': nodes[split].kind, 'entry': frontier(rev[split], rev, {split}),
                    'branches': branches, 'join_kind': join_kind, 'join_frontier': join_frontier,
                    'following': following, 'order': order})
    return out


def _mapped(region, node_ids, guard_ids):
    def node(k):
        return node_ids.get(k, 'unmatched:'+k)
    return {**region, 'entry': {node(k) for k in region['entry']},
            'branches': [{**b, 'members': {node(k) for k in b['members']},
                          'first': {node(k) for k in b['first']},
                          'guard': guard_ids.get(b['guard_id'], 'unmatched_guard:'+str(b['guard_id'])) if b['guard_id'] else None}
                         for b in region['branches']],
            'join_frontier': {node(k) for k in region['join_frontier']},
            'following': {node(k) for k in region['following']},
            'order': {(node(a), node(b)) for a,b in region['order']}}


def compare_regions(p, r):
    pb, rb = p['branches'], r['branches']
    # Freeze one branch assignment using CONTENT only, never guard correctness.
    weights = [[component_f1(a['members'] or a['first'], b['members'] or b['first']) for b in rb] for a in pb]
    bm = assignment(weights)
    slots = {i: j for i,j,_ in bm}
    def branch_atoms(branches, predicted):
        result = set()
        for i,b in enumerate(branches):
            slot = slots.get(i, 'extra'+str(i)) if predicted else i
            values = b['members'] or b['first'] or {'EMPTY_BRANCH'}
            result.update((slot, x) for x in values)
        return result
    def guards(branches, predicted):
        return {(slots.get(i, 'extra'+str(i)) if predicted else i, b['guard'])
                for i,b in enumerate(branches) if b['guard'] is not None}
    parts = {'type': float(p['kind'] == r['kind'] and p['kind'] != 'unspecified_gateway'),
             'entry': component_f1(p['entry'], r['entry']),
             'branch': component_f1(branch_atoms(pb, True), branch_atoms(rb, False)),
             'guard': component_f1(guards(pb, True), guards(rb, False)),
             'join': float(p['join_kind'] == r['join_kind'] and p['join_kind'] != 'unspecified_gateway') * component_f1(p['join_frontier'], r['join_frontier']),
             'following': component_f1(p['following'], r['following']),
             'order': component_f1(p['order'], r['order'])}
    active = {'type': True, 'entry': bool(p['entry'] or r['entry']), 'branch': True,
              'guard': bool(guards(pb,True) or guards(rb,False)), 'join': True,
              'following': bool(p['following'] or r['following']), 'order': bool(p['order'] or r['order'])}
    score = sum(parts[k] for k in NAMES if active[k])/sum(active.values())
    errors = []
    for k in NAMES:
        if active[k] and parts[k] < 1:
            errors.append({'component': k, 'prediction_region': p['id'], 'reference_region': r['id'], 'score': parts[k]})
    # Structural witnesses, explicitly not claims of a feasible execution trace.
    witnesses = {'wrong_guard_bindings': sorted(guards(pb,True)-guards(rb,False), key=str),
                 'missing_guard_bindings': sorted(guards(rb,False)-guards(pb,True), key=str),
                 'extra_order_relations': sorted(p['order']-r['order']),
                 'missing_order_relations': sorted(r['order']-p['order'])}
    return {'score': score, 'components': parts, 'applicable': active,
            'branch_matches': [{'prediction_edge': pb[i]['id'], 'reference_edge': rb[j]['id'], 'content_f1': w} for i,j,w in bm],
            'errors': errors, 'structural_witnesses': witnesses}


def score_glbi(prediction, reference, alignment):
    try:
        gold = regions(reference)
    except (ProtocolError, ValueError) as exc:
        return {'status': 'unsupported_reference', 'score': None, 'reason': str(exc), 'reference_eligible': False}
    try:
        pred = regions(prediction)
    except (ProtocolError, ValueError) as exc:
        return {'status': 'unsupported_prediction', 'score': None, 'reason': str(exc), 'reference_eligible': bool(gold)}
    if not gold and not pred:
        return {'status': 'not_applicable', 'score': None, 'reference_eligible': False, 'reference_regions': 0, 'prediction_regions': 0}
    uncertainties = [{'entity': group, **x} for group in ('nodes','guards') for x in alignment[group]
                     if x['decision'] == 'uncertain']
    uncertain = bool(uncertainties)
    pn = {n['id']: 'p:'+n['id'] for n in prediction['nodes']}
    rn = {n['id']: 'r:'+n['id'] for n in reference['nodes']}
    for row in alignment['nodes']:
        if row['decision'] == 'matched':
            pn[row['prediction_id']] = rn[row['reference_id']]
    pg = {e['id']: 'pguard:'+e['id'] for e in prediction['edges']}
    rg = {e['id']: 'rguard:'+e['id'] for e in reference['edges']}
    for row in alignment['guards']:
        if row['decision'] == 'matched':
            pg[row['prediction_id']] = rg[row['reference_id']]
    ps, rs = [_mapped(x,pn,pg) for x in pred], [_mapped(x,rn,rg) for x in gold]
    cells = [[compare_regions(p,r) for r in rs] for p in ps]
    # Explicitly matched split identities constrain region assignment. Implicit splits
    # have no original gateway identity, so use content assignment for those regions.
    matched_nodes = {x['prediction_id']:x['reference_id'] for x in alignment['nodes'] if x['decision']=='matched'}
    rg_ids = {r['id'] for r in rs}
    bound_ref = {v:k for k,v in matched_nodes.items() if v in rg_ids}
    weights = []
    for i,p in enumerate(ps):
        row = []
        for j,r in enumerate(rs):
            allowed = (p['id'] not in matched_nodes or matched_nodes[p['id']] == r['id']) and (r['id'] not in bound_ref or bound_ref[r['id']] == p['id'])
            row.append(cells[i][j]['score'] if allowed else 0.0)
        weights.append(row)
    selected = [(i,j,w) for i,j,w in assignment(weights) if w > 0]
    score = 2*sum(w for _,_,w in selected)/(len(ps)+len(rs))
    components = {}
    for name in NAMES:
        vals = [cells[i][j]['components'][name] for i,j,_ in selected if cells[i][j]['applicable'][name]]
        components[name] = sum(vals)/len(vals) if vals else None
    return {'status': 'needs_review' if uncertain else 'ok', 'score': None if uncertain else score,
            'reason': [f'{x["entity"]}:{x["prediction_id"]}: {x["reason"]}' for x in uncertainties],
            'uncertain_alignments': uncertainties,
            'conservative_unaligned_diagnostic': score if uncertain else None,
            'reference_eligible': bool(gold), 'reference_regions': len(rs), 'prediction_regions': len(ps),
            'matches': [{'prediction_region': ps[i]['id'], 'reference_region': rs[j]['id'], **cells[i][j]} for i,j,_ in selected],
            'unmatched_prediction_regions': [p['id'] for i,p in enumerate(ps) if i not in {x[0] for x in selected}],
            'unmatched_reference_regions': [r['id'] for j,r in enumerate(rs) if j not in {x[1] for x in selected}],
            'component_means_matched_only': components,
            'scope': 'structural control-region consistency; finite-path reachability; not execution equivalence'}
