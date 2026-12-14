"""Lossless single-view formats and auditable, isolated-generation receipts.

This module adapts syntax only. It never infers semantic alignment or repairs a
prediction from the gold reference. Graph operations are defined in corepg.evaluation.graph.
"""
import hashlib
import json
import re
import uuid
from pathlib import Path

PROTOCOL = 'paged-independent-views/1.0'
KINDS = {'action', 'start', 'end', 'xor', 'or', 'and'}
IDENTIFIER = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}\Z')


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('duplicate_json_key:' + key)
        out[key] = value
    return out


def reject_constant(value):
    raise ValueError('non_finite_json_constant:' + value)


def loads(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)


def check_graph(graph):
    if not isinstance(graph, dict) or set(graph) != {'nodes', 'edges'}:
        raise ValueError('graph_requires_nodes_and_edges_only')
    if not isinstance(graph['nodes'], list) or not isinstance(graph['edges'], list):
        raise ValueError('nodes_and_edges_must_be_arrays')
    seen = set()
    for n in graph['nodes']:
        if not isinstance(n, dict) or set(n) != {'id', 'kind', 'label', 'actor'}:
            raise ValueError('invalid_node_fields')
        if any(not isinstance(n[k], str) for k in n):
            raise ValueError('node_fields_must_be_strings')
        if not IDENTIFIER.fullmatch(n['id']) or n['id'] in seen:
            raise ValueError('duplicate_or_invalid_local_id')
        if n['kind'] not in KINDS or (n['kind'] == 'action' and not n['label'].strip()):
            raise ValueError('invalid_kind_or_empty_action')
        seen.add(n['id'])
    seen_edges = set()
    for e in graph['edges']:
        if not isinstance(e, dict) or set(e) != {'source', 'target', 'kind', 'condition'}:
            raise ValueError('invalid_edge_fields')
        if any(not isinstance(e[k], str) for k in e):
            raise ValueError('edge_fields_must_be_strings')
        if e['source'] not in seen or e['target'] not in seen:
            raise ValueError('dangling_endpoint')
        if e['kind'] != 'sequence':
            raise ValueError('control_projection_requires_sequence_edges')
        signature = canonical(e)
        if signature in seen_edges:
            raise ValueError('duplicate_edge')
        seen_edges.add(signature)
    return graph


def without_keys(graph):
    """For reference round-trip QA only, never label this as a model generation."""
    return check_graph({
        'nodes': [{k: n.get(k, '') for k in ('id', 'kind', 'label', 'actor')} for n in graph['nodes']],
        'edges': [dict(e) for e in graph['edges']],
    })


def render_view(graph, view):
    g = without_keys(graph)
    if view == 'prg':
        return json.dumps({'prg': g}, ensure_ascii=False, indent=2)
    if view != 'org':
        raise ValueError('unknown_view')
    quote = lambda t: json.dumps(t, ensure_ascii=False)
    lines = ['ORG/1']
    for n in g['nodes']:
        lines.append(f"NODE {n['id']} {n['kind']} {quote(n['label'])} | {quote(n['actor'])}")
    for e in g['edges']:
        lines.append(f"EDGE {e['source']} -> {e['target']} {quote(e['condition'])}")
    return '\n'.join(lines + ['END_ORG'])


def parse_view(raw, view):
    if not isinstance(raw, str) or not raw.strip() or len(raw.encode('utf-8')) > 2_000_000:
        raise ValueError('empty_or_oversized_output')
    if view == 'prg':
        obj = loads(raw)
        if not isinstance(obj, dict) or set(obj) != {'prg'}:
            raise ValueError('expected_exactly_one_prg_view')
        return check_graph(obj['prg'])
    if view != 'org':
        raise ValueError('unknown_view')
    lines = [s.strip() for s in raw.strip().splitlines() if s.strip()]
    if lines[0] != 'ORG/1' or lines[-1] != 'END_ORG':
        raise ValueError('missing_org_header_or_terminator')
    nodes, edges, edge_section = [], [], False
    decoder = json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=reject_constant)
    for line in lines[1:-1]:
        if line.startswith('NODE ') and not edge_section:
            try:
                _, node_id, kind, body = line.split(maxsplit=3)
                label, end = decoder.raw_decode(body)
                rest = body[end:].lstrip()
                if not rest.startswith('|'):
                    raise ValueError('missing_actor_separator')
                actor = loads(rest[1:].strip())
                nodes.append(dict(id=node_id, kind=kind, label=label, actor=actor))
            except (ValueError, TypeError) as error:
                raise ValueError('invalid_org_node:' + str(error)) from error
        elif line.startswith('EDGE '):
            edge_section = True
            parts = line.split(maxsplit=4)
            if len(parts) != 5 or parts[2] != '->':
                raise ValueError('invalid_org_edge')
            edges.append(dict(source=parts[1], target=parts[3], kind='sequence', condition=loads(parts[4])))
        else:
            raise ValueError('unconsumed_org_line:' + line[:80])
    return check_graph(dict(nodes=nodes, edges=edges))


def make_messages(source, view, config):
    if view not in {'prg', 'org'} or not isinstance(source, str) or not source.strip():
        raise ValueError('invalid_source_or_view')
    return [
        {'role': 'system', 'content': config['common_instruction'] + '\n\n' + config['views'][view]},
        {'role': 'user', 'content': 'Process description:\n' + source},
    ]


def make_receipt(job, raw, model_identity, generation_parameters, *, call_id=None,
                 input_truncated=False, hit_output_limit=False):
    """Call only for a real fresh generation, from the actual runtime metadata.

    A receipt is an auditable assertion by the generating process, not a
    cryptographic proof of independence. Synthetic QA receipts are marked in tests.
    """
    return {
        'schema': PROTOCOL,
        'job_id': job['job_id'], 'sample_id': job['sample_id'],
        'version': job['version'], 'view': job['view'],
        'call_id': call_id or str(uuid.uuid4()),
        'model_identity': model_identity,
        'generation_parameters': generation_parameters,
        'source_sha256': job['source_sha256'],
        'messages_sha256': sha(canonical(job['messages'])),
        'raw_completion_sha256': sha(raw),
        'context_mode': 'fresh_single_source_single_view',
        'parent_call_ids': [], 'derived_from_prediction': False,
        'input_truncated': input_truncated, 'hit_output_limit': hit_output_limit,
    }


def verify_quartet(records, jobs, *, expected_model_identity=None):
    """records maps before_prg etc. to {raw, receipt}; no gold is used here."""
    slots = {f'{s}_{v}' for s in ('before', 'after') for v in ('prg', 'org')}
    if set(records) != slots:
        raise ValueError('four_independent_generations_required')
    calls, samples, identities, parameters = set(), set(), set(), set()
    parsed = {}
    for slot in sorted(slots):
        record = records[slot]
        r, raw = record['receipt'], record['raw']
        if r.get('schema') != PROTOCOL or r.get('job_id') not in jobs:
            raise ValueError('unknown_generation_job_or_protocol')
        job = jobs[r['job_id']]
        if slot != f"{job['version']}_{job['view']}":
            raise ValueError('generation_slot_mismatch')
        for field in ('sample_id', 'version', 'view', 'source_sha256'):
            if r.get(field) != job[field]:
                raise ValueError('generation_job_metadata_mismatch:' + field)
        if r.get('messages_sha256') != sha(canonical(job['messages'])) or r.get('raw_completion_sha256') != sha(raw):
            raise ValueError('generation_hash_mismatch')
        if r.get('context_mode') != 'fresh_single_source_single_view' or r.get('parent_call_ids') != [] or r.get('derived_from_prediction') is not False:
            raise ValueError('generation_not_independent')
        if r.get('input_truncated') is not False or r.get('hit_output_limit') is not False:
            raise ValueError('truncated_generation_requires_retry_or_failure_record')
        if not isinstance(r.get('call_id'), str) or not r['call_id'].strip() or r['call_id'] in calls:
            raise ValueError('generation_call_reused')
        identity = r.get('model_identity')
        if not isinstance(identity, dict) or not identity.get('model_id') or not identity.get('weights_fingerprint'):
            raise ValueError('model_identity_required')
        if expected_model_identity is not None and identity != expected_model_identity:
            raise ValueError('unexpected_model_identity')
        if not isinstance(r.get('generation_parameters'), dict) or not r['generation_parameters']:
            raise ValueError('generation_parameters_required')
        calls.add(r['call_id']); samples.add(r['sample_id'])
        identities.add(canonical(identity)); parameters.add(canonical(r['generation_parameters']))
        parsed[slot] = parse_view(raw, job['view'])
    if len(samples) != 1 or len(identities) != 1 or len(parameters) != 1:
        raise ValueError('mixed_sample_model_or_parameters')
    return parsed


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Parse one saved view; no inference or API calls.')
    ap.add_argument('--view', choices=['prg', 'org'], required=True)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    result = parse_view(args.input.read_text(encoding='utf-8-sig'), args.view)
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('PARSE_OK nodes=%d edges=%d API_requests=0' % (len(result['nodes']), len(result['edges'])))
