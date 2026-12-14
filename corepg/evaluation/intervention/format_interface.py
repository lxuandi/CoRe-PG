"""Model-independent representation adapter; input is one original output only.

Keeps V4-complete graphs unchanged. Reads explicitly declared legacy task nodes,
typed inline endpoints and unique local aliases. Never consults source/reference
text, another view or scores; undeclared bare endpoints stay local errors.
"""
import copy
import json
import re
from collections import defaultdict

from . import partial_parse as v4

INTERFACE_POLICY = 'paged-output-format-interface/1.0'
TYPES = {'action', 'start', 'end', 'xor', 'or', 'and', 'waiting'}
IDENTIFIER = re.compile(r'(?:[a-zA-Z]\d+|[se])$')
DECODER = json.JSONDecoder()


def strings(text):
    """Positions of complete JSON strings; apostrophes in task labels are literal."""
    found, i = [], 0
    while i < len(text):
        if text[i] == '"':
            value, end = DECODER.raw_decode(text, i)
            if not isinstance(value, str):
                raise ValueError('nonstring_literal')
            found.append((i, end, value))
            i = end
        else:
            i += 1
    return found


def split_actor(body):
    quoted = strings(body)
    bars = [i for i, c in enumerate(body) if c == '|' and not any(a <= i < b for a, b, _ in quoted)]
    if len(bars) > 1:
        raise ValueError('ambiguous_actor_separator')
    if not bars:
        return body.strip(), ''
    label, actor = body[:bars[0]].strip(), body[bars[0]+1:].strip()
    if not actor:
        return label, ''
    value = json.loads(actor)
    if not isinstance(value, str):
        raise ValueError('actor_not_string')
    return label, value


def legacy_node(line, number, changes):
    """Read a NODE record, with absent kind meaning a legacy named task."""
    body, actor = split_actor(line[5:].strip())
    quoted = strings(body)
    prefix, label = body, None
    if quoted:
        if len(quoted) != 1 or body[quoted[0][1]:].strip():
            raise ValueError('ambiguous_node_label')
        prefix, label = body[:quoted[0][0]].strip(), quoted[0][2]
    words = prefix.split()
    if not words:
        raise ValueError('node_identity_missing')
    kind, explicit_id, assumed = None, None, False
    if words[0].lower() in TYPES:
        kind = words[0].lower()
        if label is None or (label == '' and len(words) > 1):
            label = ' '.join(words[1:])
    elif len(words) >= 2 and words[1].lower() in TYPES:
        explicit_id, kind = words[0], words[1].lower()
        if label is None or (label == '' and len(words) > 2):
            label = ' '.join(words[2:])
    else:
        # NODE declarations in the legacy textual graph identify named tasks.
        # No gateway/boundary is inferred from a word embedded inside an ID.
        kind, assumed = 'action', True
        if label:
            explicit_id = prefix
        elif len(words) >= 2 and IDENTIFIER.fullmatch(words[0]):
            explicit_id, label = words[0], ' '.join(words[1:])
        else:
            label = prefix
    if label is None:
        label = ''
    if kind in ('action', 'waiting') and not label.strip():
        raise ValueError('empty_action_label')
    nid = explicit_id or ('iface_n_' + str(number) + '_' + v4.sha(line)[:10])
    aliases = {body, prefix, label, nid}
    if not explicit_id and words[0].lower() in TYPES:
        aliases.add(words[0])
    changes.append({'operation': 'read_legacy_node_declaration', 'line': number,
                    'raw_record': line, 'node_id': nid, 'kind': kind,
                    'kind_convention': 'untyped_named_task_is_action' if assumed else 'explicit_type',
                    'aliases': sorted(x for x in aliases if x)})
    return dict(id=nid, kind=kind, label=label, actor=actor), aliases, assumed


def split_arrow(line):
    body = line[5:].strip()
    quoted = strings(body)
    positions = [m.start() for m in re.finditer('->', body)
                 if not any(a <= m.start() < b for a, b, _ in quoted)]
    if len(positions) != 1:
        raise ValueError('one_explicit_arrow_required')
    i = positions[0]
    return body[:i].strip(), body[i+2:].strip()


def inline_node(text):
    """Only typed, quoted endpoint definitions count as inline declarations."""
    m = re.match(r'(?:(\S+)\s+)?(action|start|end|xor|or|and|waiting)\s+(?=")', text, re.I)
    if not m:
        return None
    label, end = DECODER.raw_decode(text, m.end())
    if not isinstance(label, str) or (m[2].lower() in ('action', 'waiting') and not label.strip()):
        return None
    expression = text[:end]
    return m[1], m[2].lower(), label, expression


def guard(text):
    text = text.strip()
    if not text:
        return ''
    if text.startswith('(') and text.endswith(')'):
        return text[1:-1].strip()
    value = json.loads(text)
    if not isinstance(value, str):
        raise ValueError('nonstring_guard')
    return value


def endpoint_matches(text, table, *, target=False):
    prefix_guard = None
    if target:
        prefix_guard, text = v4.old.v2.prefix_guard(text)
    result = []
    for alias, ids in table.items():
        if len(ids) != 1 or not text.startswith(alias):
            continue
        suffix = text[len(alias):]
        if suffix and not suffix[0].isspace():
            continue
        try:
            value = guard(suffix)
        except ValueError:
            continue
        values = [v for v in (prefix_guard, value) if v]
        result.append((next(iter(ids)), values))
    return result


def legacy_edges(lines, nodes, aliases, changes, errors):
    clean, blocked = v4.valid_nodes(nodes, [], [])
    table = defaultdict(set)
    for alias, nid in v4.old.aliases_for(clean).items():
        table[alias].add(nid)
    live = {n['id'] for n in clean}
    for alias, ids in aliases.items():
        table[alias].update(n for n in ids if n in live and n not in blocked)
    for nid in live - blocked:
        table[nid] = {nid}
    edges = []
    for number, line in lines:
        try:
            # Existing, exact V4 interpretations take precedence.
            try:
                edge = v4.org_edge_with_local_guard_error(line, clean, changes, number)
            except ValueError:
                left, right = split_arrow(line)
                possibilities = {}
                for source, sg in endpoint_matches(left, table):
                    for target, tg in endpoint_matches(right, table, target=True):
                        if source == target and left != right and source.startswith('iface_'):
                            # Different textual endpoints are not proof of a self-loop.
                            continue
                        conditions = list(dict.fromkeys(sg + tg))
                        condition = conditions[0] if len(conditions) == 1 else ''
                        if len(conditions) > 1:
                            condition = {'unresolved_explicit_guards': conditions, 'raw_record': line}
                        edge = dict(source=source, target=target, kind='sequence', condition=condition)
                        possibilities[v4.canonical(edge)] = edge
                if len(possibilities) != 1:
                    raise ValueError('undeclared_or_ambiguous_edge')
                edge = next(iter(possibilities.values()))
                changes.append({'operation': 'read_unique_legacy_edge_endpoints', 'line': number,
                                'raw_record': line, 'source': edge['source'], 'target': edge['target']})
            edges.append(edge)
        except (ValueError, TypeError, KeyError):
            # Retain a local penalty; an unreadable record never erases other records.
            nonempty_guard = bool(re.search(r'"[^"\n]+"\s*$', line) or re.search(r'\([^\n]+\)', line))
            errors.append(v4.error('edge', 'undeclared_or_ambiguous_edge', line,
                                   units=1 + int(nonempty_guard), line=number))
    return v4.normalize({'nodes': nodes, 'edges': edges}, changes, errors)


def interpret(raw, view, *, finish_reason, hit_output_limit, previous=None):
    base = v4.interpret(raw, view, finish_reason=finish_reason,
                        hit_output_limit=hit_output_limit, previous=previous)
    base = dict(base, interface_policy=INTERFACE_POLICY, untyped_task_nodes=[])
    if view != 'org' or not base['errors'] or base['truncated'] or len(raw.encode('utf-8')) > 2_000_000:
        return base
    changes, errors, nodes, edge_lines = [], [], [], []
    aliases = defaultdict(set)
    untyped = []
    try:
        text = v4.old.v2.outer_text(raw, changes)
        for number, record in enumerate(text.splitlines(), 1):
            line = record.strip()
            if not line or line in ('ORG/1', 'END_ORG', '```'):
                continue
            if line.startswith('NODE '):
                try:
                    try:
                        node = v4.old.org_node(line, changes, number)
                        local_aliases = set()
                    except ValueError:
                        node, local_aliases, assumed = legacy_node(line, number, changes)
                        if assumed:
                            untyped.append(node['id'])
                    nodes.append(node)
                    for name in local_aliases:
                        if name:
                            aliases[name].add(node['id'])
                except (ValueError, TypeError):
                    errors.append(v4.error('node', 'unresolved_node_declaration', line, line=number))
            elif line.startswith('EDGE '):
                edge_lines.append((number, line))
            elif re.match(r'^(?:DATAOBJECT|TEXTANNOTATION|ACTOR)\s', line, re.I):
                changes.append({'operation': 'retain_unscored_metadata', 'line': number, 'text': line})
            else:
                errors.append(v4.error('record', 'unrecognized_org_line', line, line=number))
        inline = {}
        for number, line in edge_lines:
            try:
                endpoints = split_arrow(line)
            except ValueError:
                continue
            for endpoint in endpoints:
                # Prefer a declared endpoint plus an explicit guard. In particular,
                # `end ""` must not create a second End node beside declared `end`.
                known = defaultdict(set)
                for a, nid in v4.old.aliases_for(nodes).items():
                    known[a].add(nid)
                for a, ids in aliases.items():
                    known[a].update(ids)
                has_reference = False
                for a in known:
                    if not endpoint.startswith(a):
                        continue
                    suffix = endpoint[len(a):]
                    if suffix and not suffix[0].isspace():
                        continue
                    try:
                        guard(suffix)
                        has_reference = True
                        break
                    except ValueError:
                        pass
                if has_reference:
                    continue
                try:
                    data = inline_node(endpoint)
                except ValueError:
                    continue
                if data is None:
                    continue
                nid, kind, label, expression = data
                existing = [n for n in nodes if n['kind'] == kind and n['label'] == label
                            and (nid is None or n['id'] == nid)]
                if len(existing) == 1:
                    aliases[expression].add(existing[0]['id'])
                    continue
                if len(existing) > 1:
                    for n in existing:
                        aliases[expression].add(n['id'])
                    continue
                key = (nid, kind, label)
                if key not in inline:
                    new_id = nid or 'iface_inline_' + v4.sha(v4.canonical(key))[:16]
                    inline[key] = new_id
                    nodes.append(dict(id=new_id, kind=kind, label=label, actor=''))
                    changes.append({'operation': 'read_explicit_inline_node', 'line': number,
                                    'expression': expression, 'node_id': new_id})
                aliases[expression].add(inline[key])
        graph = legacy_edges(edge_lines, nodes, aliases, changes, errors)
    except (ValueError, TypeError, KeyError):
        return base
    if not any(c['operation'] in ('read_legacy_node_declaration', 'read_explicit_inline_node',
                                  'read_unique_legacy_edge_endpoints') for c in changes):
        return base
    unique_errors = {v4.canonical([e['component'], e['reason'], e['record']]): e for e in errors}
    errors = list(unique_errors.values())
    return dict(base, graph=graph, changes=changes, errors=errors,
                error_units=sum(e['units'] for e in errors), previous_ready=False,
                status='interface_partial' if errors else 'interface_recovered',
                untyped_task_nodes=sorted(set(untyped)),
                baseline_v4={'nodes': len(base['graph']['nodes']), 'edges': len(base['graph']['edges']),
                             'error_units': base['error_units'], 'status': base['status']})
