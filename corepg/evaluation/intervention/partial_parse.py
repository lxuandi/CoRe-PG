"""Record-local extraction. Receives only one original completion, never gold."""
import copy
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from . import syntax_v3 as old
from .syntax_v3 import BASE, canonical, sha, require
from ..graph.graph import KINDS, CONTROL

POLICY = 'paged-local-partial-score/4.0'


def pairs(items):
    obj, conflicts = {}, {}
    for key, value in items:
        if key in obj and canonical(obj[key]) != canonical(value):
            conflicts.setdefault(key, [obj[key]]).append(value)
        else:
            obj[key] = value
    if conflicts:
        obj['__v4_conflicts__'] = conflicts
    return obj


class LocalJSON(old.PunctuationJSON):
    """Punctuation repair, but conflicting fields invalidate only their record."""
    def key(self):
        self.ws()
        if self.char() == '"':
            return self.scalar()
        match = re.match(r'([A-Za-z_][A-Za-z0-9_]*)"?\s*:', self.text[self.i:])
        require(match, 'unrecoverable_json_key_at:' + str(self.i))
        self.mark('restore_property_name_quotes', field=match[1])
        self.i += len(match[0]) - 1
        return match[1]

    def obj(self, implicit=False):
        if implicit:
            self.mark('restore_array_object_open_brace')
        else:
            self.i += 1
        items = []
        if self.char() == '}':
            self.i += 1
            return {}
        while True:
            key = self.key()
            require(isinstance(key, str), 'invalid_json_property')
            require(self.char() == ':', 'missing_json_colon_or_value_at:' + str(self.i))
            self.i += 1
            items.append((key, self.value()))
            char = self.char()
            if char == '}':
                self.i += 1
                return pairs(items)
            if not char:
                self.mark('close_terminal_json_object')
                return pairs(items)
            require(char == ',', 'unexpected_json_object_delimiter_at:' + str(self.i))
            self.i += 1
            if self.char() == '}':
                self.mark('remove_trailing_json_comma')
                self.i += 1
                return pairs(items)


def reject_constant(value):
    raise ValueError('nonfinite_json_number:' + value)


def decode(text, changes):
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=reject_constant)
    except ValueError:
        return LocalJSON(text, changes).parse()


def quoted_end(text, start):
    escaped = False
    for i in range(start + 1, len(text)):
        if escaped:
            escaped = False
        elif text[i] == '\\':
            escaped = True
        elif text[i] == '"':
            return i + 1
    return len(text)


def balanced_end(text, start):
    stack, i = [], start
    while i < len(text):
        c = text[i]
        if c == '"':
            end = quoted_end(text, i)
            if end == len(text) and text[end - 1:] != '"':
                return None
            i = end
            continue
        if c in '{[':
            stack.append(c)
        elif c in '}]':
            if not stack or (stack[-1], c) not in (('{', '}'), ('[', ']')):
                return None
            stack.pop()
            if not stack:
                return i + 1
        i += 1
    return None


def array_locations(text):
    """Do not interpret JSON-looking text inside a string as graph declarations."""
    found, i = defaultdict(list), 0
    while i < len(text):
        if text[i] != '"':
            i += 1
            continue
        end = quoted_end(text, i)
        try:
            value = json.loads(text[i:end])
        except ValueError:
            break
        if value in ('nodes', 'edges'):
            match = re.match(r'\s*:\s*\[', text[end:])
            if match:
                found[value].append(end + match.end())
        i = end
    return found


def complete_array_records(text, start, field, errors, changes):
    out, i = [], start
    decoder = json.JSONDecoder(object_pairs_hook=pairs, parse_constant=reject_constant)
    while i < len(text):
        while i < len(text) and text[i] in ' \r\n\t,':
            i += 1
        if i >= len(text) or text[i] == ']':
            break
        begin = i
        if text[i] in '{[':
            end = balanced_end(text, i)
            if end is None:
                errors.append(error(field, 'incomplete_or_unbalanced_record', text[begin:], offset=begin))
                break
            piece = text[i:end]
            try:
                out.append(decode(piece, changes))
            except (ValueError, TypeError, RecursionError) as exc:
                errors.append(error(field, str(exc), piece, offset=begin))
            i = end
        else:
            try:
                obj, end = decoder.raw_decode(text, i)
                out.append(obj)
                i = end
            except (ValueError, TypeError, RecursionError):
                # Retain the already completed prefix; no guessing where a broken
                # string ends and a new graph record begins.
                errors.append(error(field, 'unreadable_array_tail', text[begin:], offset=begin))
                break
    return out


def error(component, reason, record, units=1, **where):
    return dict(component=component, reason=reason, units=units, record=record, **where)


def parse_prg(text, changes, errors, truncated):
    if not truncated:
        try:
            obj = decode(text, changes)
            require(isinstance(obj, dict) and set(obj) == {'prg'}, 'exactly_one_requested_view_required')
            graph = obj['prg']
            require(isinstance(graph, dict), 'graph_not_object')
            require(not set(graph.get('__v4_conflicts__', {})) & {'nodes', 'edges'}, 'conflicting_graph_arrays')
            return graph
        except (ValueError, TypeError, RecursionError) as exc:
            changes.append({'operation': 'extract_completed_json_records', 'whole_json_error': str(exc)})
    # This fallback deliberately requires the requested view wrapper.
    require(re.match(r'^\s*\{\s*"prg"\s*:', text), 'requested_prg_wrapper_unavailable')
    loc = array_locations(text)
    graph = {}
    for field in ('nodes', 'edges'):
        if len(loc[field]) != 1:
            errors.append(error(field, 'missing_or_ambiguous_array', {'array_occurrences': len(loc[field])}))
            graph[field] = []
        else:
            graph[field] = complete_array_records(text, loc[field][0], field, errors, changes)
    return graph


def valid_nodes(records, changes, errors):
    groups = defaultdict(list)
    for index, node in enumerate(records):
        try:
            require(isinstance(node, dict), 'node_not_object')
            conflict = node.get('__v4_conflicts__', {})
            require(not set(conflict) & {'id', 'kind', 'label'}, 'conflicting_node_field')
            require(all(isinstance(node.get(f), str) for f in ('id', 'kind', 'label')), 'missing_or_invalid_node_field')
            require(node['id'].strip(), 'empty_node_id')
            kind = node['kind'].lower()
            kind = {'waiting': 'action', 'data_object': 'data', 'text_annotation': 'constraint'}.get(kind, KINDS.get(kind, kind))
            require(kind in set(KINDS.values()), 'unknown_node_kind')
            require(kind != 'action' or node['label'].strip(), 'empty_action_label')
            actor = node.get('actor', '')
            if not isinstance(actor, str) or 'actor' in conflict:
                changes.append({'operation': 'unscored_actor_field_unavailable', 'index': index, 'original': actor})
                actor = ''
            extra = {k: v for k, v in node.items() if k not in ('id', 'kind', 'label', 'actor')}
            if extra:
                changes.append({'operation': 'retain_node_metadata_outside_five_families', 'index': index, 'metadata': extra})
            n = dict(id=node['id'], kind=kind, label=node['label'], actor=actor)
            if n not in groups[n['id']]:
                groups[n['id']].append(n)
            else:
                changes.append({'operation': 'identical_node_set_semantics', 'index': index})
        except (ValueError, TypeError) as exc:
            errors.append(error('node', str(exc), node, index=index))
    nodes, blocked = [], set()
    occupied = set(groups)
    for nid, group in groups.items():
        if len(group) == 1:
            nodes.extend(group)
            continue
        blocked.add(nid)
        for index, node in enumerate(group):
            unique = '__v4_duplicate_' + sha(canonical(node))[:20]
            while unique in occupied:
                unique += '_'
            occupied.add(unique)
            node = dict(node, id=unique)
            nodes.append(node)
            changes.append({'operation': 'keep_conflicting_declaration_node_only', 'original_id': nid, 'internal_id': unique})
    return nodes, blocked


def org_edge_with_local_guard_error(line, nodes, changes, line_number):
    try:
        return old.org_edge(line, nodes, changes, line_number)
    except ValueError:
        pass
    # Preserve an unambiguous relation even when its guard cannot be decoded.
    body, table, candidates = line[5:].strip(), old.aliases_for(nodes), []
    for alias, source in table.items():
        if not body.startswith(alias):
            continue
        tail = body[len(alias):].lstrip()
        if not tail.startswith('->'):
            continue
        rest = tail[2:].strip()
        try:
            prefix, rest = old.v2.prefix_guard(rest)
        except ValueError:
            continue
        for target_alias, target in table.items():
            if not rest.startswith(target_alias):
                continue
            suffix = rest[len(target_alias):]
            if suffix and not suffix[0].isspace():
                continue
            candidates.append((source, target, prefix, suffix))
    endpoints = {(x[0], x[1]) for x in candidates}
    require(len(endpoints) == 1, 'undeclared_or_ambiguous_edge:' + line[:180])
    source, target = next(iter(endpoints))
    return {'source': source, 'target': target, 'kind': 'sequence',
            'condition': {'unparsed_original_org_guard': line, 'candidate_guard_expressions': [list(x[2:]) for x in candidates]}}


def normalize(graph, changes, errors, *, org_edges=None):
    require(isinstance(graph, dict), 'graph_not_object')
    for field in ('nodes', 'edges'):
        if not isinstance(graph.get(field), list):
            errors.append(error(field, 'missing_or_invalid_array', graph.get(field)))
            graph[field] = []
    for field, value in graph.items():
        if field not in ('nodes', 'edges'):
            changes.append({'operation': 'retain_graph_metadata', 'field': field, 'value': value})
    nodes, blocked = valid_nodes(graph['nodes'], changes, errors)
    # Conflicting declarations are kept as nodes, never as invented edge targets.
    table = old.aliases_for(nodes)
    for key in blocked:
        table.pop(key, None)
    node_map = {n['id']: n for n in nodes}
    edges = []
    records = graph['edges'] if org_edges is None else org_edges
    for index, original in enumerate(records):
        edge = original
        try:
            if org_edges is not None:
                line_number, line = original
                edge = org_edge_with_local_guard_error(line, nodes, changes, line_number)
            require(isinstance(edge, dict), 'edge_not_object')
            conflict = edge.get('__v4_conflicts__', {})
            require(not set(conflict) & {'source', 'target', 'kind'}, 'conflicting_edge_field')
            kind = edge.get('kind', 'sequence')
            require(isinstance(kind, str), 'edge_kind_not_string')
            kind = kind.lower()
            require(kind in ('sequence', 'association', 'message'), 'unknown_edge_kind')
            endpoints = []
            for field in ('source', 'target'):
                value = edge.get(field)
                require(isinstance(value, str) and value.strip(), 'missing_or_invalid_endpoint')
                require(value not in blocked, 'ambiguous_duplicate_endpoint')
                require(value in table, 'undeclared_or_ambiguous_endpoint')
                endpoints.append(table[value])
            source, target = endpoints
            if kind == 'sequence':
                require(all(node_map[x]['kind'] in CONTROL for x in endpoints), 'non_control_sequence_endpoint')
            else:
                changes.append({'operation': 'retain_edge_outside_five_families', 'index': index, 'edge': edge})
                continue
            condition = edge.get('condition', '')
            condition_bad = not isinstance(condition, str) or 'condition' in conflict
            if condition_bad:
                errors.append(error('condition', 'invalid_or_conflicting_condition', edge, index=index))
                condition = ''
            extra = {k: v for k, v in edge.items() if k not in ('source', 'target', 'kind', 'condition')}
            if extra:
                changes.append({'operation': 'retain_edge_metadata', 'index': index, 'metadata': extra})
            clean = dict(source=source, target=target, kind=kind, condition=condition)
            if clean not in edges:
                edges.append(clean)
            else:
                changes.append({'operation': 'identical_edge_set_semantics', 'index': index})
        except (ValueError, TypeError, KeyError) as exc:
            # A nonempty explicit guard is a second unsupported atomic claim.
            has_guard = isinstance(edge, dict) and isinstance(edge.get('condition'), str) and bool(edge['condition'].strip())
            if org_edges is not None:
                line = original[1]
                guard_match = re.search(r'("(?:[^"\\]|\\.)*")\s*$', line)
                try:
                    suffix_guard = bool(guard_match and json.loads(guard_match[1]).strip())
                except ValueError:
                    suffix_guard = True
                has_guard = suffix_guard or bool(re.search(r'->\s*\(', line))
            errors.append(error('edge', str(exc), original, units=1 + int(has_guard), index=index))
    return {'nodes': nodes, 'edges': edges}


def parse_org(text, changes, errors, truncated):
    nodes, edge_lines = [], []
    lines = text.splitlines(keepends=True)
    for index, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line or line in ('ORG/1', 'END_ORG', '```'):
            continue
        if index == len(lines) and truncated and not raw_line.endswith(('\r', '\n')):
            # A final syntactically complete, explicitly quoted line is safe too.
            if not line.endswith('"'):
                errors.append(error('record', 'cut_final_org_line', line, line=index))
                continue
        if line.endswith(' END_ORG'):
            prefix = line[:-len(' END_ORG')]
            try:
                old.condition_value(prefix.rsplit('->', 1)[-1].strip())
            except ValueError:
                pass
            # Never remove a terminator embedded in a quoted string.
            i, open_string = 0, False
            while i < len(prefix):
                if prefix[i] == '"':
                    end = quoted_end(prefix, i)
                    if end == len(prefix) and prefix[-1:] != '"':
                        open_string = True
                        break
                    i = end
                else:
                    i += 1
            if not open_string:
                line = prefix.rstrip()
                changes.append({'operation': 'separate_final_org_terminator', 'line': index})
        if line.startswith('NODE '):
            try:
                nodes.append(old.org_node(line, changes, index))
            except (ValueError, TypeError) as exc:
                errors.append(error('node', str(exc).split(':')[0], line, line=index))
        elif line.startswith('EDGE '):
            edge_lines.append((index, line))
        elif re.match(r'^(?:DATAOBJECT|TEXTANNOTATION|ACTOR)\s', line, re.I):
            changes.append({'operation': 'retain_org_metadata_outside_five_families', 'line': index, 'text': line})
        else:
            errors.append(error('record', 'unrecognized_org_line', line, line=index))
    return normalize({'nodes': nodes, 'edges': []}, changes, errors, org_edges=edge_lines)


def interpret(raw, view, *, finish_reason, hit_output_limit, previous=None):
    prior = previous if previous is not None else old.interpret(raw, view, finish_reason=finish_reason, hit_output_limit=hit_output_limit)
    require(prior['raw_completion_sha256'] == sha(raw), 'v3_raw_hash_mismatch')
    if prior['ready_for_alignment']:
        return dict(policy=POLICY, graph=copy.deepcopy(prior['graph']), errors=[], changes=prior['changes'],
                    previous_ready=True, status='complete_v3', truncated=False,
                    raw_completion_sha256=sha(raw), error_units=0)
    changes, errors = [], []
    truncated = bool(hit_output_limit or finish_reason != 'eos')
    try:
        require(isinstance(raw, str) and 0 < len(raw.encode('utf-8')) <= 2_000_000, 'invalid_output_size')
        text = old.v2.outer_text(raw, changes)
        if truncated and text.startswith('```'):
            text = text.split('\n', 1)[-1]
            changes.append({'operation': 'remove_open_fence_for_prefix_extraction'})
        if view == 'org':
            graph = parse_org(text, changes, errors, truncated)
        else:
            require(view == 'prg', 'unknown_view')
            graph = normalize(parse_prg(text, changes, errors, truncated), changes, errors)
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        graph = {'nodes': [], 'edges': []}
        errors.append(error('completion', str(exc), raw))
    if truncated:
        errors.append(error('completion', 'output_truncated_unknown_tail', {'finish_reason': finish_reason}))
    # Keep all sightings for audit, but apply set semantics to identical errors.
    unique_errors = {}
    for e in errors:
        record = e['record'][1] if e['component'] == 'edge' and isinstance(e['record'], tuple) else e['record']
        token = canonical([e['component'], e['reason'].split(':')[0], record])
        if token in unique_errors:
            unique_errors[token].setdefault('repeated_locations', []).append({k: v for k, v in e.items() if k in ('index', 'line', 'offset')})
        else:
            unique_errors[token] = e
    errors = list(unique_errors.values())
    return dict(policy=POLICY, graph=graph, errors=errors, changes=changes, previous_ready=False,
                status='partial' if errors else 'record_recovered', truncated=truncated,
                raw_completion_sha256=sha(raw), error_units=sum(e['units'] for e in errors))
