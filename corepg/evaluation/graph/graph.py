"""Loss-aware input adapters. Never repair predictions with reference data."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field


class ProtocolError(ValueError):
    def __init__(self, code, detail=""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


KINDS = {"activity": "action", "action": "action", "startnode": "start",
         "start": "start", "endnode": "end", "end": "end", "xor": "xor",
         "or": "or", "and": "and", "exclusive": "xor", "inclusive": "or",
         "parallel": "and", "dataobject": "data", "data": "data",
         "textannotation": "constraint", "constraint": "constraint",
         "actor": "actor", "unspecified_gateway": "unspecified_gateway"}
GATEWAYS = {"xor", "or", "and", "unspecified_gateway"}
CONTROL = GATEWAYS | {"action", "start", "end"}


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    label: str = ""
    actor: str = ""
    key: str | None = None  # Explicit cross-graph entity identity, NOT a local ID.


@dataclass(frozen=True, order=True)
class Edge:
    source: str
    target: str
    kind: str = "sequence"
    condition: str = ""


@dataclass
class Graph:
    nodes: dict[str, Node]
    edges: tuple[Edge, ...]
    warnings: list[str] = field(default_factory=list)
    origin: str = "canonical"

    def validate(self):
        for node_id, node in self.nodes.items():
            if node_id != node.id or node.kind not in set(KINDS.values()):
                raise ProtocolError("invalid_node_identity_or_kind")
            if node.key is not None and (not isinstance(node.key, str) or not node.key.strip()):
                raise ProtocolError("invalid_alignment_key")
        keys = [n.key for n in self.nodes.values() if n.key is not None]
        if len(keys) != len(set(keys)):
            raise ProtocolError("duplicate_alignment_key")
        for edge in self.edges:
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise ProtocolError("dangling_endpoint", f"{edge.source} -> {edge.target}")
            if edge.kind not in {"sequence", "association", "message"}:
                raise ProtocolError("unknown_edge_type", edge.kind)
            if edge.kind == "sequence" and any(
                self.nodes[k].kind not in CONTROL for k in (edge.source, edge.target)
            ):
                raise ProtocolError("non_control_sequence_endpoint")
        return self

    def adjacency(self, reverse=False):
        result = {k: [] for k, n in self.nodes.items() if n.kind in CONTROL}
        for e in self.edges:
            if e.kind == "sequence":
                a, b = (e.target, e.source) if reverse else (e.source, e.target)
                result[a].append(b)
        return {k: sorted(set(v)) for k, v in result.items()}

    def with_keys(self, mapping):
        if not isinstance(mapping, dict):
            raise ProtocolError("alignment_not_object")
        unknown = set(mapping) - set(self.nodes)
        if unknown:
            raise ProtocolError("alignment_unknown_node", str(sorted(unknown)))
        if any(self.nodes[k].key is not None and self.nodes[k].key != value for k, value in mapping.items()):
            raise ProtocolError("alignment_conflicts_with_existing_key")
        nodes = {k: Node(n.id, n.kind, n.label, n.actor, mapping.get(k, n.key))
                 for k, n in self.nodes.items()}
        return Graph(nodes, self.edges, list(self.warnings), self.origin).validate()


def _node(row, paged=False):
    if not isinstance(row, dict):
        raise ProtocolError("node_not_object")
    node_id = row.get("resourceId" if paged else "id")
    if node_id is None or str(node_id) == "":
        raise ProtocolError("missing_node_id")
    raw_kind = norm(row.get("type", row.get("kind", "")))
    if raw_kind not in KINDS:
        raise ProtocolError("unknown_node_type", raw_kind)
    kind = KINDS[raw_kind]
    raw_label = row.get("NodeText" if paged else "label", "")
    raw_actor = row.get("agent" if paged else "actor", "")
    if raw_label is not None and not isinstance(raw_label, str):
        raise ProtocolError("node_label_not_string")
    if raw_actor is not None and not isinstance(raw_actor, str):
        raise ProtocolError("node_actor_not_string")
    label = raw_label or ""
    if kind in {"start", "end"} and norm(label) in {kind, kind + "node"}:
        label = ""
    if kind in GATEWAYS and re.fullmatch(r"(?:xor|or|and)\d*", norm(label)):
        label = ""
    key = row.get("key")
    if key is not None and (not isinstance(key, str) or not key.strip()):
        raise ProtocolError("invalid_alignment_key")
    return Node(str(node_id), kind, label, raw_actor or "", key)


def _collect(rows, paged=False):
    if not isinstance(rows, list):
        raise ProtocolError("nodes_not_list")
    nodes, warnings = {}, []
    for row in rows:
        n = _node(row, paged)
        if n.id in nodes:
            if nodes[n.id] != n:
                raise ProtocolError("conflicting_duplicate_node", n.id)
            warnings.append("identical_duplicate_node_deduplicated")
        nodes[n.id] = n
    return nodes, warnings


def _edges(rows, kind="sequence", paged=False):
    edges = []
    if not isinstance(rows, list):
        raise ProtocolError("edges_not_list")
    for row in rows:
        if isinstance(row, dict):
            a = row.get("src" if paged else "source")
            b = row.get("tgt" if paged else "target")
            raw_condition = row.get("condition", "")
            if raw_condition is not None and not isinstance(raw_condition, str):
                raise ProtocolError("condition_not_string")
            condition = raw_condition or ""
            edge_kind = str(row.get("kind", kind)).lower()
        elif isinstance(row, (tuple, list)) and len(row) == 2:
            a, b = row
            condition, edge_kind = "", kind
        else:
            raise ProtocolError("invalid_edge_record", str(row)[:100])
        if a is None or b is None:
            raise ProtocolError("missing_edge_endpoint")
        edges.append(Edge(str(a), str(b), edge_kind, condition))
    return edges


def parse_graph(value, *, keys=None):
    """Accept canonical node/edge objects or original PAGED records."""
    if isinstance(value, Graph):
        graph = value.validate()
    elif not isinstance(value, dict):
        raise ProtocolError("graph_not_object")
    elif "step_nodes" in value:
        if any(not isinstance(value.get(k, []), list) for k in ("step_nodes", "data_nodes", "text_nodes")):
            raise ProtocolError("nodes_not_list")
        rows = value["step_nodes"] + value.get("data_nodes", []) + value.get("text_nodes", [])
        nodes, warnings = _collect(rows, True)
        edges = []
        for name, kind in (("SequenceFlow", "sequence"), ("Association", "association"),
                           ("MessageFlow", "message")):
            edges.extend(_edges(value.get(name, []), kind, True))
        graph = Graph(nodes, tuple(sorted(set(edges))), warnings, "paged").validate()
    elif "nodes" in value:
        nodes, warnings = _collect(value["nodes"])
        edges = _edges(value.get("edges", []))
        graph = Graph(nodes, tuple(sorted(set(edges))), warnings).validate()
    elif "actions" in value:
        graph = parse_legacy_prg(value)
    else:
        raise ProtocolError("unknown_graph_schema")
    return graph.with_keys(keys) if keys else graph


def decode_output(raw, *, allow_python_literal=False):
    if isinstance(raw, dict):
        return raw, []
    if not isinstance(raw, str) or len(raw) > 2_000_000:
        raise ProtocolError("invalid_output_size_or_type")
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = re.sub(r"^```(?:json|python)?\s*", "", raw, count=1)[:-3].strip()
    try:
        return json.loads(raw), []
    except (ValueError, RecursionError):
        if allow_python_literal:
            try:
                value = ast.literal_eval(raw)
                if isinstance(value, dict):
                    return value, ["non_json_python_literal"]
            except (ValueError, SyntaxError, RecursionError, MemoryError):
                pass
    raise ProtocolError("output_not_json_object")


def parse_output(raw, *, view, allow_python_literal=False, keys=None):
    if view not in {"prg", "org"}:
        raise ProtocolError("explicit_view_required")
    obj, warnings = decode_output(raw, allow_python_literal=allow_python_literal)
    if not isinstance(obj, dict) or view not in obj:
        raise ProtocolError("missing_output_view", view)
    graph = parse_org(obj[view]) if view == "org" else parse_graph(obj[view])
    graph.warnings.extend(warnings)
    return graph.with_keys(keys) if keys else graph


def _split_arrows(line):
    parts, start, depth, i = [], 0, 0, 0
    while i < len(line):
        char = line[i]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ProtocolError("unbalanced_parentheses")
        width = 2 if line[i:i+2] == "->" else (1 if char == "→" else 0)
        if width and depth == 0:
            parts.append(line[start:i].strip())
            i += width
            start = i
        else:
            i += 1
    if depth:
        raise ProtocolError("unbalanced_parentheses")
    parts.append(line[start:].strip())
    if any(not p for p in parts):
        raise ProtocolError("empty_arrow_endpoint")
    return parts


def _condition(text):
    if not text.startswith("("):
        return "", text
    depth = 0
    for i, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            target = text[i+1:].strip()
            if not target:
                raise ProtocolError("condition_without_target")
            return text[1:i].strip(), target
    raise ProtocolError("unbalanced_condition")


def parse_org(raw):
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 2_000_000:
        raise ProtocolError("invalid_org_text")
    # Some stored JSON contains a second escaped newline layer. Report the repair.
    warnings = []
    if "\n" not in raw and "\\n" in raw:
        raw = raw.replace("\\n", "\n")
        warnings.append("double_escaped_newline_decoded")
    nodes, edges, actor, scope = {}, [], "", 0

    def node(token):
        token = token.strip()
        low = norm(token)
        kind, label = "action", token
        match = re.fullmatch(r"(xor|or|and|exclusive|inclusive|parallel)(\d*)(?:\s*\((.*)\))?", token, flags=re.I)
        if match:
            kind, label = KINDS[match[1].lower()], match[3] or ""
            if not match[2]:
                warnings.append('unnumbered_gateway_single_symbol:' + token)
            # A question annotation is content, not a new node identity.
            # Conflicting annotations on one symbol are not silently discarded.
            token = kind.upper() + match[2]
            existing = nodes.get(f's{scope}:{token}')
            if existing:
                if label and existing.label and norm(label) != norm(existing.label):
                    raise ProtocolError('conflicting_gateway_annotation', token)
                label = existing.label or label
        elif low in {"start", "startnode", "end", "endnode"}:
            kind, label = ("start" if low.startswith("start") else "end"), ""
        elif (event := re.fullmatch(r"(Start(?:Node)?|End(?:Node)?)\s*\((.*)\)", token, flags=re.I)):
            # Explicit event syntax only. Keep the label verbatim (apart from
            # boundary whitespace); never infer an event from prose or gold.
            kind = "start" if event[1].casefold().startswith("start") else "end"
            label = event[2].strip()
        else:
            annotation = re.fullmatch(r"(DataObject|DataConstraint|ActionConstraint|TextAnnotation)\((.*)\)",
                                      token, flags=re.I)
            if annotation:
                kind = "data" if annotation[1].lower().startswith("data") else "constraint"
                label = annotation[2]
        local_id = f"s{scope}:{token}"
        candidate = Node(local_id, kind, label, actor if kind == "action" else "")
        if local_id in nodes and nodes[local_id] != candidate and kind not in GATEWAYS:
            raise ProtocolError("conflicting_org_node", local_id)
        nodes[local_id] = candidate
        return local_id

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header = re.fullmatch(r"For\s+(.+):", line, flags=re.I)
        if header:
            scope += 1
            actor = header[1].strip()
            continue
        if line.startswith("```"):
            continue
        parts = _split_arrows(line)
        if len(parts) == 1:
            if re.match(r"^(DataObject|DataConstraint|ActionConstraint|TextAnnotation)\(", line, re.I):
                node(line)
                warnings.append("standalone_annotation_not_attached")
                continue
            raise ProtocolError("unsupported_org_line", line[:100])
        first = node(parts[0])
        for part in parts[1:]:
            guard, token = _condition(part)
            second = node(token)
            edge_kind = "sequence" if all(nodes[k].kind in CONTROL for k in (first, second)) else "association"
            if guard and edge_kind != "sequence":
                raise ProtocolError("condition_on_association")
            edges.append(Edge(first, second, edge_kind, guard))
            first = second
    return Graph(nodes, tuple(sorted(set(edges))), warnings, "org").validate()


def parse_legacy_prg(value):
    """Only accept legacy PRG when it has not discarded essential identities/bindings."""
    gateways = value.get("gateways", [])
    if not isinstance(gateways, list) or any(not isinstance(g, str) for g in gateways):
        raise ProtocolError("invalid_legacy_gateways")
    conditions = value.get("conditions", [])
    if not isinstance(conditions, list) or any(not isinstance(c, str) for c in conditions):
        raise ProtocolError("invalid_legacy_conditions")
    if any(re.fullmatch(r"(?:xor|or|and)", norm(g)) for g in gateways):
        raise ProtocolError("gateway_identity_missing", "Legacy PRG collapses gateway IDs")
    labels = value.get("actions", [])
    if not isinstance(labels, list) or any(not isinstance(a, str) for a in labels):
        raise ProtocolError("invalid_legacy_actions")
    if len({norm(a) for a in labels}) != len(labels):
        raise ProtocolError("ambiguous_repeated_action")
    lines = []
    if not isinstance(value.get("edges", []), list):
        raise ProtocolError("edges_not_list")
    for edge in value.get("edges", []):
        if isinstance(edge, str):
            lines.append(edge)
        elif isinstance(edge, list) and len(edge) == 2 and all(isinstance(x, str) for x in edge):
            lines.append(f"{edge[0]} -> {edge[1]}")
        else:
            raise ProtocolError("invalid_legacy_edge")
    if not lines:
        if conditions:
            raise ProtocolError("unbound_conditions")
        if gateways:
            raise ProtocolError("unconnected_legacy_gateway")
        return Graph({a: Node(a, "action", a) for a in labels}, (), ["legacy_prg_no_actor_or_constraint_coverage"], "prg").validate()
    graph = parse_org("\n".join(lines))
    bound = {norm(e.condition) for e in graph.edges if e.condition}
    if any(norm(c) not in bound for c in conditions):
        raise ProtocolError("unbound_conditions", "Do not guess which edge a free condition belongs to")
    present = {norm(n.label) for n in graph.nodes.values() if n.kind == "action"}
    for a in labels:
        if norm(a) not in present:
            graph.nodes[f"isolated:{a}"] = Node(f"isolated:{a}", "action", a)
    for gateway in gateways:
        if not any(n.id.endswith(":" + gateway) for n in graph.nodes.values()):
            raise ProtocolError("unconnected_legacy_gateway", gateway)
    graph.origin = "prg"
    graph.warnings.append("legacy_prg_no_actor_or_constraint_coverage")
    return graph.validate()


def resolve_keys(graph, *, strict=False, aliases=None):
    """Transparent lexical/context alignment; not an LLM semantic matcher.

    CAPE requires explicit keys for EVERY node to avoid edit-induced identity drift.
    Static diagnostics permit unique exact labels and unique gateway neighborhoods.
    """
    aliases = {norm(k): norm(v) for k, v in (aliases or {}).items()}
    def label(n):
        return aliases.get(norm(n.label), norm(n.label))
    if strict and any(n.key is None for n in graph.nodes.values()):
        raise ProtocolError("explicit_alignment_required", "CAPE needs stable keys on all nodes")
    keys = {i: n.key for i, n in graph.nodes.items() if n.key is not None}
    for i, n in graph.nodes.items():
        if i not in keys and n.kind not in GATEWAYS and label(n):
            keys[i] = f"{n.kind}:{label(n)}"
    forward, reverse = graph.adjacency(), graph.adjacency(True)
    def frontier(start, adj):
        found, todo, visited = set(), list(adj.get(start, [])), {start}
        while todo:
            i = todo.pop()
            if i in visited:
                continue
            visited.add(i)
            if i in keys:
                found.add(keys[i])
            elif graph.nodes[i].kind in GATEWAYS or graph.nodes[i].kind in {"start", "end"}:
                todo.extend(adj.get(i, []))
        return tuple(sorted(found))
    events = {}
    for i, n in graph.nodes.items():
        if i not in keys and n.kind in {"start", "end"}:
            events[i] = f"{n.kind}:{frontier(i, forward if n.kind == 'start' else reverse)!r}"
    keys.update(events)
    # Use a fixed non-gateway snapshot, independent of node iteration order.
    inferred = {}
    for i, n in graph.nodes.items():
        if i not in keys and n.kind in GATEWAYS:
            role = (len(reverse.get(i, [])) > 1, len(forward.get(i, [])) > 1)
            inferred[i] = f"gateway:{role}:{frontier(i, reverse)!r}:{frontier(i, forward)!r}"
    keys.update(inferred)
    if len(keys) != len(graph.nodes):
        raise ProtocolError("unlabelled_node_needs_key")
    return disambiguate_keys(graph, keys, aliases=aliases)


def graph_diagnostics(graph):
    adj, rev = graph.adjacency(), graph.adjacency(True)
    starts = [i for i in adj if graph.nodes[i].kind == "start"]
    ends = [i for i in adj if graph.nodes[i].kind == "end"]
    def visit(initial, edges):
        seen, todo = set(), list(initial)
        while todo:
            node = todo.pop()
            if node not in seen:
                seen.add(node)
                todo.extend(edges.get(node, []))
        return seen
    reachable, completing = visit(starts, adj), visit(ends, rev)
    return {"control_nodes": len(adj), "starts": len(starts), "ends": len(ends),
            "unreachable_nodes": sorted(set(adj) - reachable),
            "no_path_to_end": sorted(set(adj) - completing),
            "non_end_dead_ends": sorted(i for i, out in adj.items() if not out and graph.nodes[i].kind != "end"),
            "warnings": sorted(set(graph.warnings))}


def stable_glbi_keys(graph, *, aliases=None):
    """Neighbor-independent identities; ambiguous roles need explicit keys.

    Unique structural roles are a correspondence assumption, not semantic proof.
    Prediction keys are never inferred from the reference graph.
    """
    aliases = {norm(k): norm(v) for k, v in (aliases or {}).items()}
    adj, rev = graph.adjacency(), graph.adjacency(True)
    def bucket(n):
        if n.kind in GATEWAYS:
            return ('gateway', len(rev.get(n.id, [])) > 1, len(adj.get(n.id, [])) > 1)
        return (n.kind, aliases.get(norm(n.label), norm(n.label)))
    groups = Counter(bucket(n) for n in graph.nodes.values())
    keys = {}
    for i, n in graph.nodes.items():
        b = bucket(n)
        if n.key is not None:
            keys[i] = n.key
        else:
            keys[i] = 'glbi-stable:' + repr(b)
    return disambiguate_keys(graph, keys, aliases=aliases)


def disambiguate_keys(graph, keys, *, aliases=None):
    """Resolve repeated labels/roles only when graph-local context distinguishes them.

    Bounded directed neighborhood refinement; no reference, ID order, or guessed
    synonyms. Structurally symmetric occurrences remain explicitly ambiguous.
    """
    counts = Counter(keys.values())
    pending = {i for i, k in keys.items() if counts[k] > 1}
    if not pending:
        return keys
    aliases = aliases or {}
    def digest(v):
        return hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    base = {i: (('gateway' if n.kind in GATEWAYS else n.kind),
                aliases.get(norm(n.label), norm(n.label)), norm(n.actor), n.key)
            for i, n in graph.nodes.items()}
    colors = {i: digest(v) for i, v in base.items()}
    incoming = {i: [] for i in graph.nodes}
    outgoing = {i: [] for i in graph.nodes}
    for edge in graph.edges:
        incoming[edge.target].append(edge)
        outgoing[edge.source].append(edge)
    result = dict(keys)
    # Include actor-only distinctions before exploring graph context.
    for depth in range(min(len(keys), 16) + 1):
        pairs = Counter((keys[i], colors[i]) for i in pending)
        resolved = {i for i in pending if pairs[(keys[i], colors[i])] == 1}
        for i in resolved:
            result[i] = keys[i] + f':context{depth}:' + colors[i]
        pending -= resolved
        if not pending:
            graph.warnings.append('duplicate_identity_resolved_by_local_context')
            return result
        colors = {i: digest((base[i],
                    sorted((e.kind, norm(e.condition), colors[e.source]) for e in incoming[i]),
                    sorted((e.kind, norm(e.condition), colors[e.target]) for e in outgoing[i])))
                  for i in keys}
    raise ProtocolError('ambiguous_alignment', 'Symmetric repeated identities require explicit mapping')


_parse_org_arrows = parse_org


def parse_org(raw):
    """Conservative syntax normalization; all text must be consumed."""
    if not isinstance(raw, str) or not raw.strip():
        return _parse_org_arrows(raw)
    from .text_adapter import normalize_org
    normalized, changes = normalize_org(raw)
    graph = _parse_org_arrows(normalized)
    graph.warnings.extend(changes)
    return graph
