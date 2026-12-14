"""Audited syntax compatibility for v1 independent generations; never use gold.

Only representation changes are allowed. Do not create nodes, edges, conditions,
or recover a missing view from another prediction. Raw completions remain intact.
"""
import copy
import json
import re
from .dvic_protocol import parse_view, check_graph, loads, canonical, sha, IDENTIFIER, KINDS

POLICY = "paged-independent-view-syntax/2.0"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def outer_text(raw, changes):
    text = raw.strip()
    if text.startswith("\ufeff"):
        text = text[1:].strip()
        changes.append({"operation": "remove_leading_bom"})
    lines = text.splitlines()
    if (len(lines) >= 3 and re.fullmatch(r"```(?:json|text|plaintext|org)?", lines[0], re.I)
            and lines[-1].strip() == "```"):
        text = "\n".join(lines[1:-1]).strip()
        changes.append({"operation": "remove_complete_outer_code_fence"})
    return text


def balanced_json(text, changes):
    """Fix container-closing punctuation only; never complete strings or fields."""
    stack, quoted, escaped = [], False, False
    for index, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack:
                require(bool(text[:index].strip()) and all(c in "}] \t\r\n" for c in text[index:]),
                        "non_punctuation_after_json")
                value = loads(text[:index])
                changes.append({"operation": "remove_extra_terminal_json_closers", "suffix": text[index:]})
                return value
            require((stack[-1], char) in {("{", "}"), ("[", "]")}, "mismatched_json_container")
            stack.pop()
    require(not quoted, "unterminated_json_string")
    suffix = "".join("}" if item == "{" else "]" for item in reversed(stack))
    value = loads(text + suffix)
    if suffix:
        changes.append({"operation": "close_terminal_json_containers", "suffix": suffix})
    return value


def normalize_graph(graph, changes):
    require(isinstance(graph, dict) and set(graph) == {"nodes", "edges"}, "unexpected_graph_fields")
    require(isinstance(graph["nodes"], list) and isinstance(graph["edges"], list), "graph_arrays_required")
    graph = copy.deepcopy(graph)
    nodes, seen = [], {}
    for index, node in enumerate(graph["nodes"]):
        require(isinstance(node, dict) and {"id", "kind", "label"} <= set(node)
                and set(node) <= {"id", "kind", "label", "actor"}, "unexpected_node_fields")
        require(all(isinstance(v, str) for v in node.values()), "node_fields_must_be_strings")
        require(node["id"].strip() and not any(c in node["id"] for c in "\r\n\t"), "invalid_local_identity")
        if "actor" not in node:
            node["actor"] = ""
            changes.append({"operation": "absent_optional_actor", "node_index": index})
        if node["kind"] == "waiting":
            node["kind"] = "action"
            changes.append({"operation": "waiting_is_action_per_prompt_rule3", "node_index": index})
        if node["id"] in seen:
            require(node == seen[node["id"]], "conflicting_duplicate_local_id:" + node["id"])
            changes.append({"operation": "identical_node_declaration", "node_index": index, "id": node["id"]})
            continue
        seen[node["id"]] = node
        nodes.append(node)
    edges, signatures = [], set()
    for index, edge in enumerate(graph["edges"]):
        require(isinstance(edge, dict) and set(edge) == {"source", "target", "kind", "condition"},
                "unexpected_edge_fields")
        require(all(isinstance(v, str) for v in edge.values()), "edge_fields_must_be_strings")
        require(edge["source"] in seen and edge["target"] in seen,
                "undeclared_endpoint:" + edge["source"] + "->" + edge["target"])
        signature = canonical(edge)
        if signature in signatures:
            changes.append({"operation": "identical_edge_set_semantics", "edge_index": index, "edge": dict(edge)})
            continue
        signatures.add(signature)
        edges.append(edge)
    mapping = {node["id"]: "n" + str(i + 1) for i, node in enumerate(nodes)}
    if any(not IDENTIFIER.fullmatch(node["id"]) for node in nodes):
        changes.append({"operation": "bijective_local_id_encoding", "mapping": mapping})
        for node in nodes:
            node["id"] = mapping[node["id"]]
        for edge in edges:
            edge["source"], edge["target"] = mapping[edge["source"]], mapping[edge["target"]]
    return check_graph({"nodes": nodes, "edges": edges})


def quoted_or_literal(text):
    text = text.strip()
    if text.startswith('"'):
        value = loads(text)
        require(isinstance(value, str), "string_required")
        return value, False
    require(text and not any(c in text for c in '\r\n|"'), "ambiguous_unquoted_string")
    return text, True


def split_actor(body):
    quoted, escaped, positions = False, False, []
    for i, char in enumerate(body):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "|":
            positions.append(i)
    require(not quoted and len(positions) == 1, "ambiguous_actor_separator")
    i = positions[0]
    label, literal_label = quoted_or_literal(body[:i])
    actor, literal_actor = quoted_or_literal(body[i + 1:])
    return label, actor, literal_label or literal_actor


def org_node(line):
    candidates = []
    body = line[5:]
    for match in re.finditer(r"\s+(action|start|end|xor|or|and|waiting)\s+", body):
        node_id = body[:match.start()].strip()
        try:
            label, actor, literal = split_actor(body[match.end():])
        except ValueError:
            continue
        if node_id:
            candidates.append((dict(id=node_id, kind=match[1], label=label, actor=actor), literal))
    require(len(candidates) == 1, "ambiguous_or_invalid_node_line:" + line[:120])
    return candidates[0]


def prefix_guard(body):
    if not body.startswith("("):
        return None, body
    depth, quoted, escaped = 0, False, False
    for i, char in enumerate(body):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                guard = body[1:i].strip()
                require(guard and body[i + 1:].strip(), "empty_inline_guard_or_target")
                return guard, body[i + 1:].strip()
    raise ValueError("unclosed_inline_guard")


def org_edge(line, node_ids):
    body = line[5:].strip()
    candidates = []
    for source in node_ids:
        if not body.startswith(source):
            continue
        tail = body[len(source):].lstrip()
        if not tail.startswith("->"):
            continue
        rest = tail[2:].strip()
        try:
            guard, rest = prefix_guard(rest)
        except ValueError:
            continue
        for target in node_ids:
            if not rest.startswith(target):
                continue
            suffix = rest[len(target):]
            if suffix and not suffix[0].isspace():
                continue
            suffix = suffix.strip()
            try:
                condition = loads(suffix) if suffix else ""
                require(isinstance(condition, str), "condition_not_string")
                require(guard is None or not condition or condition == guard, "conflicting_guard_locations")
            except ValueError:
                continue
            candidates.append((dict(source=source, target=target, kind="sequence", condition=guard or condition),
                               guard is not None, not suffix))
    require(len(candidates) == 1, "undeclared_or_ambiguous_edge:" + line[:180])
    return candidates[0]


def parse_org_compatible(text, changes):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    require(lines, "empty_org")
    if lines[0] == "ORG/1":
        lines = lines[1:]
    else:
        changes.append({"operation": "absent_org_header"})
    if lines and lines[-1] == "END_ORG":
        lines = lines[:-1]
    else:
        changes.append({"operation": "absent_org_terminator_at_eos"})
    require(lines, "empty_org_body")
    nodes, edge_lines, saw_edge = [], [], False
    for index, line in enumerate(lines):
        if line.startswith("NODE "):
            node, literal = org_node(line)
            nodes.append(node)
            if literal:
                changes.append({"operation": "literal_org_string", "line": index + 1})
            if saw_edge:
                changes.append({"operation": "node_declaration_after_edge", "line": index + 1})
        elif line.startswith("EDGE "):
            saw_edge = True
            edge_lines.append((index, line))
        else:
            raise ValueError("unconsumed_org_line:" + line[:120])
    edges, node_ids = [], {n["id"] for n in nodes}
    for index, line in edge_lines:
        edge, inline, absent = org_edge(line, node_ids)
        edges.append(edge)
        if inline:
            changes.append({"operation": "explicit_inline_guard_to_condition", "line": index + 1})
        if absent:
            changes.append({"operation": "absent_edge_condition_is_empty", "line": index + 1})
    return normalize_graph({"nodes": nodes, "edges": edges}, changes)


def interpret(raw, view, *, finish_reason, hit_output_limit):
    result = {"policy": POLICY, "status": "unparsed", "ready_for_alignment": False,
              "raw_completion_sha256": sha(raw), "changes": []}
    if hit_output_limit or finish_reason != "eos":
        return dict(result, status="truncated_or_incomplete", error="complete_eos_output_required")
    try:
        graph = parse_view(raw, view)
        status = "strict"
    except (ValueError, TypeError) as strict_error:
        result["strict_error"] = str(strict_error)
        try:
            require(isinstance(raw, str) and 0 < len(raw.encode("utf-8")) <= 2_000_000, "invalid_output_size")
            text = outer_text(raw, result["changes"])
            if view == "prg":
                obj = balanced_json(text, result["changes"])
                require(isinstance(obj, dict) and set(obj) == {"prg"}, "exactly_one_requested_view_required")
                graph = normalize_graph(obj["prg"], result["changes"])
            else:
                require(view == "org", "unknown_view")
                graph = parse_org_compatible(text, result["changes"])
            status = "compatible"
        except (ValueError, TypeError, RecursionError) as error:
            result["error"] = str(error)
            result["changes_are_unaccepted_candidates"] = True
            return result
    return dict(result, status=status, ready_for_alignment=True, graph=graph,
                graph_sha256=sha(canonical(graph)), interpretation_is_not_a_semantic_score=True)
