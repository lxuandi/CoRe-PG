"""Deterministic set scoring, atoms and maximum one-to-one matching."""

from __future__ import annotations

from .graph import GATEWAYS, ProtocolError, norm, resolve_keys


CAPE_FAMILIES = ("Action", "Flow", "Gateway", "Condition", "Boundary")
FAMILIES = set(CAPE_FAMILIES) | {"Actor", "Constraint", "Message"}
FAMILY = {"Action": "Action", "ActorOf": "Actor", "Gateway": "Gateway",
          "Flow": "Flow", "BranchConditionOf": "Condition", "Boundary": "Boundary",
          "Event": "Boundary", "Data": "Constraint", "TextConstraint": "Constraint",
          "DataConstraintOn": "Constraint", "ActionConstraintOn": "Constraint",
          "Association": "Constraint", "Actor": "Actor", "MessageFlow": "Message"}


def atoms(graph, *, strict=False, aliases=None, families=None):
    keys = resolve_keys(graph, strict=strict, aliases=aliases)
    aliases = {norm(k): norm(v) for k, v in (aliases or {}).items()}
    def text(value):
        return aliases.get(norm(value), norm(value))
    result = set()
    for node in graph.nodes.values():
        k, label = keys[node.id], text(node.label)
        if node.kind == "action":
            result.add(("Action", k, label))
            if node.actor.strip():
                result.add(("ActorOf", text(node.actor), k))
        elif node.kind in GATEWAYS:
            result.add(("Gateway", k, node.kind, label))
        elif node.kind in {"start", "end"}:
            result.add(("Event", k, node.kind, label))
        else:
            predicate = {"data": "Data", "constraint": "TextConstraint", "actor": "Actor"}[node.kind]
            result.add((predicate, k, label))
    for edge in graph.edges:
        a, b = graph.nodes[edge.source], graph.nodes[edge.target]
        ka, kb = keys[a.id], keys[b.id]
        if edge.kind == "sequence":
            predicate = "Boundary" if a.kind in {"start", "end"} or b.kind in {"start", "end"} else "Flow"
            result.add((predicate, ka, kb))
            if edge.condition.strip():
                result.add(("BranchConditionOf", text(edge.condition), ka, kb))
        elif edge.kind == "message":
            result.add(("MessageFlow", ka, kb))
        else:
            if a.kind in {"data", "constraint"} and b.kind == "action":
                predicate = "DataConstraintOn" if a.kind == "data" else "ActionConstraintOn"
                result.add((predicate, text(a.label), kb, "into_action"))
            elif b.kind in {"data", "constraint"} and a.kind == "action":
                predicate = "DataConstraintOn" if b.kind == "data" else "ActionConstraintOn"
                result.add((predicate, text(b.label), ka, "out_of_action"))
            elif a.kind == "actor" and b.kind == "action":
                result.add(("ActorOf", text(a.label), kb))
            else:
                result.add(("Association", ka, kb))
    if families is not None:
        if not set(families) <= FAMILIES or not families:
            raise ProtocolError("invalid_atom_families")
        result = {f for f in result if FAMILY[f[0]] in families}
    return result


def signed_edits(before, after):
    return {("+",) + f for f in after - before} | {("-",) + f for f in before - after}


def set_f1(predicted, reference):
    p, g = set(predicted), set(reference)
    tp = len(p & g)
    if not p and not g:
        return {"status": "not_applicable", "score": None, "precision": None, "recall": None,
                "matched": 0, "predicted": 0, "reference": 0}
    return {"status": "ok", "score": 2 * tp / (len(p) + len(g)),
            "precision": tp / len(p) if p else 0.0,
            "recall": tp / len(g) if g else 0.0,
            "matched": tp, "predicted": len(p), "reference": len(g)}


def component_f1(a, b):
    """Absent components on BOTH matched bundles are neutral, unlike absent datasets."""
    value = set_f1(a, b)["score"]
    return 1.0 if value is None else value


def harmonic(values):
    if any(v is None for v in values):
        return None
    if any(v <= 0 for v in values):
        return 0.0
    return len(values) / sum(1 / v for v in values)


def assignment(weights):
    """Maximum weight bipartite assignment, O(n^3); pad with zero-score dummies."""
    rows = len(weights)
    cols = len(weights[0]) if rows else 0
    if not rows or not cols:
        return []
    n = max(rows, cols)
    costs = [[-(weights[i][j] if i < rows and j < cols else 0.0)
              for j in range(n)] for i in range(n)]
    u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [float("inf")] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], float("inf"), 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = costs[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(p[j] - 1, j - 1, weights[p[j] - 1][j - 1]) for j in range(1, n + 1)
            if 0 < p[j] <= rows and j <= cols and weights[p[j] - 1][j - 1] > 0]
