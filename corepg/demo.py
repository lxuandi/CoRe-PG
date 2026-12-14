"""A synthetic example with supplied annotations. This is not a benchmark run."""
import json
from pathlib import Path

from corepg.files import read
from corepg.evaluation.graph.core import atoms, CAPE_FAMILIES
from corepg.evaluation.graph.graph import parse_graph
from corepg.evaluation.intervention.partial_score import score_pair
from corepg.evaluation.static.epf import score_epf
from corepg.evaluation.static.logic import canonical, score_glbi

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def synthetic_slots(pair, missed_confirmation=False):
    """Use reference keys only to construct a known-answer toy fixture."""
    slots = {}
    for version in ("before", "after"):
        for view in ("prg", "org"):
            key = version
            if missed_confirmation and version == "after" and view == "prg":
                key = "before"
            graph = parse_graph(pair["reference_" + key])
            slots[f"{version}_{view}"] = dict(
                facts=sorted(atoms(graph, strict=True, families=CAPE_FAMILIES)),
                error_units=0, truncated=False, semantic_complete=True,
            )
    return slots


def example():
    pair = read(EXAMPLES / "change.json")
    evidence = read(EXAMPLES / "evidence.json")
    epf = score_epf(evidence["predicted_facts"], evidence["target_facts"], evidence["audit"])
    graph = canonical(pair["reference_before"])

    def identity(item):
        return dict(prediction_id=item["id"], reference_id=item["id"], decision="matched")

    alignment = {
        "nodes": [identity(n) for n in graph["nodes"]],
        "guards": [identity(e) for e in graph["edges"] if e["condition"]],
    }
    glbi = score_glbi(graph, graph, alignment)
    both, _ = score_pair(pair, synthetic_slots(pair))
    missed, _ = score_pair(pair, synthetic_slots(pair, missed_confirmation=True))
    return {"fixture": "Synthetic, manually aligned. No model was invoked.",
            "static": {"EPF1": epf, "GLBI": glbi},
            "both_views_add_confirmation": both,
            "prg_omits_confirmation": missed}


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
