"""Adapter for an external SCUNLP/PAGED checkout. Use one model at a time."""
import argparse
import sys
from pathlib import Path

from corepg.files import read, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paged-root", type=Path, required=True)
    p.add_argument("--input", required=True, help="PAGED model_outputs JSON")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.paged_root.resolve()))
    from evaluation.eva_utils.eva_graph2triple import eva_trans2triples
    from evaluation.metric.lexical_based import LexicalBased

    metric = LexicalBased()
    metric.clear()
    individual = []
    for sample in read(args.input)["model_outputs"]:
        triples, _ = eva_trans2triples(sample)
        result = metric.update(sample["model_output"], triples)
        individual.append({"file_index": sample.get("file_index"), "result": result})
    keys = ("node_details", "edge_details", "node_totals", "edge_totals", "node_metrics", "other")
    save(args.output, {"examples": individual,
                       "summary": dict(zip(keys, metric.get_detailed_results()))})


if __name__ == "__main__":
    main()
