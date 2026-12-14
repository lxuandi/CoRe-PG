"""Static evaluation with shared targets and a file-based semantic reviewer."""
import argparse
from pathlib import Path

from corepg.files import read, save
from .common import require
from .frozen_protocol import messages, parse_and_validate
from .logic import canonical
from .restatement import report_score
from .scoring import score_one
from .workflow import EMPTY, prediction_payloads, score_predictions, target_payload


def reply(file, payload):
    if not file:
        raise ValueError("A review reply is required for this stage")
    raw = Path(file).read_text(encoding="utf-8-sig")
    return parse_and_validate(raw, payload)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("target", "review", "score"))
    p.add_argument("--sample", required=True, help="Source and reference graph")
    p.add_argument("--target", help="Reply to target request")
    p.add_argument("--candidate", help="Dual-field inference output")
    p.add_argument("--response", help="Reply to review request")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    row = read(args.sample)
    sample = dict(id=str(row["id"]), source=row["source"],
                  reference_graph=canonical(row["reference_graph"]))
    task = target_payload(sample, {})
    if args.action == "target":
        save(args.output, messages(task))
        return
    if not (args.candidate and args.target):
        p.error("--candidate and --target are required")
    target = reply(args.target, task)["target"]
    candidate = read(args.candidate)
    require(str(candidate["id"]) == sample["id"] and candidate["source"] == sample["source"],
            "Candidate and sample are different")
    raw = candidate["raw_prediction"]
    name = candidate["model"]
    models = {name: name}
    graph = None
    if raw.strip():
        try:
            graph = canonical(raw)
        except (KeyError, TypeError, ValueError, IndexError):
            # The semantic judge may return a graph grounded in literal output spans.
            pass
    item = {"raw_prediction": raw, "candidate_graph": graph}
    sample["predictions"] = {name: item}
    batches = prediction_payloads(sample, target, models)
    if not batches:
        if args.action == "review":
            p.error("Empty prediction. Run score directly without --response.")
        sample["predictions"] = {"A": item}
        result = score_one(sample, "A", EMPTY, target, None, name, name)
    else:
        _, payload, mapping = batches[0]
        if args.action == "review":
            save(args.output, messages(payload))
            return
        result, = score_predictions(sample, payload, mapping, reply(args.response, payload), models)
    result["restatement"] = report_score(sample["source"], raw, result["EPF1"]["score"])
    save(args.output, result)


if __name__ == "__main__":
    main()
