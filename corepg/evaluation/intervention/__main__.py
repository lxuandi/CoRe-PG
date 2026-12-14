"""Prepare an alignment request or score four independently generated responses."""
import argparse
import json
from pathlib import Path

from corepg.files import read, save
from . import alignment_protocol as review
from .format_interface import interpret
from .jobs import jobs_for
from .partial_score import FOUR, align, atomize, score_pair, verify_receipts
from .syntax_v3 import interpret as previous_parser


def parse_records(records):
    parsed = {}
    for slot in FOUR:
        raw, receipt = records[slot]["raw"], records[slot]["receipt"]
        info = dict(finish_reason=receipt["finish_reason"],
                    hit_output_limit=receipt["hit_output_limit"])
        old = previous_parser(raw, receipt["view"], **info)
        parsed[slot] = interpret(raw, receipt["view"], previous=old, **info)
    return parsed


def make_task(pair, parsed):
    graphs, aliases = {}, {}
    for slot in FOUR:
        graph = parsed[slot]["graph"]
        if not graph["nodes"]:
            continue
        alias = next((k for k, v in graphs.items() if v["graph"] == graph), None)
        if alias is None:
            alias = f"G{len(graphs)+1:03d}"
            graphs[alias] = {"graph": graph, "versions": []}
        version = slot.split("_")[0]
        if version not in graphs[alias]["versions"]:
            graphs[alias]["versions"].append(version)
        aliases[slot] = alias
    return review.make_payload(pair, graphs), graphs, aliases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("request", "score"))
    p.add_argument("--pair", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--response", help="Alignment reply in JSON")
    p.add_argument("--local-estimate", action="store_true",
                   help="Use literal matching only and retain the local_estimate status")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    pair, records = read(args.pair), read(args.records)
    identity = records[FOUR[0]]["receipt"]["model_identity"]
    provenance = verify_receipts(records, jobs_for(pair), pair["sample_id"], identity["model_id"])
    parsed = parse_records(records)
    payload, graphs, aliases = make_task(pair, parsed)
    if args.action == "request":
        save(args.output, [{"role": "system", "content": review.INSTRUCTION},
                           {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
        return
    if bool(args.response) == args.local_estimate:
        p.error("Choose exactly one of --response and --local-estimate")
    bank = []
    if args.response:
        value, _ = review.parse_answer(Path(args.response).read_text(encoding="utf-8-sig"))
        answers = review.validate(value, payload)
        bank = [dict(x, graph_id=k, status=answers[k]["status"], answer=answers[k])
                for k, x in graphs.items()]
    slots = {}
    for slot, item in parsed.items():
        version = slot.split("_")[0]
        mapping = align(item["graph"], version, pair, bank, aliases.get(slot))
        facts = atomize(item, mapping)
        if item["untyped_task_nodes"]:
            facts["semantic_complete"] = False
        slots[slot] = facts
    metrics, details = score_pair(pair, slots)
    save(args.output, {"sample_id": pair["sample_id"], "model": identity["model_id"], "metrics": metrics,
                      "details": details, "slots": slots, "receipts": provenance})


if __name__ == "__main__":
    main()
