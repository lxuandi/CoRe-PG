"""File-based adapter for the upstream LIEC-FT quality rubric."""
import argparse
import ast
import json
from pathlib import Path

from corepg.files import read, save
from .liec_input import prepare_scoring_input
from .static.common import require
from corepg.training.org_contract import DIMENSIONS


def load_rubric(checkout):
    source = checkout / "process_llm" / "prompt.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "score_prompt")
    return ast.literal_eval(fn.body[0].value)


def parse_scores(text):
    """Extract one unambiguous score object; never infer or change a score."""
    require(isinstance(text, str), 'Judge score content must be text')
    text = text.strip()
    def unique_pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, 'Duplicate score key')
            result[k] = v
        return result
    decoder = json.JSONDecoder(object_pairs_hook=unique_pairs)
    objects = []
    cursor = 0
    while cursor < len(text):
        starts = [pos for token in ('{', '[') if (pos := text.find(token, cursor)) >= 0]
        if not starts:
            break
        start = min(starts)
        # Decode the outer container once. Never search within a malformed or
        # nested container for a score-looking fragment, or choose between sets.
        obj, cursor = decoder.raw_decode(text, start)
        require(isinstance(obj, dict), 'Expected a top-level LIEC score object')
        objects.append(obj)
    require(len(objects) == 1, 'Expected one unambiguous LIEC score object')
    aliases = {'Start/End Clarity': 'Start/End', 'StartEndClarity': 'Start/End'}
    obj = {}
    for key, value in objects[0].items():
        canonical = aliases.get(key, key)
        require(canonical not in obj, 'Duplicate or colliding score key')
        obj[canonical] = value
    require(set(obj) == set(DIMENSIONS), 'Expected exactly five LIEC dimension keys')
    for key in DIMENSIONS:
        require(type(obj[key]) is int and 1 <= obj[key] <= 5, 'Each LIEC score must be an integer in [1,5]')
    return obj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("request", "parse"))
    p.add_argument("--liec-root", type=Path)
    p.add_argument("--reference", help="UTF-8 file containing the PAGED reference in LIEC text format")
    p.add_argument("--candidate", help="CoRe-PG dual-field inference JSON")
    p.add_argument("--response", help="Reviewer response file")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.action == "parse":
        if not args.response:
            p.error("--response is required")
        save(args.output, parse_scores(Path(args.response).read_text(encoding="utf-8-sig")))
        return
    if not all((args.liec_root, args.reference, args.candidate)):
        p.error("--liec-root, --reference and --candidate are required")
    row = read(args.candidate)
    extraction = prepare_scoring_input({**row, "model_output": row["raw_prediction"]})
    if not extraction["text"].strip():
        p.error("No scorable ORG. Record a missing observation.")
    reference = Path(args.reference).read_text(encoding="utf-8-sig")
    text = load_rubric(args.liec_root).rstrip() + "\n\n" + (
        f"correct reference sample: {reference}\ngenerated sample: {extraction['text']}"
    )
    save(args.output, [{"role": "user", "content": text}])


if __name__ == "__main__":
    main()
