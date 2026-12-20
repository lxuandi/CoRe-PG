"""Offline consistency checks for the CoRe-PG evaluation data. Python 3.10+."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from corepg.evaluation.graph.core import CAPE_FAMILIES, atoms
from corepg.evaluation.graph.graph import parse_graph

FULL = "CoRe-PG (FULL)"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_rows(name):
    with (BASE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_files():
    seen = set()
    for line in (BASE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (BASE / name).resolve()
        require(BASE in path.parents and name not in seen, "Invalid manifest path")
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, f"Check file {name}")
        seen.add(name)
    require(len(seen) == 15, "Incomplete file list")


def read_json(path):
    return json.loads((BASE / path).read_text(encoding="utf-8"))


def check_inputs():
    static = read_json("static/static100.json")
    pairs = read_json("changes/pairs100.json")
    ids = [r["id"] for r in static]
    pids = [r["sample_id"] for r in pairs]
    shared = set(ids) & set(pids)
    require(len(ids) == len(set(ids)) == len(pids) == len(set(pids)) == 100,
            "Invalid cohort size or duplicate ID")
    require(len(shared) == 18, "Unexpected overlap")
    require(Counter(p["category"] for p in pairs) ==
            dict.fromkeys(("action", "condition", "flow", "boundary", "structure"), 20),
            "Unexpected category counts")
    si, pi = load_rows("static/index.csv"), load_rows("changes/index.csv")
    require(ids == [r["sample_id"] for r in si] and
            pids == [r["sample_id"] for r in pi], "Index order differs")
    for row, info in zip(static, si):
        parse_graph(row["reference_graph"]).validate()
        require(row["source"] and info["also_in_change_set"] == str(int(row["id"] in shared)),
                row["id"])
    sources = {r["id"]: r["source"] for r in static}
    for row, info in zip(pairs, pi):
        sid = row["sample_id"]
        require(row["source_before"] != row["source_after"], sid)
        require(sid not in shared or sources[sid] == row["source_before"], sid)
        require(info["also_in_static_set"] == str(int(sid in shared)), sid)
        require(all(row[k] == info[k] for k in ("category", "subtype")), sid)
        before, after = [atoms(parse_graph(row["reference_" + version]),
                               strict=True, families=CAPE_FAMILIES)
                         for version in ("before", "after")]
        require(before != after and before & after, sid)
        for key, col, expected in (
            ("expected_added_atoms", "added_atoms", after - before),
            ("expected_removed_atoms", "removed_atoms", before - after),
            ("invariant_atoms", "invariant_atoms", before & after),
        ):
            require(len(row[key]) == len(expected) == int(info[col]) and
                    set(map(tuple, row[key])) == expected, f"{sid} {key}")
    print("100 static cases, 100 change pairs, 18 shared IDs. All reference edits verified.")
    return static, pairs


def check_results():
    tables = {n: load_rows(f"results/Table_{n}.csv") for n in range(3, 7)}
    require([len(tables[n]) for n in range(3, 7)] == [11, 14, 14, 8], "Table length")
    require(tables[3][-1] == tables[4][-1], "FULL scores differ")
    require([r["Model"] for r in tables[4]] == [r["Model"] for r in tables[5]], "Model order")
    reference = {r["Model"]: r for r in tables[4]}
    changes = load_rows("results/Figure_3_values.csv")
    require(len(changes) == 11 and len(reference) == 14, "Figure or model count")
    for r in changes:
        for k, v in r.items():
            if k != "Model":
                require(Decimal(v) == Decimal(reference[r["Model"]][k]) -
                        Decimal(reference[FULL][k]), f"Figure 3 {k}")
    require(load_rows("results/Figure_4_values.csv") == tables[5], "Figure 4")
    rows = load_rows("results/ratings_1154.csv")
    require(len(rows) == len({r["id"] for r in rows}) == 1154, "Rating IDs")
    valid = [r for r in rows if r["status"] == "ok"]
    missing = [r for r in rows if r["status"] == "missing_generated_org"]
    require(len(valid) == 1138 and len(missing) == 16, "Rating counts")
    final = tables[6][-1]
    require(final["Model"] == FULL, "Table 6 model")
    means = []
    for key in list(final)[1:]:
        require(all(r[key] == "" for r in missing), f"Missing rating {key}")
        scores = [int(r[key]) for r in valid]
        require(all(1 <= s <= 5 for s in scores), f"Rating out of range {key}")
        mean = f"{Decimal(sum(scores)) / len(scores):.3f}"
        require(mean == final[key], f"Table 6 {key}")
        means.append(mean)
    print("Both figure inputs verified. Table 6 means from 1,138 valid ratings: " +
          ", ".join(means) + ".")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-examples", type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    check_files()
    static, pairs = check_inputs()
    check_results()
    if args.export_examples:
        args.export_examples.mkdir(parents=True, exist_ok=False)
        for filename, record in (("static.json", static[0]), ("change.json", pairs[0])):
            (args.export_examples / filename).write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Examples written to {args.export_examples}")


if __name__ == "__main__":
    main()
