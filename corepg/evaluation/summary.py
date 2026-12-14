"""Summarize per-example reports for one model, with metric-specific denominators."""
import argparse
from collections import Counter
from statistics import fmean

from corepg.files import read, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    values, counts, seen, models = {}, {}, set(), set()
    for filename in args.reports:
        row = read(filename)
        if "metrics" in row:
            tag = ("change", str(row["sample_id"]))
            metrics = row["metrics"]
            models.add(row["model"])
        else:
            tag = ("static", str(row["id"]))
            models.add(row["model"])
            metrics = {"EPF1": {**row["EPF1"], "score": row["restatement"]["reported"]},
                       "EPF1_raw": row["EPF1"], "GLBI": row["GLBI"]}
        if tag in seen:
            p.error(f"Repeated record: {tag}")
        seen.add(tag)
        for metric, result in metrics.items():
            counts.setdefault(metric, Counter())[result["status"]] += 1
            scores = values.setdefault(metric, [])
            if result["score"] is not None:
                scores.append(result["score"])
    if len(models) != 1:
        p.error("Provide the reports of a single model per invocation")
    save(args.output, {"model": next(iter(models)), "summary": {
        key: {"mean": fmean(scores) if scores else None,
              "valid": len(scores), "status_counts": dict(counts[key])}
        for key, scores in values.items()}})


if __name__ == "__main__":
    main()
