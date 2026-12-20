# CoRe-PG evaluation data

**CoRe-PG: Business Process Generation from Natural Language Using Multi-Granularity Complementary Rewards**

This directory contains the two diagnostic sets, reference annotations, the reported results for Tables 3–6 and Figures 3–4, and the individual CoRe-PG ratings used in Table 6. Read [Sources and reuse](SOURCES.md) before reusing the benchmark material. See the [evaluation guide](../docs/evaluation.md) for the model and reviewer interfaces.

## Files

| File | Contents |
| --- | --- |
| [static/static100.json](static/static100.json) | 100 requirements and their original PAGED reference graphs for EPF1 and GLBI |
| [static/index.csv](static/index.csv) | Source IDs and membership in the change set |
| [changes/pairs100.json](changes/pairs100.json) | 100 before/after requirement pairs with reference graphs and expected edits for SPEF, CIP and DVIC |
| [changes/index.csv](changes/index.csv) | Change types, subtypes, fact counts and membership in the static set |
| [results/Table_3.csv](results/Table_3.csv) | Benchmark results on ten PAGED metrics |
| [results/Table_4.csv](results/Table_4.csv) | Ten conventional metrics for 14 configurations |
| [results/Table_5.csv](results/Table_5.csv) | Five diagnostic metrics for the same 14 configurations |
| [results/Table_6.csv](results/Table_6.csv) | Five-dimensional quality comparison |
| [results/ratings_1154.csv](results/ratings_1154.csv) | CoRe-PG (FULL) automatic rating records, including unscored cases |
| [results/Figure_3_values.csv](results/Figure_3_values.csv) | Each displayed configuration minus FULL in Table 4 |
| [results/Figure_4_values.csv](results/Figure_4_values.csv) | Original Table 5 scores, before per-column color scaling |

## Reading the records

Both JSON files are UTF-8 arrays. The CSV files use UTF-8, commas and a header row. Read all IDs as strings. The fields `id` and `sample_id` correspond to PAGED's `file_index`. The sets have 18 IDs in common and 182 distinct source IDs overall. Use the set name and ID together as the record key. In the indexes, 1 means present in the other set and 0 means absent.

**Static set.** Each record has `id`, `source` and `reference_graph`. The graph keeps the original PAGED fields, including step, data and text nodes and the sequence, message and association edges. The study selected 60 examples at random and added 40 for control structure coverage. The index identifies the complete set without assigning a sampling stratum to individual records.

**Requirement changes.** Each of the five categories contains 20 pairs. The codes are `action` (activity addition or deletion), `flow` (order), `condition` (condition), `boundary` (start or end) and `structure` (control structure). These examples were selected for diagnosis. They do not estimate how often each change occurs in practice.

- `source_before` and `source_after` contain the original and edited requirements. `reference_before` and `reference_after` are aligned graphs prepared for the paired evaluation. A node's local `id` identifies edge endpoints. Its `key` identifies an occurrence across versions.
- `expected_added_atoms`, `expected_removed_atoms` and `invariant_atoms` are the after-only, before-only and shared facts. Each fact is an array beginning with a predicate. The five fact families are Action, Flow, Gateway, Condition and Boundary. The latter two include `BranchConditionOf` and `Event` as defined in the [fact extractor](../corepg/evaluation/graph/core.py).
- `category` and `subtype` describe the intended change. `changed_families` describes the affected fact families. One edit can affect multiple facts.
- The paired references were constructed and reviewed with AI assistance, then checked for structural consistency. They have not undergone independent expert review. They are operational references for this evaluation.

**Results.** `NA` in Table 3 means an unreported value. Zero is a valid score. Table 5 contains aggregate scores, with the EPF1 convention described in Appendix A.2 of the paper. The diagnostic means use the valid cases for each metric. GLBI is inapplicable when no control region applies.

The Table 6 ratings were obtained with GPT-4o under the LIEC evaluation protocol. Each row records the ID, scoring status, ORG input status, generation truncation flag and five scores on a 1–5 scale. For `status=ok`, use all five scores even when an ORG was recovered from a truncated output. The 16 `missing_generated_org` rows have empty scores. Average the other 1,138 rows to obtain 4.028, 3.887, 3.976, 4.371 and 4.056 in column order. These are evaluation ratings, separate from labels for training the ORG reward model.

## Check the files and use a sample

From the repository root with Python 3.10 or later, run

```bash
python evaluation_data/verify.py
```

The check uses the standard library and the repository's graph functions. It checks file integrity, IDs, reference edits, aggregate consistency, figure inputs and the Table 6 means. It makes no network requests. To export one example from each set for the single-record commands in the evaluation guide, run

```bash
python evaluation_data/verify.py --export-examples runs/evaluation-examples
```

Use a new directory. The command writes `static.json` and `change.json` corresponding to the first entry of each array. Supply these paths to the evaluation commands in place of the synthetic examples. Only the requirement text should be used as input to the generator.

This release supports checking the displayed results and working with the evaluation inputs. Recomputing every result from model outputs would also require the original checkpoints, generations, semantic judgments and per-configuration scoring records. Those artifacts, the full training corpora and private review logs are outside this release.
