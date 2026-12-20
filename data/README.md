# Data formats

The [study evaluation data](../evaluation_data/README.md) and [synthetic examples](../examples/README.md) are stored separately. Place local inputs in this directory, which Git ignores apart from this guide.

## Generator inputs

Prepare `train_prg_org.jsonl` and `dev_prg_org.jsonl` with one JSON object per line. Keep the original split boundaries and row order. An indented example of one record is in [dual_record.json](../examples/dual_record.json).

| Field | Meaning |
| --- | --- |
| `input` | Requirement text |
| `target.prg.actions` | List of activity labels |
| `target.prg.edges` | List of ordered source and destination label pairs |
| `target.prg.conditions` | List of condition texts |
| `target.prg.structure` | Counts for `loops`, `branches` and `parallel` |
| `target.org` | Textual process representation |

The simplified training PRG uses action lists and directed pairs. Diagnostic graphs use explicit node identities and labeled edges.

## ORG training rows

The [LIEC-FT](https://github.com/TDXCciao/LIEC-FT) training data must be supplied separately. Each line of `org_dataset.jsonl` contains a `prompt`, one `model_output` and its actual `score`. The score can be a JSON object or a JSON-encoded string with exactly five labels on the original 1–5 scale.

- `Faithfulness`
- `Correctness`
- `Complexity`
- `Readability`
- `Start/End`

Preparation normalizes the labels and creates the grouped train, development and internal test splits. Preserve the generated manifest with those splits.

## Static evaluation

Each [static sample](../examples/static.json) needs a unique string `id`, a `source` requirement and a `reference_graph`. The graph parser also accepts the original [PAGED](https://github.com/SCUNLP/PAGED) node and edge fields inside `reference_graph`. Keep the frozen target response for each requirement so that comparisons use the same target inventory.

## Change response

Each [paired sample](../examples/change.json) has `sample_id`, `source_before`, `source_after`, `reference_before` and `reference_after`. Reference nodes use local `id` values and stable `key` values across versions. The same occurrence keeps its key when an edit changes its context. Different occurrences require distinct keys even if their labels match. Each reference edge carries `source`, `target`, `kind` and `condition`. Provide both an actual reference edit and at least one invariant fact.

Generation reads the source texts and requested views. Reference graphs enter only during evaluation. The independent-view prompt uses a structured JSON PRG and an ORG/1 relation list. These formats differ from the joint training output.

## Access and distribution

The [evaluation data](../evaluation_data/README.md) include the selected static examples, edited pairs, paired reference annotations, aggregate results and individual CoRe-PG quality ratings. Refer to [sources and reuse](../evaluation_data/SOURCES.md) for attribution and terms. Obtain the full upstream datasets and base model weights separately. Trained checkpoints, raw generations and private review logs are outside this release.
