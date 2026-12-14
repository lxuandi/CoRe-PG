# Evaluating CoRe-PG

Each command below handles one example. Use a separate output filename for every sample and model. Keep all generated artifacts under `runs/`. The CLI writes new files and leaves existing outputs intact.

## Five diagnostics

| Metric | Question | Calculation |
| --- | --- | --- |
| [EPF1](../corepg/evaluation/static/epf.py) | Are predicted facts supported, and how much of the target inventory is covered? | Harmonic mean of evidence precision and one-to-one fact coverage |
| [GLBI](../corepg/evaluation/static/logic.py) | Are control regions preserved? | Match regions using aligned nodes and guards, then compare type, entry, branches, guards, join, following flow and order |
| [SPEF](../corepg/evaluation/intervention/partial_score.py) | Did the ORG make the requested edits? | Compare signed edits against the reference edits |
| [CIP](../corepg/evaluation/intervention/partial_score.py) | Did the ORG retain facts that should remain correct? | Compare invariant facts across both versions |
| [DVIC](../corepg/evaluation/intervention/partial_score.py) | Did both views respond correctly and consistently? | Harmonic mean of PRG edit fidelity, ORG edit fidelity and cross-view agreement, with zero credit if either view has no edit |

### Review interface

The semantic review interface uses files. A request file contains an ordered array of system and user messages. Supply that array to your chosen reviewer and save the response text as UTF-8, without the API response envelope. The request includes the required response schema. The code makes no external review calls and contains no service settings. Preserve the review model identifier, settings and original responses separately for each experiment.

The public interface asks for one candidate at a time. The shared-target instruction does not assume a fixed number of models. The review model supplies fact and alignment judgments. Local Python functions compute the scores. Changing the reviewer, grouping or annotations can affect the results.

## Static quality

**Generate one candidate.** The generator receives the source requirement. Its output contains both PRG and ORG fields. Static quality uses the extracted ORG. The dual-field protocol uses FP16 and deterministic decoding, truncates prompts at 2,048 tokens and permits up to 1,000 new tokens.

```bash
BASE=runs/merged-sft
ADAPTER=runs/grpo/full/checkpoint-25
SAMPLE=examples/static.json
python -m corepg.inference.generate dual --base "$BASE" --adapter "$ADAPTER" \
  --name full --input "$SAMPLE" --output runs/dual.json
```

For SFT, omit `--adapter` and set `--name sft`. Use the same target inventory across configurations.

**Freeze the target.** The first review request contains only source and reference information. Save the returned JSON as `runs/target-reply.json`.

```bash
python -m corepg.evaluation.static target --sample "$SAMPLE" \
  --output runs/target-request.json
```

**Review the candidate.** Supply the target reply with the original sample and candidate. Preserve the returned JSON as `runs/static-reply.json`. If the extracted ORG is empty, skip this request and omit `--response` in the next step.

```bash
python -m corepg.evaluation.static review --sample "$SAMPLE" \
  --candidate runs/dual.json --target runs/target-reply.json \
  --output runs/static-request.json
```

**Calculate EPF1 and GLBI.** Target and prediction replies are checked against the corresponding input digests. Keep pending and inapplicable results as missing values.

```bash
python -m corepg.evaluation.static score --sample "$SAMPLE" \
  --candidate runs/dual.json --target runs/target-reply.json \
  --response runs/static-reply.json --output runs/static-result.json
```

The output preserves the evidence score as `EPF1.score` and reports the Appendix A.2 convention separately as `restatement.reported`. For nonempty ORG text, the rule checks lowercase word-sequence similarity against the source and the absence of explicit arrows and graph fields. At a similarity of at least 0.90, a matching positive score is reported as 0.5. A zero or missing score retains its original value. [Implementation](../corepg/evaluation/static/restatement.py)

## Requirement-change response

**Generate four independent records.** For each version, the model generates one PRG and one ORG with separate contexts. It sees one source and one view instruction per call. Greedy decoding allows 4,096 new tokens without input truncation. The result contains the four raw completions and their generation receipts.

```bash
PAIR=examples/change.json
python -m corepg.inference.generate change --base "$BASE" --adapter "$ADAPTER" \
  --name full --input "$PAIR" --output runs/change-outputs.json
python -m corepg.evaluation.intervention request --pair "$PAIR" \
  --records runs/change-outputs.json --output runs/alignment-request.json
```

**Align and score.** Ask the reviewer to map predicted nodes and conditions to stable identities using the alignment request. Save the reply as `runs/alignment-reply.json`.

```bash
python -m corepg.evaluation.intervention score --pair "$PAIR" \
  --records runs/change-outputs.json --response runs/alignment-reply.json \
  --output runs/change-result.json
```

For a local estimate without semantic review, replace `--response runs/alignment-reply.json` with `--local-estimate`. This mode retains conservative literal matches, including unambiguous event boundaries. It cannot certify paraphrases.

| Status | Meaning |
| --- | --- |
| `complete_aligned` | Required views are complete and semantically aligned, with no unmatched error units |
| `partial_aligned` | Semantic alignment is complete, with local errors counted in the denominator |
| `local_estimate` | A required output was truncated or semantic alignment was incomplete |

The status is determined per metric. PRG errors affect DVIC independently of the two ORG-only diagnostics. Extra error units enter the denominator and cannot match a reference fact or cancel across versions.

**Aggregate reports for one model.** Each metric uses its own valid count. All numeric change scores contribute, including local estimates. The summary retains status counts and both versions of EPF1.

```bash
python -m corepg.evaluation.summary runs/static-result.json runs/change-result.json \
  --output runs/full-summary.json
```

## External evaluation protocols

- **PAGED.** The [adapter](../corepg/evaluation/traditional.py) calls the original graph converter and lexical evaluator from [SCUNLP/PAGED](https://github.com/SCUNLP/PAGED/tree/c0cf4e8552afc6aa0e6ef00e5de01beac0100a05). Use its environment, including spaCy, `en_core_web_sm` and NLTK. Supply its `model_outputs` JSON with each full annotated PAGED record and a `model_output` field containing the generated ORG.
- **LIEC-FT.** The [quality adapter](../corepg/evaluation/liec.py) reads the rubric from [LIEC-FT](https://github.com/TDXCciao/LIEC-FT/tree/8a60ea2808853a8a38d361451d81c5e7f3d5b854). Use the PAGED `trans2triples` reference in the same text format as the upstream protocol. Supply the review response as plain text. Treat missing ORG as unscored. This external quality evaluation is separate from the frozen ORG reward used in training.

```bash
python -m corepg.evaluation.traditional --paged-root ../PAGED \
  --input data/paged-predictions.json --output runs/paged-results.json
python -m corepg.evaluation.liec request --liec-root ../LIEC-FT \
  --candidate runs/dual.json --reference data/reference.txt \
  --output runs/liec-request.json
python -m corepg.evaluation.liec parse --response runs/liec-reply.txt \
  --output runs/liec-result.json
```

## Unit tests

The repository includes synthetic checks for directional matching, score denominators, missing values, component ablations and cross-view agreement. Run them from the repository root with `python -m unittest discover -s tests`. This release was assembled without executing the tests or the training and evaluation pipelines.
