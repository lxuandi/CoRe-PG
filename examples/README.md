# A request with one added step

The examples are synthetic. They contain no experimental predictions or reported model scores.

The original workflow registers a request, archives a complete request and asks for details when information is missing. The revised requirement adds a confirmation after archiving. The incomplete branch should stay unchanged.

| File | Role |
| --- | --- |
| [dual_record.json](dual_record.json) | Schema of one supervised generator record |
| [static.json](static.json) | One requirement with a reference graph |
| [evidence.json](evidence.json) | Small, manually specified fact sets for the EPF1 arithmetic |
| [change.json](change.json) | Two requirements and their reference graphs with stable identities |

Run `python -m corepg.demo` from the repository root. The example constructs two known-answer scenarios. In the second scenario only the PRG misses the new confirmation. The ORG's edit and preservation measures can remain unchanged while cross-view concordance drops. The example calls the scoring functions directly and does not generate model receipts.

The separate review workflow in [Evaluation](../docs/evaluation.md) uses actual generator responses and reviewer outputs.
