# Sources and reuse

## Benchmark material

The original process collection is **Model Collection of the Business Process Management Academic Initiative**, by Mathias Weske, Gero Decker, Marlon Dumas, Marcello La Rosa, Jan Mendling and Hajo A. Reijers. See the [collection record](https://doi.org/10.5281/zenodo.3758705) and [BPM Academic Initiative collection page](https://fundamentals-of-bpm.org/process-model-collections/).

The source of the requirements and original annotations is **PAGED: A Benchmark for Procedural Graphs Extraction from Documents**, by Weihong Du, Wenrui Liao, Hongru Liang and Wenqiang Lei, ACL 2024, pp. 10829–10846. [Paper](https://doi.org/10.18653/v1/2024.acl-long.583) · [PAGED test split](https://github.com/SCUNLP/PAGED/blob/c0cf4e8552afc6aa0e6ef00e5de01beac0100a05/dataset/procedural_graph_extraction/test.json) · [Upstream license](PAGED-LICENSE.txt).

- The SHA-256 digest of the original PAGED test file is `22faee4e5af1f8432e2a229f04d339568dc5de15be4b42ab9ed24b135b16e9eb`.
- In `static/`, CoRe-PG selected a subset, stored the file index as a string, renamed the paragraph field and grouped the graph fields under `reference_graph`. The paragraph and graph contents are unchanged.
- In `changes/`, CoRe-PG retained the original paragraph as `source_before`, revised it for one local change, constructed paired reference graphs with aligned keys and annotated additions, removals and invariants. The paired references use their own graph representation. Both sets include new indexes. These changes are by the CoRe-PG project.

The PAGED repository carries an Apache 2.0 license, reproduced in [PAGED-LICENSE.txt](PAGED-LICENSE.txt). Its paper identifies the underlying process graphs as [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) in Section 6. The original Zenodo collection record lists [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). To respect the terms stated for the graphs in PAGED, the adapted benchmark material in `static/` and `changes/` is provided for noncommercial use under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Retain attribution, identify changes and share adaptations under the same terms. The repository's code license does not override the rights of upstream contributors.

## Evaluation results

- Table 3 includes published comparison scores reported by Du et al. (2024) in PAGED. CoRe-PG (FULL) is the result of this study.
- The external rows in Table 6 come from Table 8 of R. Xu, H. Fang, W. Fang, F. Wang and C. Zhao (2026), [A large-language-model-guided progressive error-correction framework for structured process modeling](https://doi.org/10.1016/j.eswa.2026.131998), *Expert Systems with Applications*, 317, 131998. See the [LIEC-FT implementation](https://github.com/TDXCciao/LIEC-FT/tree/8a60ea2808853a8a38d361451d81c5e7f3d5b854).
- The CoRe-PG rows, ablations, diagnostic results, figure inputs and individual automatic ratings are from the CoRe-PG study. No LIEC training examples, reviewer responses or external model predictions are included.

Please cite the CoRe-PG study and the relevant upstream publications when using these data. Inclusion of published comparisons does not imply endorsement by their authors.
