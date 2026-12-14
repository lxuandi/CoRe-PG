# CoRe-PG

CoRe-PG generates business processes from natural-language requirements. This repository contains the **training code, reward functions, inference scripts and evaluation tools** for CoRe-PG. The generator produces a structured process graph (PRG) and a textual representation (ORG) of the same process. GRPO combines structural feedback from a reference PRG with five quality estimates from a frozen ORG reward model.

| Start here | What you will find |
| --- | --- |
| [Training](docs/training.md) | Supervised fine-tuning, ORG reward modeling, GRPO and the ablation suite |
| [Evaluation](docs/evaluation.md) | Five diagnostic metrics, review prompts, PAGED and LIEC-FT adapters |
| [Data formats](data/README.md) | Training rows, graph schemas and paired requirements |
| [Examples](examples/README.md) | A synthetic request workflow with a single added step |

## Try the metric example

From the repository root, use Python 3.10 or newer.

```bash
python -m corepg.demo
```

The example adds a confirmation after archiving a request. Compare the case where both views show the edit with the case where only the ORG shows it. The example uses fixed annotations and requires no model, API account or training data.

## Code map

| Directory | Purpose |
| --- | --- |
| [corepg/training](corepg/training) | Train the generator and the five-output reward model |
| [corepg/rewards](corepg/rewards) | PRG scoring, ORG scoring, fusion and component ablations |
| [corepg/inference](corepg/inference) | Generate dual-field outputs and independent views |
| [corepg/prompts](corepg/prompts) | Generator templates for the two evaluation settings |
| [corepg/evaluation](corepg/evaluation) | Static quality, change response and reference evaluators |
| [tests](tests) | Synthetic unit tests for reward and metric behavior |

## Data and models

See [PAGED](https://github.com/SCUNLP/PAGED) and [LIEC-FT](https://github.com/TDXCciao/LIEC-FT) for the upstream resources. Obtain model weights from the [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) model providers under their respective terms.

This source distribution includes synthetic examples. It excludes research datasets, trained checkpoints, generated predictions and review records. Exact replication of the paper's tables requires the corresponding data splits, annotations and model artifacts.

## License

CoRe-PG code is released under the [Apache License 2.0](LICENSE). Third-party code, data and model weights remain subject to their own terms.
