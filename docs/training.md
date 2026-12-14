# Training CoRe-PG

Run commands from the repository root. The examples use a POSIX shell and local model directories. [Data formats](../data/README.md) describes how to prepare the private inputs. Paths are illustrative and all model names point to local files. Use a new output directory for each run.

## Environment

The reference generator stack used PyTorch 2.9.0 with CUDA 12.8, Transformers 4.57.1, TRL 0.25.1 and PEFT 0.17.1. The version list in [requirements.txt](../requirements.txt) collects the training settings from the project. This distribution has not been independently run or checked against a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

BASE=models/llama-3.1-8b-instruct
BASE_ORG=models/llama-3.2-3b-instruct
TRAIN=data/train_prg_org.jsonl
DEV=data/dev_prg_org.jsonl
```

The model training commands assume CUDA, BF16 support and sufficient device memory. GRPO loads the generator and a separate frozen reward model in the same process. The diagnostic example and local metric arithmetic use the Python standard library.

## 1. Supervised fine-tuning

[The SFT entry point](../corepg/training/sft.py) shuffles the training and development splits separately with seed 42 and selects the first half of each split, rounded down. It uses NF4 double quantization and LoRA. The full datasets remain available to GRPO.

```bash
python -m corepg.training.sft --base "$BASE" --train "$TRAIN" --dev "$DEV" \
  --output runs/sft
python -m corepg.training.merge --base "$BASE" --adapter runs/sft/checkpoint-100 \
  --output runs/merged-sft
```

The comparison uses the adapter saved at SFT step 100. The merge command reads the resolved configuration and tokenizer in the adapter's parent directory, then merges into the FP16 base. A different training set may produce fewer checkpoints.

## 2. Train the ORG reward model

[Data preparation](../corepg/training/prepare_org_v2_data.py) groups normalized prompts before splitting. It constructs regression records and preference pairs from scored candidates and structural perturbations. [The trainer](../corepg/training/train_org_v2.py) combines regression and pairwise ranking losses and selects the checkpoint with the lowest validation loss.

```bash
python -m corepg.training.prepare_org_v2_data --source-data data/org_dataset.jsonl \
  --output-dir runs/org-data
python -m corepg.training.train_org_v2 --base-model-dir "$BASE_ORG" \
  --data-dir runs/org-data --output-dir runs/org
python -m corepg.training.evaluate_org_v2 --model-dir runs/org \
  --data-file runs/org-data/dev.jsonl --split dev --output runs/org-dev.json
```

The saved model at `runs/org` supplies the five regression outputs used by [the ORG scorer](../corepg/rewards/org.py). The training and scoring paths share the [input template and thresholds](../corepg/training/org_contract.py). The GRPO stage keeps the scorer frozen.

## 3. Train the generator with GRPO

```bash
python -m corepg.training.grpo --mode full --base runs/merged-sft \
  --org runs/org --train "$TRAIN" --dev "$DEV" --output runs/grpo/full
```

Each group contains four candidates for one requirement. The scorer extracts the nested `prg` object before matching it against the reference. It evaluates the `org` field in the context of the formatted requirement. [Reward fusion](../corepg/rewards/fusion.py) applies normalization, format feedback, a trailing-text penalty and a length penalty. TRL handles the group-relative policy update.

The comparison checkpoint is saved at optimizer step 25 when training reaches that step. The callback preserves the full learning rate schedule. Training can continue past that point. Use `--resume` with a full Trainer checkpoint to resume an interrupted run. An adapter alone does not contain the optimizer, scheduler and random state.

## 4. Compare configurations

[The experiment list](../configs/experiments.json) contains the SFT baseline and 13 GRPO modes. The baseline uses the merged SFT model directly. Use `--mode` to select one GRPO configuration.

| Mode | Change to FULL |
| --- | --- |
| `full` | Keep both feedback sources and all constraints |
| `prg_only`, `org_only` | Keep the enabled stream's original outer weight and shared constraints |
| `full_minus_action`, `full_minus_edge`, `full_minus_condition`, `full_minus_structure` | Remove one PRG term and normalize the remaining PRG weights |
| `full_minus_org_faithfulness`, `full_minus_org_correctness`, `full_minus_org_complexity`, `full_minus_org_readability`, `full_minus_org_start_end` | Average the four retained ORG dimensions |
| `full_minus_format` | Remove the explicit format and tail contributions, retaining the length penalty |

Print the individual commands for a subset of modes. Omit `--modes` to list all GRPO modes. Add `--execute` only when ready to launch the jobs sequentially.

```bash
python scripts/train_suite.py --base runs/merged-sft --org runs/org \
  --train "$TRAIN" --dev "$DEV" --output runs/ablations \
  --modes prg_only org_only full_minus_condition
```

The public entry points consolidate the original experiment launchers. Machine-specific scheduling, remote recovery tools and historical run folders are omitted. Compare models at the same optimizer step.
