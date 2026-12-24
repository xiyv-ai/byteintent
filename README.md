# ByteIntent

[![Tests](https://github.com/xiyv-ai/byteintent/actions/workflows/tests.yml/badge.svg)](https://github.com/xiyv-ai/byteintent/actions/workflows/tests.yml)  ·  [中文说明](README.zh-CN.md)  ·  [Download the offline demo](https://github.com/xiyv-ai/byteintent/releases/download/v0.1.0/byteintent.html)  ·  [Experiment notes](EXPERIMENTS.md)

**How much can two transposed letters change a prediction?** On BANKING77, a NumPy MLP with byte-level BPE reached **90.81%** accuracy on clean questions and **81.46%** after a single swap. Mixing in edited examples during training recovered **5.41 percentage points** on swaps, at a cost of **0.68 points** on clean text.

Open the [single-file demo](https://github.com/xiyv-ai/byteintent/releases/download/v0.1.0/byteintent.html) in a browser and click **Add a typo**. Both models run locally. The lost-card example shows a recovery. Try the stolen-card example to see both models fail.

[![A typo in “I lost my card” changes the baseline's prediction. The augmented MLP retains the lost-card intent.](reports/demo.png)](https://github.com/xiyv-ai/byteintent/releases/tag/v0.1.0)

## Pipeline

```mermaid
flowchart LR
    A[Train split] --> B[Fit BPE and IDF]
    B --> C[Clean training]
    B --> D[50% swap training]
    C --> E[Paired evaluation]
    D --> E
    F[Clean and edited test rows] --> E
    E --> G[Bootstrap intervals]
```

## What changed under a fixed training budget?

The two networks start from the same weights, see rows in the same order and take the same number of optimizer steps. The augmented run replaces each training example with its swapped version with probability 0.5. Deletions and repetitions appear only at evaluation time.

| Test condition | Clean-only MLP | Augmented MLP | Difference in points |
|---|---:|---:|---:|
| Clean | 90.81% | 90.13% | −0.68 |
| Swap | 81.46% | 86.87% | +5.41 |
| Delete | 83.52% | 87.29% | +3.78 |
| Repeat | 84.60% | 87.51% | +2.91 |

![Paired bootstrap intervals for changes in accuracy under four conditions](reports/effects.png)

**A strong baseline matters.** A character-trigram MLP trained on clean examples reached **87.01%** on swaps. The augmented BPE model came close. For typo-heavy input, I would benchmark trigrams before adding complexity. [All 35 baseline runs](reports/runs.csv) · [Augmentation](reports/augmented.csv) · [Paired intervals](reports/paired.csv) · [Transfer](reports/transfer.csv) · [77-intent error breakdown](reports/intents.csv)

## Run on CPU

Use Python 3.11 or newer. From a fresh clone, install the package in a virtual environment.

```bash
git clone https://github.com/xiyv-ai/byteintent.git
cd byteintent
python -m pip install -e ".[dev]"
python -m pytest -q
python -m byteintent all
python -m byteintent predict "I lsot my card" --model artifacts/augmented.npz
python -m byteintent.demo
```

The first experiment downloads two checksum-verified CSV files. The sweep writes metrics and figures to `reports/` and reusable bundles to `artifacts/`. Open `artifacts/byteintent.html` after the last command.

For **inference without training**, save [augmented.npz](https://github.com/xiyv-ai/byteintent/releases/download/v0.1.0/augmented.npz) in the repository root and run `python -m byteintent predict "I lsot my card" --model augmented.npz`. The bundle includes BPE rules, class names, IDF and weights. Only NumPy, regex and threadpoolctl are required for prediction.

## Verify the numbers without training

Put `predictions.npz`, `augmented_predictions.npz` and `transfer_correct.npz` from the [release](https://github.com/xiyv-ai/byteintent/releases/tag/v0.1.0) in `artifacts/`. Run `python -m byteintent.audit` to recalculate base and augmented metrics, transfer effects, error transition totals and paired intervals against the committed CSV files. A full retraining run also generates these arrays.

## Implementation

| Module | What to inspect |
|---|---|
| [Byte-level BPE](byteintent/bpe.py) | An inverted pair index updates only affected pretoken rows. Merge prefixes reuse one fit across vocabulary sizes. |
| [Feature pipeline](byteintent/features.py) | Train-only vocabulary, smoothed IDF, log counts and row normalization. |
| [NumPy models](byteintent/models.py) | Blockwise exact kNN, stable softmax, manual ReLU backpropagation and momentum SGD. |
| [Controls](byteintent/ablation.py) | Separate augmentation RNG, paired comparisons and bootstrap confidence intervals. |
| [Tests](tests) | Full-rescan BPE reference, finite-difference gradients, split isolation and an offline end-to-end test. |

## Credits and scope

This project builds on personal CS231n classifier exercises and CS336 BPE training work. The integration, optimized tokenizer, experiments, inference tools, tests and documentation were developed with AI assistance. No Stanford starter notebooks, assignment handouts or upstream Transformer checkpoints are distributed. See the [development guide](CONTRIBUTING.md) for testing and contribution conventions.

[**BANKING77**](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) © PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [Casanueva et al., 2020](https://aclanthology.org/2020.nlp4convai-1.5/). The experiments normalize text, remove training overlaps and generate edits. This is an English closed-set study. A high softmax score does not establish that an unrelated question belongs to any of these 77 intents.
