# Experiment log

## Does a larger BPE vocabulary make intent classification more robust?

The larger BPE model scored higher on clean inputs. Its advantage was much less clear on edited inputs. **Accuracy increased by 2.70 points on clean queries** when moving from 256 to 1,024 merges, but only by **0.57 points on swaps** (95% interval −0.47 to +1.65). These widths also change the number of learned parameters.

![Paired accuracy chart for every representation and classifier](reports/robustness.png)

| MLP input | Width | Clean | Swap | Prediction changed |
|---|---:|---:|---:|---:|
| Byte counts | 256 | 49.11% | 49.11% | 0.00% |
| BPE, 256 merges | 512 | 88.12% | 80.89% | 13.73% |
| BPE, 1,024 merges | 1,280 | 90.81% | 81.46% | 13.65% |
| Words | 1,280 | 90.25% | 81.28% | 13.93% |
| Character trigrams | 1,280 | 89.92% | 87.01% | 6.67% |
| BPE, 1,024 merges + swap training | 1,280 | 90.13% | 86.87% | 7.46% |

A swap preserves the byte histogram exactly. The zero flip rate for raw bytes is a useful implementation check. The low accuracy shows why stability alone can be misleading. Trigrams preserve substrings far from the edit and give a strong baseline. The BPE and word results are close on clean inputs (difference +0.56 points, interval −0.08 to +1.20).

## Experimental design

1. **Split.** Pin the [original files](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) and [verify SHA-256](byteintent/data.py). Lowercase and strip outer whitespace. Exclude six training rows matching normalized test texts, retaining 9,997 of 10,003 training rows and all 3,080 test rows (40 per intent). No test labels are used to build features. Test texts are used only for overlap exclusion before training and for evaluation. Repeated rows within a split remain.
2. **Features.** Fit BPE on clean training text and reuse ordered merge prefixes. Use overlapping character triples including spaces or regex word runs as controls. Keep the 1,280 most frequent features in each control, breaking ties lexicographically. Ignore unknown control features. Use log(1 + count) times [1 + log((1 + N)/(1 + document frequency))], then L2-normalize nonzero rows. The tokens column in runs.csv counts retained occurrences per clean test query, including overlaps for trigrams.
3. **Classifiers.** kNN uses Euclidean distance and k = 5. Softmax regression and a 128-unit ReLU MLP use float32, 25 epochs, 128 rows per batch, momentum 0.9, weight penalty 0.0001 and cosine decay to 10% of the initial rate (0.6 linear, 0.16 MLP). Both use manual gradients. Each representation has one deterministic kNN evaluation and three runs each for the trainable models (seeds 7, 23, 42). That gives 35 rows in the [base sweep](reports/runs.csv).
4. **Edits.** For each normalized text, select one pair of unequal adjacent ASCII letters by the first eight SHA-256 bytes modulo the count of eligible pairs. Swap that pair. Deletion and repetition use a distinct hash prefix and the same single-letter location as each other. Every test row changed for each operation. Original labels are retained, even where a typo might obscure the intent.
5. **Intervention.** For each training row, precompute one swap. At every visit independently sample the clean or edited row with equal probability. A separate RNG keeps initialization, minibatch order and update count matched. Both models use clean IDF and the same BPE. The [transfer experiment](reports/transfer.csv) retrains both arms and evaluates them on deletion and repetition, neither used in training.
6. **Uncertainty.** For each row, subtract the two correctness indicators and average its three paired seed differences. Resample 3,080 row indices with replacement 2,000 times (seed 2026), then take the 2.5th and 97.5th percentiles. These pointwise intervals condition on the fitted models. They omit seed uncertainty and assume independent test rows. The repeated text and multiple comparisons warrant caution. Accuracy and macro-F1 are averaged across trained models, without ensembling.

## What went wrong?

On the 9,240 paired **seed × test-row** predictions under swaps, augmentation fixed **687** errors but introduced **187**. That yields a net 500/9,240, or 5.41 points. These counts reuse the same 3,080 questions. In the [per-intent report](reports/intents.csv), fixed and broken count these transitions. The accuracy columns there are class recalls.

* For `pending_transfer`, augmentation fixed 26 predictions and broke 8. The most frequent residual confusion was `transfer_timing`.
* For `topping_up_by_card`, 7 fixes and 7 regressions canceled out. Only 70% of edited inputs were classified correctly across the three seeds.
* The offline demonstration uses seed 7. Its typo button edits near the middle of the longest eligible word to make changes easy to see. It does not select evaluation rows or contribute to aggregate scores.

The augmentation study followed inspection of the baseline sweep. These are exploratory comparisons on one benchmark. Real misspellings, out-of-scope detection, multilingual transfer and production calibration remain untested. The next experiment should freeze settings on a separate validation set and evaluate human-written errors.

## Reproduction map

| Command | Outputs |
|---|---|
| `python -m byteintent benchmark` | runs.csv, per-row predictions, seed-7 baseline bundles |
| `python -m byteintent ablation` | augmented.csv, paired.csv, augmented predictions and seed-7 bundle |
| `python -m byteintent transfer` | transfer.csv, per-arm correctness arrays (seed × edit × row, deletion then repetition) |
| `python -m byteintent.analysis` | intents.csv, effects.png |
| `python -m byteintent.plot` | robustness.png |
| `python -m byteintent.demo` | Offline HTML with two embedded MLPs |

The first five steps also run via `python -m byteintent all`. [Release assets](https://github.com/xiyv-ai/byteintent/releases/tag/v0.1.0) include model bundles and base/augmented prediction arrays. Each base array has shape (2, 3080) in clean/swap order. Augmented predictions add a leading axis of three seeds. Load with `numpy.load(path, allow_pickle=False)`.

Reference run on Windows, CPython 3.13.5, NumPy 2.1.3 (MKL, one BLAS thread), regex 2024.11.6, threadpoolctl 3.5.0, Matplotlib 3.10.0 and pytest 8.3.4. Different BLAS implementations can affect near-ties and floating-point updates.
