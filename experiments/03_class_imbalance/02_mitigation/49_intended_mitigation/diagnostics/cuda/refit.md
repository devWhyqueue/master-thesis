# CUDA with repeated logistic regression

**Logistic refitting worked on both datasets. Balanced sampling outperformed it on all six validation splits, even after selecting the best augmentation probability and final penalty per split.**

| Method at imbalance ratio 100 | BRACS BA (%) | Recovery (%) | TCGA-UT BA (%) | Recovery (%) |
| --- | ---: | ---: | ---: | ---: |
| Logistic CE | 35.58 | 0.0 | 71.17 | 0.0 |
| Logistic balanced sampling, s = 1 | 41.79 | 66.7 | 73.62 | 77.1 |
| Corrected CUDA with AdamW, earlier screen | 36.96 | 14.8 | 71.03 | −4.4 |
| CUDA with logistic refits, round 12 | 33.28 | −24.7 | 67.61 | −112.3 |
| Same settings, mean of rounds 10–12 | 33.55 | −21.8 | 67.01 | −131.2 |
| Round 12, reselect final λ | 36.30 | 7.7 | 69.15 | −63.8 |
| Round 12, reselect p and final λ | 36.61 | 11.0 | 69.71 | −46.2 |

The balanced-data CE reference was 44.89% on BRACS and 74.34% on TCGA-UT. Negative recovery means the method scored below imbalanced CE. On TCGA-UT the primary refit lost 3.56 points against CE. This loss exceeds the original 3.17-point imbalance gap, so recovery falls below −100%.

## What changed as augmentation increased?

| Probability of augmentation | BRACS BA (%) | TCGA-UT BA (%) |
| --- | ---: | ---: |
| 0, original CE | 35.58 | 71.17 |
| 0.25, round 12 | 35.23 | 68.69 |
| 0.50, round 12 | 34.74 | 67.61 |
| 1.00, round 12 | 33.28 | 60.05 |

These rows hold λ fixed at each split's CE choice. On TCGA-UT, BA decreased at every increase in probability on all three splits. At p = 0.5, mean BA went from 71.19% in round 1 to 67.61% in round 12. By then the average levels for frequent and rare classes were 8.17 and 5.47 out of 10. Training passes on the augmented views allowed strong transformations even for the rare classes. These passes did not reliably predict performance on the original validation images.

On BRACS, the changes at p = 1 relative to CE were −6.03, −1.95 and +1.09 points across the three splits. On split 0 alone, raising the final λ from 10⁻⁶ to 0.1 improved BA from 27.93% to 33.31%. The result is sensitive to regularization and split choice.

One plausible explanation is the loss of earlier views. At p = 1 on BRACS, all 3,213 original features were replaced each round. The final classifier saw only the last set of augmented images. An incremental classifier can retain information from previous views through its weights. Comparing a fixed budget of mixed original and augmented views against full replacement would help isolate this effect.

## Protocol

The [AdamW screen](README.md) and this diagnostic share draw 0, splits 0–2, the frozen Virchow2 encoder, the check schedule and the augmentation operations. All scores are patient-macro balanced accuracy (BA) on validation data. Each split has equal weight. Every recovery uses the same stored exp-49 logistic CE scores for that dataset.

```text
recovery (%) = 100 × (mean BA at ratio 100 with method − mean CE at ratio 100)
                   / (mean CE at ratio 1 − mean CE at ratio 100)
```

The two ratios refer to training class imbalance. The probability p controls how often a training image is augmented. The primary settings use p = 1 for BRACS and p = 0.5 for TCGA-UT, as in the previous screen. We also evaluate the rest of the original probability grid.

1. Fit unweighted multinomial logistic regression on the original cached features at ratio 100. Fix the L2 penalty λ at the value chosen for CE on that split.
2. Before each round, test the current classifier on samples from each training class, with replacement. Require more than 60% correct at **every** strength s up to the class level, with 10 × (s + 1) checks at each strength. Increase the level by one on success and decrease it by one on failure, bounded to 0–10.
3. Start from the original rows each round. At positive levels, replace each selected row with a fresh view encoded by frozen Virchow2. Keep one view per patch, the empirical class distribution and the same number of rows. Fit a new logistic classifier from zero. Earlier views affect the next level decisions but drop out of the training set.
4. Score round 12. Average the scores of rounds 10–12 as a stability check. Separately fit the nine exp-49 penalties to the **same final features**. Selecting either p or λ on the scored splits gives optimistic validation estimates. The curriculum itself always used the original CE penalty.

This adaptation tests whether logistic refitting works without AdamW. It changes how the classifier retains information across rounds, how many images it sees and how often the curriculum updates. The AdamW comparison cannot isolate an optimizer effect. A single random seed and draw provide limited evidence about variability. No test scores enter this screen.

## Verification

[logistic.py](logistic.py) minimizes mean cross-entropy plus λ/2 times the squared slope norm using float64 L-BFGS-B. The intercept is unpenalized. The solver must report success and a maximum absolute gradient at most 10⁻⁵. The tests compare the analytic gradient with autograd and fitted coefficients with the experiment's reference solver.

On TCGA-UT the original solver reached the 10,000-iteration limit in at least one fit in each trajectory. All nine trajectories were rerun from the start. After the initial CE check, the reruns used a Cholesky change of coordinates based on the training design, a tighter gradient target in the new coordinates and a 50,000-iteration limit. The penalty and the final gradient check still use the original coordinates. Both solvers passed the same reference test.

On BRACS split 0, two initial fits at λ = 10⁻⁶ differed from the saved CE validation score by 0.149 points, exceeding the 0.10-point tolerance. On retry, the original coefficients reproduced the stored score exactly and agreed with the fresh fit on every training prediction. The first curriculum check uses only those unaugmented training predictions. The two retries used the verified original coefficients. All other starting scores were within 0.055 points. Recovery always uses the stored reference.

[refits.csv](refits.csv) contains the starting score, 12 rounds and the final nine fits per run. The head, middle and tail columns average the current strength within thirds of the training class frequency ranking. The replacement count excludes level-zero rows.

## Reproduction on Hydra

From the exp-49 directory using the original inputs and a fresh output directory, run the following arrays. Index 3i + j uses probability i in (0.25, 0.5, 1) and split j, both indexed from zero.

```bash
out=logs/cuda-refit
mkdir -p "$out"
runner=diagnostics/cuda/screen.sh
sbatch --array=0-8 -o "$out/bracs-refit-%A_%a.log" "$runner" "$out" bracs refit
sbatch -p gpu-5h --array=0-8 -o "$out/tcga_ut-refit-%A_%a.log" "$runner" "$out" tcga_ut refit
```

After verifying completion and copying the 18 JSON records to the corresponding local folder, run `PYTHONPATH=code uv run python diagnostics/cuda/summarize.py logs/cuda-refit --refits` in Git Bash from exp-49.

Hydra jobs were 5532667 (BRACS index 0 on a 4070), 5532682 (remaining BRACS indices), 5532729 (BRACS retries 3 and 6), 5532683 (TCGA-UT, stopped at iteration limits), 5532887 and 5532946 (TCGA-UT reruns). GPU types varied across runs.
