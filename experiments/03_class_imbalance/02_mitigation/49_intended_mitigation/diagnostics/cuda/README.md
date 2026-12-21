# CUDA validation diagnostic

The [logistic refit diagnostic](refit.md) compares repeated logistic regression, this AdamW screen and balanced sampling against a shared logistic CE reference.

This exploratory screen uses frozen Virchow2, draw 0 of each of the three exp-49 refit splits, and a class ratio of 100. The metric is validation patient-macro balanced accuracy (BA) in percent, averaged equally over splits. Differences are percentage points. All selection and scoring use validation data. No test predictions or scores enter the screen. The original findings motivated this diagnostic, and the same three validation splits serve both selection and comparison. A gain here does not establish test recovery or an imbalance-specific effect.

## Results

**The larger checks did not consistently improve CUDA. The head learning rate mattered more, and balanced sampling retained an advantage.** In the main screen, BS beat corrected CUDA at the same rate on all six allocations. The BRACS replay changed the ordering on one split.

| Mean validation BA (%) | BRACS | TCGA-UT |
| --- | ---: | ---: |
| CE, original rate | 34.55 | 67.84 |
| CUDA, original rule | 35.61 | 68.84 |
| CUDA, growing checks only | 34.39 | 69.03 |
| CUDA, growing checks, strict threshold and epoch-start update | 34.98 | 68.93 |
| CE, selected rate | 35.87 | 70.79 |
| **Corrected CUDA, selected rate** | **36.96** | **71.03** |
| BS, same selected rate | 37.81 | 72.11 |
| BS, own best rate | 41.10 | 73.17 |
| Exp-49 logistic regression with balanced class weights | 41.79 | 73.62 |

Both datasets selected 0.001 for CE and 0.0001 for BS from 0.0001, 0.0003, 0.001 and 0.003. At fixed corrected curriculum, increasing the rate from 0.0001 to 0.001 raised CUDA by 1.98 points on BRACS and 2.10 on TCGA-UT. Plain CE gained 1.32 and 2.95 points. In contrast, BS lost 3.29 and 1.06 points. Using CE's best rate for every method thus narrows the apparent gap to BS. The screen only tested two rates for the corrected base curriculum and cannot identify CUDA's optimal rate.

| Paired difference (pp) | Split 0 | Split 1 | Split 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| BRACS, growing checks minus original rule | +0.66 | −3.95 | −0.38 | −1.22 |
| BRACS, same contrast in H100 replay | −1.13 | +0.61 | +0.89 | +0.13 |
| TCGA-UT, growing checks minus original rule | +0.09 | +0.03 | +0.44 | +0.19 |
| BRACS, corrected CUDA minus matched CE | +0.42 | +1.44 | +1.42 | +1.09 |
| TCGA-UT, corrected CUDA minus matched CE | −0.16 | +0.84 | +0.06 | +0.25 |
| BRACS, corrected CUDA minus matched BS | −0.25 | −1.98 | −0.32 | −0.85 |
| TCGA-UT, corrected CUDA minus matched BS | −1.17 | −0.50 | −1.57 | −1.08 |

At the selected rate, reducing the threshold to 0.4 yielded 36.80% and 70.89%. Switching the augmentation probability yielded 35.66% and 69.42%. Halving operation magnitudes yielded 37.04% and 70.98%. No variant improved the corrected mean by even 0.1 points. Changing the rate also changed the curriculum itself. Mean tail levels rose from 0.004 to 2.18 on BRACS and from 1.58 to 4.20 on TCGA-UT. This experiment cannot separate the direct effect of head optimization from the indirect effect through level updates.

### BRACS sensitivity to the execution path

The main screen's original-rule CUDA differed from exp-45 by −1.82 points on BRACS split 0. This triggered an additional run on all three splits with H100 GPUs and fresh encoder forwards for all 64 images per microbatch, including unchanged images. On split 0 this reproduced exp-45 exactly. On split 1 it scored 38.02% against the stored 41.34%. Mean scores were 35.10% for the original rule, 35.23% with growing checks and 37.15% after the full correction and learning-rate change. The latter remains below BS at 37.81% (same rate) and 41.10% (own best rate). The replay changed hardware assignment and batching together, so the source of the variation is unresolved. The large single-split differences caution against attributing the BRACS gap to the check-size bug. On TCGA-UT all three original-rule scores were within 0.01 points of exp-45.

## Design

For each split, the controls fit a fresh linear head with AdamW and the exp-45 initialization, cosine schedule, weight decay, batch size 256, and microbatch size 64. BRACS uses 600 updates on 3,213 training patches, TCGA-UT 2,400 updates on 32,400 patches. Plain cross-entropy (CE) samples rows uniformly with replacement. Balanced sampling (BS) weights each row by the reciprocal of its class count. The exp-49 logistic reference uses class weighting in the objective.

The screen selects one learning rate per dataset by mean CE validation BA. Every CUDA candidate uses empirical sampling. The base augmentation probabilities are the most frequently selected exp-49 values at this ratio, 1 on BRACS and 0.5 on TCGA-UT. Using one value across splits keeps each comparison paired. The ten thesis operations and maximum level 10 stay fixed.

| CSV method | Change from the preceding baseline |
| --- | --- |
| `legacy` | Exp-45 rule, ten checks at each strength, inclusive 60% threshold, update before the last step of each nominal epoch, learning rate 0.0001 |
| `growing` | Change only the sample count to 10 × (strength + 1) at each strength from 0 to the current level |
| `default_rate` | Retain growing checks, require strictly more than 60% correct at every strength and check at the start of each nominal epoch |
| `corrected` | Use the CE-selected learning rate with the preceding curriculum |
| `threshold` | From `corrected`, lower the threshold to 40% |
| `probability` | From `corrected`, switch augmentation probability to 0.5 on BRACS and 1 on TCGA-UT |
| `magnitude` | From `corrected`, halve each operation's magnitude at any given level, retaining the number of operations |

The [paper, algorithms 1 and 2](https://arxiv.org/pdf/2302.05499#page=5) and [authors' CIFAR training code](https://github.com/sumyeongahn/CUDA_LTR/blob/main/cifar/train/train_fn/base.py#L42-L95) motivate the growing checks and strict threshold. The paper's displayed equation and exp-40 report use an inclusive threshold. The screen isolates the count change before adopting the code's strict inequality. This remains a histopathology adaptation with a frozen encoder and the thesis operation set.

## Verification and data

The main screen reuses freshly encoded BF16 training features for unchanged images. Augmented images always pass through the encoder again. All trials use the same locked FP16 validation feature cache. The exp-45 cache check compares 32 rows with direct encoder outputs. The new CE score at 0.0001 must agree with the stored exp-49 validation score within 0.25 points per allocation. The largest observed difference was 0.030 points.

The [per-split results](validation.csv) include stored validation references (`exp45_cuda`, `exp49_ce`, `lr_ce`, `lr_bs`). The columns `head`, `middle` and `tail` are mean curriculum levels by training-frequency rank, equally weighted across classes and updates. The `augmented` column is the fraction of training rows selected at positive strength. Blank cells indicate quantities that were not recorded or do not apply.

## Reproduction on Hydra

Run from `49_intended_mitigation` with the original exp-49 inputs available. Use a fresh output directory for each run. After each stage, check the array outcomes and output files before starting the next stage. The first stage writes one private tensor cache per dataset and split. Only the aggregate CSV belongs in Git.

```bash
out=logs/cuda-v1
mkdir -p "$out"
runner=diagnostics/cuda/screen.sh
for dataset in bracs tcga_ut; do
    sbatch --array=0-2 -o "$out/$dataset-controls-%A_%a.log" "$runner" "$out" "$dataset" controls
done
```

Once all six controls have passed, run the seven variants on each split. If CE selects 0.0001, omit the duplicate default-rate variant by using indices 0–17 for that dataset.

```bash
sbatch --array=0-20 -o "$out/bracs-curriculum-%A_%a.log" "$runner" "$out" bracs curriculum
sbatch -p gpu-5h --array=0-20 -o "$out/tcga_ut-curriculum-%A_%a.log" "$runner" "$out" tcga_ut curriculum
sbatch -C h100 --array=0,1,5,6,7,11,12,13,17 -o "$out/bracs-replay-%A_%a.log" "$runner" "$out" bracs replay
```

After completion, copy the JSON records into the corresponding local output directory. In Git Bash from the local exp-49 directory, run `PYTHONPATH=code uv run python diagnostics/cuda/summarize.py logs/cuda-v1`. The collector checks the plan, step counts, exposure, level history dimensions and CE reproduction before writing the CSV.

Hydra job IDs were 5531688 and 5531703 (BRACS controls), 5531704 (TCGA-UT controls), 5531719 and 5531752 (curricula), and 5531898 and 5532005 (BRACS replays). BRACS split 0 controls ran on the GPU test partition with a 4070. Other main-screen jobs used a mixture of GPU types.
