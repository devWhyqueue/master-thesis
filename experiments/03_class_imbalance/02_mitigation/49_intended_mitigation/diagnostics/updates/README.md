# Update budgets of the CUDA and GCL heads (issue #19)

Do the heads trained with a fixed number of AdamW updates improve when they train longer? This validation-only
diagnostic covers the two heads whose update count was never varied: CUDA's linear head and GCL's second-stage
cosine head, both at class ratio 100. No test score is computed.

## Design, fixed before any run

| Head | Dataset | Allocations | Updates | Held fixed |
| --- | --- | --- | --- | --- |
| CUDA | BRACS | 3 splits × draws 0–4 | 600 × {1, 2, 4} | learning rate and augmentation probability locked in exp-49 per allocation |
| CUDA | TCGA-UT | 3 splits × draws 1–2 | 2,400 × {1, 2, 4} | as above |
| GCL stage 2 | BRACS | 3 splits × draws 1–2 | 200 × {1, 2, 4, 16} | exp-55's encoder recipe (stored features), σ = 0.01 |
| GCL stage 2 | TCGA-UT | 3 splits × draws 1–2 | 200 × {1, 2, 4, 16} | exp-43's GCL encoder (2,400 updates, refitted because its features were not stored), σ selected per allocation |

- The cosine learning-rate schedule stretches to each budget. Seeds, sampler and allocations stay the same.
- Every CUDA run also fits plain CE with the same learning rate, budget and seeds on the unaugmented features.
- CUDA and CE heads are scored ten times per run: training loss without augmentation, mean step loss and
  validation patient-macro balanced accuracy (BA). For GCL the training loss is weighted by the sampler and has no noise.
- **Rule:** a method needs a refit if a larger budget raises mean validation BA by at least 1 pp over the original
  budget and the mean gain is positive in at least two of three splits (exp-52's gate). Otherwise the budgets stay.
- The knobs were selected at the original budget, so the comparison does not cover a joint retuning.

## Results (2026-12-23)

Mean paired change in validation BA over the original budget, in pp. Brackets give the number of splits with a positive
mean. No comparison meets the refit rule, so the budgets stay.

| Head | Dataset | Allocations | BA at 1× (%) | 2× | 4× | 16× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CUDA | BRACS | 15 | 37.75 | −1.42 (0/3) | −1.63 (0/3) | – |
| CUDA | TCGA-UT | 6 | 71.37 | −0.38 (0/3) | −0.63 (0/3) | – |
| CE control | BRACS | 15 | 33.94 | +0.20 (2/3) | +0.16 (1/3) | – |
| CE control | TCGA-UT | 6 | 71.09 | +0.13 (3/3) | +0.15 (2/3) | – |
| GCL stage 2 | BRACS | 6 | 41.41 | −0.16 (1/3) | −0.35 (1/3) | −0.38 (1/3) |
| GCL stage 2 | TCGA-UT | 6 | 73.61 | +0.23 (3/3) | +0.26 (3/3) | +0.31 (3/3) |

- **Training loss still falls** with every larger budget. The heads have therefore not converged in training loss at
  the original budget, but validation BA does not improve materially.
- **CUDA loses BA** with longer training. A larger budget also adds curriculum updates, so the runs do not separate
  longer optimization from more augmentation. The CE control, which has no curriculum, stays almost flat.
- **GCL on TCGA-UT gains a little** in all six allocations, at most 0.48 pp, below the 1 pp threshold.
- **Reproduction at 1×:** CUDA differs from the stored validation BA by at most 0.42 pp on BRACS (mean −0.02) and
  0.15 pp on TCGA-UT. GCL matches on BRACS. On TCGA-UT the refitted encoders score 0.04–0.22 pp below the stored
  values in all six allocations.
- **Limits:** learning rate, augmentation probability and noise scale were not retuned at the larger budgets. The
  threshold judges mean gains; no intervals were computed.

Two TCGA-UT GCL tasks ran out of memory on 40 GB GPUs and were repeated unchanged on 80 GB GPUs.

## Reproduction

Submit from the exp-49 directory on Hydra, after creating `<output>/logs`:

```bash
S=diagnostics/updates/updates.sh; O=outputs/updates-check; L=$O/logs/%x-%A_%a.out
sbatch -p gpu-2h --gpus=1 --constraint="40gb|80gb" --array=0-44 -o $L $S $O cuda bracs
sbatch -p gpu-5h --gpus=1 --constraint="40gb|80gb" --array=0-17 -o $L $S $O cuda tcga_ut
sbatch -p gpu-5h --gpus=1 --constraint=80gb --array=0-5 -o $L $S $O gcl tcga_ut
sbatch -p cpu-2h --array=0-5 -o $L $S $O gcl bracs
python diagnostics/updates/budget_summary.py $O   # writes updates.csv
```
