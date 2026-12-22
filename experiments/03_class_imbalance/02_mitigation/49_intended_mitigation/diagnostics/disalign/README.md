# DisAlign optimizer comparison for issue #12

At an imbalance ratio of 100, AdamW with a fixed initial learning rate of 0.01 gave the highest
validation balanced accuracy among the three DisAlign procedures on all six dataset splits.
It beat full-batch L-BFGS on 28 of 30 BRACS draws and 29 of 30 TCGA-UT draws.

| Mean validation patient-macro BA (%) | BRACS | TCGA-UT |
| --- | ---: | ---: |
| Frozen logistic CE | 35.04 | 71.35 |
| Original DisAlign, AdamW 0.001 | 36.18 | 72.29 |
| DisAlign, AdamW 0.01 | 38.74 | 72.88 |
| DisAlign, full-batch L-BFGS, final iterate | 36.86 | 71.97 |
| Balanced sampling, s = 1 | 42.59 | 73.73 |

These are exploratory validation results. The 0.01 rate was chosen after earlier validation
diagnostics. The same patients recur across draws. This comparison does not estimate test
recovery or its statistical significance. No test features or predictions were used for scoring.

## Design

For each of three splits and ten draws per dataset, all procedures inherit the same frozen
Virchow2 features and logistic CE head at its original validation-selected L2 penalty.
Only gamma varies within each procedure. Select the highest validation BA over 0.5, 1, 1.5
and 2, breaking ties toward the smaller gamma. Average the 30 selected scores per dataset.
The optimizer is fixed across all draws of a procedure. No per-draw optimizer selection occurs.
For AdamW 0.01, gamma 2 won 22 BRACS and 19 TCGA-UT draws on the original grid.

The columns `ce`, `bs` and `original` in [validation.csv](validation.csv) come from the
exp-49 post-#7 validation records. The screen checks training class counts, CE predictions
via their validation BA, and a seeded replay at gamma 1 and learning rate 0.001.
`adam` repeats exp-49's float32 CPU training with 200 AdamW updates, batch size 512,
cosine decay, zero weight decay and the higher initial learning rate. It keeps the original
sampling seeds. All three procedures start at the identity.

`lbfgs` uses SciPy L-BFGS-B without bounds, float64 and a full empirical batch.
The loss is weighted cross-entropy with weights proportional to class counts raised to
minus gamma. The loss is normalized by the observed target weights across the whole batch.
AdamW normalizes within each sampled minibatch. The comparison therefore also changes batch
composition, stopping and arithmetic precision. It cannot isolate the optimizer alone.
All columns from `iterations` through `gate` describe L-BFGS. The gate column is the mean
training sigmoid. The losses are training losses before and after calibration.

## Convergence checks

- The stopping target was a maximum absolute gradient of 1e-8, with a 10,000-iteration cap.
  The main comparison keeps every final iterate. This evaluates the solver at a fixed budget.
- On BRACS, 93 of 120 fits met the target. All 27 misses occurred at CE penalty 0.1.
  Of these, 26 exhausted the iteration budget and one stopped on function reduction.
  Selecting only converged candidates leaves 24 draws with at least one choice. L-BFGS
  scored 36.28% versus 38.07% for AdamW 0.01 on those same draws. Restricting both methods
  to the 23 draws with all four candidates converged gives 36.01% versus 37.77%.
- On TCGA-UT all 120 fits met the target, 101 with training loss below 1e-6.
  The resulting validation BA was still 0.91 points lower than AdamW 0.01.
  A small gradient does not imply a global minimum or good generalization.
- L-BFGS ran on CPU except for TCGA-UT (split, draw) pairs (0, 0) and (1, 1),
  which used a GPU for runtime reasons. Omitting both gives a 0.90-point deficit on the
  remaining 28 draws. All AdamW fits used CPU.

## Gamma sensitivity at AdamW 0.01

[gamma.csv](gamma.csv) adds strengths 2.5, 3 and 4 and repeats 2 on all 60 draws.
The replay agreed with the original 0.01 validation BA to within 1e-8 percentage points.
Gamma 4 still won 10 of 30 BRACS draws, so a second BRACS check added 5, 6 and 8.
Both checks kept the CE-selected penalty, seed, optimizer schedule and training rows fixed.

| Candidate strengths, best per draw | BRACS BA (%) | TCGA-UT BA (%) |
|---|---:|---:|
| 0.5, 1, 1.5, 2 | 38.739 | 72.878 |
| 0.5, 1, 1.5, 2, 2.5, 3, 4 | 39.525 | 72.900 |
| Same plus 5, 6, 8 | 39.578 | Unmeasured |
| 1.5, 2, 3, 4 | 39.386 | 72.882 |

Compared with the original grid, extending to 4 improved 19 BRACS draws (+0.785 pp on
average across all 30) and four TCGA-UT draws (+0.023 pp). Going beyond 4 added just
0.053 pp on BRACS. With one fixed strength, the highest mean BA occurred at 3 for BRACS
(38.621%) and 2 for TCGA-UT (72.773%). The benefit of a wider grid depends on selecting
different strengths across draws. Scoring the same validation data used for selection
favors wider grids. The four-value comparison is exploratory and uses the original fit budget.
Its BRACS gains by split were 0.642, 0.492 and 0.806 pp. No test data informed this extension.

## Reproduction

Run `uv run python diagnostics/disalign/summarize.py` from the exp-49 directory to
summarize the saved CSV. Run `uv run pytest diagnostics/disalign` to check the objective
against exp-40, the fitted calibration and the selection rules.

To regenerate on Hydra, use the post-#7 CE paths, archived candidate records and exp-2 feature
manifests available under the exp-49 configuration at e41caeb3. From the exp-49 directory,
copy the diagnostic files to a fresh output directory and submit one job per split after
checking queue capacity. A job skips draws whose CSV already exists. The following example
uses separate GPU jobs for the two slow TCGA-UT draws.

```bash
out=$(mktemp -d outputs/disalign.XXXXXX)
cp diagnostics/disalign/{calibration.py,screen.py,screen.sh} "$out/"
for split in 0 1 2; do
    sbatch -p cpu-2h -c 4 --mem=40G -o "$out/%j.log" "$out/screen.sh" "$out" bracs "$split" {0..9}
    draws=({0..9})
    if [[ $split == 0 ]]; then draws=({1..9}); fi
    if [[ $split == 1 ]]; then draws=(0 {2..9}); fi
    sbatch -p cpu-2h -c 4 --mem=40G -o "$out/%j.log" "$out/screen.sh" "$out" tcga_ut "$split" "${draws[@]}"
done
for split in 0 1; do
    sbatch -p gpu-2h --gpus=1 -c 4 --mem=40G -o "$out/%j.log" "$out/screen.sh" "$out" tcga_ut "$split" "$split"
done
```

Once all 60 draw files are available, `python diagnostics/disalign/summarize.py --collect "$out"`
checks coverage and writes a new `validation.csv` in the diagnostic directory.

For the gamma check, run `uv run python diagnostics/disalign/summarize.py --grid` to
compare the saved files. To regenerate from existing optimizer scores, use a fresh output
directory as above and copy `diagnostics/disalign/validation.csv` alongside `screen.py`.
Append `--extend` to the CPU screen command for each dataset, split and all ten draws.
Use `--extend --upper` for the additional BRACS strengths. These two modes write distinct
draw files in `$out/grid`. Run `python diagnostics/disalign/summarize.py --grid --collect "$out/grid"`
to verify the replay, check the candidate grids and rebuild `gamma.csv`.
