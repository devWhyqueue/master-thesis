# Why OKO beats balanced sampling on frozen features

Exploratory follow-up to exp-57. The rules below were fixed before any fit of this check.

Exp-57 changes three things at once compared with balanced sampling: patches are averaged, classes
are mixed within a set, and the loss stays high for patches that are easy on their own. This check
separates them with exp-57's features, draws, splits, set counts and validation selection.

| Classifier | Averages patches | Mixes classes | Easy patches keep teaching |
| --- | --- | --- | --- |
| Balanced sampling (exp-49 records) | no | no | no |
| Same-class sets: OKO's sets, odd-class patches replaced by patches of the pair class | yes | no | no |
| Balanced least squares: squared loss on one-hot targets, inverse-frequency weights | no | no | yes |
| OKO (exp-57 records) | yes | yes | yes |

Same-class sets are tuned over exp-57's `k` values and seven L2 penalties (1e-4 to 100), least
squares over eight penalties (1e-3 to 1e4 times the mean feature variance), all on validation BA.

**Patch influence.** At the optimum, each class weight vector is a weighted sum of training
patches. The weight of a patch follows exactly from the residuals of the fit. The selected balanced
sampling and OKO classifiers at ratio 100 are refitted, must agree with the stored test
predictions on at least 99% of patches, and are compared by how evenly the patches of a class share
the influence on its own weight vector.

**Reading rules** (test BA at ratio 100, 10,000 paired bootstrap replicates, 95% intervals):

1. Averaging explains the lead if same-class sets beat balanced sampling (lower bound above 0) and
   reach at least half of OKO's lead.
2. Mixing classes is needed if OKO beats same-class sets by a material margin (at least 1 point,
   lower bound above 0).
3. Teaching by easy patches is a sufficient explanation if least squares beats balanced sampling
   (lower bound above 0) and reaches at least half of OKO's lead.
4. Influence supports rule 3 only if it is spread more evenly under OKO than under balanced
   sampling in at least 27 of 30 draws.

Results are reported whatever they show.

## Results

Plain cross-entropy (CE) is the reference, as in the exp-57 report. Test BA at ratio 100: gain over
CE in points, and share of the damage recovered (0 = CE at ratio 100, 1 = CE on balanced data):

| Classifier | BRACS gain | BRACS share | TCGA-UT gain | TCGA-UT share |
| --- | ---: | ---: | ---: | ---: |
| Balanced sampling | 5.17 [3.72, 6.75] | 0.58 [0.47, 0.70] | 2.17 [1.82, 2.53] | 0.79 [0.73, 0.86] |
| Same-class sets | 4.79 [3.43, 6.27] | 0.54 [0.42, 0.66] | 1.19 [0.84, 1.54] | 0.44 [0.34, 0.52] |
| Balanced least squares | 6.27 [4.65, 7.98] | 0.70 [0.57, 0.84] | 3.62 [3.13, 4.09] | 1.33 [1.17, 1.51] |
| OKO | 6.68 [4.94, 8.51] | 0.75 [0.60, 0.91] | 3.28 [2.87, 3.69] | 1.20 [1.08, 1.35] |

All four classifiers beat CE. The reading rules concern what OKO adds to class balancing, so they use
paired differences to balanced sampling, in points:

| Classifier | BRACS | TCGA-UT |
| --- | ---: | ---: |
| Same-class sets | -0.38 [-1.12, 0.37] | -0.98 [-1.14, -0.82] |
| Balanced least squares | 1.10 [0.34, 2.04] | 1.45 [1.08, 1.83] |
| OKO | 1.51 [0.44, 2.81] | 1.11 [0.81, 1.42] |

1. **Averaging does not explain the lead.** Same-class sets do not beat balanced sampling.
2. **Mixing classes is needed.** OKO beats same-class sets by 1.89 [0.59, 3.46] and 2.09 [1.75, 2.44].
3. **A different loss is sufficient.** Least squares reaches 0.73 [0.41, 1.37] and 1.30 [1.09, 1.57] of
   OKO's lead. OKO minus least squares is 0.40 [-0.24, 1.12] on BRACS and -0.34 [-0.57, -0.11] on
   TCGA-UT. On balanced data least squares gains 1.30 and 1.23 points, so its gain is general too.
4. **Even influence is not the reason.** Influence is spread more evenly under OKO in only 1 and 9 of
   30 draws. The wording "easy patches keep teaching" is therefore not supported.

**Descriptive, added after a smoke run.** In OKO's test scores, the variance between classes relative
to the variance within classes is higher than for CE in 28 and 30 of 30 draws (means 1.02 against
0.70, and 1.77 against 1.21), and higher than for balanced sampling (0.85 and 1.58) in 27 and 25.
Least squares reaches 0.82 and 1.69. Same-class sets (0.67 and 1.13) do not exceed CE on average
although they beat it in BA, so this ratio does not account for every gain. The CE classifiers are
the ones stored by exp-49.

**Checks.** The refits reproduce at least 99.98% of the stored test predictions. Every fit on the
selected control paths converged. Five OKO influence refits on TCGA-UT missed the gradient tolerance
but agree as closely. Same-class sets select the smallest penalty (1e-4) in 20 of 30 TCGA-UT draws at
ratio 100. Validation BA is flat there (72.58 against 72.56 at 1e-3), far less than the 2.09-point
gap. The first smoke run was discarded because the solver stalled; its loss scaling was then fixed.

Files: `summary_*.json` (contrasts, choices, influence), `geometry.csv` (one row per head).
