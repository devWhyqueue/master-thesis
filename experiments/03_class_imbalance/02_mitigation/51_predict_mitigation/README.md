# Experiment 51 · Can imbalance damage predict when transfer helps?

[Report](report/51_predict_mitigation.pdf) · [Covariance conditions](report/conditions.svg) · [Gain heatmap](report/gain.svg) · [Results](report/analysis.json)

Three Gaussian classes in two dimensions: two common classes and one minority class. One regularized Gaussian discriminant classifier compares two mitigations on identical training data. Balanced weighting uses equal priors and estimates each class separately. Transfer also uses equal priors but replaces the minority covariance with the pooled covariance of the common classes. Nine conditions cross the minority count (2, 4 or 8 of 96 training examples) with the rotation of the minority covariance relative to the common classes (0°, 45° or 90°). Each condition holds 30 populations with random class separation and common orientation.

The study asks whether minority count, total damage or the frequency/coverage/interaction decomposition predicts when transfer beats balanced weighting by at least 1 pp. One decision stump per predictor is fitted on half the populations and evaluated on the other half.

## Result

Transfer gains 6.3 pp (2 examples) and 2.0 pp (4 examples) when the minority shares the common orientation. It loses on average under every rotation, by up to 7.5 pp. Choosing the better method per population would add 1.03 pp over always weighting. Coverage damage tracks the gain within the shared orientation (r = 0.94), but no stump recommends transfer for any population: the damage components barely change with the rotation, so every branch averages helped and harmed populations below 1 pp.

## Reproduce

From the repository root in Git Bash, using the project environment and TeX Live, run

```bash
study=experiments/03_class_imbalance/02_mitigation/51_predict_mitigation
uv run --no-sync python "$study/code"
uv run --no-sync python -m pytest -q "$study/tests"
scripts/tex-build.sh "$study/report/51_predict_mitigation.tex"
```

The first command reads `configs/toy.yaml` and regenerates `analysis.json` and both figures on CPU in about two minutes. The report text and table quote the supplied configuration. If you change it, update the numbers in `report/results.tex` before rebuilding.

## Read the results

- `relevance` summarizes all 270 populations: per-condition mean gain (`mean_gain_pp`), gain on balanced data (`mean_balanced_gain_pp`), damage components, shares that help or harm by at least 1 pp, the gain of perfect per-population selection and correlations with the gain.
- `stumps` gives each predictor's fitted feature, threshold and branch predictions.
- `metrics` reports test-set MAE, precision, recall, achieved gain and loss against perfect selection, with 95% bootstrap intervals. `null` marks precision when a rule never recommends transfer.
- `paired_difference_ci95` compares predictors on shared bootstrap resamples.
- `populations` lists every population with its generating parameters, damage diagnostics (32 draws), outcomes (128 independent draws) and development/test assignment. Only the minority count and the damage diagnostics reach the predictors.
