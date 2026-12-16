# Experiment 50 · When does missing coverage limit recovery?

[Report](report/50_recovery_ceiling.pdf) · [Slide graphic](report/recovery.svg) · [Results](report/analysis.json)

At each missing fraction, the learner sees exactly the same observations across three possible populations. Only the probability that a hidden minority position agrees with the observed pattern changes. The learner estimates the preferred side from the available minority positions. The full-coverage controls and oracle have access to the completed population and serve only as references.

## Reproduce

From the repository root in Git Bash, using the project environment and TeX Live, run

```bash
study=experiments/03_class_imbalance/02_mitigation/50_recovery_ceiling
uv run --no-sync python "$study/code"
uv run --no-sync python -m pytest -q "$study/tests"
scripts/tex-build.sh "$study/report/50_recovery_ceiling.tex"
```

The first command reads `configs/toy.yaml` and regenerates the JSON and PDF/SVG figures on CPU. The report text describes the supplied configuration. If you change the grid, update the numerical examples in the text before rebuilding.

## Read the results

Each row summarizes 10,000 paired populations. The same draw shares the side, region order and random numbers across conditions. At each missing fraction, varying agreement leaves the observed data unchanged. The sweep over missing fractions constructs separate populations, so it need not represent successive deletions from one fixed population.

- `ba_*_pct` gives population balanced accuracy in percent. The coverage-only condition is the reweighted classifier.
- `*_pp` gives damage components and gains in percentage points of balanced accuracy.
- `*_share` gives recovery divided by total damage. `expected_ceiling` is the analytic optimum in expectation for a learner without hidden labels.
- `transfer_share_mcse` gives the sample standard deviation of the recovery share divided by the square root of the draw count. It measures simulation error, not uncertainty about real datasets.
