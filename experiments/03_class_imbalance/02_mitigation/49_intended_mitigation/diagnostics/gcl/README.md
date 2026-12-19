# BRACS GCL validation diagnostic

The [TCGA-UT follow-up](tcga.md) compares this revision with a 150-update schedule.

This is an exploratory follow-up to exp-49. Every GCL score comes from a new cosine classifier trained with the exp-41 class-based effective number sampler on fixed embeddings. The zero-update and frozen-cache rows are controls. The diagnostic uses training and validation rows only. It makes no new test predictions.

## Results

**Assessment.** The 600-step schedule shows clear signs of overfitting. The best noise scale for the classifier also depends on how far the encoder has moved. Sharing one σ and borrowing the CE training budget limited the comparison. I found no evidence of a wrong loss sign, mismatched labels or test-based parameter selection. The data support a claim about this training recipe. They do not establish that GCL generally performs poorly.

### Follow-up on additional training draws

After screening draw 0, I fixed 25 updates at an adapter learning rate of 1e−5, head learning rate of 1e−4, σ = 0.05 during encoder training and σ = 0.01 for the fresh classifier, without mixup. The six comparisons below use draws 1 and 2 on each of the three BRACS splits at ρ = 100. They reuse the validation patients. No new test predictions were made.

| Procedure | Mean validation BA |
| --- | ---: |
| Frozen BS | 41.94% |
| Revised two-stage GCL | 41.44% |
| Same classifier, frozen features | 41.33% |
| Original validation-selected GCL, stored exp-41 scores | 39.28% |
| 25 conservative updates, classifier σ = 0.05 | 38.06% |
| 600 updates, σ = 0.05 throughout, replayed classifier | 37.39% |

The revised settings beat the original validation-selected scores by **2.16 pp** on average (6/6 higher), with a remaining **0.49 pp** mean gap to BS. The original scores are each the maximum over that allocation’s validation grid. This is a descriptive comparison.

On the same short-run features, lowering classifier σ alone adds **3.38 pp** (6/6). The revised features have mean cosine similarity **0.9988** to the frozen cache. Their advantage over the same classifier on frozen features is only **0.11 pp**. The gain appears to come mostly from preserving pretrained features and matching the classifier noise to them.

### What changes when we retrain the encoder?

I ran a validation pilot on draw 0 of each of the three BRACS splits. Each new trajectory uses the same cosine schedule as exp-41 through steps 25 and 75. All scores below come from a fresh second-stage classifier. The 600-step features are archived, so the 25-to-75 comparison controls initialization more tightly than the comparison with 600. The balanced controls have no cloud noise.

| Features | Balanced train BA | Balanced validation BA | ρ = 100 validation BA, classifier σ = 0.05 | ρ = 100 validation BA, classifier σ = 0.01 |
| --- | ---: | ---: | ---: | ---: |
| Frozen, exp-41 preprocessing | 77.89 | 44.42 | 39.30 | 41.75 |
| Original learning rate, step 25 | 77.61 | 44.72 | 38.78 | 41.55 |
| Original learning rate, step 75 | 78.03 | 43.71 | 38.83 | 40.09 |
| Original learning rate, step 600 | 93.67 | 41.14 | 39.67 | 38.33 |
| 10× lower adapter rate, step 25 | 77.82 | 44.35 | 39.26 | 41.75 |
| Original rate + mixup, step 75 | — | — | 39.46 | 40.85 |

- **Balanced training.** The 600-step representation loses 3.28 pp of validation BA versus zero updates, with losses on every split. Training BA rises by 15.78 pp. Changing preprocessing alone (bilinear/BF16 versus the bicubic/FP16 cache) shifts the balanced mean by 0.02 pp.
- **Imbalanced training.** With σ = 0.05 in both stages, shortening training alone does not close the gap to frozen BS (41.79%). Reducing the classifier noise helps when the features stay near the pretrained model. On the heavily adapted features the same reduction hurts.
- **Mixup and the paper’s settings.** At 75 steps, adding first-stage mixup at the original rate gains 0.63 pp on average (−0.85, +1.98, +0.77 across splits). Combining mixup with the paper’s normalized and clipped clouds in both stages and paper CBEN in stage two gives 39.31%, versus 39.46% with mixup alone. This is a sensitivity check within the LoRA setup, with no second-stage mixup.

### Does one noise scale for both stages explain the gap?

I held each archived 600-step encoder fixed and retrained the same cosine classifier at five noise scales. The table shows mean validation BA (%) over three splits × ten draws at ρ = 100. Every classifier used the same initialization and sampler seed within a draw. The frozen cache is a control.

| Stage-one features | No noise | σ = 0.01 | 0.02 | 0.05 | 0.20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen cache | 41.02 | 41.87 | 41.82 | 39.82 | 35.23 |
| σ = 0.02 | 37.56 | 38.42 | 39.14 | 39.53 | 36.62 |
| σ = 0.05 | 37.54 | 38.38 | 38.87 | 39.04 | 36.08 |
| σ = 0.20 | 38.09 | 38.96 | 39.36 | 39.17 | 35.88 |

Separating the scales raises the best fixed mean by 0.39 pp (39.14 → 39.53). Frozen BS averages 42.59%. All these values describe the validation grid. The original study selected σ per draw, so these means do not estimate the test benefit of changing the rule.

The 600-step features fit the training patients much better than they generalize. With σ = 0.02 in both stages, training BA reaches 95.06% vs 81.32% for the same classifier on the frozen cache. Validation BA falls from 41.82% to 39.14% (lower in 28/30 allocations, including a lower mean on every split). The same direction holds at σ = 0.05, with a smaller validation gap (−0.78 pp).

### Restoring normalization, clipping and mixup

Across the same six repeat allocations at ρ = 100, the dominant factor is the **classifier noise strength**. The first-stage fits use 25 updates at an adapter learning rate of 1e−5. All comparisons retain the original sampler unless explicitly indicated. Each row uses a new cosine classifier on fixed features.

| Change from the revised baseline | Validation BA | Paired difference in pp [95% interval] |
| --- | ---: | ---: |
| Revised baseline | 41.44% | — |
| Normalized, clipped clouds at matched strength in both stages + first-stage mixup | 41.41% | −0.03 [−0.12, +0.05] |
| Paper cloud + mixup in stage one, normalized and clipped at matched strength in stage two | 41.45% | +0.002 [−0.13, +0.17] |
| Paper cloud in stage two only | 36.64% | −4.80 [−6.89, −2.59] |
| Paper cloud in both stages + first-stage mixup | 36.61% | −4.84 [−6.90, −2.66] |
| As above with paper CBEN constants | 38.24% | −3.20 [−5.05, −1.22] |

The paper cloud uses the unit multiplier. The matched-strength version scales the normalized and clipped perturbation to preserve the original pre-clipping amplitude. Neither version includes second-stage image mixup. These comparisons concern the cloud and augmentation choices within the revised BRACS setup. They cannot establish generalization to the test set. See `fidelity.json` for all combinations.

## Design

- Use the larger refit with 17 patients per class, 3,213 training patches, all three splits and the original draw assignments. The endpoint is patient-macro balanced accuracy in percent.
- **New encoder fits.** Use draw 0. Keep the exp-41 rank-8 LoRA, empirical sampling, batch size 256, cosine head, logit scale 30, σ = 0.05, AdamW, head learning rate 1e−4, and cosine decay over 600 steps. Stop the trajectory at step 75 and extract at 25 and 75. At ρ = 100, cross adapter learning rate (1e−4 or 1e−5) with mixup (off or on). At ρ = 1, compare learning rates without mixup. Equal counts make all cloud sizes zero.
- **Mixup.** During encoder training only, mix normalized images with a random permutation of the batch and use the same coefficient for one-hot targets. Draw one coefficient per batch from Beta(1,1). Each mixed example gets one vector of cloud draws. This isolates an augmentation choice within our implementation. It does not reproduce every detail of the authors’ training code.
- **Paper settings.** A separate ρ = 100 sensitivity run (`paper_mix`) uses the original learning rate and mixup with the [paper’s normalized log-count gaps and clipped noise](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Long-Tailed_Visual_Recognition_via_Gaussian_Clouded_Logit_Adjustment_CVPR_2022_paper.pdf#page=6) instead of σ = 0.05. At both mixed checkpoints the extra readout called `paper` uses that same cloud rule and CBEN parameters a = 0.999 and b = 0.0009. The encoder, optimizer, budget and cached-feature readout still follow our BRACS study.
- **Controls.** Compare exp-41 bilinear preprocessing and BF16 extraction at zero updates with the existing bicubic/FP16 cache. This measures their combined effect. The 600-step embeddings come from the archived run at the same σ. They have a different initialization history, so only 25 vs 75 steps is a within-trajectory duration comparison. The reference is exp-49’s frozen logistic regression with full inverse-frequency weights at ρ = 100 or ordinary CE at ρ = 1.
- **Readout.** Fix σ = 0.05 for the main pilot comparison. For ρ = 100 also vary stage-two σ independently. The archive grid crosses the three existing stage-one settings with five stage-two settings on all 30 allocations. For the noise-off control, σ = 1e−30 preserves the training loop’s random draw sequence. Keep the same stage-two initialization and sampler seed within each allocation. The validation grid is descriptive and cannot supply an unbiased score for a newly selected recipe.
- **Seeds.** Use exp-52’s adapter and head initialization seeds, the draw number for row and cloud generators, 17000 + draw for the independent mixup generators, and 1000 × split + draw for the stage-two head. The original 600-step initializations are unavailable.
- **Repeat draws.** After inspecting draw 0, lock the conservative 25-step recipe with σ = 0.05 during adaptation and σ = 0.01 during classifier training. Check draws 1 and 2 at ρ = 100 on all splits against the original σ = 0.05 classifier, cached features, the original 600-step features and frozen balanced sampling. These draws change the training sample and class assignment. They share validation patients with the pilot, and the archive analysis already included their 600-step results.

## Reproduction on Hydra

Run from the exp-49 directory. The scripts use the existing exp-40, exp-41, exp-49 and exp-52 code, configs, frozen cache and archived stage-one artifacts. Each submission is independent except for the pilot evaluation, which requires all 21 successful GPU tasks. Check the account queue before submitting.

```bash
out=$(mktemp -d outputs/gcl-audit.XXXXXX)
cp diagnostics/gcl/{screen,evaluate}.{py,sh} "$out/"
sbatch --array=0-20%12 --output="$out/screen-%A-%a.log" "$out/screen.sh" "$out" 0
sbatch --array=0-29%12 --output="$out/eval-%A-%a.log" "$out/evaluate.sh" "$out" archive
```

Once all 21 GPU tasks have finished successfully, run the following command.

```bash
sbatch --array=0-5 --output="$out/eval-%A-%a.log" "$out/evaluate.sh" "$out"
```

For the repeat draws, submit one array per draw. After both succeed, submit the evaluation with the `confirm` argument.

```bash
for draw in 1 2; do
    sbatch --array=21-23 --output="$out/screen-%A-%a.log" "$out/screen.sh" "$out" "$draw"
done
# After all six fits have finished
sbatch --array=0-5 --output="$out/eval-%A-%a.log" "$out/evaluate.sh" "$out" confirm
```

Each JSON stores one allocation. Keys identify the embedding source and checkpoint. The inner `scores` keys are stage-two noise scales. The numeric 0.0 key denotes the noise-off control. Average each fixed setting across the same allocations, giving each split and draw equal weight. Cosine similarity is the mean over validation rows against the frozen feature cache. No model selection or temperature scaling uses test data.

The accompanying `validation.csv` collects these scores. Filter `study` to `pilot`, `repeat` or `archive` before averaging. The archive shares reference rows and original 600-step embeddings with the other groups at the same ratio, split and draw. The frozen logistic reference has no cosine or training score in this export.

The six `original_selected` rows come directly from the exp-41 final-classifier records. For each repeat allocation take the highest `splits.validation.endpoints.patient_macro_balanced_accuracy` across the original three noise settings and multiply by 100. The repeated classifier fits in the other rows use explicit initialization seeds and can differ from these stored runs.

## Reproducing the cloud and mixup comparison

Use the same output directory as for the repeat draws, with the six `slow_confirm` checkpoints available. Copy the updated scripts there, including `fidelity.py`. Fit at ρ = 100 on splits 0–2, draws 1 and 2, using the same seeds, optimizer, 25 updates and conservative learning rate. Each additional encoder uses first-stage mixup. All readouts use cached features without second-stage mixup.

- `slow_confirm` and `raw` denote the revised baseline at each stage. The log-count gaps are unnormalized. The Gaussian standard deviations are 0.05 and 0.01.
- `slow_paper_mix` and `paper_cloud` apply the normalized gap and clipped N(0, 1/9) noise at unit multiplier. The second parameter of N denotes variance. The maximum log-count gap is ln(1730/17) ≈ 4.623. At unit multiplier this corresponds to an unclipped standard deviation of about 0.0721 in the original implementation’s units.
- `slow_matched_mix` and `matched` apply the same normalization and clipping, then multiply by 3 × σ × max(log-count gap). This keeps the original perturbation amplitude up to three standard deviations. The corresponding multipliers are about 0.693 and 0.139. The [authors’ implementation](https://github.com/Keke921/GCLLoss/blob/main/losses.py#L46-L75) also exposes a noise multiplier.
- The sampler stays fixed at the released implementation’s constants, except for `paper_both`, which uses the paper’s CBEN constants with the unit-multiplier cloud.

Submit the fits first, followed by the six readouts after the fits succeed. Run the pooling command once the readouts succeed.

```bash
cp diagnostics/gcl/{screen,evaluate}.{py,sh} diagnostics/gcl/fidelity.py "$out/"
for draw in 1 2; do
    sbatch --array=24-29 --output="$out/screen-%A-%a.log" "$out/screen.sh" "$out" "$draw"
done
# After all twelve encoder fits
sbatch --array=0-5 --output="$out/eval-%A-%a.log" "$out/evaluate.sh" "$out" fidelity
# After all six evaluation jobs
sbatch --output="$out/pool-%j.log" "$out/evaluate.sh" "$out" pool
```

The `fidelity.json` keys pair encoder and classifier settings. Scores are validation patient-macro BA percentages in split-major, draw-minor order. Differences in percentage points are relative to the revised baseline. The pointwise 95% intervals use 10,000 paired replicates with shared Bayesian bootstrap weights per patient across splits and multinomial resampling of the two training draws within each split. The models are fixed. These intervals do not account for prior validation tuning, a new patient partition or retraining on a new cohort.
