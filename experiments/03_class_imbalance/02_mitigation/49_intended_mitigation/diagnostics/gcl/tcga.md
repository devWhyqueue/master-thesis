# Two-stage GCL on TCGA-UT

This exploratory diagnostic compares two adaptation schedules at ρ = 100. It uses the 30-class Virchow2 design from exp-49 with 32,400 training patches per allocation. Scores are validation patient-macro balanced accuracy (BA) in percent. All differences are percentage points. No test images, predictions or scores enter the diagnostic.

**The BRACS revision did not improve TCGA-UT accuracy on the repeat draws after adapting the schedule to TCGA-UT.** With 150 updates and weaker classifier noise, revised GCL averaged 73.75% against 73.74% for the original. It used one sixteenth of the encoder updates (150 versus 2,400 per fit). That reduction applies to the updates alone. Validation feature extraction still processes every patch. The results support keeping the original test estimate. See the [per-allocation scores](tcga_validation.csv).

## Pilot on draw 0

The direct transfer from BRACS lost 0.50 points against the original GCL on average, with losses on every split. Increasing adaptation to 150 updates brought the difference to +0.10 points at the same classifier σ = 0.01. The best mean among the revised GCL settings was 73.56% at 150 updates and σ = 0.005. Its differences from the original were −0.03, +1.09 and +0.17 points. The mean advantage of 0.41 points depended largely on split 1.

| Features for the new cosine head | σ = 0 | 0.005 | 0.01 | 0.02 | 0.05 | Mean feature cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 72.81 | 72.85 | 72.59 | 71.46 | 67.87 | 1.000 |
| GCL, 25 updates | 72.95 | 72.93 | 72.65 | 71.54 | 68.05 | 0.996 |
| GCL, 150 updates | 73.48 | 73.56 | 73.25 | 72.14 | 68.86 | 0.751 |
| CE, 150 updates (control) | 73.97 | 74.04 | 73.85 | 72.97 | 70.09 | 0.749 |

Original GCL reached 73.15%, frozen balanced sampling (BS) 73.62% and LoRA cRT 74.71%. On the very same CE features, the highest mean for the cosine head (74.04%) fell 0.67 points below the balanced logistic readout of cRT. This comparison includes differences in optimizer, classifier, sampling, regularization and noise. The CE control uses a different first-stage loss from GCL.

## Repeat draws

The pilot selected the 150-update schedule with classifier σ = 0.005 for comparison on draws 1 and 2 in each split. The same patients form each split's validation partition across draws. The six allocations check sensitivity to the training draw. They do not give an independent test estimate. The other classifier settings are diagnostics and were not used to reselect the candidate.

| Method | Mean BA | Revised GCL minus method | Revised GCL wins |
| --- | ---: | ---: | ---: |
| Revised GCL | 73.75 | — | — |
| Original two-stage GCL | 73.74 | +0.01 | 3/6 |
| Frozen BS | 73.93 | −0.19 | 1/6 |
| LoRA cRT | 74.86 | −1.11 | 0/6 |

Differences use unrounded scores. Against original GCL, the paired differences ranged from −0.95 to +0.81 points. The near-zero mean gives little reason to expect the gain seen on BRACS and does not establish equivalence. With the 150-update GCL features held fixed, turning the classifier cloud off gave 73.63%, using σ = 0.01 gave 73.65%, and sharing the first stage's σ = 0.05 gave 70.90%. Weakening the classifier cloud helps compared with strong noise, but the original method already selected a weak shared σ (0.01 in 17 and 0.02 in 13 of the 30 exp-49 allocations). The new runs cover only ρ = 100, so they cannot separate a generic change in accuracy from imbalance-specific recovery.

## Design

On draw 0 of each of the three splits, compare the following settings. The main comparison uses the exp-55 classifier setting σ = 0.01 for both schedules.

| Setting | LoRA updates | Initial adapter learning rate | Cosine schedule length |
| --- | ---: | ---: | ---: |
| Frozen cache | 0 | — | — |
| CE features from LoRA cRT (exp-54 control) | 150 | 0.0001 | 1,200 |
| BRACS transfer (exp-55) | 25 | 0.00001 | 600 |
| TCGA-UT schedule (exp-53/54) | 150 | 0.0001 | 1,200 |

Both GCL schedules use the same exp-49 diagnostic loss as the revised BRACS run. The first stage uses empirical sampling, a cosine head with scale 30 and learning rate 0.0001, image and target mixup with a uniform mixing coefficient, and a normalized, clipped Gaussian cloud with matched σ = 0.05. Each second-stage head starts afresh and uses the released CBEN sampler constants, 200 updates, no mixup and no inference noise. The normalized cloud and mixup follow [Li et al., section 4.2](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_Long-Tailed_Visual_Recognition_via_Gaussian_Clouded_Logit_Adjustment_CVPR_2022_paper.pdf). The schedules and separate noise multipliers are adaptations. The matched multiplier 3σ log(4798/48) is about 0.691 in stage one, 0.138 for the BRACS classifier and 0.069 for the repeat candidate.

The classifier sweep holds each representation, its initialization seed for the new head and the row sampler seed fixed. The σ = 0 control removes only the second-stage cloud. The frozen and CE controls use cached embeddings, so their contrasts with the GCL encoders also include preprocessing and precision differences. The CE control gives the new cosine head exactly the same features as the exp-54 logistic readout, allowing a direct comparison. The feature cosine is relative to the frozen cache on validation rows.

The original two-stage GCL uses 2,400 updates. Its reference score is the largest stored exp-43 GCL2 validation BA per allocation over shared σ in {0.01, 0.02, 0.05, 0.2}. Frozen BS uses the larger exp-49 validation score over the two reweighting powers. LoRA cRT uses exp-54's 150-update CE encoder and balanced logistic readout. The comparisons are descriptive. Validation selected the original settings and informed the choice of the 150-update schedule.

## Reproduction on Hydra

From the exp-49 directory, use an empty shared output directory. Each task index is 3 × draw + split. Run one frozen task on cpu-test before the remaining tasks.

```bash
out=outputs/gcl-tcga-validation
mkdir -p "$out"
cp diagnostics/gcl/{screen.py,evaluate.py,tcga.py,tcga.sh} "$out/"
sbatch --partition=cpu-test --array=0 --output="$out/frozen-%A-%a.log" "$out/tcga.sh" "$out" frozen
sbatch --partition=cpu-2h --array=1-2 --output="$out/frozen-%A-%a.log" "$out/tcga.sh" "$out" frozen
sbatch --partition=cpu-2h --array=0-2 --output="$out/ce150-%A-%a.log" "$out/tcga.sh" "$out" ce150
for mode in bracs tcga; do
    sbatch --partition=gpu-2h --gpus=1 --constraint='40gb|80gb|h100|h200|blackwell' \
        --array=0-2 --output="$out/$mode-%A-%a.log" "$out/tcga.sh" "$out" "$mode"
done
sbatch --partition=gpu-2h --gpus=1 --constraint='40gb|80gb|h100|h200|blackwell' \
    --array=3-8 --output="$out/tcga-%A-%a.log" "$out/tcga.sh" "$out" tcga
```

Each JSON file contains one schedule and allocation. Average each fixed classifier noise setting over the same allocations, weighting every split and draw equally. Repeated reference values across schedules count only once.
