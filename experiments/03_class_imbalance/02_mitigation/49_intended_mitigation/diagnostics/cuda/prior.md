# CUDA with an added class-prior correction

**Correcting the class prior does not close CUDA's gap to balanced sampling. At most strengths the same training without augmentation gains more.**

The exp-49 report names CUDA's unchanged class prior as a plausible but untested cause of its gap. This check subtracts strength × log(training class share) from the stored test logits of the locked CUDA runs at class ratio 100 and of their matched AdamW cross-entropy (CE). Nothing is refitted. All 30 shards per dataset and the exp-49 bootstrap (10,000 replicates) are used. The uncorrected CUDA and balanced sampling values reproduce `analysis.json`.

Share of the damage recovered, against the logistic CE:

| Strength | BRACS, CUDA | BRACS, matched CE | TCGA-UT, CUDA | TCGA-UT, matched CE |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.23 | 0.01 | −0.12 | −0.26 |
| 0.25 | 0.28 | 0.17 | 0.13 | 0.17 |
| 0.5 | 0.29 | 0.30 | 0.23 | 0.45 |
| 0.75 | 0.21 | 0.39 | 0.16 | 0.58 |
| 1 | 0.06 | 0.41 | −0.06 | 0.53 |
| Balanced sampling | 0.58 | | 0.79 | |

- **Gap to balanced sampling:** at CUDA's best strength (0.5) it stays 2.59 points [1.06, 4.25] below on BRACS and 1.55 points [1.00, 2.12] below on TCGA-UT.
- **CUDA against matched CE:** the uncorrected gain of 2.03 (BRACS) and 0.38 points (TCGA-UT) turns into a loss of 3.12 [1.55, 4.75] and 1.60 points [0.76, 2.54] at strength 1.
- **Overcorrection:** at strength 1, CUDA's head recall falls from 48.9% to 21.8% on BRACS and from 77.2% to 66.3% on TCGA-UT. This suggests that CUDA already shifts decisions away from frequent classes.
- **Exposure:** the rarest third of classes supplies 1.7% (BRACS) and 3.3% (TCGA-UT) of CUDA's training rows.

**Limits.** Strength 1 was fixed before any result. The other strengths were added after the BRACS result at 1. The sweep reads test scores and selects nothing, because exp-49 stored no validation logits, so the best strength of each curve is an optimistic bound. The correction is post hoc. CUDA trained with a rebalanced loss, as in its paper, was not tested.

Run from the exp-49 directory on Hydra: `sbatch -p cpu-5h -o logs/cuda-prior/%x-%j.log diagnostics/cuda/prior.sh <dataset> logs/cuda-prior/<dataset>.json`. The JSON files here are copies of those outputs (jobs 5579089 and 5579090).
