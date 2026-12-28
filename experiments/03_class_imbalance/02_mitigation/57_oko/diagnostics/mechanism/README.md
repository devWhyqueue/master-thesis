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
