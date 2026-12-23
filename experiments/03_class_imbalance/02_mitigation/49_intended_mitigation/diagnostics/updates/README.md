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
