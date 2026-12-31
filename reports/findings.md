# Credit Approval Lab — benchmark findings

The experiment measures reproduction of historical approval labels on a
single stratified UCI split. It makes two comparisons: whether logistic
regression adds signal over class prevalence, and whether grid search improves
on fixed, unweighted logistic regression with the same preprocessing.

## Cohort and selection

The snapshot has 690 rows, including 307 approvals (44.5%) and 37 records with
at least one missing field. All feature vectors are unique. The split uses seed
2026 and reserves 173 rows (77 approvals) for testing. The other 517 rows
support model and cutoff selection.

Numeric features are median-imputed and standardized. Categorical features
are mode-imputed and one-hot encoded, with unseen categories represented by
zeros for that field. The transformations fit within each training fold.
The grid compares seven values of `C` with and without balanced class weighting.
Five-fold mean average precision (AP) selects `C=1.0` and
`class_weight=balanced` (CV AP 0.9216). The final pipeline fits the full
development split.

## Holdout results

| Estimator | AP | ROC AUC | Brier |
| --- | ---: | ---: | ---: |
| Development class prior | 0.4451 | 0.5000 | 0.2470 |
| Fixed logistic, `C=1.0`, unweighted | 0.8916 | 0.9194 | 0.1152 |
| Tuned logistic | 0.8908 | 0.9184 | 0.1186 |

Tuned AP was 0.4457 points above the prior baseline. Its 95% percentile
bootstrap intervals were [0.8281, 0.9470] for AP and [0.8765, 0.9571] for
ROC AUC, using 2,000 class-stratified test resamples. The paired AP difference
between tuned and fixed logistic was −0.0008, with a 95% interval of
[−0.0062, +0.0052]. The fixed model had a lower Brier score on this split.
The results do not demonstrate an advantage from grid search or class weighting.
These intervals hold the fitted models, test split and class counts fixed.

### Operating point

The selected cutoff comes from a separate five-fold outer loop. Each outer
fold refits the inner grid on the other four folds. Threshold search uses the
resulting out-of-fold scores and assigns two cost units to false approvals and
one to false rejections. These are hypothetical weights.

| Cutoff | TN | FP | FN | TP | Precision | Recall | Balanced accuracy | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 74 | 22 | 7 | 70 | 0.761 | 0.909 | 0.840 | 51 |
| 0.65 | 78 | 18 | 12 | 65 | 0.783 | 0.844 | 0.828 | 48 |

The selected cutoff traded five additional false rejections for four fewer
false approvals. That exchange lowered the cost under these particular
weights while reducing recall and balanced accuracy.

### Missing-field stress test

Each feature was masked across the holdout in turn. The frozen preprocessing
imputed the values before scoring. Masking A9 produced the largest AP drop
(−0.0774) and flipped 41 of 173 decisions at 0.65. Masking A15 reduced AP by
0.0375 and flipped two decisions. This suggests that effects on ranking and
changes at a specific cutoff can diverge. The fields are anonymous, so their
names cannot identify mechanisms or establish whether they were available
when the decisions were made.

[Evaluation figure](evaluation.png) · [Full metrics and grid](metrics.json)

## Interpretation limits

The raw logistic estimates, especially with class weighting, have no external
calibration guarantee. The split is random because the archive provides no
usable event dates. Unobserved dependencies, feature timing or historical
selection can affect the apparent performance. The benchmark has no reliable
demographic attributes and cannot establish fairness. The coefficients and
local contributions describe the fitted model and cannot support causal
claims or actionable adverse-action reasons.
