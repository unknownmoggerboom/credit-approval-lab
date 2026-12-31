# Research protocol

**Question.** How well can regularized logistic regression reproduce historical
credit card approval labels on the UCI Credit Approval benchmark?

The deliverable is a reproducible benchmark and an interactive research demo.
Users can inspect held-out performance and score fictional records in the
dataset's original anonymous feature space.

| Stage | Procedure | Acceptance evidence |
| --- | --- | --- |
| Data | Freeze the original UCI snapshot and parse its 15 features and binary label | Check the digest, schema, label counts and uniqueness of feature rows |
| Selection | Reserve a 25% stratified test set, use 5-fold GridSearchCV on development data | Save the candidate results and scoring rule |
| Threshold | Build nested out-of-fold development scores and minimize illustrative cost | Record the threshold objective and compare with 0.50 on holdout |
| Evaluation | Compare against prior-only and fixed logistic baselines | Report AP, ROC AUC, Brier score, confusion counts and bootstrap uncertainty |
| Stress test | Mask each feature separately on held-out records | Rank the effects on AP and decision changes |
| Demo | Use the trained pipeline for scoring and display additive feature contributions | Verify input validation, score parity, desktop and mobile interactions |
| Delivery | Run locked CI, then publish through a feature branch and PR | Confirm the checks and merged revision |

## Decisions frozen before fitting

- Use one row per application and the original label orientation (`+` = historical approval).
- Retain A1–A15 because the archive does not disclose reliable feature meanings or timing.
- Perform median imputation and scaling for numeric columns, mode imputation
  and unknown-safe one-hot encoding for categoricals. Fit each transform within each fold.
- Select by average precision (AP). Compare unweighted and balanced losses
  because positives account for about 45% of records.
- Test a hypothetical cost of 2 units per false positive and 1 per false
  negative. Search thresholds 0.00–1.00 in steps of 0.01 on nested out-of-fold
  probabilities. Resolve tied costs with the higher cutoff.
- Bootstrap held-out records within class, keeping the split and fitted model
  fixed. Report test-sample uncertainty conditional on that fit and prevalence.
- Keep the demo local or private. Historical labels cannot establish creditworthiness,
  present-day generalization, fairness, or legally actionable reasons.
