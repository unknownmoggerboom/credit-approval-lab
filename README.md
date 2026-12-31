# Credit Approval Lab

A reproducible study of historical credit card approvals using regularized logistic
regression, with a browser simulator for fictional profiles. The study uses the
[UCI Credit Approval dataset](https://doi.org/10.24432/C5FS30) and builds on the
problem posed by [DataCamp's Predicting Credit Card Approvals](https://www.datacamp.com/projects/1908).

**Does tuning help?** Fixed logistic regression scored 0.892 average precision on the holdout, compared with 0.891 after tuning. The difference was too small to establish a benefit from the search.

[Run the simulator](#run-the-simulator) · [Training](approval_lab/train.py) · [Evaluation](approval_lab/evaluation.py) · [Metrics](reports/metrics.json)

![Precision–recall and ROC curves on the holdout, with the cutoff sweep on development data](reports/evaluation.png)

## What the experiment found

| Model | Holdout AP ↑ | ROC AUC ↑ | Brier ↓ |
| --- | ---: | ---: | ---: |
| Class-prior baseline | 0.445 | 0.500 | 0.247 |
| Fixed logistic regression | 0.892 | 0.919 | 0.115 |
| GridSearchCV logistic regression | 0.891 | 0.918 | 0.119 |

The tuned model clearly outperformed the class prior on this split. The paired
95% bootstrap interval for its AP difference versus fixed logistic regression
was **−0.0062 to +0.0052**, so this test did not establish a benefit from tuning.
Moving from 0.50 to the selected cutoff of **0.65** reduced false positives from
22 to 18 and increased false negatives from 7 to 12. The illustrative total error
cost fell from 51 to 48.

[Research report](reports/findings.md) · [Full metrics](reports/metrics.json) ·
[Research protocol](docs/protocol.md) · [Data and attribution](data/README.md)

## Run the simulator

With [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12:

```sh
uv sync --locked --python 3.12
uv run --locked python -m approval_lab.train
uv run --locked waitress-serve --listen=127.0.0.1:3000 --call approval_lab.web:create_app
```

Open [localhost:3000](http://localhost:3000). Load a fictional profile, edit any
of the 15 fields, and score it. The cutoff slider shows how the same estimate
can yield different simulated outcomes. The readout shows the four largest
signed contributions on the log-odds scale.

The trainer uses the frozen dataset in the repository. It writes a local model
to `artifacts/model.joblib` and the evaluation to `reports/`. Load only artifacts
you trained locally or obtained from a trusted source because joblib can execute
code during deserialization.

### Prediction API

`POST /api/predict` accepts a JSON object keyed by A1–A15. Omitted fields and
`null` values are imputed. At least one field is required. The response includes
the score, trained cutoff, simulated label, intercept, individual field
contributions and imputed fields. Input errors return a JSON message with HTTP 400.

```sh
curl -sS http://localhost:3000/api/predict \
  -H 'Content-Type: application/json' \
  --data '{"A2":29.5,"A9":"t","A11":3,"A14":160}'
```

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

## Scope

This is a research demo. The anonymized data hides variable definitions,
collection dates, decision timing and protected attributes. The target is a
historical approval label. The scores cannot establish creditworthiness,
fairness, present-day generalization, or reasons suitable for adverse action.
Use fictional inputs.
