"""Run the frozen evaluation protocol and write a local scoring artifact."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from .data import DATA_DIGEST, FEATURES, ROOT, load_data
from .evaluation import choose_cutoff, operating_point, ranking, uncertainty
from .model import GRID, SEED, logistic_pipeline

ARTIFACT = ROOT / "artifacts" / "model.joblib"
REPORTS = ROOT / "reports"


def grid_search() -> GridSearchCV:
    return GridSearchCV(
        logistic_pipeline(),
        GRID,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1),
        error_score="raise",
    )


def stress_test(pipeline, features, labels, scores, cutoff) -> list[dict]:
    baseline = ranking(labels, scores)["average_precision"]
    results = []
    for field in FEATURES:
        masked = pipeline.predict_proba(features.assign(**{field: np.nan}))[:, 1]
        results.append(
            {
                "field": field,
                "ap_delta": ranking(labels, masked)["average_precision"] - baseline,
                "decision_changes": int(np.count_nonzero((masked >= cutoff) != (scores >= cutoff))),
                "mean_score_shift": float(np.mean(np.abs(masked - scores))),
            }
        )
    return sorted(results, key=lambda result: result["ap_delta"])


def fit() -> tuple[dict, np.ndarray, np.ndarray, list[dict]]:
    x, y = load_data()
    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=SEED
    )
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 2)
    dev_scores = cross_val_predict(grid_search(), x_dev, y_dev, cv=outer, method="predict_proba")[
        :, 1
    ]
    cutoff, sweep = choose_cutoff(y_dev, dev_scores)

    search = grid_search().fit(x_dev, y_dev)
    pipeline = search.best_estimator_
    fixed = logistic_pipeline().fit(x_dev, y_dev)
    prior = DummyClassifier(strategy="prior").fit(x_dev, y_dev)
    scores = pipeline.predict_proba(x_test)[:, 1]
    fixed_scores = fixed.predict_proba(x_test)[:, 1]
    prior_scores = prior.predict_proba(x_test)[:, 1]
    raw_grid = search.cv_results_
    report = {
        "data": {
            "sha256": DATA_DIGEST,
            "rows": len(x),
            "positives": int(y.sum()),
            "missing_rows": int(x.isna().any(axis=1).sum()),
            "missing_by_field": {field: int(x[field].isna().sum()) for field in FEATURES},
            "development_rows": len(x_dev),
            "test_rows": len(x_test),
            "test_positives": int(y_test.sum()),
        },
        "seed": SEED,
        "scikit_learn": sklearn.__version__,
        "selection": {
            "best_parameters": search.best_params_,
            "mean_cv_ap": float(search.best_score_),
            "grid": [
                {"parameters": p, "mean_ap": float(mean), "std_ap": float(std)}
                for p, mean, std in zip(
                    raw_grid["params"],
                    raw_grid["mean_test_score"],
                    raw_grid["std_test_score"],
                    strict=True,
                )
            ],
            "threshold_development": operating_point(y_dev, dev_scores, cutoff),
        },
        "holdout": {
            "prior": ranking(y_test, prior_scores),
            "fixed_logistic": ranking(y_test, fixed_scores),
            "tuned_logistic": ranking(y_test, scores),
            "intervals_95": uncertainty(y_test, scores, fixed_scores, SEED + 3),
            "at_default": operating_point(y_test, scores, 0.50),
            "at_selected": operating_point(y_test, scores, cutoff),
            "masked_fields": stress_test(pipeline, x_test, y_test, scores, cutoff),
        },
    }
    bundle = {"version": 1, "model": pipeline, "report": report}
    return bundle, y_test.to_numpy(), scores, sweep


def save_figure(path: Path, y, scores, sweep, cutoff: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5), layout="constrained")
    color = "#304ab4"
    recall_curve = precision_recall_curve(y, scores)
    axes[0].step(recall_curve[1], recall_curve[0], where="post", color=color)
    axes[0].axhline(y.mean(), color="#6a7585", linestyle=":", label="Class prevalence")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Holdout precision–recall")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fpr, tpr, _ = roc_curve(y, scores)
    axes[1].plot(fpr, tpr, color=color)
    axes[1].plot([0, 1], [0, 1], color="#6a7585", linestyle=":")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Holdout ROC")
    axes[2].plot([p["cutoff"] for p in sweep], [p["cost"] for p in sweep], color=color)
    axes[2].axvline(cutoff, color="#a53c22", linestyle=":", label=f"Selected {cutoff:.2f}")
    axes[2].set(xlabel="Cutoff", ylabel="Error cost (2 FP + FN)", title="Development cutoff sweep")
    axes[2].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args()

    bundle, labels, scores, sweep = fit()
    report = bundle["report"]
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    cutoff = report["holdout"]["at_selected"]["cutoff"]
    save_figure(args.reports / "evaluation.png", labels, scores, sweep, cutoff)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.artifact.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        joblib.dump(bundle, pending, compress=3)
        pending.replace(args.artifact)
    finally:
        pending.unlink(missing_ok=True)

    result = report["holdout"]["tuned_logistic"]
    print(f"Holdout AP {result['average_precision']:.3f} | ROC AUC {result['roc_auc']:.3f}")
    print(f"Cutoff {cutoff:.2f} | Artifact {args.artifact} | Reports {args.reports}")


if __name__ == "__main__":
    main()
