"""Metrics, operating-point selection and conditional bootstrap intervals."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

FALSE_POSITIVE_COST = 2
FALSE_NEGATIVE_COST = 1


def operating_point(y, scores, cutoff: float) -> dict:
    decisions = scores >= cutoff
    tn, fp, fn, tp = map(int, confusion_matrix(y, decisions, labels=[0, 1]).ravel())
    return {
        "cutoff": cutoff,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": float(precision_score(y, decisions, zero_division=0)),
        "recall": float(recall_score(y, decisions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, decisions)),
        "cost": error_cost(fp, fn),
    }


def error_cost(fp: int, fn: int) -> int:
    return FALSE_POSITIVE_COST * fp + FALSE_NEGATIVE_COST * fn


def choose_cutoff(y, scores) -> tuple[float, list[dict]]:
    sweep = [operating_point(y, scores, i / 100) for i in range(101)]
    best = min(sweep, key=lambda point: (point["cost"], -point["cutoff"]))
    return best["cutoff"], sweep


def ranking(y, scores) -> dict:
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
    }


def uncertainty(y, scores, baseline, seed: int, draws: int = 2000) -> dict:
    """Pair bootstrap resamples by test row and hold the class counts fixed."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    samples = []
    for _ in range(draws):
        indices = np.concatenate([rng.choice(group, size=len(group)) for group in groups])
        target = y[indices]
        ap = average_precision_score(target, scores[indices])
        auc = roc_auc_score(target, scores[indices])
        delta = ap - average_precision_score(target, baseline[indices])
        samples.append((ap, auc, delta))

    bounds = np.quantile(samples, [0.025, 0.975], axis=0).T
    return {
        "draws": draws,
        "average_precision": bounds[0].tolist(),
        "roc_auc": bounds[1].tolist(),
        "ap_delta_vs_fixed_logistic": bounds[2].tolist(),
    }
