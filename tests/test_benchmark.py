"""Contract checks for the benchmark and the simulator's scoring path."""

import json
from math import exp
from pathlib import Path

import joblib
import numpy as np
import pytest

from approval_lab.data import FEATURES, ROOT, load_data
from approval_lab.evaluation import choose_cutoff
from approval_lab.train import fit
from approval_lab.web import PRESETS, create_app


@pytest.fixture(scope="module")
def experiment():
    bundle, _, _, _ = fit()
    return bundle


@pytest.fixture()
def client(experiment, monkeypatch, tmp_path: Path):
    path = tmp_path / "model.joblib"
    joblib.dump(experiment, path)
    monkeypatch.setenv("APPROVAL_MODEL", str(path))
    return create_app().test_client()


def test_frozen_dataset_schema():
    features, labels = load_data()
    assert tuple(features.columns) == FEATURES
    assert (len(features), int(labels.sum()), int(features.isna().any(axis=1).sum())) == (
        690,
        307,
        37,
    )


def test_threshold_cost_and_tie_breaking():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.7])
    cutoff, sweep = choose_cutoff(labels, probabilities)
    assert cutoff == 0.70
    assert sweep[70]["cost"] == 1
    assert (sweep[70]["fp"], sweep[70]["fn"]) == (0, 1)


def test_training_reproduces_committed_headline_metrics(experiment):
    actual = experiment["report"]
    published = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert actual["data"] == published["data"]
    actual_selection = actual["selection"]
    expected_selection = published["selection"]
    assert actual_selection["best_parameters"] == expected_selection["best_parameters"]
    assert actual_selection["mean_cv_ap"] == pytest.approx(expected_selection["mean_cv_ap"])
    assert actual["holdout"]["tuned_logistic"] == pytest.approx(
        published["holdout"]["tuned_logistic"]
    )
    assert actual["holdout"]["at_selected"] == published["holdout"]["at_selected"]


def test_serving_and_explanations_reconstruct_probability(client):
    assert client.get("/").status_code == 200
    assert client.get("/healthz").json == {"status": "ready"}
    assert client.get("/research/metrics.json").status_code == 200
    response = client.post("/api/predict", json=PRESETS["Missing fields"])
    assert response.status_code == 200
    payload = response.json
    assert response.headers["Cache-Control"] == "no-store"
    assert payload["missing"] == ["A2", "A6", "A14"]
    assert {part["field"] for part in payload["contributions"]} == set(FEATURES)
    log_odds = payload["intercept"] + sum(part["log_odds"] for part in payload["contributions"])
    assert payload["probability"] == pytest.approx(1 / (1 + exp(-log_odds)))


@pytest.mark.parametrize("record", [{}, {"A2": True}, {"A1": "new"}, {"A16": "+"}, ["A1"]])
def test_invalid_prediction_inputs_return_json(client, record):
    response = client.post("/api/predict", json=record)
    assert response.status_code == 400
    assert response.json["error"]
