"""Serve the research simulator from a locally trained artifact."""

import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory

from .data import CATEGORIES, FEATURES, NUMERIC, ROOT, record_frame
from .model import explain

ARTIFACT = ROOT / "artifacts" / "model.joblib"
PRESETS = {
    "Profile A": {
        "A1": "b",
        "A2": 29.5,
        "A3": 4.25,
        "A4": "u",
        "A5": "g",
        "A6": "q",
        "A7": "v",
        "A8": 1.5,
        "A9": "t",
        "A10": "t",
        "A11": 3,
        "A12": "f",
        "A13": "g",
        "A14": 160,
        "A15": 240,
    },
    "Profile B": {
        "A1": "a",
        "A2": 23.5,
        "A3": 0.6,
        "A4": "y",
        "A5": "p",
        "A6": "c",
        "A7": "h",
        "A8": 0.25,
        "A9": "f",
        "A10": "f",
        "A11": 0,
        "A12": "f",
        "A13": "g",
        "A14": 90,
        "A15": 15,
    },
    "Missing fields": {
        "A1": "b",
        "A2": None,
        "A3": 1.75,
        "A4": "u",
        "A5": "g",
        "A6": None,
        "A7": "v",
        "A8": 1.0,
        "A9": "t",
        "A10": "f",
        "A11": 0,
        "A12": "t",
        "A13": "g",
        "A14": None,
        "A15": 60,
    },
}


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024
    path = Path(os.environ.get("APPROVAL_MODEL", ARTIFACT))
    if not path.is_file():
        raise SystemExit("Train the model first: uv run --locked python -m approval_lab.train")
    bundle = joblib.load(path)
    if bundle.get("version") != 1:
        raise SystemExit("Unsupported model artifact. Retrain with the current code.")
    report = bundle["report"]
    pipeline = bundle["model"]
    cutoff = report["holdout"]["at_selected"]["cutoff"]

    def score(record: dict) -> dict:
        frame = record_frame(record)
        probability = float(pipeline.predict_proba(frame)[0, 1])
        intercept, contributions = explain(pipeline, frame)
        return {
            "probability": probability,
            "cutoff": cutoff,
            "outcome": "approval" if probability >= cutoff else "rejection",
            "intercept": intercept,
            "contributions": [
                {"field": field, "log_odds": value}
                for field, value in sorted(contributions.items(), key=lambda row: -abs(row[1]))
            ],
            "missing": [field for field in FEATURES if record.get(field) is None],
        }

    @app.get("/")
    def home():
        return render_template(
            "index.html",
            fields=FEATURES,
            numeric=NUMERIC,
            categories=CATEGORIES,
            presets=PRESETS,
            initial=score(next(iter(PRESETS.values()))),
            report=report,
            cutoff=cutoff,
        )

    @app.post("/api/predict")
    def predict():
        record = request.get_json(silent=True)
        if not isinstance(record, dict):
            return jsonify(error="Send a JSON object with A1–A15 fields."), 400
        try:
            return jsonify(score(record))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Request exceeds the 8 KiB limit."), 413

    @app.get("/healthz")
    def health():
        return jsonify(status="ready")

    @app.get("/research/<any(metrics.json,evaluation.png):filename>")
    def research(filename):
        directory = os.environ.get("APPROVAL_REPORTS", ROOT / "reports")
        return send_from_directory(directory, filename)

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "base-uri 'none'; frame-ancestors 'self'; form-action 'self'"
        )
        if request.path == "/api/predict":
            response.headers["Cache-Control"] = "no-store"
        return response

    return app
