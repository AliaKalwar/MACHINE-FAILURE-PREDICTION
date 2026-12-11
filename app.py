import base64
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import add_features

BASE = os.path.dirname(os.path.abspath(__file__))

bundle = joblib.load(os.path.join(BASE, "model.joblib"))
with open(os.path.join(BASE, "metrics.json")) as f:
    metrics = json.load(f)

MODELS = bundle["models"]
BEST = bundle["best"]

# eda plots are read once and embedded in the Data page
images = {}
for name in ["class_distribution", "feature_distributions", "correlation"]:
    path = os.path.join(BASE, "eda", name + ".png")
    if os.path.exists(path):
        with open(path, "rb") as f:
            images[name] = base64.b64encode(f.read()).decode()

app = Flask(__name__)


def read_input(data):
    ranges = metrics["ranges"]
    row = {}
    t = str(data.get("type", "")).upper()
    if t not in ("L", "M", "H"):
        raise ValueError("Type must be L, M or H")
    row["type"] = t
    for col, (lo, hi, _) in ranges.items():
        try:
            value = float(data.get(col))
        except (TypeError, ValueError):
            raise ValueError(f"{col} must be a number")
        if not (lo * 0.5 <= value <= hi * 1.5):
            raise ValueError(f"{col} is out of range (data range {lo:.1f} to {hi:.1f})")
        row[col] = value
    return add_features(pd.DataFrame([row]))


@app.route("/")
def home():
    return render_template("index.html", m=metrics)


@app.route("/predict")
def predict_page():
    return render_template("predict.html", m=metrics, best=BEST)


@app.route("/compare")
def compare():
    return render_template("compare.html", m=metrics)


@app.route("/data")
def data_page():
    return render_template("data.html", m=metrics, img=images)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        X = read_input(request.get_json(force=True))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    out = {}
    for name, model in MODELS.items():
        out[name] = {"probability": round(float(model.predict_proba(X)[0, 1]), 4),
                     "label": int(model.predict(X)[0])}
    return jsonify({"best": BEST, "predictions": out})


if __name__ == "__main__":
    app.run(debug=True)
