"""Simple Flask app: loads model.pkl and predicts benign / malignant."""
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "model.pkl"

app = Flask(__name__)


def load_bundle():
    """Open model.pkl. If it is missing or broken, train the model again."""
    try:
        with MODEL_PATH.open("rb") as f:
            return pickle.load(f)
    except Exception:
        subprocess.run([sys.executable, str(BASE / "train_model.py")], check=True)
        with MODEL_PATH.open("rb") as f:
            return pickle.load(f)


bundle = load_bundle()
model = bundle["model"]  # trained model
meta = bundle["meta"]    # features, ranges, metrics (stored inside the .pkl)
FEATURES = meta["features"]


@app.route("/", methods=["GET", "POST"])
def home():
    result, error, values = None, None, {}

    if request.method == "POST":
        values = {f: request.form.get(f, "") for f in FEATURES}
        try:
            numbers = [float(values[f]) for f in FEATURES]
            frame = pd.DataFrame([numbers], columns=FEATURES)
            prob = float(model.predict_proba(frame)[0][1])  # malignant probability
            result = {
                "label": "Malignant" if prob >= 0.5 else "Benign",
                "malignant": round(prob * 100, 1),
                "benign": round((1 - prob) * 100, 1),
            }
        except ValueError:
            error = "Please fill every field with a valid number."

    return render_template("index.html", meta=meta, result=result, error=error, values=values)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
