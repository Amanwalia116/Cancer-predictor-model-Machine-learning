
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
DATA_CSV = BASE / "data" / "breast_cancer.csv"
MODEL_PATH = BASE / "model" / "model.pkl"  # single pickle: model + metadata

# %% Create the CSV if it is missing (Kaggle "Breast Cancer Wisconsin (Diagnostic)" data)
# To use YOUR OWN Kaggle CSV: drop it in data/, then change DATA_CSV, TARGET and FEATURES below.
if not DATA_CSV.exists():
    from sklearn.datasets import load_breast_cancer

    raw = load_breast_cancer(as_frame=True).frame
    raw["diagnosis"] = raw["target"].map({0: "M", 1: "B"})  # 0 = malignant, 1 = benign
    raw.drop(columns="target").to_csv(DATA_CSV, index=False)

df = pd.read_csv(DATA_CSV)
print("Shape:", df.shape)
print(df["diagnosis"].value_counts())

# %% Choose features (8 easy-to-fill measurements) and target
FEATURES = {
    "mean radius": "Mean Radius",
    "mean texture": "Mean Texture",
    "mean perimeter": "Mean Perimeter",
    "mean area": "Mean Area",
    "mean smoothness": "Mean Smoothness",
    "mean compactness": "Mean Compactness",
    "mean concavity": "Mean Concavity",
    "mean symmetry": "Mean Symmetry",
}
X = df[list(FEATURES)]
y = (df["diagnosis"] == "M").astype(int)  # 1 = Malignant, 0 = Benign
print("Missing values:", int(X.isnull().sum().sum()))

# %% Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# %% Compare models with 5-fold cross-validation
candidates = {
    "Logistic Regression": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]),
    "Random Forest": Pipeline([("scale", StandardScaler()), ("clf", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=42))]),
}
scores = {}
for name, pipe in candidates.items():
    scores[name] = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1").mean()
    print(f"{name:20s} CV F1 = {scores[name]:.4f}")

best_name = max(scores, key=scores.get)
model = candidates[best_name].fit(X_train, y_train)
print("Best model:", best_name)

#  Evaluate on the held-out test set
pred = model.predict(X_test)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "accuracy": round(accuracy_score(y_test, pred), 4),
    "precision": round(precision_score(y_test, pred), 4),
    "recall": round(recall_score(y_test, pred), 4),
    "f1": round(f1_score(y_test, pred), 4),
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
}
print(metrics)

# Feature importance (works for both model types)
clf = model.named_steps["clf"]
if hasattr(clf, "feature_importances_"):
    raw_imp = clf.feature_importances_
else:
    raw_imp = abs(clf.coef_[0])
importance = {f: round(float(v / raw_imp.sum()), 4) for f, v in zip(FEATURES, raw_imp)}

#  Save model + metadata together in ONE pickle file used by the web app
ranges = {
    f: {
        "label": label,
        "min": round(float(X[f].min()), 4),
        "max": round(float(X[f].max()), 4),
        "mean": round(float(X[f].mean()), 4),
        "benign_mean": round(float(X[y == 0][f].mean()), 4),
        "malignant_mean": round(float(X[y == 1][f].mean()), 4),
    }
    for f, label in FEATURES.items()
}
meta = {
    "model_name": best_name,
    "rows": int(len(df)),
    "features": list(FEATURES),
    "ranges": ranges,
    "metrics": metrics,
    "importance": importance,
}
MODEL_PATH.parent.mkdir(exist_ok=True)
with MODEL_PATH.open("wb") as fh:
    pickle.dump({"model": model, "meta": meta}, fh)
print("Saved ->", MODEL_PATH)
