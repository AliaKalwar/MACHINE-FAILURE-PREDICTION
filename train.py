# Machine failure prediction - AI4I 2020 dataset
# Run with:  python train.py
# It writes model.joblib, metrics.json, results_table.csv, error_analysis.csv and eda/*.png

# %% Imports and settings
import io
import json
import os
import urllib.request
import zipfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import BASE_NUM, CAT, NUM, add_features

SEED = 42
DATA_PATH = "data/ai4i2020.csv"
DATA_URL = ("https://archive.ics.uci.edu/static/public/601/"
            "ai4i+2020+predictive+maintenance+dataset.zip")
os.makedirs("data", exist_ok=True)
os.makedirs("eda", exist_ok=True)

# %% Load the data
if not os.path.exists(DATA_PATH):
    print("Downloading dataset from UCI...")
    raw = urllib.request.urlopen(DATA_URL).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with open(DATA_PATH, "wb") as f:
            f.write(z.read(name))

df = pd.read_csv(DATA_PATH)
df = df.rename(columns={
    "Type": "type",
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "failure",
})
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print(df["failure"].value_counts())

# %% Leakage audit
# UDI and Product ID are only identifiers. TWF, HDF, PWF, OSF and RNF say WHY a
# machine failed, so they are only known after the failure. None of them is used.
flags = ["TWF", "HDF", "PWF", "OSF", "RNF"]
any_flag = df[flags].sum(axis=1) > 0
print(pd.crosstab(any_flag, df["failure"], rownames=["any failure-mode flag"]))

# %% EDA plots
fig, ax = plt.subplots(figsize=(4, 3))
df["failure"].value_counts().plot(kind="bar", ax=ax, color=["#4c78a8", "#e45756"])
ax.set_title("Class distribution")
ax.set_xticklabels(["No failure", "Failure"], rotation=0)
plt.tight_layout()
plt.savefig("eda/class_distribution.png", dpi=130)
plt.close()

fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for ax, col in zip(axes.ravel(), BASE_NUM):
    ax.hist(df.loc[df.failure == 0, col], bins=30, alpha=0.6, density=True, label="no failure")
    ax.hist(df.loc[df.failure == 1, col], bins=30, alpha=0.6, density=True, label="failure")
    ax.set_title(col)
axes[0, 0].legend()
axes[1, 2].axis("off")
plt.tight_layout()
plt.savefig("eda/feature_distributions.png", dpi=130)
plt.close()

corr = df[BASE_NUM + ["failure"]].corr()
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)))
ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im)
ax.set_title("Correlation")
plt.tight_layout()
plt.savefig("eda/correlation.png", dpi=130)
plt.close()

# %% Features and train/test split
X = add_features(df[CAT + BASE_NUM])
y = df["failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Failure rate train / test:", round(y_train.mean(), 4), round(y_test.mean(), 4))


def make_pre(num_cols):
    # encoding and scaling live inside the pipeline, so they are fitted
    # on the training data only (also inside every CV fold)
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), num_cols),
    ])


def evaluate(model, name):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


# %% Baseline
baseline = Pipeline([("pre", make_pre(NUM)),
                     ("clf", DummyClassifier(strategy="most_frequent"))])
baseline.fit(X_train, y_train)
results = [evaluate(baseline, "Majority-class baseline")]

# %% Train and tune the three models (cross-validation on the training set only)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
specs = {
    "Logistic Regression": (
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
        {"clf__C": [0.01, 0.1, 1, 10]}),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        {"clf__max_depth": [3, 5, 7, 10], "clf__min_samples_leaf": [5, 20]}),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", n_estimators=150,
                               random_state=SEED, n_jobs=-1),
        {"clf__max_depth": [6, 10], "clf__min_samples_leaf": [3, 10]}),
}

fitted, cv_scores, best_params = {}, {}, {}
for name, (clf, grid) in specs.items():
    pipe = Pipeline([("pre", make_pre(NUM)), ("clf", clf)])
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    fitted[name] = search.best_estimator_
    cv_scores[name] = search.best_score_
    best_params[name] = search.best_params_
    r = evaluate(search.best_estimator_, name)
    r["best_params"] = search.best_params_
    r["cv_f1"] = search.best_score_
    results.append(r)
    print(name, search.best_params_, "CV F1 =", round(search.best_score_, 3))

# the default model in the app is picked by CV score, not by test score
best_name = max(cv_scores, key=cv_scores.get)
print("Selected by CV F1:", best_name)

# %% Results table
table = pd.DataFrame([{k: r[k] for k in
                       ("model", "accuracy", "precision", "recall", "f1", "roc_auc")}
                      for r in results]).round(3)
print(table.to_string(index=False))
table.to_csv("results_table.csv", index=False)

# %% Do the extra features help? (Random Forest with and without them)
rf_params = {k.replace("clf__", ""): v for k, v in best_params["Random Forest"].items()}
raw_rf = Pipeline([("pre", make_pre(BASE_NUM)),
                   ("clf", RandomForestClassifier(class_weight="balanced", n_estimators=150,
                                                  random_state=SEED, n_jobs=-1, **rf_params))])
raw_rf.fit(X_train, y_train)
f1_raw = f1_score(y_test, raw_rf.predict(X_test))
f1_all = [r["f1"] for r in results if r["model"] == "Random Forest"][0]
print("Random Forest F1 with the 5 original numeric features:", round(f1_raw, 3))
print("Random Forest F1 with the 3 extra features added     :", round(f1_all, 3))

# %% Feature importance (Random Forest)
rf = fitted["Random Forest"]
names = list(rf.named_steps["pre"].get_feature_names_out())
importance = sorted(zip(names, rf.named_steps["clf"].feature_importances_.tolist()),
                    key=lambda t: -t[1])
for n, v in importance:
    print(f"{n:22s} {v:.3f}")

# %% Error analysis
best = fitted[best_name]
pred = best.predict(X_test)
proba = best.predict_proba(X_test)[:, 1]
err = X_test[CAT + BASE_NUM].copy()
err["actual"] = y_test.values
err["predicted"] = pred
err["failure_probability"] = proba.round(3)
err = err[err.actual != err.predicted]
err["error_type"] = np.where(err.actual == 1, "missed failure", "false alarm")
err = err.join(df[flags])      # only for understanding the mistakes, never used to train
err.to_csv("error_analysis.csv")
print(len(err), "wrong predictions")
print(err.head(10).to_string())

# %% Save everything the website needs
metrics = {
    "best_model": best_name,
    "results": results,
    "feature_importance": importance,
    "ablation": {"original_features": f1_raw, "with_extra_features": f1_all},
    "ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].mean())]
               for c in BASE_NUM},
    "dataset": {"rows": int(len(df)), "failures": int(y.sum()),
                "failure_rate": float(y.mean()),
                "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
joblib.dump({"models": fitted, "best": best_name}, "model.joblib", compress=3)
print("Saved model.joblib and metrics.json")
