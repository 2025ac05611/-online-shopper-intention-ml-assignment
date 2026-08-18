"""
Train five classification models on the UCI Online Shoppers Purchasing
Intention dataset and persist the fitted pipelines + evaluation metrics.

Dataset : https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
Target  : Revenue (True = session ended in a purchase)

Run from the project root:
    python model/train_models.py
"""

import json
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TARGET_COL = "Revenue"
CATEGORICAL_COLS = ["Month", "VisitorType", "Weekend"]


def build_preprocessor(feature_frame: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric session features, one-hot encode the categorical ones."""
    numeric_cols = [c for c in feature_frame.columns if c not in CATEGORICAL_COLS]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )


def candidate_models() -> dict:
    """The five classifiers required by the assignment."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
        "kNN": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }


def score_model(fitted_pipe: Pipeline, X_te: pd.DataFrame, y_te: pd.Series) -> dict:
    """Compute the six required evaluation metrics on the held-out split."""
    preds = fitted_pipe.predict(X_te)
    proba = fitted_pipe.predict_proba(X_te)[:, 1]
    return {
        "Accuracy": round(accuracy_score(y_te, preds), 4),
        "AUC": round(roc_auc_score(y_te, proba), 4),
        "Precision": round(precision_score(y_te, preds), 4),
        "Recall": round(recall_score(y_te, preds), 4),
        "F1": round(f1_score(y_te, preds), 4),
        "MCC": round(matthews_corrcoef(y_te, preds), 4),
    }


def main() -> None:
    df = pd.read_csv(os.path.join(ROOT, "online_shoppers_intention.csv"))
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    df["Weekend"] = df["Weekend"].astype(str)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Persist the raw held-out split; this is the file users upload in the app.
    test_out = X_te.copy()
    test_out[TARGET_COL] = y_te
    test_out.to_csv(os.path.join(ROOT, "test_data.csv"), index=False)

    all_metrics = {}
    for name, clf in candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
        pipe.fit(X_tr, y_tr)
        all_metrics[name] = score_model(pipe, X_te, y_te)

        slug = name.lower().replace(" ", "_")
        joblib.dump(pipe, os.path.join(HERE, f"{slug}.pkl"))
        print(f"{name:20s} {all_metrics[name]}")

    with open(os.path.join(HERE, "metrics.json"), "w") as fh:
        json.dump(all_metrics, fh, indent=2)
    print("\nSaved pipelines + metrics.json to model/")


if __name__ == "__main__":
    main()
