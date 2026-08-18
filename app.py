"""
Streamlit demo — Online Shopper Purchase Intention classifiers.

Upload the held-out test CSV, pick one of the five trained models, and the app
reports the six required evaluation metrics, the confusion matrix and the full
classification report for that model on your uploaded data.
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
TARGET_COL = "Revenue"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest.pkl",
}


@st.cache_resource
def load_pipeline(fname: str):
    return joblib.load(os.path.join(MODEL_DIR, fname))


def prepare_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split uploaded CSV into features / target with app-consistent dtypes."""
    if TARGET_COL not in raw.columns:
        st.error(f"Uploaded CSV must contain the '{TARGET_COL}' target column.")
        st.stop()
    frame = raw.copy()
    frame[TARGET_COL] = (
        frame[TARGET_COL].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    )
    frame["Weekend"] = frame["Weekend"].astype(str)
    return frame.drop(columns=[TARGET_COL]), frame[TARGET_COL]


st.set_page_config(page_title="Shopper Intention Classifier", page_icon="🛒", layout="wide")
st.title("🛒 Online Shopper Purchase Intention — Model Explorer")
st.caption(
    "UCI Online Shoppers Purchasing Intention dataset · 12,330 sessions · "
    "17 features · target: did the session end in a purchase (Revenue)?"
)

with st.sidebar:
    st.header("1 · Upload test data")
    uploaded = st.file_uploader(
        "Upload test_data.csv (features + Revenue column)", type=["csv"]
    )
    st.header("2 · Choose a model")
    model_name = st.selectbox("Classifier", list(MODEL_FILES.keys()))
    st.markdown("---")
    st.markdown(
        "Models were trained on an 80% stratified split; upload the provided "
        "`test_data.csv` (the untouched 20% hold-out) for a fair evaluation."
    )

if uploaded is None:
    st.info("⬅️ Upload `test_data.csv` from the repository to evaluate the models.")
    st.stop()

X_test, y_test = prepare_frame(pd.read_csv(uploaded))
pipe = load_pipeline(MODEL_FILES[model_name])

y_pred = pipe.predict(X_test)
y_proba = pipe.predict_proba(X_test)[:, 1]

st.subheader(f"Results — {model_name}")
st.write(f"Evaluated on **{len(y_test):,}** uploaded sessions.")

# --- Six required metrics -------------------------------------------------
metric_values = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "AUC": roc_auc_score(y_test, y_proba),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1 Score": f1_score(y_test, y_pred),
    "MCC": matthews_corrcoef(y_test, y_pred),
}
cols = st.columns(6)
for col, (label, val) in zip(cols, metric_values.items()):
    col.metric(label, f"{val:.4f}")

left, right = st.columns(2)

# --- Confusion matrix -----------------------------------------------------
with left:
    st.markdown("#### Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens", cbar=False,
        xticklabels=["No Purchase", "Purchase"],
        yticklabels=["No Purchase", "Purchase"], ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# --- Classification report ------------------------------------------------
with right:
    st.markdown("#### Classification Report")
    report = classification_report(
        y_test, y_pred, target_names=["No Purchase", "Purchase"], output_dict=True
    )
    st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

# --- Prediction preview ---------------------------------------------------
with st.expander("Preview predictions on uploaded rows"):
    preview = X_test.head(25).copy()
    preview["Actual"] = y_test.head(25).map({0: "No Purchase", 1: "Purchase"}).values
    preview["Predicted"] = np.where(y_pred[:25] == 1, "Purchase", "No Purchase")
    preview["P(Purchase)"] = y_proba[:25].round(3)
    st.dataframe(preview, use_container_width=True)
