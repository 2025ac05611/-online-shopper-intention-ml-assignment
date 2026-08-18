# Online Shopper Purchase Intention — ML Classification & Streamlit App

M.Tech (AIML/DSE) · Machine Learning · Assignment 2

## a. Problem Statement

E-commerce sites see thousands of browsing sessions a day, but only a small
fraction end in a purchase. Predicting *during a session* whether a visitor is
likely to buy allows targeted interventions (discount pop-ups, chat support,
remarketing). This project frames it as a **binary classification** problem:
given 17 attributes of a browsing session, predict whether the session ends in
a transaction (`Revenue` = True/False). Five classifiers are trained, compared
on six evaluation metrics, and served through an interactive Streamlit app.

## b. Dataset Description

**Source:** [UCI ML Repository — Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

| Property | Value |
|---|---|
| Instances | 12,330 sessions (each from a distinct user over 1 year) |
| Features | 17 (10 numerical + 7 categorical) — meets the ≥12 requirement |
| Target | `Revenue` — True (purchase, 1,908 ≈ 15.5%) / False (10,422 ≈ 84.5%) |
| Missing values | None |
| Class balance | Imbalanced (≈ 1 : 5.5) |

**Feature groups**

- **Page activity:** `Administrative`, `Informational`, `ProductRelated` page counts and their `*_Duration` times.
- **Google Analytics signals:** `BounceRates`, `ExitRates`, `PageValues` (avg. value of pages visited — the strongest purchase signal).
- **Temporal:** `SpecialDay` (closeness to occasions like Valentine's Day), `Month`, `Weekend`.
- **Technical/visitor:** `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType` (new/returning/other).

**Preprocessing:** numeric features standardised with `StandardScaler`;
`Month`, `VisitorType`, `Weekend` one-hot encoded — all inside a single
sklearn `Pipeline` per model so the deployed app can consume raw CSV rows.
Stratified 80/20 train/test split (`random_state=42`); the untouched 20%
hold-out is shipped as `test_data.csv`.

## c. GitHub Repository Link

`https://github.com/<your-username>/online-shopper-intention-ml`  ← replace after pushing

```
project-folder/
│-- app.py                          # Streamlit application
│-- requirements.txt
│-- README.md
│-- test_data.csv                   # 20% stratified hold-out (2,466 rows)
│-- online_shoppers_intention.csv   # full dataset
│-- model/
    │-- train_models.py             # training + evaluation script
    │-- metrics.json                # saved evaluation results
    │-- logistic_regression.pkl
    │-- decision_tree.pkl
    │-- knn.pkl
    │-- naive_bayes.pkl
    │-- random_forest.pkl
```

**Live Streamlit App:** `https://<your-app>.streamlit.app`  ← replace after deploying

## d. Models Used — Comparison Table

All models trained on the same 80% split and evaluated on the same 20%
hold-out (2,466 sessions).

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8812 | 0.8876 | 0.7432 | 0.3560 | 0.4814 | 0.4603 |
| Decision Tree | 0.8905 | 0.8713 | 0.6842 | 0.5445 | 0.6064 | 0.5486 |
| kNN | 0.8767 | 0.8330 | 0.7191 | 0.3351 | 0.4571 | 0.4349 |
| Naive Bayes (Gaussian) | 0.6736 | 0.7932 | 0.2937 | 0.7880 | 0.4279 | 0.3234 |
| Random Forest (Ensemble) | **0.9011** | **0.9212** | **0.7447** | 0.5497 | **0.6325** | **0.5857** |

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong accuracy (0.88) and AUC (0.89) but very low recall (0.36): the linear boundary, combined with the 84.5% majority class, makes it conservative — it misses nearly two-thirds of actual buyers. High precision (0.74) means the buyers it does flag are usually correct. |
| Decision Tree | With depth capped at 8 it balances the classes better than the linear model — recall jumps to 0.54 and F1 to 0.61. Its AUC (0.87) trails Logistic Regression slightly, showing single trees produce coarser probability estimates. |
| kNN | Weakest AUC (0.83) of the distance-based/linear group. In 20+ dimensional one-hot-encoded space, distances become less informative (curse of dimensionality), and the majority class dominates the 15-neighbour vote, giving the lowest recall (0.34). |
| Naive Bayes | The outlier: recall is the highest of all models (0.79) but precision collapses to 0.29, dragging accuracy to 0.67. The conditional-independence assumption clearly fails here (e.g., page counts and durations are strongly correlated), so it over-predicts the purchase class. Useful only if catching every potential buyer is worth many false alarms. |
| Random Forest (Ensemble) | Best model on 5 of 6 metrics — accuracy 0.90, AUC 0.92, MCC 0.59. Bagging over 300 trees smooths the single tree's variance while keeping its ability to capture non-linear interactions (e.g., PageValues × Month). Recall (0.55) still reflects the class imbalance but is the best precision/recall trade-off overall. |
| **Overall Winner** | **Random Forest.** Highest accuracy, AUC, precision, F1 and MCC; MCC is the most trustworthy single number under this 1:5.5 class imbalance, and Random Forest leads it by a clear margin. Naive Bayes would only be preferred in a recall-at-all-costs scenario. |

## Streamlit App Features

1. **CSV upload** — upload `test_data.csv` (features + `Revenue` column).
2. **Model selection dropdown** — switch between the five trained pipelines.
3. **Evaluation metrics** — Accuracy, AUC, Precision, Recall, F1, MCC computed live on the uploaded data.
4. **Confusion matrix & classification report** — heatmap plus full per-class report, and a prediction preview table.

## Running Locally

```bash
pip install -r requirements.txt
python model/train_models.py   # retrain (optional — .pkl files are committed)
streamlit run app.py
```
