# ============================================================
#  Heart Disease Classifier
#  Main Model      : XGBoost
#  Baseline        : Logistic Regression (scikit-learn)
#  Interpretability: SHAP
# ============================================================
# Install dependencies (run once):
#   pip install xgboost shap scikit-learn pandas matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
import xgboost as xgb
import shap

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
train_df = pd.read_csv("heart_train.csv")
test_df  = pd.read_csv("heart_test.csv")

TARGET = "HeartDisease"

# ─────────────────────────────────────────────
# 2. PREPROCESSING  (label-encode categoricals)
# ─────────────────────────────────────────────
cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train_df[col], test_df[col]])   # fit on all known labels
    le.fit(combined)
    train_df[col] = le.transform(train_df[col])
    test_df[col]  = le.transform(test_df[col])
    encoders[col] = le

feature_cols = [c for c in train_df.columns if c != TARGET]

X_train = train_df[feature_cols]
y_train = train_df[TARGET]
X_test  = test_df[feature_cols]
y_test  = test_df[TARGET]

print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
print(f"Class balance (train) — 0: {(y_train==0).sum()}  1: {(y_train==1).sum()}\n")

# ─────────────────────────────────────────────
# 3. BASELINE — Logistic Regression
# ─────────────────────────────────────────────
print("=" * 50)
print("BASELINE: Logistic Regression")
print("=" * 50)

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)

lr_preds  = lr.predict(X_test)
lr_proba  = lr.predict_proba(X_test)[:, 1]
lr_acc    = accuracy_score(y_test, lr_preds)
lr_auc    = roc_auc_score(y_test, lr_proba)

print(f"Accuracy : {lr_acc:.4f}")
print(f"ROC-AUC  : {lr_auc:.4f}")
print(classification_report(y_test, lr_preds, target_names=["No Disease", "Disease"]))

# ─────────────────────────────────────────────
# 4. MAIN MODEL — XGBoost
# ─────────────────────────────────────────────
print("=" * 50)
print("MAIN MODEL: XGBoost")
print("=" * 50)

xgb_model = xgb.XGBClassifier(
    n_estimators     = 200,
    max_depth        = 4,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    use_label_encoder= False,
    eval_metric      = "logloss",
    random_state     = 42
)

xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50
)

xgb_preds = xgb_model.predict(X_test)
xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
xgb_acc   = accuracy_score(y_test, xgb_preds)
xgb_auc   = roc_auc_score(y_test, xgb_proba)

print(f"\nAccuracy : {xgb_acc:.4f}")
print(f"ROC-AUC  : {xgb_auc:.4f}")
print(classification_report(y_test, xgb_preds, target_names=["No Disease", "Disease"]))

# ─────────────────────────────────────────────
# 5. MODEL COMPARISON SUMMARY
# ─────────────────────────────────────────────
print("=" * 50)
print("MODEL COMPARISON")
print("=" * 50)
comparison = pd.DataFrame({
    "Model"    : ["Logistic Regression", "XGBoost"],
    "Accuracy" : [round(lr_acc, 4), round(xgb_acc, 4)],
    "ROC-AUC"  : [round(lr_auc, 4), round(xgb_auc, 4)],
})
print(comparison.to_string(index=False))

# ─────────────────────────────────────────────
# 6. CONFUSION MATRICES
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, preds, title in zip(
    axes,
    [lr_preds, xgb_preds],
    ["Logistic Regression", "XGBoost"]
):
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"]).plot(ax=ax)
    ax.set_title(title)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()   # ← changed from plt.close()

# ─────────────────────────────────────────────
# 7. SHAP
# ─────────────────────────────────────────────
explainer   = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# Beeswarm
plt.figure()
shap.summary_plot(shap_values, X_test, feature_names=feature_cols, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
plt.close()   # ← changed from plt.close()

# Bar chart
plt.figure()
shap.summary_plot(shap_values, X_test, feature_names=feature_cols,
                  plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_bar.png", dpi=150)
plt.close()   # ← changed from plt.close()

# Waterfall
shap_explanation = explainer(X_test)
plt.figure()
shap.plots.waterfall(shap_explanation[0], show=False)
plt.tight_layout()
plt.savefig("shap_waterfall_sample0.png", dpi=150)
plt.close()   # ← changed from 

print("All plots saved!")
import joblib

# Save
joblib.dump(xgb_model, "xgboost_heart_model.pkl")
joblib.dump(lr, "logistic_regression_heart_model.pkl")

# Load later
model = joblib.load("xgboost_heart_model.pkl")

train_heart_model.py
save_models_snippet.py
