# ============================================================
#  heart_model_final.py
#  Combines:
#  1. Feature Engineering (5 new features)
#  2. Ensemble Voting Classifier (XGBoost + LR + Random Forest)
#  3. Self-Improving (retrains with every confirmed diagnosis)
# ============================================================
# pip install xgboost scikit-learn pandas joblib

import os
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import xgboost as xgb

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
NEW_DATA_FILE  = "new_patient_data.csv"
MODEL_DIR      = "models/"
RETRAIN_EVERY  = 5       # retrain after every 5 confirmed entries

cat_cols     = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
base_features= ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
                "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina",
                "Oldpeak", "ST_Slope"]
feature_cols = base_features + [
    "AgeGroup", "HighCholesterol", "HighBP", "HREfficiency", "ChestExerciseRisk",
    "BPAgeIndex", "HeartPerfRatio", "MetabolicRisk", "ExerciseStressIndex"
]

# ─────────────────────────────────────────────
# 1. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def add_features(df):
    df = df.copy()

    # Original 5 features
    df["AgeGroup"]          = pd.cut(df["Age"],
                                     bins=[0, 40, 55, 120],
                                     labels=[0, 1, 2]).astype(int)
    df["HighCholesterol"]   = (df["Cholesterol"] > 240).astype(int)
    df["HighBP"]            = (df["RestingBP"] > 130).astype(int)
    df["HREfficiency"]      = df["MaxHR"] / (220 - df["Age"])
    df["ChestExerciseRisk"] = df["ChestPainType"] * df["ExerciseAngina"]

    # NEW 1: Blood Pressure-Age Index (BPAI)
    # Measures how abnormal BP is for the patient's age.
    # Young patients with high BP are disproportionately at risk.
    df["BPAgeIndex"]        = df["RestingBP"] / (0.5 * df["Age"] + 80)

    # NEW 2: Heart Performance Ratio (HPR)
    # How well the heart responds during exercise vs age-predicted max.
    # Below 0.75 = under-performing; above 0.90 = excellent
    df["HeartPerfRatio"]    = df["MaxHR"] / (220 - df["Age"])

    # NEW 3: Metabolic Risk Score (MRS)
    # Combines cholesterol, blood pressure, and blood sugar into
    # a single normalised metabolic burden score (0-1 scale).
    chol_norm = (df["Cholesterol"].clip(100, 400) - 100) / 300
    bp_norm   = (df["RestingBP"].clip(80, 200)    -  80) / 120
    bs_flag   = df["FastingBS"]
    df["MetabolicRisk"]     = (chol_norm * 0.4 + bp_norm * 0.4 + bs_flag * 0.2)

    # NEW 4: Exercise Stress Index (ESI)
    angina_flag  = df["ExerciseAngina"].astype(float)
    oldpeak_norm = (df["Oldpeak"].clip(0, 6)) / 6
    hr_eff       = df["MaxHR"] / (220 - df["Age"])
    hr_gap_norm  = (1.0 - hr_eff).clip(0, 1)
    df["ExerciseStressIndex"] = (angina_flag * 0.40 + oldpeak_norm * 0.35 + hr_gap_norm * 0.25)

    return df

# ─────────────────────────────────────────────
# 2. TRAIN / RETRAIN ALL MODELS
# ─────────────────────────────────────────────
def train_models(X, y):
    print("  Training XGBoost...")
    new_xgb = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss", random_state=42
    )
    new_xgb.fit(X, y)

    print("  Training Logistic Regression...")
    new_lr = LogisticRegression(max_iter=1000, random_state=42)
    new_lr.fit(X, y)

    print("  Training Random Forest...")
    new_rf = RandomForestClassifier(n_estimators=200, random_state=42)
    new_rf.fit(X, y)

    print("  Building Ensemble...")
    new_ensemble = VotingClassifier(
        estimators=[("xgb", new_xgb), ("lr", new_lr), ("rf", new_rf)],
        voting="soft"
    )
    new_ensemble.fit(X, y)

    return new_xgb, new_lr, new_rf, new_ensemble

# ─────────────────────────────────────────────
# 3. INITIAL TRAINING FROM CSV FILES
# ─────────────────────────────────────────────
def initial_train():
    print("\n" + "=" * 55)
    print("  INITIAL TRAINING")
    print("=" * 55)

    train_df = pd.read_csv("heart_train.csv")
    test_df  = pd.read_csv("heart_test.csv")

    # Encode
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        le.fit(pd.concat([train_df[col], test_df[col]]))
        train_df[col] = le.transform(train_df[col])
        test_df[col]  = le.transform(test_df[col])
        encoders[col] = le

    # Feature engineering
    train_df = add_features(train_df)
    test_df  = add_features(test_df)

    X_train = train_df[feature_cols]
    y_train = train_df["HeartDisease"]
    X_test  = test_df[feature_cols]
    y_test  = test_df["HeartDisease"]

    print(f"  Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    print(f"  Features: {len(feature_cols)} (11 original + 5 engineered)\n")

    # Train
    xgb_m, lr_m, rf_m, ens_m = train_models(X_train, y_train)

    # Evaluate on test set
    print("\n" + "─" * 55)
    print("  INITIAL ACCURACY ON TEST SET")
    print("─" * 55)
    results = []
    for name, model in [("Logistic Regression", lr_m),
                        ("XGBoost",             xgb_m),
                        ("Ensemble (All 3) ✅", ens_m)]:
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        acc   = accuracy_score(y_test, preds)
        auc   = roc_auc_score(y_test, proba)
        results.append({"Model": name, "Accuracy": round(acc, 4), "ROC-AUC": round(auc, 4)})

    print(pd.DataFrame(results).to_string(index=False))

    # Confusion matrix
    ens_preds = ens_m.predict(X_test)
    xgb_preds = xgb_m.predict(X_test)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, preds, title in zip(axes,
                                 [xgb_preds, ens_preds],
                                 ["XGBoost", "Ensemble (Best)"]):
        cm = confusion_matrix(y_test, preds)
        ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"]).plot(ax=ax)
        ax.set_title(title)
    plt.suptitle("Initial Model Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig("initial_results.png", dpi=150)
    plt.close()
    print("\n  Saved: initial_results.png")

    # Save everything
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(xgb_m,   f"{MODEL_DIR}xgboost_heart_model.pkl")
    joblib.dump(lr_m,    f"{MODEL_DIR}logistic_regression_heart_model.pkl")
    joblib.dump(rf_m,    f"{MODEL_DIR}random_forest_heart_model.pkl")
    joblib.dump(ens_m,   f"{MODEL_DIR}ensemble_model.pkl")
    joblib.dump(encoders,f"{MODEL_DIR}encoders.pkl")
    print("  ✅ All models saved to models/\n")

    return xgb_m, lr_m, rf_m, ens_m, encoders

# ─────────────────────────────────────────────
# 4. LOAD SAVED MODELS
# ─────────────────────────────────────────────
def load_models():
    xgb_m  = joblib.load(f"{MODEL_DIR}xgboost_heart_model.pkl")
    lr_m   = joblib.load(f"{MODEL_DIR}logistic_regression_heart_model.pkl")
    rf_m   = joblib.load(f"{MODEL_DIR}random_forest_heart_model.pkl")
    ens_m  = joblib.load(f"{MODEL_DIR}ensemble_model.pkl")
    encs   = joblib.load(f"{MODEL_DIR}encoders.pkl")
    return xgb_m, lr_m, rf_m, ens_m, encs

# ─────────────────────────────────────────────
# 5. HELPER — validated input
# ─────────────────────────────────────────────
def ask(prompt, valid_type=float, valid_options=None, valid_range=None):
    while True:
        try:
            value = input(prompt).strip()
            if valid_options:
                value_upper   = value.upper()
                options_upper = [v.upper() for v in valid_options]
                if value_upper not in options_upper:
                    print(f"  ⚠️  Please enter one of: {valid_options}\n")
                    continue
                value = next(v for v in valid_options if v.upper() == value_upper)
            else:
                value = valid_type(value)
                if valid_range:
                    lo, hi = valid_range
                    if not (lo <= value <= hi):
                        print(f"  ⚠️  Enter a number between {lo} and {hi}\n")
                        continue
            return value
        except ValueError:
            print(f"  ⚠️  Invalid input. Please try again.\n")

def section(title):
    print("\n" + "─" * 52)
    print(f"  {title}")
    print("─" * 52)

# ─────────────────────────────────────────────
# 6. PATIENT-FRIENDLY INPUT COLLECTION
# ─────────────────────────────────────────────
def collect_inputs():
    print("\n" + "=" * 52)
    print("       ❤️   HEART HEALTH CHECK")
    print("=" * 52)
    print("\n  We'll ask 11 simple questions. Every term")
    print("  is explained clearly before you answer.\n")

    data = {}

    section("1️⃣  Your Age")
    data["Age"] = ask("  Age (years): ", int, valid_range=(1, 120))

    section("2️⃣  Biological Sex")
    data["Sex"] = ask("  Sex (M / F): ", valid_options=["M", "F"])

    section("3️⃣  Chest Pain Type")
    print("  ATA = Chest tightness during activity, goes away at rest")
    print("  NAP = Chest pain unrelated to heart (sharp/stabbing)")
    print("  ASY = No chest pain at all")
    print("  TA  = Classic heart chest pain (squeezing/pressure)")
    data["ChestPainType"] = ask("  Type (ATA/NAP/ASY/TA): ",
                                valid_options=["ATA", "NAP", "ASY", "TA"])

    section("4️⃣  Resting Blood Pressure")
    print("  The first number in your BP reading (e.g. 120 from '120/80')")
    print("  Normal: 90-120 | High: above 130")
    data["RestingBP"] = ask("  BP (mm Hg): ", int, valid_range=(50, 250))

    section("5️⃣  Cholesterol")
    print("  Total cholesterol from blood test. Enter 0 if unknown.")
    print("  Healthy: <200 | Borderline: 200-239 | High: 240+")
    data["Cholesterol"] = ask("  Cholesterol (mg/dL): ", int, valid_range=(0, 700))

    section("6️⃣  Fasting Blood Sugar")
    print("  Was your fasting blood sugar above 120 mg/dL?")
    data["FastingBS"] = int(ask("  (1 = Yes / 0 = No): ", valid_options=["1", "0"]))

    section("7️⃣  Resting ECG")
    print("  Normal = Normal ECG result")
    print("  ST     = Report mentions 'ST-T wave abnormality'")
    print("  LVH    = Report mentions 'Left Ventricular Hypertrophy'")
    print("  (Choose Normal if you've never had an ECG)")
    data["RestingECG"] = ask("  ECG (Normal/ST/LVH): ",
                             valid_options=["Normal", "ST", "LVH"])

    section("8️⃣  Maximum Heart Rate")
    print("  Highest heart rate during exercise.")
    print(f"  Quick estimate: 220 minus your age")
    data["MaxHR"] = ask("  Max HR (bpm): ", int, valid_range=(60, 220))

    section("9️⃣  Chest Pain During Exercise")
    print("  Do you get chest pain/tightness during physical activity?")
    data["ExerciseAngina"] = ask("  (Y = Yes / N = No): ",
                                 valid_options=["Y", "N"])

    section("🔟  ST Depression (Oldpeak)")
    print("  A number from your stress test report.")
    print("  Normal: 0.0-1.0 | Mild: 1.0-2.0 | High: 2.0+")
    print("  (Enter 0 if you've never had a stress test)")
    data["Oldpeak"] = ask("  Oldpeak value: ", float, valid_range=(0.0, 10.0))

    section("1️⃣1️⃣  ST Slope")
    print("  The direction of the ECG line during peak exercise:")
    print("  Up   = Line goes upward   (usually good)")
    print("  Flat = Line stays flat    (mild concern)")
    print("  Down = Line goes downward (worth investigating)")
    print("  (Choose Flat if you've never had a stress test)")
    data["ST_Slope"] = ask("  Slope (Up/Flat/Down): ",
                           valid_options=["Up", "Flat", "Down"])

    return data

# ─────────────────────────────────────────────
# 7. CARDIAC STRESS INDEX (CSI)
#    A weighted clinical score (0–100) computed
#    from the patient's raw inputs BEFORE encoding.
#    It adjusts the final displayed risk probability.
# ─────────────────────────────────────────────
def compute_csi(data):
    """
    Cardiac Stress Index (CSI) — scored out of 100.
    Each factor contributes a weighted score based on
    clinical significance. The CSI then nudges the
    model's average probability up or down by up to ±10%.

    Factors & max points:
      Age risk            →  15 pts
      Blood pressure      →  15 pts
      Cholesterol         →  15 pts
      Chest pain type     →  15 pts
      ST Depression       →  15 pts
      ST Slope            →  10 pts
      Exercise angina     →  10 pts
      Fasting blood sugar →   5 pts
    Total                 → 100 pts
    """
    score = 0

    # Age risk (15 pts)
    age = data["Age"]
    if age >= 65:
        score += 15
    elif age >= 55:
        score += 10
    elif age >= 45:
        score += 5
    elif age >= 35:
        score += 2

    # Blood pressure (15 pts)
    bp = data["RestingBP"]
    if bp >= 160:
        score += 15
    elif bp >= 140:
        score += 10
    elif bp >= 130:
        score += 6
    elif bp >= 120:
        score += 2

    # Cholesterol (15 pts)
    chol = data["Cholesterol"]
    if chol >= 300:
        score += 15
    elif chol >= 240:
        score += 10
    elif chol >= 200:
        score += 5
    elif chol == 0:
        score += 3   # unknown is mildly flagged

    # Chest pain type (15 pts)
    cpt = data["ChestPainType"]
    cpt_scores = {"ASY": 15, "TA": 10, "NAP": 4, "ATA": 2}
    score += cpt_scores.get(cpt, 0)

    # ST Depression / Oldpeak (15 pts)
    op = data["Oldpeak"]
    if op >= 3.0:
        score += 15
    elif op >= 2.0:
        score += 10
    elif op >= 1.0:
        score += 6
    elif op >= 0.5:
        score += 2

    # ST Slope (10 pts)
    slope = data["ST_Slope"]
    slope_scores = {"Down": 10, "Flat": 6, "Up": 1}
    score += slope_scores.get(slope, 0)

    # Exercise Angina (10 pts)
    if data["ExerciseAngina"] == "Y":
        score += 10

    # Fasting Blood Sugar (5 pts)
    if data["FastingBS"] == 1:
        score += 5

    return min(score, 100)   # cap at 100


def csi_label(csi):
    if csi >= 75:
        return "🔴 CRITICAL", "Seek immediate cardiac evaluation."
    elif csi >= 55:
        return "🟠 HIGH",     "Schedule a doctor's appointment soon."
    elif csi >= 35:
        return "🟡 MODERATE", "Discuss with your doctor at next visit."
    elif csi >= 15:
        return "🟢 LOW",      "Maintain a heart-healthy lifestyle."
    else:
        return "🟢 MINIMAL",  "No significant cardiac stress detected."


# ─────────────────────────────────────────────
# BLOOD PRESSURE–AGE INDEX  (BPAI)
# ─────────────────────────────────────────────
def compute_bpai(data):
    """
    BPAI = RestingBP / (0.5 * Age + 80)
    Normal ~1.0. Above 1.2 = elevated concern; above 1.4 = high risk.
    Returns: (score 0-100, label, interpretation)
    """
    bpai = data["RestingBP"] / (0.5 * data["Age"] + 80)
    score = round(bpai * 50, 1)   # scale to 0-100 for display
    if bpai >= 1.4:
        return score, "🔴 HIGH",     bpai, "BP is critically high for your age."
    elif bpai >= 1.2:
        return score, "🟠 ELEVATED", bpai, "BP is above normal for your age."
    elif bpai >= 1.0:
        return score, "🟡 BORDERLINE",bpai,"BP is at the upper limit for your age."
    else:
        return score, "🟢 NORMAL",   bpai, "BP is appropriate for your age."


# ─────────────────────────────────────────────
# HEART PERFORMANCE RATIO  (HPR)
# ─────────────────────────────────────────────
def compute_hpr(data):
    """
    HPR = MaxHR / (220 - Age)
    Measures how hard the heart can work relative to its age-predicted max.
    Low HPR = heart not responding well to exercise (cardiac concern).
    Returns: (score 0-100, label, raw ratio, interpretation)
    """
    hpr = data["MaxHR"] / (220 - data["Age"])
    score = round(hpr * 100, 1)
    if hpr >= 0.90:
        return score, "🟢 EXCELLENT", hpr, "Heart responds very well to exercise."
    elif hpr >= 0.80:
        return score, "🟢 GOOD",      hpr, "Heart performance is within normal range."
    elif hpr >= 0.70:
        return score, "🟡 MODERATE",  hpr, "Heart performance is slightly reduced."
    elif hpr >= 0.60:
        return score, "🟠 LOW",       hpr, "Heart is not reaching expected exercise HR."
    else:
        return score, "🔴 POOR",      hpr, "Significantly reduced heart performance."


# ─────────────────────────────────────────────
# METABOLIC RISK SCORE  (MRS)
# ─────────────────────────────────────────────
def compute_mrs(data):
    """
    MRS combines cholesterol, blood pressure, and fasting blood sugar
    into a single 0-100 metabolic burden score.
    Weights: Cholesterol 40% | BP 40% | Blood Sugar 20%
    Returns: (score 0-100, label, interpretation)
    """
    chol = data["Cholesterol"]
    bp   = data["RestingBP"]
    bs   = data["FastingBS"]

    chol_norm  = (min(max(chol, 100), 400) - 100) / 300
    bp_norm    = (min(max(bp,    80), 200) -  80) / 120
    mrs        = (chol_norm * 0.4 + bp_norm * 0.4 + bs * 0.2)
    score      = round(mrs * 100, 1)

    if score >= 70:
        return score, "🔴 HIGH",     "High metabolic burden — significant risk factor."
    elif score >= 50:
        return score, "🟠 ELEVATED", "Elevated metabolic risk — monitor closely."
    elif score >= 30:
        return score, "🟡 MODERATE", "Moderate metabolic load — room for improvement."
    else:
        return score, "🟢 LOW",      "Metabolic indicators are within healthy range."


# ─────────────────────────────────────────────
# FINAL RISK CALCULATION
# Combines: Model probability + CSI + BPAI + HPR + MRS
# ─────────────────────────────────────────────
def compute_esi(data):
    angina    = 1.0 if data["ExerciseAngina"] == "Y" else 0.0
    oldpeak_n = min(data["Oldpeak"], 6) / 6
    hr_eff    = data["MaxHR"] / (220 - data["Age"])
    hr_gap    = max(1.0 - hr_eff, 0.0)
    raw   = angina * 0.40 + oldpeak_n * 0.35 + hr_gap * 0.25
    score = round(raw * 100, 1)
    if score >= 70:
        return score, "🔴 SEVERE",   raw, "Strong exercise-induced cardiac stress detected."
    elif score >= 50:
        return score, "🟠 HIGH",     raw, "Significant stress response during exercise."
    elif score >= 30:
        return score, "🟡 MODERATE", raw, "Mild to moderate exercise stress response."
    elif score >= 10:
        return score, "🟢 LOW",      raw, "Minimal exercise-induced stress."
    else:
        return score, "🟢 MINIMAL",  raw, "No notable exercise stress detected."


def compute_final_risk(avg_prob, csi, bpai_score, hpr_score, mrs_score, esi_score):
    csi_norm  = csi        / 100
    esi_norm  = esi_score  / 100
    bpai_norm = min(bpai_score / 100, 1.0)
    hpr_norm  = 1.0 - min(hpr_score / 100, 1.0)
    mrs_norm  = mrs_score  / 100
    final = (
        avg_prob  * 0.45 +
        csi_norm  * 0.20 +
        esi_norm  * 0.15 +
        bpai_norm * 0.08 +
        hpr_norm  * 0.07 +
        mrs_norm  * 0.05
    )
    return round(min(max(final, 0.0), 1.0), 4)


def final_risk_label(prob):
    if prob >= 0.75:
        return "🔴 CRITICAL", "Seek immediate cardiac evaluation."
    elif prob >= 0.55:
        return "🟠 HIGH",     "Schedule a doctor appointment soon."
    elif prob >= 0.35:
        return "🟡 MODERATE", "Discuss with your doctor at next visit."
    elif prob >= 0.15:
        return "🟢 LOW",      "Maintain a heart-healthy lifestyle."
    else:
        return "🟢 MINIMAL",  "No significant cardiac risk detected."


# ─────────────────────────────────────────────
# 8. PREPROCESS USER INPUT
# ─────────────────────────────────────────────
def preprocess(data, encoders):
    df = pd.DataFrame([data])
    for col in cat_cols:
        df[col] = encoders[col].transform(df[col])
    df = add_features(df)
    return df[feature_cols]

# ─────────────────────────────────────────────
# 9. PREDICT
# ─────────────────────────────────────────────
def predict(data, xgb_m, lr_m, ens_m, encoders):
    df = preprocess(data, encoders)
    results = {}
    for name, model in [("XGBoost",             xgb_m),
                        ("Logistic Regression",  lr_m),
                        ("Ensemble ✅",          ens_m)]:
        pred = model.predict(df)[0]
        prob = model.predict_proba(df)[0][1]
        results[name] = (pred, prob)
    return results

# ─────────────────────────────────────────────
# 10. DISPLAY RESULTS  (CSI + BPAI + HPR + MRS + Final Risk)
# ─────────────────────────────────────────────
def display_results(results, patient_data):
    print("\n" + "=" * 56)
    print("           🩺 YOUR PREDICTION RESULTS")
    print("=" * 56)

    # ── Individual model probabilities ──
    probs = [prob for _, prob in results.values()]
    avg   = sum(probs) / len(probs)

    print("\n  📡 MODEL PREDICTIONS")
    print("  " + "─" * 52)
    for name, (pred, prob) in results.items():
        bar  = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
        risk = "🔴 HIGH" if prob >= 0.7 else "🟡 MEDIUM" if prob >= 0.4 else "🟢 LOW"
        print(f"\n  [{name}]")
        print(f"  Probability : {prob:.1%}  [{bar}]")
        print(f"  Risk Level  : {risk}")
    print(f"\n  Model Average Probability : {avg:.1%}")

    # ── 1. Cardiac Stress Index ──
    csi              = compute_csi(patient_data)
    csi_cat, csi_msg = csi_label(csi)
    csi_bar          = "█" * int(csi / 5) + "░" * (20 - int(csi / 5))

    print("\n" + "  " + "─" * 52)
    print("  💓 1. CARDIAC STRESS INDEX (CSI)")
    print("  " + "─" * 52)
    print(f"  Score    : {csi}/100  [{csi_bar}]")
    print(f"  Status   : {csi_cat}  —  {csi_msg}")
    print(f"  Factors  : Age={patient_data['Age']}  BP={patient_data['RestingBP']}  "
          f"Chol={patient_data['Cholesterol']}  Pain={patient_data['ChestPainType']}  "
          f"Slope={patient_data['ST_Slope']}")

    # ── 2. Blood Pressure–Age Index ──
    bpai_score, bpai_cat, bpai_val, bpai_msg = compute_bpai(patient_data)
    bpai_bar = "█" * int(min(bpai_score, 100) / 5) + "░" * (20 - int(min(bpai_score, 100) / 5))

    print("\n" + "  " + "─" * 52)
    print("  🩸 2. BLOOD PRESSURE–AGE INDEX (BPAI)")
    print("  " + "─" * 52)
    print(f"  Score    : {bpai_score:.1f}/100  [{bpai_bar}]")
    print(f"  Ratio    : {bpai_val:.3f}  (BP {patient_data['RestingBP']} mmHg ÷ age-adjusted baseline)")
    print(f"  Status   : {bpai_cat}  —  {bpai_msg}")
    print(f"  Guide    : <1.0 Normal | 1.0–1.2 Borderline | 1.2–1.4 Elevated | >1.4 High Risk")

    # ── 3. Heart Performance Ratio ──
    hpr_score, hpr_cat, hpr_val, hpr_msg = compute_hpr(patient_data)
    # HPR bar: higher is better, so full bar = good
    hpr_bar = "█" * int(min(hpr_score, 100) / 5) + "░" * (20 - int(min(hpr_score, 100) / 5))

    print("\n" + "  " + "─" * 52)
    print("  ❤️‍🔥 3. HEART PERFORMANCE RATIO (HPR)")
    print("  " + "─" * 52)
    print(f"  Score    : {hpr_score:.1f}/100  [{hpr_bar}]")
    print(f"  Ratio    : {hpr_val:.3f}  (MaxHR {patient_data['MaxHR']} ÷ predicted max {220 - patient_data['Age']})")
    print(f"  Status   : {hpr_cat}  —  {hpr_msg}")
    print(f"  Guide    : <0.60 Poor | 0.60–0.75 Low | 0.75–0.85 Moderate | >0.85 Good–Excellent")

    # ── 4. Metabolic Risk Score ──
    mrs_score, mrs_cat, mrs_msg = compute_mrs(patient_data)
    mrs_bar = "█" * int(min(mrs_score, 100) / 5) + "░" * (20 - int(min(mrs_score, 100) / 5))

    print("\n" + "  " + "─" * 52)
    print("  🧬 4. METABOLIC RISK SCORE (MRS)")
    print("  " + "─" * 52)
    print(f"  Score    : {mrs_score:.1f}/100  [{mrs_bar}]")
    print(f"  Inputs   : Cholesterol={patient_data['Cholesterol']} mg/dL | "
          f"BP={patient_data['RestingBP']} mmHg | "
          f"Blood Sugar={'High' if patient_data['FastingBS']==1 else 'Normal'}")
    print(f"  Status   : {mrs_cat}  —  {mrs_msg}")
    print(f"  Guide    : <30 Low | 30–50 Moderate | 50–70 Elevated | >70 High")

    # -- 5. Exercise Stress Index --
    esi_score, esi_cat, esi_raw, esi_msg = compute_esi(patient_data)
    esi_bar = "█" * int(min(esi_score, 100) / 5) + "░" * (20 - int(min(esi_score, 100) / 5))
    print("\n" + "  " + "─" * 52)
    print("  🏃 5. EXERCISE STRESS INDEX (ESI)")
    print("  " + "─" * 52)
    print(f"  Score    : {esi_score:.1f}/100  [{esi_bar}]")
    print(f"  Inputs   : Angina={patient_data['ExerciseAngina']} | "
          f"ST Depression={patient_data['Oldpeak']} | "
          f"MaxHR={patient_data['MaxHR']} bpm")
    angina_txt = "Yes - adds significant stress" if patient_data["ExerciseAngina"] == "Y" else "No - good sign"
    op = patient_data["Oldpeak"]
    op_txt = "Severe" if op >= 3 else "High" if op >= 2 else "Mild" if op >= 1 else "Normal"
    hr_gap_pct = (1 - patient_data["MaxHR"] / (220 - patient_data["Age"])) * 100
    print(f"  Breakdown:")
    print(f"    Angina during exercise : {angina_txt}")
    print(f"    ST Depression (Oldpeak): {op}  -> {op_txt}")
    print(f"    Heart Rate Gap         : {hr_gap_pct:.1f}% below predicted max")
    print(f"  Status   : {esi_cat}  -  {esi_msg}")
    print(f"  Guide    : <10 Minimal | 10-30 Low | 30-50 Moderate | 50-70 High | >70 Severe")

    # -- FINAL COMBINED RISK CALCULATION --
    final_prob           = compute_final_risk(avg, csi, bpai_score, hpr_score, mrs_score, esi_score)
    final_cat, final_msg = final_risk_label(final_prob)
    final_bar            = "█" * int(final_prob * 20) + "░" * (20 - int(final_prob * 20))
    print("\n" + "=" * 56)
    print("  📊 FINAL COMBINED RISK SCORE")
    print("=" * 56)
    print(f"  How it is calculated (weighted combination):")
    print(f"  Model Probability      ({avg:.1%})    x 45%")
    print(f"  Cardiac Stress Index   ({csi}/100)    x 20%")
    print(f"  Exercise Stress Index  ({esi_score:.0f}/100)   x 15%")
    print(f"  BP-Age Index           ({bpai_score:.0f}/100)   x  8%")
    print(f"  Heart Perf Ratio       ({hpr_score:.0f}/100)   x  7%")
    print(f"  Metabolic Risk         ({mrs_score:.0f}/100)   x  5%")
    print("  " + "-" * 44)
    print(f"  Final Risk Probability : {final_prob:.1%}  [{final_bar}]")
    print(f"  Final Risk Level       : {final_cat}")
    print(f"  Recommendation         : {final_msg}")
    print("\n" + "─" * 56)
    if final_prob >= 0.75:
        print("  🚨 Please seek cardiac evaluation immediately.")
    elif final_prob >= 0.55:
        print("  ⚠️  Schedule a doctor appointment soon.")
    elif final_prob >= 0.35:
        print("  📋 Discuss these results at your next checkup.")
    else:
        print("  ✅ Keep up a heart-healthy lifestyle.")
    print("\n  ⚠️  This tool is for informational purposes only.")
    print("  Always consult a qualified medical professional.")
    print("=" * 56)

# ─────────────────────────────────────────────
# 10. SAVE CONFIRMED ENTRY
# ─────────────────────────────────────────────
def save_entry(data, confirmed_diagnosis):
    row = data.copy()
    row["HeartDisease"] = confirmed_diagnosis
    new_df = pd.DataFrame([row])
    if os.path.exists(NEW_DATA_FILE):
        new_df.to_csv(NEW_DATA_FILE, mode="a", header=False, index=False)
    else:
        new_df.to_csv(NEW_DATA_FILE, index=False)
    count = sum(1 for _ in open(NEW_DATA_FILE)) - 1
    print(f"\n  ✅ Entry saved! Total new entries: {count}")
    return count

# ─────────────────────────────────────────────
# 11. RETRAIN WITH NEW DATA
# ─────────────────────────────────────────────
def retrain(encoders):
    print("\n" + "=" * 55)
    print("  🔁 RETRAINING WITH NEW DATA...")
    print("=" * 55)

    original = pd.read_csv("heart_train.csv")
    new_data = pd.read_csv(NEW_DATA_FILE)
    combined = pd.concat([original, new_data], ignore_index=True)

    print(f"  Original : {len(original)} | New: {len(new_data)} | Total: {len(combined)}")

    # Encode combined data
    for col in cat_cols:
        combined[col] = encoders[col].transform(combined[col])

    combined = add_features(combined)
    X = combined[feature_cols]
    y = combined["HeartDisease"]

    # Retrain
    xgb_m, lr_m, rf_m, ens_m = train_models(X, y)

    # Save updated models
    joblib.dump(xgb_m,  f"{MODEL_DIR}xgboost_heart_model.pkl")
    joblib.dump(lr_m,   f"{MODEL_DIR}logistic_regression_heart_model.pkl")
    joblib.dump(rf_m,   f"{MODEL_DIR}random_forest_heart_model.pkl")
    joblib.dump(ens_m,  f"{MODEL_DIR}ensemble_model.pkl")

    print(f"\n  ✅ Models retrained with {len(combined)} total samples!")
    print("=" * 55)

    return xgb_m, lr_m, rf_m, ens_m

# ─────────────────────────────────────────────
# 12. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # Train from scratch if models don't exist, else load saved models
    if not os.path.exists(f"{MODEL_DIR}ensemble_model.pkl"):
        print("  No saved models found. Running initial training...")
        xgb_m, lr_m, rf_m, ens_m, encoders = initial_train()
    else:
        print("✅ Saved models found. Loading...")
        xgb_m, lr_m, rf_m, ens_m, encoders = load_models()

    # ── MAIN LOOP ──
    while True:

        # Step 1: Collect patient inputs
        patient_data = collect_inputs()

        # Step 2: Predict
        results = predict(patient_data, xgb_m, lr_m, ens_m, encoders)
        display_results(results, patient_data)

        # Step 3: Collect confirmed diagnosis to improve model
        print("\n" + "─" * 52)
        print("  📋 HELP IMPROVE THE MODEL")
        print("─" * 52)
        print("  If the actual diagnosis is known, enter it.")
        print("  This helps the model learn and get more accurate.")
        print("  (Press Enter to skip)\n")

        diagnosis_input = input(
            "  Actual diagnosis (1 = Heart Disease / 0 = No Disease / Enter = Skip): "
        ).strip()

        if diagnosis_input in ["0", "1"]:
            confirmed = int(diagnosis_input)
            count = save_entry(patient_data, confirmed)

            # Retrain every N confirmed entries
            if count % RETRAIN_EVERY == 0:
                xgb_m, lr_m, rf_m, ens_m = retrain(encoders)
        else:
            print("  ⏭️  Skipped.")

        # Step 4: Continue or exit
        again = input("\n🔁 Check another patient? (Y / N): ").strip().upper()
        if again != "Y":
            print("\nThank you! The model improves with every entry. ❤️\n")
            break
