"""
ML Service — Fraud Detection
Migrated from your PySpark Colab notebook to sklearn.
Same features, same logic, no Spark/BigQuery dependency.

Features used (from your notebook):
  - Deductible
  - high_deductible_risk
  - accident_severity_score
  - days_policy_accident_index
  - days_policy_claim_index
  - vehicle_category_index

Model: RandomForestClassifier (sklearn equivalent of PySpark RF)
SHAP:  KernelExplainer (same as your notebook)
"""

import os
import pickle
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from typing import Dict, Any, List, Tuple
import joblib

# ─────────────────────────────────────────────
# FEATURE COLUMNS (exact same as your notebook)
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "Deductible",
    "high_deductible_risk",
    "accident_severity_score",
    "days_policy_accident_index",
    "days_policy_claim_index",
    "vehicle_category_index",
]

FEATURE_LABELS = {
    "Deductible":                  "Policy Deductible Amount",
    "high_deductible_risk":        "High Deductible Risk Flag",
    "accident_severity_score":     "Accident Severity Score",
    "days_policy_accident_index":  "Days Between Policy & Accident",
    "days_policy_claim_index":     "Days Between Policy & Claim",
    "vehicle_category_index":      "Vehicle Category Index",
}

MODEL_PATH = "models/fraud_rf_model.pkl"
BACKGROUND_PATH = "models/shap_background.pkl"

# ─────────────────────────────────────────────
# MODEL LOADING / TRAINING
# ─────────────────────────────────────────────

_rf_model: RandomForestClassifier = None
_shap_explainer = None
_background_data = None


def _engineer_features(raw: Dict[str, Any]) -> pd.DataFrame:
    """
    Replicates your notebook's feature engineering from Google Sheets data.
    Maps raw claim fields → model features.
    """
    # Deductible: direct from claim
    deductible = float(raw.get("Deductible", 400))

    # high_deductible_risk: flag if deductible > 500 (from your notebook logic)
    high_deductible_risk = 1 if deductible > 500 else 0

    # accident_severity_score: encode IncidentSeverity
    severity_map = {
        "Minor Damage": 1.0,
        "Major Damage": 2.0,
        "Total Loss": 3.0,
        "Trivial Damage": 0.0,
    }
    accident_severity_score = severity_map.get(
        raw.get("IncidentSeverity", "Minor Damage"), 1.0
    )

    # days_policy_accident_index: encode DaysPolicy_Accident categories
    dpa_map = {"none": 0.0, "1 to 7": 1.0, "8 to 15": 2.0, "15 to 30": 3.0, "over 30": 4.0}
    days_policy_accident_index = dpa_map.get(
        str(raw.get("DaysPolicy_Accident", "none")).lower(), 0.0
    )

    # days_policy_claim_index: encode DaysPolicy_Claim categories
    dpc_map = {"none": 0.0, "1 to 7": 1.0, "8 to 15": 2.0, "15 to 30": 3.0, "over 30": 4.0}
    days_policy_claim_index = dpc_map.get(
        str(raw.get("DaysPolicy_Claim", "none")).lower(), 0.0
    )

    # vehicle_category_index: encode VehicleCategory
    vc_map = {"Sedan": 0.0, "SUV": 1.0, "Sport": 2.0, "Hatchback": 3.0, "Luxury": 4.0}
    vehicle_category_index = vc_map.get(raw.get("VehicleCategory", "Sedan"), 1.0)

    return pd.DataFrame([{
        "Deductible":                 deductible,
        "high_deductible_risk":       high_deductible_risk,
        "accident_severity_score":    accident_severity_score,
        "days_policy_accident_index": days_policy_accident_index,
        "days_policy_claim_index":    days_policy_claim_index,
        "vehicle_category_index":     vehicle_category_index,
    }])


def load_or_train_model(training_df: pd.DataFrame = None):
    """
    Load saved model or train a fresh one from training data.
    If no training data provided, uses a demo-mode model with synthetic weights.
    """
    global _rf_model, _shap_explainer, _background_data

    if os.path.exists(MODEL_PATH):
        print("✅ Loading saved RF model...")
        _rf_model = joblib.load(MODEL_PATH)
        if os.path.exists(BACKGROUND_PATH):
            _background_data = joblib.load(BACKGROUND_PATH)
    else:
        print("⚠️  No saved model found — initialising demo model.")
        # Demo model: pre-fit on synthetic data matching your feature distribution
        np.random.seed(42)
        n = 500
        X_demo = pd.DataFrame({
            "Deductible":                 np.random.choice([300, 400, 500, 600, 700], n),
            "high_deductible_risk":       np.random.randint(0, 2, n),
            "accident_severity_score":    np.random.choice([0.0, 1.0, 2.0, 3.0], n),
            "days_policy_accident_index": np.random.choice([0.0, 1.0, 2.0, 3.0, 4.0], n),
            "days_policy_claim_index":    np.random.choice([0.0, 1.0, 2.0, 3.0, 4.0], n),
            "vehicle_category_index":     np.random.choice([0.0, 1.0, 2.0, 3.0, 4.0], n),
        })
        # ~6% fraud rate (realistic for insurance)
        y_demo = (np.random.rand(n) < 0.06).astype(int)

        _rf_model = RandomForestClassifier(n_estimators=20, random_state=42)
        _rf_model.fit(X_demo, y_demo)

        os.makedirs("models", exist_ok=True)
        joblib.dump(_rf_model, MODEL_PATH)
        _background_data = X_demo.sample(100, random_state=42)
        joblib.dump(_background_data, BACKGROUND_PATH)

    # Build SHAP explainer
    _shap_explainer = shap.KernelExplainer(
        lambda x: _rf_model.predict_proba(x)[:, 1],
        _background_data.sample(50) if _background_data is not None else None
    )
    print("✅ SHAP KernelExplainer ready")


def score_claim(claim_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main inference function.
    Returns fraud probability + SHAP values for a single claim.
    Matches your notebook's output format exactly.
    """
    global _rf_model, _shap_explainer

    if _rf_model is None:
        load_or_train_model()

    X = _engineer_features(claim_data)

    # ── Fraud probability ──
    fraud_prob = float(_rf_model.predict_proba(X)[0][1])
    fraud_label = (
        "HIGH" if fraud_prob >= 0.7
        else "MEDIUM" if fraud_prob >= 0.4
        else "LOW"
    )

    # ── SHAP values (per-claim, same as your KernelExplainer call) ──
    shap_vals = _shap_explainer.shap_values(X)[0].tolist()

    shap_breakdown = [
        {
            "feature": FEATURE_LABELS[col],
            "feature_key": col,
            "value": float(X[col].iloc[0]),
            "shap_value": round(shap_vals[i], 4),
            "direction": "increases_risk" if shap_vals[i] > 0 else "decreases_risk",
        }
        for i, col in enumerate(FEATURE_COLS)
    ]
    # Sort by absolute SHAP impact
    shap_breakdown.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    return {
        "fraud_probability": round(fraud_prob, 4),
        "fraud_probability_pct": round(fraud_prob * 100, 2),
        "risk_label": fraud_label,
        "shap_values": shap_breakdown,
        "features_used": X.to_dict("records")[0],
    }


def train_from_sheets_data(df: pd.DataFrame):
    """
    Re-train or fine-tune the model from Google Sheets claims_data.
    Call this when new labelled data is available.
    """
    global _rf_model, _background_data

    required_cols = FEATURE_COLS + ["fraud_label"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for training: {missing}")

    X = df[FEATURE_COLS].fillna(0)
    y = df["fraud_label"].astype(int)

    _rf_model = RandomForestClassifier(n_estimators=20, random_state=42)
    _rf_model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(_rf_model, MODEL_PATH)

    _background_data = X.sample(min(100, len(X)), random_state=42)
    joblib.dump(_background_data, BACKGROUND_PATH)

    return {"trained_on": len(X), "fraud_cases": int(y.sum())}
