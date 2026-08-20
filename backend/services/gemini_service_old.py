"""
Gemini Service — SAR Report Generator
Key is hardcoded directly — no environment variables needed.
"""

import os
from typing import Dict, Any
import google.generativeai as genai

GEMINI_MODEL = "gemini-2.0-flash"

# ── YOUR GEMINI API KEY — paste it between the quotes below ──────────────────
def _get_model():
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        raise ValueError("GEMINI_API_KEY not found in environment variables.")
    genai.configure(api_key=key)
    return genai.GenerativeModel(GEMINI_MODEL)
# ─────────────────────────────────────────────────────────────────────────────


def _get_model():
    # Use hardcoded key, fall back to env var if set
    key = GEMINI_API_KEY if GEMINI_API_KEY != "PASTE_YOUR_GEMINI_KEY_HERE" else os.getenv("GEMINI_API_KEY", "")
    print(f"🔑 Using Gemini key starting with: {key[:10]}...")
    genai.configure(api_key=key)
    return genai.GenerativeModel(GEMINI_MODEL)


def generate_fraud_report(
    claim_details: Dict[str, Any],
    ml_score: float,
    shap_breakdown: list,
) -> str:
    model = _get_model()

    shap_summary = "\n".join([
        f"  - {s['feature']}: SHAP={s['shap_value']:+.4f} "
        f"({'increases' if s['direction'] == 'increases_risk' else 'decreases'} fraud risk)"
        for s in shap_breakdown[:4]
    ])

    prompt = f"""
    You are a Senior Insurance Fraud Investigator.
    A machine learning model has flagged a claim with a risk score of {ml_score * 100:.2f}%.

    CLAIM DATA:
    {claim_details}

    KEY RISK DRIVERS (SHAP Explainability Analysis):
    {shap_summary}

    Write a professional Suspicious Activity Report (SAR) with these sections:
    1. EXECUTIVE SUMMARY
    2. KEY FRAUD INDICATORS
    3. DATA ANOMALIES DETECTED
    4. RECOMMENDED NEXT STEPS

    Use a formal, professional tone. Be specific and actionable.
    """

    response = model.generate_content(prompt)
    return response.text


def generate_image_fraud_indicators(
    image_analysis_result: Dict[str, Any],
    claim_context: Dict[str, Any],
) -> str:
    model = _get_model()
    prompt = f"""
    You are an insurance fraud investigator reviewing visual evidence.
    CLAIM CONTEXT: {claim_context}
    IMAGE ANALYSIS: Labels: {image_analysis_result.get('labels', [])}
    OCR Text: {image_analysis_result.get('ocr_text', 'None')}
    Identify fraud indicators and give overall risk: LOW/MEDIUM/HIGH.
    """
    response = model.generate_content(prompt)
    return response.text
