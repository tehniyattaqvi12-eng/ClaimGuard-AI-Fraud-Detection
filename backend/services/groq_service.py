"""
Fraud Report Generator — Groq API (Free)
"""

import os
from typing import Dict, Any
from groq import Groq

# ── PASTE YOUR GROQ API KEY BETWEEN THE QUOTES BELOW ─────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# ─────────────────────────────────────────────────────────────────────────────

GROQ_MODEL = "llama-3.3-70b-versatile"


def _get_client():
    key = GROQ_API_KEY.strip()
    print(f"🔑 Groq key loaded: {key[:10]}...")
    if not key:
        raise RuntimeError("Groq API key not set. Paste your key into groq_service.py")
    return Groq(api_key=key)


def generate_fraud_report(
    claim_details: Dict[str, Any],
    ml_score: float,
    shap_breakdown: list,
) -> str:

    client = _get_client()

    shap_summary = "\n".join([
        f"  - {s['feature']}: SHAP={s['shap_value']:+.4f} "
        f"({'increases' if s['direction'] == 'increases_risk' else 'decreases'} fraud risk)"
        for s in shap_breakdown[:4]
    ])

    prompt = f"""You are a Senior Insurance Fraud Investigator.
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

Use a formal, professional tone. Be specific and actionable."""

    print("📋 Sending claim to Groq for SAR report...")
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=1200,
    )
    report = response.choices[0].message.content
    print("✅ Groq SAR report generated successfully.")
    return report


def generate_image_fraud_indicators(
    image_analysis_result: Dict[str, Any],
    claim_context: Dict[str, Any],
) -> str:

    client = _get_client()

    prompt = f"""You are an insurance fraud investigator reviewing visual evidence.
CLAIM CONTEXT: {claim_context}
IMAGE ANALYSIS: Labels: {image_analysis_result.get('labels', [])}
OCR Text: {image_analysis_result.get('ocr_text', 'None')}
Identify fraud indicators and give overall risk: LOW / MEDIUM / HIGH."""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=600,
    )
    return response.choices[0].message.content
