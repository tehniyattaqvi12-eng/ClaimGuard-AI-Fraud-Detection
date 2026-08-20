"""
Google Sheets Service
Reads from 'claims_data' sheet, writes results to 'NewClaims' sheet.
Uses gspread with a service account (no paid Google Cloud needed — just a free service account).

Sheet ID: 1fiVtdFaDWHSTOxYb7l7RXyTE1l-Qu7s-LRk4A2iOwRE
"""

import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
import gspread
from google.oauth2.service_account import Credentials
import pandas as pd

SHEET_ID = "1fiVtdFaDWHSTOxYb7l7RXyTE1l-Qu7s-LRk4A2iOwRE"
CLAIMS_SHEET = "claims_data"
OUTPUT_SHEET = "NewClaims"

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.readonly",
]

_client: gspread.Client = None


def _get_client() -> gspread.Client:
    global _client
    if _client:
        return _client

    creds_path = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "credentials/service_account.json")

    if os.path.exists(creds_path):
        creds = Credentials.from_service_account_file(creds_path, scopes=SCOPES)
    elif os.getenv("GOOGLE_SERVICE_ACCOUNT_KEY"):
        # Also support passing JSON as env var (for deployment)
        key_data = json.loads(os.getenv("GOOGLE_SERVICE_ACCOUNT_KEY"))
        creds = Credentials.from_service_account_info(key_data, scopes=SCOPES)
    else:
        raise ValueError(
            "No Google credentials found. Set GOOGLE_SERVICE_ACCOUNT_JSON "
            "or GOOGLE_SERVICE_ACCOUNT_KEY environment variable."
        )

    _client = gspread.authorize(creds)
    return _client


def fetch_claims_data() -> pd.DataFrame:
    """
    Reads all rows from 'claims_data' sheet.
    Returns DataFrame with your full claim schema.
    """
    client = _get_client()
    sheet = client.open_by_key(SHEET_ID).worksheet(CLAIMS_SHEET)
    data = sheet.get_all_records()
    return pd.DataFrame(data)


def write_processed_claim(claim_result: Dict[str, Any]) -> bool:
    """
    Appends a processed claim result to the 'NewClaims' output sheet.
    Columns match your expected output format.
    """
    client = _get_client()
    ws = client.open_by_key(SHEET_ID).worksheet(OUTPUT_SHEET)

    # Ensure header row exists
    existing = ws.get_all_values()
    headers = [
        "ClaimID", "SubmittedAt", "PolicyNumber", "InsuredName",
        "FraudProbability", "RiskLabel",
        "TopSHAPFeature", "TopSHAPValue",
        "GeminiReportSummary", "ImageAnalysisFlag",
        "Status"
    ]
    if not existing:
        ws.append_row(headers)

    shap = claim_result.get("shap_values", [{}])
    top_shap = shap[0] if shap else {}

    report_text = claim_result.get("gemini_report", "")
    # Truncate for sheet (first 200 chars)
    report_summary = report_text[:200].replace("\n", " ") if report_text else ""

    row = [
        claim_result.get("claim_id", ""),
        datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        claim_result.get("PolicyNumber", ""),
        claim_result.get("InsuredName", ""),
        claim_result.get("fraud_probability_pct", 0),
        claim_result.get("risk_label", ""),
        top_shap.get("feature", ""),
        top_shap.get("shap_value", ""),
        report_summary,
        claim_result.get("image_flag", "none"),
        "Processed",
    ]

    ws.append_row(row)
    return True


def fetch_new_claims() -> List[Dict]:
    """Returns all processed claims from NewClaims sheet."""
    client = _get_client()
    ws = client.open_by_key(SHEET_ID).worksheet(OUTPUT_SHEET)
    return ws.get_all_records()
