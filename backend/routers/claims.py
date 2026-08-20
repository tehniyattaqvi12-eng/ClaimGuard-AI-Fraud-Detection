"""
Claims Router
POST /claims/submit  — submit a new claim for processing
GET  /claims/{id}    — get claim status + results
GET  /claims/        — list all claims (reviewer)
POST /claims/retrain — retrain model from Sheets data
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
import uuid

from services.ml_service import score_claim, train_from_sheets_data
from services.groq_service import generate_fraud_report
from services.sheets_service import write_processed_claim, fetch_claims_data

router = APIRouter()

# In-memory store (replace with PostgreSQL/SQLite for production)
_claims_store: Dict[str, Dict] = {}


# ─────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# (Headers match your Google Sheet 'claims_data')
# ─────────────────────────────────────────────

class ClaimSubmission(BaseModel):
    # Identity
    PolicyNumber:       str = Field(..., example="POL-2024-001")
    InsuredName:        str = Field(..., example="Ahmed Khan")
    InsuredID:          str = Field(..., example="UID-0042")
    CompanyID:          Optional[str] = None

    # Policy details
    Deductible:         float = Field(..., example=400.0)
    PolicyType:         Optional[str] = Field(None, example="Sport - Liability")
    VehicleCategory:    Optional[str] = Field(None, example="Sport")
    VehicleMake:        Optional[str] = None
    VehicleYear:        Optional[int] = None

    # Incident details
    IncidentSeverity:   Optional[str] = Field(None, example="Major Damage")
    IncidentType:       Optional[str] = None
    AccidentArea:       Optional[str] = None
    DaysPolicy_Accident: Optional[str] = Field(None, example="8 to 15")
    DaysPolicy_Claim:    Optional[str] = Field(None, example="8 to 15")

    # Flags
    PoliceReportFiled:  Optional[bool] = False
    WitnessPresent:     Optional[bool] = False
    AddressChangedFlag: Optional[bool] = False

    # Claim amount
    ClaimAmount:        Optional[float] = None
    ClaimDescription:   Optional[str] = None

    # Extra context from file uploads (filled by backend after processing files)
    file_analysis_result: Optional[Dict] = None


class ClaimResult(BaseModel):
    claim_id: str
    status: str
    fraud_probability_pct: float
    risk_label: str
    shap_values: List[Dict]
    gemini_report: str
    image_flag: str
    submitted_at: str


def _process_claim_async(claim_id: str, claim_data: Dict):
    """Background task: run ML + Gemini + write to Sheets."""
    try:
        # 1. Score the claim (always works — uses local model)
        ml_result = score_claim(claim_data)

        # 2. Generate Gemini SAR report (graceful fallback if key missing)
        try:
            report = generate_fraud_report(
                claim_details=claim_data,
                ml_score=ml_result["fraud_probability"],
                shap_breakdown=ml_result["shap_values"],
            )
        except Exception as gemini_err:
            import os
            print(f"❌ GEMINI ERROR: {gemini_err}")
            print(f"❌ KEY VALUE: '{os.getenv('GEMINI_API_KEY','EMPTY')[:10]}...'")
            report = (
                f"⚠ Gemini report unavailable: {str(gemini_err)}\n\n"
                f"To enable AI reports, set GEMINI_API_KEY in your .env file.\n"
                f"Get a free key at: https://aistudio.google.com\n\n"
                f"--- Fraud Score Summary ---\n"
                f"Risk Label: {ml_result['risk_label']}\n"
                f"Fraud Probability: {ml_result['fraud_probability_pct']}%\n"
                f"Top Risk Factor: {ml_result['shap_values'][0]['feature'] if ml_result['shap_values'] else 'N/A'}"
            )

        # 3. Merge results
        image_flag = []
        file_result = claim_data.get("file_analysis_result")
        if file_result and isinstance(file_result, dict):
            image_flag = file_result.get("fraud_relevant_keywords", [])

        full_result = {
            "claim_id": claim_id,
            **claim_data,
            **ml_result,
            "gemini_report": report,
            "image_flag": image_flag,
            "status": "processed",
            "processed_at": datetime.utcnow().isoformat(),
        }
        _claims_store[claim_id].update(full_result)

        # 4. Write to NewClaims sheet (graceful fallback if Sheets not configured)
        try:
            write_processed_claim(full_result)
        except Exception as sheets_err:
            print(f"⚠ Google Sheets write skipped: {sheets_err}")

    except Exception as e:
        print(f"❌ Error processing claim {claim_id}: {e}")
        _claims_store[claim_id]["status"] = f"error: {str(e)}"


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@router.post("/submit", response_model=Dict)
async def submit_claim(claim: ClaimSubmission, background_tasks: BackgroundTasks):
    """
    Submit a new insurance claim.
    Triggers ML scoring + Gemini report generation in the background.
    Returns claim_id immediately so the mobile app can poll for results.
    """
    claim_id = f"CLM-{str(uuid.uuid4())[:8].upper()}"
    claim_dict = claim.dict()

    _claims_store[claim_id] = {
        "claim_id": claim_id,
        "status": "processing",
        "submitted_at": datetime.utcnow().isoformat(),
        **claim_dict,
    }

    background_tasks.add_task(_process_claim_async, claim_id, claim_dict)

    return {
        "claim_id": claim_id,
        "status": "processing",
        "message": "Claim submitted. Poll /claims/{claim_id} for results.",
    }


@router.get("/{claim_id}", response_model=Dict)
async def get_claim(claim_id: str):
    """Get full claim data including fraud score, SHAP, and Gemini report."""
    claim = _claims_store.get(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found.")
    return claim


@router.get("/", response_model=List[Dict])
async def list_claims(limit: int = 50):
    """List all claims (for reviewer dashboard)."""
    claims = list(_claims_store.values())
    claims.sort(key=lambda x: x.get("submitted_at", ""), reverse=True)
    return claims[:limit]


@router.post("/retrain")
async def retrain_model():
    """
    Re-trains the fraud model from the latest Google Sheets data.
    Call this when you've added new labelled claims to claims_data.
    """
    try:
        df = fetch_claims_data()
        result = train_from_sheets_data(df)
        return {"status": "✅ Model retrained", **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
