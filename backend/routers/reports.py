"""Reports Router"""
from fastapi import APIRouter, HTTPException
from services.groq_service import generate_fraud_report

router = APIRouter()

@router.get("/{claim_id}")
async def get_report(claim_id: str):
    """Get Gemini SAR report for a specific claim."""
    from routers.claims import _claims_store
    claim = _claims_store.get(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found.")
    return {
        "claim_id": claim_id,
        "report": claim.get("gemini_report", "Report not yet generated."),
        "risk_label": claim.get("risk_label", ""),
        "fraud_probability_pct": claim.get("fraud_probability_pct", 0),
    }
