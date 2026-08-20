"""Dashboard Router — Summary stats for reviewer dashboard"""
from fastapi import APIRouter
from routers.claims import _claims_store

router = APIRouter()

@router.get("/summary")
async def dashboard_summary():
    claims = list(_claims_store.values())
    processed = [c for c in claims if c.get("status") == "processed"]
    high_risk = [c for c in processed if c.get("risk_label") == "HIGH"]
    medium_risk = [c for c in processed if c.get("risk_label") == "MEDIUM"]
    low_risk = [c for c in processed if c.get("risk_label") == "LOW"]

    return {
        "total_claims": len(claims),
        "processed": len(processed),
        "pending": len(claims) - len(processed),
        "high_risk_count": len(high_risk),
        "medium_risk_count": len(medium_risk),
        "low_risk_count": len(low_risk),
        "avg_fraud_probability": (
            round(sum(c.get("fraud_probability_pct", 0) for c in processed) / max(len(processed), 1), 2)
        ),
        "recent_claims": sorted(
            [{"claim_id": c["claim_id"],
              "insured": c.get("InsuredName", ""),
              "risk": c.get("risk_label", ""),
              "score": c.get("fraud_probability_pct", 0),
              "submitted_at": c.get("submitted_at", "")}
             for c in processed],
            key=lambda x: x["submitted_at"], reverse=True
        )[:10],
    }
