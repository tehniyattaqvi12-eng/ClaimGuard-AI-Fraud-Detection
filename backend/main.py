"""
Claims Management Backend — FastAPI
Replaces Google Colab + Cloud Run entirely.
Wraps your existing fraud detection model (Random Forest + SHAP + Gemini).

Features:
  - Claim submission (structured form data)
  - File upload: images, PDFs, text (Google Vision OCR)
  - Google Sheets sync (reads claims_data, writes to NewClaims)
  - Fraud scoring via sklearn RandomForest (migrated from PySpark)
  - SHAP per-claim explainability (KernelExplainer)
  - Gemini SAR report generation
  - Reviewer dashboard data endpoint
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import os
 
os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"] = "credentials/service_account.json"

# ── Load .env file ─────────────────────────────────
from dotenv import load_dotenv
load_dotenv()
print(f"✅ GEMINI_API_KEY: {'Loaded' if os.getenv('GEMINI_API_KEY') else '❌ NOT FOUND — check .env file'}")
print(f"✅ Google creds: {os.getenv('GOOGLE_SERVICE_ACCOUNT_JSON', '❌ NOT SET')}")


app = FastAPI(
    title="Claims Management API",
    description="Insurance Fraud Detection — FYP Backend",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# IMPORT ROUTERS
# ─────────────────────────────────────────────
from routers import claims, files, reports, dashboard

app.include_router(claims.router,    prefix="/claims",    tags=["Claims"])
app.include_router(files.router,     prefix="/files",     tags=["File Processing"])
app.include_router(reports.router,   prefix="/reports",   tags=["AI Reports"])
app.include_router(dashboard.router, prefix="/dashboard", tags=["Dashboard"])


@app.get("/")
def root():
    return {"status": "✅ Claims API running", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
