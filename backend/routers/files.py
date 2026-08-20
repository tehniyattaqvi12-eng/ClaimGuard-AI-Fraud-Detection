"""
Files Router
POST /files/upload — upload image, PDF, or text for a claim
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from typing import Optional
import io

from services.vision_service import process_image, process_pdf, process_text

router = APIRouter()

ALLOWED_TYPES = {
    "image/jpeg", "image/png", "image/webp", "image/heic",
    "application/pdf",
    "text/plain",
}


@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    claim_id: Optional[str] = Form(None),
):
    """
    Upload a file (image, PDF, text) for a claim.
    Returns extracted data + fraud-relevant keywords.
    Supported: JPEG, PNG, WEBP, HEIC, PDF, TXT
    """
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. "
                   f"Allowed: {', '.join(ALLOWED_TYPES)}"
        )

    content = await file.read()

    try:
        if file.content_type.startswith("image/"):
            result = process_image(content, file.content_type)

        elif file.content_type == "application/pdf":
            result = process_pdf(content)

        elif file.content_type == "text/plain":
            text = content.decode("utf-8", errors="ignore")
            result = process_text(text)

        else:
            raise HTTPException(status_code=415, detail="Unhandled file type.")

        return {
            "claim_id": claim_id,
            "filename": file.filename,
            "file_type": file.content_type,
            "file_size_kb": round(len(content) / 1024, 2),
            "analysis": result,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing error: {str(e)}")
