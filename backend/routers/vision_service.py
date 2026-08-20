"""
File Processing Service
Handles: Images, PDFs, plain text
Uses Google Cloud Vision API if credentials are available.
Falls back to local processing (PDF text extraction, keyword scan) if not.
"""

import os
import io
import base64
from typing import Dict, Any, Optional
import fitz  # PyMuPDF for PDF text extraction

VISION_CREDS_PATH = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "credentials/service_account.json")


def _vision_available() -> bool:
    return os.path.exists(VISION_CREDS_PATH) or os.getenv("GOOGLE_SERVICE_ACCOUNT_KEY")


def _get_vision_client():
    try:
        from google.cloud import vision
        from google.oauth2.service_account import Credentials
        if os.path.exists(VISION_CREDS_PATH):
            creds = Credentials.from_service_account_file(VISION_CREDS_PATH)
            return vision.ImageAnnotatorClient(credentials=creds)
        return vision.ImageAnnotatorClient()
    except Exception as e:
        raise RuntimeError(f"Vision API not available: {e}")


def process_image(image_bytes: bytes, mime_type: str = "image/jpeg") -> Dict[str, Any]:
    """
    Processes an image. Uses Google Vision API if credentials exist,
    otherwise returns a basic result so the claim still processes.
    """
    if not _vision_available():
        return {
            "type": "image",
            "labels": [],
            "ocr_text": "",
            "objects": [],
            "safe_search": {},
            "fraud_relevant_keywords": [],
            "note": "Vision API not configured — add service account credentials to enable image analysis."
        }

    try:
        from google.cloud import vision
        client = _get_vision_client()
        image = vision.Image(content=image_bytes)
        features = [
            vision.Feature(type_=vision.Feature.Type.LABEL_DETECTION, max_results=10),
            vision.Feature(type_=vision.Feature.Type.TEXT_DETECTION),
            vision.Feature(type_=vision.Feature.Type.OBJECT_LOCALIZATION, max_results=10),
            vision.Feature(type_=vision.Feature.Type.SAFE_SEARCH_DETECTION),
        ]
        response = client.annotate_image({"image": image, "features": features})
        labels = [label.description for label in response.label_annotations]
        ocr_text = response.full_text_annotation.text if response.full_text_annotation else ""
        objects = [obj.name for obj in response.localized_object_annotations]
        safe = response.safe_search_annotation
        return {
            "type": "image",
            "labels": labels,
            "ocr_text": ocr_text.strip(),
            "objects": objects,
            "safe_search": {"adult": str(safe.adult), "violence": str(safe.violence)},
            "fraud_relevant_keywords": _extract_fraud_keywords(ocr_text, labels),
        }
    except Exception as e:
        return {
            "type": "image",
            "labels": [], "ocr_text": "", "objects": [],
            "safe_search": {}, "fraud_relevant_keywords": [],
            "note": f"Vision API error: {str(e)}"
        }
    ]
    response = client.annotate_image({"image": image, "features": features})

    labels = [label.description for label in response.label_annotations]
    ocr_text = response.full_text_annotation.text if response.full_text_annotation else ""
    objects = [obj.name for obj in response.localized_object_annotations]
    safe = response.safe_search_annotation

    return {
        "type": "image",
        "labels": labels,
        "ocr_text": ocr_text.strip(),
        "objects": objects,
        "safe_search": {
            "adult": str(safe.adult),
            "violence": str(safe.violence),
        },
        "fraud_relevant_keywords": _extract_fraud_keywords(ocr_text, labels),
    }


def process_pdf(pdf_bytes: bytes) -> Dict[str, Any]:
    """
    Extracts text from PDF using PyMuPDF (no API cost).
    Falls back to Google Vision OCR for scanned/image PDFs.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""
    page_count = len(doc)

    for page in doc:
        full_text += page.get_text()

    # If text extraction yielded nothing, it's a scanned PDF — use Vision OCR on first page
    if len(full_text.strip()) < 50 and page_count > 0:
        page = doc[0]
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("jpeg")
        vision_result = process_image(img_bytes)
        full_text = vision_result.get("ocr_text", "")

    return {
        "type": "pdf",
        "page_count": page_count,
        "extracted_text": full_text.strip(),
        "word_count": len(full_text.split()),
        "fraud_relevant_keywords": _extract_fraud_keywords(full_text, []),
    }


def process_text(text: str) -> Dict[str, Any]:
    """
    Processes plain text claim description.
    Extracts fraud-relevant keywords.
    """
    return {
        "type": "text",
        "text": text,
        "word_count": len(text.split()),
        "fraud_relevant_keywords": _extract_fraud_keywords(text, []),
    }


def _extract_fraud_keywords(text: str, labels: list) -> list:
    """
    Flags known fraud-indicator terms from text and Vision labels.
    Based on common insurance fraud patterns.
    """
    fraud_indicators = [
        "staged", "fake", "fabricated", "exaggerated", "inflated",
        "prior damage", "previous claim", "multiple claims",
        "no police report", "cash settlement", "no witnesses",
        "rental", "repair shop", "attorney", "lawsuit",
        "whiplash", "total loss", "salvage",
    ]
    combined = (text + " " + " ".join(labels)).lower()
    found = [kw for kw in fraud_indicators if kw in combined]
    return found
