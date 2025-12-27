import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
import numpy as np
import cv2
import io
from PIL import Image
from datetime import datetime

from app.processor.fingerprint import enhance_fingerprint

router = APIRouter(prefix="/fingerprint", tags=["Fingerprint"])

RAW_DIR = "outputs/raw"
ENHANCED_DIR = "outputs/enhanced"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(ENHANCED_DIR, exist_ok=True)

@router.get("/health")
def health():
    return {"status": "Fingerprint service running"}


@router.post("/enhance")
async def enhance(file: UploadFile = File(...)):
    if file.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(400, "Only PNG/JPEG supported")

    data = await file.read()
    img_array = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise HTTPException(400, "Invalid image")

    # Generate timestamp-based filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    raw_path = os.path.join(RAW_DIR, f"{timestamp}_raw.png")
    enhanced_path = os.path.join(ENHANCED_DIR, f"{timestamp}_enhanced.png")

    # Save raw image
    cv2.imwrite(raw_path, img)

    # Enhance fingerprint
    enhanced = enhance_fingerprint(img)

    # Save enhanced image
    cv2.imwrite(enhanced_path, enhanced)

    # Return enhanced image as response
    pil_img = Image.fromarray(enhanced)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")

