"""
FastAPI application providing inference endpoints for the pneumonia model.
"""

from __future__ import annotations

import time
from io import BytesIO
from typing import Any, Dict

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from app.controllers.inference_controller import InferenceController
from app.utils.logger import get_logger

LOGGER = get_logger(__name__)

app = FastAPI(title="Pneumonia Detection AI API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

controller: InferenceController | None = None


def get_controller() -> InferenceController:
    global controller
    if controller is None:
        LOGGER.info("Initializing inference controller for API")
        controller = InferenceController()
    return controller


@app.get("/api/health", tags=["system"])
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/infer", tags=["inference"])
async def infer(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Run pneumonia inference on an uploaded image file.
    """
    if file.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload PNG or JPG images.")

    contents = await file.read()
    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to decode image file.") from exc

    start = time.perf_counter()
    result = get_controller().predict_from_pil(image)
    latency_ms = (time.perf_counter() - start) * 1000
    LOGGER.info("Inference complete | label=%s confidence=%.3f latency=%.2f ms", result["label"], result["confidence"], latency_ms)

    return {
        "label": result["label"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "heatmap_base64": result["explanation_base64"],
        "heatmap_path": result["explanation_path"],
        "processing_ms": latency_ms,
    }

