"""
EarCare Otoscopic AI Backend (FastAPI)
======================================
Serves ResNet-50, EfficientNet-B0, DenseNet-121, and their weighted soft-voting
ensemble with Grad-CAM anatomical heatmaps and post-otoscopy hearing test bridges.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from model_service import CLASS_NAMES, OtoscopicModelService

model_service: Optional[OtoscopicModelService] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model_service
    model_service = OtoscopicModelService()
    yield
    model_service = None


app = FastAPI(
    title="EarCare Otoscopic AI API",
    description="Clinical inference & Grad-CAM backend for Otoscopic Disease Recognition",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_service() -> OtoscopicModelService:
    if model_service is None:
        raise HTTPException(status_code=503, detail="Model service is still initializing.")
    return model_service


@app.get("/health")
def health_check() -> Dict[str, Any]:
    svc = _get_service()
    return {
        "status": "ok",
        "device": str(svc.device),
        "available_models": svc.available_models(),
        "classes": CLASS_NAMES,
    }


@app.post("/api/predict")
async def predict_single_ear(
    file: UploadFile = File(...),
    ear: str = Form("left"),
    model_name: str = Form("ensemble"),
) -> Dict[str, Any]:
    svc = _get_service()
    if ear.lower() not in {"left", "right"}:
        raise HTTPException(status_code=400, detail="ear must be 'left' or 'right'")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        return svc.predict_image(image_bytes=image_bytes, ear=ear, model_name=model_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to process image: {exc}") from exc


@app.post("/api/predict-bilateral")
async def predict_bilateral(
    left_image: Optional[UploadFile] = File(None),
    right_image: Optional[UploadFile] = File(None),
    model_name: str = Form("ensemble"),
) -> Dict[str, Any]:
    svc = _get_service()
    if left_image is None and right_image is None:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one image ('left_image' or 'right_image').",
        )

    results: Dict[str, Any] = {}
    if left_image is not None:
        left_bytes = await left_image.read()
        if left_bytes:
            try:
                results["left"] = svc.predict_image(left_bytes, ear="left", model_name=model_name)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid left_image: {exc}") from exc

    if right_image is not None:
        right_bytes = await right_image.read()
        if right_bytes:
            try:
                results["right"] = svc.predict_image(right_bytes, ear="right", model_name=model_name)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid right_image: {exc}") from exc

    # Determine highest clinical urgency across both ears for post-otoscopy bridge
    ear_findings = [v for v in results.values() if isinstance(v, dict)]
    highest = max(ear_findings, key=lambda x: x["urgency_level"])

    recommended_tests: List[str] = []
    for finding in ear_findings:
        for t in finding["recommended_hearing_tests"]:
            if t not in recommended_tests:
                recommended_tests.append(t)

    return {
        "model_used": model_name,
        "ears": results,
        "overall_urgency": highest["urgency"],
        "overall_urgency_level": highest["urgency_level"],
        "hearing_test_suggestion": {
            "suggest_hearing_test": True,
            "headline": (
                "Recommended Next Step: Bilateral Headset Hearing Screening"
                if highest["urgency_level"] > 0
                else "Baseline Hearing Wellness Check Recommended"
            ),
            "clinical_rationale": highest["hearing_bridge_reason"],
            "recommended_tests": recommended_tests,
        },
    }
