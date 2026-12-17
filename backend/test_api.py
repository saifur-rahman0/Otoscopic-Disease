"""
End-to-End Verification Script for EarCare FastAPI Backend
==========================================================
Tests /health, /api/predict (ensemble + single models + Grad-CAM base64),
and /api/predict-bilateral using real images from Datasets/Otoscopic_Data.
"""

import base64
import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402


def find_sample_image(class_dir: str) -> Path:
    folder = PROJECT_ROOT / "Datasets" / "Otoscopic_Data" / class_dir
    for p in sorted(folder.glob("*.*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return p
    raise FileNotFoundError(f"No sample images found in {folder}")


def main() -> None:
    left_img = find_sample_image("Acute Otitis Media")
    right_img = find_sample_image("Normal")

    with TestClient(app) as client:
        # 1. Health Check
        r_health = client.get("/health")
        assert r_health.status_code == 200, f"/health failed: {r_health.text}"
        health = r_health.json()
        print("[PASS] /health ->", health)
        assert "ensemble" in health["available_models"]

        # 2. Single Ear Prediction (Ensemble + Grad-CAM)
        with open(left_img, "rb") as f:
            r_pred = client.post(
                "/api/predict",
                files={"file": (left_img.name, f, "image/jpeg")},
                data={"ear": "left", "model_name": "ensemble"},
            )
        assert r_pred.status_code == 200, f"/api/predict failed: {r_pred.text}"
        pred = r_pred.json()
        assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-3
        cam_bytes = base64.b64decode(pred["gradcam_image_base64"])
        cam_img = Image.open(io.BytesIO(cam_bytes))
        assert cam_img.size == (224, 224)
        print(
            f"[PASS] /api/predict (left, AOM sample) -> {pred['predicted_class']} "
            f"(conf={pred['confidence']:.4f}, H={pred['shannon_entropy']:.4f} bits, "
            f"Grad-CAM={cam_img.size}, {pred['inference_ms']} ms)"
        )

        # 3. Single Model Mode check (EfficientNet-B0)
        with open(right_img, "rb") as f:
            r_eff = client.post(
                "/api/predict",
                files={"file": (right_img.name, f, "image/jpeg")},
                data={"ear": "right", "model_name": "efficientnet"},
            )
        assert r_eff.status_code == 200, f"/api/predict efficientnet failed: {r_eff.text}"
        eff = r_eff.json()
        print(
            f"[PASS] /api/predict (right, Normal sample, efficientnet) -> "
            f"{eff['predicted_class']} (conf={eff['confidence']:.4f})"
        )

        # 4. Bilateral Prediction + Hearing Test Suggestion Bridge
        with open(left_img, "rb") as lf, open(right_img, "rb") as rf:
            r_bi = client.post(
                "/api/predict-bilateral",
                files={
                    "left_image": (left_img.name, lf, "image/jpeg"),
                    "right_image": (right_img.name, rf, "image/jpeg"),
                },
                data={"model_name": "ensemble"},
            )
        assert r_bi.status_code == 200, f"/api/predict-bilateral failed: {r_bi.text}"
        bi = r_bi.json()
        assert bi["hearing_test_suggestion"]["suggest_hearing_test"] is True
        print(
            f"[PASS] /api/predict-bilateral -> Urgency: {bi['overall_urgency']}, "
            f"Suggested Tests: {bi['hearing_test_suggestion']['recommended_tests']}"
        )


if __name__ == "__main__":
    main()
