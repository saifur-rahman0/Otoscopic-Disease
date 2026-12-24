"""
Otoscopic AI Model Service
==========================
Loads the trained ResNet-50, EfficientNet-B0, and DenseNet-121 checkpoints,
runs single-model or normalized weighted soft-voting ensemble inference,
computes Shannon entropy diagnostic uncertainty, and generates Grad-CAM overlays.
"""

from __future__ import annotations

import base64
import gc
import io
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMG_SIZE = 224
MODELS_DIR = PROJECT_ROOT / "Models"

CLASS_NAMES: List[str] = [
    "Acute Otitis Media",
    "Cerumen Impaction",
    "Chronic Otitis Media",
    "Myringosclerosis",
    "Normal",
]

CLASS_DESCRIPTIONS: Dict[str, str] = {
    "Acute Otitis Media": (
        "Acute inflammation of the middle ear with erythematous, bulging "
        "tympanic membrane and purulent effusion."
    ),
    "Cerumen Impaction": (
        "Occlusion of the external auditory canal by accumulated cerumen "
        "(earwax), obscuring the tympanic membrane."
    ),
    "Chronic Otitis Media": (
        "Persistent or recurrent inflammation with tympanic membrane "
        "perforation, discharge, or structural retraction."
    ),
    "Myringosclerosis": (
        "Hyalinization and calcification plaques within the fibrous layer "
        "of the tympanic membrane."
    ),
    "Normal": (
        "Healthy, translucent pearly-gray tympanic membrane with crisp "
        "light reflex and visible malleus handle."
    ),
}


class GradCAM:
    """Grad-CAM implementation for PyTorch CNNs."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self.hooks = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, _module, _inp, output):
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()
        output = self.model(input_tensor)
        if target_class is None:
            target_class = int(output.argmax(dim=1).item())

        score = output[0, target_class]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            return np.zeros((input_tensor.size(2), input_tensor.size(3)), dtype=np.float32)

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.size(2), input_tensor.size(3)),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        c_min, c_max = float(np.min(cam_np)), float(np.max(cam_np))
        if c_max > c_min:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np

    def remove_hooks(self) -> None:
        for h in self.hooks:
            h.remove()


def overlay_gradcam(rgb_img: np.ndarray, cam_heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    if rgb_img.max() <= 1.0:
        base = (rgb_img * 255).astype(np.uint8)
    else:
        base = rgb_img.astype(np.uint8)
    h, w = base.shape[:2]
    cam_resized = cv2.resize(cam_heatmap, (w, h))
    heatmap_u8 = (np.clip(cam_resized, 0.0, 1.0) * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return (alpha * heatmap_rgb + (1.0 - alpha) * base).astype(np.uint8)

# Proportional to notebook ensemble weights (sum normalized to 1.0)
RAW_ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "efficientnet": 0.30,
    "densenet": 0.20,
    "resnet50": 0.15,
}

CLINICAL_TRIAGE: Dict[str, Dict[str, Any]] = {
    "Acute Otitis Media": {
        "urgency": "Urgent",
        "urgency_level": 4,
        "action": (
            "Prompt medical evaluation recommended for suspected acute middle-ear "
            "inflammation/effusion. An ENT or primary physician should assess for "
            "antibiotic and analgesic therapy."
        ),
        "hearing_bridge_reason": (
            "Acute middle-ear fluid and tympanic membrane bulging often dampen "
            "ossicular conduction by 15–35 dB HL. Screen both ears with Pure Tone "
            "Audiometry (PTA) and Speech-in-Noise (SIN) to assess functional impact."
        ),
        "recommended_tests": [
            "Pure Tone Audiometry (PTA)",
            "Modified Hughson-Westlake Test",
            "Speech-in-Noise (SIN) Test",
        ],
    },
    "Cerumen Impaction": {
        "urgency": "Routine",
        "urgency_level": 2,
        "action": (
            "Ear canal appears obstructed by cerumen (earwax). Avoid cotton swabs; "
            "consult a clinician for safe ceruminolytic drops, irrigation, or "
            "micro-suction removal."
        ),
        "hearing_bridge_reason": (
            "Ear canal occlusion commonly causes a temporary 15–40 dB conductive "
            "hearing attenuation. Run Pure Tone Audiometry or Quick Screening to "
            "quantify current attenuation before and after wax removal."
        ),
        "recommended_tests": [
            "Online Hearing Test",
            "Pure Tone Audiometry (PTA)",
            "Frequency Hearing Test",
        ],
    },
    "Chronic Otitis Media": {
        "urgency": "Specialist ENT",
        "urgency_level": 3,
        "action": (
            "Findings suggest chronic tympanic perforation, retraction, or "
            "persistent discharge. Schedule an Otolaryngologist (ENT) visit for "
            "microscopic ear care and formal audiological evaluation."
        ),
        "hearing_bridge_reason": (
            "Chronic tympanic perforation or ossicular damage frequently produces "
            "20–50+ dB conductive or mixed hearing loss. Comprehensive PTA, "
            "Hughson-Westlake, and Digits-in-Noise testing is strongly advised."
        ),
        "recommended_tests": [
            "Pure Tone Audiometry (PTA)",
            "Modified Hughson-Westlake Test",
            "Digits-in-Noise (DIN) Test",
        ],
    },
    "Myringosclerosis": {
        "urgency": "Observation",
        "urgency_level": 1,
        "action": (
            "Chalky calcified plaques on the tympanic membrane are typically benign "
            "sequelae of prior ear infections. Routine monitoring and baseline "
            "audiometry are advised."
        ),
        "hearing_bridge_reason": (
            "Tympanic membrane calcification can stiffen the eardrum and reduce "
            "high-frequency transmission. Check thresholds with PTA and Extended "
            "High-Frequency (9–16 kHz) testing."
        ),
        "recommended_tests": [
            "Pure Tone Audiometry (PTA)",
            "Extended High-Frequency Hearing Test",
        ],
    },
    "Normal": {
        "urgency": "Healthy",
        "urgency_level": 0,
        "action": (
            "Tympanic membrane appears pearly-gray and structurally intact. "
            "Continue routine preventive ear hygiene and avoid noisy environments "
            "without protection."
        ),
        "hearing_bridge_reason": (
            "Your outer and middle ear structures appear clear! Take a baseline "
            "Hearing & Speech-in-Noise test to confirm inner-ear (cochlear) and "
            "neural auditory health."
        ),
        "recommended_tests": [
            "Online Hearing Test",
            "Digits-in-Noise (DIN) Test",
            "Extended High-Frequency Hearing Test",
        ],
    },
}


def _build_resnet50(num_classes: int = 5) -> nn.Module:
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, num_classes),
    )
    return model


def _build_efficientnet_b0(num_classes: int = 5) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def _build_densenet121(num_classes: int = 5) -> nn.Module:
    model = models.densenet121(weights=None)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, num_classes),
    )
    return model


def _encode_png_base64(rgb_array: np.ndarray) -> str:
    pil_img = Image.fromarray(rgb_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OtoscopicModelService:
    """Singleton-style service managing PyTorch models and Grad-CAM."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.models: Dict[str, nn.Module] = {}
        self.target_layers: Dict[str, nn.Module] = {}
        self.load_all_models()

    def load_all_models(self) -> None:
        specs = {
            "resnet50": (
                MODELS_DIR / "best_resnet50.pth",
                _build_resnet50,
                lambda m: m.layer4[-1],
            ),
            "efficientnet": (
                MODELS_DIR / "best_efficientnet.pth",
                _build_efficientnet_b0,
                lambda m: m.features[-1],
            ),
            "densenet": (
                MODELS_DIR / "best_densenet.pth",
                _build_densenet121,
                lambda m: m.features.denseblock4,
            ),
        }
        for key, (ckpt_path, builder, layer_fn) in specs.items():
            if not ckpt_path.exists():
                continue
            net = builder(num_classes=len(CLASS_NAMES)).to(self.device)
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            net.load_state_dict(state)
            del state
            for mod in net.modules():
                if hasattr(mod, "inplace"):
                    mod.inplace = False
            net.eval()
            self.models[key] = net
            self.target_layers[key] = layer_fn(net)
        gc.collect()

        if not self.models:
            raise RuntimeError(
                f"No trained checkpoints found in {MODELS_DIR}. "
                "Expected best_resnet50.pth, best_efficientnet.pth, or best_densenet.pth."
            )

    def available_models(self) -> List[str]:
        keys = list(self.models.keys())
        if len(keys) > 1:
            return ["ensemble"] + keys
        return keys

    def _infer_single(self, model_key: str, input_tensor: torch.Tensor) -> np.ndarray:
        net = self.models[model_key]
        with torch.no_grad():
            logits = net(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return probs

    def _compute_gradcam(
        self, model_key: str, input_tensor: torch.Tensor, target_class: int
    ) -> np.ndarray:
        net = self.models[model_key]
        layer = self.target_layers[model_key]
        cam_engine = GradCAM(net, layer)
        try:
            heatmap = cam_engine.generate(input_tensor, target_class=target_class)
        finally:
            cam_engine.remove_hooks()
        return heatmap

    def predict_image(
        self,
        image_bytes: bytes,
        ear: str = "left",
        model_name: str = "ensemble",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        display_rgb = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE)))
        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        requested = model_name.lower().strip()
        per_model_probs: Dict[str, Dict[str, float]] = {}

        if requested == "ensemble":
            active_keys = [k for k in self.models.keys()]
            weight_sum = sum(RAW_ENSEMBLE_WEIGHTS.get(k, 1.0) for k in active_keys)
            ensemble_probs = np.zeros(len(CLASS_NAMES), dtype=np.float64)

            for k in active_keys:
                probs_k = self._infer_single(k, input_tensor)
                w_k = RAW_ENSEMBLE_WEIGHTS.get(k, 1.0) / weight_sum
                ensemble_probs += w_k * probs_k
                per_model_probs[k] = {
                    cls: round(float(probs_k[i]), 6)
                    for i, cls in enumerate(CLASS_NAMES)
                }
            final_probs = ensemble_probs
            # DenseNet-121 has the lowest ECE of the single networks (0.055, leak-free test set)
            cam_model_key = (
                "densenet"
                if "densenet" in self.models
                else ("efficientnet" if "efficientnet" in self.models else active_keys[0])
            )
        else:
            if requested not in self.models:
                raise ValueError(
                    f"Model '{model_name}' not loaded. Available: {self.available_models()}"
                )
            final_probs = self._infer_single(requested, input_tensor)
            per_model_probs[requested] = {
                cls: round(float(final_probs[i]), 6)
                for i, cls in enumerate(CLASS_NAMES)
            }
            cam_model_key = requested

        final_probs = final_probs / (np.sum(final_probs) + 1e-12)
        pred_idx = int(np.argmax(final_probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(final_probs[pred_idx])

        # Shannon entropy H(p) in bits (max = log2(5) ~= 2.3219)
        entropy = float(-np.sum(final_probs * np.log2(np.clip(final_probs, 1e-12, 1.0))))
        if entropy < 0.35:
            uncertainty_label = "High Certainty"
        elif entropy < 0.85:
            uncertainty_label = "Moderate Certainty"
        else:
            uncertainty_label = "High Uncertainty (Clinical Review Advised)"

        # Compute Grad-CAM overlay
        cam_map = self._compute_gradcam(cam_model_key, input_tensor, pred_idx)
        overlay_rgb = overlay_gradcam(display_rgb, cam_map, alpha=0.45)

        # Pure heatmap visualization
        heatmap_u8 = (np.clip(cam_map, 0.0, 1.0) * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        triage = CLINICAL_TRIAGE[pred_class]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "ear": ear.lower(),
            "model_used": requested,
            "gradcam_backbone": cam_model_key,
            "predicted_class": pred_class,
            "predicted_index": pred_idx,
            "confidence": round(confidence, 6),
            "shannon_entropy": round(entropy, 6),
            "max_entropy": round(float(np.log2(len(CLASS_NAMES))), 6),
            "uncertainty_label": uncertainty_label,
            "probabilities": {
                cls: round(float(final_probs[i]), 6)
                for i, cls in enumerate(CLASS_NAMES)
            },
            "per_model_probabilities": per_model_probs,
            "clinical_description": CLASS_DESCRIPTIONS[pred_class],
            "urgency": triage["urgency"],
            "urgency_level": triage["urgency_level"],
            "triage_recommendation": triage["action"],
            "hearing_bridge_reason": triage["hearing_bridge_reason"],
            "recommended_hearing_tests": triage["recommended_tests"],
            "original_image_base64": _encode_png_base64(display_rgb),
            "gradcam_image_base64": _encode_png_base64(overlay_rgb),
            "heatmap_only_base64": _encode_png_base64(heatmap_rgb),
            "inference_ms": round(elapsed_ms, 2),
        }
