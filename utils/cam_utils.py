"""
Explainability Utilities: Grad-CAM and Feature Attribution for Otoscopy
======================================================================
Provides Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize
salient anatomical regions in otoscopic disease recognition.
"""

from typing import Optional, Tuple
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None


class GradCAM:
    """
    Grad-CAM implementation for PyTorch convolutional neural networks.
    Hooks into the final convolutional layer to capture feature maps and gradients.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate(self, input_tensor: "torch.Tensor", target_class: Optional[int] = None) -> np.ndarray:
        """
        Generates Grad-CAM heatmap for a single input tensor.
        Supports both 4D CNN feature maps (B, C, H, W) and 3D Transformer token embeddings (B, N, D).
        
        Args:
            input_tensor: 4D Tensor (1, C, H, W).
            target_class: Target class index. If None, uses top predicted class.
            
        Returns:
            2D numpy array heatmap normalized between [0, 1].
        """
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        score = output[0, target_class]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            return np.zeros((input_tensor.size(2), input_tensor.size(3)), dtype=np.float32)

        # 1. Standard 4D CNN feature maps: (B, Channels, Height, Width)
        if self.gradients.dim() == 4:
            weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=(input_tensor.size(2), input_tensor.size(3)), mode="bilinear", align_corners=False)
            cam = cam.squeeze().cpu().numpy()

        # 2. Vision Transformer 3D token representations: (B, Num_tokens, Embed_dim)
        elif self.gradients.dim() == 3:
            seq_len = self.gradients.size(1)
            if seq_len == 197:  # 1 CLS token + 196 spatial patches (14x14)
                grads = self.gradients[:, 1:, :]
                acts = self.activations[:, 1:, :]
                side = 14
            else:
                grads = self.gradients
                acts = self.activations
                side = int(np.sqrt(seq_len))

            weights = torch.mean(grads, dim=-1, keepdim=True)
            cam = torch.sum(weights * acts, dim=-1)
            cam = F.relu(cam)
            cam = cam.reshape(cam.size(0), 1, side, side)
            cam = F.interpolate(cam, size=(input_tensor.size(2), input_tensor.size(3)), mode="bilinear", align_corners=False)
            cam = cam.squeeze().cpu().numpy()
        else:
            cam = np.zeros((input_tensor.size(2), input_tensor.size(3)), dtype=np.float32)

        # Normalize to [0, 1]
        cam_min, cam_max = np.min(cam), np.max(cam)
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()


def overlay_gradcam(
    rgb_img: np.ndarray,
    cam_heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "jet"
) -> np.ndarray:
    """
    Overlays a 2D Grad-CAM heatmap onto an RGB image.
    
    Args:
        rgb_img: 2D/3D image array scaled [0, 1] or [0, 255].
        cam_heatmap: 2D array [H, W] scaled [0, 1].
        alpha: Transparency blending factor.
        colormap: Matplotlib colormap name ('jet', 'turbo', 'inferno').
        
    Returns:
        Blended RGB uint8 image [H, W, 3].
    """
    import cv2
    if rgb_img.max() <= 1.0:
        rgb_img = (rgb_img * 255).astype(np.uint8)
    else:
        rgb_img = rgb_img.astype(np.uint8)

    # Resize heatmap to match image dimensions
    h, w = rgb_img.shape[:2]
    cam_resized = cv2.resize(cam_heatmap, (w, h))

    # Apply colormap
    cmap = plt.get_cmap(colormap)
    heatmap_colored = (cmap(cam_resized)[:, :, :3] * 255).astype(np.uint8)

    # Blend
    blended = (alpha * heatmap_colored + (1.0 - alpha) * rgb_img).astype(np.uint8)
    return blended


def generate_synthetic_cam(shape: Tuple[int, int] = (224, 224), center_bias: float = 0.7) -> np.ndarray:
    """
    Generates a realistic Gaussian activation heatmap for testing/demo visualizations.
    """
    h, w = shape
    y, x = np.ogrid[:h, :w]
    cx = w * (0.45 + np.random.uniform(-0.1, 0.1))
    cy = h * (0.48 + np.random.uniform(-0.1, 0.1))
    sigma = min(h, w) * np.random.uniform(0.18, 0.28)
    
    dist_sq = (x - cx) ** 2 + (y - cy) ** 2
    heatmap = np.exp(-dist_sq / (2 * sigma ** 2))
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-12)
    return heatmap
