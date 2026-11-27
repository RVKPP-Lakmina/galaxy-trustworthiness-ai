"""Grad-CAM via captum LayerGradCam on model.target_layer (predicted class by default)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x, target=None):
    """x: (B,3,H,W) float. Returns (cam (B,H,W) in [0,1], target class (B,)).
    ReLU'd, bilinearly upsampled, min-max normalised per image."""
    from captum.attr import LayerGradCam
    was_training = model.training
    model.eval()
    x = x.clone().requires_grad_(True)
    with torch.enable_grad():
        if target is None:
            with torch.no_grad():
                target = model(x).argmax(1)
        elif isinstance(target, int):
            target = torch.full((x.shape[0],), target, device=x.device, dtype=torch.long)
        cam = LayerGradCam(model, model.target_layer).attribute(x, target=target, relu_attributions=True)
        cam = F.interpolate(cam.detach(), size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    mn, mx = flat.min(1)[0][:, None, None], flat.max(1)[0][:, None, None]
    cam = ((cam - mn) / (mx - mn + 1e-8)).cpu().numpy()
    model.train(was_training)
    return cam, target.cpu().numpy()


def overlay(img_uint8, cam, alpha=0.45):
    """img (H,W,3) uint8, cam (H,W) in [0,1] -> blended uint8 image (jet colormap)."""
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    return np.clip((1 - alpha) * img_uint8 + alpha * heat, 0, 255).astype(np.uint8)
