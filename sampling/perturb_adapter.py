"""Convert the official camera tensor to RGB clips for image perturbations."""

import numpy as np

from perturb.perturb import perturb_clip


def perturb_image_frames(image_frames, camera_indices, kind, severity, seed):
    """Return uint8 (camera, frame, channel, height, width) on CPU."""
    import torch

    if not isinstance(image_frames, torch.Tensor) or image_frames.ndim != 5:
        raise ValueError("Expected a five-dimensional camera tensor")
    if image_frames.dtype != torch.uint8 or image_frames.device.type != "cpu":
        raise ValueError("Expected CPU uint8 camera images before normalization")
    if image_frames.shape[2] != 3 or any(size == 0 for size in image_frames.shape):
        raise ValueError("Expected nonempty (camera, frame, 3, height, width)")
    if len(camera_indices) != image_frames.shape[0]:
        raise ValueError("Camera indices must match camera images")
    names = [f"camera_{int(index)}" for index in camera_indices]
    if len(set(names)) != len(names):
        raise ValueError("Camera indices must be unique")

    # Keep the loader's sorted camera order and chronological frame order.
    rgb = {
        name: image_frames[i].permute(0, 2, 3, 1).contiguous().numpy()
        for i, name in enumerate(names)
    }
    changed = perturb_clip(rgb, kind, severity, seed=seed)
    stacked = np.stack([changed[name] for name in names])
    return torch.from_numpy(stacked).permute(0, 1, 4, 2, 3).contiguous()
