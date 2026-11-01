"""Clip-wide RGB perturbations. See README.md for the proposed camera contract."""

from collections.abc import Mapping
from io import BytesIO

import numpy as np
from PIL import Image


SEVERITIES = {
    "gaussian_noise": (0.02, 0.05, 0.08),
    "darkening": (0.5, 0.35, 0.2),
    "brightening": (1.5, 1.8, 2.2),
    "motion_blur": (5, 9, 15),
    "fog": (0.5, 1.0, 1.5),
    "jpeg": (30, 15, 8),
}


def _apply(frame, kind, value, rng):
    if kind == "gaussian_noise":
        return frame + rng.normal(0.0, value, frame.shape)
    if kind in ("darkening", "brightening"):
        return frame * value
    if kind == "motion_blur":
        radius = value // 2
        padded = np.pad(frame, ((0, 0), (radius, radius), (0, 0)), mode="edge")
        return np.lib.stride_tricks.sliding_window_view(
            padded, value, axis=1
        ).mean(axis=-1)
    if kind == "fog":
        # shortcut: constant unit depth, replace with aligned depth when available.
        transmission = np.exp(-value * 1.0)
        return frame * transmission + 1.0 * (1.0 - transmission)
    with BytesIO() as buffer:
        pixels = np.rint(frame * 255.0).astype(np.uint8)
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=value, subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return np.asarray(decoded.convert("RGB"), dtype=np.float64) / 255.0


def perturb_clip(cameras, perturbation, severity, *, seed=0):
    """Return a new camera dict with one condition applied to every frame.

    Input: ordered mapping[str, ndarray[T,H,W,3]], RGB uint8 [0,255] or
    float32/float64 [0,1]. Output retains key order, shapes and dtypes.
    Noise draws are independent across pixels, channels, frames and cameras.
    The seed and mapping/frame order together determine the noise realization.
    """
    if not isinstance(perturbation, str) or perturbation not in SEVERITIES:
        raise ValueError(f"perturbation must be one of {tuple(SEVERITIES)}")
    if type(severity) is not int or severity not in (1, 2, 3):
        raise ValueError("severity must be an integer from 1 to 3")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(cameras, Mapping) or not cameras:
        raise ValueError("cameras must be a nonempty mapping")
    for name, frames in cameras.items():
        if not isinstance(name, str) or not name:
            raise ValueError("camera names must be nonempty strings")
        if not isinstance(frames, np.ndarray):
            raise ValueError(f"{name}: expected a NumPy array")
        if frames.ndim != 4 or frames.shape[-1] != 3 or any(n == 0 for n in frames.shape):
            raise ValueError(f"{name}: expected nonempty (T,H,W,3) RGB frames")
        if frames.dtype not in (np.dtype("uint8"), np.dtype("float32"), np.dtype("float64")):
            raise ValueError(f"{name}: expected uint8, float32 or float64")
        if frames.dtype != np.uint8 and (
            not np.isfinite(frames).all() or np.any(frames < 0) or np.any(frames > 1)
        ):
            raise ValueError(f"{name}: float pixels must be finite and in [0,1]")

    rng = np.random.Generator(np.random.PCG64(seed))
    value = SEVERITIES[perturbation][severity - 1]
    result = {}
    for name, frames in cameras.items():
        output = np.empty_like(frames)
        for index, frame in enumerate(frames):
            normalized = frame.astype(np.float64)
            if frames.dtype == np.uint8:
                normalized /= 255.0
            changed = np.clip(_apply(normalized, perturbation, value, rng), 0.0, 1.0)
            if frames.dtype == np.uint8:
                changed = np.rint(changed * 255.0)
            output[index] = changed
        result[name] = output
    return result
