import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from perturb.perturb import SEVERITIES, perturb_clip


@pytest.mark.parametrize("severity,sigma", [(1, 0.02), (2, 0.05), (3, 0.08)])
def test_noise_sigma_and_independent_frames(severity, sigma):
    frames = np.full((2, 200, 200, 3), 0.5)
    result = perturb_clip({"front": frames}, "gaussian_noise", severity, seed=42)["front"]
    noise = result - frames
    assert abs(noise.mean()) < 0.001
    assert noise.std() == pytest.approx(sigma, rel=0.015)
    assert not np.array_equal(noise[0], noise[1])


@pytest.mark.parametrize("kind,values", [
    ("darkening", (0.5, 0.35, 0.2)),
    ("brightening", (1.5, 1.8, 2.2)),
])
def test_lighting_levels(kind, values):
    frames = np.full((2, 4, 5, 3), 0.2)
    for severity, value in enumerate(values, 1):
        result = perturb_clip({"front": frames}, kind, severity)["front"]
        np.testing.assert_allclose(result, 0.2 * value)


@pytest.mark.parametrize("severity,kernel", [(1, 5), (2, 9), (3, 15)])
def test_horizontal_motion_kernel(severity, kernel):
    impulse = np.zeros((1, 3, 41, 3))
    impulse[:, :, 20, :] = 1.0
    result = perturb_clip({"front": impulse}, "motion_blur", severity)["front"]
    expected = np.zeros_like(impulse)
    expected[:, :, 20 - kernel // 2:21 + kernel // 2, :] = 1.0 / kernel
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(result.sum(axis=2), 1.0)


@pytest.mark.parametrize("severity,beta", [(1, 0.5), (2, 1.0), (3, 1.5)])
def test_fog_scattering_with_unit_depth(severity, beta):
    frame = np.array([0.0, 0.25, 1.0]).reshape(1, 1, 1, 3)
    result = perturb_clip({"front": frame}, "fog", severity)["front"]
    np.testing.assert_allclose(result, frame * np.exp(-beta) + 1 - np.exp(-beta))
    assert result[0, 0, 0, 2] == 1.0


@pytest.mark.parametrize("severity,quality", [(1, 30), (2, 15), (3, 8)])
def test_jpeg_quality_and_roundtrip(monkeypatch, severity, quality):
    save = Image.Image.save
    calls = []

    def record_save(self, fp, *args, **kwargs):
        calls.append(kwargs)
        return save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", record_save)
    frame = np.random.default_rng(5).random((2, 17, 19, 3)).astype(np.float32)
    result = perturb_clip({"front": frame}, "jpeg", severity)["front"]
    assert len(calls) == 2
    assert all(c["quality"] == quality and c["format"] == "JPEG" for c in calls)
    assert result.shape == frame.shape
    assert not np.array_equal(result, frame)


@pytest.mark.parametrize("kind", SEVERITIES)
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_multicamera_multiframe_preserves_input_and_order(kind, dtype):
    def pixels(values, shape):
        array = np.broadcast_to(np.array(values)[:, None, None, None], shape).copy()
        return np.rint(array * 255).astype(dtype) if dtype == np.uint8 else array.astype(dtype)

    # Different frame counts and resolutions need no resizing or synchronization.
    cameras = {"rear": pixels([0.1, 0.3], (2, 4, 7, 3)),
               "front": pixels([0.2, 0.4, 0.6], (3, 6, 5, 3))}
    original = {name: frames.copy() for name, frames in cameras.items()}
    result = perturb_clip(cameras, kind, 2, seed=10)
    assert list(result) == ["rear", "front"]
    rng = np.random.Generator(np.random.PCG64(10))
    for name, frames in cameras.items():
        assert result[name].shape == frames.shape
        assert result[name].dtype == frames.dtype
        assert not np.shares_memory(result[name], frames)
        np.testing.assert_array_equal(frames, original[name])
        for index in range(len(frames)):
            if kind == "gaussian_noise":
                normalized = frames[index].astype(np.float64)
                if dtype == np.uint8:
                    normalized /= 255
                expected = np.clip(normalized + rng.normal(0, 0.05, normalized.shape), 0, 1)
                if dtype == np.uint8:
                    expected = np.rint(expected * 255)
                expected = expected.astype(dtype)
            else:
                expected = perturb_clip({name: frames[index:index + 1]}, kind, 2)[name][0]
            np.testing.assert_array_equal(result[name][index], expected)


def test_seed_reproducibility_and_global_rng_preservation():
    clip = {"rear": np.full((2, 8, 9, 3), 0.5), "front": np.full((2, 8, 9, 3), 0.5)}
    state = np.random.get_state()
    first = perturb_clip(clip, "gaussian_noise", 2, seed=7)
    second = perturb_clip(clip, "gaussian_noise", 2, seed=7)
    third = perturb_clip(clip, "gaussian_noise", 2, seed=8)
    for name in clip:
        np.testing.assert_array_equal(first[name], second[name])
        assert not np.array_equal(first[name], third[name])
    assert not np.array_equal(first["front"], first["rear"])
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])


@pytest.mark.parametrize("kind", SEVERITIES)
@pytest.mark.parametrize("severity", [1, 2, 3])
def test_clipping_and_repeatability(kind, severity):
    frame = np.tile(np.array([0.0, 0.5, 1.0]), (2, 8, 9, 1))
    first = perturb_clip({"front": frame}, kind, severity, seed=4420)["front"]
    second = perturb_clip({"front": frame}, kind, severity, seed=4420)["front"]
    assert np.isfinite(first).all() and first.min() >= 0 and first.max() <= 1
    np.testing.assert_array_equal(first, second)
    if kind == "brightening":
        np.testing.assert_array_equal(first[..., 2], 1.0)
    if kind == "gaussian_noise":
        assert np.any(first == 0) and np.any(first == 1)


@pytest.mark.parametrize("frames", [
    np.zeros((8, 9, 3)), np.zeros((1, 3, 8, 9)), np.zeros((0, 8, 9, 3)),
    np.zeros((1, 0, 9, 3)), np.zeros((1, 8, 9, 3), dtype=np.int16),
    np.full((1, 8, 9, 3), np.nan), np.full((1, 8, 9, 3), np.inf),
    np.full((1, 8, 9, 3), 1.01), np.full((1, 8, 9, 3), -0.01), [[0]],
])
def test_invalid_frames(frames):
    with pytest.raises(ValueError):
        perturb_clip({"front": frames}, "fog", 1)


@pytest.mark.parametrize("severity", [0, 4, -1, 1.0, True, "1"])
def test_invalid_severity(severity):
    with pytest.raises(ValueError):
        perturb_clip({"front": np.zeros((1, 2, 2, 3))}, "fog", severity)


@pytest.mark.parametrize("seed", [-1, None, 1.0, True, "42"])
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        perturb_clip({"front": np.zeros((1, 2, 2, 3))}, "fog", 1, seed=seed)


@pytest.mark.parametrize("cameras", [{}, [], {"": np.zeros((1, 2, 2, 3))}])
def test_invalid_camera_mapping(cameras):
    with pytest.raises(ValueError):
        perturb_clip(cameras, "fog", 1)


def test_unknown_perturbation():
    with pytest.raises(ValueError):
        perturb_clip({"front": np.zeros((1, 2, 2, 3))}, "unknown", 1)


def test_readonly_noncontiguous_input_and_uint8_rounding():
    frames = np.full((2, 3, 8, 3), 255, dtype=np.uint8)[:, :, ::2]
    frames.flags.writeable = False
    result = perturb_clip({"front": frames}, "darkening", 1)["front"]
    np.testing.assert_array_equal(result, 128)
    np.testing.assert_array_equal(frames, 255)


def test_grid_with_supplied_image(tmp_path):
    source = tmp_path / "frame.png"
    Image.new("RGB", (32, 18), (100, 125, 150)).save(source)
    output = tmp_path / "grid.png"
    subprocess.run([sys.executable, "-m", "scripts.perturb_grid", "--image", str(source),
                    "--output", str(output)], check=True, cwd=Path(__file__).resolve().parents[1])
    with Image.open(output) as grid:
        assert grid.size == (1920, 1865)
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert not metadata["is_demo"]
    assert metadata["source_dimensions"] == [32, 18]
    assert len(metadata["severity_values"]) == 6
    assert not metadata["model_experiment_performed"]
