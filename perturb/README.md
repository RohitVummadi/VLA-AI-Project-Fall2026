# Camera perturbations, Student E

Six image perturbations at three severity levels, with component tests and an
example-grid generator. The module is available alongside the sampler and
evaluation code in `main`, but it is not connected to GPU inference. No paired
clean/corrupt model results are established by these component tests.

## Camera interface and integration

```python
from perturb.perturb import perturb_clip

# Use the loader's existing camera names and chronological frame order.
# front_rgb and rear_rgb are NumPy arrays with shape (T, H, W, 3).
cameras = {"front": front_rgb, "rear": rear_rgb}
changed = perturb_clip(cameras, "gaussian_noise", 2, seed=4420)
```

Inputs are a nonempty mapping from nonempty camera names to RGB NumPy arrays
shaped `(T, H, W, 3)`. Supported dtypes are `uint8` in `[0,255]`, or `float32`
and `float64` in `[0,1]`. Float inputs must be finite. Empty dimensions, other
dtypes, and other layouts are rejected rather than guessed. BGR, CHW, PIL images,
Torch tensors, and model-standardized values need an adapter at the loader
boundary. Apply perturbations after RGB decoding and before model normalization.

The returned plain dict retains camera insertion order. Every output retains its
camera's dtype, frame order, dimensions, and frame count. Cameras may have different
resolutions and frame counts. All outputs own new arrays; inputs, including
read-only or strided arrays, are not modified. Metadata stays with the caller,
outside this image-only mapping. The function does not reorder or align timestamps.

Internal calculations use float64 normalized pixels. Results are clipped to
`[0,1]`; uint8 outputs use nearest-even rounding after multiplying by 255.
Integer conversion therefore introduces expected quantization. One call applies
one perturbation and severity to every camera frame; conditions are not combined.

The merged sampler does not call this module. Before connecting it, confirm camera
names, RGB order, layout, dtype, range, and timestamps at the loader boundary.
Pass `changed` to the model in place of `cameras`; keep clip IDs, timestamps,
vehicle state, trajectories, and labels unchanged. This interface has not been
validated against the model loader.

For future runs, retain the [shared JSONL fields](../README.md#shared-output-contract) and record a
`perturbation` value such as:

```json
{"type": "gaussian_noise", "severity": 2, "sigma": 0.05, "seed": 4420}
```

Also record the perturbation seed separately if the existing `seed` field is the
model-sampling seed. Record camera order, frame selection, dependency versions,
and the implementation revision in the run configuration. Fog records must state
`depth_source: constant_unit_approximation` and `atmospheric_light: [1,1,1]`.
Include these settings in cache keys. Model outputs still belong in shared
Palmetto storage as required by the root README; this module produces no model
records.

## Severity settings

| API name | Level 1 | Level 2 | Level 3 | Implementation |
| --- | --- | --- | --- | --- |
| `gaussian_noise` | 0.02 | 0.05 | 0.08 | Zero-mean Gaussian sigma on `[0,1]` |
| `darkening` | 0.5 | 0.35 | 0.2 | Pixel multiplier |
| `brightening` | 1.5 | 1.8 | 2.2 | Pixel multiplier, then clipping |
| `motion_blur` | 5 | 9 | 15 | Horizontal normalized box kernel, edge replication |
| `fog` | 0.5 | 1.0 | 1.5 | Scattering beta with approximate depth |
| `jpeg` | 30 | 15 | 8 | Pillow JPEG encode/decode quality, 4:4:4 subsampling |

Blur preserves image size even when the kernel exceeds image width. JPEG encodes
each frame independently in memory, using an 8-bit RGB intermediate even for float
inputs. Float JPEG outputs thus have 8-bit precision. Neither JPEG quality nor
image perturbation severity implies a measured model-performance change.

## Random-noise policy

`seed` defaults to 0 and must be a nonnegative Python integer. Each call creates
a local NumPy PCG64 generator. Noise samples are independent across pixels, color
channels, frames, and cameras. The type and sigma stay fixed throughout the clip;
the noise realization is not copied between frames. This models temporally
independent sensor noise, not temporally correlated noise or fixed-pattern noise.
It may introduce temporal flicker.

The same input, seed, camera insertion order, frame order, condition, severity,
and dependency environment reproduce the output. Traversal consumes the generator
in camera order and then frame order; changing those orders or earlier frame
sizes changes later noise samples. Model sampling and NumPy's global RNG are not
affected. Non-noise conditions do not depend on the seed. Across noise severities,
the same seed uses the same standard-normal realization scaled by sigma, allowing
paired comparisons. Clip-specific seeds should be assigned and logged by the
runner if independent realizations across clips are needed. JPEG byte-level
reproducibility across different Pillow/libjpeg builds is not guaranteed.

## Fog equation and approximation

Atmospheric scattering uses

\[
I(x) = J(x)t(x) + A\bigl(1-t(x)\bigr),\qquad
t(x) = \exp\bigl(-\beta d(x)\bigr).
\]

Here, \(J\) is the normalized clean RGB image, \(I\) is the fogged image, and
\(A=(1,1,1)\) is white atmospheric light. Beta takes the three specified levels.

This module does not load or estimate depth. The implementation explicitly
uses \(d(x)=1\) for every pixel, frame, and camera, a dimensionless constant-depth
approximation. Transmission is approximately 0.6065, 0.3679, and 0.2231. This is a
uniform haze blend derived from the scattering equation, not distance-aware fog,
metric visibility, or a reproduction of a cited paper's fog implementation.
Replace it with aligned, calibrated per-frame depth before making physical fog
claims. No depth-estimation model or undocumented synthetic geometry is used.

## Dependencies and commands

Run from the repository root. This component was tested with Python 3.14.7,
NumPy 2.5.2, Pillow 12.3.0, and pytest 9.1.1. The packages are pinned in
[requirements.txt](requirements.txt). Use a separate environment from the
official Python 3.12 GPU model environments.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r perturb/requirements.txt
.venv/bin/python -m pytest perturb/test_perturb.py -q
.venv/bin/python -m scripts.perturb_grid --seed 4420 --output artifacts/perturb/example_grid.png
```

The 78 component tests cover noise statistics, lighting, blur, fog, JPEG quality,
clipping, repeatability, input validation, dtype preservation, multiple cameras
and frames, and the example-grid script. These are image-component checks, not
model-performance tests.

Without `--image`, the grid uses a labeled synthetic road drawing. The script
writes a 1920-by-1865 PNG and JSON metadata with the source, seed, settings,
dependency versions, and approximation details. Generated artifacts remain local
under the existing ignore rules.

To use a supplied image:

```sh
.venv/bin/python -m scripts.perturb_grid --image /path/to/frame.jpg --seed 4420 --output artifacts/perturb/dataset_grid.png
```

The script records the supplied source; it does not verify dataset provenance.

## Remaining integration work

Connect the RGB camera adapter to the sampler, choose matching clean and corrupt
clips, and record perturbation settings in run metadata and cache keys. Evaluate
aligned model trajectories with the [evaluation functions](../eval/metrics.py).
Distinguish prediction changes from error against ground truth.

The existing [Week 3 report](../output/pdf/Project5_Week3_Report.pdf) and
[report sources](../eval/reports/week3/) preserve the earlier report state.
Use [Student A's latest handoff](../submission/student-a/LATEST.md) for its later
delivered sampling evidence. Older missing-input lists are dated snapshots, not
a current inventory of this merged repository.
