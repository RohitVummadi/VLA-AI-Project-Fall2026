# Student E: camera perturbations

## Inspection and scope

Inspected the root README, every tracked source path, and all 12 pages of
`main.pdf` (the Week 2 literature review). No on-disk AGENTS.md exists in this
checkout or its parent instruction locations; the AGENTS.md instructions supplied
in chat apply. The checkout initially had no Python code, camera loader, camera
schema, dataset frames, depth maps, model runner, or Week 3 report. The existing
README specifies model-output JSONL fields, including `clip_id`, `seed`, and
`perturbation`, but does not specify image inputs.

The interface below is therefore a proposed local contract, not a verified
dataset/model interface. No teammate code was changed. This component contains
only perturbation code, its tests, dependency versions, and a visualization script.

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

Before integration, the sampling owner needs to confirm camera names, RGB order,
layout, dtype, range, and timestamps. No existing callers or exports need migration
in this checkout. Pass `changed` to the model in place of `cameras`; keep clip IDs,
timestamps, vehicle state, trajectories, and labels unchanged. This handoff has not
been tested against a dataset or model.

For future runs, retain all required root-README JSONL fields and record a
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

No real or estimated depth exists in this checkout. The implementation explicitly
uses \(d(x)=1\) for every pixel, frame, and camera, a dimensionless constant-depth
approximation. Transmission is approximately 0.6065, 0.3679, and 0.2231. This is a
uniform haze blend derived from the scattering equation, not distance-aware fog,
metric visibility, or a reproduction of a cited paper's fog implementation.
Replace it with aligned, calibrated per-frame depth before making physical fog
claims. No depth-estimation model or undocumented synthetic geometry is used.

## Dependencies and exact commands

Run from the repository root. Verified on Python 3.14.7 with NumPy 2.5.2,
Pillow 12.3.0, and pytest 9.1.1. Those packages were already installed; no new
runtime packages were needed for this component. The pinned file records this
tested environment; other versions have not been checked.

For a fresh environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r perturb/requirements.txt
.venv/bin/python -m pytest perturb/test_perturb.py -q
.venv/bin/python -m scripts.perturb_grid --seed 4420 --output artifacts/perturb/example_grid.png
```

Commands actually run using the installed environment:

```sh
python3 -m pytest perturb/test_perturb.py -q
python3 -m scripts.perturb_grid --seed 4420 --output artifacts/perturb/example_grid.png
git diff --check
```

Result: 78 tests passed. Tests check actual noise statistics, lighting values,
blur impulse responses, fog equations, JPEG encoder quality, clipping, seeded
repeatability, global RNG preservation, input validation, unchanged source pixels,
uint8 rounding, multiple cameras and frames, read-only/strided inputs, and the
grid script with a supplied image. These are component checks, not model tests.

The generated grid was opened and visually inspected. It contains six rows and
four columns: a clean reference followed by levels 1, 2, and 3 for each condition.
The source is a deterministic synthetic road drawing, clearly labeled in the
grid and metadata because no actual dataset frames were available. Grid display
tiles fit within 480 by 270 pixels; perturbations run at the source resolution
before display resizing.

Outputs:

- `artifacts/perturb/example_grid.png`: 1920 by 1865 pixel grid.
- `artifacts/perturb/example_grid.json`: source, seed, settings, dimensions,
  dependency versions, approximation, and explicit no-model-experiment flag.

Generated artifacts stay local under the existing gitignore rule. To use a real
frame later, supply its path without changing the script:

```sh
python3 -m scripts.perturb_grid --image /path/to/dataset/frame.jpg --seed 4420 --output artifacts/perturb/dataset_grid.png
```

The script labels this as a user-supplied image; it cannot verify dataset provenance.

## Paper methods draft

We implemented six camera-input perturbations, each at three fixed severity
levels: Gaussian noise, darkening, brightening, horizontal motion blur, synthetic
haze, and JPEG compression. Each condition applies uniformly in type and severity
across every camera and frame in a clip. Gaussian realizations are independent
across pixels and frames and are controlled by a logged seed. Camera order, frame
order, resolution, and input dtype are preserved. Haze follows the atmospheric
scattering equation above with white atmospheric light and a constant unit-depth
approximation because depth data is unavailable. Component tests and a labeled
synthetic example grid validate the implementation. No model inference,
trajectory evaluation, or robustness comparison has yet been performed with
this component; no robustness benefit or degradation is established.

## Week 3 report contribution and handoff

Student E completed the perturbation module, 78 passing component tests, a
visually checked 18-condition demo grid, and the methods draft above. Existing
Week 2 notes motivate studying prediction instability, but do not establish
results for this implementation.

Pending inputs for the coordinated Week 3 report:

- Sampling owner: confirm the camera contract, supply a permitted dataset frame,
  and provide clip IDs, split, and frame selection for paired clean/corrupt runs.
- Model runner: record model/checkpoint, sampling settings, seeds, runtime, and
  cached outputs for matching clean and perturbed clips.
- Parsing/selection owners: provide implemented interfaces and validation status.
- Evaluation owner: provide agreed metrics and paired results with sample counts.
  Distinguish clean-versus-perturbed prediction deviation from error against
  ground truth. Follow the root README's dev-only tuning and frozen-test rules.
- Student E: replace the demo grid with verified dataset imagery when available,
  assemble the supplied sections, and add measured results only after inference
  and evaluation are complete.

These are handoff requests, not completed integrations or messages sent to the
team. Model integration, physical realism, and model robustness remain untested.
