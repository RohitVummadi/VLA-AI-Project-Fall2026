# Week 4: remaining comparison and collision evidence

## Headroom completeness

| Model | K | Temperature | Complete dev clips | Missing/failed clips |
|---|---:|---:|---:|---:|
| Alpamayo 1 | 1 | 0.6 | 300 | 0 |
| Alpamayo 1 | 16 | 0.6 | 300 | 0 |
| Alpamayo 1 | 16 | 0.8 | 299 | 1 |
| Alpamayo 1 | 16 | 1.0 | 299 | 1 |
| Alpamayo 1.5 | 16 | 0.6 | 297 | 3 |
| Alpamayo 1.5 | 16 | 0.8 | 287 | 13 |
| Alpamayo 1.5 | 16 | 1.0 | 254 | 46 |
| Alpamayo 1.5 | 1 | 0.6 | 299 | 1 |
| Alpamayo 1.5 | 32 | 1.0 | 239 | 61 |

Only Alpamayo 1 K1 and K16/T0.6 support the full 300-dev comparison. Other configurations remain incomplete; their saved valid subsets must not be substituted for the required full-dev runs or used to select a best temperature. Instructor check (a), which requires Alpamayo 1.5 at its best temperature, is unestablished rather than a numerical pass/fail.

All failed Alpamayo 1.5 groups report nonempty-reasoning validation failures. The archived logs do not prove the precise native-generation cause for each group. Preserve failed-attempt provenance. Do not fill missing samples, silently remove clips, or repeatedly regenerate until a favorable output appears. Any recovery must record which clip was rerun, seeds, source/model/data revisions and changed settings; changes affecting generation require a consistent comparison protocol.

The two original-model missing clips are:
- T0.8: 3a2b90d6-8b5c-441b-a7f3-25685b696c27
- T1.0: fa4d0329-903c-4c53-a494-a0be4b126cd8

## What to obtain from Zach / GPU operator

Provide completed clean dev JSONL predictions and run/error sidecars for the seven incomplete configurations above, or provide GPU compute access for a bounded, documented recovery. Keep original outputs and explicit replacement provenance. Include the pinned dataset revision, resolved model commit, base seed 42, per-clip seed, K, temperature, top-p 0.98, graphs off, all sample IDs, 64-waypoint trajectories, rotations and timing/frame fields. A report summary alone cannot replace saved predictions.

Local checks found Intel Iris Xe graphics and no installed alpamayo1_5, alpamayo_r1 or transformers packages in Anaconda. The available desktop setup cannot run the existing CUDA sampling pipeline. Local CPU evaluation of saved predictions remains available. No GPU jobs or paid resources have been started.

## Collision validation outcome

Five of 242 fully covered dev clips overlap (2.07%); 33 partial and 25 unavailable clips are excluded. All five cases reproduce directly in timestamp-local raw rig boxes without t0 transformation or interpolation. Synchronized front-camera frames at maximum overlap were downloaded and inspected. Two frames visibly contain a nearby truck, one beside ego and one ahead. Three frames show no distinct vehicle immediately ahead at the near-origin box location, consistent with possible ego/autolabel contamination, but a single front view cannot prove actor identity or physical clearance.

No validated universal correction is established. Camera views alone do not determine metric box dimensions, rig/body-center offset or whether a track should be excluded. Keep the original result as an unvalidated overlap diagnostic, retain the five case images/raw-label inputs, and withhold validated model collision claims. Required external evidence is provider/instructor confirmation of ego/self label identity and reference convention, or calibrated multi-view actor/box verification. Do not change thresholds or exclude boxes merely to achieve near-zero GT overlap.

Supporting files: output/week4/collision_investigation/VALIDATION_DECISION.md, raw_frame_control.json, and five *.front_camera.png images with actual timestamp sidecars. Detailed source run records are retained beside this report.
