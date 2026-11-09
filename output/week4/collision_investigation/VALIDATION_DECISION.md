# Collision validation decision

Validation is not passed. The five flagged cases are reproducible in raw labels.

The 300-dev check scores 242 completely covered clips, with five overlaps (2.07%). The 33 partial and 25 unavailable clips are excluded. All five flagged clips also contain overlaps when raw boxes are compared directly with a 4.8m x 2.0m rig-centered ego rectangle at their own timestamps. This control performs no ego-motion transform or interpolation, so these operations cannot be the sole cause.

| Clip prefix | Raw overlapping observations | Label / track |
|---|---:|---|
| 10bc947c | 7 | heavy_truck / 65 |
| 16260e36 | 35 | heavy_truck / 92 |
| 183d0abf | 63 | automobile / 125 |
| 6a8314aa | 1 | automobile / 471 |
| 81ff3581 | 2 | automobile / 227 |

Three labels are near-centerline automobiles, consistent with possible ego self-labeling or reference/label errors. Two cases involve heavy trucks; a blanket nearby-automobile filter would not resolve all cases. Proximity, dimensions and persistence do not prove actor identity.

Vehicle metadata includes rear_axle_to_bbox_center, but it alone does not establish the rig/model reference point or justify a footprint shift. Official coordinate documentation defines anchor and rig frames but supplies no universal self-track exclusion rule.

No boxes were filtered, footprints shifted, or dimensions/thresholds changed. Preserve 5/242 as an unvalidated overlap diagnostic and withhold validated model collision comparisons. The available evidence does not support a universal correction.

To pass validation, identify the actors in synchronized camera/track views or obtain provider definitions for ego/self labeling and rig/body reference. Apply a confirmed correction consistently, add a regression test, and rerun the full-dev check. Raw labels alone cannot determine that correction.

Sources: https://github.com/NVlabs/physical_ai_av/wiki/2.--Coordinate-Systems and https://github.com/NVlabs/physical_ai_av/blob/main/src/physical_ai_av/calibration.py . Raw-input hashes and per-track diagnostics are in raw_frame_control.json. Reproduce with python scripts/check_raw_collision_cases.py after retrieving the five raw parquet inputs.
