# Trajectory intent extractor

`extract_traj_intent(trajectory, current_speed)` accepts 64 ego-frame future waypoints at 10 Hz. The origin at t0 is prepended. Positive x is forward and positive y is left. Positions use metres and speed uses m/s. Input shape and finite values are checked.

Student B's rules take precedence:
- STOP: speed strictly below 0.5 m/s for ten consecutive intervals (1 second). Already-stationary vehicles count.
- DECELERATE: a drop of at least 2 m/s between 0.5-second average-speed windows whose starts are 2 seconds apart.
- Turns: at least 30 degrees of net heading change and at least 5 m travel.

STOP takes precedence over DECELERATE. ACCELERATE retains the original D extension, final speed minus current speed above 1 m/s. Otherwise longitudinal intent is MAINTAIN. B does not define acceleration or lane-change labels. Lane changes use final signed offsets of 2-5 m and heading change below 20 degrees. Otherwise NUDGE uses peak lateral magnitude 1.0-2 m (Student D CSV applied on user instruction, November 11) and heading change below 15 degrees, with direction from the peak signed excursion. Lane change takes precedence at 2 m. KEEP requires peak lateral magnitude below 0.5 m after testing the higher-priority rules. Offsets from0.5m to below1m are UNKNOWN; the KEEP boundary remains0.5m. Other lateral paths are UNKNOWN. B measures heading from rotation matrices; this waypoint-only interface estimates it from first/last displacement windows. Turn labels therefore remain a geometric approximation of B's orientation-based rule.

The output contains `long`, `lat`, `yield`, `cause_entities`, plus diagnostics. Yield is false and causes are empty because geometry alone does not establish them. Thresholds are adopted from B, not calibrated on new real futures.

Week 3 reproduction uses the preserved `traj_intent_v2.py`. Run `python3 -m scripts.week3_review` to regenerate nine explicitly synthetic examples, the B checkpoint histogram, partial B candidate labels, and evidence counts. `b_candidate_labels.csv` derives STOP, DECELERATE, and signed turns from 3,141 stored B records. UNKNOWN means the checkpoint cannot determine a full intent. It is not a replay of D on raw futures. No 30-plot human review is claimed.

`configs/splits/freeze.json` fixes the existing dev/test bytes without changing membership or flags. `python3 scripts/audit_splits.py` rejects a changed frozen file. The historical dataset revision is still unknown; file freezing does not recover it.

## Week 4 offline tools

- `agreement.py` implements the specified field score and partial credit.
- `cors.py` selects V0/V1/V2 from saved samples. Ties use the smallest sample ID. V2 requires aligned motion labels and reports q with stability one; failure confidence is not calibrated.
- `label_trajectories.py` extracts predicted motion labels using recorded current speed from the matching ground-truth export.
- `scripts/extract_gt_intents.py` exports all 1,300 fixed ground-truth futures and provisional labels with the pinned revision in the official environment. It does not perform human visual calibration.

Inspect each module's `--help` and audit expected K/clip counts and complete sampler sidecars before reporting results.
