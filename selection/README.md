# Trajectory intent extractor

`extract_traj_intent(trajectory, current_speed)` accepts 64 ego-frame future waypoints at 10 Hz. The origin at t0 is prepended. Positive x is forward and positive y is left. Positions use metres and speed uses m/s. Input shape and finite values are checked.

Student B's rules take precedence:
- STOP: speed strictly below 0.5 m/s for ten consecutive intervals (1 second). Already-stationary vehicles count.
- DECELERATE: a drop of at least 2 m/s between 0.5-second average-speed windows whose starts are 2 seconds apart.
- Turns: at least 30 degrees of net heading change and at least 5 m travel.

STOP takes precedence over DECELERATE. ACCELERATE retains the original D extension, final speed minus current speed above 1 m/s. Otherwise longitudinal intent is MAINTAIN. B does not define acceleration or lane-change labels. The D lane-change extension keeps signed offsets of 2-5 m and heading change below 20 degrees;    a signed peak sideways deviation of 1-2 m with heading change below 20 degrees gives NUDGE_LEFT/NUDGE_RIGHT (checked after lane changes); a final offset below 1 m is KEEP, otherwise UNKNOWN. The nudge thresholds are provisional and have not been calibrated on real futures. B measures heading from rotation matrices; this waypoint-only interface estimates it from first/last displacement windows. Turn labels therefore remain a geometric approximation of B's orientation-based rule.

The output contains `long`, `lat`, `yield`, `cause_entities`, plus diagnostics. Yield is false and causes are empty because geometry alone does not establish them. Thresholds are adopted from B, not calibrated on new real futures.

Run `python3 -m scripts.week3_review` to regenerate nine explicitly synthetic examples, the B checkpoint histogram, partial B candidate labels, and evidence counts. `b_candidate_labels.csv` derives STOP, DECELERATE, and signed turns from 3,141 stored B records. UNKNOWN means the checkpoint cannot determine a full intent. It is not a replay of D on raw futures. No 30-plot human review is claimed.

`configs/splits/freeze.json` fixes the existing dev/test bytes without changing membership or flags. `python3 scripts/audit_splits.py` rejects a changed frozen file. The historical dataset revision is still unknown; file freezing does not recover it.
