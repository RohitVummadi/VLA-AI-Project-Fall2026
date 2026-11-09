# Frozen Week 4 failure threshold

**Failure means planar ADE@6.4s > 2.95 m.** Equality is not a failure.

Chosen using only the available Alpamayo 1 default K=1, base seed 42 baseline on the 300 dev clips, with the pinned dataset revision. This threshold marks **60/300 clips (20%)** as failures, within the instructor's requested 15-30% range. The suggested starting point of 2.0 m marks 103/300 (34.33%), outside that range.

The exact dev 80th percentile is 2.947481819330422 m. Rounding to 2.95 m preserves every dev failure label. Use 2.95 m in code, tables, confidence risk-coverage evaluation and fallback analysis. Keep it fixed across subsequent methods, K and temperatures; do not recompute it on test or choose different thresholds for competing selectors.

This is a frozen project evaluation definition, not evidence of an instructor approval. Calibration uses model 1 only; the failure fraction for model 1.5 remains unknown. This ADE-based failure label does not establish collision or safety failure. Report the 2.0 m starting-point result alongside the frozen choice for transparency.

Machine-readable decision and source hashes: configs/failure_threshold.json. Auditable dev labels: output/week4/failure_threshold/dev_failure_labels.csv. No test trajectories were used and no GPU inference was run.
