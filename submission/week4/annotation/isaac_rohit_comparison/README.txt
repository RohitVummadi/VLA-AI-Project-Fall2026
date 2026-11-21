Isaac/Rohit paired review, November11,2026

The uploaded workbook is preserved unchanged. All150 IDs and exact texts match Isaac's primary batch. All300 labels,150 names and150 dates are populated and schema-valid. Only dates were normalized from Excel ISO values to YYYY-MM-DD in the working CSV. Original labels and notes remain unchanged.

Before any reconciliation: longitudinal141/150 exact matches (94.0%), unweighted nominal Cohen kappa0.9143183549124142; lateral149/150 matches (99.3333%), kappa0.9908380161250916. All schema values, including UNSPECIFIED and UNKNOWN, enter kappa; no partial credit is applied. Ten field differences concern ten texts. The original nine longitudinal and one lateral differences are preserved in disagreements.csv.

Isaac's labels and parser scores86.0%/94.7% remain the primary reference, per the user. No joint adjudication is claimed. STOP/DECELERATE and KEEP/LANE_CHANGE differences are preserved as meaningful label differences, not silently dismissed as minor. The earlier source batch overlap and unconfirmed freeze timing still prevent claiming a clean held-out check(c).

Reproduce using scripts.compare_reviewers with the primary reference CSV as batch and annotator-a, rohit_annotations.csv as annotator-b, and a fresh output path. Parser scoring and its adjudication requirement were not bypassed or changed. No new GPU run.
