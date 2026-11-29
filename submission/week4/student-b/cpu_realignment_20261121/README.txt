CPU realignment and camera review package - November 21, 2026

The pinned CPU realignment processed all 300 fixed dev clips. Coverage is
242 complete, 33 partial and 25 unavailable (KeyError recorded by the prepared
reader). Missing coverage is excluded from scoring, never treated as safe.
Five of 242 complete clips overlap (2.07%). This is an unvalidated planar
overlap diagnostic, not a verified physical collision rate.

START HERE
extractor_contact_sheet.jpg: overview of all 20 extractor plots.
extractor_plots/: full-size timestamped front-camera/future/speed/offset plots.
overlap_contact_sheet.jpg and overlaps/: camera and geometric case diagnostics.
overlap_categories.csv/json: suggested categories and per-track evidence.
sanity_report.json: complete coverage counts and five flagged cases.
status.json and provenance.json: realignment provenance and rendering choices.
package_validation.json: reproducible package checks.
aligned_dev_ground_truth.jsonl.gz: full aligned dev export, losslessly compressed.
evidence/: hash-verified raw obstacle labels and earlier raw-frame controls.
source/: exact scripts/geometry/extractor source used for this package.
MANIFEST.json: byte sizes and SHA256 for every other package file.

CASE SELECTION AND CAMERA POLICY
The only existing prepared 20-clip list found was configs/week4_20_clips.txt,
the perturbation dev list. Those exact IDs and order were reused for the
requested extractor diagnostics; no distinct 20-case extractor list was found.
These 20 cases do not replace the earlier stratified 30-example human review.
Only camera_front_wide_120fov is decoded, using the pinned SDK closest-before
policy. Each plot records target and actual timestamps, within 100ms.
The saved future and canonical extractor are used without any model inference.

OVERLAP CATEGORIES (SUGGESTIONS, NOT ACTOR IDENTIFICATION)
183d0abf: possible ego/self label; automobile track 125 has 63 raw overlaps,
63 observations, a median center about 1.39m ahead and 0.002m left of rig,
and only 0.035m maximum XY displacement from its median.
6a8314aa: possible ego/self label or transient label artifact; automobile
track 471 has one observation. Persistence and actor identity are unproven.
81ff3581: possible ego/self label or transient label artifact; automobile
track 227 has two observations. This is insufficient to establish persistence.
10bc947c and 16260e36: heavy-truck actor labels (tracks 65 and 92).
Suggested category: other-actor overlap with box/reference/footprint ambiguity.
Do not apply an automobile self-label filter to these cases.

All five overlap directly in raw timestamp-local rig coordinates. Alignment
or interpolation cannot be the sole explanation. The camera images provide
scene context, but no calibrated track-to-image projection or identity proof
is claimed. The centered 4.8m x 2.0m ego rectangle remains an assumption.
Vehicle dimensions do not by themselves establish the rig-to-body offset.
No boxes were filtered and no footprints, labels or thresholds were changed.
Raw overlap/control observation counts above refer to the 5.2-11.5s future
window. The raw-track plots show the full logged clip, so they may contain
more observations than those future-window counts. Camera visual observations
and their limits are recorded separately in camera_visual_review.json.

REVIEW STILL NEEDED
Confirm actor identities and provider frame/self-label semantics before any
correction or validated collision claim. The completed user reviews are in extractor_review.csv, overlap_review.csv
and user_review_summary.json. Owen marked cases 9 and 19 as left turns and
all other extractor labels correct. Owen judges all five overlaps to be
label/geometry errors or very close vehicles, not physical collisions.
These are user visual judgments; independent provider validation and exact
cause identification remain unestablished. Labels and geometry are unchanged.

SHARING
Share the sibling ZIP with the team. It contains this whole directory.
Nothing was sent, uploaded, committed or pushed by the packaging scripts.
For a repeat render, install physical-ai-av==0.2.0 plus numpy, pandas, Pillow
and matplotlib, then run python -m scripts.build_cpu_review_package from
the project root with pinned dataset access. The rendering script can resume
completed extractor plots. Run python -m scripts.check_cpu_review_package to
recompute integrity/coverage/raw controls and rebuild the archive.
