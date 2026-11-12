Saved-output diagnostics, November11,2026

Reproduce from the original saved run folder, using the same repository checkout:
python -m scripts.saved_week4_diagnostics --run-dir /scratch/rvummad/week4-gpu/19752142 --ground-truth /scratch/rvummad/week4-aligned-ground-truth/ground_truth.jsonl --output /fresh/path/diagnostics.json

The preserved Isaac parser snapshot is hash-checked before import. The standalone baselines include every valid K1 clip. The failed-run reader requires accounting for all300 dev IDs using run/error/metric sidecars and rejects incomplete sample groups. Valid K16 groups are summarized without assuming the K1 baseline succeeds on the same clips. Ground-truth alignment/current speeds and saved sampling settings are checked. All downloaded files match remote hashes;29 source records also match prior archived hashes.

Fog filtering excludes every clip mentioned in malformed-slot records or retry metrics, from both arms. The original20-clip CLI remains strict and rejects recovered runs. This separate diagnostic reports the untouched18-clip subset explicitly. Majority ties are excluded from the intent-change denominator but retained in trajectory deviation. All original raw hashes, exclusions, per-clip scores, distributions and code hashes are recorded in report-inputs/saved_output_diagnostics.json. Remote download verification is in saved_output_import_receipt.json. Raw downloads remain locally under work/saved-runs and on Palmetto; they are not copied into the source ZIP.

Earlier report and metrics are preserved. These calculations do not validate the parser, repair missing outputs, establish full-dev go/no-go, or establish collision validity. GPU inference runs added:0. PR remains draft, no merge or submission.
