# Week 6 frozen evaluation

The final settings use parser v4, extractor v1, V0 on every clip, and V2 as the text comparison. The failure threshold is 2.95 m ADE at 6.4 s, applied strictly. The two primary candidate runs use 16 samples at temperature 0.6. Alpamayo 1.5 at 0.8 is secondary and shares its model's temperature-0.6 single-draw baseline. The collision diagnostic stays in the development appendix.

The supplied Owen sheet records three v2 choices and 17 unsure judgments. The uncertain cases are E04 through E20. Extractor v1 is the agreed setting for the test. The existing Isaac and Zach labels give v4 accuracy of 84% longitudinal and 99% lateral against the reconciled labels, with Cohen's kappa of 0.728 and 0.947 on the independent sheets.

## Verify the checkout

From the frozen source root, run:

    python3 -m scripts.week6_test check

The check reports 1,000 test clips and five sampling tasks. A Git checkout uses the committed settings file. For an archive, export the settings SHA-256 from the freeze receipt as WEEK6_SETTINGS_SHA256. The program verifies the files pinned by the settings.

The stored confidence coefficients use the same seeded 150-clip development training subsets used in the Week 5 analysis. To regenerate the coefficient file from the recorded Week 5 evaluation results before preparing a new freeze:

    python3 -m scripts.week6_test calibrate /path/to/exact-dev-results /path/to/new-confidence-dev.json

## Run on Palmetto

Use the existing alpamayo and alpamayo1.5 environments under the Student A setup. Check GPU hours against the shared 15-hour budget. The five array tasks request one 80 GB GPU for up to two and a half hours each. Record their actual allocated time with Slurm accounting.

    export WEEK6_SETUP="/scratch/$USER/student-a-setup"
    export WEEK6_DECODED_CACHE="/scratch/$USER/week4-decoded-cache"
    export WEEK6_RUN_ROOT="/scratch/$USER/week6-test/<unique-freeze-run>"
    sbatch scripts/week6_gpu.sbatch

Run the array once for this evaluation. Each task preserves the frozen settings hash, clip list, samples, metrics, malformed-slot events, and errors. Output paths are exclusive to the run. Review the recorded status before retrying an interrupted task and retain its artifacts.

## Score the saved predictions

Use the aligned 1,300-clip export from the archived Week 4 evidence. The scorer selects the test IDs and checks the archive member's hash. Extract the member to a new path before scoring:

    tar -xOzf aligned-ground-truth.tar.gz week4-aligned-ground-truth/ground_truth.jsonl > ground_truth.jsonl

Score on a CPU allocation. Repeat for alpamayo1-t06, alpamayo15-t06, and alpamayo15-t08, with a separate JSON output for each:

    python3 -m scripts.week6_test score alpamayo1-t06 "$WEEK6_RUN_ROOT" ground_truth.jsonl alpamayo1-t06.json

Use each JSON's table, paired intervals, cohort results, risk and coverage arrays, and run coverage to complete the paper. Compute the combined confidence signal with the stored development coefficients. Record requested and eligible clip counts, effective sample counts, the raw malformed-output rate on processed clips, individual run errors, and the job IDs and GPU-hours.
