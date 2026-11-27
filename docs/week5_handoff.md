# Week 5 dev handoff

## Results available now

Use V0 on every clip for both primary configurations. With the recorded v4 parser, each eligible text variant trails V0 on both 300-clip primary runs even if it is assigned zero ADE on the unavailable repaired clips. The smallest possible gap is 0.0386 m. The spread-based switch to the single-sample default added two failures on the Alpamayo 1 development holdout. See the [rescore and bound](../submission/week5/results/dev_rescore_summary.json) and the [fallback evaluation](../submission/week5/results/fallback_evaluation.json).

The table uses matched development clips and reports ADE through 6.4 seconds. The Alpamayo 1.5 rows use the available pre-redraw clips. V0 on the saved full Alpamayo 1.5 primary run is 1.389 m.

| Model and temperature | Clips | V0 | Best text variant with extractor v1 | Best text variant with extractor v2 |
| --- | ---: | ---: | --- | --- |
| Alpamayo 1, 0.6 | 300 | 1.462 m | V2, 1.531 m | V2, 1.534 m |
| Alpamayo 1.5, 0.6 | 296 | 1.373 m | V2, 1.459 m | V2, 1.447 m |
| Alpamayo 1.5, 0.8 | 286 | 1.308 m | V4, 1.391 m | V4, 1.365 m |

With v4 and extractor v1, V0's AUROC on the 150 held-out Alpamayo 1 development clips was 0.772 for trajectory spread and 0.782 for spread plus agreement. There were 11 failures in that half. The exact updated Alpamayo 1.5 variant and confidence tables need the repaired predictions.

The corrected collision check found 4 overlaps across 242 covered dev clips, above the 1% target. Keep it in the appendix as a diagnostic. Extractor v1 remains the working baseline while the paired extractor review is open.

## Cluster handoff

Reuse the saved repair outputs from Slurm job 21062838 and the aligned dev ground truth from job 21062840. Run `eval.selection_results --repaired-k16 --highway-agreement` with and without `--extractor-candidate`, then run `eval.week5_confidence` for the two primary configurations. The selector and fallback decision above already uses the dev rule and the frozen 2.95 m failure threshold.

The original repair and perturbation jobs completed. These are their reproduction commands in the pinned Alpamayo 1.5 environment. Both scripts request one GPU for up to one hour. The two completed jobs used 0.667 GPU-hours of the shared 15 GPU-hour budget.

```bash
export WEEK5_SETUP="/scratch/$USER/student-a-setup"
export WEEK5_RUN_ROOT="/scratch/$USER/vla-week5"
export WEEK5_DECODED_CACHE="/scratch/$USER/week4-decoded-cache"
sbatch scripts/week5_gpu.sbatch repair
sbatch scripts/week5_gpu.sbatch perturb
```

The repair job replays 1, 3 and 13 affected clip batches for K1/T0.6, K16/T0.6 and K16/T0.8. It preserves all archived valid batches, logs the initial malformed slots and up to two attempts, and writes one coverage JSON for each run. Share merged JSONL, coverage, raw logs, job IDs and allocated hours. The perturbation job generates K1 and K16 for fog L2 and darkening L2, paired with the repaired clean runs on the fixed 100 dev clips. Scoring uses the same valid clips across all three conditions.

Use the dataset environment for the collision rerun. The source is the archived aligned ground truth, which supplies the trajectories. This command rebuilds only the dev obstacle data with metadata when available and the instructor fallback otherwise.

```bash
python -m scripts.realign_obstacles --ground-truth "$GT" --output-dir "$WEEK5_COLLISION" \
  --revision "$(cat configs/dataset_revision.txt)" --week5-dev configs/splits/dev.csv
python -m scripts.check_gt_collisions --ground-truth "$WEEK5_COLLISION/ground_truth.jsonl" \
  --output "$WEEK5_COLLISION/sanity.json"
python -m scripts.week5_extractor_review --render-cases submission/week5/review/extractor_cases.json \
  --output-dir "$WEEK5_REVIEW_PLOTS"
```

## Human review and freeze

Isaac's [validation inputs](../parsing/week5_validation_README.md) reproduce 84% longitudinal and 99% lateral accuracy, with inter-annotator kappas of 0.728 and 0.947. The source hashes match the reported parser snapshot. V033 shares a clip with Week 4 annotation R013 and differs only by an article. Preserve these results as provisional.

Isaac and Zach should independently label the screened replacement packet after confirming the guideline version recorded in [the freeze record](../parsing/freeze_record.json). Record the annotation start time and time zone. Save the two independent, dated sheets before comparing labels. Use the original blank sheet as the batch input, then compute fieldwise kappa and accuracy with `scripts.score_annotations --size 100` after joint adjudication.

Owen should revisit E04 through E20 using the corrected speed and displacement plots. Adeniyi returned all 20 choices. Confirm whether his fact-check feedback involved interpreting plots or choosing labels before combining the reviews.

The [settings candidate](../configs/week5_settings_candidate.yaml) captures the available decisions and source hashes. Once the team resolves the review and rescoring items, commit the agreed settings as `configs/final.yaml` and record the actual freeze time before the Week 6 test evaluation.
