# Week 5 dev handoff

## Results available now

Use V0 on every clip for both primary configurations. The complete CPU rescore uses parser v4 and 300 development clips per configuration. V2 is the closest eligible text variant across the two primary runs with either extractor, and its paired intervals are above zero on both. The spread-based switch to the single-sample default added two failures on the Alpamayo 1 development holdout. The rescore reproduced the V0 selections and trajectory spread used for that decision. See the [exact rescore](../submission/week5/results/dev_rescore_summary.json) and the [fallback evaluation](../submission/week5/results/fallback_evaluation.json).

The table reports mean ADE through 6.4 seconds in meters. Each text result shows the best eligible text variant on that row, with the paired 95% interval for text minus V0 in brackets. T0.8 is secondary.

| Model and temperature | V0 | Best text with extractor v1 | Best text with extractor v2 |
| --- | ---: | --- | --- |
| Alpamayo 1, 0.6 | 1.462 | V2 1.531 [+0.008, +0.136] | V2 1.534 [+0.014, +0.137] |
| Alpamayo 1.5, 0.6 | 1.389 | V2 1.486 [+0.028, +0.179] | V2 1.468 [+0.012, +0.161] |
| Alpamayo 1.5, 0.8 | 1.365 | V4 1.454 [+0.038, +0.144] | V4 1.429 [+0.014, +0.119] |

The confidence results use a 150/150 development split and report AUROC / AURC for failure prediction on the held-out half. Adding agreement to spread gave a small AUROC increase on Alpamayo 1 and a decrease on Alpamayo 1.5 with either extractor.

| Primary configuration | Extractor | Held-out failures with V0 | Spread | Spread plus agreement |
| --- | --- | ---: | --- | --- |
| Alpamayo 1, 0.6 | v1 | 11 | 0.772 / 0.0254 | 0.782 / 0.0242 |
| Alpamayo 1, 0.6 | v2 | 11 | 0.772 / 0.0254 | 0.778 / 0.0249 |
| Alpamayo 1.5, 0.6 | v1 | 14 | 0.815 / 0.0245 | 0.727 / 0.0402 |
| Alpamayo 1.5, 0.6 | v2 | 14 | 0.815 / 0.0245 | 0.735 / 0.0387 |

The corrected collision check found 4 overlaps across 242 covered dev clips, above the 1% target. Keep it in the appendix as a diagnostic. Extractor v1 remains the working baseline while the paired extractor review is open.

## Cluster handoff

The local run `run.K3XKxL5A` used saved predictions from Slurm job 21062838 and aligned development ground truth from job 21062840. It ran `eval.selection_results --repaired-k16 --highway-agreement` with both extractors, then `eval.week5_confidence` for the two primary configurations with the frozen 2.95 m threshold. The exact rescore records the input, result, and plot hashes.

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

The [settings candidate](../configs/week5_settings_candidate.yaml) records the exact run and source hashes. Once the team resolves the human reviews, commit the agreed settings as `configs/final.yaml` and record the actual freeze time before the Week 6 test evaluation.
