# Week 5 dev handoff

## Results available now

The first pass reproduced every Week 4 V0, V1 and V2 choice and error on all 300 Alpamayo 1 dev clips. V0 had 1.462 m mean ADE at 6.4 s. With the Week 4 parser and extractor, the closest new variant was V4 at 1.480 m. Its paired difference from V0 was +0.018 m with a 95% interval of [−0.020, +0.056] m. V3, V3b and V5 were worse than V0, with paired intervals above zero.

The following dev-only check uses the parser v4 candidate, the Week 5 highway agreement rule and each extractor. The Alpamayo 1.5 rows cover matching complete archived clips before redraw. They are preliminary and are excluded from the final selector decision.

| Model and temperature | Clips | V0 | Best text variant with extractor v1 | Best text variant with extractor v2 |
| --- | ---: | ---: | --- | --- |
| Alpamayo 1, 0.6 | 300 | 1.462 m | V2, 1.522 m | V2, 1.521 m |
| Alpamayo 1.5, 0.6 | 296 | 1.373 m | V2, 1.446 m | V2, 1.443 m |
| Alpamayo 1.5, 0.8 | 286 | 1.308 m | V4, 1.396 m | V4, 1.374 m |

In the Alpamayo 1 confidence pilot using Week 4 labels, V2 held-out AUROC was 0.772 for trajectory spread and 0.774 for spread plus agreement. Both had AURC of about 0.025. The 150 held-out clips included 11 V2 failures. The pilot supports keeping spread as a baseline. The final comparison needs both repaired primary configurations and the agreed parser and extractor.

Extractor v2 changed 29 of 300 dev ground-truth labels and 911 of 14,743 saved sample labels across the two models. The highway-curve candidate uses a provisional 1.0 m/s³ peak lateral jerk cutoff after five-step velocity smoothing. The independent review and final dev ADE comparison decide whether to retain it.

The rear-axle shift alone left 5 overlaps among 242 covered dev trajectories. The saved aligned scenes omit track IDs and t0 boxes. Use the pinned raw obstacle tracks for the full check. Collision remains diagnostic pending that check and review.

## Cluster handoff

Run the two jobs from the Week 5 branch in the pinned Alpamayo 1.5 environment. Set `HF_HOME` if your cached checkpoint requires it. Both jobs request one GPU for up to one hour. Record actual allocated GPU time and the Slurm job IDs against the shared 15 GPU-hour Weeks 5–6 budget.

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

Isaac reviews the parser candidate using the original 50 development texts and `submission/week5/review/parser_development_100.csv`. Confirm the 100-text held-out packet is disjoint from every earlier batch, including any additional texts already seen by reviewers. Before labeling, record the UTC freeze time, the commit, and hashes of `parsing/intent_v4.py`, its v3 dependency, and the guidelines. Isaac and Zach independently label the packet without AI tools. Preserve both sheets, compute fieldwise kappa, jointly adjudicate and use `scripts.score_annotations --size 100` to score the frozen parser.

Adeniyi and Owen use their separate extractor sheets on the same 20 rendered cases. Use `v2 correct`, `v1 correct`, or `unsure` with your name and date. Adeniyi also independently redoes the 30 Week 4 examples. Keep judgments private until both are submitted. Owen checks and categorizes every remaining collision overlap. The proxy needs a ground-truth rate of at most 1% and explanations for all remaining overlaps to enter the main report.

Use `eval.selection_results --repaired-k16 --week5 --highway-agreement` on the repaired clean outputs, with and without `--extractor-candidate`. Run `eval.week5_confidence` for the two primary configurations and `eval.week5_perturbation` on the paired conditions. Each command supports `--help`. Use the predeclared selector rule on dev and the frozen 2.95 m ADE failure definition. Write `configs/final.yaml` only after completing the paired comparison, human reviews and dev fallback-threshold decision. The report is due Tuesday, Nov 24. The settings freeze is Wednesday, Nov 25 at noon ET.
