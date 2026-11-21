# Week 4 execution plan (dev only)

## Live execution November7 evening

CPU extraction and review preparation are complete. Read docs/week4_status.txt
for measured counts, label provenance and the unresolved collision proxy.
Earlier GPU sweeps failed on a malformed model output at clip201. The bounded
diagnostic ruled out token truncation. Recovery19752142 now attempts all requested
configurations, recording failures without aborting the remaining work. It uses
the original256-token cap and scripts/week4_recovery.sbatch. Do not submit another
GPU job. Its09:05 limit plus actual prior2854 GPU-seconds caps total use below
the user-approved ten GPU-hours.

Read-only progress checks in your Palmetto terminal:

```sh
squeue -u rvummad
tail -n10 /scratch/rvummad/week4-gpu/19752142/model15/k1_t06.log
sacct -j19668122,19669108,19669740,19751719,19752142 --allocations -oJobID,State,ElapsedRaw,AllocTRES
```

CPU evaluation19752415 runs afterward using the archived recovery analysis
source. Outputs go to /scratch/rvummad/week4-evaluation-recovery. Complete
configuration checks are retained. A failed baseline blocks full-dev headroom
and selection results, even if some candidate diversity is available.

The30-example human package is output/week4/Student_D_Review_Package.zip.
Adeniyi and Owen should independently complete separate sheets before agreeing
on threshold decisions. No independent review has been completed by this agent.
A replacement150-text batch will record raw source IDs, failures, frozen parser
hash and achieved language strata. Only complete sample pairs from fully
accounted300-dev attempts are eligible; annotation eligibility does not turn
a failed experiment into a successful performance result.

The remaining sections preserve the original preparation workflow. Their
commands must not be rerun into existing directories or treated as current
completion evidence.

## Ready in this branch

- `configs/week4_20_clips.txt` holds 20 fixed dev IDs: eight flagged stop/deceleration, eight flagged turn/lane change, and four with neither flag. The choices are spread through each CSV group and exclude the older ten-clip manifest. These flags describe B's screening, not confirmed observed events. This intentionally enriched subset is for exploratory analysis, not a dev-wide prevalence estimate.
- `sampling.sample` accepts `--perturbation`, `--severity`, and `--perturb-seed`. It changes decoded CPU RGB frames before model preprocessing, leaving ego history, camera order, and timestamps unchanged. Every output sample records the image condition and clip-specific seed.
- `eval.week4_perturbation` compares matched sample IDs and reports mean planar prediction deviation, per-clip results, and inference GPU-hours. Its optional parser must be explicitly named and frozen for reported intent-change rates.

## Run order

1. Review and merge this branch after a teammate approves it. On an allocated GPU node, activate the official Alpamayo 1.5 Python 3.12 environment with model and PhysicalAI-AV access. Verify the four-camera tensor is CPU `uint8` with shape `(4, 4, 3, H, W)` before a full run. Keep outputs in shared Palmetto storage, with a new output name for each attempt.
2. Smoke-test one selected clip with clean and one corrupted condition. Inspect the JSONL, run sidecars, images at the model boundary, and any malformed K=8 retries. The CPU adapter check alone does not prove the official model accepts the changed input.
3. Run all 20 IDs once per condition with identical model sampling seeds: clean, Gaussian noise level 2, darkening level 2, and fog level 2. Use K=8, temperature 0.8, top-p 0.98, and CUDA graphs off. Example commands from the repo root:

```sh
python -m sampling.sample --model 1.5 --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature 0.8 --top-p 0.98 --seed 42 --warmup 1 --output outputs/week4/clean.jsonl
python -m sampling.sample --model 1.5 --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature 0.8 --top-p 0.98 --seed 42 --warmup 1 --perturbation gaussian_noise --severity 2 --perturb-seed 4420 --output outputs/week4/noise2.jsonl
python -m sampling.sample --model 1.5 --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature 0.8 --top-p 0.98 --seed 42 --warmup 1 --perturbation darkening --severity 2 --perturb-seed 4420 --output outputs/week4/dark2.jsonl
python -m sampling.sample --model 1.5 --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature 0.8 --top-p 0.98 --seed 42 --warmup 1 --perturbation fog --severity 2 --perturb-seed 4420 --output outputs/week4/fog2.jsonl
```

4. Compare each corrupted run with clean. Do this first without a parser for trajectory deviation. After Isaac provides the frozen and independently checked parser, pass its import path as `--parser module:function` for intent comparisons.

```sh
python -m eval.week4_perturbation --clean outputs/week4/clean.jsonl --corrupt outputs/week4/noise2.jsonl --condition gaussian_noise --output outputs/week4/noise2_summary.json
```

Repeat for `darkening` and `fog`. Inspect ties in the K=8 majority: the script excludes ties from the change-rate denominator. Its deviation is between predictions at matching sample indices, not error against ground truth. Sum the clean GPU-hours once, plus each corrupted run once.

5. Export a few actual decoded dataset frames and use `python -m scripts.perturb_grid --image FRAME.jpg --output outputs/week4/real_grid.png`. Keep source clip ID, camera, and frame timestamp beside the grid. The existing synthetic grid is not real-data evidence.
6. Assemble the Week 4 report: first-page key results, parser agreement and says-stop-but-moves rates from Isaac/Adeniyi/Owen, this perturbation comparison, GPU-hours, links to each team's commit, and updated paper introduction/method/experimental setup. Do not claim oracle improvement or parser accuracy before their independent measurements arrive.

## Dependencies to request

- Zach: working Palmetto model/dataset access and the new reasoning outputs for Isaac's separate annotation batches. Confirm whether the 20 clips are already reserved for another run.
- Isaac: frozen parser version, independent 150-text labels and scoring protocol. Do not modify rules after scoring the held-out batch; use another untouched batch for a new test.
- Owen and Adeniyi: real-data extractor calibration, agreement and says-stop-but-moves results, evaluation results, GPU-hours, and source links.

Pinocchio and DriveVer release notes in the Week 3 report were checked on October 25. Recheck official author sources before claiming Week 4 availability.

## Prepared offline workflow

The new modules are tested with synthetic fixtures. Human validation, real dataset export and new GPU runs remain separate required steps.

1. Verify the source manifest for the 150-text annotation batch. Give the two blank sheets to independent human annotators. Record the parser and guideline hashes in `configs/parser_v3_candidate.json` as the agreed freeze before scoring. After adjudication run `python -m scripts.score_annotations --help`; the command requires both original sheets, final labels and the expected parser hash.
2. In the official Alpamayo 1.5 environment, run `python -m scripts.extract_gt_intents --output-dir /scratch/$USER/week4-gt-NEW`. A complete status and exactly 1,300 rows are required. This exports labels/futures only; visual calibration, camera grids, split-flag comparisons and collision alignment still need real-data work.
3. On an allocated GPU node, use `python -m scripts.run_week4_sweep --model 1.5 --output-dir /scratch/$USER/week4-sweep15-NEW`. In the original model's separate environment repeat with `--model 1` and a separate output directory. The script uses the 300 dev IDs, explicit dataset pin, requested temperatures, seed42, top-p0.98 and graphs off. It stops on failed or incomplete sampler sidecars. Check Slurm allocation accounting for actual GPU-hours.
4. Run `python -m sampling.diversity INPUT.jsonl --parser parsing.intent:parse_intent --output NEW.json` only after freezing/validating the parser for reported intent diversity. Omitting `--parser` computes text and trajectory diagnostics without intent results.
5. Run `python -m eval.headroom --samples K16.jsonl --default K1.jsonl --ground-truth ground_truth.jsonl --output NEW.json`. This filters the all-split ground-truth export to the fixed dev manifest and requires all 300 dev clips in both model runs. Repeat for each model/temperature. It records both a minADE@6.4-selected oracle and independently minimized per-metric bounds. Collision rates are not computed.
6. Run `python -m selection.label_trajectories --help` to make predicted intent labels from saved outputs and recorded current speeds. `python -m selection.cors --help` exposes V0/V1/V2, with V2 requiring those matching labels. The current q uses stability one and has no failure calibration.
7. Perform the one-clip perturbation smoke test and the four 20-clip runs above. Sampler defaults now read the team dataset pin. Use the revised parser for reported majority changes only after validation. Preserve run sidecars and account for clean GPU-hours once.

Week 4 paper source is `eval/reports/week4/paper_draft.tex`. Historical ten-clip diagnostics in that directory describe saved Week 3 outputs, not the requested full dev sweep. The baseline-watch note records a successful DriveVer paper recheck and an unsuccessful Pinocchio page recheck.
