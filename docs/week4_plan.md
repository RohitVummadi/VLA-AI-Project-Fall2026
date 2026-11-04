# Week 4 execution plan (dev only)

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
