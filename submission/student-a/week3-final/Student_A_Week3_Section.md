# Student A - Model & Inference

Project 5 / Week 3 / Zachary John Fogle / November 1, 2026

Section for the single team report; not a replacement for Project5_Week3_Report.pdf. No code was committed or pushed. The required team GitHub commit/PR reference remains a submission blocker.

## Summary

The Alpamayo 1.5 workflow completed on Palmetto H100 job 18789227: stock inference, three ten-clip repetitions for K=1,4,8,16, and a separate 160-sample K=16 output with strict audit and real plots. Job exit was 0:0; allocation walltime was 1,616 seconds (0.4489 H100 GPU-hours).

At K=16, mean inference was 4.254835 s/clip; maximum allocated/reserved memory was 34.976/37.521 GiB. The conditional inference projection for 1,300 clips is 1.536468 GPU-hours; preparation plus inference projects to 3.985518 GPU-hours.

Both models and graph modes have complete measurements: three repeats for 1.5 and one repeat for 1. See the runtime table, graph comparisons, and seeded replay evidence below.

The original Alpamayo 1 recovery completed in job 18889420 with all stages passing and 160 strictly validated final samples. Its graph-off K=16 mean was 4.083216 s/clip, projecting to 1.474495 inference GPU-hours for 1,300 clips. These are development-set timing observations, not an accuracy comparison.

## Method and settings

The sampler uses official model/processor/PhysicalAI-AV APIs, clean multi-camera inputs and ego history. It never passes future ground truth into inference. Ten fixed dev clips are reused throughout. Each row pairs one reasoning draw with one 64-waypoint xyz trajectory at 10 Hz (0.1-6.4 s), in the ego frame at t0. Rotations and software/source provenance are recorded separately. This is a software/inference study, not a driving-safety or accuracy evaluation.

H100 80GB HBM3; Python 3.12.16; Torch 2.8.0+cu128; CUDA 12.8; Transformers 4.57.1; PhysicalAI-AV 0.2.0. bfloat16, SDPA, temperature 0.6, top-p 0.98, base seed 42, stable per-clip seed, t0=5.1 s, generation limit 256, trajectory sets=1, streaming enabled. Strict deterministic algorithms were not requested.

Each K/repeat uses a fresh process/model and one first-clip warmup. RNG state and memory peaks are reset after warmup. CUDA synchronization bounds the joint inference timer. runtime_s repeats whole-clip K-call time in every sample row; it must not be summed across rows. Memory peaks include model residency. Preparation plus inference excludes startup, warmup and serialization. K=8 recovery time and buffers are included in its inference/memory measurements. Repetitions reuse seeds and measure timing variation, not independent model draws.

## Runtime and peak memory

Means pool 30 clip measurements (10 clips x 3 repeats) per 1.5 configuration, and 10 measurements (one pass) per recovered original-model configuration. Memory columns are maxima over those measurements, in GiB (2^30 bytes).

| Model | K | Graph | Mean s/clip | Peak alloc. GiB | Peak reserv. GiB | Prep+infer s/clip |
| --- | --- | --- | --- | --- | --- | --- |
| 1.5 | 1 | off | 0.934258 | 21.630 | 22.059 | 8.077494 |
| 1.5 | 4 | off | 1.583212 | 24.351 | 25.523 | 8.523211 |
| 1.5 | 8 | off | 3.164635 | 28.062 | 30.045 | 10.083699 |
| 1.5 | 16 | off | 4.254835 | 34.976 | 37.521 | 11.036819 |
| 1.5 | 1 | on | 0.905396 | 23.470 | 24.445 | 18.797648 |
| 1.5 | 4 | on | 1.631524 | 31.349 | 34.242 | 8.254936 |
| 1.5 | 8 | on | 3.202738 | 38.981 | 43.525 | 15.491073 |
| 1.5 | 16 | on | 4.331484 | 62.571 | 72.506 | 10.926743 |
| 1 | 1 | off | 0.830211 | 21.545 | 21.977 | 5.021357 |
| 1 | 4 | off | 1.421748 | 24.209 | 25.457 | 5.527449 |
| 1 | 8 | off | 2.312511 | 27.674 | 29.947 | 6.577741 |
| 1 | 16 | off | 4.083216 | 34.606 | 37.455 | 8.958848 |
| 1 | 1 | on | 0.842581 | 23.337 | 24.229 | 5.481553 |
| 1 | 4 | on | 1.485280 | 31.005 | 33.566 | 6.090443 |
| 1 | 8 | on | 2.354636 | 41.138 | 46.641 | 23.538472 |
| 1 | 16 | on | 4.147842 | 61.410 | 70.738 | 8.357844 |

## Problems and recovery

Original job 18781566 failed at K=8 on clip 6b04353e-87b3-4481-ac91-0947867c7f0a. The upstream wrapper warned about a missing trajectory-start delimiter and returned empty extracted reasoning; strict row validation then aborted the clip and benchmark. The warning alone does not prove that a missing trajectory delimiter always causes empty reasoning: extraction also requires its own reasoning-end delimiter.

The fix is guarded by k==8. Valid initial pairs remain unchanged; each empty/whitespace-reasoning slot gets up to two one-sample retries. xyz, rotation and reasoning are replaced together. Retries continue the seeded clip RNG stream without reseeding and are recorded in a flushed .malformed.jsonl sidecar. Exhaustion remains an incomplete clip/nonzero exit; validation and benchmark completeness were not weakened. The K=8 fix leaves K=1/4/16 behavior unchanged; the separate R1-only input-container fix described below permits repeated calls without changing model sampling settings. Detection is limited to empty reasoning because raw generated tokens are not exposed by this adapter.

Smoke job 18788152 reproduced and recovered the original error, passed eight-sample audit, and completed in 40 seconds. In job 18789227, each of the three K=8 repetitions recovered that same slot and all ten clips completed. No K=16 recovery was used. Allocation cost for the original failed job, successful smoke, and successful full job is (901+40+1616)/3600 = 0.710278 GPU-hours, counting allocation rows only and excluding any unlisted jobs.

Full local suite after R1 input-preservation fix: 47 tests passed with no skips; the focused R1/adapter/K=8 suite passed 15 tests. Local K=8 tests: 10 passed; existing adapter/CPU/review/batch-input tests: 17 passed, one optional plotting test skipped. Real cluster smoke and full workflow succeeded. The archived job CPU-test log is the authoritative cluster test record.

The original Alpamayo 1 stock example also succeeded in overnight job 18790456 (minADE 2.5496864 m on its single official example). Its adapter stages initially failed because R1 removes input_ids from a mutable token dictionary during warmup. The separate R1 recovery source copies only those dictionaries for model 1, retaining tensor storage and unchanged 1.5 behavior. The initial recovery job 18835318 was cancelled before it started. Resubmitted recovery job 18889420 completed with zero failed stages; it reran only original-model work and used one ten-clip pass per K and graph mode. Backups 18889822 and 18889823 were cancelled without running after that success. The one-example minADE is a sanity check, not a ten-clip accuracy benchmark or a fair model comparison.

## Answers to questions (a)-(e)

(a) Each sample has its own autoregressive reasoning draw: num_traj_samples sets generation num_return_sequences, and returned text/xyz use aligned sample axes. This does not guarantee unique strings or statistical independence of every implementation detail. In the real K=16 output, per-clip unique reasoning counts range from 1 to 15 of 16; equal text can accompany different trajectories. [1]

(b) The high-level wrapper has no fixed-reasoning/J-trajectories-per-reasoning interface. In principle, a lower-level extension can hold generated conditioning/KV cache fixed and resample action-expert noise. That requires cache/mask/position expansion and conditioning-equivalence tests. num_traj_sets is not a verified two-level implementation: the inspected code requests only num_traj_samples VLM sequences while downstream dimensions use samples times sets. This adapter intentionally uses sets=1. No two-level experiment is claimed. [1]

(c) Token log-probabilities are not returned by the public wrapper. It requests logits internally but discards them in its return path; the logprob docstring is stale. Recovering likelihoods would require instrumentation, token masks and a declared raw-model versus temperature/top-p-distribution definition. The required log_prob field is null, as allowed when unavailable. [1]

(d) The wrapper exposes temperature, top-p and top-k. The adapter exposes temperature/top-p and seed; it seeds Python, NumPy, Torch CPU/CUDA, with stable per-clip seed derivation. Repeated outputs and any same/different-seed replay findings below apply only to the tested software/hardware stack. [1]

(e) The public Alpamayo 1.5 model card explicitly describes the released weights as RL post-trained, not supervised-only. This is a release-document finding, not an inference experiment. The original Alpamayo 1 README distinguishes its SFT release from RL weights not included in that release. [2,3]

## Reasoning diversity and handoff

| Clip ID | Samples | Unique reasoning texts |
| --- | --- | --- |
| 2a9706b0-eb3d-4bd7-a7c6-a02184e5f14c | 16 | 3 |
| 07f3e864-81ca-4004-9968-c01b35ee241b | 16 | 1 |
| 7dd8740b-4efa-43fd-b274-41fa76a7e9f9 | 16 | 1 |
| 6b04353e-87b3-4481-ac91-0947867c7f0a | 16 | 15 |
| 61f1f4d6-c189-4f49-8bef-dd1eb70cee5b | 16 | 1 |
| 3a934dee-dbe6-4079-ae24-b443304b7e9b | 16 | 4 |
| 264ed3c3-c4db-400b-a8e4-c3f7146c0cfe | 16 | 3 |
| f2677e5a-0842-4239-b22b-912010f57927 | 16 | 4 |
| 1f4aecdb-0670-4391-9a51-6ff751d778b2 | 16 | 11 |
| b5158fda-9538-4323-ab0a-891cd852fef6 | 16 | 4 |

Student C handoff contains 160 real reasoning records with clip/sample IDs, including repeated texts; 36 distinct strings globally. Duplicates are preserved and must not be counted as independent evidence. The paired 160-row JSONL is included for Student D and the team. No intent annotations or ground-truth evaluation were fabricated.

The original-model output adds 160 real reasoning/trajectory records with 75 distinct reasoning strings. Across both final sample files there are 320 records and 111 distinct strings. The separate Student C handoff selects 50 distinct texts (25 per model) with full clip/sample provenance; it does not fabricate intent labels.

## CUDA-graph comparisons

Ratios compare full-pipeline inference time (off/on), not diffusion alone; values greater than one mean faster graph-on execution. Graphs target only the diffusion expert. Warmup captures supported shapes; K=8 retry shape capture can add overhead when first encountered. Matching input, source, revisions and GPU provenance is required before a ratio is reported. [4]

| Model | K | Off/on speed ratio | Extra peak allocated GiB |
| --- | --- | --- | --- |
| 1.5 | 1 | 1.0319 | 1.841 |
| 1.5 | 4 | 0.9704 | 6.998 |
| 1.5 | 8 | 0.9881 | 10.919 |
| 1.5 | 16 | 0.9823 | 27.595 |
| 1 | 1 | 0.9853 | 1.792 |
| 1 | 4 | 0.9572 | 6.796 |
| 1 | 8 | 0.9821 | 13.464 |
| 1 | 16 | 0.9844 | 26.805 |

For 1.5, graph-on/off repeat-zero outputs matched exactly for all 10/40/80/160 samples at K=1/4/8/16 respectively: identical reasoning and zero maximum xyz difference. This establishes replay for those paired tests, not universal equality. Graphs offered only a small K=1 speedup and were slightly slower at K=4/8/16 while using more memory; graphs off is the recommended setting for this measured workflow.

## Seed replay evidence

1.5_same: 4/4 identical reasoning texts; exact xyz replay=True; maximum absolute xyz difference=0 m; changed settings=none. These are measured comparisons, not a universal determinism guarantee.

1.5_different: 2/4 identical reasoning texts; exact xyz replay=False; maximum absolute xyz difference=7.43592072 m; changed settings=base_seed, seed. These are measured comparisons, not a universal determinism guarantee.

1_same: 4/4 identical reasoning texts; exact xyz replay=True; maximum absolute xyz difference=0 m; changed settings=none. These are measured comparisons, not a universal determinism guarantee.

1_different: 1/4 identical reasoning texts; exact xyz replay=False; maximum absolute xyz difference=15.7354813 m; changed settings=base_seed, seed. These are measured comparisons, not a universal determinism guarantee.

## Cost projection

Tracked allocation usage across the listed failed, smoke, baseline, follow-up and recovery attempts totals 6017 GPU-seconds = 1.671389 H100 GPU-hours. Every nonzero-time job allocated one GPU. Allocation rows alone are counted, never batch/extern/step rows; cancelled pending jobs contribute zero. This is usage for the enumerated job IDs, not the entire project's account history.

| Job | State | Allocated seconds | GPU-hours |
| --- | --- | --- | --- |
| 18781566 | FAILED | 901 | 0.250278 |
| 18788152 | COMPLETED | 40 | 0.011111 |
| 18789227 | COMPLETED | 1616 | 0.448889 |
| 18790456 | FAILED | 2338 | 0.649444 |
| 18835318 | CANCELLED by 519996 | 0 | 0.000000 |
| 18889420 | COMPLETED | 1122 | 0.311667 |
| 18889821 | CANCELLED by 519996 | 0 | 0.000000 |
| 18889822 | CANCELLED | 0 | 0.000000 |
| 18889823 | CANCELLED | 0 | 0.000000 |

For one H100 and 1,300 clips at K=16: GPU-hours = 1300 x mean joint K=16 seconds per clip / 3600. Do not multiply by sixteen again. The inference-only and preparation-plus-inference projections use ten development clips and are conditional estimates; they exclude model startup, scheduler waits, warmup, output writes and plotting. Cache effects and clip distribution can change total cost. Actual allocated job GPU-hours are reported separately above; graph-stage/follow-up allocation accounting is included in allocation_accounting.txt when available.

| Model | Graph | Inference GPU-h / 1,300 | Prep+infer GPU-h / 1,300 |
| --- | --- | --- | --- |
| 1.5 | off | 1.536468 | 3.985518 |
| 1.5 | on | 1.564147 | 3.945768 |
| 1 | off | 1.474495 | 3.235139 |
| 1 | on | 1.497832 | 3.018110 |

## Real example outputs

The following are model predictions with their own paired reasoning, not ground truth. Figures show ego-frame meters with equal spatial scale, t0 origin, 64 future points, and the 6.4-second endpoint. They illustrate outputs; they do not establish accuracy or faithfulness.

## Example 1: Alpamayo 1.5, sample 0

Clip 2a9706b0-eb3d-4bd7-a7c6-a02184e5f14c; seed 3589167270; temperature 0.6; top-p 0.98; t0 5.1 s.

Reasoning: Adapt speed for the right curve since the lane bends right ahead

![Example 1](figures/example_1.png)

## Example 2: Alpamayo 1.5, sample 0

Clip 07f3e864-81ca-4004-9968-c01b35ee241b; seed 2876043163; temperature 0.6; top-p 0.98; t0 5.1 s.

Reasoning: Adapt speed for the right curve since the lane bends right ahead

![Example 2](figures/example_2.png)

## Example 3: Alpamayo 1.5, sample 0

Clip 7dd8740b-4efa-43fd-b274-41fa76a7e9f9; seed 403555748; temperature 0.6; top-p 0.98; t0 5.1 s.

Reasoning: Keep distance to the lead vehicle since it is directly ahead in our lane

![Example 3](figures/example_3.png)

## Example 4: Original Alpamayo 1, sample 0

Clip 2a9706b0-eb3d-4bd7-a7c6-a02184e5f14c; seed 3589167270; temperature 0.6; top-p 0.98; t0 5.1 s.

Reasoning: Keep lane to continue driving since the oncoming vehicle remains in the opposite lane

![Original model example 1](figures/alpamayo1_example_1.png)

## Example 5: Original Alpamayo 1, sample 0

Clip 07f3e864-81ca-4004-9968-c01b35ee241b; seed 2876043163; temperature 0.6; top-p 0.98; t0 5.1 s.

Reasoning: Adapt speed to slow for the right curve ahead.

![Original model example 2](figures/alpamayo1_example_2.png)

## Example 6: Original Alpamayo 1, sample 0

Clip 7dd8740b-4efa-43fd-b274-41fa76a7e9f9; seed 403555748; temperature 0.6; top-p 0.98; t0 5.1 s.

Reasoning: Keep distance to the lead vehicle because it is ahead in the same lane.

![Original model example 3](figures/alpamayo1_example_3.png)

## Reproducibility and source references

Executed scripts: sampling/sample.py, sampling/k8_recovery.py, sampling/benchmark.py, sampling/audit.py, sampling/plot_examples.py, scripts/run_15.sbatch; follow-up: student-a-finish/finish_remaining.sbatch and prepare_r1_stock.py. No upstream source, checkpoint or sampling schema was changed. The separate R1 recovery copy preserves input dictionaries per call because the upstream R1 implementation removes input_ids; the 1.5 branch is unchanged. A copied stock R1 example uses the public config SDPA fallback with its modification and hashes recorded.

Alpamayo 1.5 source commit: 36aeb4c5938cbc2eb2aed33b22434773da4ab639. Alpamayo 1 inspected source commit: 11a0e01c13a5622377c45ee37d653351453ec43b. Exact executed revisions/status are in the run evidence. These upstream commits identify NVIDIA code; they are not a team-code publication reference.

Original-model checkpoint revision: dd4a24cacefc9a6477a6dfc7354de2443401409d. Dataset revision: 39414de6f0ab867238ad6a0299fcd18b26081b42. Sampler source SHA256: 9597fa2c11d6de61ba79440bac4e1e0df344cc965cd37be5bdfc2cb131df49cb. GPU: NVIDIA H100 80GB HBM3.

1.5 checkpoint revision: 7aba8293c09993f2e125c6819df05d7fa3e873ea. Dataset revision: 39414de6f0ab867238ad6a0299fcd18b26081b42. Clip-list SHA256: d4193be501a4228154b0629890490d488fced89f9b3be42caacf133e13d08b18. Sampler source SHA256: f2e8f1977a10cae538cfdadc53560ac2d6e20097e4a3e354b823528ea2543fef.

[1] Official 1.5 wrapper at inspected commit: https://github.com/NVlabs/alpamayo1.5/blob/36aeb4c5938cbc2eb2aed33b22434773da4ab639/src/alpamayo1_5/models/alpamayo1_5.py

[2] Official 1.5 model card, Description: https://huggingface.co/nvidia/Alpamayo-1.5-10B

[3] Official original-model repository: https://github.com/NVlabs/alpamayo

[4] Official 1.5 README, CUDA graphs: https://github.com/NVlabs/alpamayo1.5#optional-cuda-graph-acceleration

## Blockers and open questions

Team GitHub file + commit/PR reference remains required by the assignment and is the remaining publication prerequisite. Commits/pushes remain prohibited by the user, so no compliant team-code reference is invented. The report coordinator must insert a reviewed reference after authorization. The instructor must be added to the private repository by the authorized team owner. This handoff does not send email, invite contributors, or publish anything.

No missing experiment outputs were detected by the assembler. Check final scheduler accounting and team-code publication reference before submission.

## Next-week plan / coordinator handoff

Deliver the real paired JSONL, fixed clip list, full reasoning records, tables, figures and source fingerprints to the report coordinator for the single weekly PDF. Coordinate intent-schema work with C/D; preserve the dev/test split. Implement and validate two-level conditioning or likelihood instrumentation only as a separate reviewed research change. No claims about other students' components are made here.

## Appendix: fixed clip list and archived artifacts

2a9706b0-eb3d-4bd7-a7c6-a02184e5f14c / 07f3e864-81ca-4004-9968-c01b35ee241b / 7dd8740b-4efa-43fd-b274-41fa76a7e9f9 / 6b04353e-87b3-4481-ac91-0947867c7f0a / 61f1f4d6-c189-4f49-8bef-dd1eb70cee5b / 3a934dee-dbe6-4079-ae24-b443304b7e9b / 264ed3c3-c4db-400b-a8e4-c3f7146c0cfe / f2677e5a-0842-4239-b22b-912010f57927 / 1f4aecdb-0670-4391-9a51-6ff751d778b2 / b5158fda-9538-4323-ab0a-891cd852fef6

Palmetto baseline: /scratch/zjfogle/student-a-runs/18789227. Follow-up: /scratch/zjfogle/student-a-finish-runs/18790456. Successful R1 recovery: /scratch/zjfogle/student-a-finish-runs/18889420. Local handoff includes runtime_memory.csv, results.json, real samples/sidecars, C reasoning records, figures and this report. Full raw benchmark JSONL/metrics/run/error/malformed sidecars and environment/stock/CPU-test logs are retained in the evidence archive.
