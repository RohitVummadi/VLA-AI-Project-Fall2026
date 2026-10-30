# Current October 30 status (supersedes historical status below)

Recovered and tested locally: 35 CPU tests passed with no skips. Full sampler, benchmark, schema/audit, plotting, report and setup files are included. Ten real dev IDs and their source/provenance were recovered and verified; data feature loading remains untested. A new 1.5 batch job runs NVIDIA stock inference first, then K=1/4/8/16 benchmarks, K=16 ten-clip samples/audit and three plots; optional CUDA graphs run last.

Remote work is blocked at SSH authentication. Palmetto is reachable, but BatchMode login and the old shared socket fail. Terminal control is restricted. No current GPU measurement, stock result, JSONL or real figure exists. Existing October 28 setup/access evidence is historical. Slurm partition access and H100 80GB allocation on nodeai07 were reported working by the user; not revalidated here. The historical partition-access blocker described below is superseded by that user report.

Measured timing/VRAM and 1300-clip estimate: unavailable, not zero. Answers (a)-(e) below are source-based findings; (e) was rechecked against the official model card October 30. log_prob remains null. Exact continuation: establish shared SSH per README_ROHIT_CURRENT.md; then submit `sbatch --export=ALL scripts/run_15.sbatch` with documented environment variables. No commits or pushes were made.

---

## Recovered report draft and source answers (historical protocol follows)

# Student A — Model & Inference

**Owner:** Zach Fogle. **Week 3 status:** implementation, Palmetto installation, gated access and CPU verification complete; allocation permission and GPU results are pending. This is Zach's draft section for the single team report, `Project5_Week3_Report.pdf`. It is not a finished experimental report.

## Work completed and method

The sampling pipeline uses the official NVIDIA model classes, processor and PhysicalAI-AV loader. It accepts clip IDs, the model name, K, temperature, top-p and seed; writes one JSONL row per reasoning/trajectory pair; and preserves 64 xyz ego-frame waypoints at 10 Hz. It records settings, source fingerprints, model/data revisions and environment versions. No future ground-truth trajectory is passed into inference. Separate metrics record synchronized inference latency, input preparation and peak allocated/reserved CUDA memory. Failed, partial and interrupted runs carry an explicit status and cannot be aggregated as completed runs.

The planned execution order is Alpamayo 1.5 followed by Alpamayo 1, with separate Python 3.12 environments and the official SDPA fallback. Intended defaults are bfloat16, temperature 0.6, top-p 0.98, base seed 42, stable hash-derived per-clip seeds, t0=5.1 s, maximum 256 generated tokens and one trajectory set. Ten agreed real dev clips from Student B will be used consistently. K=1,4,8,16 will be measured with three repetitions and graph off/on sweeps in fresh processes, with one first-clip warmup per process. These settings describe the prepared protocol; they do not claim a completed run.

Each JSONL sample includes `clip_id`, `sample_id`, `model`, `temperature`, `seed`, `reasoning_text`, `trajectory`, `log_prob`, `runtime_s`, and `perturbation`. Additional fields identify the coordinate frame, time step, top-p, base seed, rotations, revisions and software. `log_prob=null` reflects the current high-level API. `runtime_s` is the whole K-sample call's duration repeated in each sample row; it must not be summed over those rows.

## Answers to the assigned questions

**(a) Does each sample have its own reasoning?** Source inspection shows that `num_traj_samples` becomes the autoregressive generation's `num_return_sequences`. The wrapper reshapes reasoning and trajectories into corresponding batch/set/sample axes. Each sample therefore has its own reasoning draw; separate draws can still produce identical text. Real K=4/K=16 output counts, unique-text counts and pairing checks remain pending. [Official wrapper, generation and returned text](https://github.com/NVlabs/alpamayo1.5/blob/36aeb4c5938cbc2eb2aed33b22434773da4ab639/src/alpamayo1_5/models/alpamayo1_5.py#L244-L437).

**(b) Can reasoning be fixed while sampling several action trajectories?** The public high-level wrapper does not expose a fixed-reasoning or J-trajectories-per-reasoning option. It generates the reasoning/KV cache and then runs diffusion using that conditioning. A lower-level extension could hold the reasoning cache fixed while resampling action noise, but would require careful cache/mask/position expansion and numerical tests. `num_traj_sets` must not be presented as a verified implementation of two-level sampling. The delivered adapter uses one set. [Official conditioning and diffusion path](https://github.com/NVlabs/alpamayo1.5/blob/36aeb4c5938cbc2eb2aed33b22434773da4ab639/src/alpamayo1_5/models/alpamayo1_5.py#L274-L425).

**(c) Are reasoning-token log-probabilities available?** They are not returned by the wrapper, despite a stale return description mentioning log-probability. Internal generation requests logits, then the wrapper returns trajectories, rotations and extracted text. Instrumenting that internal call could expose token likelihoods, but would require a declared probability definition, token masking and validation. The sampler records null rather than inventing a value. [Official return path](https://github.com/NVlabs/alpamayo1.5/blob/36aeb4c5938cbc2eb2aed33b22434773da4ab639/src/alpamayo1_5/models/alpamayo1_5.py#L290-L437).

**(d) Which controls are exposed?** The wrapper accepts temperature, top-p and top-k; the adapter exposes temperature/top-p and controls Python, NumPy and Torch RNG seeds. A strict deterministic-algorithm option is available. Same-seed and changed-seed tests must still be observed on the actual GPU/software stack; deterministic settings alone do not establish replay. [Official sampling signature](https://github.com/NVlabs/alpamayo1.5/blob/36aeb4c5938cbc2eb2aed33b22434773da4ab639/src/alpamayo1_5/models/alpamayo1_5.py#L244-L308).

**(e) Are the public 1.5 weights supervised-only?** The official model card explicitly identifies the public release as RL post-trained. It should be described that way rather than as supervised-only. This is a release-document finding and does not require GPU execution. [Official model card, Description](https://huggingface.co/nvidia/Alpamayo-1.5-10B#description).

## Validation and problems encountered

The October 28 reviewed local package passed 34 CPU tests with no skips on Python 3.12.13. These cover CLI/seed validation, strict finite JSONL contracts, sample/metric alignment, exact clip-list checks, partial-run rejection, failure/interruption summaries, protected output paths, gated-access helper bounds, both model adapters' arguments, GT exclusion, warmup/memory-counter ordering, graph configuration and plot rendering. Adapter tests use synthetic arrays/fake models, and plot fixtures are explicitly watermarked. They establish software contracts, not model accuracy or real GPU performance. The PNG plot was visually inspected for labels, origin, endpoint and equal meter scaling.

The official Linux dependency plans were checked without downloading/installing GPU packages. With Flash Attention and a source-only pure-Python ANTLR runtime deferred, uv resolved the locked wheel plans for both models. The setup script separately handles the lightweight ANTLR runtime and official project packaging, refusing unexpected third-party source builds on the login node. The model 1 SDPA path explicitly sets its public configuration field before loading; the generic outer HF attention keyword is reserved for model 1.5, whose wrapper declares that support.

After the user completed private SSH/Duo and Hugging Face login, setup succeeded on `vm-slurm-p-login02.palmetto.clemson.edu` as `zjfogle`. uv 0.13.6, HF CLI 2.3.0 and Python 3.12.16 are installed. Both official model environments passed dependency/import checks and 31 CPU tests each; both pinned HF clients verified access to the two models and the dataset using only small files. Flash Attention is intentionally omitted for SDPA. Official tracked source files remain unchanged. The work1 test still reports “User's group not permitted to use this partition.” No GPU inference, model-weight download, commit or push was performed. Exact paths, versions and access evidence are saved in `docs/palmetto_setup_status.json`.

## October 28 local review

The current review rechecked both official repository HEADs and preserved the earlier packages/team checkout. The execution handoff is now in `README_ROHIT.md`. Updated local verification is recorded in `verification.md`; the remote installation/access evidence above is historical and was not revalidated in this review. Warmup duration/count and explicit timer scope are recorded separately. Serialized GPU trajectory views are released before advancing to the next clip.

## GPU measurements — pending

Use the actual resulting CSV/JSON values; do not fill these cells from NVIDIA's reference benchmarks.

| Model | K | Graph | Mean inference s/clip | Peak allocated GiB | Peak reserved GiB |
|---|---:|---|---|---|---|
| 1.5 | 1 | off | Pending GPU | Pending | Pending |
| 1.5 | 1 | on | Pending GPU | Pending | Pending |
| 1.5 | 4 | off | Pending GPU | Pending | Pending |
| 1.5 | 4 | on | Pending GPU | Pending | Pending |
| 1.5 | 8 | off | Pending GPU | Pending | Pending |
| 1.5 | 8 | on | Pending GPU | Pending | Pending |
| 1.5 | 16 | off | Pending GPU | Pending | Pending |
| 1.5 | 16 | on | Pending GPU | Pending | Pending |
| 1 | 1 | off | Pending GPU | Pending | Pending |
| 1 | 1 | on | Pending GPU | Pending | Pending |
| 1 | 4 | off | Pending GPU | Pending | Pending |
| 1 | 4 | on | Pending GPU | Pending | Pending |
| 1 | 8 | off | Pending GPU | Pending | Pending |
| 1 | 8 | on | Pending GPU | Pending | Pending |
| 1 | 16 | off | Pending GPU | Pending | Pending |
| 1 | 16 | on | Pending GPU | Pending | Pending |

Timing is CUDA-synchronized and excludes loader/processor transfer work, warmup, startup and serialization. Preparation plus inference is recorded separately. Peak memory includes model residency and any resident CUDA-graph allocations. Repetitions hold content seeds fixed and measure runtime variation; do not interpret them as independent reasoning draws. Record GPU model, software/revisions, clip-list hash, cache state, failures and graph stats alongside the table. Convert bytes to GiB using 2^30.

## Real outputs and examples — pending

- Fixed ten-clip manifest and checksum: **pending Student B coordination**.
- Model 1.5 JSONL: **pending GPU**; expected 160 samples if K=16 on ten clips.
- Model 1 JSONL: **pending GPU**; expected 160 samples under the same protocol.
- Audit reports and same-/different-seed replay comparisons: **pending GPU**.
- Example 1 reasoning + trajectory figure: **pending real output**.
- Example 2 reasoning + trajectory figure: **pending real output**.
- Example 3 reasoning + trajectory figure: **pending real output**.
- At least 50 real reasoning texts for Student C and trajectory handoff for Student D: **pending real outputs**.

For each example include model, clip ID, sample ID, seed, full reasoning text and its paired trajectory in ego-frame meters. The helper exports SVG and PNG plus an HTML gallery. Synthetic unit-test fixtures are not report results.

## Full-run cost — pending measured input

For one GPU and 1,300 clips at K=16:

`inference GPU-hours = 1300 × measured mean K=16 inference seconds per clip / 3600`.

The measured K=16 call already includes all sixteen samples. Do not multiply by sixteen again. Separately report preparation+inference projection and actual allocated GPU-hours from Slurm walltime × allocated GPU count. State exclusions: model/dataset startup, scheduler waits, warmup, output writes, plotting and retries. The estimate is conditional on the ten clips being representative; record slow clips and failures instead of assuming a uniform cost.

## Reproducibility and next actions

Code paths: `sampling/sample.py`, `sampling/benchmark.py`, `sampling/audit.py`, `sampling/plot_examples.py`, `scripts/palmetto_setup.sh`, and `scripts/palmetto_gpu.sbatch`. Upstream revisions and exact API findings are in `docs/research.md`; the full execution plan is in `docs/execution_plan.md`. Run summaries fingerprint code and clip IDs.

**Team GitHub file + commit hash or PR:** pending Zach's review. No commit or PR has been created because the user explicitly prohibited commits/pushes. Add the reviewed reference before submission to the report coordinator. Keep the team repository private. This draft does not replace Student E's required combined report, paper draft, blockers, next-week plan and appendix.

Remaining sequence: allocation permission → ten fixed real clip IDs (the official example can be used for an earlier smoke test) → GPU smoke tests → ten-clip samples/replays → K/graph benchmarks → real figures/cost → team report review. No fabricated measurements are required to make the current status clear.
