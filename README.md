# Student A · Alpamayo model and inference

Zach Fogle’s Week 3 sampling and measurement handoff for the VLA/CoRS team. The branch contains the complete CPU-tested implementation and automated Slurm-result finalization. Actual GPU completion is recorded separately; source code alone does not establish experimental results.

**[Latest submission status and report](submission/student-a/LATEST.md)** · [Run instructions](docs/student-a/RUNBOOK.md) · [Requirements and evidence](docs/student-a/REQUIREMENTS.md) · [API research / answers (a)–(e)](docs/student-a/research.md)

## Finish the already-submitted job

On your Mac, from this checkout using Python 3.12 with NumPy and Matplotlib:

```bash
python3 -m venv .review-venv
source .review-venv/bin/activate
python -m pip install -r requirements-review.txt
python -m unittest discover -s tests -v
bash scripts/finish_submission.sh 18781566
```

Complete SSH/Duo privately when prompted, keep the Mac awake, and leave the watcher open. It waits for the existing job; it does not submit another GPU job. It downloads completed or failed evidence, validates raw benchmark/sample sidecars, creates three paired reasoning/trajectory examples, fills the report with measured values and the 1,300-clip GPU-hour estimate, makes a portable zip, and commits/pushes the handoff to **student-a-sampling** using your existing GitHub authentication. Never force-push. Publishing is explicitly authorized by Zach for this workflow. If authentication or a concurrent Git update prevents publishing, downloads and the isolated checkout remain intact.

A `READY` result requires successful Slurm exit, NVIDIA stock output, verified H100 environment/CPU tests, the same ten dev clips at K=1/4/8/16 with three complete repeats each, consistent raw summaries/provenance, 160 valid K=16 sample pairs, and generated figures. Otherwise the branch receives a **BLOCKED** report with exact missing evidence. Partial measurements are never filled with invented values.

## Implementation

| Path | Purpose |
|---|---|
| `sampling/sample.py` | Official API adapter, per-clip seeds, SDPA, synchronized timing, VRAM, strict JSONL/sidecars |
| `sampling/benchmark.py` | Fresh-process K sweep and completeness-checked CSV/JSON aggregation |
| `sampling/audit.py` | Clip/sample count, pairing, schema and replay comparisons |
| `sampling/plot_examples.py` | Three equal-scale trajectory figures and reasoning gallery |
| `scripts/run_15.sbatch` | Stock 1.5 first, then required benchmark/samples/figures; graphs optional and last |
| `scripts/finish_submission.sh` | Mac watcher, Slurm accounting and evidence download |
| `scripts/finalize_submission.py` | Recompute/validate evidence, measured report, status and manifests |
| `scripts/publish_submission.sh` | Isolated branch checkout, portable package, scoped commit and normal push |
| `configs/ten_clips.txt` | Ten real dev IDs; source commit/selection in adjacent provenance JSON |
| `tests/` | CPU contracts, fake-model adapters and incomplete/tampered-result rejection |

Python model environments and weights stay in Palmetto scratch. Approvals are needed for **Alpamayo-1.5-10B**, its **Cosmos-Reason2-8B** backbone and **PhysicalAI-Autonomous-Vehicles**. Authentication uses the same scratch `HF_HOME`; tokens never belong in source or chat.

`runtime_s` is the duration of a whole K-sample call, repeated on each of its K rows. Use one metrics row per clip, never sum sample rows. Projection: `1300 * mean_K16_seconds_per_clip / 3600`, with no second multiplication by 16. Token `log_prob` is null because the public rollout wrapper does not expose it.

## Team integration

The other team components (`parsing`, `selection`, `eval`, `perturb`) and existing `main.pdf` are preserved. This Student A handoff is not a claim that those sections or the combined `Project5_Week3_Report.pdf` are complete. The broader assignment’s separate Alpamayo 1 comparison and GPU seed-replay experiments remain explicitly tracked. The report coordinator must integrate the measured section and figures with other students’ work.

Previous Week 2 and initial sampler documentation are retained under `docs/history/`. Team review policy remains: work on branches, review through a pull request to main, and obtain a teammate approval before merging. This automation never merges to main.
