# Palmetto and publishing runbook

## Continue job 18781566

Run the Mac watcher from the repository root after installing `requirements-review.txt` in Python 3.12:

```bash
bash scripts/finish_submission.sh 18781566
```

It uses normal private SSH/Duo sign-in and a local multiplex socket. No password/token is saved in scripts. It polls once a minute, then waits briefly for Slurm accounting, downloads the run and Slurm log, validates results, creates the report/figures/package and commits to `student-a-sampling`. Close neither the watcher nor the awake Mac until publishing ends. Closing it does not cancel Slurm; restart it to continue. Remove a stale `local-results/job-JOBID.lock` only after verifying no watcher remains active.

Defaults: SSH `zjfogle@slogin.palmetto.clemson.edu`, scratch user `zjfogle`, output `local-results/`. Overrides: `PALMETTO_HOST`, `PALMETTO_USER`, `PALMETTO_SOCKET`, `STUDENT_A_OUTPUT`, `STUDENT_A_PYTHON` (the Python executable). Inputs to publishing must be locally downloaded evidence, not credentials or model weights.

GitHub authentication and a configured author are required. This uses regular Git; no `gh` dependency. A failed or rejected push preserves the isolated checkout and downloaded outputs. Re-run publishing against a freshly cloned branch rather than force-pushing:

```bash
bash scripts/publish_submission.sh /absolute/path/to/download-directory 18781566
```

The upload scope is only `submission/student-a/job-JOBID-TIMESTAMP/` and `submission/student-a/LATEST.md`. Publishing failure reports is intentional: their status remains BLOCKED. Large individual files stop publication; a zip over 90 MiB stays local while individual evidence is committed. Weights, credentials, environments, caches and raw feature datasets are excluded.

## New GPU runs (only if needed)

Preserve the current job. For a fresh run, transfer this branch to Palmetto, activate the existing official environment, and use absolute paths:

```bash
export HF_HOME=/scratch/$USER/huggingface
export UV_CACHE_DIR=/scratch/$USER/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/$USER/uv-python
export STUDENT_A_ROOT=/absolute/path/to/this/team-checkout
export ALPAMAYO15_ROOT=/scratch/$USER/student-a-setup/alpamayo1.5
export CLIP_IDS_FILE="$STUDENT_A_ROOT/configs/ten_clips.txt"
unset RUN_ROOT
source "$ALPAMAYO15_ROOT/.venv/bin/activate"
cd "$STUDENT_A_ROOT"
python --version
python -m unittest discover -s tests -v
sbatch --test-only scripts/run_15.sbatch
sbatch --export=ALL scripts/run_15.sbatch
```

Missing installation: the recovered `scripts/palmetto_setup.sh` supports prepare/verify-access/dependencies and separate official Python 3.12 model environments. Its broader access check includes Alpamayo 1. The standard 1.5 setup is an official scratch clone, `uv venv .venv --python 3.12`, activation and `uv sync --active --no-install-package flash-attn`. Reuse existing installations; never reset team edits. No inference on login nodes. Use SDPA when nvcc/Flash Attention is unavailable.

All 1.5 dependencies need HF access: `nvidia/Alpamayo-1.5-10B`, `nvidia/Cosmos-Reason2-8B` and dataset `nvidia/PhysicalAI-Autonomous-Vehicles`. Use private `hf auth login` with the same scratch HF_HOME; decline storing a Git credential. Never put a token on the command line or in a tracked file.

The job runs stock first; custom runs proceed only after stock succeeds. Main artifacts go to `/scratch/$USER/student-a-runs/JOBID`. Optional `TRY_CUDA_GRAPH=1` repeats required runs before graphs. Keep original failures for the report. Job 18780949 demonstrated a Cosmos gate failure, not a Slurm/GPU allocation problem.

## Validate without publishing

```bash
python scripts/finalize_submission.py \
  --download /absolute/path/to/download-directory \
  --output /absolute/path/to/new-handoff-directory \
  --job 18781566
```

This writes READY/BLOCKED status, measured report, three real figures when valid samples exist, recomputed CSV/JSON and SHA256 manifest. It never contacts GitHub or changes a GPU job. Read status.json; successful packaging does not itself mean READY.
