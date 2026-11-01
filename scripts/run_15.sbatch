#!/usr/bin/env bash
#SBATCH --job-name=alpamayo15-review
#SBATCH --partition=work1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=alpamayo15-%j.log
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${STUDENT_A_ROOT:?Set absolute bundle path}"
: "${ALPAMAYO15_ROOT:?Set absolute official repo path}"
case "$(hostname -s)" in *login*) echo 'Refusing login-node inference'; exit 2;; esac
export HF_HOME=/scratch/$USER/huggingface
export UV_CACHE_DIR=/scratch/$USER/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/$USER/uv-python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$STUDENT_A_ROOT:$ALPAMAYO15_ROOT/src"
PYTHON="$ALPAMAYO15_ROOT/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$ALPAMAYO15_ROOT/a1_5_venv/bin/python"
RUN_ROOT="${RUN_ROOT:-/scratch/$USER/student-a-runs/$SLURM_JOB_ID}"
[[ "$RUN_ROOT" == /* && ! -e "$RUN_ROOT" ]] || { echo 'Use fresh absolute RUN_ROOT'; exit 2; }
mkdir -p "$RUN_ROOT" "$HF_HOME"
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$RUN_ROOT/job-exit.txt"' EXIT
exec > >(tee "$RUN_ROOT/job.log") 2>&1
cd "$STUDENT_A_ROOT"
date -u
hostname
nvidia-smi | tee "$RUN_ROOT/nvidia-smi.txt"
git -C "$ALPAMAYO15_ROOT" rev-parse HEAD > "$RUN_ROOT/upstream-commit.txt"
git -C "$ALPAMAYO15_ROOT" status --short > "$RUN_ROOT/upstream-status.txt"
"$PYTHON" -m pip --version > /dev/null 2>&1 && "$PYTHON" -m pip freeze > "$RUN_ROOT/pip-freeze.txt" || true
(cd "$ALPAMAYO15_ROOT"; "$PYTHON" "$STUDENT_A_ROOT/scripts/verify_environment.py" --model alpamayo1.5 --output "$RUN_ROOT/environment.json")
"$PYTHON" -m unittest discover -s tests -v > "$RUN_ROOT/cpu-tests.log" 2>&1
# Run the official example, changing only the documented attention backend.
"$PYTHON" "$STUDENT_A_ROOT/scripts/prepare_stock.py" "$ALPAMAYO15_ROOT" "$RUN_ROOT"
srun "$PYTHON" "$RUN_ROOT/test_inference_sdpa.py" | tee "$RUN_ROOT/stock-inference.log"
[[ "${STOCK_ONLY:-0}" != 1 ]] || exit 0
: "${CLIP_IDS_FILE:?Supply ten real dev IDs; see README_ROHIT_CURRENT.md}"
"$PYTHON" - "$CLIP_IDS_FILE" "$RUN_ROOT" <<'CHECK'
import argparse, sys
from pathlib import Path
from sampling.common import read_clips
clips=read_clips(argparse.Namespace(clip_ids=None,clip_ids_file=sys.argv[1]))
if len(clips)!=10 or len(set(clips))!=10:
    raise SystemExit('Exactly ten distinct real clip IDs required')
Path(sys.argv[2], 'ten_clips.txt').write_text('\n'.join(clips)+'\n')
CHECK
srun "$PYTHON" -m sampling.benchmark --output-dir "$RUN_ROOT/benchmark_off" --ks 1 4 8 16 --repeats 3 -- --model 1.5 --attention sdpa --clip-ids-file "$RUN_ROOT/ten_clips.txt"
srun "$PYTHON" -m sampling.sample --model 1.5 --attention sdpa --clip-ids-file "$RUN_ROOT/ten_clips.txt" --k 16 --warmup 1 --output "$RUN_ROOT/model1.5_10clips.jsonl"
"$PYTHON" -m sampling.audit "$RUN_ROOT/model1.5_10clips.jsonl" --k 16 --clips 10 --clip-ids-file "$RUN_ROOT/ten_clips.txt" --output "$RUN_ROOT/samples.audit.json"
"$PYTHON" -m sampling.plot_examples "$RUN_ROOT/model1.5_10clips.jsonl" --count 3 --output-dir "$RUN_ROOT/examples"
# Optional work can fail without invalidating completed required artifacts.
if [[ "${TRY_CUDA_GRAPH:-0}" == 1 ]]; then
    srun "$PYTHON" -m sampling.benchmark --output-dir "$RUN_ROOT/benchmark_on" --ks 1 4 8 16 --repeats 3 -- --model 1.5 --attention sdpa --cuda-graph --clip-ids-file "$RUN_ROOT/ten_clips.txt" || echo 'Optional CUDA graph run failed; inspect log'
fi
echo "Required runs complete: $RUN_ROOT"
