#!/usr/bin/env bash
#SBATCH --job-name=vla-week6
#SBATCH --partition=work1
#SBATCH --gpus=1
#SBATCH --constraint=gpu_h100|gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --array=0-4%2
set -euo pipefail
umask 077
: "${SLURM_ARRAY_TASK_ID:?Submit through Slurm}"
: "${WEEK6_RUN_ROOT:?Set a new shared run directory}"
: "${WEEK6_SETUP:?Set the existing Student A setup directory}"
: "${WEEK6_DECODED_CACHE:?Set the decoded input cache directory}"
cd "${SLURM_SUBMIT_DIR:?}"
task=$(python3 -m scripts.week6_test task "$SLURM_ARRAY_TASK_ID")
read -r name model <<< "$task"
case "$model" in
  1) upstream="$WEEK6_SETUP/alpamayo" ;;
  1.5) upstream="$WEEK6_SETUP/alpamayo1.5" ;;
  *) printf 'Unknown frozen checkpoint: %s\n' "$model" >&2; exit 2 ;;
esac
python="$upstream/.venv/bin/python"
test -x "$python"
export HF_HOME="${HF_HOME:-/scratch/$USER/huggingface}"
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$upstream/src"
printf 'Frozen run %s on %s\n' "$name" "$(hostname)"
scontrol show job -o "$SLURM_JOB_ID"
"$python" -m scripts.week6_test sample "$name" "$WEEK6_RUN_ROOT" "$WEEK6_DECODED_CACHE"
