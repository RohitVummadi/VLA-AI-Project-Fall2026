#!/usr/bin/env bash
#SBATCH --job-name=vla-week5
#SBATCH --partition=work1
#SBATCH --gpus=1
#SBATCH --constraint=gpu_h100|gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit through Slurm}"
: "${WEEK5_SETUP:?Set the existing Student A setup directory}"
: "${WEEK5_RUN_ROOT:?Set a writable Week 5 output directory}"
: "${WEEK5_DECODED_CACHE:?Set a decoded input cache directory}"
mode=${1:?Pass repair or perturb}
run="$WEEK5_RUN_ROOT/$SLURM_JOB_ID"
mkdir -p "$WEEK5_RUN_ROOT"
mkdir "$run"
scontrol show job -o "$SLURM_JOB_ID" > "$run/allocation.txt"
trap 'code=$?; printf "%s\n" "$code" > "$run/exit_code.txt"' EXIT
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$WEEK5_SETUP/alpamayo1.5/src"
python="$WEEK5_SETUP/alpamayo1.5/.venv/bin/python"
case "$mode" in
  repair)
    "$python" -m scripts.week5_repair --output-dir "$run/repair" --decoded-cache-dir "$WEEK5_DECODED_CACHE"
    ;;
  perturb)
    for condition in fog darkening; do
      for k in 1 16; do
        "$python" -m sampling.sample --week5-redraw --model 1.5 \
          --model-revision 7aba8293c09993f2e125c6819df05d7fa3e873ea \
          --clip-ids-file configs/week5_perturbation_100.txt --decoded-cache-dir "$WEEK5_DECODED_CACHE" \
          --k "$k" --temperature 0.6 --top-p 0.98 --seed 42 --warmup 1 \
          --perturbation "$condition" --severity 2 --perturb-seed 4420 \
          --output "$run/${condition}_k${k}.jsonl"
      done
    done
    ;;
  *) printf 'Unknown experiment: %s\n' "$mode" >&2; exit 2 ;;
esac
