#!/usr/bin/env bash
#SBATCH --job-name=vla-week4
#SBATCH --partition=work1
#SBATCH --gpus=1
#SBATCH --constraint=gpu_h100|gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:54:00
#SBATCH --output=/scratch/rvummad/week4-gpu-%j.log
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit through Slurm}"
ROOT=/home/rvummad/vla-week4
SETUP=/scratch/rvummad/student-a-setup
export HF_HOME=/scratch/rvummad/huggingface
export OMP_NUM_THREADS=8
export MPLCONFIGDIR=/scratch/rvummad/matplotlib
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RUN=/scratch/rvummad/week4-gpu/$SLURM_JOB_ID
test ! -e "$RUN"
mkdir -p "$RUN"
trap 'code=$?; echo "exit_code=$code" > "$RUN/job-exit.txt"' EXIT
scontrol show job -o "$SLURM_JOB_ID" > "$RUN/allocation.txt"
# Initial job 19668122 used 309 GPU-seconds. This job adds at most 21,240.
# Combined allocation is capped at 21,549 seconds, below the six-hour budget.
grep -q 'TimeLimit=05:54:00' "$RUN/allocation.txt"
grep -Eq 'gres/gpu=1(,| |$)' "$RUN/allocation.txt"
DECODED=/scratch/rvummad/week4-decoded-cache
cd "$ROOT"
P15="$SETUP/alpamayo1.5/.venv/bin/python"
P1="$SETUP/alpamayo/.venv/bin/python"
revision() {
 "$P15" - "$SETUP/week4-cache-status.json" "$1" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
row=next(r for r in rows if r['repo_id']==sys.argv[2])
assert row['status']=='cached'
print(row['revision'])
PY
}
R15=$(revision nvidia/Alpamayo-1.5-10B)
R1=$(revision nvidia/Alpamayo-R1-10B)
export PYTHONPATH="$ROOT:$SETUP/alpamayo1.5/src"
"$P15" - <<'PY'
import torch
assert torch.cuda.is_available()
assert torch.cuda.device_count()==1
assert torch.cuda.get_device_properties(0).total_memory>=75*1024**3
print(torch.cuda.get_device_name(0),flush=True)
PY
CLIP=$(head -n 1 configs/week4_20_clips.txt)
"$P15" -m sampling.sample --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --clip-ids "$CLIP" --k 8 --temperature .8 --top-p .98 --seed 42 --warmup 1 --output "$RUN/smoke_clean.jsonl"
"$P15" -m sampling.sample --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --clip-ids "$CLIP" --k 8 --temperature .8 --top-p .98 --seed 42 --warmup 1 --perturbation gaussian_noise --severity 2 --perturb-seed 4420 --output "$RUN/smoke_noise.jsonl"
"$P15" -m sampling.audit "$RUN/smoke_clean.jsonl" --k 8 --clips 1
"$P15" -m sampling.audit "$RUN/smoke_noise.jsonl" --k 8 --clips 1
"$P15" -m scripts.run_week4_sweep --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --output-dir "$RUN/model15"
export PYTHONPATH="$ROOT:$SETUP/alpamayo/src"
"$P1" -m scripts.run_week4_sweep --decoded-cache-dir "$DECODED" --model 1 --model-revision "$R1" --output-dir "$RUN/model1"
export PYTHONPATH="$ROOT:$SETUP/alpamayo1.5/src"
"$P15" -m sampling.sample --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature .8 --top-p .98 --seed 42 --warmup 1 --output "$RUN/clean.jsonl"
for condition in gaussian_noise darkening fog; do
 "$P15" -m sampling.sample --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature .8 --top-p .98 --seed 42 --warmup 1 --perturbation "$condition" --severity 2 --perturb-seed 4420 --output "$RUN/$condition.jsonl"
 "$P15" -m eval.week4_perturbation --clean "$RUN/clean.jsonl" --corrupt "$RUN/$condition.jsonl" --condition "$condition" --output "$RUN/${condition}_summary.json"
done
