#!/usr/bin/env bash
#SBATCH --job-name=vla-fog-seed43
#SBATCH --partition=work1
#SBATCH --gpus=1
#SBATCH --constraint=gpu_h100|gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/rvummad/week4-fog-%j.log
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit through Slurm}"
ROOT=/scratch/rvummad/week4-fog-seed43-code-20261111-launch2
SETUP=/scratch/rvummad/student-a-setup
RUN=/scratch/rvummad/week4-fog-seed43/$SLURM_JOB_ID
P15="$SETUP/alpamayo1.5/.venv/bin/python"
export HF_HOME=/scratch/rvummad/huggingface
unset HF_HUB_OFFLINE
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$ROOT:$SETUP/alpamayo1.5/src"
test ! -e "$RUN"
mkdir -p "$RUN"
trap 'code=$?; echo "exit_code=$code" > "$RUN/job-exit.txt"' EXIT
scontrol show job -o "$SLURM_JOB_ID" > "$RUN/allocation.txt"
grep -q 'TimeLimit=00:20:00' "$RUN/allocation.txt"
grep -Eq 'gres/gpu=1(,| |$)' "$RUN/allocation.txt"
cd "$ROOT"
cp fog_protocol.json "$RUN/protocol.json"
"$P15" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1
assert torch.cuda.get_device_properties(0).total_memory >= 75*1024**3
print(torch.cuda.get_device_name(0),flush=True)
PY
incomplete=0
for condition in clean fog; do
  extra=()
  if test "$condition" = fog; then extra=(--perturbation fog --severity 2 --perturb-seed 4420); fi
  "$P15" -m scripts.run_untouched_perturbation --continue-on-error \
    --max-generation-length 256 --decoded-cache-dir /scratch/rvummad/week4-decoded-cache \
    --model 1.5 --model-revision 7aba8293c09993f2e125c6819df05d7fa3e873ea \
    --dataset-revision 71c92e95a7b02b4febfd8c87dd38989bbec757ef \
    --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature .8 --top-p .98 \
    --seed 43 --warmup 1 "${extra[@]}" --output "$RUN/$condition.jsonl" || incomplete=1
done
exit "$incomplete"
