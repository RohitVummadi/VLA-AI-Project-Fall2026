#!/usr/bin/env bash
#SBATCH --job-name=vla-week4
#SBATCH --partition=work1
#SBATCH --gpus=1
#SBATCH --constraint=gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/rvummad/week4-gpu-%j.log
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit through Slurm}"
ROOT=/home/rvummad/week4-continuation-code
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
# Approved total: ten GPU-hours. Prior jobs use at most 21,549 seconds.
# This sequential four-hour job caps the combined total at 35,949 seconds.
grep -q 'TimeLimit=04:00:00' "$RUN/allocation.txt"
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
PREVIOUS=/scratch/rvummad/week4-gpu/19669108
"$P15" -m scripts.run_week4_sweep --previous-dir "$PREVIOUS/model15" --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --output-dir "$RUN/model15"
export PYTHONPATH="$ROOT:$SETUP/alpamayo/src"
"$P1" -m scripts.run_week4_sweep --previous-dir "$PREVIOUS/model1" --decoded-cache-dir "$DECODED" --model 1 --model-revision "$R1" --output-dir "$RUN/model1"
export PYTHONPATH="$ROOT:$SETUP/alpamayo1.5/src"
for condition in clean gaussian_noise darkening fog; do
 "$P15" - "$PREVIOUS/$condition.jsonl" "$RUN/$condition.jsonl" "$condition" "$R15" "$RUN" <<'INNER'
import json,sys
from pathlib import Path
from scripts.run_week4_sweep import reuse_complete
condition=sys.argv[3]
settings=dict(model='1.5',k=8,temperature=.8,top_p=.98,seed=42,t0_us=5100000,cuda_graph=False,
              perturbation=None if condition=='clean' else condition)
if condition!='clean':settings.update(severity=2,perturb_seed=4420)
ids=Path('configs/week4_20_clips.txt').read_text().splitlines()
reused=reuse_complete(sys.argv[1],sys.argv[2],ids,settings,
                      Path('configs/dataset_revision.txt').read_text().strip(),sys.argv[4])
Path(sys.argv[5],condition+'.reuse.json').write_text(json.dumps(dict(reused=reused,previous=sys.argv[1]))+'\n')
INNER
 if test ! -L "$RUN/$condition.jsonl"; then
  extra=()
  if test "$condition" != clean; then extra=(--perturbation "$condition" --severity 2 --perturb-seed 4420); fi
  "$P15" -m sampling.sample --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature .8 --top-p .98 --seed 42 --warmup 1 "${extra[@]}" --output "$RUN/$condition.jsonl"
 fi
done
