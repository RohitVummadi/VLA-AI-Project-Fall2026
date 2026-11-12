#!/usr/bin/env bash
#SBATCH --job-name=vla-week4
#SBATCH --partition=work1
#SBATCH --gpus=1
#SBATCH --constraint=gpu_h100|gpu_a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=09:05:00
#SBATCH --output=/scratch/rvummad/week4-gpu-%j.log
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit through Slurm}"
ROOT=/home/rvummad/week4-recovery-code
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
# Prior GPU allocations total2,754 seconds; the diagnostic adds at most300.
# This32,700-second allocation caps all attempts at35,754 seconds, below ten hours.
grep -q 'TimeLimit=09:05:00' "$RUN/allocation.txt"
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
GENERATION=$("$P15" - "$RUN" <<'POLICY'
import hashlib,json,sys
from pathlib import Path
path=Path('/scratch/rvummad/week4-generation-diagnostic/results.json')
rows=json.loads(path.read_text());by_limit={r['max_generation_length']:r for r in rows}
assert set(by_limit)=={256,512},'Incomplete generation diagnostic'
valid=lambda limit:by_limit[limit]['valid_pair'] and by_limit[limit]['trajectory_marker_present']
length=512 if not valid(256) and valid(512) else 256
record=dict(max_generation_length=length,uniform_for_all_models_and_conditions=True,
            diagnostic_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            reason='Raise cap only if missing-marker diagnostic fails at256 and succeeds at512; otherwise retain256',
            preserve_original_attempts=True)
Path(sys.argv[1],'generation_policy.json').write_text(json.dumps(record,indent=2)+'\n')
print(length)
POLICY
)
incomplete=0
"$P15" -m scripts.run_week4_sweep --continue-on-error --max-generation-length "$GENERATION" --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --output-dir "$RUN/model15" || incomplete=1
export PYTHONPATH="$ROOT:$SETUP/alpamayo/src"
"$P1" -m scripts.run_week4_sweep --continue-on-error --max-generation-length "$GENERATION" --decoded-cache-dir "$DECODED" --model 1 --model-revision "$R1" --output-dir "$RUN/model1" || incomplete=1
export PYTHONPATH="$ROOT:$SETUP/alpamayo1.5/src"
for condition in clean gaussian_noise darkening fog; do
 extra=()
 if test "$condition" != clean; then extra=(--perturbation "$condition" --severity 2 --perturb-seed 4420); fi
 "$P15" -m sampling.sample --continue-on-error --max-generation-length "$GENERATION" --decoded-cache-dir "$DECODED" --model 1.5 --model-revision "$R15" --clip-ids-file configs/week4_20_clips.txt --k 8 --temperature .8 --top-p .98 --seed 42 --warmup 1 "${extra[@]}" --output "$RUN/$condition.jsonl" || incomplete=1
done
exit "$incomplete"
