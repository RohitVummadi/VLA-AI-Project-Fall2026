#!/usr/bin/env bash
#SBATCH --job-name=student-a-remaining
#SBATCH --partition=work1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/zjfogle/student-a-finish-%j.log
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}"
STUDENT_A_ROOT="${STUDENT_A_ROOT:-/scratch/zjfogle/student-a-k8-recovery}"
ALPAMAYO15_ROOT="${ALPAMAYO15_ROOT:-/scratch/zjfogle/student-a-setup/alpamayo1.5}"
ALPAMAYO1_ROOT="${ALPAMAYO1_ROOT:-/scratch/zjfogle/student-a-setup/alpamayo}"
BASELINE="${BASELINE:-/scratch/zjfogle/student-a-runs/18789227}"
: "${FINISH_TOOLS:?Set path to this finish bundle}"
case "$(hostname -s)" in *login*) echo 'Refusing login-node execution'; exit 2;; esac
RUN_ROOT="/scratch/zjfogle/student-a-finish-runs/$SLURM_JOB_ID"
[[ ! -e "$RUN_ROOT" ]] || exit 2
mkdir -p "$RUN_ROOT"
exec > >(tee "$RUN_ROOT/job.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$RUN_ROOT/job-exit.txt"' EXIT
export HF_HOME=/scratch/zjfogle/huggingface
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$STUDENT_A_ROOT:$ALPAMAYO15_ROOT/src"
PY15="$ALPAMAYO15_ROOT/.venv/bin/python"
[[ -x "$PY15" ]] || PY15="$ALPAMAYO15_ROOT/a1_5_venv/bin/python"
PY1="$ALPAMAYO1_ROOT/.venv/bin/python"
[[ -x "$PY1" ]] || PY1="$ALPAMAYO1_ROOT/ar1_venv/bin/python"
cd "$STUDENT_A_ROOT"
"$PY15" - "$BASELINE" <<'PY'
from pathlib import Path
import sys
from sampling.benchmark import load_observations
base = Path(sys.argv[1])
for k in (1,4,8,16):
    for repeat in range(3):
        load_observations(base/'benchmark_off'/f'k{k}_r{repeat}.jsonl', k)
print('Existing 1.5 baseline verified; it will not be rerun.')
PY
cp "$BASELINE/ten_clips.txt" "$RUN_ROOT/ten_clips.txt"
head -n 1 "$RUN_ROOT/ten_clips.txt" > "$RUN_ROOT/first_clip.txt"
nvidia-smi > "$RUN_ROOT/nvidia-smi.txt"
cp -a "$STUDENT_A_ROOT/sampling" "$RUN_ROOT/executed_sampling"
cp "$0" "$RUN_ROOT/executed_batch.sbatch"
sacct -j 18781566,18788152,18789227 --parsable2 --format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES > "$RUN_ROOT/previous-accounting.txt" || true
for entry in "$ALPAMAYO15_ROOT" "$ALPAMAYO1_ROOT"; do
    name="$(basename "$entry")"
    git -C "$entry" rev-parse HEAD > "$RUN_ROOT/$name.commit.txt"
    git -C "$entry" status --short > "$RUN_ROOT/$name.status.txt"
done
failures=0
stage() {
    local name="$1"; shift
    if "$@" > "$RUN_ROOT/$name.log" 2>&1; then
        printf '%s\t0\n' "$name" >> "$RUN_ROOT/stage-exits.tsv"
        echo "Completed: $name"
    else
        local code=$?
        printf '%s\t%s\n' "$name" "$code" >> "$RUN_ROOT/stage-exits.tsv"
        echo "Failed: $name (exit $code); evidence preserved; continuing independent stages"
        failures=$((failures+1))
    fi
}
# Graph-only follow-up for completed 1.5 baseline. No baseline rerun.
stage graph15 srun "$PY15" -m sampling.benchmark --output-dir "$RUN_ROOT/benchmark1.5_on" \
  --ks 1 4 8 16 --repeats 3 -- --model 1.5 --attention sdpa --cuda-graph --clip-ids-file "$RUN_ROOT/ten_clips.txt"
# Empirical seeded replay: original K=4 behavior is unchanged.
for replay in first same different; do
    seed=42; [[ "$replay" != different ]] || seed=43
    stage "replay15_$replay" srun "$PY15" -m sampling.sample --model 1.5 --attention sdpa \
      --clip-ids-file "$RUN_ROOT/first_clip.txt" --k 4 --seed "$seed" --warmup 1 \
      --output "$RUN_ROOT/replay1.5_$replay.jsonl"
done
for replay in same different; do
    stage "replay15_${replay}_audit" "$PY15" -m sampling.audit "$RUN_ROOT/replay1.5_first.jsonl" \
      --k 4 --clips 1 --compare "$RUN_ROOT/replay1.5_$replay.jsonl" --output "$RUN_ROOT/replay1.5_$replay.audit.json"
done
# Original Alpamayo environment; no dependency upgrades or upstream changes.
export PYTHONPATH="$STUDENT_A_ROOT:$ALPAMAYO1_ROOT/src"
if [[ -x "$PY1" ]]; then
    verify_r1() { (cd "$ALPAMAYO1_ROOT"; "$PY1" "$STUDENT_A_ROOT/scripts/verify_environment.py" --model alpamayo --output "$RUN_ROOT/environment1.json"); }
    stage r1_environment verify_r1
    if "$PY1" "$FINISH_TOOLS/prepare_r1_stock.py" "$ALPAMAYO1_ROOT" "$RUN_ROOT"; then
        stage stock1 srun "$PY1" "$RUN_ROOT/test_inference_r1_sdpa.py"
    else
        failures=$((failures+1))
        printf 'prepare_stock1\t1\n' >> "$RUN_ROOT/stage-exits.tsv"
    fi
    stage samples1 srun "$PY1" -m sampling.sample --model 1 --attention sdpa \
      --clip-ids-file "$RUN_ROOT/ten_clips.txt" --k 16 --warmup 1 --output "$RUN_ROOT/model1_10clips.jsonl"
    stage samples1_audit "$PY1" -m sampling.audit "$RUN_ROOT/model1_10clips.jsonl" --k 16 --clips 10 \
      --clip-ids-file "$RUN_ROOT/ten_clips.txt" --output "$RUN_ROOT/model1.audit.json"
    stage plots1 "$PY1" -m sampling.plot_examples "$RUN_ROOT/model1_10clips.jsonl" --count 3 --output-dir "$RUN_ROOT/examples1"
    for graph in off on; do
        args=(); [[ "$graph" != on ]] || args=(--cuda-graph)
        stage "benchmark1_$graph" srun "$PY1" -m sampling.benchmark --output-dir "$RUN_ROOT/benchmark1_$graph" \
          --ks 1 4 8 16 --repeats 3 -- --model 1 --attention sdpa --clip-ids-file "$RUN_ROOT/ten_clips.txt" "${args[@]}"
    done
    for replay in first same different; do
        seed=42; [[ "$replay" != different ]] || seed=43
        stage "replay1_$replay" srun "$PY1" -m sampling.sample --model 1 --attention sdpa \
          --clip-ids-file "$RUN_ROOT/first_clip.txt" --k 4 --seed "$seed" --warmup 1 --output "$RUN_ROOT/replay1_$replay.jsonl"
    done
    for replay in same different; do
        stage "replay1_${replay}_audit" "$PY1" -m sampling.audit "$RUN_ROOT/replay1_first.jsonl" \
          --k 4 --clips 1 --compare "$RUN_ROOT/replay1_$replay.jsonl" --output "$RUN_ROOT/replay1_$replay.audit.json"
    done
else
    echo "Original-model interpreter unavailable: $PY1"
    printf 'r1_environment\t127\n' >> "$RUN_ROOT/stage-exits.tsv"
    failures=$((failures+1))
fi
export PYTHONPATH="$STUDENT_A_ROOT:$ALPAMAYO15_ROOT/src"
echo "Finish workflow ended with $failures failed stages. Evidence: $RUN_ROOT"
[[ "$failures" == 0 ]]
