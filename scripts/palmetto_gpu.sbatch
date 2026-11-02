#!/usr/bin/env bash
#SBATCH --job-name=student-a-vla
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=h100:1
#SBATCH --time=06:00:00
#SBATCH --output=student-a-%j.log
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit through sbatch; do not run this on a login node}"
: "${STUDENT_A_ROOT:?Set STUDENT_A_ROOT to the reviewed integration directory}"
: "${ALPAMAYO15_ROOT:?Set ALPAMAYO15_ROOT to official alpamayo1.5 checkout}"
: "${ALPAMAYO1_ROOT:?Set ALPAMAYO1_ROOT to official alpamayo checkout}"
: "${CLIP_IDS_FILE:?Set CLIP_IDS_FILE to the clip list (ten agreed IDs for non-smoke stages)}"
STAGE="${STAGE:-smoke}"
case "$STAGE" in smoke|samples|benchmark|full) ;; *) echo 'STAGE must be smoke, samples, benchmark or full' >&2; exit 2;; esac
case "$(hostname -s)" in *login*) echo 'Refusing inference on a login host' >&2; exit 2;; esac
export HF_HOME="/scratch/$(id -un)/huggingface"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_TELEMETRY=1
cd "$STUDENT_A_ROOT"
# Require absolute paths so Slurm's working directory cannot redirect files.
for PATH_VALUE in "$STUDENT_A_ROOT" "$ALPAMAYO15_ROOT" "$ALPAMAYO1_ROOT" "$CLIP_IDS_FILE"; do
    [[ "$PATH_VALUE" == /* ]] || { echo 'All input paths must be absolute' >&2; exit 2; }
done
RUN_ROOT="${RUN_ROOT:-/scratch/$(id -un)/student-a-runs/$SLURM_JOB_ID}"
[[ "$RUN_ROOT" == /* && ! -e "$RUN_ROOT" ]] || { echo 'RUN_ROOT must be a fresh absolute path' >&2; exit 2; }
mkdir -p "$RUN_ROOT"
mkdir -p "$HF_HOME"
nvidia-smi > "$RUN_ROOT/nvidia-smi.txt"
export PYTHONPATH="$STUDENT_A_ROOT"
PYTHON="$ALPAMAYO15_ROOT/.venv/bin/python"
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" - "$CLIP_IDS_FILE" "$RUN_ROOT" "$STAGE" <<'PY'
import argparse, hashlib, json, sys
from pathlib import Path
from sampling.common import read_clips
source, dest = Path(sys.argv[1]), Path(sys.argv[2])
clips = read_clips(argparse.Namespace(clip_ids=None,clip_ids_file=str(source)))
if sys.argv[3] != 'smoke' and len(clips) != 10:
    raise SystemExit('Exactly ten agreed clip IDs are required for samples/benchmarks')
(dest/'requested_clips.txt').write_text('\n'.join(clips)+'\n')
(dest/'first_clip.txt').write_text(clips[0]+'\n')
(dest/'clip_list_source.json').write_text(json.dumps(dict(source=str(source),
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), clip_ids=clips),indent=2))
PY
set_model() {
    MODEL="$1"
    if [[ "$MODEL" == 1.5 ]]; then MODEL_ROOT="$ALPAMAYO15_ROOT"; else MODEL_ROOT="$ALPAMAYO1_ROOT"; fi
    PYTHON="$MODEL_ROOT/.venv/bin/python"
    test -x "$PYTHON"
    export PYTHONPATH="$STUDENT_A_ROOT:$MODEL_ROOT/src"
}
# Smoke-test both environments/models before any sweep or ten-clip run.
for MODEL_ID in 1.5 1; do
    set_model "$MODEL_ID"
    if [[ "$MODEL" == 1.5 ]]; then REPO_NAME=alpamayo1.5; else REPO_NAME=alpamayo; fi
    (cd "$MODEL_ROOT"; "$PYTHON" "$STUDENT_A_ROOT/scripts/verify_environment.py" \
        --model "$REPO_NAME" --output "$RUN_ROOT/environment${MODEL}.json")
    srun "$PYTHON" -m sampling.sample --model "$MODEL" --clip-ids-file "$RUN_ROOT/first_clip.txt" \
        --k 1 --output "$RUN_ROOT/smoke${MODEL}.jsonl"
    "$PYTHON" -m sampling.audit "$RUN_ROOT/smoke${MODEL}.jsonl" --k 1 --clips 1 \
        --clip-ids-file "$RUN_ROOT/first_clip.txt" --output "$RUN_ROOT/smoke${MODEL}.audit.json"
done
if [[ "$STAGE" == smoke ]]; then echo "Smoke tests finished: $RUN_ROOT"; exit 0; fi
for MODEL_ID in 1.5 1; do
    set_model "$MODEL_ID"
    if [[ "$STAGE" == samples || "$STAGE" == full ]]; then
        srun "$PYTHON" -m sampling.sample --model "$MODEL" --clip-ids-file "$RUN_ROOT/requested_clips.txt" \
            --k 16 --output "$RUN_ROOT/model${MODEL}_10clips.jsonl"
        "$PYTHON" -m sampling.audit "$RUN_ROOT/model${MODEL}_10clips.jsonl" --k 16 --clips 10 \
            --clip-ids-file "$RUN_ROOT/requested_clips.txt" --output "$RUN_ROOT/model${MODEL}_10clips.audit.json"
        "$PYTHON" -m sampling.plot_examples "$RUN_ROOT/model${MODEL}_10clips.jsonl" \
            --output-dir "$RUN_ROOT/examples${MODEL}"
        for REPLAY in first same different; do
            SEED=42; [[ "$REPLAY" != different ]] || SEED=43
            srun "$PYTHON" -m sampling.sample --model "$MODEL" --clip-ids-file "$RUN_ROOT/first_clip.txt" \
                --k 4 --seed "$SEED" --warmup 1 --output "$RUN_ROOT/replay${MODEL}_${REPLAY}.jsonl"
        done
        for OTHER in same different; do
            "$PYTHON" -m sampling.audit "$RUN_ROOT/replay${MODEL}_first.jsonl" --k 4 --clips 1 \
                --compare "$RUN_ROOT/replay${MODEL}_${OTHER}.jsonl" --output "$RUN_ROOT/replay${MODEL}_${OTHER}.audit.json"
        done
    fi
    if [[ "$STAGE" == benchmark || "$STAGE" == full ]]; then
        for GRAPH in off on; do
            GRAPH_ARGS=()
            [[ "$GRAPH" != on ]] || GRAPH_ARGS=(--cuda-graph)
            srun "$PYTHON" -m sampling.benchmark --output-dir "$RUN_ROOT/benchmark${MODEL}_${GRAPH}" \
                --repeats 3 -- --model "$MODEL" --clip-ids-file "$RUN_ROOT/requested_clips.txt" "${GRAPH_ARGS[@]}"
        done
        "$PYTHON" -m sampling.audit "$RUN_ROOT/benchmark${MODEL}_off/k16_r0.jsonl" --k 16 --clips 10 \
            --compare "$RUN_ROOT/benchmark${MODEL}_on/k16_r0.jsonl" --output "$RUN_ROOT/graph${MODEL}.audit.json"
    fi
done
echo "Requested stage completed: $STAGE; results: $RUN_ROOT"
