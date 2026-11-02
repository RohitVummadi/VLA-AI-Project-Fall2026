#!/usr/bin/env bash
# Run on your Mac: bash scripts/finish_submission.sh 18781566
set -euo pipefail
JOB="${1:-18781566}"
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo 'Numeric Slurm job ID required'; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${PALMETTO_HOST:-zjfogle@slogin.palmetto.clemson.edu}"
REMOTE_USER="${PALMETTO_USER:-zjfogle}"
SOCKET="${PALMETTO_SOCKET:-/tmp/alpamayo-finish-${UID}.sock}"
OUT="${STUDENT_A_OUTPUT:-$ROOT/local-results}"
mkdir -p "$OUT"
# Prevent two local watchers for this job publishing competing commits.
LOCK="$OUT/job-$JOB.lock"
mkdir "$LOCK" 2>/dev/null || { echo "Watcher already active or stale lock: $LOCK. Inspect it before removing."; exit 2; }
trap 'rmdir "$LOCK"' EXIT
if ! ssh -S "$SOCKET" -O check "$HOST" >/dev/null 2>&1; then
 echo 'Complete private Palmetto login/Duo; no password is saved in this script.'
 ssh -M -S "$SOCKET" -o ControlPersist=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -fN "$HOST"
fi
while true; do
 STATE=$(ssh -S "$SOCKET" "$HOST" "squeue -h -j $JOB -o '%T'") || { echo 'Connection lost; rerun to reconnect. GPU job is unaffected.'; exit 1; }
 [ -n "$STATE" ] || break
 echo "$(date): job $JOB $STATE; next check in 60 seconds"
 sleep 60
done
DEST="$OUT/job-$JOB-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$DEST"
# Wait briefly for accounting to record a terminal state after squeue becomes empty.
for ATTEMPT in 1 2 3 4 5; do
 ssh -S "$SOCKET" "$HOST" "sacct -j $JOB --format=JobID,State,ExitCode,Elapsed,AllocTRES -P" > "$DEST/slurm-accounting.txt"
 if awk -F'|' -v job="$JOB" '$1==job && $2 !~ /PENDING|RUNNING|COMPLETING/ {found=1} END {exit !found}' "$DEST/slurm-accounting.txt"; then break; fi
 sleep 10
done
REMOTE="/scratch/$REMOTE_USER/student-a-runs/$JOB"
if ssh -S "$SOCKET" "$HOST" "test -d '$REMOTE'"; then
 scp -r -o ControlPath="$SOCKET" "$HOST:$REMOTE" "$DEST/run"
else
 mkdir "$DEST/run"
 echo 'Run directory missing' > "$DEST/run-directory-missing.txt"
fi
scp -o ControlPath="$SOCKET" "$HOST:/scratch/$REMOTE_USER/student-a-review-20261030/student-a/alpamayo15-$JOB.log" "$DEST/slurm.log" || echo 'Slurm log unavailable' > "$DEST/slurm-log-download-error.txt"
# Downloads remain safe if GitHub authentication or publishing fails. Re-run only
# publish_submission.sh DEST JOB to retry publishing without downloading again.
bash "$ROOT/scripts/publish_submission.sh" "$DEST" "$JOB"
