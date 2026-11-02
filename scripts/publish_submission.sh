#!/usr/bin/env bash
# Commit/push authorization is required before invoking this publishing entry point.
set -euo pipefail
DOWNLOAD="${1:?Usage: bash scripts/publish_submission.sh DOWNLOAD_DIRECTORY JOB_ID}"
JOB="${2:?Supply Slurm job ID}"
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo 'Job ID must be numeric'; exit 2; }
DOWNLOAD="$(cd "$DOWNLOAD" && pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${STUDENT_A_PYTHON:-python3}"
"$PYTHON" -c 'import numpy, matplotlib' || { echo 'Use Python 3.12 with requirements-review.txt; set STUDENT_A_PYTHON to its executable'; exit 2; }
BRANCH=student-a-sampling
REPO=https://github.com/RohitVummadi/VLA-AI-Project-Fall2026.git
CHECKOUT=$(mktemp -d "${TMPDIR:-/tmp}/alpamayo-publish-${JOB}-XXXXXX")
git clone --single-branch --branch "$BRANCH" "$REPO" "$CHECKOUT"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
REL="submission/student-a/job-${JOB}-${STAMP}"
TARGET="$CHECKOUT/$REL"
mkdir -p "$(dirname "$TARGET")"
"$PYTHON" "$CHECKOUT/scripts/finalize_submission.py" --download "$DOWNLOAD" --output "$TARGET" --job "$JOB"
"$PYTHON" "$CHECKOUT/scripts/check_publish.py" "$TARGET"
# Publish one flat, browsable handoff and a portable zip containing its source.
"$PYTHON" - "$CHECKOUT" "$TARGET" "$DOWNLOAD" <<'PY'
import json,subprocess,sys,zipfile
from pathlib import Path
repo,target,download=map(Path,sys.argv[1:])
status=json.loads((target/'status.json').read_text())
rel=target.relative_to(repo)
(repo/'submission/student-a/LATEST.md').write_text(f'# Latest Student A handoff\n\n**{status["status"]}** — Slurm job {status["job_id"]}.\n\n[Report]({target.name}/REPORT.md) · [Status/blockers]({target.name}/status.json) · [Manifest]({target.name}/MANIFEST.json)\n\nREADY covers the Student A Alpamayo 1.5 pipeline only. Team-wide report integration, the separate model 1 comparison and seed replay remain separate requirements.\n')
archive=download.parent/(download.name+'-submission.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in target.rglob('*'):
  if f.is_file(): z.write(f,'results/'+str(f.relative_to(target)))
 names=subprocess.check_output(['git','ls-files'],cwd=repo,text=True).splitlines()
 for name in names:
  if name.startswith(('sampling/','tests/','scripts/','configs/','docs/student-a/')) or name in ['README.md','requirements-review.txt']:
   f=repo/name
   if f.is_file(): z.write(f,'source/'+name)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
print('Portable package:',archive)
if archive.stat().st_size <= 90*1024**2:
 import shutil
 shutil.copy2(archive,target/'alpamayo_studentA_results.zip')
else:
 (target/'ARCHIVE_LOCATION.md').write_text('Portable zip exceeds 90 MiB and was kept on the local machine. All individual submission files are browsable here.\n')
PY
"$PYTHON" "$CHECKOUT/scripts/check_publish.py" "$TARGET"
git -C "$CHECKOUT" add -- "$REL" submission/student-a/LATEST.md
# Respect the user's existing Git author configuration; never invent an identity.
if ! git -C "$CHECKOUT" var GIT_AUTHOR_IDENT >/dev/null 2>&1; then
 echo "Git author identity is missing. Set git config user.name and user.email in $CHECKOUT, then commit/push there."; exit 2
fi
git -C "$CHECKOUT" commit -m "Add validated Student A job $JOB submission handoff"
# A concurrent update causes a safe rejection; never force-push or overwrite it.
git -C "$CHECKOUT" push origin "HEAD:refs/heads/$BRANCH"
echo "Published: https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/tree/$BRANCH/$REL"
