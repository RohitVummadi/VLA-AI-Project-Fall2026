"""Run one model's Week 4 full-dev sweep inside an existing Slurm GPU allocation.

Activate the matching official model environment first. This script creates no
allocation or remote connection. Outputs go into a new directory and use the
current Python executable. Do not launch both models from one model environment.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def configurations(model):
    if model not in ("1", "1.5"):
        raise ValueError("Model must be 1 or 1.5")
    values = [("k1_t06", 1, .6), ("k16_t06", 16, .6),
              ("k16_t08", 16, .8), ("k16_t10", 16, 1.)]
    if model == "1.5":
        values.append(("k32_t10", 32, 1.))
    return values


def check_execution_host():
    if "login" in socket.gethostname().lower() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use an existing Slurm GPU compute allocation, not a login/local host")


def reuse_complete(previous, output, clip_ids, settings, revision, model_revision):
    """Link only audited complete runs; partial attempts remain in their directory."""
    previous,output=Path(previous),Path(output)
    sidecar=previous.with_suffix('.run.json')
    if not sidecar.exists():return False
    record=json.loads(sidecar.read_text())
    if record.get('status')!='complete':return False
    from sampling.benchmark import load_observations
    from sampling.sample import source_digest
    record,_=load_observations(previous,settings['k'])
    if (set(record['clip_ids'])!=set(clip_ids) or len(record['clip_ids'])!=len(clip_ids)
            or any(record['settings'].get(key)!=value for key,value in settings.items())
            or record.get('dataset_revision')!=revision
            or record.get('model_revision_resolved')!=model_revision
            or record.get('sampling_python_source_sha256')!=source_digest(ROOT/'sampling')):
        raise ValueError('Completed prior run has incompatible settings or source revision')
    for suffix in ('.jsonl','.run.json','.metrics.jsonl','.errors.jsonl'):
        output.with_suffix(suffix).symlink_to(previous.with_suffix(suffix).resolve())
    return True


def run_sweep(model, output_dir, dev_csv, revision_file, runner=None, model_revision=None, decoded_cache_dir=None, previous_dir=None, max_generation_length=256, continue_on_error=False):
    if type(max_generation_length) is not int or max_generation_length<=0:
        raise ValueError('Generation length must be a positive integer')
    configs = configurations(model)
    runner = subprocess.run if runner is None else runner
    dev_csv, revision_file = Path(dev_csv), Path(revision_file)
    with dev_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["clip_id"].strip() for row in rows]
    times = {int(row["t0_us"]) for row in rows}
    if len(ids) != 300 or len(set(ids)) != 300 or any(not clip for clip in ids):
        raise ValueError("Expected exactly 300 distinct nonempty dev clip IDs")
    if len(times) != 1 or min(times) <= 1_600_000:
        raise ValueError("Dev clips must share one valid t0_us for the sampler")
    revision = revision_file.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Dataset pin must be a 40-character commit hash")
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = output_dir / "dev_ids.txt"
    manifest.write_text("\n".join(ids) + "\n")
    record = dict(status="running", model=model, dataset_revision=revision,
                  dev_clips=len(ids), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                  host=socket.gethostname(), python=sys.executable,
                  started_utc=datetime.now(timezone.utc).isoformat(), completed=[],
                  configurations=[dict(name=n, k=k, temperature=t) for n, k, t in configs],
                  source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (dev_csv, revision_file, Path(__file__), manifest)})
    status_path = output_dir / "sweep_status.json"
    def save():
        status_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    save()
    name = None
    try:
        for name, k, temperature in configs:
            output = output_dir / (name + ".jsonl")
            if previous_dir and reuse_complete(Path(previous_dir)/(name+'.jsonl'),output,ids,
                    dict(model=model,k=k,temperature=temperature,top_p=.98,seed=42,max_generation_length=max_generation_length,
                         t0_us=next(iter(times)),cuda_graph=False,perturbation=None),revision,model_revision):
                record.setdefault('reused',[]).append(dict(configuration=name,source=str(Path(previous_dir)/(name+'.jsonl'))))
                record['completed'].append(name);save();continue
            command = [sys.executable, "-m", "sampling.sample", "--model", model,
                       "--clip-ids-file", str(manifest), "--dataset-revision", revision,
                       "--k", str(k), "--temperature", str(temperature), "--top-p", "0.98",
                       "--seed", "42", "--warmup", "1", "--t0-us", str(next(iter(times))),
                       "--max-generation-length",str(max_generation_length),
                       "--output", str(output)]
            if continue_on_error:command.append('--continue-on-error')
            if model_revision:
                command.extend(['--model-revision', model_revision])
            if decoded_cache_dir:
                command.extend(['--decoded-cache-dir',str(decoded_cache_dir)])
            record["active_configuration"] = name
            save()
            try:
                with (output_dir / (name + ".log")).open("x") as log:
                    runner(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError:
                if not continue_on_error:raise
                sidecar=json.loads(output.with_suffix('.run.json').read_text())
                if (sidecar.get('status')!='failed' or sidecar.get('requested_clips')!=300
                        or sidecar.get('successful_clips',0)+sidecar.get('failures',0)!=300):
                    raise ValueError('Interrupted run does not account for all300 clips')
                record.setdefault('failed',[]).append(dict(configuration=name,successful_clips=sidecar['successful_clips'],
                                                          failures=sidecar['failures']))
                save();continue
            sidecar = json.loads(output.with_suffix(".run.json").read_text())
            if (sidecar.get("status") != "complete" or sidecar.get("successful_clips") != 300
                    or sidecar.get("requested_clips") != 300 or sidecar.get("failures") != 0):
                raise ValueError("Sampler did not record a complete 300-clip run")
            record["completed"].append(name)
            save()
        record["status"] = "incomplete" if record.get('failed') else "complete"
    except BaseException as exc:
        record.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                      error=dict(configuration=name, type=type(exc).__name__,
                                 returncode=getattr(exc, "returncode", None)))
        raise
    finally:
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("1", "1.5"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument('--model-revision', help='Pin the already cached model checkpoint')
    parser.add_argument('--decoded-cache-dir',type=Path)
    parser.add_argument('--previous-dir',type=Path,help='Reuse only verified complete runs from this prior attempt')
    parser.add_argument('--max-generation-length',type=int,default=256)
    parser.add_argument('--continue-on-error',action='store_true',help='Attempt every clip/configuration while preserving failures')
    args = parser.parse_args()
    check_execution_host()
    if __package__ in (None, ""):
        sys.path.insert(0, str(ROOT))
    from scripts.audit_splits import audit
    audit()
    result = run_sweep(args.model, args.output_dir, ROOT / "configs/splits/dev.csv",
                       ROOT / "configs/dataset_revision.txt", model_revision=args.model_revision,
                       decoded_cache_dir=args.decoded_cache_dir,previous_dir=args.previous_dir,
                       max_generation_length=args.max_generation_length,continue_on_error=args.continue_on_error)
    print(json.dumps(result, indent=2))
    return int(result['status']!='complete')


if __name__ == "__main__":
    sys.exit(main())
