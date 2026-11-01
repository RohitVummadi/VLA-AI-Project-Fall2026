"""Validate actual Slurm evidence and build a browsable Student A handoff."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sampling.audit import audit
from sampling.benchmark import load_observations, comparable_settings
from sampling.common import summarize


EXPECTED_SETTINGS = dict(model='1.5', attention='sdpa', temperature=0.6, top_p=0.98,
                         seed=42, t0_us=5100000, max_generation_length=256,
                         warmup=1, cuda_graph=False)


def read_json(path):
    return json.loads(path.read_text())


def validate(run, accounting, job, expected_ids):
    """Recompute summaries from complete raw observations, never trust success flags alone."""
    errors, summaries = [], []
    groups, sample_run = {}, {}
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    def check(label, function):
        try:
            return function()
        except (ValueError, KeyError, OSError, TypeError, IndexError, StopIteration) as exc:
            errors.append(f'{label}: {exc}')
    check('Slurm', lambda: require(
        any(line.split('|')[0] == job and line.split('|')[1] == 'COMPLETED'
            and line.split('|')[2] == '0:0' for line in accounting.splitlines()
            if len(line.split('|')) >= 3), 'job must be COMPLETED with ExitCode 0:0'))
    check('job exit', lambda: require((run/'job-exit.txt').read_text().strip() == 'exit_code=0', 'nonzero job exit'))
    def stock():
        text=(run/'stock-inference.log').read_text()
        match=re.search(r'minADE:\s*([\d.eE+-]+)', text)
        require(match is not None and math.isfinite(float(match[1])) and float(match[1]) >= 0, 'stock minADE missing or nonfinite')
        require('Traceback (most recent call last)' not in text, 'stock traceback present')
        require((run/'test_inference_sdpa.provenance.json').exists(), 'stock source provenance missing')
    check('official stock', stock)
    def environment():
        require(read_json(run/'environment.json')['status']=='verified', 'environment check failed')
        require(bool((run/'upstream-commit.txt').read_text().strip()), 'upstream commit missing')
        require('H100' in (run/'nvidia-smi.txt').read_text(), 'expected H100 GPU evidence missing')
        text=(run/'cpu-tests.log').read_text()
        require(re.search(r'Ran \d+ tests', text) is not None and text.rstrip().endswith('OK'), 'CPU suite did not pass without skips')
    check('environment/tests', environment)
    def samples():
        nonlocal groups, sample_run
        path=run/'model1.5_10clips.jsonl'
        sample_run, _=load_observations(path,16)
        require(sample_run['clip_ids']==expected_ids, 'sample list differs from fixed dev IDs')
        groups=audit(path,16,10,expected_ids)
        require(all(r['model']=='nvidia/Alpamayo-1.5-10B' for r in groups.values()), 'unexpected model')
        require(all(r['log_prob'] is None for r in groups.values()), 'unexpected unsupported log probabilities')
        require(all(r['reasoning_text'].strip() for r in groups.values()), 'empty reasoning text')
    check('K16 samples', samples)
    reference=None
    for k in [1,4,8,16]:
        def benchmark(k=k):
            nonlocal reference
            observations=[]
            for repeat in range(3):
                record, rows=load_observations(run/f'benchmark_off/k{k}_r{repeat}.jsonl',k)
                require(record['clip_ids']==expected_ids, 'benchmark clip list differs')
                require(all(record['settings'].get(key)==value for key,value in EXPECTED_SETTINGS.items()), 'benchmark settings differ from declared protocol')
                require(not record['settings']['cuda_graph'], 'required baseline must have graph disabled')
                settings=comparable_settings(record)
                if reference is None: reference=settings
                require(settings==reference, 'benchmark provenance/settings changed')
                observations.extend(rows)
            result=dict(k=k,repeats=3,clips_per_repeat=10,**summarize(observations))
            recorded=next(r for r in read_json(run/'benchmark_off/summary.json') if r['k']==k)
            require(result==recorded,'summary differs from recomputed raw measurements')
            return result
        result=check(f'K={k} benchmark',benchmark)
        if result: summaries.append(result)
    if groups and reference:
        check('sample/benchmark provenance',lambda: require(
            comparable_settings(sample_run)==reference,'sample settings or provenance differ from benchmark'))
    return errors, summaries, groups, sample_run


ANSWERS='''## Assignment questions (a)–(e)

**(a)** Each K draw has its own autoregressively sampled reasoning paired with a trajectory. Independent draws can repeat identical text. Actual per-clip unique reasoning counts are reported below when available.

**(b)** Fixed reasoning with multiple independently sampled action trajectories is not exposed by the high-level API. It would need lower-level reasoning-cache and diffusion-noise handling with numerical tests. This implementation uses one trajectory set; it does not claim two-level K×J sampling.

**(c)** The public rollout wrapper does not return token log-probabilities. Every delivered sample records `log_prob: null`. Internal generation logits are not treated as an exposed likelihood API.

**(d)** Temperature, top-p, top-k and RNG seeds are supported upstream. This CLI exposes temperature/top-p and seeds Python, NumPy, Torch and CUDA using stable per-clip seeds. GPU seed replay is not established by setting seeds alone; replay tests are a separate experiment.

**(e)** The official Alpamayo 1.5 model card describes the release as RL post-trained, not supervised-only. This is a documentation finding, not a training experiment.

Sources: [pinned wrapper](https://github.com/NVlabs/alpamayo1.5/blob/36aeb4c5938cbc2eb2aed33b22434773da4ab639/src/alpamayo1_5/models/alpamayo1_5.py), [official model card](https://huggingface.co/nvidia/Alpamayo-1.5-10B), and [source notes](../../../docs/student-a/research.md).
'''


def finalize(download, output, job):
    output.mkdir(parents=True,exist_ok=False)
    run=download/'run'
    for path in download.rglob('*'):
        if path.is_symlink():
            raise ValueError('Symlink in downloaded evidence')
    shutil.copytree(download,output/'evidence')
    run=output/'evidence/run'
    ids=(ROOT/'configs/ten_clips.txt').read_text().splitlines()
    if len(ids)!=10 or len(set(ids))!=10:
        raise ValueError('Expected fixed ten-clip configuration')
    accounting_path=download/'slurm-accounting.txt'
    accounting=accounting_path.read_text() if accounting_path.exists() else ''
    errors,summaries,groups,record=validate(run,accounting,job,ids)
    if groups:
        from sampling.plot_examples import main as plot
        try:
            selection=output/'example_samples.jsonl'
            selection.write_text(''.join(json.dumps(groups[(clip,0)])+'\n' for clip in ids[:3]))
            plot([str(selection),'--output-dir',str(output/'examples'),'--count','3'])
        except Exception as exc:
            errors.append('figure generation: '+str(exc))
    status='READY' if not errors else 'BLOCKED'
    (output/'status.json').write_text(json.dumps(dict(status=status,scope='Student A Alpamayo 1.5 pipeline',job_id=job,blockers=errors,other_team_sections_complete=False,optional_graph_required=False),indent=2)+'\n')
    report=[f'# Student A — Model and Inference', '',f'Owner: Zach Fogle. Slurm job: {job}. **Student A 1.5 evidence status: {status}.**','',
        'This handoff covers the requested Alpamayo 1.5 stock run, ten-clip sampling, baseline K sweep and figures. It is not the combined team submission. The separate Alpamayo 1 comparison, GPU seed replay and optional graph experiments are not implied complete.','',
        '## Method','',
        'Ten fixed real dev clips, K=1/4/8/16, three fresh-process repeats per K, one first-clip warmup per process; bfloat16, SDPA, temperature 0.6, top-p 0.98, base seed 42, t0=5.1 s, maximum generation length 256, one trajectory set. Metrics time the CUDA-synchronized whole-K inference call. Preparation, warmup and model load are separate. Peak allocated/reserved bytes include resident model memory. Ground-truth future trajectories are excluded from sampler inputs; the stock example uses ground truth only for evaluation.','',
        '## Verification and blockers','']
    report += ['- '+e for e in errors] if errors else ['Raw samples, sidecars, all 120 benchmark clip observations, summaries, stock output, H100 environment, CPU tests and Slurm completion passed the submission checks.']
    report += ['', '## Measured baseline', '', '| K | Repeats × clips | Mean inference s/clip | Peak allocated GiB | Peak reserved GiB |', '|---:|---:|---:|---:|---:|']
    for row in summaries:
        report.append(f"| {row['k']} | 3 × 10 | {row['mean_inference_s_per_clip']:.6f} | {row['max_peak_allocated_bytes']/2**30:.3f} | {row['max_peak_reserved_bytes']/2**30:.3f} |")
    if not summaries: report.append('| — | — | Unavailable | Unavailable | Unavailable |')
    k16=next((r for r in summaries if r['k']==16),None)
    if k16:
        seconds=k16['mean_inference_s_per_clip']
        report += ['',f'1,300-clip inference estimate: **{1300*seconds/3600:.6f} GPU-hours** = 1300 × {seconds:.6f} / 3600. The K=16 duration already includes all sixteen samples; no extra ×16 is applied.']
    else: report+=['','1,300-clip estimate unavailable: no validated K=16 measurements.']
    report += ['','This projection excludes startup, data preparation, warmup, serialization, plotting, retries and scheduling. It assumes these ten dev clips are representative. Actual allocation duration and resources are in [Slurm accounting](evidence/slurm-accounting.txt).','',ANSWERS,'', '## Actual reasoning and trajectory examples','']
    if groups:
        report += [f'Validated sample pairs: {len(groups)}. Unique reasoning texts by clip:', '']
        for clip in ids:
            report.append(f'- `{clip}`: {len({r["reasoning_text"] for (c,_),r in groups.items() if c==clip})}/16 unique texts')
        for i,clip in enumerate(ids[:3],1):
            row=groups[(clip,0)]
            report += ['',f'### Example {i}: {clip}', '', f'Sample 0; seed {row["seed"]}. Trajectory: 64 xyz waypoints in ego-frame meters, 0.1–6.4 s.','',
                '> '+row['reasoning_text'].replace('\n','\n> '),'',f'![Paired trajectory](examples/example_{i}.png)']
    else: report+=['Real examples unavailable; no synthetic figures are substituted.']
    report += ['','## Reproducibility','',f'Runtime provenance: [run sidecar](evidence/run/model1.5_10clips.run.json). Official source commit: `{(run/"upstream-commit.txt").read_text().strip() if (run/"upstream-commit.txt").exists() else "unavailable"}`. GPU and environment evidence: [GPU](evidence/run/nvidia-smi.txt), [environment](evidence/run/environment.json). Source/measurement files and SHA256 are in MANIFEST.json.','',
        'The producing sampler fingerprints are in run sidecars. The finalization code commit is recorded separately in finalizer-source.json. Installing updated branch source does not change the source that produced a previously submitted Slurm job.','',
        '## Team handoff','',
        'Student C: use model1.5_10clips.jsonl for at least 50 reasoning texts when READY. Student D: use paired 64×3 ego-frame trajectories. Coordinator: integrate this section and figures into Project5_Week3_Report.pdf with the other students’ work. Existing main.pdf is retained unchanged and is not relabeled as this report.']
    (output/'REPORT.md').write_text('\n'.join(report)+'\n')
    (output/'benchmark.json').write_text(json.dumps(summaries,indent=2)+'\n')
    import csv,subprocess
    with (output/'benchmark.csv').open('w',newline='') as f:
        fields=list(summaries[0]) if summaries else ['k','mean_inference_s_per_clip']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summaries)
    head=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True).stdout.strip()
    (output/'finalizer-source.json').write_text(json.dumps(dict(commit=head,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    inventory={str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'MANIFEST.json').write_text(json.dumps(inventory,indent=2)+'\n')
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--job',required=True)
    a=p.parse_args()
    status=finalize(a.download,a.output,a.job)
    print(status, a.output/'REPORT.md')
    # BLOCKED is a valid evidence package, explicitly not a successful submission.

if __name__=='__main__': main()
