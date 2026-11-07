"""Evaluate only complete Week 4 runs; preserve missing/failed configurations.

CPU-only follow-up after sampling and corrected obstacle alignment. Human
scores remain absent until independent reviews have actually been supplied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from scripts.run_week4_sweep import configurations


def complete(path, k, clips):
    from sampling.benchmark import load_observations
    load_observations(path,k)
    from selection.cors import read_samples
    if len(read_samples(path))!=clips:raise ValueError('Wrong clip count')


def analyze(run_dir, ground_truth, output):
    run_dir,ground_truth,output=map(Path,(run_dir,ground_truth,output))
    output.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',completed=[],diversity_completed=[],run_records={},unavailable=[],errors=[],
                run_directory=str(run_dir),ground_truth=str(ground_truth))
    from sampling.sample import source_digest
    status['analysis_source_sha256']={name:source_digest(Path(name)) for name in ('eval','selection','parsing')}
    status['analysis_source_sha256'].update({name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in ('scripts/evaluate_week4.py','scripts/build_annotation_batch.py')})
    freeze=json.loads(Path('configs/parser_v3_candidate.json').read_text())
    if hashlib.sha256(Path('parsing/intent.py').read_bytes()).hexdigest()!=freeze['parser_sha256']:
        raise ValueError('Parser changed after candidate freeze')
    def save():(output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def run(name,module,*args):
        with (output/(name+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-m',module,*map(str,args)],stdout=log,
                           stderr=subprocess.STDOUT,check=True)
    for path in sorted(run_dir.glob('**/*.run.json')):
        record=json.loads(path.read_text())
        status['run_records'][str(path.relative_to(run_dir))]={key:record.get(key) for key in
            ('status','requested_clips','successful_clips','failures','model_revision_resolved','dataset_revision',
             'sampling_python_source_sha256','upstream_python_source_sha256','gpu','slurm_job_id')}
        status['run_records'][str(path.relative_to(run_dir))]['record_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    save()
    try:
        run('gt_collision_sanity','scripts.check_gt_collisions','--ground-truth',ground_truth,
            '--output',output/'gt_collision_sanity.json')
    except Exception as error:
        status['errors'].append(dict(configuration='gt_collision_sanity',error_type=type(error).__name__))
        save()
    for model,prefix in [('1.5','model15'),('1','model1')]:
        baseline=run_dir/prefix/'k1_t06.jsonl'
        for name,k,temperature in configurations(model):
            if k==1:continue
            label=prefix+'_'+name;samples=run_dir/prefix/(name+'.jsonl')
            try:
                complete(samples,k,300)
            except Exception as error:
                status['unavailable'].append(dict(configuration=label,error_type=type(error).__name__))
                save();continue
            try:
                run('diversity_'+label,'sampling.diversity',samples,'--parser',freeze['parser'],
                    '--output',output/('diversity_'+label+'.json'))
                status['diversity_completed'].append(label)
                try:complete(baseline,1,300)
                except Exception as error:
                    status['unavailable'].append(dict(configuration=label,stage='default_baseline',error_type=type(error).__name__))
                    save();continue
                headroom=output/('headroom_'+label+'.json')
                run('headroom_'+label,'eval.headroom','--samples',samples,'--default',baseline,
                    '--ground-truth',ground_truth,'--output',headroom)
                proposal=json.loads(headroom.read_text())['failure_threshold']
                threshold=(2. if .15<=proposal['starting_failure_rate']<=.30 else
                           proposal['proposed_dev_only_threshold_m'])
                run('selection_'+label,'eval.selection_results','--samples',samples,'--default',baseline,
                    '--ground-truth',ground_truth,'--parser',freeze['parser'],
                    '--parser-sha256',freeze['parser_sha256'],'--failure-threshold',threshold,
                    '--output',output/('selection_'+label+'.json'))
                status['completed'].append(label)
            except Exception as error:
                status['errors'].append(dict(configuration=label,error_type=type(error).__name__))
            save()
    for condition in ('gaussian_noise','darkening','fog'):
        try:
            complete(run_dir/'clean.jsonl',8,20);complete(run_dir/(condition+'.jsonl'),8,20)
            run(condition,'eval.week4_perturbation','--clean',run_dir/'clean.jsonl',
                '--corrupt',run_dir/(condition+'.jsonl'),'--condition',condition,
                '--parser',freeze['parser'],'--output',output/(condition+'_summary.json'))
            status['completed'].append(condition)
        except Exception as error:
            status['unavailable'].append(dict(configuration=condition,error_type=type(error).__name__))
        save()
    labels=['model15_k16_t06','model15_k16_t08','model15_k16_t10']
    pairs=[(json.loads((output/('headroom_'+label+'.json')).read_text()),
            json.loads((output/('diversity_'+label+'.json')).read_text()))
           for label in labels if label in status['completed']]
    from eval.go_nogo import summarize
    (output/'go_nogo.json').write_text(json.dumps(summarize(pairs),indent=2)+'\n')
    try:
        run('annotation_batch','scripts.build_annotation_batch','--inputs',
            run_dir/'model15/k16_t08.jsonl',run_dir/'model1/k16_t08.jsonl',
            '--output-dir',output/'annotation')
        status['completed'].append('traceable_annotation_batch')
    except Exception as error:
        status['unavailable'].append(dict(configuration='annotation_batch',error_type=type(error).__name__))
    status['status']='complete' if not status['unavailable'] and not status['errors'] else 'incomplete'
    status['validation']='Provisional parser/extractor; independent human review required'
    save()
    return status


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--ground-truth',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();analyze(args.run_dir,args.ground_truth,args.output_dir)
