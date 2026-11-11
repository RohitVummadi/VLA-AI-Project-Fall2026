"""Refresh saved confidence curves under the accepted frozen failure rule, CPU only."""
import hashlib
import json
from pathlib import Path
import shutil
from eval.confidence import load_failure_threshold, risk_coverage


def refresh(inputs=Path('submission/week4/report-inputs')):
    threshold = load_failure_threshold()
    baseline = json.loads((inputs/'model1_k1_baseline_summary.json').read_text())
    errors = {r['clip_id']: r['metrics']['ade_6.4s'] for r in baseline['per_clip']}
    if len(errors) != 300:
        raise ValueError('Expected 300 distinct saved baseline clips')
    for path in inputs.glob('selection_model1_*.json'):
        result = json.loads(path.read_text())
        rows = result['per_clip']
        if len(rows) != 300 or {r['clip_id'] for r in rows} != set(errors):
            raise ValueError('Selection and baseline clip IDs must match exactly')
        extractor = result.get('source_sha256', {}).get('extractor', 'unknown')[:8]
        previous = inputs.parent/'archive'/('before_confidence_'+extractor+'_'+path.name)
        if not previous.exists():
            shutil.copy2(path, previous)
        result['confidence'] = risk_coverage(
            [r['selections']['V2']['q'] for r in rows],
            [r['metrics']['V2']['ade_6.4s'] for r in rows],
            [errors[r['clip_id']] for r in rows], threshold)
        result['confidence_refresh'] = dict(
            threshold_source='configs/failure_threshold.json',
            threshold_sha256=hashlib.sha256(Path('configs/failure_threshold.json').read_bytes()).hexdigest(),
            source_selection_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
            method='Reused saved per-clip errors and confidence; no trajectories or selector choices changed')
        path.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    refresh()
