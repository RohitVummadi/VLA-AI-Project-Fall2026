from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from eval.headroom import read_manifest
from eval.selection_results import evaluate_selections
from scripts import week6_test as week6
from test_headroom import fixture


def test_test_manifest_preserves_dev_size_check():
    assert len(read_manifest(week6.TEST, 1000)) == 1000
    with pytest.raises(ValueError, match='exactly 300'):
        read_manifest(week6.TEST, 300)


def test_frozen_evaluation_scores_two_selectors_at_the_fixed_threshold():
    samples, defaults, truth, manifest = fixture()
    for row in truth:
        row['current_speed'] = 0

    def parser(_):
        return dict(long='UNSPECIFIED', lat='KEEP')

    result = evaluate_selections(samples, defaults, truth, manifest, parser, 2.95,
                                 week5=True, frozen_test=True)
    assert set(result['selection_metrics']) == {'V0', 'V2'}
    assert result['headroom']['failure_threshold']['frozen_threshold_m'] == 2.95
    assert 'proposed_dev_only_threshold_m' not in result['headroom']['failure_threshold']
    assert result['confidence'] is None


def test_test_confidence_applies_frozen_coefficients_and_rejects_overlap():
    def row(identity, spread, error):
        return dict(clip_id=identity, metrics={v: {'ade_6.4s': error} for v in week6.VARIANTS},
                    confidence_signals=dict(cors_q=0.5, trajectory_spread=spread,
                                            mean_agreement=0.1, selected_distance={'V0': 0.3, 'V2': 0.3}))

    rows = [row('ok', 0.1, 2.95), row('failure', 0.5, 2.96)]
    fit = dict(train_clip_ids=['dev'], coefficients={
        v: dict(mean=[0, 0], scale=[1, 1], weights=[0, 1, 0]) for v in week6.VARIANTS})
    with patch('eval.week5_confidence.fit_combined', side_effect=AssertionError('Test data reached fit')):
        result = week6.test_confidence(rows, fit, 2.95)
    assert result['V0']['failures'] == 1
    assert result['V2']['signals']['combined_logistic']['auroc'] == 1
    fit['train_clip_ids'] = ['ok']
    with pytest.raises(ValueError, match='disjoint'):
        week6.test_confidence(rows, fit, 2.95)


def test_secondary_reuses_the_matching_single_draw():
    primary = dict(model='1.5', checkpoint='checkpoint', revision='commit', k=16,
                   temperature=0.6, default_temperature=0.6, default_run='k1')
    secondary = dict(primary, temperature=0.8)
    tasks = week6.sampling_tasks({'configurations': {'primary': primary, 'secondary': secondary}})
    assert list(tasks) == ['k1', 'primary', 'secondary']
    assert tasks['k1']['k'] == 1 and tasks['k1']['temperature'] == 0.6


def test_sampler_writes_clip_inputs_and_passes_the_fixed_options():
    settings = dict(dataset_revision='data', inference={
        'top_p': 0.98, 'base_seed': 42, 't0_us': 5100000,
        'attention': 'sdpa', 'max_generation_length': 256,
    })
    run = dict(model='1.5', revision='model', k=16, temperature=0.8)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        freeze = root / 'final.yaml'
        freeze.write_text('{}')
        with patch.object(week6, 'FINAL', freeze), \
             patch.object(week6, 'test_manifest', return_value=[{'clip_id': 'clip'}]), \
             patch.object(week6.subprocess, 'run') as start:
            week6.sample(settings, run, root / 'run', root / 'cache')
        command, = start.call_args.args
        assert command[:3] == [sys.executable, '-m', 'sampling.sample']
        assert '--week5-redraw' in command
        assert command[command.index('--temperature') + 1] == '0.8'
        assert (root / 'run' / 'clip_ids.txt').read_text() == 'clip\n'
