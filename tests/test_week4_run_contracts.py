"""Regression checks for the pinned data and paired perturbation contracts."""
import json
from pathlib import Path
import tempfile
import unittest

from sampling.audit import audit
from sampling.sample import parser
from eval.week4_perturbation import compare


class Week4RunContracts(unittest.TestCase):
    def test_sampler_uses_team_revision_by_default(self):
        root = Path(__file__).resolve().parents[1]
        expected = (root / 'configs/dataset_revision.txt').read_text().strip()
        self.assertEqual(parser().parse_args(['--output', 'test.jsonl']).dataset_revision, expected)

    def test_clip_specific_perturbation_seeds_are_valid(self):
        rows = [dict(clip_id=clip, sample_id=i, model='fixture', temperature=.8,
                     seed=42, reasoning_text='keep lane', trajectory=[[0, 0, 0]] * 64,
                     log_prob=None, runtime_s=1,
                     perturbation=dict(type='fog', severity=2, seed=seed))
                for clip, seed in [('a', 100), ('b', 200)] for i in range(8)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fog.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            self.assertEqual(len(audit(path, 8, 2, ['a', 'b'])), 16)
            rows[1]['perturbation']['seed'] = 101
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'Inconsistent perturbation'):
                audit(path, 8, 2)

    def test_paired_comparison_rejects_changed_temperature(self):
        base = dict(clip_id='a', model='fixture', temperature=.8, seed=42,
                    reasoning_text='keep lane', trajectory=[[0, 0, 0]] * 64,
                    log_prob=None, runtime_s=1, perturbation=None)
        with tempfile.TemporaryDirectory() as directory:
            clean, corrupt = Path(directory) / 'clean.jsonl', Path(directory) / 'fog.jsonl'
            clean.write_text(''.join(json.dumps(dict(base, sample_id=i)) + '\n' for i in range(8)))
            corrupt.write_text(''.join(json.dumps(dict(base, sample_id=i, temperature=1.,
                perturbation=dict(type='fog', severity=2, seed=7))) + '\n' for i in range(8)))
            with self.assertRaisesRegex(ValueError, 'sampling settings'):
                compare(clean, corrupt, ['a'], condition='fog')
