import unittest
from unittest.mock import Mock
import numpy as np
from sampling.k8_recovery import recover_k8
from sampling.common import encode_row
from sampling.sample import main
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import test_adapter


def batch(k, empty=(), value=0, text='valid'):
    cot = np.full((1, 1, k), text)
    for i in empty:
        cot[0, 0, i] = ' '
    return (np.full((1, 1, k, 64, 3), float(value)),
            np.full((1, 1, k, 64, 3, 3), float(value)), {'cot': cot})


class RecoveryTests(unittest.TestCase):
    def test_replaces_only_invalid_pair_without_string_truncation(self):
        original = batch(8, empty=(0, 5))
        infer = Mock(side_effect=[batch(1, value=11, text='long recovered reasoning'),
                                  batch(1, value=22, text='another recovered reasoning')])
        events = []
        (xyz, rot, extra), calls = recover_k8(original, 8, infer, events.append, 'clip', 42)
        self.assertEqual(calls, 2)
        self.assertEqual([e['sample_id'] for e in events], [0, 5])
        for slot, value in ((0, 11), (5, 22)):
            self.assertTrue((xyz[0, 0, slot] == value).all())
            self.assertTrue((rot[0, 0, slot] == value).all())
        self.assertEqual(extra['cot'][0, 0, 0], 'long recovered reasoning')
        for slot in (1, 2, 3, 4, 6, 7):
            self.assertTrue((xyz[0, 0, slot] == original[0][0, 0, slot]).all())
            self.assertTrue((rot[0, 0, slot] == original[1][0, 0, slot]).all())
            self.assertEqual(extra['cot'][0, 0, slot], 'valid')
        self.assertEqual(original[2]['cot'][0, 0, 0], ' ')

    def test_second_retry_recovers(self):
        infer = Mock(side_effect=[batch(1, empty=(0,)), batch(1, value=7)])
        events = []
        result, calls = recover_k8(batch(8, empty=(3,)), 8, infer, events.append, 'clip', 42)
        self.assertEqual(calls, 2)
        self.assertEqual([e['attempt'] for e in events], [0, 1])
        self.assertTrue((result[0][0, 0, 3] == 7).all())

    def test_exhaustion_is_bounded_and_fully_recorded(self):
        infer = Mock(return_value=batch(1, empty=(0,)))
        events = []
        with self.assertRaisesRegex(ValueError, 'exhausted two retries'):
            recover_k8(batch(8, empty=(0,)), 8, infer, events.append, 'clip', 42)
        self.assertEqual(infer.call_count, 2)
        self.assertEqual([e['attempt'] for e in events], [0, 1, 2])

    def test_other_k_values_are_untouched_even_with_empty_reasoning(self):
        for k in (1, 4, 16):
            with self.subTest(k=k):
                original = batch(k, empty=(0,))
                infer, record = Mock(), Mock()
                result, calls = recover_k8(original, k, infer, record, 'clip', 42)
                self.assertIs(result, original)
                self.assertEqual(calls, 0)
                infer.assert_not_called()
                record.assert_not_called()

    def test_valid_k8_batch_is_untouched(self):
        original = batch(8)
        infer, record = Mock(), Mock()
        result, calls = recover_k8(original, 8, infer, record, 'clip', 42)
        self.assertIs(result, original)
        self.assertEqual(calls, 0)
        infer.assert_not_called()
        record.assert_not_called()

    def test_unexpected_retry_shape_still_raises(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected generation shape'):
            recover_k8(batch(8, empty=(0,)), 8, lambda: batch(2), lambda e: None, 'clip', 42)

    def test_schema_still_rejects_empty_reasoning(self):
        row = dict(clip_id='clip', sample_id=0, model='model', temperature=.6,
                   seed=42, reasoning_text='', trajectory=[[0., 0., 0.]] * 64,
                   log_prob=None, runtime_s=1., perturbation=None)
        with self.assertRaisesRegex(ValueError, 'Reasoning text must be nonempty'):
            encode_row(row)

    def test_runner_integration_and_sidecar(self):
        fixture = test_adapter.AdapterTests()
        runner = fixture.make_runner()
        runner.a.k = 8
        infer = Mock(side_effect=[batch(8, empty=(0,)),
                                  batch(1, text='recovered complete reasoning')])
        runner.model.sample_trajectories_from_data_with_vlm_rollout = infer
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'samples.jsonl'
            with patch('sampling.sample.Runner', return_value=runner):
                code = main(['--clip-ids', 'fixture', '--k', '8', '--output', str(output)])
            self.assertEqual(code, 0)
            rows = [json.loads(s) for s in output.read_text().splitlines()]
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows[0]['reasoning_text'], 'recovered complete reasoning')
            self.assertEqual([c.kwargs['num_traj_samples'] for c in infer.call_args_list], [8, 1])
            self.assertEqual(len(output.with_suffix('.malformed.jsonl').read_text().splitlines()), 1)
            self.assertEqual(output.with_suffix('.errors.jsonl').read_text(), '')
            self.assertEqual(json.loads(output.with_suffix('.run.json').read_text())['status'], 'complete')
            measure = json.loads(output.with_suffix('.metrics.jsonl').read_text())
            self.assertEqual(measure['k8_retry_calls'], 1)
            self.assertEqual(rows[0]['runtime_s'], measure['inference_s'])
            from sampling.benchmark import load_observations
            load_observations(output, 8)

    def test_exhausted_clip_persists_events_and_fails_honestly(self):
        fixture = test_adapter.AdapterTests()
        runner = fixture.make_runner()
        runner.a.k = 8
        runner.model.sample_trajectories_from_data_with_vlm_rollout = Mock(
            side_effect=[batch(8, empty=(0,)), batch(1, empty=(0,)), batch(1, empty=(0,))])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'samples.jsonl'
            with patch('sampling.sample.Runner', return_value=runner):
                code = main(['--clip-ids', 'fixture', '--k', '8', '--output', str(output)])
            self.assertEqual(code, 1)
            self.assertEqual(output.read_text(), '')
            self.assertEqual(len(output.with_suffix('.malformed.jsonl').read_text().splitlines()), 3)
            self.assertEqual(json.loads(output.with_suffix('.run.json').read_text())['status'], 'failed')

    def test_runner_other_k_still_fails_empty_reasoning_without_retry(self):
        for k in (1, 4, 16):
            fixture = test_adapter.AdapterTests()
            runner = fixture.make_runner()
            runner.a.k = k
            infer = Mock(return_value=batch(k, empty=(0,)))
            runner.model.sample_trajectories_from_data_with_vlm_rollout = infer
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'samples.jsonl'
                with patch('sampling.sample.Runner', return_value=runner):
                    code = main(['--clip-ids', 'fixture', '--k', str(k), '--output', str(output)])
                self.assertEqual(code, 1)
                self.assertEqual(infer.call_count, 1)
                self.assertFalse(output.with_suffix('.malformed.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
