"""Regression for the official R1 wrapper consuming tokenized_data.input_ids."""
import unittest
from unittest.mock import patch
import test_adapter
from sampling.common import encode_row


class R1InputTests(unittest.TestCase):
    def test_r1_warmup_does_not_consume_measured_call_input(self):
        fixture = test_adapter.AdapterTests()
        runner = fixture.make_runner(model='1')
        original = runner.model.sample_trajectories_from_data_with_vlm_rollout
        seen = []
        def mutating(**kwargs):
            data = kwargs['data']
            seen.append(data['tokenized_data'])
            self.assertEqual(data['tokenized_data'].pop('input_ids'), 'fixture tokens')
            return original(**kwargs)
        with patch.object(runner.model, 'sample_trajectories_from_data_with_vlm_rollout', side_effect=mutating):
            rows, metric = runner.run_clip('fixture', 123, warmup=2)
        self.assertEqual(len(seen), 3)
        self.assertEqual(len({id(x) for x in seen}), 3)
        self.assertEqual(metric['warmup_calls'], 2)
        for row in rows:
            encode_row(row)

    def test_15_input_dictionary_identity_unchanged(self):
        fixture = test_adapter.AdapterTests()
        runner = fixture.make_runner(model='1.5')
        original = runner.model.sample_trajectories_from_data_with_vlm_rollout
        seen = []
        def record(**kwargs):
            seen.append(kwargs['data'])
            return original(**kwargs)
        with patch.object(runner.model, 'sample_trajectories_from_data_with_vlm_rollout', side_effect=record):
            runner.run_clip('fixture', 123, warmup=1)
        self.assertIs(seen[0], seen[1])


if __name__ == '__main__':
    unittest.main()
