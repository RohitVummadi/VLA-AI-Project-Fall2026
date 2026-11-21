import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.saved_week4_diagnostics import baseline_rates, diversity, perturbation_subset
from tests.test_diversity import row


class SavedDiagnosticsTests(unittest.TestCase):
    def test_baseline_uses_stop_text_denominator(self):
        rows = [row(0, 0, 'stop', 'a'), row(0, 0, 'stop', 'b')]
        rows[1]['trajectory'] = [[i * .2, 0, 0] for i in range(64)]
        result = baseline_rates(rows, {c: dict(current_speed=2) for c in ('a', 'b')},
                                lambda text: dict(long='STOP', lat='UNSPECIFIED'))
        self.assertEqual(result['valid_clips'], 2)
        self.assertEqual(result['stop_text_clips'], 2)
        self.assertEqual(result['non_stop_motion_clips'], 1)
        self.assertEqual(result['says_stop_but_moves_rate'], .5)
        self.assertEqual(result['mean_field_agreement'], .5)

    def test_no_stop_text_has_no_rate(self):
        result = baseline_rates([row(0, 0, 'keep')], {'a': dict(current_speed=0)},
                                lambda text: dict(long='UNSPECIFIED', lat='KEEP'))
        self.assertIsNone(result['says_stop_but_moves_rate'])

    def test_baseline_rejects_alignment_and_extra_samples(self):
        parser = lambda text: dict(long='STOP', lat='UNSPECIFIED')
        with self.assertRaisesRegex(ValueError, 'alignment'):
            baseline_rates([row(0, 0, 'stop')], {'a': dict(current_speed=0, frame='different')}, parser)
        with self.assertRaisesRegex(ValueError, 'complete K=1'):
            baseline_rates([row(0, 0, 'stop'), row(1, 0, 'stop')], {}, parser)

    def test_diversity_rejects_incomplete_k16(self):
        with self.assertRaisesRegex(ValueError, 'complete K=16'):
            diversity([row(i, 0, 'stop') for i in range(15)], lambda text: {})

    def test_diversity_counts_intents_per_clip(self):
        rows = [row(i, 0, 'stop' if i == 0 else 'keep', c) for c in ('a', 'b') for i in range(16)]
        result = diversity(rows, lambda text: dict(long='STOP' if text == 'stop' else 'MAINTAIN', lat='UNSPECIFIED'))
        self.assertEqual(result['clips_with_two_or_more_intents'], 2)
        self.assertEqual(result['fraction_clips_with_two_or_more_parsed_intents'], 1)

    def test_fog_excludes_whole_recovered_clip_and_keeps_ties_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            clean, fog = [Path(directory) / (name + '.jsonl') for name in ('clean', 'fog')]
            for path in (clean, fog):
                rows = [row(i, 0, 'stop' if i < 4 else 'keep lane', c)
                        for c in ('a', 'b') for i in range(8)]
                if path == fog:
                    for r in rows:
                        r['perturbation'] = dict(type='fog', severity=2, seed=7)
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            fog.with_suffix('.malformed.jsonl').write_text(json.dumps(dict(clip_id='b', sample_id=1)) + '\n')
            evidence = (dict(clip_ids=['a', 'b']), [dict(clip_id='a', k8_retry_calls=0), dict(clip_id='b', k8_retry_calls=1)])
            with patch('scripts.saved_week4_diagnostics.load_observations', return_value=evidence):
                result = perturbation_subset(clean, fog, ['a', 'b'], 'fog', 'parsing.intent:parse_intent')
            self.assertEqual(result['clips'], 1)
            self.assertEqual(result['excluded_clip_ids'], ['b'])
            self.assertEqual([r['clip_id'] for r in result['per_clip']], ['a'])
            self.assertEqual(result['majority_tied_clips'], 1)
            self.assertIsNone(result['majority_change_rate'])
            self.assertEqual(result['scope'], 'untouched_subset_NOT_full_20')


if __name__ == '__main__':
    unittest.main()
