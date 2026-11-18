import unittest

from selection.cors import group_samples, select_clip


def sample(i, x, text='a', clip='clip'):
    return dict(clip_id=clip, sample_id=i, model='test', temperature=0.8, seed=42,
                reasoning_text=text, trajectory=[[x, 0, i * 100]] * 64,
                log_prob=None, runtime_s=1, perturbation=None)


def parse(text):
    return {'long': text, 'lat': 'KEEP'}


class CorsTests(unittest.TestCase):
    def test_v0_planar_medoid_and_stable_tie(self):
        rows = [sample(0, 0), sample(1, 2), sample(2, 10)]
        self.assertEqual(select_clip(rows)['sample_id'], 1)
        self.assertEqual(select_clip(rows[:2])['sample_id'], 0)
        self.assertEqual(select_clip(rows[:1])['mean_ade_to_group_m'], 0)

    def test_v1_plurality_group_then_medoid(self):
        rows = [sample(0, 0, 'STOP'), sample(1, 2, 'STOP'), sample(2, 100, 'MAINTAIN')]
        result = select_clip(rows, 'V1', parse)
        self.assertEqual(result['sample_id'], 0)
        self.assertEqual(result['group_size'], 2)
        self.assertIsNone(result['q'])
        with self.assertRaisesRegex(ValueError, 'valid shared-schema'):
            select_clip(rows, 'V1', lambda text: {'long': 'BAD', 'lat': 'KEEP'})

    def test_v2_weights_can_overturn_text_plurality(self):
        rows = [sample(0, 0, 'STOP'), sample(1, 2, 'STOP'), sample(2, 100, 'MAINTAIN')]
        labels = {0: {'long': 'ACCELERATE', 'lat': 'TURN_LEFT'},
                  1: {'long': 'ACCELERATE', 'lat': 'TURN_LEFT'},
                  2: {'long': 'MAINTAIN', 'lat': 'KEEP'}}
        result = select_clip(rows, 'V2', parse, labels)
        self.assertEqual(result['sample_id'], 2)
        self.assertAlmostEqual(result['q'], 1/3)

    def test_v2_requires_complete_motion_labels(self):
        with self.assertRaisesRegex(ValueError, 'every sample'):
            select_clip([sample(0, 0, 'STOP')], 'V2', parse, {})
        with self.assertRaisesRegex(ValueError, 'integers'):
            select_clip([sample(0, 0, 'STOP')], 'V2', parse,
                        {False: {'long': 'STOP', 'lat': 'KEEP'}})

    def test_v3_weights_candidate_distances_and_v3b_squares_weights(self):
        rows = [sample(i, x, 'STOP') for i, x in enumerate((0, 2, 4, 8, 10))]
        labels = {0: {'long': 'STOP', 'lat': 'KEEP'},
                  1: {'long': 'STOP', 'lat': 'TURN_LEFT'},
                  2: {'long': 'STOP', 'lat': 'TURN_LEFT'},
                  3: {'long': 'STOP', 'lat': 'TURN_LEFT'},
                  4: {'long': 'MAINTAIN', 'lat': 'TURN_LEFT'}}
        self.assertEqual(select_clip(rows)['sample_id'], 2)
        self.assertEqual(select_clip(rows, 'V3', parse, labels)['sample_id'], 1)
        self.assertEqual(select_clip(rows, 'V3b', parse, labels)['sample_id'], 0)

    def test_v4_keeps_exact_cutoff_and_falls_back_below_three(self):
        rows = [sample(i, x, 'STOP') for i, x in enumerate((0, 2, 5, 10))]
        labels = {i: {'long': 'STOP', 'lat': 'KEEP'} for i in range(4)}
        labels[1] = {'long': 'MAINTAIN', 'lat': 'TURN_LEFT'}
        labels[2]['lat'] = 'TURN_LEFT'
        selected = select_clip(rows, 'V4', parse, labels)
        self.assertEqual((selected['sample_id'], selected['group_size']), (2, 3))
        labels[2]['long'] = 'MAINTAIN'
        selected = select_clip(rows, 'V4', parse, labels)
        self.assertEqual((selected['sample_id'], selected['group_size']), (1, 4))

    def test_v5_groups_by_motion_and_scores_by_total_agreement(self):
        rows = [sample(0, 0, 'STOP'), sample(1, 2, 'STOP'), sample(2, 100, 'MAINTAIN')]
        labels = {0: {'long': 'STOP', 'lat': 'KEEP'},
                  1: {'long': 'MAINTAIN', 'lat': 'KEEP'},
                  2: {'long': 'MAINTAIN', 'lat': 'KEEP'}}
        self.assertEqual(select_clip(rows, 'V2', parse, labels)['sample_id'], 0)
        selected = select_clip(rows, 'V5', parse, labels)
        self.assertEqual((selected['sample_id'], selected['group_size']), (1, 2))
        self.assertEqual(selected['selected_intent'], ['MAINTAIN', 'KEEP'])
        self.assertAlmostEqual(selected['q'], 0.5)

    def test_duplicate_gap_nonfinite_and_mixed_settings_rejected(self):
        bad_sets = [[sample(0, 0), sample(0, 1)], [sample(1, 0)],
                    [sample(0, float('nan'))],
                    [sample(0, 0), dict(sample(1, 1), temperature=1.0)]]
        for rows in bad_sets:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                group_samples(rows)

    def test_clip_specific_perturbation_seed_is_allowed(self):
        a, b = sample(0, 0, clip='a'), sample(0, 0, clip='b')
        a['perturbation'] = dict(type='fog', severity=2, seed=1)
        b['perturbation'] = dict(type='fog', severity=2, seed=2)
        self.assertEqual(len(group_samples([a, b])), 2)
        b['clip_id'], b['sample_id'] = 'a', 1
        with self.assertRaisesRegex(ValueError, 'mixed perturbation'):
            group_samples([a, b])


if __name__ == '__main__':
    unittest.main()
