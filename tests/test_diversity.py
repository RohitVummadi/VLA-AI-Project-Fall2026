import unittest

from sampling.diversity import summarize


def row(i, x, text, clip='a'):
    return dict(clip_id=clip, sample_id=i, model='test', temperature=.8, seed=42,
                reasoning_text=text, trajectory=[[x, 0, 100 * i]] * 64,
                log_prob=None, runtime_s=1, perturbation=None)


class DiversityTests(unittest.TestCase):
    def test_pairwise_planar_spread_counts_and_distribution(self):
        rows = [row(0, 0, 'one'), row(1, 3, 'two'),
                row(0, 1, 'one', 'b'), row(1, 1, 'one', 'b')]
        result = summarize(rows, lambda text: {'long': 'STOP', 'lat': 'UNSPECIFIED'})
        self.assertEqual(result['clips'], 2)
        self.assertEqual(result['statistics']['distinct_reasoning_strings']['mean'], 1.5)
        self.assertEqual(result['statistics']['distinct_parsed_intents']['median'], 1)
        self.assertEqual(result['statistics']['mean_pairwise_ade_m']['distribution'], [0, 3])

    def test_single_sample_has_zero_spread_and_no_unrequested_parser_stats(self):
        result = summarize([row(0, 0, 'one')])
        self.assertEqual(result['statistics']['mean_pairwise_ade_m']['mean'], 0)
        self.assertNotIn('distinct_parsed_intents', result['statistics'])


if __name__ == '__main__':
    unittest.main()
