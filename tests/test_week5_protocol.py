import unittest

import numpy as np

from eval.week5_confidence import compare, summarize
from eval.week5_perturbation import compare as compare_perturbations
from parsing.intent_v4 import parse_intent
from sampling.redraw import redraw
from selection.agreement import agreement_score
from selection.traj_intent_week5 import extract_traj_intent
from test_headroom import fixture


def generation(*texts):
    k = len(texts)
    return np.zeros((1, 1, k, 64, 3)), np.zeros((1, 1, k, 64, 3, 3)), {
        'cot': np.array([[texts]])
    }


class Week5ProtocolTests(unittest.TestCase):
    def test_v4_indirect_slowing_preserves_explicit_stops(self):
        self.assertEqual(parse_intent('Prepare to stop at the crossing')['long'], 'DECELERATE')
        self.assertEqual(parse_intent('Stop at the red light')['long'], 'STOP')
        self.assertEqual(parse_intent('Keep distance because the lead vehicle is slowing')['long'], 'DECELERATE')
        self.assertNotEqual(parse_intent('Do not ease off yet')['long'], 'DECELERATE')

    def test_redraw_preserves_slots_and_logs_successes_and_exhaustion(self):
        calls = iter((generation(''), generation('new'), generation(''), generation('')))
        events = []
        valid, malformed, retries = redraw(
            generation('original', '', ''), 3, lambda _: next(calls), events.append, 'clip', 42)
        self.assertEqual([(row[0], row[1], row[-1]) for row in valid],
                         [(0, 'original', 42), (1, 'new', 2042)])
        self.assertEqual((malformed, retries), (2, 4))
        self.assertEqual([e['seed'] for e in events], [42, 1042, 2042, 42, 1042, 2042])
        self.assertIsNone(events[2]['reason'])

    def test_missing_single_trajectory_gets_the_same_protocol(self):
        _, rotation, extra = generation('present')
        events = []
        valid, malformed, retries = redraw(
            (None, rotation, extra), 1, lambda _: generation('replacement'), events.append, 'clip', 42)
        self.assertEqual((len(valid), malformed, retries), (1, 1, 1))
        self.assertEqual(events[0]['reason'], 'missing_trajectory')

    def test_extractor_gradual_slowdown_and_high_speed_curve(self):
        speed = np.linspace(16, 13, 64)
        points = np.column_stack((np.cumsum(speed) * .1, np.zeros(64)))
        self.assertEqual(extract_traj_intent(points, 16)['long'], 'DECELERATE')
        angle = np.linspace(.01, .64, 64)
        arc = 170 * np.column_stack((np.sin(angle), 1 - np.cos(angle)))
        self.assertEqual(extract_traj_intent(arc, 17)['lat'], 'KEEP_CURVE')
        self.assertEqual(extract_traj_intent(arc, 15)['lat'], 'TURN_LEFT')

    def test_highway_partial_credit_is_strictly_above_12(self):
        keep = {'long': 'UNSPECIFIED', 'lat': 'KEEP'}
        turn = {'long': 'UNSPECIFIED', 'lat': 'TURN_RIGHT'}
        self.assertEqual(agreement_score(keep, turn, initial_speed=12), 0)
        self.assertEqual(agreement_score(keep, turn, initial_speed=12.1), .5)
        self.assertEqual(agreement_score(keep, dict(keep, lat='KEEP_CURVE')), 1)

    def test_confidence_keeps_low_risk_first_and_groups_ties(self):
        failed = np.array([False, False, True, True])
        auc, area, coverage, risk = summarize(failed, np.array([0, 0, 1, 1]))
        self.assertEqual((auc, area), (1, .25))
        np.testing.assert_equal(coverage, [.5, 1])
        np.testing.assert_equal(risk, [0, .5])
        tied = compare(failed, {'tied': np.zeros(4)}, draws=5)['tied']
        self.assertEqual(tied['auroc'], .5)

    def test_perturbation_pairs_on_shared_valid_clips(self):
        samples, defaults, gt, _ = fixture()
        for row in gt:
            row['current_speed'] = 0
        target = {row['clip_id']: row for row in gt}
        arms = {}
        for condition, offset in (('clean', 0), ('fog', 1), ('darkening', 2)):
            perturbation = dict(type=condition, severity=2) if condition != 'clean' else None
            base = {row['clip_id']: [dict(row, perturbation=perturbation,
                                        trajectory=[[3 + offset, 0, 0]] * 64)] for row in defaults}
            candidates = {row['clip_id']: [dict(row, sample_id=i, perturbation=perturbation)
                                            for i in range(8)] for row in samples if row['sample_id'] == 0}
            if condition == 'fog':
                candidates['b'].pop()
            arms[condition] = base, candidates
        result = compare_perturbations(arms, target, set(target), parse_intent, extract_traj_intent, 'V4')
        self.assertEqual(result['exclusions'], ['b'])
        self.assertEqual(result['summary']['fog']['ade_delta_vs_clean_m']['default'], 1)
        self.assertEqual(result['summary']['darkening']['majority_change_rate'], 0)
