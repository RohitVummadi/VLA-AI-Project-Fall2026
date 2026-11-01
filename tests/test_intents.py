import unittest

import numpy as np

from parsing.intent import parse_intent
from selection.traj_intent import extract_traj_intent
from scripts.audit_splits import audit


class IntentTests(unittest.TestCase):
    def test_parser_schema_and_negation(self):
        row = parse_intent("No need to stop for the lead vehicle; continue straight")
        self.assertEqual(set(row), {"long", "lat", "yield", "cause_entities"})
        self.assertEqual((row["long"], row["lat"]), ("MAINTAIN", "KEEP"))
        self.assertEqual(row["cause_entities"], ["vehicle"])

    def test_negated_action_does_not_hide_later_positive_action(self):
        self.assertEqual(parse_intent("Do not stop, continue driving")["long"], "MAINTAIN")
        self.assertEqual(parse_intent("Don't stop for the light")["long"], "UNKNOWN")

    def test_parser_lane_direction_and_yield(self):
        row = parse_intent("Yield to the pedestrian and change lanes to the left")
        self.assertEqual((row["yield"], row["lat"]), (True, "LANE_CHANGE_LEFT"))
        self.assertEqual(row["cause_entities"], ["pedestrian"])

    def test_extractor_known_straight_stop_and_signed_lane_change(self):
        t = np.arange(1, 65) / 10
        straight = np.column_stack((10 * t, np.zeros(64)))
        self.assertEqual(extract_traj_intent(straight, 10)["long"], "MAINTAIN")
        stop = np.column_stack((np.linspace(1, 3.0, 64), np.zeros(64)))
        self.assertEqual(extract_traj_intent(stop, 10)["long"], "STOP")
        left = np.column_stack((10 * t, np.linspace(0, 3.5, 64)))
        right = np.column_stack((10 * t, np.linspace(0, -3.5, 64)))
        self.assertEqual(extract_traj_intent(left, 10)["lat"], "LANE_CHANGE_LEFT")
        self.assertEqual(extract_traj_intent(right, 10)["lat"], "LANE_CHANGE_RIGHT")

    def test_stationary_future_matches_d_starting_rule(self):
        stopped = np.zeros((64, 2))
        self.assertEqual(extract_traj_intent(stopped, 0)["long"], "MAINTAIN")

    def test_split_manifests_match_required_sizes_and_stay_unfrozen(self):
        result = audit()
        self.assertEqual((result["dev"]["rows"], result["test"]["rows"]), (300, 1000))
        self.assertEqual(result["overlap_clip_ids"], 0)
        self.assertFalse(result["frozen"])
        self.assertFalse(result["label_source_verified"])

    def test_extractor_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            extract_traj_intent(np.zeros((63, 2)), 0)


if __name__ == "__main__":
    unittest.main()
