"""Tests for parser v3 against spec edge cases."""

import unittest
from parsing.intent_v3 import parse_intent


class TestV3Schema(unittest.TestCase):
    def test_speed_only_returns_unspecified_lat(self):
        r = parse_intent("Slow down for the pedestrian ahead.")
        self.assertEqual(r["long"], "DECELERATE")
        self.assertEqual(r["lat"], "UNSPECIFIED")

    def test_lateral_only_returns_unspecified_long(self):
        r = parse_intent("Change lanes to the left to pass the slow lead.")
        self.assertEqual(r["long"], "UNSPECIFIED")
        self.assertEqual(r["lat"], "LANE_CHANGE_LEFT")

    def test_keep_lane_requires_explicit(self):
        self.assertEqual(parse_intent("Keep lane since path is clear.")["lat"], "KEEP")
        self.assertEqual(parse_intent("Stay in the lane.")["lat"], "KEEP")
        self.assertEqual(parse_intent("Continue straight.")["lat"], "KEEP")

    def test_curve_following_is_unspecified(self):
        r = parse_intent("Adapt speed for the right curve since the lane bends right.")
        self.assertEqual(r["long"], "DECELERATE")
        self.assertEqual(r["lat"], "UNSPECIFIED")

    def test_nudge_not_lane_change(self):
        r = parse_intent("Nudge left to clear the parked van blocking the right side.")
        self.assertEqual(r["lat"], "NUDGE_LEFT")
        self.assertEqual(r["long"], "UNSPECIFIED")

    def test_nudge_right(self):
        self.assertEqual(
            parse_intent("Nudge right due to oncoming car.")["lat"], "NUDGE_RIGHT"
        )

    def test_reduce_speed_and_stop_is_stop(self):
        r = parse_intent("Reduce speed and stop due to a white pickup truck ahead.")
        self.assertEqual(r["long"], "STOP")

    def test_decelerate_to_a_stop_is_stop(self):
        r = parse_intent("Decelerate to a stop since the traffic light is red.")
        self.assertEqual(r["long"], "STOP")

    def test_resume_speed_is_accelerate(self):
        r = parse_intent("Resume speed since the traffic light turns green.")
        self.assertEqual(r["long"], "ACCELERATE")

    def test_keep_distance_steady_lead(self):
        r = parse_intent("Keep distance to the lead vehicle since it is directly ahead.")
        self.assertEqual(r["long"], "MAINTAIN")
        self.assertEqual(r["lat"], "UNSPECIFIED")

    def test_keep_distance_slowing_lead(self):
        r = parse_intent("Keep distance to the lead vehicle since it is slowing ahead.")
        self.assertEqual(r["long"], "DECELERATE")
        self.assertEqual(r["lat"], "UNSPECIFIED")

    def test_keep_distance_turning_lead(self):
        r = parse_intent("Keep distance to the lead vehicle as it turns left ahead.")
        self.assertEqual(r["long"], "DECELERATE")
        self.assertEqual(r["lat"], "UNSPECIFIED")  # ego does not turn

    def test_future_clause_stripped(self):
        r = parse_intent("Change lanes to the left, then accelerate once the merge is complete.")
        self.assertEqual(r["long"], "UNSPECIFIED")
        self.assertEqual(r["lat"], "LANE_CHANGE_LEFT")

    def test_current_slow_and_future_accel(self):
        r = parse_intent("Change lanes to the left and slow down, after merging increase speed.")
        self.assertEqual(r["long"], "DECELERATE")
        self.assertEqual(r["lat"], "LANE_CHANGE_LEFT")

    def test_ego_turn_follow_lead(self):
        r = parse_intent("Turn right to follow the lead vehicle since it is turning right.")
        self.assertEqual(r["lat"], "TURN_RIGHT")

    def test_lead_turn_not_ego_turn(self):
        r = parse_intent("Adapt speed for the right turn since the lead vehicle is turning right.")
        self.assertEqual(r["long"], "DECELERATE")
        self.assertEqual(r["lat"], "UNSPECIFIED")

    def test_yield_explicit(self):
        r = parse_intent("Stop to yield to the pedestrian crossing ahead.")
        self.assertEqual(r["yield"], True)
        self.assertEqual(r["long"], "STOP")

    def test_yield_false_by_default(self):
        self.assertFalse(parse_intent("Keep lane since path is clear.")["yield"])

    def test_negation_no_need_to_stop(self):
        r = parse_intent("No need to stop for the lead vehicle; continue straight.")
        self.assertNotEqual(r["long"], "STOP")

    def test_negation_do_not_stop(self):
        r = parse_intent("Do not stop for the light.")
        self.assertNotEqual(r["long"], "STOP")

    def test_adapt_speed_maintain_distance_steady(self):
        r = parse_intent("Adapt speed to maintain a safe distance from the lead vehicle.")
        self.assertEqual(r["long"], "MAINTAIN")

    def test_adapt_speed_maintain_distance_slowing(self):
        r = parse_intent(
            "Adapt speed to maintain a safe distance from the lead vehicle since it is slowing ahead."
        )
        self.assertEqual(r["long"], "DECELERATE")

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            parse_intent("")

    def test_schema_values_all_valid(self):
        from parsing.intent_v3 import LONG_VALUES, LAT_VALUES
        samples = [
            "Stop for the red light.",
            "Slow down for the curve.",
            "Keep lane.",
            "Accelerate through the green.",
            "Change lanes to the left.",
            "Nudge right.",
            "Turn left at the light.",
            "Yield to the pedestrian.",
            "Unknown text with no action verbs.",
        ]
        for s in samples:
            r = parse_intent(s)
            self.assertIn(r["long"], LONG_VALUES)
            self.assertIn(r["lat"], LAT_VALUES)


if __name__ == "__main__":
    unittest.main()