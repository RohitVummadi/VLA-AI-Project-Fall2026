"""Synthetic checks for Week 4 nudge geometry and existing B speed rules."""
import unittest
import numpy as np

from selection.traj_intent import extract_traj_intent


class TrajectoryV3Tests(unittest.TestCase):
    def path(self, lateral):
        return np.column_stack((np.arange(1, 65), lateral))

    def test_nudge_offset_boundaries_and_signed_return_to_center(self):
        for sign, direction in ((1, "LEFT"), (-1, "RIGHT")):
            for peak in (1.0, 1.2, 2):
                lateral = np.r_[np.zeros(8), np.linspace(0, sign * peak, 24),
                                np.linspace(sign * peak, 0, 24), np.zeros(8)]
                result = extract_traj_intent(self.path(lateral), 10)
                self.assertEqual(result["lat"], f"NUDGE_{direction}")
                self.assertAlmostEqual(result["diagnostics"]["peak_signed_lateral_offset_m"], sign * peak)

    def test_lane_change_precedes_nudge_at_two_meters(self):
        for sign, direction in ((1, "LEFT"), (-1, "RIGHT")):
            for offset in (2, 3.5, 5):
                lateral = np.r_[np.zeros(8), np.linspace(0, sign * offset, 48), np.full(8, sign * offset)]
                self.assertEqual(extract_traj_intent(self.path(lateral), 10)["lat"],
                                 f"LANE_CHANGE_{direction}")

    def test_nudge_upper_bound_and_keep(self):
        for peak, expected in ((.49, "KEEP"), (.5, "UNKNOWN"), (.99, "UNKNOWN"), (2.01, "UNKNOWN")):
            lateral = np.r_[np.zeros(8), np.linspace(0, peak, 24),
                            np.linspace(peak, 0, 24), np.zeros(8)]
            self.assertEqual(extract_traj_intent(self.path(lateral), 10)["lat"], expected)

    def test_turn_precedence_and_heading_gate(self):
        theta = np.linspace(0, np.pi / 2, 65)[1:]
        for sign, direction in ((1, "LEFT"), (-1, "RIGHT")):
            turn = np.column_stack((10 * np.sin(theta), sign * 10 * (1 - np.cos(theta))))
            self.assertEqual(extract_traj_intent(turn, 2.5)["lat"], f"TURN_{direction}")
        lateral = np.zeros(64)
        lateral[-5:] = np.linspace(0, 1.5, 5)
        self.assertEqual(extract_traj_intent(self.path(lateral), 10)["lat"], "UNKNOWN")

    def test_stationary_stop_and_deceleration_unchanged(self):
        self.assertEqual(extract_traj_intent(np.zeros((64, 2)), 0)["long"], "STOP")
        speeds = np.r_[np.full(30, 10.), np.full(34, 7.)]
        path = np.column_stack((np.cumsum(speeds) / 10, np.zeros(64)))
        result = extract_traj_intent(path, 10)
        self.assertEqual(result["long"], "DECELERATE")
        self.assertAlmostEqual(result["diagnostics"]["max_speed_drop_mps"], 3)


if __name__ == "__main__":
    unittest.main()
