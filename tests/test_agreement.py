"""Synthetic checks for all Week 4 agreement rules."""
import unittest

from selection.agreement import agreement_score


class AgreementTests(unittest.TestCase):
    def test_exact_and_mismatch(self):
        a = {"long": "MAINTAIN", "lat": "KEEP"}
        self.assertEqual(agreement_score(a, a), 1)
        self.assertEqual(agreement_score(a, {"long": "ACCELERATE", "lat": "TURN_LEFT"}), 0)

    def test_longitudinal_partial_credit_is_symmetric(self):
        for a, b in (("STOP", "DECELERATE"), ("DECELERATE", "STOP")):
            self.assertEqual(agreement_score({"long": a, "lat": "UNSPECIFIED"},
                                             {"long": b, "lat": "KEEP"}), .5)

    def test_lateral_partial_credit_and_direction(self):
        for direction in ("LEFT", "RIGHT"):
            for first, second in (("NUDGE", "LANE_CHANGE"), ("LANE_CHANGE", "TURN")):
                for a, b in ((first, second), (second, first)):
                    text = {"long": "UNSPECIFIED", "lat": f"{a}_{direction}"}
                    motion = {"long": "MAINTAIN", "lat": f"{b}_{direction}"}
                    with self.subTest(text=text, motion=motion):
                        self.assertEqual(agreement_score(text, motion), .5)
                    opposite = "RIGHT" if direction == "LEFT" else "LEFT"
                    motion["lat"] = f"{b}_{opposite}"
                    self.assertEqual(agreement_score(text, motion), 0)

    def test_nudge_and_turn_receive_no_partial_credit(self):
        for direction in ("LEFT", "RIGHT"):
            self.assertEqual(agreement_score(
                {"long": "UNSPECIFIED", "lat": f"NUDGE_{direction}"},
                {"long": "MAINTAIN", "lat": f"TURN_{direction}"}), 0)

    def test_ignored_text_fields_and_neutral(self):
        for excluded in ("UNKNOWN", "UNSPECIFIED"):
            self.assertEqual(agreement_score({"long": excluded, "lat": "KEEP"},
                                             {"long": "ACCELERATE", "lat": "KEEP"}), 1)
            self.assertEqual(agreement_score({"long": excluded, "lat": excluded},
                                             {"long": "STOP", "lat": "TURN_RIGHT"}), .5)
        self.assertEqual(agreement_score({"long": "STOP", "lat": "KEEP"},
                                         {"long": "DECELERATE", "lat": "KEEP"}), .75)

    def test_unknown_motion_is_not_an_agreement(self):
        self.assertEqual(agreement_score({"long": "STOP", "lat": "KEEP"},
                                         {"long": "UNKNOWN", "lat": "UNKNOWN"}), 0)

    def test_reject_missing_or_invalid_labels(self):
        valid = {"long": "STOP", "lat": "KEEP"}
        for invalid in ({}, {"long": "BAD", "lat": "KEEP"}, None):
            for a, b in ((invalid, valid), (valid, invalid)):
                with self.assertRaises(ValueError):
                    agreement_score(a, b)


if __name__ == "__main__":
    unittest.main()
