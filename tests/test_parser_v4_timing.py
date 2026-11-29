"""Synthetic regression checks for current-action timing and attribution."""
import unittest

from parsing.intent_v4 import parse_intent


class CurrentActionTimingTests(unittest.TestCase):
    def assert_actions(self, text, long, lat="UNSPECIFIED", yielding=False):
        result = parse_intent(text)
        self.assertEqual((result["long"], result["lat"], result["yield"]),
                         (long, lat, yielding), text)

    def test_future_first_and_explicit_present(self):
        self.assert_actions("I will yield at the next crossing, but for now maintain speed", "MAINTAIN")
        self.assert_actions("At the next crossing I will stop and turn left, but for now maintain speed and keep lane", "MAINTAIN", "KEEP")
        self.assert_actions("I will accelerate, but currently slow down and turn right", "DECELERATE", "TURN_RIGHT")
        self.assert_actions("I will slow down, but right now keep lane and maintain speed", "MAINTAIN", "KEEP")
        self.assert_actions("I will turn left; currently I yield", "DECELERATE", yielding=True)
        self.assert_actions("I will yield; maintain speed now", "MAINTAIN")
        self.assert_actions("I will yield, but we currently maintain speed", "MAINTAIN")
        self.assert_actions("I plan to yield at the crossing, but for now maintain speed", "MAINTAIN")
        self.assert_actions("The lead vehicle will yield at the next crossing; we maintain speed", "MAINTAIN")

    def test_future_only_and_now_first(self):
        self.assert_actions("I will yield and turn left at the next crossing", "UNSPECIFIED")
        self.assert_actions("Maintain speed and keep lane now, then yield and turn right", "MAINTAIN", "KEEP")
        self.assert_actions("Yield now, then accelerate", "DECELERATE", yielding=True)
        self.assert_actions("Maintain speed and yield later", "MAINTAIN")
        self.assert_actions("Keep lane and turn left later", "UNSPECIFIED", "KEEP")
        self.assert_actions("Maintain speed until we yield", "MAINTAIN")
        self.assert_actions("Maintain speed before slowing down", "MAINTAIN")
        self.assert_actions("Do not yield now but yield later", "UNSPECIFIED")
        self.assert_actions("Maintain speed now, yield at the next crossing", "MAINTAIN")
        self.assert_actions("Stop at the next crossing", "STOP")
        self.assert_actions("I slow down at the next crossing", "DECELERATE")
        self.assert_actions("Slow down for the next crossing and keep lane", "DECELERATE", "KEEP")
        self.assert_actions("Maintain speed next turn left", "MAINTAIN")
        self.assert_actions("Maintain speed then turn left", "MAINTAIN")
        self.assert_actions("I will stop; we will yield", "UNSPECIFIED")

    def test_future_marker_after_restart_still_applies(self):
        self.assert_actions("I will stop, but for now maintain speed then turn left", "MAINTAIN")
        self.assert_actions("I will turn left, but currently I will yield", "UNSPECIFIED")
        self.assert_actions("I will yield; currently maintain speed and shall stop", "MAINTAIN")

    def test_unrelated_future_or_present_does_not_leak(self):
        self.assert_actions("The lead vehicle will stop, but for now I maintain speed", "MAINTAIN")
        self.assert_actions("I will stop, but for now the lead vehicle turns left", "UNSPECIFIED")
        self.assert_actions("I maintain speed while the lead vehicle turns left, then I will yield", "MAINTAIN")

    def test_negation_and_attribution_apply_after_restart(self):
        self.assert_actions("I will yield, but for now I do not stop and maintain speed", "MAINTAIN")
        self.assert_actions("I will turn left, but currently I do not yield", "UNSPECIFIED")
        self.assert_actions("I will stop, but for now the other vehicle yields", "UNSPECIFIED")
        self.assert_actions("Do not yield now; maintain speed", "MAINTAIN")

    def test_action_precedence_and_full_text_causes(self):
        self.assert_actions("I will yield, but for now maintain speed and stop", "STOP")
        self.assert_actions("I will stop, but for now maintain speed and accelerate", "ACCELERATE")
        result = parse_intent("I will yield at the crosswalk, but for now maintain speed")
        self.assertIn("crosswalk", result["cause_entities"])


if __name__ == "__main__":
    unittest.main()
