"""Schema and language checks from the instructions and synthetic examples only."""
import unittest

from parsing.intent import LAT, LONG, parse_intent


class ParserV3Tests(unittest.TestCase):
    def check(self, text, long, lat):
        result = parse_intent(text)
        self.assertEqual((result["long"], result["lat"]), (long, lat))
        self.assertIn(result["long"], LONG)
        self.assertIn(result["lat"], LAT)
        self.assertEqual(set(result), {"long", "lat", "yield", "cause_entities"})

    def test_omitted_fields(self):
        self.check("Slow down for the pedestrian", "DECELERATE", "UNSPECIFIED")
        self.check("Keep lane", "UNSPECIFIED", "KEEP")
        self.check("Continue straight", "UNSPECIFIED", "KEEP")
        self.check("Turn left", "UNSPECIFIED", "TURN_LEFT")
        self.check("Maintain speed", "MAINTAIN", "UNSPECIFIED")
        self.check("Observe the surroundings", "UNSPECIFIED", "UNSPECIFIED")

    def test_explicit_lane_keeping(self):
        for text in ("Keep our lane", "Stay in the lane", "Continue straight"):
            with self.subTest(text=text):
                self.check(text, "UNSPECIFIED", "KEEP")
        self.check("Slow down because the cyclist is in our lane", "DECELERATE", "UNSPECIFIED")

    def test_nudges_and_lane_changes(self):
        for direction in ("left", "right"):
            for text in (f"Nudge {direction}", f"Shift slightly to the {direction}",
                         f"Move over {direction} to clear the obstacle"):
                with self.subTest(text=text):
                    self.check(text, "UNSPECIFIED", f"NUDGE_{direction.upper()}")
            self.check(f"Change lanes to the {direction}", "UNSPECIFIED", f"LANE_CHANGE_{direction.upper()}")
        self.check("Nudge left and keep lane", "UNSPECIFIED", "NUDGE_LEFT")

    def test_negation_and_future_clauses(self):
        self.check("Do not stop; maintain speed", "MAINTAIN", "UNSPECIFIED")
        self.check("Do not turn left; continue straight", "UNSPECIFIED", "KEEP")
        self.check("Stop then accelerate", "STOP", "UNSPECIFIED")
        self.check("Turn left after the truck passes", "UNSPECIFIED", "TURN_LEFT")

    def test_other_vehicle_and_cause_fields(self):
        self.check("The lead vehicle is turning left", "UNSPECIFIED", "UNSPECIFIED")
        self.assertIn("pedestrian", parse_intent("Slow down for the pedestrian")["cause_entities"])
        self.assertTrue(parse_intent("Yield to the cyclist")["yield"])

    def test_contradictions_and_ambiguous_actions(self):
        self.check("Stop and accelerate", "UNKNOWN", "UNSPECIFIED")
        self.check("Maintain speed and slow down", "UNKNOWN", "UNSPECIFIED")
        self.check("Turn left and turn right", "UNSPECIFIED", "UNKNOWN")
        self.check("Change lanes", "UNSPECIFIED", "UNKNOWN")
        self.check("Adjust speed", "UNKNOWN", "UNSPECIFIED")

    def test_reject_empty_input(self):
        for value in ("", " ", None, 3):
            with self.assertRaises(ValueError):
                parse_intent(value)


if __name__ == "__main__":
    unittest.main()
