"""Invented behavioral examples, not a labeled evaluation set."""
import unittest
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from parsing import intent_v3, intent_v4

class CandidateTests(unittest.TestCase):
    def test_ego_slowing_without_down(self):
        cases = [
            ('We are slowing behind the car ahead', 'DECELERATE'),
            ('We are slowing for the intersection', 'DECELERATE'),
            ('The car ahead is slowing', 'UNSPECIFIED'),
            ('We are not slowing behind the car ahead', 'UNSPECIFIED'),
            ('We maintain speed because the car ahead is slowing', 'MAINTAIN'),
            ('Slowing traffic is ahead; we maintain speed', 'MAINTAIN'),
            ('We will be slowing later', 'UNSPECIFIED'),
            ('We are slowing to a stop', 'STOP'),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)['long'], expected)

    def test_longitudinal_rules(self):
        cases = [
            ("Ease off near the bend.", "DECELERATE"),
            ("Keep distance because the lead vehicle is slowing.", "DECELERATE"),
            ("Keep distance behind the lead vehicle.", "MAINTAIN"),
            ("Prepare to stop by the junction.", "DECELERATE"),
            ("Approach cautiously at the crossing.", "DECELERATE"),
            ("Creep forward through the narrow opening.", "DECELERATE"),
            ("Adapt speed for the curve.", "DECELERATE"),
            ("Adapt speed to conditions.", "UNKNOWN"),
            ("Ease off and stop at the line.", "STOP"),
            ("Stop at the line, then creep forward.", "STOP"),
            ("Ease off, then stop at the line.", "DECELERATE"),
            ("Do not ease off.", "UNSPECIFIED"),
            ("Do not prepare to stop.", "UNSPECIFIED"),
            ("Do not stop; creep forward.", "DECELERATE"),
            ("The lead vehicle must stop.", "UNSPECIFIED"),
            ("The lead vehicle is slowing; we keep distance.", "DECELERATE"),
            ("The other car must ease off.", "UNSPECIFIED"),
            ("We continue at speed.", "MAINTAIN"),
            ("Accelerate beyond the curve.", "ACCELERATE"),
            ("Keep the lane.", "UNSPECIFIED"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_context_negation_and_future_regressions(self):
        cases = [
            ("Keep distance because the lead vehicle is not slowing.", "MAINTAIN"),
            ("Keep distance behind the lead vehicle; a pedestrian is stopping.", "MAINTAIN"),
            ("Keep distance because the lead vehicle is slowing.", "DECELERATE"),
            ("The lead vehicle is slowing, so we maintain our distance.", "DECELERATE"),
            ("The vehicle ahead stops.", "UNSPECIFIED"),
            ("The lead stops.", "UNSPECIFIED"),
            ("Do not stop and slow down.", "DECELERATE"),
            ("Do not slow down and stop at the line.", "STOP"),
            ("Slow down now and we will stop later.", "DECELERATE"),
            ("We will stop later.", "UNSPECIFIED"),
            ("We stop now and will creep later.", "STOP"),
            ("We are braking.", "DECELERATE"),
            ("Ease off the brake.", "UNSPECIFIED"),
            ("Ease off the accelerator.", "DECELERATE"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_additional_action_forms(self):
        cases = [
            ("Remain stopped at the crossing.", "STOP"),
            ("The lead car remains stopped.", "UNSPECIFIED"),
            ("Do not remain stopped.", "UNSPECIFIED"),
            ("Merge left while slowing.", "DECELERATE"),
            ("Merge left while the lead car is slowing.", "UNSPECIFIED"),
            ("Change lanes and slow due to the curve.", "DECELERATE"),
            ("Maintain lane while maintaining speed.", "MAINTAIN"),
            ("Adjust speed for the narrow doorway.", "UNKNOWN"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_inflected_and_noun_action_forms(self):
        cases = [
            ("Merge right, decelerating to leave room.", "DECELERATE"),
            ("Merge right, slowing to leave room.", "DECELERATE"),
            ("Merge right with gradual deceleration.", "DECELERATE"),
            ("The lead vehicle is decelerating.", "UNSPECIFIED"),
            ("Do not decelerate while merging.", "UNSPECIFIED"),
            ("Keep distance as the lead vehicle slows.", "DECELERATE"),
            ("Adapt speed to the posted speed limit.", "DECELERATE"),
            ("Merge right and then decelerate.", "UNSPECIFIED"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_synthetic_wait_yield_and_context_rules(self):
        cases = [
            ("Wait for a gap because a car is alongside.", "MAINTAIN"),
            ("Yield due to an oncoming vehicle.", "DECELERATE"),
            ("Adjust speed for a narrow lane.", "DECELERATE"),
            ("Adapt speed for a speed limit.", "DECELERATE"),
            ("Keep distance because the lead vehicle is turning ahead.", "DECELERATE"),
            ("Keep distance because traffic ahead is slower.", "DECELERATE"),
            ("I stop and wait for a gap.", "STOP"),
            ("The pedestrian yields to me; I continue at the same speed.", "MAINTAIN"),
            ("I do not yield; I maintain speed.", "MAINTAIN"),
            ("The lane is narrow, but I maintain speed.", "MAINTAIN"),
            ("I stop to avoid the slowing lead vehicle.", "STOP"),
            ("Wait for a pedestrian to cross.", "STOP"),
            ("We wait for a gap and accelerate.", "ACCELERATE"),
            ("We will wait for a gap.", "UNSPECIFIED"),
            ("The other car waits for a gap.", "UNSPECIFIED"),
            ("Do not wait for a gap.", "UNSPECIFIED"),
            ("A yield sign is ahead.", "UNSPECIFIED"),
            ("Yield signs are ahead.", "UNSPECIFIED"),
            ("We yield at the junction and stop.", "STOP"),
            ("We yield and accelerate.", "ACCELERATE"),
            ("We will yield at the junction.", "UNSPECIFIED"),
            ("Do not adjust speed for the narrow lane.", "UNSPECIFIED"),
            ("Adjust speed for conditions; the lane is narrow.", "UNKNOWN"),
            ("Adjust speed for a narrow doorway.", "UNKNOWN"),
            ("Keep distance because the lead vehicle is not turning.", "MAINTAIN"),
            ("Keep distance because traffic ahead is not slower.", "MAINTAIN"),
            ("Keep distance because the lead vehicle sees another car turning.", "MAINTAIN"),
            ("The other car keeps distance because traffic ahead is slower.", "UNSPECIFIED"),
            ("Keep distance; traffic ahead will be slower.", "MAINTAIN"),
            ("Accelerate and keep distance because traffic ahead is slower.", "ACCELERATE"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_synthetic_yield_wait_and_noun_distinctions(self):
        cases = [
            ("We wait for a safe gap while driving.", "MAINTAIN", True),
            ("Wait for a pedestrian to cross.", "STOP", True),
            ("We are waiting for a gap.", "MAINTAIN", True),
            ("The other car waits for a gap.", "UNSPECIFIED", False),
            ("Do not wait for a gap.", "UNSPECIFIED", False),
            ("We will wait for a gap.", "UNSPECIFIED", False),
            ("Approach the yield-controlled junction.", "UNSPECIFIED", False),
            ("Approach the yield controlled junction.", "UNSPECIFIED", False),
            ("Adjust speed for the yield-controlled junction.", "UNKNOWN", False),
            ("A yield sign is ahead.", "UNSPECIFIED", False),
            ("Yield signs are ahead.", "UNSPECIFIED", False),
            ("The give way sign is visible.", "UNSPECIFIED", False),
            ("We yield at the junction.", "DECELERATE", True),
            ("We give way to the cyclist.", "DECELERATE", True),
            ("The pedestrian yields to us.", "UNSPECIFIED", False),
            ("We do not yield.", "UNSPECIFIED", False),
            ("We will yield at the junction.", "UNSPECIFIED", False),
            ("Yield at the yield-controlled junction.", "DECELERATE", True),
        ]
        for sentence, expected_long, expected_yield in cases:
            with self.subTest(sentence=sentence):
                result = intent_v4.parse_intent(sentence)
                self.assertEqual(result["long"], expected_long)
                self.assertEqual(result["yield"], expected_yield)

    def test_synthetic_followup_and_attribution(self):
        cases = [
            ("I wait for a safe gap.", "MAINTAIN"),
            ("We wait for a gap while stopped.", "STOP"),
            ("I yield to the pedestrian, who stops.", "DECELERATE"),
            ("I adjust my speed for the narrow lane.", "DECELERATE"),
            ("We adjust our speed for the speed limit.", "DECELERATE"),
            ("Adjust speed because the lane is narrow.", "DECELERATE"),
            ("Keep a safe following distance because the lead vehicle is slowing.", "DECELERATE"),
            ("Keep distance behind the turning car.", "DECELERATE"),
            ("The lane is narrow, but I maintain my speed.", "MAINTAIN"),
            ("I give way to the cyclist.", "DECELERATE"),
            ("Do not give way; maintain speed.", "MAINTAIN"),
            ("The pedestrian gives way to me.", "UNSPECIFIED"),
            ("The give way sign is visible.", "UNSPECIFIED"),
            ("We wait for a safe gap while the pedestrian is stopped.", "MAINTAIN"),
            ("We wait for a gap while traffic is stopped.", "MAINTAIN"),
            ("I yield to the pedestrian, who does not stop.", "DECELERATE"),
            ("I yield to the pedestrian, and I stop.", "STOP"),
            ("Do not adjust my speed for the narrow lane.", "UNSPECIFIED"),
            ("Adjust speed because the lane is not narrow.", "UNKNOWN"),
            ("Keep a safe following distance because the lead vehicle is not slowing.", "MAINTAIN"),
            ("The other car keeps distance behind the turning car.", "UNSPECIFIED"),
            ("Keep distance behind the car that will turn.", "MAINTAIN"),
            ("I wait for an opening in traffic.", "MAINTAIN"),
            ("The car ahead stops while I keep driving at the same speed.", "MAINTAIN"),
            ("The lead car slows to turn, and I hold my speed.", "MAINTAIN"),
            ("I slow briefly, then stop and wait for a gap.", "DECELERATE"),
            ("The lead car slows briefly, then I stop.", "UNSPECIFIED"),
            ("Do not slow briefly.", "UNSPECIFIED"),
            ("The other car waits for an opening in traffic.", "UNSPECIFIED"),
            ("Do not wait for an opening in traffic.", "UNSPECIFIED"),
            ("We stop and wait for an opening in traffic.", "STOP"),
            ("The lead car holds its speed.", "UNSPECIFIED"),
            ("Do not hold my speed.", "UNSPECIFIED"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_additional_development_forms(self):
        cases = [
            ("Change lanes and begin slowing.", "DECELERATE"),
            ("The lead vehicle begins slowing.", "UNSPECIFIED"),
            ("Do not begin slowing.", "UNSPECIFIED"),
            ("Maintain a slow speed through the gate.", "MAINTAIN"),
            ("The lead car maintains a steady speed.", "UNSPECIFIED"),
            ("Adjust speed for road curvature.", "DECELERATE"),
            ("Adjust speed to the flow of traffic.", "UNKNOWN"),
            ("Slow down because the lead car is decelerating for a stop.", "DECELERATE"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_pronoun_attribution_in_reason_clause(self):
        cases = [
            ("Keep distance to the vehicle since it is turning right.", "UNSPECIFIED"),
            ("Keep distance to the truck as it turns left.", "UNSPECIFIED"),
            ("The cyclists turn left while we turn right.", "TURN_RIGHT"),
            ("We see it and turn left.", "TURN_LEFT"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["lat"], expected)

    def test_current_lead_state_and_actor_scope(self):
        cases = [
            ("Keep a safe distance because the lead vehicle is not slowing.", "MAINTAIN"),
            ("The lead vehicle is creeping while we maintain speed and stay in lane.", "MAINTAIN"),
            ("Adapt speed because traffic is flowing faster.", "UNKNOWN"),
            ("Keep a safe distance because the lead vehicle was slowing earlier but is now accelerating.", "MAINTAIN"),
            ("Keep distance because the lead is no longer slowing.", "MAINTAIN"),
            ("Keep distance because the lead was previously slowing.", "MAINTAIN"),
            ("Keep distance because the lead was slowing but is now cruising.", "MAINTAIN"),
            ("Keep distance because the lead was slowing earlier but is now braking.", "DECELERATE"),
            ("Keep distance because the lead vehicle is slowing now.", "DECELERATE"),
            ("The lead vehicle is braking while we maintain speed.", "MAINTAIN"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["long"], expected)

    def test_lateral_attribution_and_timing(self):
        cases = [
            ("Turn left at the junction.", "TURN_LEFT"),
            ("Do not turn left.", "UNSPECIFIED"),
            ("The lead vehicle turns left.", "UNSPECIFIED"),
            ("Keep the lane, then turn right.", "KEEP"),
            ("Nudge right around the object.", "NUDGE_RIGHT"),
            ("Merge left when clear.", "LANE_CHANGE_LEFT"),
        ]
        for sentence, expected in cases:
            with self.subTest(sentence=sentence):
                self.assertEqual(intent_v4.parse_intent(sentence)["lat"], expected)

    def test_import_in_project_package_and_standalone(self):
        source = Path(__file__).resolve().parent.parent / "parsing"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "parsing"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            for name in ("intent_v3.py", "intent_v4.py"):
                shutil.copy2(source / name, package / name)
            module = subprocess.run(
                [sys.executable, "-c", "from parsing.intent_v4 import parse_intent; "
                 "import json; print(json.dumps(parse_intent('Ease off.')))"],
                cwd=root, capture_output=True, text=True, check=True,
            )
            standalone = subprocess.run(
                [sys.executable, str(package / "intent_v4.py")],
                input="Ease off.", cwd=root, capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(module.stdout), json.loads(standalone.stdout))
            self.assertEqual(json.loads(module.stdout)["long"], "DECELERATE")

    def test_contract_and_v3_other_fields(self):
        sentence = "Ease off for a pedestrian at the crosswalk."
        result = intent_v4.parse_intent(sentence)
        self.assertEqual(set(result), {"long", "lat", "yield", "cause_entities"})
        self.assertEqual(result["yield"], intent_v3.parse_intent(sentence)["yield"])
        self.assertEqual(result["cause_entities"], intent_v3.parse_intent(sentence)["cause_entities"])
        for bad in (None, "", "  ", 4):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                intent_v4.parse_intent(bad)

if __name__ == "__main__":
    unittest.main()
