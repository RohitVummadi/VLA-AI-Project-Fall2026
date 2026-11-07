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

    def test_stationary_future_matches_b_stop_rule(self):
        stopped = np.zeros((64, 2))
        self.assertEqual(extract_traj_intent(stopped, 0)["long"], "STOP")

    def test_split_manifests_match_required_sizes_and_freeze(self):
        result = audit()
        self.assertEqual((result["dev"]["rows"], result["test"]["rows"]), (300, 1000))
        self.assertEqual(result["overlap_clip_ids"], 0)
        self.assertTrue(result["frozen"])
        self.assertFalse(result["label_source_verified"])

    def test_parser_review_protocol_and_negated_turn(self):
        examples = {
            "Keep lane since the lane is clear": ("MAINTAIN", "KEEP"),
            "Adapt speed for the right curve ahead": ("DECELERATE", "KEEP"),
            "Change to the left lane, decelerating to create a gap, then accelerate":
                ("DECELERATE", "LANE_CHANGE_LEFT"),
            "Lane change to the left with deceleration; after merging accelerate":
                ("DECELERATE", "LANE_CHANGE_LEFT"),
            "Keep distance to the lead vehicle as it turns left at the intersection":
                ("DECELERATE", "KEEP"),
            "Do not turn left; continue straight": ("MAINTAIN", "KEEP"),
            "The scene is unclear": ("UNKNOWN", "UNKNOWN"),
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                result = parse_intent(text)
                self.assertEqual((result["long"], result["lat"]), expected)

    def test_b_stop_duration_threshold_and_deceleration_windows(self):
        def future(speeds):
            return np.column_stack((np.cumsum(speeds) / 10, np.zeros(64)))
        # Nine slow intervals are insufficient; ten consecutive intervals count.
        for n, expected in [(9, "MAINTAIN"), (10, "STOP")]:
            speeds = np.ones(64)
            speeds[:n] = .25
            self.assertEqual(extract_traj_intent(future(speeds), 1)["long"], expected)
        self.assertEqual(extract_traj_intent(future(np.full(64, .5)), .5)["long"], "MAINTAIN")
        speeds = np.r_[np.full(30, 10.), np.full(34, 7.)]
        result = extract_traj_intent(future(speeds), 7)
        self.assertEqual(result["long"], "DECELERATE")
        self.assertAlmostEqual(result["diagnostics"]["max_speed_drop_mps"], 3)

    def test_longitudinal_rules_match_b_notebook(self):
        import ast
        import json
        from pathlib import Path
        notebook = json.loads((Path(__file__).resolve().parents[1] / "configs/Week3.ipynb").read_text())
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if "def classify_maneuver" in "".join(cell["source"]))
        tree = ast.parse(source)
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        namespace = {"np": np}
        exec(compile(tree, "B notebook classifier", "exec"), namespace)
        for speeds in [np.zeros(64), np.full(64, .5), np.full(64, 10.),
                       np.r_[np.full(30, 10.), np.full(34, 7.)]]:
            xy = np.column_stack((np.cumsum(speeds) / 10, np.zeros(64)))
            positions = np.column_stack((np.vstack(([0, 0], xy)), np.zeros(65)))
            b = namespace["classify_maneuver"](positions, np.tile(np.eye(3), (65, 1, 1)))
            d = extract_traj_intent(xy, float(speeds[0]))
            self.assertEqual(d["long"] == "STOP", b["is_stop"])
            self.assertEqual(d["long"] in ("STOP", "DECELERATE"), b["is_stop_or_deceleration"])

    def test_regeneration_preserves_human_review_fields(self):
        import csv
        import tempfile
        from pathlib import Path
        from scripts.regen_v1 import regenerate
        source = Path(__file__).resolve().parents[1] / "parsing/annotations_review_v1.csv"
        with source.open(newline="") as stream:
            original = list(csv.DictReader(stream))
        with tempfile.TemporaryDirectory() as directory:
            refreshed = regenerate(source, Path(directory) / "review.csv")
        self.assertEqual(len(refreshed), 50)
        for before, after in zip(original, refreshed):
            self.assertEqual({k: v for k, v in before.items() if not k.startswith("proposed_")},
                             {k: v for k, v in after.items() if not k.startswith("proposed_")})

    def test_freeze_rejects_changed_split(self):
        from unittest.mock import patch
        import tempfile
        import shutil
        from pathlib import Path
        from scripts import audit_splits
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(audit_splits.ROOT / "configs/splits", root / "configs/splits")
            path = root / "configs/splits/dev.csv"
            path.write_bytes(path.read_bytes() + b"\n")
            with patch.object(audit_splits, "ROOT", root), self.assertRaisesRegex(ValueError, "Frozen split changed"):
                audit_splits.audit()

    def test_extractor_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            extract_traj_intent(np.zeros((63, 2)), 0)

    def test_nudge_labels(self):
        t = np.arange(1, 65) / 10
        x = 10 * t
        bump = np.sin(np.pi * t / 6.4)  # leaves the lane centre and comes back
        cases = {
            "returns to centre, left": (1.5 * bump, "NUDGE_LEFT"),
            "returns to centre, right": (-1.5 * bump, "NUDGE_RIGHT"),
            "one-way drift left": (np.linspace(0, 1.5, 64), "NUDGE_LEFT"),
            "one-way drift right": (np.linspace(0, -1.5, 64), "NUDGE_RIGHT"),
            "small wobble": (0.5 * bump, "KEEP"),
            "lane change left": (np.linspace(0, 3.5, 64), "LANE_CHANGE_LEFT"),
        }
        for name, (y, expected) in cases.items():
            with self.subTest(name=name):
                result = extract_traj_intent(np.column_stack((x, y)), 10)
                self.assertEqual(result["lat"], expected)


if __name__ == "__main__":
    unittest.main()
