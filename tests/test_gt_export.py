"""Synthetic loader checks; no gated data, weights or GPU are accessed."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from scripts.extract_gt_intents import export_ground_truth, ground_truth_row, read_clips

REVISION = "a" * 40


def fake_loader(clip, t0_us, avdi):
    history = np.zeros((1, 1, 16, 3))
    history[0, 0, :, 0] = np.arange(-15, 1)
    future = np.zeros((1, 1, 64, 3))
    future[0, 0, :, 0] = np.arange(1, 65)
    return dict(clip_id=clip, t0_us=t0_us, ego_history_xyz=history, ego_future_xyz=future,
                ego_future_rot=np.tile(np.eye(3), (1, 1, 64, 1, 1)))


class GroundTruthExportTests(unittest.TestCase):
    def test_export_planar_history_speed_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "fresh"
            result = export_ground_truth([("a", 5_100_000), ("b", 5_100_000)], REVISION,
                                         output, fake_loader, SimpleNamespace(revision=REVISION))
            self.assertEqual(result["status"], "complete")
            rows = [json.loads(line) for line in (output / "ground_truth.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["current_speed"], 10)
            self.assertEqual(rows[0]["dataset_revision"], REVISION)
            self.assertEqual((rows[0]["frame"], rows[0]["time_step_s"]), ("ego_at_t0", .1))
            self.assertEqual((rows[0]["long"], rows[0]["lat"]), ("MAINTAIN", "KEEP"))
            self.assertEqual(np.asarray(rows[0]["trajectory_rotation"]).shape, (64, 3, 3))
            with (output / "gt_intents.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            self.assertEqual((output / "errors.jsonl").read_text(), "")
            with self.assertRaises(FileExistsError):
                export_ground_truth([("a", 5_100_000)], REVISION, output, fake_loader,
                                    SimpleNamespace(revision=REVISION))

    def test_failure_preserves_partial_failed_status(self):
        def failing(clip, **kwargs):
            if clip == "bad":
                raise RuntimeError("private failure detail")
            return fake_loader(clip, **kwargs)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "fresh"
            result = export_ground_truth([("good", 5_100_000), ("bad", 5_100_000)], REVISION,
                                         output, failing, SimpleNamespace(revision=REVISION))
            self.assertEqual((result["status"], result["successful_clips"], result["failures"]),
                             ("failed", 1, 1))
            errors = (output / "errors.jsonl").read_text()
            self.assertNotIn("private failure detail", errors)
            self.assertEqual(json.loads(errors)["clip_id"], "bad")

    def test_reject_bad_shape_misalignment_and_nonfinite(self):
        for change in ({"clip_id": "wrong"}, {"t0_us": 4},
                       {"ego_future_xyz": np.zeros((64, 3))},
                       {"ego_history_xyz": np.full((1, 1, 16, 3), np.nan)}):
            data = fake_loader("a", 5_100_000, SimpleNamespace(revision=REVISION))
            data.update(change)
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                ground_truth_row("a", 5_100_000, data)

    def test_bad_revision_stops_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "fresh"
            for revision, actual in (("not-a-pin", "not-a-pin"), (REVISION, "b" * 40)):
                with self.assertRaises(ValueError):
                    export_ground_truth([("a", 5_100_000)], revision, output, fake_loader,
                                        SimpleNamespace(revision=actual))
                self.assertFalse(output.exists())

    def test_duplicate_manifest_ids_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clips.csv"
            path.write_text("clip_id,t0_us\na,5100000\na,5100000\n")
            with self.assertRaises(ValueError):
                read_clips([path])


if __name__ == "__main__":
    unittest.main()
