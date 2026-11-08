"""Check alignment and timing accounting with small synthetic run files."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.week4_perturbation import compare, main


class Week4ComparisonTests(unittest.TestCase):
    def test_cli_rejects_recovered_slots_as_original_paired_draws(self):
        args=['compare','--clean','clean.jsonl','--corrupt','fog.jsonl','--condition','fog','--output','unused.json']
        with patch('sys.argv',args),patch('eval.week4_perturbation.load_observations',return_value=({},[dict(k8_retry_calls=1)])),patch('eval.week4_perturbation.compare') as comparison:
            with self.assertRaisesRegex(ValueError,'Recovered K8 slots'):main()
            comparison.assert_not_called()
    def test_paired_deviation_and_whole_k_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            clean, fog = Path(directory) / "clean.jsonl", Path(directory) / "fog.jsonl"
            for path, shifted in ((clean, False), (fog, True)):
                rows = []
                for clip in ("a", "b"):
                    for sample_id in range(8):
                        rows.append({
                            "clip_id": clip, "sample_id": sample_id,
                            "seed": 42, "model": "Alpamayo1.5",
                            "temperature": 0.8, "log_prob": None,
                            "trajectory": [[3 if shifted else 0, 4 if shifted else 0, 0]] * 64,
                            "perturbation": (
                                {"type": "fog", "severity": 2, "seed": 7} if shifted else None),
                            "runtime_s": 10, "reasoning_text": "keep lane",
                        })
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = compare(clean, fog, ["a", "b"], condition="fog")
            self.assertEqual(result["mean_xy_deviation_m"], 5)
            self.assertAlmostEqual(result["inference_gpu_hours"]["clean"], 20 / 3600)
            self.assertNotIn("majority_change_rate", result)

    def test_reject_misaligned_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            clean, fog = Path(directory) / "clean.jsonl", Path(directory) / "fog.jsonl"
            row = dict(clip_id='a', sample_id=0, seed=42, model='test', temperature=.8,
                       log_prob=None, trajectory=[[0, 0, 0]] * 64, reasoning_text='test',
                       runtime_s=1, perturbation=None)
            clean.write_text(''.join(json.dumps(dict(row, sample_id=i)) + '\n' for i in range(8)))
            row['clip_id'] = 'b'
            fog.write_text(''.join(json.dumps(dict(row, sample_id=i)) + '\n' for i in range(8)))
            with self.assertRaisesRegex(ValueError, "Output clip IDs"):
                compare(clean, fog, ["a"], condition="fog")


if __name__ == "__main__":
    unittest.main()
