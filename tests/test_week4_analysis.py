import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.evaluate_week4 import analyze


class AnalysisTests(unittest.TestCase):
    def test_missing_runs_remain_incomplete_without_substitute(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'analysis'
            with patch('scripts.evaluate_week4.subprocess.run',side_effect=FileNotFoundError):
                result=analyze(Path(directory)/'missing',Path(directory)/'missing-gt',output)
            self.assertEqual(result['status'],'incomplete')
            self.assertEqual(result['completed'],[])
            self.assertEqual(len(result['unavailable']),11)
            self.assertEqual(json.loads((output/'go_nogo.json').read_text())['status'],'INCOMPLETE_SWEEP')
