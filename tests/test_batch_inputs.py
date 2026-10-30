"""Check batch input gating before any GPU job or inference can be launched."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'scripts/palmetto_gpu.sbatch'
PREPARE_CLIPS = SCRIPT.read_text().split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]


class BatchInputTests(unittest.TestCase):
    def prepare(self, directory, count, stage):
        directory = Path(directory)
        source = directory/'input.txt'
        source.write_text(''.join(f'fixture-{i}\n' for i in range(count)))
        dest = directory/'run'; dest.mkdir()
        env = dict(os.environ,PYTHONPATH=str(ROOT))
        result = subprocess.run([sys.executable,'-',str(source),str(dest),stage],input=PREPARE_CLIPS,
                                text=True,capture_output=True,env=env)
        return result,source,dest

    def test_smoke_accepts_one_clip(self):
        with tempfile.TemporaryDirectory() as d:
            result,source,dest = self.prepare(d,1,'smoke')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual((dest/'first_clip.txt').read_text(),'fixture-0\n')
            provenance = json.loads((dest/'clip_list_source.json').read_text())
            self.assertEqual(provenance['source_sha256'],hashlib.sha256(source.read_bytes()).hexdigest())

    def test_non_smoke_requires_ten(self):
        for stage in ['samples','benchmark','full']:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as d:
                result,source,dest = self.prepare(d,1,stage)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('Exactly ten',result.stderr)
                self.assertEqual(list(dest.iterdir()),[])

    def test_full_list_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            result,source,dest = self.prepare(d,10,'full')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual((dest/'requested_clips.txt').read_text(),source.read_text())

if __name__ == '__main__':
    unittest.main()
