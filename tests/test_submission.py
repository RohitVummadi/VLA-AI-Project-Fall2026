"""Synthetic evidence tests; never delivered as measured GPU results."""
import json
from pathlib import Path
import tempfile
import unittest
from helpers import benchmark_fixture
from sampling.benchmark import main as benchmark
from scripts.finalize_submission import validate, finalize, EXPECTED_SETTINGS

class SubmissionTests(unittest.TestCase):
    def build(self, root):
        run=root/'run'; bench=run/'benchmark_off';bench.mkdir(parents=True)
        ids=[f'fixture-{i}' for i in range(10)]
        for k in [1,4,8,16]:
            for repeat in range(3):
                path=benchmark_fixture(bench,k,repeat,ids)
                record=json.loads(path.with_suffix('.run.json').read_text())
                record['settings'].update(EXPECTED_SETTINGS)
                path.with_suffix('.run.json').write_text(json.dumps(record))
                rows=[json.loads(s) for s in path.read_text().splitlines()]
                for row in rows: row['model']='nvidia/Alpamayo-1.5-10B'
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        benchmark(['--aggregate-only','--output-dir',str(bench),'--repeats','3'])
        import shutil
        for suffix in ['.jsonl','.run.json','.metrics.jsonl','.errors.jsonl']:
            shutil.copyfile(bench/('k16_r0'+suffix),run/('model1.5_10clips'+suffix))
        for name,text in {'job-exit.txt':'exit_code=0','stock-inference.log':'minADE: 0.4 meters\n',
                          'test_inference_sdpa.provenance.json':'{}','environment.json':'{"status":"verified"}',
                          'upstream-commit.txt':'fixture-source','nvidia-smi.txt':'H100 fixture',
                          'cpu-tests.log':'Ran 35 tests in 1s\n\nOK\n'}.items():
            (run/name).write_text(text)
        return run,ids

    def test_recomputes_evidence_and_does_not_multiply_k_again(self):
        with tempfile.TemporaryDirectory() as d:
            run,ids=self.build(Path(d))
            errors,summary,groups,_=validate(run,'42|COMPLETED|0:0|','42',ids)
            self.assertEqual(errors,[])
            self.assertEqual(len(groups),160)
            self.assertEqual(summary[-1]['projected_inference_gpu_hours'],13)
            (run/'benchmark_off/k8_r2.errors.jsonl').write_text('{"fixture":"failure"}')
            errors,*_=validate(run,'42|COMPLETED|0:0|','42',ids)
            self.assertTrue(any('K=8' in e for e in errors))

    def test_exit_zero_cannot_hide_missing_results_or_failed_slurm(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'run').mkdir();(root/'run/job-exit.txt').write_text('exit_code=0')
            (root/'slurm-accounting.txt').write_text('42|FAILED|1:0|')
            status=finalize(root,root.parent/(root.name+'-final'),'42')
            output=root.parent/(root.name+'-final')
            try:
                self.assertEqual(status,'BLOCKED')
                self.assertFalse(json.loads((output/'status.json').read_text())['other_team_sections_complete'])
                self.assertIn('Unavailable',(output/'REPORT.md').read_text())
            finally:
                import shutil;shutil.rmtree(output)

    def test_tampered_summary_or_slurm_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            run,ids=self.build(Path(d))
            path=run/'benchmark_off/summary.json';data=json.loads(path.read_text())
            data[-1]['mean_inference_s_per_clip']=1;path.write_text(json.dumps(data))
            errors,*_=validate(run,'42|FAILED|1:0|','42',ids)
            self.assertTrue(any('Slurm' in e for e in errors))
            self.assertTrue(any('K=16' in e for e in errors))

    def test_complete_handoff_generates_measured_report_and_three_examples(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); download=root/'download';download.mkdir()
            run,ids=self.build(download)
            (download/'slurm-accounting.txt').write_text('42|COMPLETED|0:0|')
            (root/'configs').mkdir();(root/'configs/ten_clips.txt').write_text('\n'.join(ids))
            with patch('scripts.finalize_submission.ROOT',root):
                status=finalize(download,root/'handoff','42')
            self.assertEqual(status,'READY')
            self.assertEqual(len(list((root/'handoff/examples').glob('*.png'))),3)
            report=(root/'handoff/REPORT.md').read_text()
            self.assertIn('13.000000 GPU-hours',report)
            self.assertIn('not the combined team submission',report)
            self.assertTrue((root/'handoff/MANIFEST.json').exists())
