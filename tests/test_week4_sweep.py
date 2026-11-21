"""Check sweep commands with synthetic manifests; never invoke a model."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from scripts.run_week4_sweep import configurations, check_execution_host, run_sweep, reuse_complete


class SweepTests(unittest.TestCase):
    def test_continue_accounts_for_every_clip_without_marking_failure_complete(self):
        calls=[]
        def runner(command,**kwargs):
            calls.append(command)
            output=Path(command[command.index('--output')+1])
            output.with_suffix('.run.json').write_text(json.dumps(dict(status='failed',requested_clips=300,
                successful_clips=299,failures=1)))
            raise subprocess.CalledProcessError(1,command)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);dev,pin=self.inputs(root)
            result=run_sweep('1',root/'new',dev,pin,runner,max_generation_length=512,continue_on_error=True)
            self.assertEqual(result['status'],'incomplete');self.assertEqual(result['completed'],[])
            self.assertEqual(len(result['failed']),4);self.assertEqual(len(calls),4)
            self.assertTrue(all('--continue-on-error' in c for c in calls))
            self.assertTrue(all(c[c.index('--max-generation-length')+1]=='512' for c in calls))

    def test_reuse_checks_completion_settings_and_preserves_originals(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old=root/'old.jsonl';new=root/'new.jsonl'
            self.assertFalse(reuse_complete(old,new,['clip'],dict(k=1),'pin','model'))
            old.with_suffix('.run.json').write_text('{"status":"running"}')
            self.assertFalse(reuse_complete(old,new,['clip'],dict(k=1),'pin','model'))
            for suffix in ('.jsonl','.metrics.jsonl','.errors.jsonl'):old.with_suffix(suffix).write_text('')
            old.with_suffix('.run.json').write_text('{"status":"complete"}')
            record=dict(clip_ids=['clip'],settings=dict(k=1,temperature=.6),dataset_revision='pin',
                        model_revision_resolved='model',sampling_python_source_sha256='hash')
            with patch('sampling.benchmark.load_observations',return_value=(record,[])),patch('sampling.sample.source_digest',return_value='hash'):
                with self.assertRaisesRegex(ValueError,'incompatible'):
                    reuse_complete(old,new,['clip'],dict(k=1,temperature=.8),'pin','model')
                self.assertFalse(new.exists())
                self.assertTrue(reuse_complete(old,new,['clip'],dict(k=1,temperature=.6),'pin','model'))
            self.assertTrue(new.is_symlink());self.assertEqual(new.resolve(),old.resolve())
    def inputs(self, root):
        dev, pin = root / "dev.csv", root / "revision.txt"
        dev.write_text("clip_id,t0_us\n" + "".join(f"clip-{i},5100000\n" for i in range(300)))
        pin.write_text("a" * 40 + "\n")
        return dev, pin

    def test_nine_configs_and_pinned_commands(self):
        expected = [("k1_t06", 1, .6), ("k16_t06", 16, .6),
                    ("k16_t08", 16, .8), ("k16_t10", 16, 1.)]
        self.assertEqual(configurations("1"), expected)
        self.assertEqual(configurations("1.5"), expected + [("k32_t10", 32, 1.)])
        self.assertEqual(len(configurations("1")) + len(configurations("1.5")), 9)
        calls = []
        def runner(command, **kwargs):
            calls.append(command)
            self.assertTrue(kwargs["check"])
            output = Path(command[command.index("--output") + 1])
            output.with_suffix(".run.json").write_text(json.dumps(dict(
                status="complete", successful_clips=300, requested_clips=300, failures=0)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev, pin = self.inputs(root)
            result = run_sweep("1.5", root / "new", dev, pin, runner)
            self.assertEqual((result["status"], len(result["completed"])), ("complete", 5))
            for command in calls:
                self.assertEqual(command[0], sys.executable)
                self.assertNotIn("--cuda-graph", command)
                for option, value in (("--dataset-revision", "a" * 40), ("--seed", "42"),
                                      ("--top-p", "0.98"), ("--warmup", "1")):
                    self.assertEqual(command[command.index(option) + 1], value)
            with self.assertRaises(FileExistsError):
                run_sweep("1.5", root / "new", dev, pin, runner)

    def test_first_failure_stops_and_marks_incomplete(self):
        calls = []
        def runner(command, **kwargs):
            calls.append(command)
            raise subprocess.CalledProcessError(1, command)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev, pin = self.inputs(root)
            with self.assertRaises(subprocess.CalledProcessError):
                run_sweep("1", root / "new", dev, pin, runner)
            status = json.loads((root / "new/sweep_status.json").read_text())
            self.assertEqual((status["status"], status["completed"], len(calls)), ("failed", [], 1))

    def test_zero_exit_with_partial_run_is_rejected(self):
        def runner(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.with_suffix(".run.json").write_text('{"status":"failed"}')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev, pin = self.inputs(root)
            with self.assertRaises(ValueError):
                run_sweep("1", root / "new", dev, pin, runner)
            self.assertEqual(json.loads((root / "new/sweep_status.json").read_text())["status"], "failed")

    def test_bad_manifests_and_pin_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev, pin = self.inputs(root)
            pin.write_text("invalid")
            with self.assertRaises(ValueError):
                run_sweep("1", root / "new", dev, pin)
            self.assertFalse((root / "new").exists())
            pin.write_text("a" * 40)
            dev.write_text("clip_id,t0_us\na,5100000\n")
            with self.assertRaises(ValueError):
                run_sweep("1", root / "new", dev, pin)

    def test_refuse_local_and_login_hosts(self):
        with patch.dict("os.environ", {}, clear=True), patch("socket.gethostname", return_value="compute"):
            with self.assertRaises(RuntimeError):
                check_execution_host()
        with patch.dict("os.environ", {"SLURM_JOB_ID": "1"}), patch("socket.gethostname", return_value="palmetto-login"):
            with self.assertRaises(RuntimeError):
                check_execution_host()
        with patch.dict("os.environ", {"SLURM_JOB_ID": "1"}), patch("socket.gethostname", return_value="nodeai01"):
            check_execution_host()


if __name__ == "__main__":
    unittest.main()
