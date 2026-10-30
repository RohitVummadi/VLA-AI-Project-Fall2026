import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from helpers import fixture_row, benchmark_fixture
from sampling.common import validate_row, summarize
from sampling.audit import audit, compare
from sampling.benchmark import main as benchmark, load_observations
from sampling.sample import main, parser, validate_args

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('access_check', ROOT/'scripts/verify_hf_access.py')
access_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(access_check)


class ContractTests(unittest.TestCase):
    def test_reject_invalid_fields(self):
        for field, value in [('clip_id',''), ('model', None), ('sample_id',True), ('sample_id',-1),
                             ('seed',1.5), ('temperature',True), ('temperature',float('inf')),
                             ('runtime_s',float('nan')), ('runtime_s',-1), ('reasoning_text','  '),
                             ('trajectory',[0]*64), ('log_prob','unknown')]:
            with self.subTest(field=field, value=value):
                row = fixture_row(); row[field] = value
                with self.assertRaises(ValueError):
                    validate_row(row)
        for obj in [None, [], 'row']:
            with self.assertRaises(ValueError): validate_row(obj)

    def test_cli_invalid_seed_and_output(self):
        for extra in [['--seed','-1'], ['--seed',str(2**32)], ['--output','x.run.json'],
                      ['--top-p','nan'], ['--top-p','inf']]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_args(parser().parse_args(['--output','x.jsonl',*extra]))

    def test_mixed_settings_and_expected_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'run.jsonl'
            r, s = fixture_row('a'), fixture_row('b')
            path.write_text(json.dumps(r)+'\n'+json.dumps(s)+'\n')
            self.assertEqual(len(audit(path,1,2,['a','b'])),2)
            with self.assertRaises(ValueError): audit(path,1,2,['a','wrong'])
            s['model'] = 'different'
            path.write_text(json.dumps(r)+'\n'+json.dumps(s)+'\n')
            with self.assertRaises(ValueError): audit(path,1,2)

    def test_compare_changed_seed_is_reported(self):
        r = fixture_row(); s = copy.deepcopy(r); s['seed'] += 1
        result = compare({('a',0):r},{('a',0):s})
        self.assertFalse(result['same_recorded_settings'])
        self.assertEqual(result['changed_settings'],['seed'])
        with self.assertRaises(ValueError): compare({}, {})

    def test_summary_invalid_metrics(self):
        valid = dict(inference_s=1,end_to_end_s=2,peak_allocated_bytes=3,peak_reserved_bytes=4)
        for field, value in [('end_to_end_s',float('nan')), ('end_to_end_s',0),
                             ('peak_allocated_bytes',-1), ('peak_reserved_bytes',2)]:
            m = dict(valid); m[field] = value
            with self.assertRaises(ValueError): summarize([m])


class BookkeepingTests(unittest.TestCase):
    def test_existing_sidecars_preserved_without_empty_output(self):
        with tempfile.TemporaryDirectory() as d, patch('sampling.sample.Runner') as runner:
            output = Path(d)/'result.jsonl'
            for suffix in ['.metrics.jsonl','.errors.jsonl','.run.json']:
                sidecar = output.with_suffix(suffix); sidecar.write_text('existing')
                self.assertEqual(main(['--clip-ids','a','--output',str(output)]),1)
                self.assertEqual(sidecar.read_text(),'existing')
                self.assertFalse(output.exists())
                sidecar.unlink()
            runner.assert_not_called()

    def test_initialization_failure_gets_manifest(self):
        with tempfile.TemporaryDirectory() as d, patch('sampling.sample.Runner', side_effect=RuntimeError('fixture')):
            output = Path(d)/'result.jsonl'
            self.assertEqual(main(['--clip-ids','a','--output',str(output)]),1)
            record = json.loads(output.with_suffix('.run.json').read_text())
            self.assertEqual(record['status'],'failed')
            self.assertEqual(record['error_type'],'RuntimeError')
            self.assertEqual(record['successful_clips'],0)
            self.assertIn('finished_utc',record)

    def test_partial_and_interrupt_get_manifest(self):
        class FakeRunner:
            model_load_s = 0
            metadata = {}
            def __init__(self,a): pass
            def run_clip(self,clip,seed,warmup):
                if clip == 'interrupt': raise KeyboardInterrupt()
                if clip == 'bad': raise RuntimeError('fixture')
                r = fixture_row(clip); r['seed'] = seed
                return [r],dict(inference_s=2)
        with tempfile.TemporaryDirectory() as d, patch('sampling.sample.Runner',FakeRunner):
            output = Path(d)/'partial.jsonl'
            self.assertEqual(main(['--clip-ids','a','bad','--output',str(output)]),1)
            record = json.loads(output.with_suffix('.run.json').read_text())
            self.assertEqual((record['status'],record['successful_clips'],record['failures']),('failed',1,1))
            output = Path(d)/'interrupted.jsonl'
            with self.assertRaises(KeyboardInterrupt):
                main(['--clip-ids','interrupt','--output',str(output)])
            self.assertEqual(json.loads(output.with_suffix('.run.json').read_text())['status'],'interrupted')

    def test_wrong_k_never_written(self):
        class FakeRunner:
            model_load_s = 0
            metadata = {}
            def __init__(self,a): pass
            def run_clip(self,*args): return [fixture_row('a')],dict(inference_s=2)
        with tempfile.TemporaryDirectory() as d, patch('sampling.sample.Runner',FakeRunner):
            path = Path(d)/'wrong.jsonl'
            self.assertEqual(main(['--clip-ids','a','--k','4','--output',str(path)]),1)
            self.assertEqual(path.read_text(),'')


class BenchmarkTests(unittest.TestCase):
    def test_partial_metric_or_failed_run_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for failure in ['missing_metric','duplicate_metric','failed','wrong_runtime','error_sidecar']:
                with self.subTest(failure=failure):
                    path = benchmark_fixture(d,4)
                    metrics = path.with_suffix('.metrics.jsonl')
                    rows = metrics.read_text().splitlines()
                    if failure == 'missing_metric': metrics.write_text(rows[0]+'\n')
                    if failure == 'duplicate_metric': metrics.write_text(rows[0]+'\n'+rows[0]+'\n')
                    if failure == 'failed':
                        p = path.with_suffix('.run.json'); r = json.loads(p.read_text()); r['status']='failed'; p.write_text(json.dumps(r))
                    if failure == 'wrong_runtime':
                        r = json.loads(rows[0]); r['inference_s']=20; metrics.write_text(json.dumps(r)+'\n'+rows[1]+'\n')
                    if failure == 'error_sidecar': path.with_suffix('.errors.jsonl').write_text('{}\n')
                    with self.assertRaises(ValueError): load_observations(path,4)

    def test_changed_clip_set_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            benchmark_fixture(d,1,clips=['a','b'])
            benchmark_fixture(d,4,clips=['a','c'])
            with self.assertRaises(ValueError):
                benchmark(['--aggregate-only','--output-dir',d,'--repeats','1','--ks','1','4'])
            self.assertFalse((Path(d)/'summary.json').exists())

    def test_forwarded_control_cannot_override(self):
        for extra in [['--k=4'], ['--output=elsewhere'], ['-K16'], ['--warmup=0']]:
            with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
                benchmark(['--output-dir',d,'--',*extra])


class AccessTests(unittest.TestCase):
    def test_auth_check_required_before_download(self):
        calls = []
        class API:
            def whoami(self): return {'not_logged':'do not serialize this'}
            def auth_check(self,**kw):
                calls.append(('auth',kw['repo_id']))
                if kw['repo_type']=='dataset': raise PermissionError('secret fixture not printed')
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'config.json'; f.write_text('{}')
            def download(**kw):
                calls.append(('download',kw['repo_id']))
                self.assertTrue(kw['token'])
                self.assertEqual(kw['revision'],'pinned-sha')
                return str(f)
            records = access_check.check_access(API(),download,
                lambda *a,**k: SimpleNamespace(size=2,commit_hash='pinned-sha'),
                lambda repo,**kw: 'https://huggingface.co/'+repo)
            self.assertEqual([r['status'] for r in records],['accepted','accepted','accepted','failed'])
            self.assertEqual(len([x for x in calls if x[0]=='download']),3)
            self.assertNotIn('secret',json.dumps(records))
            self.assertNotIn('not_logged',json.dumps(records))

    def test_oversized_and_unknown_files_never_downloaded(self):
        api = SimpleNamespace(whoami=lambda: {},auth_check=lambda **kw: None)
        for size in [None,access_check.MAX_BYTES+1,-1]:
            with self.subTest(size=size):
                with patch('builtins.print'):
                    download = unittest.mock.Mock()
                    records = access_check.check_access(api,download,
                        lambda *a,**kw:SimpleNamespace(size=size,commit_hash='sha'),lambda *a,**kw:'url')
                download.assert_not_called()
                self.assertTrue(all(r['status']=='failed' for r in records))

class BenchmarkProvenanceTests(unittest.TestCase):
    def test_changed_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for k in [1,4]:
                path = benchmark_fixture(d,k)
                record_path = path.with_suffix('.run.json')
                record = json.loads(record_path.read_text())
                record['sampling_python_source_sha256'] = f'changed-at-k{k}'
                record_path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'changed'):
                benchmark(['--aggregate-only','--output-dir',d,'--repeats','1','--ks','1','4'])

    def test_existing_later_k_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as d, patch('sampling.benchmark.subprocess.run') as launch:
            benchmark_fixture(d,16)
            with self.assertRaises(FileExistsError):
                benchmark(['--output-dir',d])
            launch.assert_not_called()

if __name__ == '__main__':
    unittest.main()
