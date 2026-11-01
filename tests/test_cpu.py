import json
from pathlib import Path
import tempfile
import unittest
from sampling.common import clip_seed, encode_row, native, read_clips, summarize
from sampling.sample import parser, validate_args
from sampling.plot_examples import trajectory_svg, main as plot
from sampling.benchmark import main as benchmark
from helpers import benchmark_fixture


def row():
    return dict(clip_id='fixture', sample_id=0, model='fixture-only', temperature=0.6,
                seed=42, reasoning_text='<test & fixture>', trajectory=[[float(i), 0., 0.] for i in range(64)],
                log_prob=None, runtime_s=2.0, perturbation=None)


class Tests(unittest.TestCase):
    def test_cli(self):
        a = validate_args(parser().parse_args(['--clip-ids','a','b','--k','16','--output','x.jsonl']))
        self.assertEqual(read_clips(a), ['a','b'])
        self.assertEqual(a.k, 16)
        for flag, value in [('--temperature','0'),('--top-p','2'),('--temperature','nan')]:
            with self.assertRaises(ValueError):
                validate_args(parser().parse_args(['--output','x.jsonl',flag,value]))
        with self.assertRaises(SystemExit):
            parser().parse_args(['--output','x.jsonl','--k','0'])

    def test_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'clips.json'
            p.write_text('["a","b"]')
            self.assertEqual(read_clips(parser().parse_args(['--output','x.jsonl','--clip-ids-file',str(p)])), ['a','b'])
            p.write_text('["a","a"]')
            with self.assertRaises(ValueError):
                read_clips(parser().parse_args(['--output','x.jsonl','--clip-ids-file',str(p)]))

    def test_json(self):
        r = row()
        self.assertEqual(json.loads(encode_row(r)), r)
        r['trajectory'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            encode_row(r)
        r = row(); r['trajectory'].pop()
        with self.assertRaises(ValueError):
            encode_row(r)
        class Array:
            def tolist(self): return [1.0, 2.0]
        self.assertEqual(native({'x':Array()}), {'x':[1.0,2.0]})

    def test_seed(self):
        self.assertEqual(clip_seed(42,'a'), clip_seed(42,'a'))
        self.assertNotEqual(clip_seed(42,'a'), clip_seed(42,'b'))

    def test_bookkeeping(self):
        m = [dict(inference_s=36, end_to_end_s=72, peak_allocated_bytes=5, peak_reserved_bytes=8)]
        s = summarize(m)
        self.assertEqual(s['projected_inference_gpu_hours'],13)
        self.assertEqual(s['projected_end_to_end_gpu_hours'],26)
        with self.assertRaises(ValueError): summarize([])

    @unittest.skipUnless(__import__('importlib').util.find_spec('matplotlib'), 'Matplotlib required for plot tests')
    def test_plot(self):
        svg = trajectory_svg(row())
        self.assertIn('<svg',svg)
        self.assertIn('<path',svg)
        self.assertIn('Ego x (forward, m)',svg)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.jsonl'
            r=row(); s=row(); s['clip_id']='second'
            p.write_text(encode_row(r)+encode_row(s))
            plot([str(p),'--output-dir',str(Path(d)/'plots'),'--count','2'])
            content=(Path(d)/'plots/examples.html').read_text()
            self.assertIn('&lt;test &amp; fixture&gt;',content)

    def test_aggregate(self):
        with tempfile.TemporaryDirectory() as d:
            for k in [1,4,8,16]:
                benchmark_fixture(d, k)
            benchmark(['--aggregate-only','--output-dir',d,'--repeats','1'])
            self.assertEqual(len(json.loads((Path(d)/'summary.json').read_text())),4)
            self.assertTrue((Path(d)/'summary.csv').exists())


class RunTests(unittest.TestCase):
    def test_audit(self):
        from sampling.audit import audit, compare
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.jsonl'; r=row()
            p.write_text(encode_row(r))
            groups=audit(p,1,1)
            self.assertTrue(compare(groups,groups)['exact_xyz_replay'])
            with self.assertRaises(ValueError): audit(p,2,1)
            p.write_text(encode_row(r)*2)
            with self.assertRaises(ValueError): audit(p,1,1)

    def test_sample_main_success_and_failure(self):
        from unittest.mock import patch
        from sampling.sample import main
        class FakeRunner:
            def __init__(self,a): self.model_load_s=0; self.metadata={}
            def run_clip(self,clip,seed,warmup):
                if clip=='bad': raise ValueError('fixture error')
                r=row(); r['clip_id']=clip; r['seed']=seed
                return [r],dict(clip_id=clip,k=1,inference_s=2)
        with tempfile.TemporaryDirectory() as d, patch('sampling.sample.Runner',FakeRunner):
            out=Path(d)/'result.jsonl'
            self.assertEqual(main(['--clip-ids','a','bad','b','--continue-on-error','--output',str(out)]),1)
            self.assertEqual(len(out.read_text().splitlines()),2)
            self.assertEqual(len(out.with_suffix('.errors.jsonl').read_text().splitlines()),1)
            self.assertEqual(json.loads(out.with_suffix('.run.json').read_text())['failures'],1)
            original=out.read_text()
            self.assertEqual(main(['--clip-ids','a','--output',str(out)]),1)
            self.assertEqual(out.read_text(),original)

if __name__ == '__main__':
    unittest.main()
