"""Regression checks for seed replay, output lifetime and comparison provenance."""
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref
try:
    import numpy as np
except ImportError:
    np = None
from sampling.sample import main, seed_all
from sampling.audit import compare
from test_cpu import row


class ReviewTests(unittest.TestCase):
    @unittest.skipIf(np is None, 'NumPy required for seed replay')
    def test_seed_all_replays_host_rngs_and_requests_strict_algorithms(self):
        calls = []
        torch = SimpleNamespace(manual_seed=lambda seed: calls.append(('cpu', seed)),
            cuda=SimpleNamespace(manual_seed_all=lambda seed: calls.append(('cuda', seed))),
            backends=SimpleNamespace(cudnn=SimpleNamespace()),
            use_deterministic_algorithms=lambda enabled: calls.append(('strict', enabled)))
        seed_all(123, torch, np, strict=True)
        first = (random.random(), np.random.random())
        seed_all(123, torch, np, strict=True)
        self.assertEqual(first, (random.random(), np.random.random()))
        seed_all(124, torch, np)
        self.assertNotEqual(first, (random.random(), np.random.random()))
        self.assertIn(('cpu',123),calls)
        self.assertIn(('cuda',123),calls)
        self.assertIn(('strict',True),calls)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertTrue(torch.backends.cudnn.deterministic)

    def test_prior_clip_rows_released_before_next_inference(self):
        class Rows(list): pass
        refs = []
        class FakeRunner:
            model_load_s = 0
            metadata = {}
            def __init__(self, args): pass
            def run_clip(self, clip, seed, warmup):
                if refs:
                    self_ref = refs[-1]()
                    if self_ref is not None:
                        raise AssertionError('Previous clip tensors still retained by output rows')
                r = row(); r.update(clip_id=clip, seed=seed)
                rows = Rows([r]); refs.append(weakref.ref(rows))
                return rows, dict(clip_id=clip, k=1, seed=seed, inference_s=2)
        with tempfile.TemporaryDirectory() as d, patch('sampling.sample.Runner', FakeRunner):
            output = Path(d)/'samples.jsonl'
            self.assertEqual(main(['--clip-ids','first','second','--output',str(output)]),0)
            self.assertEqual(len(output.read_text().splitlines()),2)
            self.assertEqual(json.loads(output.with_suffix('.run.json').read_text())['status'],'complete')

    def test_compare_detects_changed_generation_limit_and_source(self):
        first = row(); second = row()
        first.update(max_generation_length=256, upstream_python_source_sha256='old')
        second.update(max_generation_length=512, upstream_python_source_sha256='new')
        result = compare({('fixture',0):first}, {('fixture',0):second})
        self.assertFalse(result['same_recorded_settings'])
        self.assertEqual(result['changed_settings'],['max_generation_length','upstream_python_source_sha256'])
