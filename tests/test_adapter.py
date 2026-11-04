"""Exercise adapter wiring with synthetic arrays, never real model inference."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
try:
    import numpy as np
except ImportError:
    np = None
from sampling.sample import Runner, parser, validate_args
from sampling.common import encode_row
from sampling.common import clip_seed


@unittest.skipIf(np is None, 'NumPy required for adapter contract tests')
class AdapterTests(unittest.TestCase):
    def make_runner(self, model='1.5', graph=False):
        self.calls = []
        calls = self.calls
        cuda = SimpleNamespace(is_available=lambda: True, synchronize=lambda: calls.append(('sync',)),
            manual_seed_all=lambda seed: calls.append(('cuda_seed',seed)),
            reset_peak_memory_stats=lambda: calls.append(('reset_peak',)),
            max_memory_allocated=lambda: 100, max_memory_reserved=lambda: 200,
            get_device_name=lambda: 'fixture-GPU')
        torch = SimpleNamespace(cuda=cuda, manual_seed=lambda seed: None,
            backends=SimpleNamespace(cudnn=SimpleNamespace()),
            use_deterministic_algorithms=lambda value:None, bfloat16='bf16',
            inference_mode=nullcontext, autocast=lambda *a,**kw:nullcontext(),
            __version__='fixture-version', version=SimpleNamespace(cuda='fixture-cuda'))
        class Config:
            @classmethod
            def from_pretrained(cls, source, **kw):
                calls.append(('load_config',source,kw))
                return SimpleNamespace(attn_implementation='flash_attention_2',_commit_hash='fixture-model-revision')
        class Model:
            config_class = Config
            tokenizer = 'fixture tokenizer'
            diffusion_expert_cuda_graph_stats = None
            @classmethod
            def from_pretrained(cls, source, **kw):
                calls.append(('load_model',source,kw))
                if model == '1' and 'attn_implementation' in kw:
                    raise ValueError('Original outer R1 model does not advertise HF SDPA support')
                instance = cls(); instance.config = kw['config']; return instance
            def to(self,device): return self
            def eval(self): return self
            def enable_diffusion_expert_cuda_graph(self,**kw):
                calls.append(('graph',kw)); self.diffusion_expert_cuda_graph_stats={'fixture':1}
            def sample_trajectories_from_data_with_vlm_rollout(self,**kw):
                calls.append(('infer',kw))
                k = kw['num_traj_samples']
                xyz = np.zeros((1,1,k,64,3))
                for i in range(k): xyz[0,0,i,:,0] = i+np.arange(64)/10
                rot = np.broadcast_to(np.eye(3),(1,1,k,64,3,3)).copy()
                cot = np.array([f'fixture reasoning {i}' for i in range(k)]).reshape((1,1,k))
                return xyz,rot,{'cot':cot}
        def load(clip,**kw):
            calls.append(('load_clip',clip,kw))
            return dict(image_frames=SimpleNamespace(flatten=lambda *a:'frames'), camera_indices=[0,1,2,6],
                ego_history_xyz='history-xyz',ego_history_rot='history-rot',ego_future_xyz='MUST NOT LEAK')
        def message(*args,**kw):
            calls.append(('message',args,kw)); return 'messages'
        def template(*args,**kw):
            calls.append(('template',args,kw)); return {'input_ids':'fixture tokens'}
        helper = SimpleNamespace(create_message=message,
            get_processor=lambda tokenizer:SimpleNamespace(apply_chat_template=template),
            to_device=lambda data,device:data)
        dataset = SimpleNamespace(PhysicalAIAVDatasetInterface=lambda **kw:SimpleNamespace(revision='fixture-data-revision'))
        def imports(name):
            if name.endswith('.helper'): return helper
            if name.endswith('.load_physical_aiavdataset'): return SimpleNamespace(load_physical_aiavdataset=load)
            return SimpleNamespace(Alpamayo1_5=Model,AlpamayoR1=Model)
        args = validate_args(parser().parse_args(['--clip-ids','fixture','--k','4','--model',model,
            '--output','fixture.jsonl', '--model-revision','fixture-tag',
            *(['--cuda-graph'] if graph else [])]))
        with patch.dict(sys.modules,{'torch':torch,'physical_ai_av':dataset}), \
             patch('sampling.sample.socket.gethostname',return_value='fixture-compute'), \
             patch('sampling.sample.importlib.import_module',side_effect=imports):
            runner = Runner(args)
        return runner

    def test_both_models_input_contract_and_attention(self):
        for model in ['1.5','1']:
            with self.subTest(model=model):
                runner = self.make_runner(model)
                rows,metrics = runner.run_clip('fixture',123,warmup=1)
                self.assertEqual(len(rows),4)
                for i,r in enumerate(rows):
                    self.assertEqual(r['reasoning_text'],f'fixture reasoning {i}')
                    self.assertEqual(r['trajectory'][0,0],i)
                    self.assertEqual(r['seed'],123)
                    encode_row(r)
                infer_calls = [c[1] for c in self.calls if c[0]=='infer']
                self.assertEqual(len(infer_calls),2)
                self.assertEqual(set(infer_calls[0]['data']),{'tokenized_data','ego_history_xyz','ego_history_rot'})
                self.assertNotIn('MUST NOT LEAK',repr(infer_calls))
                self.assertEqual(infer_calls[0]['num_traj_sets'],1)
                load = next(c for c in self.calls if c[0]=='load_model')
                self.assertEqual(load[2]['config'].attn_implementation,'sdpa')
                if model == '1.5':
                    self.assertEqual(load[2]['attn_implementation'],'sdpa')
                else:
                    self.assertNotIn('attn_implementation',load[2])
                self.assertEqual(metrics['warmup_calls'],1)
                self.assertGreaterEqual(metrics['warmup_s'],0)
                self.assertIn('excludes_startup_warmup_serialization',metrics['timing_scope'])
                self.assertEqual(metrics['peak_allocated_bytes'],100)
                self.assertEqual(metrics['peak_reserved_bytes'],200)
                message = next(c for c in self.calls if c[0]=='message')
                self.assertEqual('camera_indices' in message[2],model=='1.5')
                reset = next(i for i,c in enumerate(self.calls) if c[0]=='reset_peak')
                inferences = [i for i,c in enumerate(self.calls) if c[0]=='infer']
                self.assertLess(inferences[0],reset)
                self.assertLess(reset,inferences[1])

    def test_graph_configuration_and_bad_rotations(self):
        runner = self.make_runner(graph=True)
        self.assertIn(('graph',{'max_batch_size':4,'max_graphs':4}),self.calls)
        rows,metrics = runner.run_clip('fixture',123)
        self.assertEqual(metrics['cuda_graph_stats'],{'fixture':1})
        with patch.object(runner.model,'sample_trajectories_from_data_with_vlm_rollout',
                return_value=(np.zeros((1,1,4,64,3)),np.zeros((1,1,4,63,3,3)),
                              {'cot':np.array(['r']*4).reshape(1,1,4)})):
            with self.assertRaisesRegex(ValueError,'rotation shape'):
                runner.run_clip('fixture',123)

    def test_corrupted_run_records_condition_and_uses_adapter(self):
        runner = self.make_runner()
        runner.a.perturbation = 'darkening'
        runner.a.severity = 2
        runner.a.perturb_seed = 4420
        changed = SimpleNamespace(flatten=lambda *args: 'changed-frames')
        with patch('sampling.perturb_adapter.perturb_image_frames', return_value=changed) as adapter:
            rows, metrics = runner.run_clip('fixture', 123)
        self.assertEqual(adapter.call_args.args[2:], ('darkening', 2, clip_seed(4420, 'fixture')))
        self.assertEqual(rows[0]['perturbation']['value'], 0.35)
        self.assertEqual(rows[0]['perturbation']['seed'], clip_seed(4420, 'fixture'))
        self.assertEqual(metrics['perturbation'], rows[0]['perturbation'])
        message = next(c for c in self.calls if c[0]=='message')
        self.assertEqual(message[2]['frames'], 'changed-frames')


class HostGuardTests(unittest.TestCase):
    def test_login_host_rejected_before_model_import(self):
        args = parser().parse_args(['--clip-ids','fixture','--output','fixture.jsonl'])
        with patch('sampling.sample.socket.gethostname',return_value='vm-slurm-p-login02'), \
             patch.dict(sys.modules,{'torch':None}):
            with self.assertRaisesRegex(RuntimeError,'login hosts'):
                Runner(args)

if __name__ == '__main__':
    unittest.main()
