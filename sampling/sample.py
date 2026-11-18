"""Sample paired reasoning and 64-waypoint ego trajectories with official APIs.

Run `python -m sampling.sample --help` from the package root using the matching
NVIDIA environment. CUDA is required. IDs are literal values in --clip-ids;
use --clip-ids-file for a text/JSON manifest. Output paths are exclusive-create.
Every sample records the joint K-call latency, not per-sample latency. Sidecars
contain one measurement per clip, errors, and complete/failed run provenance.
"""
import argparse
import importlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
import socket
import hashlib
import platform
from importlib.metadata import version, PackageNotFoundError
from contextlib import ExitStack
from datetime import datetime, timezone
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sampling.common import clip_seed, encode_row, read_clips

MODELS = {'1.5': ('alpamayo1_5', 'Alpamayo1_5', 'nvidia/Alpamayo-1.5-10B'),
          '1': ('alpamayo_r1', 'AlpamayoR1', 'nvidia/Alpamayo-R1-10B')}


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip-ids', nargs='+', help='Literal official dataset clip IDs')
    p.add_argument('--clip-ids-file', help='Text (one ID/line) or JSON list')
    p.add_argument('--model', choices=list(MODELS) + [v[2] for v in MODELS.values()], default='1.5')
    p.add_argument('--model-path', help='Local HF checkpoint directory, overrides official ID')
    p.add_argument('--model-revision', help='HF model commit or tag')
    p.add_argument('--dataset-revision', default=(Path(__file__).resolve().parents[1] /
                   'configs/dataset_revision.txt').read_text().strip(),
                   help='HF dataset revision; defaults to the team pin')
    p.add_argument('--dataset-local-dir', type=Path)
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--decoded-cache-dir',type=Path,help='Reuse validated clean CPU inputs before image perturbation')
    p.add_argument('--no-stream', action='store_true', help='Download requested feature packs instead of streaming')
    p.add_argument('--k', '-K', type=positive, default=1)
    p.add_argument('--temperature', type=float, default=0.6)
    p.add_argument('--top-p', type=float, default=0.98)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--t0-us', type=positive, default=5100000)
    p.add_argument('--max-generation-length', type=positive, default=256)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--cuda-graph', action='store_true', help='Enable official diffusion-expert graphs only')
    p.add_argument('--attention', choices=['sdpa', 'flash_attention_2'], default='sdpa')
    p.add_argument('--strict-determinism', action='store_true', help='Require deterministic Torch algorithms; unsupported kernels raise errors')
    p.add_argument('--warmup', type=int, default=0, help='Untimed first-clip calls; reset seed and memory peaks afterward')
    p.add_argument('--perturbation', choices=['gaussian_noise', 'darkening', 'fog'],
                   help='Apply the same camera condition to every frame before model preprocessing')
    p.add_argument('--severity', type=int, choices=[1, 2, 3],
                   help='Image perturbation level (required with --perturbation)')
    p.add_argument('--perturb-seed', type=int, default=4420,
                   help='Base seed for clip-specific image perturbations')
    p.add_argument('--continue-on-error', action='store_true')
    p.add_argument('--week5-redraw', action='store_true', help='Redraw malformed slots twice with logged seeds')
    return p


def validate_args(a):
    a.model = next((k for k, v in MODELS.items() if a.model == v[2]), a.model)
    if not 0 < a.temperature or not 0 < a.top_p <= 1:
        raise ValueError('temperature must be >0 and top-p in (0,1]')
    if a.warmup < 0 or a.t0_us <= 1600000:
        raise ValueError('warmup must be >=0; t0 must exceed 1.6 seconds')
    if not __import__('math').isfinite(a.temperature):
        raise ValueError('temperature must be finite')
    if not 0 <= a.seed <= 2**32-1:
        raise ValueError('seed must be in [0, 2**32-1]')
    if (a.perturbation is None) != (a.severity is None):
        raise ValueError('--perturbation and --severity must be supplied together')
    if not 0 <= a.perturb_seed <= 2**32-1:
        raise ValueError('perturb-seed must be in [0, 2**32-1]')
    if a.output.suffix != '.jsonl':
        raise ValueError('output must end in .jsonl so run sidecars have distinct names')
    return a


def seed_all(seed, torch, np, strict=False):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if strict:
        torch.use_deterministic_algorithms(True)


def source_digest(directory):
    """Fingerprint executed Python sources even before a reviewed commit exists."""
    digest = hashlib.sha256()
    for path in sorted(Path(directory).rglob('*.py')):
        digest.update(str(path.relative_to(directory)).encode()+b'\0')
        digest.update(path.read_bytes()+b'\0')
    return digest.hexdigest()


class Runner:
    def __init__(self, a):
        if 'login' in socket.gethostname().lower():
            raise RuntimeError('Inference is disabled on login hosts; use an allocated GPU compute node')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        import numpy as np
        import torch
        import physical_ai_av
        self.torch, self.np, self.a = torch, np, a
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required; do not run inference on a login node')
        package, cls, default = MODELS[a.model]
        self.helper = importlib.import_module(package + '.helper')
        self.loader = importlib.import_module(package + '.load_physical_aiavdataset').load_physical_aiavdataset
        module = 'alpamayo1_5' if a.model == '1.5' else 'alpamayo_r1'
        model_cls = getattr(importlib.import_module(f'{package}.models.{module}'), cls)
        seed_all(a.seed, torch, np, a.strict_determinism)
        config_kwargs = {}
        if a.model_revision:
            config_kwargs['revision'] = a.model_revision
        if a.cache_dir:
            config_kwargs['cache_dir'] = str(a.cache_dir.expanduser())
        started = time.perf_counter()
        source = str(Path(a.model_path).expanduser()) if a.model_path else default
        config = model_cls.config_class.from_pretrained(source, **config_kwargs)
        # Alpamayo 1's backbone reads this public field rather than the HF
        # private attention selector. Set its public config before constructing the model.
        config.attn_implementation = a.attention
        model_kwargs = dict(config_kwargs, config=config, dtype=torch.bfloat16)
        if a.model == '1.5':
            model_kwargs['attn_implementation'] = a.attention
        # The original R1 outer class lacks HF's SDPA/Flash support flags.
        # Its public config selects attention inside the supported Qwen backbone;
        # applying the generic selector to the outer class can be rejected by HF.
        self.model = model_cls.from_pretrained(source, **model_kwargs).to('cuda').eval()
        self.processor = self.helper.get_processor(self.model.tokenizer)
        if a.cuda_graph:
            self.model.enable_diffusion_expert_cuda_graph(max_batch_size=a.k, max_graphs=4)
        torch.cuda.synchronize()
        self.model_load_s = time.perf_counter() - started
        self.avdi = physical_ai_av.PhysicalAIAVDatasetInterface(
            revision=a.dataset_revision,
            cache_dir=str(a.cache_dir.expanduser()) if a.cache_dir else None,
            local_dir=str(a.dataset_local_dir.expanduser()) if a.dataset_local_dir else None)
        self.metadata = dict(model_source=source,
                             model_revision_requested=a.model_revision,
                             model_revision_resolved=getattr(self.model.config, '_commit_hash', None),
                             dataset_revision=self.avdi.revision, torch_version=torch.__version__,
                             cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                             attention=a.attention, cuda_graph=a.cuda_graph)
        self.metadata['software_versions'] = {}
        for name in ['transformers', 'physical-ai-av', 'numpy', 'huggingface-hub', package]:
            try:
                self.metadata['software_versions'][name] = version(name)
            except PackageNotFoundError:
                self.metadata['software_versions'][name] = None
        helper_file = getattr(self.helper, '__file__', None)
        self.metadata['upstream_python_source_sha256'] = (
            source_digest(Path(helper_file).parent) if helper_file else None)
        if a.perturbation:
            self.metadata['perturbation_python_source_sha256'] = source_digest(
                Path(__file__).resolve().parents[1] / 'perturb')

    def run_clip(self, clip, seed, warmup=0):
        a, torch = self.a, self.torch
        started = time.perf_counter()
        from sampling.decoded_cache import load_or_decode
        identity=dict(dataset_revision=self.avdi.revision,
                      upstream_source_sha256=self.metadata.get('upstream_python_source_sha256'),
                      software_versions=self.metadata.get('software_versions'))
        data,cache_key,cache_hit=load_or_decode(self.loader,clip,a.t0_us,self.avdi,not a.no_stream,
                                              getattr(a,'decoded_cache_dir',None),identity)
        perturbation = None
        if a.perturbation:
            from perturb.perturb import SEVERITIES
            from sampling.perturb_adapter import perturb_image_frames
            perturb_seed = clip_seed(a.perturb_seed, clip)
            data['image_frames'] = perturb_image_frames(
                data['image_frames'], data['camera_indices'],
                a.perturbation, a.severity, perturb_seed)
            perturbation = dict(type=a.perturbation, severity=a.severity,
                                value=SEVERITIES[a.perturbation][a.severity - 1],
                                seed=perturb_seed)
            if a.perturbation == 'fog':
                perturbation.update(depth_source='constant_unit_approximation',
                                    atmospheric_light=[1, 1, 1])
        frames = data['image_frames'].flatten(0, 1)
        messages = (self.helper.create_message(frames=frames, camera_indices=data['camera_indices'])
                    if a.model == '1.5' else self.helper.create_message(frames))
        tokens = self.processor.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=False, continue_final_message=True,
            return_dict=True, return_tensors='pt')
        inputs = self.helper.to_device(dict(tokenized_data=tokens,
            ego_history_xyz=data['ego_history_xyz'], ego_history_rot=data['ego_history_rot']), 'cuda')
        # Keep asynchronous host-to-device work out of the inference-only timer.
        torch.cuda.synchronize()
        preparation_s = time.perf_counter() - started
        def infer(num_samples=None):
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                return self.model.sample_trajectories_from_data_with_vlm_rollout(
                    # R1 pops input_ids; preserve reusable inputs across warmup/retries.
                    # Copy containers only; retain tensor storage and the 1.5 path.
                    data=(dict(inputs, tokenized_data=dict(inputs['tokenized_data']))
                          if a.model == '1' else inputs),
                    top_p=a.top_p, temperature=a.temperature,
                    num_traj_samples=a.k if num_samples is None else num_samples, num_traj_sets=1,
                    max_generation_length=a.max_generation_length, return_extra=True)
        warmup_started = time.perf_counter()
        for _ in range(warmup):
            result = infer()
            del result
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - warmup_started
        seed_all(seed, torch, self.np, a.strict_determinism)
        torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        result = infer()
        if a.week5_redraw:
            from sampling.redraw import redraw

            def infer_one(redraw_seed):
                seed_all(redraw_seed, torch, self.np, a.strict_determinism)
                return infer(1)

            valid, raw_malformed, retries = redraw(
                result, a.k, infer_one, self.record_malformed, clip, seed)
        elif a.k == 8:
            from sampling.k8_recovery import recover_k8
            (xyz, rot, extra), retry_calls = recover_k8(
                result, a.k, lambda: infer(1),
                self.record_malformed, clip, seed)
        else:
            xyz, rot, extra = result
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        metrics = dict(clip_id=clip, k=a.k, seed=seed, inference_s=elapsed,
            decoded_cache_key=cache_key,decoded_cache_hit=cache_hit,
            perturbation=perturbation,
            preparation_s=preparation_s, warmup_s=warmup_s, warmup_calls=warmup,
            end_to_end_s=preparation_s + elapsed,
            timing_scope='preparation_plus_inference_excludes_startup_warmup_serialization',
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            cuda_graph_stats=self.model.diffusion_expert_cuda_graph_stats)
        if a.week5_redraw:
            metrics.update(k_eff=len(valid), raw_malformed=raw_malformed, redraw_calls=retries)
        else:
            if tuple(xyz.shape) != (1, 1, a.k, 64, 3):
                raise ValueError(f'Unexpected xyz shape {tuple(xyz.shape)}')
            if tuple(extra['cot'].shape) != (1, 1, a.k):
                raise ValueError('Reasoning shape does not match samples')
            if tuple(rot.shape) != (1, 1, a.k, 64, 3, 3):
                raise ValueError(f'Unexpected rotation shape {tuple(rot.shape)}')
            if a.k == 8:
                metrics['k8_retry_calls'] = retry_calls
            valid = [(i, str(extra['cot'][0, 0, i]), xyz[0, 0, i], rot[0, 0, i], seed)
                     for i in range(a.k)]
        rows = []
        for i, reasoning, trajectory, rotation, generation_seed in valid:
            rows.append(dict(clip_id=clip, sample_id=i, model=MODELS[a.model][2],
                temperature=a.temperature, top_p=a.top_p, seed=seed, base_seed=a.seed,
                reasoning_text=reasoning, trajectory=trajectory,
                trajectory_rotation=rotation, log_prob=None, runtime_s=elapsed,
                runtime_scope='whole_clip_K_samples', perturbation=perturbation,
                frame='ego_at_t0', time_step_s=0.1, t0_us=a.t0_us,
                max_generation_length=a.max_generation_length, **self.metadata))
            if a.week5_redraw:
                rows[-1]['generation_seed'] = generation_seed
        return rows, metrics


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    a = parser().parse_args(argv)
    try:
        validate_args(a)
        clips = read_clips(a)
        output = a.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        metrics_path = output.with_suffix('.metrics.jsonl')
        errors_path = output.with_suffix('.errors.jsonl')
        run_path = output.with_suffix('.run.json')
        paths = [output, metrics_path, errors_path, run_path]
        if a.k == 8 or a.week5_redraw:
            paths.append(output.with_suffix('.malformed.jsonl'))
        if any(path.exists() for path in paths):
            raise FileExistsError('A run artifact already exists; choose a new output path')
        # Reserve every path, including provenance, before expensive work.
        with ExitStack() as stack:
            handles = []
            created = []
            try:
                for path in paths:
                    handles.append(stack.enter_context(path.open('x', encoding='utf-8')))
                    created.append(path)
            except Exception:
                stack.close()
                for path in created:
                    path.unlink()
                raise
            out, metrics, errors, run_file = handles[:4]
            record = dict(status='starting', started_utc=datetime.now(timezone.utc).isoformat(),
                settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                clip_ids=clips, clip_ids_sha256=hashlib.sha256(
                    json.dumps(clips, separators=(',', ':')).encode()).hexdigest(),
                host=socket.gethostname(), python=platform.python_version(),
                sampling_python_source_sha256=source_digest(Path(__file__).parent),
                slurm_job_id=os.environ.get('SLURM_JOB_ID'), requested_clips=len(clips),
                successful_clips=0, failures=0)
            def save_record():
                run_file.seek(0)
                run_file.write(json.dumps(record, indent=2, allow_nan=False)+'\n')
                run_file.truncate()
                run_file.flush()
            save_record()
            failures = 0
            try:
                logging.info('Loading model %s; %d clips, K=%d, graph=%s', a.model, len(clips), a.k, a.cuda_graph)
                runner = Runner(a)
                if a.k == 8 or a.week5_redraw:
                    def record_malformed(event):
                        handles[4].write(json.dumps(event, allow_nan=False) + '\n')
                        handles[4].flush()
                    runner.record_malformed = record_malformed
                record.update(model_load_s=runner.model_load_s, **runner.metadata)
                record['status'] = 'running'
                save_record()
                for index, clip in enumerate(clips):
                    try:
                        logging.info('Preparing clip %d/%d: %s', index + 1, len(clips), clip)
                        rows, measure = runner.run_clip(clip, clip_seed(a.seed, clip), a.warmup if index == 0 else 0)
                        sample_ids = {r['sample_id'] for r in rows}
                        if a.week5_redraw:
                            if not sample_ids <= set(range(a.k)) or len(sample_ids) != len(rows) or measure['k_eff'] != len(rows):
                                raise ValueError('Runner returned inconsistent Week 5 sample IDs or effective K')
                        elif sample_ids != set(range(a.k)) or len(rows) != a.k:
                            raise ValueError('Runner did not return exactly K aligned samples')
                        if any(r['clip_id'] != clip for r in rows):
                            raise ValueError('Runner returned the wrong clip ID')
                        encoded = ''.join(encode_row(r) for r in rows)
                        # Release GPU trajectory views before the next clip's peak measurement.
                        del rows
                        encoded_metric = json.dumps(measure, allow_nan=False) + '\n'
                        out.write(encoded)
                        out.flush()
                        metrics.write(encoded_metric)
                        metrics.flush()
                        record['successful_clips'] += 1
                        logging.info('%s: %d samples in %.3fs', clip, a.k, measure['inference_s'])
                    except Exception as exc:
                        failures += 1
                        record['failures'] = failures
                        errors.write(json.dumps({'clip_id': clip, 'error_type': type(exc).__name__,
                                                  'error': str(exc)}) + '\n')
                        errors.flush()
                        logging.exception('Clip failed: %s', clip)
                        if not a.continue_on_error:
                            raise
                    finally:
                        save_record()
                record['status'] = 'failed' if failures else 'complete'
            except BaseException as exc:
                record.update(status='interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed',
                              error_type=type(exc).__name__)
                raise
            finally:
                record['finished_utc'] = datetime.now(timezone.utc).isoformat()
                save_record()
        return 1 if failures else 0
    except Exception:
        logging.exception('Sampling failed; inspect partial output and error sidecar before rerun')
        return 1

if __name__ == '__main__':
    sys.exit(main())
