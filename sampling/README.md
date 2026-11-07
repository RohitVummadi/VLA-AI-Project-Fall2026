# Alpamayo sampling, Student A

This module samples paired reasoning text and ego-frame trajectories with the official Alpamayo 1.5 and original Alpamayo 1 APIs. It also benchmarks runtime and peak GPU memory across K values and CUDA-graph settings.

## Delivered results

The [latest Student A handoff](../submission/student-a/LATEST.md) contains both models' reports, 320 final paired samples, runtime/memory tables, and trajectory figures. The published experiments used Palmetto H100 GPUs. Download the handoff to inspect existing results; rerunning GPU jobs is not required.

Exact per-model source snapshots are in [source_snapshots/](../submission/student-a/week3-final/source_snapshots/). Dated setup and validation notes describe earlier stages and may predate the final results.

## Run a new experiment

Use the matching official Python 3.12 model environment, authorized access to the gated weights and dataset, and an allocated CUDA compute node. The CPU-check dependencies in the root README do not install the model environments. Do not run inference on a login node.

From the repository root:

```sh
python -m sampling.sample --help
python -m sampling.benchmark --help
```

Example sampling command, after activating the Alpamayo 1.5 environment:

```sh
python -m sampling.sample --model 1.5 \
  --clip-ids-file configs/ten_clips.txt --k 16 \
  --temperature 0.6 --top-p 0.98 --seed 42 --warmup 1 \
  --output outputs/new-run/model1.5.jsonl
```

Use `--model 1` in its corresponding environment for the original model. `--clip-ids` accepts literal IDs; `--clip-ids-file` accepts a text manifest or JSON list. Choose a fresh output path: existing samples or sidecars cause the run to stop rather than overwrite evidence.

Example original-model benchmark:

```sh
python -m sampling.benchmark --output-dir outputs/new-benchmark \
  --ks 1 4 8 16 --repeats 1 -- \
  --model 1 --attention sdpa --clip-ids-file configs/ten_clips.txt --warmup 1
```

Add `--cuda-graph` to benchmark that mode. Preserve the desired settings and use a fresh output directory for each run. The cluster scripts retain historical usernames, job IDs, and paths; inspect and adapt them before submitting new work.

## Output and timing

Each JSONL row follows the [shared output contract](../README.md#shared-output-contract), with one nonempty reasoning text paired to one finite 64-by-3 ego-frame trajectory. Clean runs write `perturbation: null`. The [Week 4 run plan](../docs/week4_plan.md) shows the camera perturbation flags and comparison commands. The CPU adapter checks pass; validate one clip against the official loader and model on a GPU before full runs.

For an output named `samples.jsonl`, the sampler writes `samples.metrics.jsonl`, `samples.errors.jsonl`, and `samples.run.json`. K=8 also writes `samples.malformed.jsonl`. These record per-clip measurements, failures, settings, and execution provenance.

`log_prob` is null because the public wrapper does not expose it. `runtime_s` repeats the whole-K inference latency in every sample row; use one measurement per clip. Project 1,300-clip inference GPU-hours as `1300 * mean_K16_seconds / 3600` for one GPU, without multiplying by sixteen again. Startup, warmup, and output-writing costs are excluded from this inference-only projection.

## Model-specific handling

K=8 alone retries empty-reasoning samples up to twice, preserving valid pairs and recording rejections in the malformed sidecar. Retry time is included; exhausted retries fail. Other K values retain strict validation.

Original Alpamayo 1 receives fresh input dictionaries for each call because its upstream wrapper consumes `input_ids`. These changes do not patch NVIDIA source or checkpoints. Published measurements and seed checks apply to the recorded configurations; they do not establish accuracy or driving safety.
