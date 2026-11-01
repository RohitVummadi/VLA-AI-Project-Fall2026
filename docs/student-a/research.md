# Student A source audit — 2026-10-27

Assignment recovered from the attached task email in VLA. Scope: run Alpamayo 1.5 then 1; answer (a)–(e); benchmark K=1,4,8,16 and CUDA graphs; deliver sampling/sample.py, 10 real clips, 2–3 real reasoning+trajectory examples, and GPU-hour estimate for 1,300 × 16. No generated fixture is a model result.

## Inspected official source revisions

- [Alpamayo 1.5](https://github.com/NVlabs/alpamayo1.5/tree/36aeb4c5938cbc2eb2aed33b22434773da4ab639)
- [Alpamayo 1](https://github.com/NVlabs/alpamayo/tree/11a0e01c13a5622377c45ee37d653351453ec43b)
- [Recipes hub](https://github.com/NVlabs/alpamayo-recipes/tree/2e907dab31e5353f42b2c8a2f79d7e39b6e0d42c)
- [Dataset loader v0.2.0](https://github.com/NVlabs/physical_ai_av/tree/v0.2.0), version pinned by 1.5 pyproject. Current loader main was also inspected; integration uses the v0.2.0 constructor, not newer repo_id/feature_sources arguments.
- [1.5 model card](https://huggingface.co/nvidia/Alpamayo-1.5-10B), accessed 2026-10-27.

## Answers (a)–(e)

(a) **Each sample has its own autoregressive reasoning generation.** Both models set `generation_config.num_return_sequences = num_traj_samples`, with stochastic generation enabled, and return `extra['cot']` reshaped to [B, sets, samples]. Returned xyz is [B, sets, samples,64,3]. Distinct sampling paths can still produce identical text; do not equate separate draws with unique strings. GPU check: count reasoning entries, compare unique texts, verify sample alignment at K=4/16.

(b) **No public high-level fixed-reasoning/J-trajectories argument.** The expert uses the generated VLM KV cache and generates noisy actions, so a lower-level implementation could hold the prefix/cache fixed and repeat its conditioning while resampling expert noise. The wrapper does not expose that cache. `num_traj_sets` is not safe to interpret as J: total history/mask repetition uses samples×sets, whereas VLM generation requests only samples sequences. We deliberately use sets=1. Implementing two-level sampling requires an upstream-level cache/mask/position expansion and a numerical conditioning-equivalence test; it is not claimed or silently approximated by rerunning the full wrapper.

(c) **Not returned by the public inference wrapper.** `output_logits=True` is set internally, but the wrapper returns xyz, rotation, and extracted text; its stale return annotation/docstring mentions logprob without actually returning it. `log_prob` is therefore JSON null. To obtain it, instrument the internal generate call before output disposal: save original sequences, per-step logits/scores, and prompt length; gather log-softmax at each generated reasoning token, masking prompt, padding, trajectory delimiters, and post-stop tokens. Explicitly choose unwarped model probabilities vs temperature/top-p sampling probabilities. Test against teacher-forced likelihood. This instrumentation is research follow-up, not required for the assignment's “if available” field.

(d) **Temperature, top-p, top-k are wrapper arguments; seed is controlled through RNG state.** The adapter exposes temperature/top-p/seed, seeds Python/NumPy/Torch CPU and CUDA, disables cuDNN benchmarking, and optionally requests strict deterministic algorithms. Each clip gets a stable hash-derived seed independent of clip ordering; the same seed covers the joint K draw and is recorded in every row. A changed K changes RNG consumption. Hardware, kernels, versions, graph mode, and strict-algorithm availability can affect replay: determinism remains to be measured on Palmetto.

(e) **Public 1.5 weights are RL post-trained**, per the current official model-card Description and Recipes hub table. They should not be described as supervised-only. This is a release-document finding; no GPU run is needed to establish the documented training status.

## Exact APIs and loader behavior

Use `Alpamayo1_5.from_pretrained(..., dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()` or `AlpamayoR1` in the corresponding package. The 1.5 README documents SDPA and installation without flash-attn. Official examples create messages, apply the processor chat template with continue_final_message=True and add_generation_prompt=False, and move tokenized data plus ego history to CUDA. 1.5 passes camera_indices into create_message; 1 does not.

`load_physical_aiavdataset(clip_id,t0_us=5100000,avdi=...,maybe_stream=True)` loads egomotion and only requested camera features. It constructs 16 history positions/rotations ending at t0 and 64 future targets at t0+0.1 through t0+6.4 seconds. Positions and rotations are transformed into the ego pose at t0. Default cameras: cross-left, front-wide, cross-right, front-tele. Four frames per camera are decoded at t0−0.3,−0.2,−0.1,t0. 1.5 sorts by camera indices [0,1,2,6]. The loader also returns timestamps and future ground truth, but this inference adapter passes only official-example inference fields to the model. It does not pass future ground truth into model inference.

`PhysicalAIAVDatasetInterface(revision=...,cache_dir=...,local_dir=...)` handles the official dataset, credentials from HF login, metadata and feature access. `local_dir` is a Hugging Face download destination, **not an arbitrary directory of decoded clips**. Streaming can still fetch metadata and cache video data; no claim of zero disk usage. `--no-stream` permits feature-pack downloads, potentially much larger than one clip. Leave streaming on for this assignment; never snapshot-download the entire dataset. For offline use pin dataset revision and pre-cache all required metadata/features; disabling streaming alone does not mean offline.

`model.enable_diffusion_expert_cuda_graph(max_batch_size=K,max_graphs=4)` is present in both inspected releases. It targets expert forwards, not the entire VLM/loader. Compare graph on/off in separate processes and preserve graph statistics; graph capture cost and reserved memory matter.

## Measurement protocol

Fresh model/process for each K and repeat; one first-clip warmup call, then reset RNG and peak-memory counters. Synchronize CUDA immediately before/after the timed call. `inference_s` includes wrapper input deepcopy, VLM reasoning, action sampling and integration; excludes loader, processor, host serialization, and model startup. Peak allocated/reserved bytes include model residency and any cached graph allocations. Metrics are one row per clip/K, independent of sample JSONL rows. `runtime_s` in each sample is the shared K-call duration, explicitly labeled `whole_clip_K_samples`.

Preparation includes feature access/streaming, decoding, processing and H2D. `end_to_end_s` = preparation + measured inference; excludes warmup/model load/output writes and is labeled accordingly. Cold/warm dataset caches can affect it. The run sidecar records model load separately. Projection: mean K=16 inference seconds per clip × 1300 / 3600 GPU-hours for one GPU; **do not multiply by 16 again**. End-to-end projection uses preparation + inference and remains an estimate excluding scheduler waits and startup, retries, plotting, file writes. Report actual Slurm allocated walltime×GPU count separately when available.

## GPU evidence still required

Both models load and infer; 10 real clips; output count and shape validation; reasoning/trajectory pairing; actual reproducibility under same seed; different-seed variability; K=1/4/8/16 latency and allocated/reserved VRAM; graph-on/off correctness/speed/VRAM; real 2–3 examples; numerical GPU-hours estimate. No source-based claim substitutes for these experiments.

## Additional review in this chat

The official 1.5 HEAD was rechecked against GitHub and remains `36aeb4c5938cbc2eb2aed33b22434773da4ab639`. The official model card's Description explicitly identifies RL post-training; the assigned 1.5 release remains the target even though the card links a newer model. No model substitution is made.

Alpamayo 1's `ReasoningVLAConfig` keeps a public `attn_implementation` field used to initialize its Qwen backbone. The adapter now loads the official config first and sets this field explicitly before `from_pretrained`; passing only the generic Hugging Face keyword is insufficient evidence that this public field changed. This addresses the assignment's SDPA fallback directly. Model construction and GPU execution remain unverified.

Linux x86_64 dependency dry-runs were performed using each official `uv.lock`, Python 3.12, no dev extras, no Flash Attention, no local-project install, and no third-party source builds. One pure-Python exception is required: `antlr4-python3-runtime==4.9.3` has no wheel in the lock. With that package deferred, uv planned 65 installed packages for 1.5 and 53 for 1. Both plans retain Torch 2.8.0, Transformers 4.57.1 and PhysicalAI-AV 0.2.0. These were dry-runs: no CUDA libraries, weights or datasets were installed locally. The setup script permits only the small ANTLR pure-Python build and official project packaging; any other missing wheel stops login-node setup.

Gated access is checked through authenticated `HfApi.auth_check` for each model and the dataset. A file HEAD request bounds each config/README to 2 MiB and resolves its immutable revision before download. This avoids listing or fetching full dataset contents. A public README download alone is not treated as evidence of gated permission. No real user's credentials were used in local tests.

Failure and provenance changes: all four run paths are reserved without overwriting; summaries record starting/running/complete/failed/interrupted states; benchmark aggregation requires a complete summary, no errors, exact clip IDs and one matching metric per clip. Adapter CPU tests use synthetic arrays and fake models to check pairing, camera arguments, GT exclusion and warmup/memory-counter boundaries. They establish adapter wiring only, not numerical model correctness.

A second attention compatibility check distinguished the two outer model classes. Alpamayo 1's `ReasoningVLA` does not advertise `_supports_sdpa`/Flash support to Hugging Face, whereas 1.5 does. The adapter therefore sets the public config field for both models, but passes the generic outer `attn_implementation` keyword only for 1.5. This follows the original model's documented config fallback and avoids asking Transformers to dispatch attention on its unsupported outer wrapper. The regression fake rejects the generic keyword for model 1. This is source-based compatibility work; actual checkpoint construction still needs the GPU smoke test. Sources: [Alpamayo 1 config/backbone](https://github.com/NVlabs/alpamayo/blob/11a0e01c13a5622377c45ee37d653351453ec43b/src/alpamayo_r1/models/base_model.py), [Transformers 4.57.1 attention capability checks](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/modeling_utils.py#L2371-L2519).

## October 28, 2026 recheck

Read-only `git ls-remote` against both official GitHub repositories returned the same HEADs listed above: 1.5 `36aeb4c5938cbc2eb2aed33b22434773da4ab639`, 1 `11a0e01c13a5622377c45ee37d653351453ec43b`. Both corresponding local inspected source checkouts have clean tracked/untracked status. The current raw 1.5 wrapper and current model-card Description were also read from NVIDIA's official sources; the answers (a)–(e) above remain applicable. No upstream files or model behavior were patched. The new report continues to leave numerical GPU results blank.

Additional instrumentation records `warmup_s`, `warmup_calls` and a precise scope string. JSON encoding releases returned trajectory tensor views before the next clip, so previous clip output storage does not remain live through the next peak measurement. No `empty_cache()` is used: cached allocator reservations and resident graphs remain part of the measured workload.
