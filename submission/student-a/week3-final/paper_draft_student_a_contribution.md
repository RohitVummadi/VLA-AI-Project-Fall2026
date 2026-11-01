# Student A contribution to the running paper draft

## Method: paired reasoning and trajectory sampling

We implement a clean-input inference adapter around NVIDIA's public Alpamayo 1.5 and original Alpamayo 1 releases. The adapter loads synchronized multi-camera observations and ego-motion history through PhysicalAI-AV; future ground truth is excluded from inference inputs. Each autoregressive reasoning draw is paired with one diffusion-action-expert trajectory, represented by 64 xyz waypoints at 10 Hz in the ego frame at t0. The returned sample axes align reasoning and trajectories. Separate reasoning draws may yield identical strings; no claim of semantic uniqueness follows from the sample count.

We expose model identity, clip IDs, K, temperature, top-p, and RNG seed. Experiments use bfloat16, SDPA attention, temperature 0.6, top-p 0.98, base seed 42, a stable hash-derived per-clip seed, t0=5.1 s, and a 256-token generation limit. We use one trajectory set because fixed-reasoning K-by-J two-level sampling is not established by the public high-level interface. Token log-probabilities are not returned by the wrapper, so log_prob is null rather than estimated or fabricated.

## Measurement and fault handling

We benchmark K=1,4,8,16 on the same ten fixed development clips with a fresh model process per K/repeat. Alpamayo 1.5 uses three repetitions, while the original-model recovery uses one repetition. A first-clip warmup precedes RNG and peak-memory reset. CUDA synchronization bounds joint inference latency, which includes K reasoning/trajectory samples and any K=8 recovery. Preparation latency is recorded separately; startup, warmup and serialization are excluded from the preparation-plus-inference sum. Peak allocated and reserved memory include model residency and any retained graph buffers.

Malformed K=8 generations with empty extracted reasoning are recovered with at most two single-sample retries for each invalid slot, preserving valid initial pairs. Reasoning, xyz and rotation are replaced together, and rejected attempts are recorded. Retries continue the seeded clip RNG stream without reseeding. Strict row validation and run-completeness checks remain enabled. A separate R1-only container copy prevents the official original-model implementation from consuming reusable token inputs during warmup. No upstream model source or weights are changed.

## Results and limits

| Model | Graphs | K=16 mean s/clip | Peak allocated GiB | Peak reserved GiB | 1,300-clip inference GPU-h |
|---|---|---:|---:|---:|---:|
| 1.5 | off | 4.254835 | 34.976 | 37.521 | 1.536468 |
| 1.5 | on | 4.331484 | 62.571 | 72.506 | 1.564147 |
| 1 | off | 4.083216 | 34.606 | 37.455 | 1.474495 |
| 1 | on | 4.147842 | 61.410 | 70.738 | 1.497832 |

The inference-only projection to 1,300 clips uses 1300 times the measured mean joint K=16 inference seconds divided by 3600. It is not multiplied by 16 again. The ten-clip development sample, cache state and differing nodes/repeat counts limit generalization and direct model ranking. These are inference/runtime results; we do not report ten-clip prediction accuracy or reasoning faithfulness here.

CUDA-graph experiments target diffusion-expert replay rather than the entire perception/reasoning/loader pipeline. For this setup, graphs give no consistent end-to-end inference advantage and retain more memory. Detailed ratios, peaks and graph/off output comparisons appear in the Student A tables and report. Same-seed four-sample checks reproduce outputs exactly for each model; different seeds change trajectories/texts. This does not establish universal deterministic behavior on other software or hardware.

The final outputs contain 320 real paired records and 111 distinct reasoning strings. The Student C handoff contains 50 distinct texts balanced at 25 per model, each with source IDs, and does not claim human annotation.

## References to retain in the combined paper/report

- Alpamayo 1.5 source: https://github.com/NVlabs/alpamayo1.5/tree/36aeb4c5938cbc2eb2aed33b22434773da4ab639
- Original Alpamayo 1 source: https://github.com/NVlabs/alpamayo/tree/11a0e01c13a5622377c45ee37d653351453ec43b
- Alpamayo 1.5 model card (public weights described as RL post-trained): https://huggingface.co/nvidia/Alpamayo-1.5-10B
- Team-code file + reviewed commit/PR reference: still required; not created under the no-commit/no-push instruction. Exact executed source fingerprints and checkpoint/dataset revisions are in run_registry.json and the run sidecars.
