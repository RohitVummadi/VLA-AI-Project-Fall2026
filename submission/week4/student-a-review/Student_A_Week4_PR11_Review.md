# Student A Week 4 review — PR #11

Reviewed November 8, 2026. Branch: `week4/offline-completion`. Reviewed head: `f8bee36423116a7cbf8f209539e2a2024b347383`.

**Verdict: keep draft; request changes before calling this the completed Week 4 experiment or approving final readiness.** The archived evidence supports two complete configurations, seven failed configurations, and useful provisional original-model results. It does not support a completed nine-configuration comparison, selected temperature, validated Isaac-v3 diversity, or final go/no-go. An evidence-only merge would need an explicit narrower scope and teammate decision; this review grants no GitHub approval.

## Scope and source authority

I accessed the private PR in the signed-in browser, cloned the complete branch, inspected sampling, evaluation, parser/freeze, split, report, and accounting paths, and independently audited all nine final raw sampling archives. I checked all 168 published MANIFEST entries; none had a missing file or SHA mismatch. This is a focused Student A code/evidence review, not a claim that every line of the 289-file PR or all binary historical material was manually reviewed.

The live team chat confirms Rohit’s November 8 10:04 AM assignment: Zach reviews sampling/settings/counts/diversity; Isaac and Rohit annotate the replacement batch. At 10:11 AM Rohit clarified that it is newly selected from saved outputs. No new annotations or GPU jobs are needed. The instructor matrix was supplied in this request and agrees with the repository’s requirement matrix; I did not independently open the original instructor email.

## Nine-configuration recount

Each row requested exactly 300 fixed dev IDs. “Valid” means a complete K-row group passing the saved-row contract; “failed” is a clip group, not a count of individual malformed generations.

| Model | K | T | Valid / 300 | Failed groups | Saved valid pairs | Full-dev eligible |
|---|---:|---:|---:|---:|---:|---|
| 1.5 | 1 | 0.6 | 299 | 1 | 299 | No |
| 1.5 | 16 | 0.6 | 297 | 3 | 4,752 | No |
| 1.5 | 16 | 0.8 | 287 | 13 | 4,592 | No |
| 1.5 | 16 | 1.0 | 254 | 46 | 4,064 | No |
| 1.5 | 32 | 1.0 | 239 | 61 | 7,648 | No |
| 1 (R1) | 1 | 0.6 | 300 | 0 | 300 | Yes |
| 1 (R1) | 16 | 0.6 | 300 | 0 | 4,800 | Yes |
| 1 (R1) | 16 | 0.8 | 299 | 1 | 4,784 | No |
| 1 (R1) | 16 | 1.0 | 299 | 1 | 4,784 | No |

Across the matrix: 2,700 clip/configuration attempts; 2,574 valid groups; 126 rejected groups; 36,023 saved valid pairs out of 39,000 requested slots. Rejected-group slots are not the number of malformed samples. All recorded rejected-group errors say `Reasoning text must be nonempty`. No failed group was silently counted as a valid K-group in the recounted outputs.

The matrix implementation is [scripts/run_week4_sweep.py:22](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/scripts/run_week4_sweep.py#L22). Commands fix top-p=.98, base seed=42, warmup=1, generation cap=256, and graphs off. The actual per-clip seed is a deterministic SHA-derived seed from base seed and clip ID, rather than resetting every clip to literal 42; this is reproducible and is recorded as `seed` plus `base_seed`. Clarify that convention if the instructor intended literal seed42 for every clip.

## Diversity: independently recomputed

These numbers use the existing experimental parser `parsing.intent:parse_intent`, SHA `c0bdf018fe3639c6379a45a006cec9a5d949454f82ae7940fc83aecac49fe436`. They are not Isaac’s newly snapshotted `parsing.intent_v3` candidate.

| Model / K / T | Valid clips | Reasoning count mean / median | Intent count mean / median | Pairwise ADE mean / median (m) | Clips with ≥2 intents |
|---|---:|---:|---:|---:|---:|
| 1.5 / 16 / 0.6 | 297 | 5.9663 / 5 | 2.1650 / 2 | 1.5306 / 1.3412 | 185/297 = 62.29% |
| 1.5 / 16 / 0.8 | 287 | 7.6864 / 7 | 2.6132 / 2 | 1.4955 / 1.3210 | 218/287 = 75.96% |
| 1.5 / 16 / 1.0 | 254 | 9.3465 / 9 | 2.9606 / 3 | 1.5051 / 1.3368 | 225/254 = 88.58% |
| 1.5 / 32 / 1.0 | 239 | 16.0921 / 16 | 3.5063 / 3 | 1.4812 / 1.3128 | 225/239 = 94.14% |
| 1 / 16 / 0.6 | 300 | 8.7633 / 9 | 1.7533 / 1 | 1.8377 / 1.7119 | 143/300 = 47.67% |
| 1 / 16 / 0.8 | 299 | 10.7324 / 11 | 2.1572 / 2 | 1.8480 / 1.7378 | 199/299 = 66.56% |
| 1 / 16 / 1.0 | 299 | 12.4047 / 13 | 2.5117 / 2 | 1.8777 / 1.6809 | 228/299 = 76.25% |

K1 has one reasoning string and one intent per valid clip; pairwise trajectory diversity has no pair and should be shown as N/A, although the implementation emits 0. Counts use exact reasoning-string equality and `(long, lat)` intent tuples; yield and cause fields are excluded. Pairwise ADE is the mean XY distance over 64 time points for each unordered sample pair, then averaged across pairs and clips. K16 has 120 pairs/clip; K32 has 496. See [sampling/diversity.py:16](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/sampling/diversity.py#L16) and [selection/cors.py:83](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/selection/cors.py#L83). Full count histograms are retained in `pr11-audit-data.json`.

Only original-model T0.6 has a full-dev K16 diversity result: 143/300 = 47.6667%, above the numeric 15% threshold for this parser/configuration. All other table rows are conditional survivor diagnostics; larger percentages at higher temperature do not establish a better full-dev temperature. The formal go/no-go remains incomplete. The gate explicitly requires all three complete Alpamayo1.5 K16 temperatures and matching parser hashes: [eval/go_nogo.py:7](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/eval/go_nogo.py#L7). It also only accepts model1.5, so it cannot certify an original-model-only decision without an agreed scope change.

Independent raw-trajectory recomputation confirms original-model baseline ADE6.4s=1.970494238 m and FDE6.4s=5.948855840 m; K16/T0.6 oracle ADE=0.587590708 m. Relative improvement is 70.1805%, paired bootstrap 95% interval 66.9056–73.1111% (1,000 clip resamples, seed42). This exceeds the descriptive 20% headroom check for this configuration. It is not a cross-model conclusion or human parser validation.

## Prioritized fixes and gaps

### P1 — Finish the frozen parser integration before claiming validated v3 results

The clean packet freezes `parsing.intent_v3:parse_intent` at SHA `177c4283c8790ceed41021d133c8b4cb2af1d75a583bee9d25c032d13b9a5656`, from main commit `1fae4a28f0ca7ab062898959fbf1d88d409f7f68`; the experimental results retain a different parser and hash. That separation is disclosed and is appropriate while confirmation is pending. However, `parsing/intent_v3.py` does not exist in the reviewed PR tree: the code exists only as `parser_candidate_snapshot.py.txt`. The scorer imports the named module, so the promised command cannot run directly from this checkout even after sheets arrive. See [submission/week4/annotation/traceable_150_clean/freeze_record.json:35](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/submission/week4/annotation/traceable_150_clean/freeze_record.json#L35) and [scripts/score_annotations.py:113](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/scripts/score_annotations.py#L113).

**Fix:** obtain Isaac’s source/guideline confirmation; provide an executable, byte-identical frozen candidate in an isolated, documented scoring checkout or integrate it without tuning. Then score after independent annotation/adjudication. Recompute diversity, V1/V2 selection and confidence on saved outputs with that same accepted parser hash if its human score is intended to validate those results. Preserve all old results as a separate parser version. No GPU work is required. I did not generate candidate predictions on the held-out batch or tune either implementation.

### P1 — Seven configurations remain unavailable for final comparisons

All nine attempts closed, but seven did not produce 300 valid groups. This is an evidence/readiness blocker, not proof that the run scheduler failed to attempt the assignment. The report currently handles it honestly. Obtain Pedram’s explicit missing-output policy before declaring a final full-dev comparison, choosing a temperature, or treating the 15% check as a completed model1.5 sweep. Do not discard clips, insert retries as original draws, or substitute the 150-text batch. [docs/week4_remaining_work.md:42](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/docs/week4_remaining_work.md#L42); [submission/week4/evaluation/final_validation_receipt.json:1](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/submission/week4/evaluation/final_validation_receipt.json#L1).

### P2 — Preserve rejected sample evidence, not only a clip-level exception

The sampler validates the complete K-row string before writing any of it. One empty reasoning string rejects the whole group. For K1/K16/K32, the error sidecar records only clip ID/type/message; the malformed sidecar is created only for K8. Thus exact malformed-generation counts, rejected slot IDs and raw markers cannot be reconstructed for every failed sweep group. [sampling/sample.py:277](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/sampling/sample.py#L277); [sampling/sample.py:325](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/sampling/sample.py#L325); [sampling/sample.py:343](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/sampling/sample.py#L343).

**Fix:** retain the existing 126 failed-group counts. Mark malformed-sample count and marker-specific causes unavailable where not captured. For future authorized runs, save rejected sample IDs/raw decoded output and original group data before validation; keep those separate from valid pairs. The direct official-API control supports a missing-marker/native-failure diagnosis for one bounded case, not every rejected clip. Do not launch a new GPU job just to fill this reporting gap.

### P2 — Add Zach’s known allocation and distinguish task from team totals

The checked rvummad job rows sum correctly to 31,176 GPU-seconds = 8.6600 GPU-hours. `team_gpu_hours.csv` still leaves Zach blank: [submission/week4/team_gpu_hours.csv:2](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/submission/week4/team_gpu_hours.csv#L2). The saved final accounting is [submission/week4/report-inputs/execution_status.json:1](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/submission/week4/report-inputs/execution_status.json#L1).

**Fix:** add job19608687 as user-supplied historical evidence: 1 H100 × 1:53:51 = 6,831 GPU-seconds = 1.8975 allocated GPU-hours, exit1. Record its source SHA/log limitations rather than inventing missing provenance. If this is a distinct Week4 allocation, the known combined total is at least 38,007 seconds = 10.5575 GPU-hours, with other owners still unknown. This does not show that rvummad exceeded his separately scoped ten-hour task budget. The report already says its 8.66 total is not team-wide.

### P2 — Make the current reproduction instructions self-contained

The README’s report-rebuild instructions still say job19752142 is live and CPU19752415 follows it, despite both being closed. Historical sections elsewhere are marked superseded, but this actionable instruction remains misleading. [submission/week4/README.md:47](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/submission/week4/README.md#L47). The report cites mutable PR11 and source fingerprints; attach this immutable reviewed head plus exact executed-source fingerprints to the final review/rebuild receipt. The run sidecars use source digests, not a producing Git SHA. The current sampler tree matches the recorded digest, which supports reconstruction; a later publication SHA should not be mislabeled as the original execution commit.

**Fix:** replace stale live-job wording, supply one exact CPU-only report-rebuild command and environment, and identify which freeze record/module the annotation scorer should use. Keep the older history clearly separated.

### P3 — Fail closed on split leakage in the reusable audit helper

Current data passes: 300 dev, 1,000 test, no overlap, freeze hashes match. But `audit_splits.audit()` reports overlap without raising, and accepts a missing freeze file; the sweep calls it without inspecting its return. [scripts/audit_splits.py:34](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/scripts/audit_splits.py#L34). Add explicit overlap/freeze/expected-size rejection if this helper is meant as a preventive no-leakage gate. This is future guard hardening, not evidence of leakage in these runs.

## Dataset, source and annotation provenance

- Dataset pin in all final configurations: `71c92e95a7b02b4febfd8c87dd38989bbec757ef`. Earlier `39414de...`/`dev-source.csv` history should not be conflated with this pin. Original split-creation dataset revision is still unknown, as disclosed in `configs/splits/freeze.json`; exact legacy reconstruction is therefore limited.
- R1 checkpoint: `dd4a24cacefc9a6477a6dfc7354de2443401409d`; model1.5 checkpoint: `7aba8293c09993f2e125c6819df05d7fa3e873ea`.
- All nine final runs share sampler SHA256 `1c74cddc3ccdaba37ebea3ac16da4b8bdb44e26bad3536de6ccfee5ed818ce58`, which matches the reviewed sampler tree. Settings and model/data revisions were checked against raw sidecars.
- No test IDs occur among any saved sweep samples. The independent baseline/oracle calculation selected only the 300 dev IDs from the 1,300-future export. The evaluator explicitly filters to dev membership: [eval/headroom.py:27](https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/blob/f8bee36423116a7cbf8f209539e2a2024b347383/eval/headroom.py#L27). Test futures in the extractor package do not alone establish model-selection leakage. I did not rerun dataset extraction, inspect live cluster state, or independently revalidate all raw sensor frames.
- Clean batch: verified 150 normalized-unique texts, 75/model, zero normalized overlap with the 339 unique exclusion texts. Each row matches its exact archived clip/sample pair and source archive/sample SHA. Both reviewer sheets remain blank. Five language categories per model are selection targets, not verified human intent labels.
- “New” means newly selected and excluded from known prior/development texts, not newly generated. The source outputs come from failed but fully accounted K16/T0.8 attempts (287 valid model1.5 groups and 299 valid original-model groups). Eligible annotation texts do not complete either 300-clip experiment.

## Contrast with job19608687

The known earlier H100 job is historical, partial, and user-supplied in this review: 1,561 distinct new reasoning texts, 150 selected, partially saved JSONL, exit1 and missing `<traj_future_start>` failures. Those are text-level recovery facts, not proof of 300 complete K16 clip groups. I did not recover its original Slurm log/source archive during this review, so I do not label those facts freshly verified.

Later team model1.5 K16/T1.0 is a separate job19752142 attempt: 254 valid groups, 46 failed, 4,064 valid pairs. Its per-clip mean distinct reasoning count is 9.3465 over survivors; that statistic cannot be compared directly with the older global total of 1,561 new strings. The replacement annotation batch is independently traceable and deliberately excludes the prior batches. No duplicate inference is warranted.

## Report and remaining readiness gates

The combined PDF has 25 pages. I extracted its full text and visually checked the sampling/counts page; page2 matches the nine-run recount and clearly bounds the native-failure diagnosis. The report’s page1 keeps all final go/no-go checks pending and distinguishes tracked task GPU hours from team hours. I did not independently render-review every page, validate every historical related-work claim, or redo Student D’s human judgments.

Collision sanity remains 30 overlaps/1,080 fully covered clips (2.7778%); 129 have partial coverage and 91 unavailable boxes. Treat collision/confidence conclusions as provisional until Owen reviews frames, box dimensions/origin, timestamps and footprint. The 2.94748m dev failure-threshold proposal targets 20%; it is not frozen. Extractor reviews, parser confirmation/annotations, instructor failure guidance, other team allocations, instructor access and teammate approval remain pending. These are already disclosed gates; they are not completed by CPU tests.

## Verification record

Raw final archives: all nine audited with dev membership, complete K groups, finite trajectory contract, run/error/metric count reconciliation and settings/revisions; exact source hashes and 168 publication hashes checked. Independent diversity summaries and baseline/oracle XY errors were recomputed. No model weights were loaded and no remote experiment was executed.

The initial preinstalled Python environments lacked Matplotlib and produced one plot-dependent failure plus one skip; that was an environment limitation, not a demonstrated PR regression. The final check used an isolated Python3.12 environment with the repository’s declared review requirements: all 160 tests passed in 13.898 seconds, with no skips. See `pr11-cpu-tests.log`. Remote branch head was rechecked after the audit and remained the reviewed SHA. The checkout is unchanged; no commit, push, merge, review post, chat message, annotation or GPU job was made.


## Evidence recovery follow-up

After the original review, the user-uploaded terminal transcript was recovered locally. It confirms job19608687 elapsed01:53:51, FAILED/1:0, sampler_exit=1, 1,561 new unique texts,150 selected from150 clips, and partial JSONL sizes. See `job19608687_evidence.txt`. The supplied script requests one H100; actual GPU allocation and source commit have not been independently recovered. Earlier statements that the transcript was unavailable describe the original audit scope and are superseded by this follow-up.


## Scheduler and saved-file confirmation — November8 follow-up

This update supersedes earlier historical-job allocation/text-recovery qualifications. User-pasted scheduler output confirms job19608687 allocated one H100 for01:53:51 (1.8975GPU-hours), FAILED/1:0. Saved selection_summary.txt confirms1,561 new unique reasoning texts,150 selected from150 distinct clips, and original parser-50 exclusion not verified. job_metadata.txt confirms Python3.12.16, H10080GB, sampler_exit=1, model7aba8293c09993f2e125c6819df05d7fa3e873ea, and fallback dataset39414de6f0ab867238ad6a0299fcd18b26081b42 because configs/dataset_revision.txt was absent. It must remain separate from the later team's dataset71c92e95a7b02b4febfd8c87dd38989bbec757ef sweep. These records support partial text recovery, not complete300-clip K16 success. Known distinct allocations now total at least10.5575GPU-hours; other teammates remain pending.

Source commit remains unknown. The full log exists on Palmetto; it has not been transferred or fully inspected in this review. See job19608687_evidence.txt and Zach_contribution_and_gpu.md. No new cluster work or annotation is needed to document these facts.
