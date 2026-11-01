# Student A - Alpamayo model and inference

Zach Fogle's Week 3 model/inference implementation and verified results for the VLA/CoRS team.

**[Final Student A report and handoff](submission/student-a/LATEST.md)** | [Sampler usage](sampling/README.md) | [API research](docs/student-a/research.md)

## Completed experiments

- Alpamayo 1.5 stock, ten-clip samples and K=1/4/8/16 benchmarks, graphs off/on: three repeats per configuration.
- Original Alpamayo 1 stock, ten-clip samples and K=1/4/8/16 benchmarks, graphs off/on: one repeat per configuration.
- Both models: 160 strictly validated final paired samples each, same/different-seed checks, and three real trajectory examples each.
- All 16 benchmark configurations are audited; 320 final paired samples and 50 selected unique reasoning texts are delivered.
- Original-model job 18889420 completed with all stages passing and 47 passing CPU tests. Raw job/source provenance is included in the handoff.

The original K=8 failure is recovered only when K==8, without schema relaxation or resampling valid pairs. Original Alpamayo 1 receives per-call copies of its input dictionaries because the upstream wrapper consumes input_ids during warmup. Neither change patches NVIDIA source or checkpoints. Exact historical source snapshots preserve the code that produced each model's results.

## Download or inspect

See [submission/student-a/week3-final](submission/student-a/week3-final) for the PDF/editable report, runtime/memory CSV, figures, samples, tests/provenance, Student A archive and Student E coordinator archive. The completed experiments do not need rerunning to obtain these outputs. Prior status/watch scripts remain historical and must not be used to infer that results are still pending.

## Reproduce

Use the corresponding official Python 3.12 model environment and gated dataset/weights on an allocated compute-node GPU. `python -m sampling.sample --help` describes inputs. `python -m sampling.benchmark --output-dir FRESH_DIRECTORY --ks 1 4 8 16 --repeats 1 -- --model 1 --attention sdpa --clip-ids-file configs/ten_clips.txt` benchmarks the original model; use `--model 1.5` with its environment for 1.5. Add `--cuda-graph` to measure that mode. Preserve the documented seed/settings and a fresh output path.

`runtime_s` is whole-K latency repeated in each sample row; use one metric per clip. Project 1,300-clip GPU-hours as `1300 * mean_K16_seconds / 3600`, without multiplying by sixteen again. `log_prob` remains null because the public wrapper does not expose it. The report states exclusions and development-set limitations.

## Team integration

Other team components and the existing main.pdf are preserved. Student E must integrate this section with Students B-D/E into the single Project5_Week3_Report.pdf. The package was assembled before publication was authorized and retains that historical validation state; it does not claim a team commit existed when experiments executed. Use exact source fingerprints and the published commit reference for reproducibility.

Keep the team repository private as required by the assignment. Work on the Student A branch, review through a pull request, and obtain teammate approval before merging. This workflow does not merge to main, invite collaborators, or send the report.
