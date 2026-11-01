# Student A acceptance checklist

The finalizer’s READY status covers the requested **Alpamayo 1.5** pipeline below. It cannot certify another student’s deliverables or the final combined team PDF.

| Requirement | Check / evidence |
|---|---|
| NVIDIA stock inference first | Stock minADE log, copied SDPA source and provenance, batch command order |
| 10 real fixed dev IDs | `configs/ten_clips.txt`, selection seed 42, Student B source commit `0056ecf87407b4f119905b62d408ebfe6c1608fc`; exact list checked against all runs |
| K=1,4,8,16 runtime/VRAM | 3 fresh-process repeats/K × 10 clips; raw metric/sample sidecars audited; summary recomputed and matched |
| K=16 JSONL | 160 sample pairs, exact IDs/sample indices, finite 64×3 xyz, nonempty reasoning, null log_prob |
| Provenance | Same sampler/settings/model/data/GPU/software across benchmarks and K16 output; source digests retained |
| GPU evidence | Verified environment, H100 GPU log, upstream commit, Slurm COMPLETED/0:0 and job-exit=0 |
| CPU checks | Test log with final OK and no skips; fake-model tests are not GPU performance evidence |
| Figures | Three distinct clips’ sample-0 trajectories, full paired reasoning in report and HTML gallery |
| 1,300-clip estimate | Measured mean K16 call duration × 1300 / 3600, no extra ×16 |
| Report questions (a)–(e) | Source-based answers in report, actual reasoning uniqueness counts when available |
| Package | Browsable evidence plus report/CSV/JSON/manifest; portable zip includes producing branch source |
| Failure handling | BLOCKED report with available partial evidence; no false READY from exit=0 alone |

## Separately tracked broader assignment work

The existing 1.5-only job does not run the separate Alpamayo 1 comparison, fixed-reasoning/J-action experiments or GPU same/different-seed replay. The original broader two-model workflow is retained in `scripts/palmetto_gpu.sbatch`; it requires separate verified model environments and GPU runs. CUDA graph benchmarking is optional for the current requested pipeline, and is not performed before required outputs. Full-team report assembly, other roles, paper draft and teammate review remain the team’s responsibilities. No script substitutes a Week 2 `main.pdf` for a newly generated combined report.
