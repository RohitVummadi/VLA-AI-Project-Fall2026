# Student E - coordinator handoff from Student A

Final verified Student A experimental evidence, assembled November 1, 2026.

- Alpamayo 1.5: jobs 18789227 (baseline) and 18790456 (graphs/replay; original-model failures retained as diagnostics).
- Original Alpamayo 1.0: job 18889420, COMPLETED 0:0, 1,122 allocated seconds; every stage succeeded.
- Both models: K=1,4,8,16 with graphs off/on. 1.5 has 3 repeats (30 clip observations/configuration); 1.0 has 1 repeat (10/configuration). All runs use the same ten fixed dev clips, bfloat16, SDPA, temperature 0.6, top-p 0.98, base seed 42, t0=5.1 s, and generation limit 256.
- Final paired samples: 160 per model, 320 total; strict audits passed. Every trajectory has 64 xyz waypoints at 10 Hz in the ego frame.
- Reasoning handoff: 320 records, 111 distinct strings globally; exactly 50 distinct selected texts, 25 per model, with clip/sample/seed/source metadata and no fabricated intent labels.
- Both same-seed replay tests reproduce the four tested trajectories/texts exactly; changing the seed changes outputs. This is evidence for these tests, not a universal determinism guarantee.
- Original-model cluster CPU tests: 47 passed, no skips. Local full suite: 47 passed, no skips.

| Model | Graphs | K=16 mean s/clip | Peak allocated GiB | Peak reserved GiB | 1,300-clip inference GPU-h |
|---|---|---:|---:|---:|---:|
| 1.5 | off | 4.254835 | 34.976 | 37.521 | 1.536468 |
| 1.5 | on | 4.331484 | 62.571 | 72.506 | 1.564147 |
| 1 | off | 4.083216 | 34.606 | 37.455 | 1.474495 |
| 1 | on | 4.147842 | 61.410 | 70.738 | 1.497832 |

K=16 already includes all sixteen samples. Projection = 1300 * measured joint K=16 inference seconds / 3600. Do not multiply by sixteen again. Preparation-plus-inference projections appear in runtime_memory.csv and the report; they exclude startup/warmup/output writes. Clip distributions and cache state can change full-dataset cost. The two models were measured on different H100 nodes and with unequal repeat counts; these are runtime observations, not a controlled accuracy ranking.

Tracked allocation usage across the enumerated jobs is 6017 GPU-seconds = 1.671389 H100 GPU-hours. Count allocation rows only, not batch/extern/step rows. This includes the listed failed and successful attempts; it is not the account's entire project history. Cancelled pending jobs/backups consumed zero allocated runtime. See allocation_accounting.txt.

Recommendation from these measurements: use graphs off, particularly at K>=4. Graphs were slightly slower at K>=4 for 1.5 and at all measured K for 1.0, while retaining substantially more GPU memory. The full tables and exact-output comparisons are included.

## What to integrate

1. Use Student_A_Week3_Section.md as the editable Student A section and Student_A_Week3_Section.pdf as its checked visual reference. Preserve the exact settings, repeat counts, failure disclosure, null log_prob explanation, and answers (a)-(e).
2. Copy the runtime/memory table and cost projection from runtime_memory.csv. Keep GiB units explicit and do not sum runtime_s across sample rows.
3. Choose 2-3 of the six real PNG/SVG figures for the main report; retain the rest in the appendix. Pair each with the model, clip ID, sample ID, seed and full reasoning text already in the section. These predictions are not ground truth or evidence of driving safety.
4. Use paper_draft_student_a_contribution.md for Student A's Method/Implementation and Results contributions to the running paper draft. This does not supply other roles' paper sections.
5. The handoff folder includes both paired 160-row sample files and the 50-unique-text selection for Student C. No human intent annotations are claimed.
6. provenance/, run_registry.json and allocation_accounting.txt preserve supporting job/test/source evidence. Full raw benchmark and diagnostic artifacts are in the separate Student A package; the path on Palmetto is also in the report.

## Before submission - required coordinator actions

- Insert the actual private team GitHub file + commit hash or PR reference for Student A after Zach explicitly authorizes committing/pushing. No team commit/PR was created. Do not use NVIDIA's upstream commit as the team-code reference.
- Confirm the authorized repository owner has added the instructor, sayedpedramhaer@gmail.com, as requested. No invitation was sent by this workflow.
- Integrate Students B-D and E, the running paper draft, blockers, next-week plan and appendix in the instructor's required order.
- Add an allocation-budget note that the listed GPU-hours cover enumerated runs only.
- Export ONE team PDF named Project5_Week3_Report.pdf. The attached Student A section alone is not the full report.

No further Student A GPU experiment is needed for the measured Week 3 requirements. Publication reference and team-report integration remain human/team actions under the current authorization constraints. Nothing has been emailed or submitted.
