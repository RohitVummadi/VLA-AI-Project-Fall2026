# Validation — October 30, 2026

41 CPU tests passed, no skips, on the existing isolated Python 3.12.13 review environment. Full output: cpu-validation.log. Shell syntax checks pass for both local automation scripts and all three Palmetto scripts. Git whitespace checks pass.

New acceptance tests cover: recomputation from complete raw observations; the correct 1,300-clip projection without multiplying K twice; complete report/three-figure generation; rejection of partial run sidecars, altered summaries, missing evidence and failed Slurm states even with exit_code=0; nested credential-pattern detection; rejection of model-weight files/symlinks before publication. Existing sampler, adapter, audit, serialization, seed bookkeeping, output protection and plotting checks remain included.

All generated acceptance fixtures are synthetic and temporary. They do not establish GPU execution, accuracy, timing or access. No real current job artifacts were accessible from this chat at validation time. Current evidence status is therefore WAITING, not READY. The publisher's actual GitHub push and Palmetto monitoring require user authentication; shell checks do not claim an end-to-end authenticated run.
