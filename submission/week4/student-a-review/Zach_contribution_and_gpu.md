# Zach Fogle — Week 4 contribution and GPU accounting

Reviewed PR11 head: `f8bee36423116a7cbf8f209539e2a2024b347383` (unchanged on recheck).

- Earlier work: Alpamayo1.5 K16/T1.0 sampling and recovery of 1,561 new unique reasoning texts; 150 selected from 150 distinct clips. The old parser-50 exclusion was not verified, and that batch is superseded by the new clean team packet.
- Current work: audited all nine final raw attempts, sampling settings, counts, dev membership, diversity, provenance, original-model baseline/oracle metrics, and publication hashes. All 160 CPU tests passed. Detailed findings are in this folder.
- These reviews were prepared with Codex assistance. They are a technical handoff; no GitHub approval or human annotation is represented.

## Historical job19608687

Uploaded terminal transcript confirms FAILED, elapsed01:53:51, exit1:0; sampler_exit=1, empty-reasoning failure, 1,561 unique texts, 150 selected, and partial output paths/sizes. Relevant excerpts are in job19608687_evidence.txt.

The supplied submission script requests one H100. On that one-GPU basis: 6,831 seconds / 3,600 = **1.8975 allocated GPU-hours**. Actual GPU allocation details have not been freshly queried; source commit and full original job log remain unavailable. The ledger explicitly preserves this qualification.

rvummad's separate recorded task total is8.6600 GPU-hours. With this distinct historical Week4 job, known combined usage is at least10.5575 GPU-hours, subject to the one-H100 allocation confirmation; other owners remain pending. This is separate from rvummad's ten-hour task cap.

150 annotation texts do not establish300 valid K16 groups. No new GPU jobs or annotation sheets were produced for this review. Isaac and Rohit remain the clean-batch annotators.
