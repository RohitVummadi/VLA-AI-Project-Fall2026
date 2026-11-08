# Zach Fogle — Week 4 contribution and GPU accounting

Reviewed PR11 head: `f8bee36423116a7cbf8f209539e2a2024b347383` (unchanged on recheck).

- Earlier work: Alpamayo1.5 K16/T1.0 sampling and recovery of 1,561 new unique reasoning texts; 150 selected from 150 distinct clips. The old parser-50 exclusion was not verified, and that batch is superseded by the new clean team packet.
- Current work: audited all nine final raw attempts, sampling settings, counts, dev membership, diversity, provenance, original-model baseline/oracle metrics, and publication hashes. All 160 CPU tests passed. Detailed findings are in this folder.
- These reviews were prepared with Codex assistance. They are a technical handoff; no GitHub approval or human annotation is represented.

## Historical job19608687

User-supplied Palmetto scheduler output now confirms **one H100**, elapsed **01:53:51**, FAILED and exit **1:0**. Count only the parent allocation, not its batch/extern/python steps: 6,831 seconds / 3,600 = **1.8975 allocated GPU-hours**.

The supplied contents of `selection_summary.txt` confirm **1,561 new unique reasoning texts**, **150 selected**, and **150 distinct clips**. Original parser-50 exclusion is explicitly **not verified**; the old batch is superseded for held-out validation.

The supplied `job_metadata.txt` confirms Python3.12.16, NVIDIA H10080GB HBM3 (81,559MiB), sampler_exit=1, model revision `7aba8293c09993f2e125c6819df05d7fa3e873ea`, and dataset revision `39414de6f0ab867238ad6a0299fcd18b26081b42`. The dataset pin file was absent, so the job used the recorded Week3 fallback. This differs from the later team's pinned dataset `71c92e95a7b02b4febfd8c87dd38989bbec757ef`; do not pool the attempts as one sweep.

The source commit remains **unknown**. The full log exists on Palmetto but has not been downloaded or fully inspected here. The new confirmations come from user-pasted command output, not a direct cluster query by the reviewer. Relevant output is preserved in `job19608687_evidence.txt`.

rvummad's separately recorded task total is8.6600 GPU-hours. Including this distinct historical Week4 job, known combined usage is at least **10.5575 GPU-hours**; other owners remain pending. This is separate from rvummad's ten-hour task cap.

150 annotation texts do not establish300 valid K16 groups. No new GPU jobs or annotation sheets were produced for this review. Isaac and Rohit remain the clean-batch annotators.
