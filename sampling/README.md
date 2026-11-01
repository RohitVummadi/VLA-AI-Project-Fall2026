# Student A sampler

Both Alpamayo 1.5 and original Alpamayo 1 are verified on Palmetto H100. See [the final report and handoff](../submission/student-a/LATEST.md).

Use `python -m sampling.sample --help` from the repository root with the matching official model environment. Literal clip IDs use `--clip-ids`; a manifest uses `--clip-ids-file`. Outputs use strict finite JSONL validation and one row per paired reasoning/trajectory sample. Inference requires an allocated compute-node GPU.

K=8 alone retries empty-reasoning samples up to twice, retaining valid pairs and recording every rejection in a `.malformed.jsonl` sidecar. Retry time is included. Exhausted retries fail honestly. Other K values retain strict behavior. Original Alpamayo 1 gets fresh input dictionaries for each inference call because the upstream wrapper pops `input_ids`; Alpamayo 1.5's call-input branch is unchanged.

`log_prob` is null because the public wrapper does not return it. `runtime_s` is whole-K latency repeated per row; do not sum it across sample rows. The final report answers (a)-(e), records all settings and software revisions, and reports measured runtime/memory and projections. Exact historical per-model source snapshots are under `submission/student-a/week3-final/source_snapshots/`.

`scripts/recover_r1.sbatch` runs only original-model work; `scripts/finish_remaining.sbatch` records the prior mixed follow-up. These preserve the historical commands and cluster paths. Do not resubmit completed experiments just to obtain the results; download the handoff instead.
