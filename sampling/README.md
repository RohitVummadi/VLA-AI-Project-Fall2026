# Student A sampler

See the [branch README](../README.md) and [runbook](../docs/student-a/RUNBOOK.md).

Use `python -m sampling.sample --help`. Literal IDs use `--clip-ids`; a manifest uses `--clip-ids-file`. This replaces the initial sampler's file-valued `--clip-ids` argument. The reviewed implementation supports 1.5 and 1 via separate official model environments, with SDPA default and strict finite JSONL/audits.

Benchmarks use `python -m sampling.benchmark --output-dir /fresh/path -- --model 1.5 --clip-ids-file configs/ten_clips.txt`. Model inference runs only on an allocated compute node. The `scripts/run_15.sbatch` entry point handles the required stock-first order.

Token log_prob remains null. runtime_s is whole-K latency repeated across sample rows. Source findings (a)-(e) are in docs/student-a/research.md; actual report/evidence status is in submission/student-a/LATEST.md.
