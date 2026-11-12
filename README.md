# VLA / CoRS, Fall 2026

Team repository for Alpamayo reasoning and trajectory sampling, evaluation, and camera perturbations. Parser v3, agreement, V0/V1/V2 selection and evaluation tools are implemented. All 1,300 pinned futures and provisional labels are exported. Real clean/noisy GPU smoke tests passed; the full dev sweep is running with model-format failures preserved. Independent human validation and complete model-performance results remain pending.

## Where to start

| Component | Location | Current contents |
| --- | --- | --- |
| Sampling, Student A | [sampling/](sampling/README.md) | Alpamayo 1 and 1.5 sampling, runtime and GPU-memory benchmarks |
| Splits and evaluation, Student B | [eval/metrics.py](eval/metrics.py), [configs/splits/](configs/splits/) | Dev/test CSVs, ADE/FDE, paired bootstrap confidence intervals |
| Camera perturbations, Student E | [perturb/](perturb/README.md) | Six perturbations at three severity levels, tests, example-grid generator |
| Parsing and selection | [parsing/](parsing/), [selection/](selection/) | Parser v3, provisional motion extractor, V0/V1/V2 selector and agreement |
| Run settings and tools | [configs/](configs/), [scripts/](scripts/) | Clip manifests, benchmark settings, cluster and evidence scripts |

## Week 4

Start with [the published Week 4 snapshot](submission/week4/README.md), [the combined draft PDF](submission/week4/Project5_Week4_Report.pdf), [remaining work from the emails](docs/week4_remaining_work.md), and [the audit of all 13 branches](docs/week4_branch_audit.md).

See [the execution plan](docs/week4_plan.md) and [current status](docs/week4_status.txt). Human annotation scoring requires two independently completed reviewer sheets, adjudicated labels and an explicit parser hash. The new tools have synthetic tests; stored Week 3 diagnostics are not the 300-clip Week 4 sweep.

## Reports and experimental evidence

- [Student A's latest handoff](submission/student-a/LATEST.md): reports, paired samples, runtime/memory tables, figures, archives, and exact source snapshots for Alpamayo 1 and 1.5.
- [Week 3 team report PDF](output/pdf/Project5_Week3_Report.pdf) and [editable LaTeX sources](eval/reports/week3/Project5_Week3_Report.tex). This report and Student A's later handoff were assembled separately; their presence does not establish that the team PDF includes the latest handoff.
- [Week 2 literature review](main.pdf).

Student A's published handoff contains 320 final paired samples across both models and 16 model/K/CUDA-graph configurations. Read its report for settings, repeat counts, and limitations. Perturbation tests and demo figures validate the image component; they do not establish model robustness results.

Older status notes in [docs/history/](docs/history/), dated Student A validation/setup documents, and archived report checklists describe their original runs. They can say results or publication were pending. Use the latest handoff for Student A's delivered results. Preserve archived files and their checksums.

## Local checks

Run these commands from the repository root in an environment with NumPy, Matplotlib, Pillow, and pytest:

```sh
python -m pip install -r requirements-review.txt -r perturb/requirements.txt
python -m unittest discover -s tests -v
python -m pytest -q eval/test_metrics.py perturb/test_perturb.py
```

These are CPU component checks. They do not require model weights or a GPU. The pinned perturbation dependencies record its tested Python 3.14 environment; GPU inference uses separate official Python 3.12 model environments. See the [sampling guide](sampling/README.md) for GPU requirements and commands.

## Shared output contract

Write one JSONL row per paired reasoning and trajectory sample. The [sampler validator](sampling/common.py) requires:

`clip_id`, `sample_id`, `model`, `temperature`, `seed`, `reasoning_text`, `trajectory`, `log_prob`, `runtime_s`, and `perturbation`.

- `trajectory` contains 64 finite xyz waypoints in the ego frame at 10 Hz, from 0.1 to 6.4 seconds after the prediction origin.
- `reasoning_text` must be nonempty. `log_prob` is `null` when the model API does not expose it.
- `runtime_s` is the whole-K inference latency repeated in each row. Use one timing measurement per clip; do not sum repeated row values.
- Clean runs write `perturbation: null`. Corrupted-input runs record condition, severity, value, and a separate clip-specific perturbation seed.

Keep full run outputs in shared Palmetto storage. Reviewed Student A handoff files under `submission/student-a/` are the tracked evidence exception. Keep credentials, model weights, raw datasets, and local run artifacts out of commits.

## Evaluation and team workflow

`trajectory_metrics` accepts matching arrays shaped `(N, 64, 2)` or `(N, 64, 3)` and evaluates x-y error in meters at 1, 3, and 6.4 seconds. Align predictions and ground truth by clip, time, and ego frame before calling it. `paired_bootstrap_ci` compares aligned per-clip scores using 1,000 resamples and a 95% interval by default.

Tune only on the dev split. Freeze hyperparameters in `configs/` through a pull request before test evaluation. Reuse cached outputs only when inputs and run settings match, use fixed seeds, and retain run provenance.

Keep the team repository private as required by the assignment. Create a branch from current `main`, open a pull request targeting `main`, and obtain at least one teammate approval before merging. See the component guides for their interfaces and remaining integration work.

The [Week 4 run plan](docs/week4_plan.md) contains the 20-clip manifest, four run commands, comparison command, and remaining team inputs.

Branch cleanup candidates and retained work: [review](docs/week4_branch_cleanup_review.txt). Nine reviewed merged/duplicate remote branches were removed after approval; main and the three open-PR branches remain.
