# Part 2: available-data headroom results

Alpamayo 1 (supervised-only), temperature 0.6, all 300 dev clips. No new model runs. Dataset revision: 71c92e95a7b02b4febfd8c87dd38989bbec757ef.

| Horizon | Default ADE | Random ADE | Oracle ADE | Default FDE | Random FDE | Oracle FDE |
|---|---:|---:|---:|---:|---:|---:|
| 1s | 0.04686 | 0.04448 | 0.03432 | 0.12277 | 0.11611 | 0.08368 |
| 3s | 0.42007 | 0.40240 | 0.20282 | 1.23441 | 1.18950 | 0.47978 |
| 6.4s | 1.97049 | 1.94437 | 0.58759 | 5.94886 | 5.93300 | 1.68453 |

Oracle best-of-16 ADE@6.4s reduction: 70.18% (paired clip-bootstrap 95% CI 67.01% to 73.12%; 5,000 resamples).

Oracle selection minimizes ADE@6.4s; the selected candidate is used for all horizons and both metrics. Random-of-K averages ten uniform draws per clip. Stop/decelerate and turn/lane-change strata overlap. See headroom.csv for all strata and K=1,2,4,8,16.

The independent recomputation matches the branch report default and oracle means at every horizon/K. Random draws use the notebook evaluator seed scheme and can differ from the archived report.

Limitations: only model 1 at T=0.6 is complete. Full model 1.5 comparisons, other temperatures, K=32 and best-temperature selection remain unavailable; instructor check (a) is not established. Clip bootstrap assumes independent clips.
