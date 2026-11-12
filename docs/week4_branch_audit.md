# Week4 branch audit

Checked all 13 remote branches on November7,2026 against working head 7a709ece06c72ba772f7f60f32ed42766600b888.

| Branch | Head | Finding |
|---|---|---|
| docs/restore-team-readmes | 5c9dd1975f7a | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| integrate-student-b-validation | a6f3a4d38f24 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| main | 0e5cdb4632d9 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| refresh-week3-human-review | fe717132a546 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| student-a-provenance-update | 73429c990c9b | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| student-a-sampling | 4121c1c8ffa9 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| student-b-week3 | 0056ecf87407 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| student-e-completion | 144d848f1f93 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| student-e/robustness | 420298d69b84 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| traj-intent | 6373f3b84d4c | Only unintegrated branch. Useful egomotion-only loader and offline NPZ layout. Nudge thresholds conflict with Week4 instructor values. No real1300-clip result or new human annotation scores are committed here. |
| week4-b | 0e5cdb4632d9 | Identical to main at0e5cdb4; no separate new Week4 B implementation. |
| week4-perturbation-runner-rohit | c0ccd325d508 | All branch commits are already ancestors of the audited working head. No unintegrated update to import. |
| week4/offline-completion | 7a709ece06c7 | Current work branch and PR11; all available deliverables are published here while review is pending. |

The only unmerged work is Adeniyi PR12. Its exporter saves real futures in an offline NPZ layout, which we reused from the verified existing export without rerunning data/model inference. Its nudge policy1-2m/below20degrees is incompatible with the instructor 0.5-2m/below15degrees. The alternate policy is not substituted into experiments.

Historical parser-development sheets and Week3 results remain historical. No new independently scored150-text batch or completed Week4 model sweep was found in another branch. The audit uses ancestry and all five unique commits/four changed files from traj-intent. The exact branch heads and paths are recorded in eval/reports/week4/branch_audit.json.
