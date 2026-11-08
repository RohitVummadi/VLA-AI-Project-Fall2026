# What remains for Week4

The November4 task email controls this week. The October20 email supplies standing report rules. November6 confirms expected access activation, not that any experiment succeeded. Deadline: November 11,2026.

| Owner | Requirement | Status | Evidence and next step |
|---|---|---|---|
| All | One self-contained PDF named Project5_Week4_Report.pdf by November 11 | draft | submission/week4/Project5_Week4_Report.pdf. Finish measurements/reviews before final submission; do not use separate individual reports. |
| All | Standing report order: summary, role sections, answers, paper, blockers, next-week plan, appendix | implemented | scripts/build_week4_report.py. Every empirical result must identify script and source commit or PR. |
| A Zach | Both models on300dev:K1 seed42, K16 temperatures.6/.8/1; model1.5 K32/T1 | running | scripts/week4_recovery.sbatch. Original-model K1 and K16/T0.6 are complete300/300. All model1.5 attempts have native-format failures. Later original-model configurations and perturbations remain in progress. |
| A Zach | Graphs off,top-p.98,80GB A100/H100, exact allocation hours | verified | eval/reports/week4/access_and_execution_snapshot.json. Task allocations are bounded below the user-approved ten hours; team-wide total still needs other owners. |
| A Zach | Diversity mean,median,distribution: reasoning,parsed intents,pairwise ADE | implemented_pending_results | sampling/diversity.py. Original-model K16/T0.6 has complete300-dev diversity with distributions in the report. Failed model1.5 candidates remain conditional diagnostics. |
| A Zach | V0 all-trajectory medoid,V1 text-majority,V2 agreement-weighted medoid | implemented_pending_results | selection/cors.py. Real dev numbers depend on valid saved outputs and independently reviewed parser/extractor. |
| B Owen | Pinned dataset and unchanged dev/test membership | verified | configs/dataset_revision.txt. Experiments use71c92e95a7b02b4febfd8c87dd38989bbec757ef. Original split revision remains unknown. |
| B Owen | ADE/FDE1,3,6.4s:default,ten-draw random,oracle | implemented_pending_results | eval/headroom.py. Original-model K16/T0.6 with matching K1 is evaluated for300 dev clips. The model1.5 baseline remains failed, blocking its full comparisons. |
| B Owen | K curves1/2/4/8/16/32,strata,paired95% bootstrap intervals | implemented_pending_results | eval/headroom.py. Use saved sample subsets; no extra GPU run needed. |
| B Owen | 4.8x2m oriented collision proxy,reference-frame and time alignment | implemented_not_validated | eval/collision.py. Corrected boxes fully cover1080 clips;129 partial and91 unavailable. |
| B Owen | Ground-truth collision sanity nearzero | unresolved | eval/reports/week4/real_ground_truth_summary.json. 30/1080 overlap,2.7778%. Large persistent cases were investigated. Resolve frame/box/footprint cause before trusting rates. |
| B Owen | Dev failure threshold starts2m,target15-30% | implemented_pending_results | eval/headroom.py. Original-model baseline gives34.33% failures at2m; the dev-only2.94748m proposal gives20%. Human review and freezing remain required. |
| C Isaac | UNSPECIFIED defaults,UNKNOWN ambiguity,separate NUDGE labels | implemented | parsing/intent.py. Do not replace the frozen parser with older branch rules. |
| C Isaac | 150 new texts,all five language strata,exclude old50development texts | prepared_human_required | submission/week4/annotation/traceable_150.150 unique dev texts,75/model, every language target met; exact raw sample provenance, old-development exclusions and blank reviewer sheets verified. Both source attempts have explicitly recorded failures. Original supplied CSV remains unchanged and unverified. |
| C Isaac and Rohit or Zach | Two independent annotators,names/dates,adjudication | human_required | parsing/annotation_guidelines.md. No human-labeled 150-text batch is supplied yet. Do not use AI labels as either reviewer. |
| C Isaac | Freeze parser before scoring; longitudinal/lateral kappa,accuracy,confusion matrices,ten common errors | implemented_human_required | scripts/score_annotations.py. No rule changes based on the scored batch; a new parser needs a new held-out batch. |
| C Isaac | Agreement:exclude unspecified/unknown,neutral.5,required partial credit | implemented | selection/agreement.py. Unit tests cover exact matches,partial matches,empty specified-field set and deterministic ties. |
| D Adeniyi and Owen | All 1,300 real futures and clip_id,long,lat labels | measured_provisional | configs/gt_intents.csv. Zero extraction failures; label meanings remain uncalibrated until independent review. |
| D Adeniyi and Owen | Nudge peak.5-2m and heading<15deg; lane-change2-5m/<20deg;turn30deg/5m | implemented_provisional | selection/traj_intent.py. PR12 uses different nudge thresholds; preserve it separately until reconciled with the instructor. |
| D Adeniyi and Owen | Compare STOP/DECELERATE and TURN with split flags; list every disagreement | measured | eval/reports/week4/real_turn_only_disagreements.csv. 1286/1300=98.9231%,14 disagreements. Including lane changes instead yields87%,169 cases. Neither is accuracy. |
| D Adeniyi and Owen | Thirty real camera/future examples,5eachgroup,12main/18appendix | prepared_human_required | submission/week4/human-review/Student_D_Review_Package.zip. Both owners must independently judge labels and record threshold decisions/reasons, then rerun affected extraction/evaluation. |
| D Adeniyi and Owen | Named division of work and handoff by November 11 | partly_complete | submission/week4/student-d/gt_trajectories.npz. NPZ uses Adeniyi export layout populated from the verified futures. Final owner statements and review decisions remain needed. |
| E Rohit | 20dev clean/noise/dark/fog,severity2,K8,T.8 | running | scripts/week4_recovery.sbatch. Real loader-boundary grid exists. Full20-clip trajectory deviation and majority-change results are pending. |
| E Rohit | Confirmed C1-C4,agreement/group/medoid/confidence equations,experimental setup | draft_implemented | eval/reports/week4/paper_draft.tex. Claims are research contributions being tested, not completed evidence. |
| E Rohit | Page1 checks:a oracle>=20% lower,b diverse clips>=15%,c each parser field>=85% | pending | eval/go_nogo.py. Checks require matching full 300-dev results and independent150-text scores. Missing evidence is not a numerical failure. |
| E Rohit | Baseline agreement and says-stop-but-moves rate for both models | implemented_pending_results | eval/selection_results.py. Documented motion-label proxy; full results remain blocked by incomplete valid runs. |
| E Rohit | Team-wide allocated GPU-hours,not inference-only time | partly_measured | submission/week4/team_gpu_hours.csv. rvummad task usage is recorded. Get other owners actual Week4 allocations rather than assuming zero or reusing Week3 totals. |
| E Rohit | Current Pinocchio and DriveVer release check | bounded_recheck | eval/reports/week4/baseline_watch.txt. DriveVer paper record rechecked; no runnable link located there. Pinocchio page inaccessible; current availability unresolved. |
| E Rohit | Carry forward related work and weekly report standing rules | draft_implemented | scripts/build_week4_report.py. Historical15-paper release classifications remain datedOctober 25; do not call them a fresh full release audit. |
| E Rohit | Confirm instructor private-repository access and coordinate final submission | unverified | docs/week4_remaining_work.md. Repository privacy verified. Instructor collaborator identity/access and final email submission are not verified or performed. |
| Team | Resolve November 11 deadline versus November 12 prototype target | clarification_needed | docs/week4_remaining_work.md. Use the explicit November 11 report deadline; do not infer an extension. |
| Team | Teammate review before merge | approval_required | https://github.com/RohitVummadi/VLA-AI-Project-Fall2026/pull/11. Publication updates the draft branch; no merge or message to others is authorized by an attached email. |
| User plan | Confidence risk-coverage with stability1 and savedK1 fallback | implemented_pending_results | eval/confidence.py. Tie-aware curves and savedK1 fallback behavior are evaluated for original-modelK16/T0.6. Thresholds remain proposals; no conservative/safe fallback claim. |

## Immediate blockers

1. Finish the remaining original-Alpamayo and perturbation sweep. All five Alpamayo1.5 attempts have now closed: valid/failed counts are299/1 (K1T0.6),297/3 (K16T0.6),287/13 (K16T0.8),254/46 (K16T1),239/61 (K32T1). All errors concern empty reasoning. Resolve invalid-native-output handling without deleting, replacing or silently relabeling clips. Conditional diversity is not full-dev performance or a temperature-selection result. CPU input checks and a direct official API control reproduced one native failure without a wrapper discrepancy; see docs/week4_native_failure_findings.txt and the instructor question (sent by Rohit on November8; reply pending). Original-modelK1 andK16/T0.6 are complete300/300 and evaluated. Later configurations remain pending or failed as explicitly recorded.
2. Obtain two independent150-text annotations and adjudication, plus two independent30-example extractor reviews. Keep parser/guideline hashes frozen.
3. Resolve the persistent ground-truth box overlaps before interpreting collision rates.
4. Gather other teammates Week4 GPU allocations and confirm instructor repository access.
5. Produce the final self-contained PDF with actual results, source references and the required section order. Clarify the contradictory prototype date; the report deadline remains November 11.

No email was sent and no collaborator invitation or merge was performed from quoted email instructions. The current report and review material are drafts until the remaining measurements and human gates are complete.

The formal perturbation CLI also rejects any K8 slot-recovery events. Conditional single-sample replacements remain in the raw diagnostics and must not be reported as untouched paired draws. This guard does not modify the running sampler.
