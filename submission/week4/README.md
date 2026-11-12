Pedram response status, November 11, 2026: The team contacted Pedram about handling invalid Alpamayo 1.5 outputs. No response has been received. Failure-handling guidance and the full-dev go/no-go checks remain pending.

Current report:40 pages;187 passing workflow tests; all40 PDF pages rendered and inspected. Matching second review and Cohen kappa are complete.

Latest paired annotation review, November11

Rohit returned the completed matching150-text workbook. All IDs/texts match Isaac exactly; both fields,names and dates are populated on all150 rows. Before reconciliation: longitudinal141/150 agreement (94.0%), Cohen kappa0.9143183549; lateral149/150 agreement (99.3333%), kappa0.9908380161. There are9 longitudinal and1 lateral differences on10 texts. UNSPECIFIED/UNKNOWN are included and no partial credit is used in nominal kappa.

Both original reviews are preserved. Isaac's labels and parser accuracy86.0%/94.7% remain the primary reference per the user. The10 differences include STOP/DECELERATE and KEEP/LANE_CHANGE, and are preserved in annotation/isaac_rohit_comparison/disagreements.csv. No joint adjudication is claimed. Earlier batch overlap and unconfirmed freeze timing still prevent a clean held-out check(c). No parser rules changed and no GPU run was added.

The matching second review and kappa calculation are complete. Remaining annotation issues are held-out eligibility/freeze evidence and any instructor-required joint reconciliation. Pedram's guidance/full-dev1.5 checks, collision validity and teammate report approval remain pending. Earlier status notes below are historical.

Current combined report:40 pages. All185 workflow tests pass; all40 final PDF pages rendered and inspected. Full20-clip fog comparison is complete.

November11 fresh fog repeat completed

Fog is assigned to Rohit with Zach helping. Rohit ran the same fixed20 dev clips under clean and severity2 fog, with Alpamayo1.5, K8, T0.8, top-p0.98, base seed43 in both arms, and unchanged model/dataset revisions. This was one predeclared inference attempt with automatic recovery disabled. All20 clean and20 fog clips passed,160 samples per arm, zero native failures and zero recovery calls.

Fresh fog result: mean prediction deviation1.116802903m;3/19 comparable majority-intent changes (15.79%), one tied clip. The same preserved Isaac parser is used. This is a separately versioned seed43 repeat; no old sample was replaced. The seed42 18-clip result remains archived. The full20-clip fog task is now measured. Parser validation remains provisional.

The first launch,20180427, failed only during dataset initialization because offline mode blocked a required metadata request; it produced zero samples and used191 GPU-seconds. The corrected launch20181036 completed, using509 GPU-seconds. New total700 GPU-seconds; tracked task allocation31876 seconds=8.85444 GPU-hours, within36000 seconds. Other owners' team totals remain unspecified.

Baseline release watch refreshed November11: no author-linked runnable code/checkpoint found in inspected DriveVer paper pages; Pinocchio project page remains inaccessible and release unverified. Neither baseline installed or evaluated.

Rohit's previously returned workbook labels a different150-text batch, with zero normalized text overlap with Isaac's batch. His second-review workbook remains blank. No Cohen kappa or completed paired review is claimed. Isaac's scores remain the primary reference. Pedram's failure-handling reply, full-dev1.5 checks, held-out eligibility, collision validity and teammate approval remain pending.

Earlier updates below preserve historical status.

Current combined report:39 pages. Validation:183 passing tests, all39 pages rendered and inspected.

Latest saved-output update, November 11

Items2/3/4 now have all results supported by saved files. Isaac's preserved parser (SHA256 2efba6b713290ed6e89eaf463bdd5a184593bec405cddb32a0e41d15727c0a01) is used for the new diagnostics. Historical selector/diversity and perturbation results retain their original producing parser.

Alpamayo1.5 K16 diversity: T0.6=184/297 (61.95%),3 failures; T0.8=218/287 (75.96%),13 failures; T1.0=228/254 (89.76%),46 failures. Counts are all complete candidate groups, independent of K1 coverage. Owen's accepted matched headroom/CI results remain unchanged:296/286/254 clips for these temperatures. Full300-clip checks and best-temperature selection remain incomplete.

Standalone K1 baseline rates: Alpamayo1,300/300 valid, mean field agreement44.50%, non-STOP motion10/28 STOP texts=35.71%; Alpamayo1.5,299/300 valid, agreement38.88%, non-STOP motion13/31 STOP texts=41.94%. These use all available baseline clips, not K16 intersections. Motion mismatch is an extractor proxy, not verified physical stopping.

Perturbations under the same parser: noise20 clips,0.74279m deviation,0/17 majority changes,3 tied; darkening20 clips,1.28385m,0/16 changes,4 tied; fog untouched18-clip subset,1.08934m,1/15 changes,3 tied. Both recovered clips and their clean counterparts are excluded completely. The requested20-clip fog result remains incomplete. No new GPU inference or allocated GPU-hours.

Remaining: full-dev native-output failure handling/instructor guidance; protocol-compliant held-out validation if required; the full20-clip fog comparison; collision physical validity; other owners' GPU totals; refreshed baseline watch and final teammate review. Source files and36 remote/local hashes were checked. Current evidence is report-inputs/saved_output_diagnostics.json plus saved_output_import_receipt.json.

Earlier dated updates below are historical. This update takes precedence for items2/3/4.

## Primary Isaac annotation reference selected November11

The user selected Isaac's uploaded150-row batch as the primary working reference. Source maindf8837ef4e94857871b3bb38b813343bb366cb66. His latest parser reproduces129/150 longitudinal (86.0%) and142/150 lateral (94.7%). These single-reference scores are now on page1 and in Student C with confusion matrices and common errors. Source files and date-normalized annotations are preserved in annotation/isaac_primary_reference. Existing experiment parser and trajectory results are unchanged.

The percentages exceed85% numerically, but formal held-out validation is not established: one annotator provides the reference; the source batch is the older superseded traceable150 and10 normalized texts overlap the original150 exclusion set with partial schema-development use; freeze timing and untouched eligibility remain unconfirmed. No Cohen kappa or adjudication is claimed. Rohit's completed review concerns a different150-text batch with zero text overlap and is secondary, not paired by R001-R150 IDs. The clean replacement remains available.

Earlier dated updates below preserve the project history. The primary-reference status above takes precedence for annotations.

## Final co-owner reconciliation update November 11

Current report:34 pages;175 workflow tests pass. All34 final pages were rendered and checked. Older counts/status sections below are historical.

Owen's addendum and B-Week-4 commit9ae6d8bc8528f5873988249f2f0575b30881a5a7 report that Owen and Adeniyi retained all14 original settings, with both names and November11 in the finalized CSV. Canonical nudge range is restored to0.5-2.0m, heading below15 degrees. The earlier1.0m user-directed revision is archived as a comparison under student-d/threshold-revision/comparison_1m. It is not the co-owners' finalized version.

All1300 saved futures reproduce the original labels: NUDGE_LEFT140, NUDGE_RIGHT166, UNKNOWN267, KEEP383.162 labels are restored from the1.0m variant (47dev,115test). The complete300-dev original-model selector rerun reproduces all original selections and metrics: V2 ADE1.4985m, default agreement0.4425. The1.0m comparison has V2 ADE1.5114m and2 different V2 choices. Confidence and overlap summaries use canonical0.5m; failure threshold remains2.95m. No new GPU inference occurred.

Owen reports all9 clear no and16 uncertain field judgments reconciled, retaining original labels under geometric rules and documenting semantic limits. The25-row record is a field-level reconciliation, not25 separate clips. This does not retroactively establish independent human review provenance or population accuracy. Original judgments remain preserved.

Collision follow-up: Owen fixed his local half-turn interpolation issue and reports10 collision/adapter tests passed. The team's archived alignment and active implementation already handle rectangle half-turn equivalence. The five raw-frame GT overlaps remain:5/242 fully observed dev clips,33 partial and25 unavailable. No boxes were removed; actor identity/reference conventions remain unresolved. Source code snapshots are preserved for attribution, not substituted for the team's incompatible adapter interface.

Remaining: independent150-text human annotations and frozen-parser scoring; native model-output guidance and incomplete full-dev1.5 checks; unresolved collision validity; other team GPU allocations, instructor access/guidance and final report submission. The Rohit annotation draft is AI-generated and does not close the human annotation requirement. Isaac should finish independent labels before consulting that draft.

## Applied Student D CSV revision November 11

Current report:34 pages. All172 workflow tests pass and all34 final pages were rendered and checked. Older page/test counts below are historical.

The user explicitly authorized application of the supplied proposed threshold_decisions.csv. Minimum nudge peak is now1.0m; all13 other listed values remain unchanged. The source CSV is preserved byte-for-byte in configs/extractor_threshold_decisions.csv and student-d/threshold-revision. Reviewer names and decision date are still blank; application is user-authorized, not a claimed joint reviewer or instructor decision. Separate approval provenance is in configs/extractor_threshold_approval.json.

All1300 saved futures were rerun offline.162 lateral labels changed from NUDGE to UNKNOWN,47 dev and115 test clips. UNKNOWN increases267->429, NUDGE_LEFT140->67, NUDGE_RIGHT166->77; KEEP383 and every longitudinal/TURN/LANE_CHANGE label remain unchanged. Seven original review examples changed label and require renewed confirmation. Test futures were used only for assigned extractor validation, not model evaluation or parameter search.

The complete300-dev original-model K16/T0.6 selection evaluation was rerun using saved raw outputs and the frozen parser/failure rule. V0/V1 selections are unchanged; V2 changes2 samples. V2 ADE@6.4s changes1.4985m->1.5114m and default agreement0.4425->0.4342. Updated confidence, STOP-motion and collision summaries accompany the report. No GPU work was added. Incomplete configurations remain excluded from full-dev claims.

The original0.5m extractor, labels, selection result, report and manifest remain under student-d/threshold-revision/before. Original review sheets and plots still describe that source revision and have not been relabeled. Historical diagnostics use the archived extractor. Reproduce current labels with `python -m scripts.refresh_extractor_revision`; existing source archives provide the inputs for the complete dev evaluation.

## Student D review update, November 10

Current report:33 pages;168 workflow tests passed. All33 final pages were rendered and checked. Earlier page counts below describe historical snapshots.

Use human-review/Student_D_Review_Working.zip for the repaired derivative package. Source packages remain unchanged. Reproduce measurements with `python -m scripts.review_extractor_diagnostics`.

Adeniyi supplied all30 second-review judgments and a comparison with Owen. His document describes the judgments as AI readings and discloses seeing Owen's first four rows beforehand. Record one human review plus one supplied AI-assisted reading with limited independence, not two completed independent human validations. Reconciliation and independent confirmation remain pending.

Of60 dimension judgments,35 agree with Owen's yes,9 clearly disagree and16 are uncertain;10 clips agree on both dimensions. Uncertainty is not counted as error. The selected30 examples do not support population accuracy claims or intent-label kappa. Original DOCX and ZIP are preserved in student-d/adeniyi-review; the damaged CSV was repaired against the document table, with raw originals retained and all30 judgments checked. The original ZIP's reviewer2 hash is stale.

Exact saved-future diagnostics reproduce all1300 original labels:162 of306 NUDGE clips have peak offset below1m;108 MAINTAIN clips lose at least2m/s net;45 ACCELERATE clips fall below/equal the proposed max(1m/s,10% of initial speed) increase. Dev/test/review counts are separated in the report and CSV. These are diagnostics, not new labels or approved thresholds. Raising the nudge minimum alone would produce UNKNOWN, not KEEP. No active extractor, parser or frozen failure rule changed.

Next steps: jointly reconcile9 clear no and16 uncertain judgments; confirm a second independent human review; resolve semantic/instructor questions; record signed final threshold decisions. Only after approval should an extractor revision and affected evaluations be rerun. Text annotations, collision validation, instructor access/guidance and remaining team GPU allocations are still pending. No additional GPU work occurred.

## Accepted Owen integration, November 10

The current combined draft is29 pages. All165 workflow tests pass, and all29 final PDF pages were rendered and checked.

Owen's submitted Week 4 contribution is accepted by the user. His original PDF, final result tables, seven configuration curves, per-clip errors, exclusions, collision investigation, threshold configuration, and source snapshots are preserved in submission/week4/student-b. Source branch: B-Week-4, commit 8f12b256a470af0fd4e6e45ab746dbd520675ca1. Original source files are snapshots for attribution, not replacements for the active sampler, parser or extractor.

Matched dev comparison counts are 300,299,299,296,286,254,239. Candidate success counts and matched evaluation counts differ where the K=1 baseline is incomplete. Only original Alpamayo1/T0.6 has all300 matched clips. Its accepted oracle improvement is70.18%, paired95% interval67.01%-73.12%. Earlier numerical outputs remain archived and retain their producing source revisions.

The frozen failure rule is planar ADE@6.4s >2.95m, equality excluded. This gives60/300 failures on the original-model baseline. Confidence curves were refreshed from saved per-clip errors and unchanged choices. No model inference or GPU allocation was added.

Owen completed reviewer1 on November10:30/30 longitudinal and30/30 lateral judgments yes. The uploaded ZIP is preserved byte-for-byte; the earlier ZIP remains archived. Adeniyi's independent reviewer2, reconciliation and final extractor threshold decisions remain pending. Working status records supersede older statements that both sheets are blank. The original supplied summary/README are historical source records and are not silently rewritten inside the ZIP.

Owen's collision investigation covers242 fully observed dev clips,33 partial and25 unavailable:5/242 overlaps(2.07%). The earlier30/1080 result covers fully observed clips across the1300-clip export. Both remain unvalidated; do not mix their denominators. Owen reports zero additional GPU-hours. Owen's local evaluation is recorded as0 GPU-hours; Zach, Isaac and Adeniyi allocations remain pending.

Remaining: independent150-text annotations and scoring; Adeniyi's extractor review and reconciliation; collision validity; instructor guidance and access; other team GPU allocations; teammate review before merge and final submission. No new GPU runs, merge, final submission or message to others occurred.

# Week4 publication snapshot

This is the current work from PR11, published for team review. The repository remains private. The PDF is visibly marked DRAFT and is not the final November 11 submission. No independent human reviews or completed full-dev performance claim is implied.

## Current snapshot, November 8

All sampling, audit and archive jobs are closed. The task used 8.66 allocated GPU-hours, including failed jobs and diagnostics, within the approved10-hour cap. No additional GPU allocation is planned. Other teammates' allocations remain unknown, so this is not a team-wide total.

The current25-page draft includes complete original-model K1/T0.6 and K16/T0.6 results for300 dev clips, paired confidence intervals, diversity distributions, and confidence/fallback diagnostics. Original-model K16/T0.8 andT1.0 each closed299 valid/1 failed; all five Alpamayo1.5 configurations remain failed. Conditional diagnostics and raw error evidence stay separate from full-dev comparisons. Clean/noise/darkening each have20 untouched K8 clip groups. Noise and darkening prediction deviations are0.74279m and1.28385m, with majority changes0/18 and0/17 after excluding ties. Fog has two recovered slots and is excluded from the requested paired result. The final CPU analysis is explicitly incomplete, with no go/no-go declaration.

The primary annotation batch is now annotation/traceable_150_clean. Isaac confirms that about20% of the original150 texts were used to design the schema. The older traceable150 overlaps that development batch by ten normalized texts, so it is superseded. Both older batches remain unchanged as historical evidence.

The clean replacement has150 unique texts,75 per model, and every planned language target. It has zero normalized overlap with339 unique texts across the original CSV, the prior traceable packet and historical development reviews. Exact raw clip/sample provenance and file hashes are recorded. The builder reused saved K16/T0.8 outputs, with no new GPU run or parser predictions.

Isaac and Rohit should confirm the saved parsing/intent_v3.py candidate and full guidelines before labeling. Isaac uses annotator1_packet.zip; Rohit uses annotator2_packet.zip from the clean directory. Label independently, preserve both sheets, compute longitudinal/lateral kappa before discussion, adjudicate, then score the confirmed frozen candidate. The active experiment parser and its reported metrics remain unchanged. No human labels or scores have been supplied.

All25 report pages were rendered and visually checked.160 frozen-workflow CPU tests pass, plus24 tests for Isaac's separate main candidate in an isolated checkout. Its proposed labels are not human validation and it was not adopted. Final source audits reconciled the exact executed file set, raw counts, timestamps, revisions, errors and archive hashes. The final repeated T0.6 evaluation and regenerated annotation CSV match the previously frozen outputs byte-for-byte. Full artifact/per-image hashes are in MANIFEST.json.

Later sections retain dated investigation history. Statements there about running jobs, an older PDF, or a pending baseline/batch are superseded by this snapshot. Human annotations, two extractor reviews, instructor guidance, collision validation, team allocation totals, instructor access and teammate approval remain required. No message, invitation, merge or final submission was performed by the assistant.

## Start here

- Project5_Week4_Report.pdf: combined progress report with measured CPU results, failed model attempts, the paper draft, historical related work, open questions and12/18 main/appendix examples.
- ../../docs/week4_remaining_work.md: requirement-by-requirement checklist from the November4 tasks and October20 standing email.
- ../../docs/week4_branch_audit.md: review of every remote branch, with exact heads in ../../eval/reports/week4/branch_audit.json.
- ../../configs/gt_intents.csv: all 1,300 provisional geometric labels, with provenance beside it.
- human-review/Student_D_Review_Package.zip:30 real examples, two blank independent sheets, threshold decisions and provenance. Adeniyi and Owen should each fill one sheet independently before discussing decisions.
- student-d/gt_trajectories.npz:1300 verified XY futures, clip IDs, t0 timestamps and current speeds, using the NPZ handoff layout from Adeniyi PR12. It requires NumPy only for offline plotting; no model or dataset rerun is needed.

## Evidence archives

- evidence/original-ground-truth.tar.gz: preserved original1300-clip export and source/status records.
- evidence/aligned-ground-truth.tar.gz: corrected obstacle alignment for all 1,300 clips, with1080 full,129 partial and91 unavailable box sequences. Use this version for collision diagnostics; the proxy remains unvalidated.
- evidence/closed-gpu-attempts.tar.gz: initial canceled/failed attempts and raw malformed-output diagnostic. These are historical evidence, not successful full-dev configurations.
- evidence/recovery-k1-failed-attempt.tar.gz: the closed recovery K1 configuration. All300 clips were attempted;299 passed row validation and one failed. That failure blocks complete 300-clip baseline comparisons.

Archives contain derived futures, boxes and saved model outputs, not model weights or raw camera caches. The archives are individually below 100 MB. Original and corrected versions are retained for provenance. Test futures are included only for the expressly requested extractor validation; do not use test clips for model selection, tuning or performance claims before freezing. MANIFEST.json records every published file hash.

## Original inputs and unmerged teammate work

annotation/original_blind_annotation_150.csv is the supplied file, preserved byte-for-byte. Its raw-output provenance remains unverified and it has not been scored. Its Git attributes preserve original line endings. The frozen guidelines/parser hashes are supplied for protocol review. A replacement traceable batch is generated from audited real dev pairs when available. Human labels are never generated by the workflow.

student-d/Adeniyi_Week4_Draft.docx is the supplied draft, unchanged. It contains placeholders and an older dataset pin/parser description. student-d/pr12_source_6373f3b.tar.gz preserves the unmerged PR12 source for attribution and comparison. Its nudge thresholds differ from the instructor specification and have not replaced the active extractor.

archive/Report_Draft_before_CPU_completion.pdf is an obsolete earlier snapshot, retained only as history. Its counts and limitations are superseded by the current PDF and measured JSON results.

## Rebuilding the current report

From the repository root, use a separate report environment with reportlab, matplotlib, pillow, pypdf and numpy. Run `python -m scripts.build_week4_report --evidence-dir submission/week4/report-inputs --output /tmp/Project5_Week4_Report.pdf` with a fresh output path. The builder also reads the imported student-b evidence, frozen threshold and existing paper/bibliography. Do not extract the supplied ZIP over the working calibration summary: the source ZIP intentionally retains its original pre-review status text. No cluster or GPU work is needed. Run `python -m scripts.refresh_week4_confidence` to reproduce the saved-error confidence update without changing selector choices.

## Remaining gates

Complete independent text annotations and extractor reviews, resolve malformed model-output handling and ground-truth collision overlaps, gather other teammates Week4 GPU allocations, confirm instructor access, and finalize the report by November 11. The email prototype target of November 12 conflicts with that deadline and needs clarification. Teammate approval is required before merging PR11. No email was sent and no collaborator was invited as part of publication.

Reproduce the compact trajectory handoff with `python -m scripts.export_gt_npz --output /tmp/gt_trajectories.npz`. The script verifies all1300 IDs, timestamps, finite arrays, dataset pin and source hash, and refuses to overwrite existing output.

## Newly closed K16 diagnostic

Alpamayo 1.5,K16,T0.6 attempted all300 dev clips:297 valid complete groups (4,752 samples),3 failed groups. The raw closed attempt is preserved in evidence/recovery-k16-t06-closed-attempt.tar.gz. report-inputs/recovery_k16_t06_diagnostic.json describes only the297 valid groups, after accounting for all300 attempts with the existing source auditor. Of those297 groups,185 (62.2896%) have two or more provisional parsed intents; mean pairwise trajectory ADE is1.5306m. These are conditional descriptive statistics, potentially biased by excluded failures, not full-dev performance, parser accuracy or a go/no-go decision. The K1 baseline also remains failed. The PDF is the earlier publication snapshot and has not been regenerated with this supplemental diagnostic. CPU job19759119 passed the real-data audit and assertions; CPU job19759177 preserved the raw archive. No additional GPU allocation was used.

The team handoff is ../../docs/week4_team_handoff.txt. It is a draft to send manually, not a message already sent. Human-review readiness has been checked, but zero human reviews are complete.

## Follow-up investigations and branch cleanup

The original150-text CSV was compared with6,353 reasoning-bearing source records in tracked handoffs and preserved closed GPU archives, including repeated handoff copies.21 rows have exact text matches;4 additional rows match only after normalization.125 rows have neither match in this checked corpus. No original row matches the known50-text review-development set after normalization. Generic wording and repeated sources mean even an exact text match does not establish the original model/clip/sample provenance. annotation/provenance_recheck.json preserves the bounded search; the original file remains unchanged, unverified and unscored.

Three large-overlap cases were checked against raw automobile-box metadata and pinned vehicle calibration in CPU jobs19759474 and19759688. Their tracks lie close to the rig origin; the two longer tracks stay close over4.09s and6.29s. Possible self-labeling or a convention problem remains a hypothesis. No boxes were removed and collision scoring was not changed. See report-inputs/box_metadata_diagnostic.json, report-inputs/collision_track_followup.json, and ../../docs/week4_collision_review_findings.txt for specific review questions and source scripts.

All13 remote branches and12 historical PRs were checked. Nine branches are cleanup candidates because they have no commits outside main. No branches were deleted and no PRs were closed. Review ../../docs/week4_branch_cleanup_review.txt and ../../eval/reports/week4/branch_cleanup_review.json before approving cleanup.

## Approved branch cleanup completed

Following user approval,9 merged/duplicate remote branches and2 merged local copies were removed. Four remote branches remain: main, week4/offline-completion (PR11), traj-intent (PR12), and week4-perturbation-runner-rohit (PR10). No open PR was closed or merged. The earlier audit above is historical. Exact deleted heads and verification are in ../../eval/reports/week4/branch_cleanup_completed.json. Experiment evidence was retained.

## All Alpamayo1.5 attempts closed

All five requested Alpamayo1.5 configurations have now attempted all300 dev clips. Valid/failed group counts are K1/T0.6:299/1;K16/T0.6:297/3;K16/T0.8:287/13;K16/T1.0:254/46;K32/T1.0:239/61. Every recorded failure says the reasoning text was empty. The five records match the current dev split, dataset pin, requested/resolved model revision and sampling source; all use the same generation cap256, seed42,top-p0.98 and graphs off. None is a fully valid300-clip experiment.

The three newly closed attempts are preserved in evidence/recovery-model15-remaining-closed-attempts.tar.gz; their input/run/source hashes, sample counts, error IDs and archive transport SHA were checked. CPU job19771447 completed the audits and conditional diversity diagnostics without a GPU allocation. Results in report-inputs/recovery_k16_t08_diagnostic.json, recovery_k16_t10_diagnostic.json and recovery_k32_t10_diagnostic.json describe valid groups only and may have selection bias. They must not be substituted for full-dev performance or go/no-go evidence. The older PDF remains an earlier draft snapshot. Original Alpamayo inference is still running; the queued CPU analysis and human-review gates remain pending.

## Native output investigation and completed original-model baseline

The reproduced Alpamayo1.5 failure was not caused by our cached inputs or by our wrapper discarding correctly delimited text. On two tested dev clips, fresh official inputs and cached inputs produced tensor-identical preprocessing. An isolated direct official API versus wrapper comparison onA10080GB reproduced identical170-token output, empty extracted reasoning and missing trajectory marker; trajectory and rotation tensors also matched exactly. This tests one failing clip under the recordedSDPA settings, not every failure or alternative backends. No production sampler or upstream model source was changed. See failure-investigation/README.md and summary.json. Rohit sent the guidance question on November8; a reply is pending. The assistant has not sent any message.

The original model's requestedK1/T0.6 baseline is now fully complete:300/300 valid dev clips, zero failures. MeanADE at6.4s is1.970494m and meanFDE at6.4s is5.948856m. report-inputs/model1_k1_baseline_summary.json contains1/3/6.4s metrics, per-clip values, strata, source hashes and a failure-threshold proposal requiring review. The source export contains1,300 records, but metrics evaluate only the300 dev IDs. evidence/recovery-model1-k1-complete.tar.gz preserves the raw successful attempt. This is a baseline-only result, not a completedK>1 comparison, collision validation or conservative-fallback claim. The older PDF has not been regenerated with this supplement.

The controlled comparison consumed91 allocatedGPU-seconds; with the existing recovery cap, total possible allocation is35,645 seconds, below the approved36,000. The main sweep and its queued CPU evaluation continue unchanged.

## Revised combined draft

The current22-page PDF now includes the verified300-dev original-model K1 baseline on page1 and by stratum, all six closed-attempt counts, the native API failure reproduction, and a dated allocated GPU-hour snapshot. All22 pages were rendered and visually checked. The report rejects incomplete/mismatched baseline inputs. Human scores, unfinished K>1 comparisons, and go/no-go remain pending; the savedK1 fallback is not described as conservative. The running sweep and planned annotation-source policy are unchanged.


November 11 completion investigation
The saved K1/K16 outputs were audited again for exact sample IDs, complete groups and valid/failed clip accounting. The four attempts remain299/1,297/3,287/13 and254/46 valid/failed; all failures record empty reasoning. Upstream Alpamayo1.5 remains at36aeb4c, matching the earlier controlled native-format failure reproduction. The three K16 sweeps have2.1473 hours of successful preparation/inference alone;1.1456 hours remain under the10-hour tracked cap. No new GPU inference or selective retries were launched. Completing these comparisons requires a supported, separately documented protocol and sufficient allocation, or an instructor decision on failure handling.

The saved ground-truth check reproduces Owen's exact five dev case IDs,242-clip denominator and source hash. Official AlpaSim rear-axle origin documentation and the NVIDIA PhysicalAI converter's metadata-based box offset identify a concrete reference-point concern with our centered footprint. Raw automobile tracks125,471 and227 are possible ego self-labels; identity is not proven. No box was removed or geometry changed. Confirm the trajectory reference and actor identity, then evaluate any versioned geometry correction before claiming collision validity. Full results and pinned primary-source links: report-inputs/completion_investigation.json. Both completion items remain open; historical evidence is unchanged.
