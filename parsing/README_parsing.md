# Week 5 parser validation inputs

These are scoring inputs for the frozen v4 candidate. The parser was not run when this folder was prepared. `freeze_record.json` identifies the commit, time and source hashes supplied for the freeze; its status and packet eligibility should be confirmed with the team before reporting a final held-out result. The supplied provenance says that confirmation was pending.

## Inputs

- `batch_100.csv`: the 100 texts and IDs only.
- `isaac_scoring.csv` and `zach_scoring.csv`: independent human sheets; only the date format was normalized in these copies. Original sheets remain unchanged.
- `adjudicated_100.csv`: 22 jointly reviewed disagreements and 78 unchanged matching independent labels. Its `decision_source` column distinguishes the two; the date on matching rows is the assembly date, not evidence of a separate joint review of each row.
- `disagreement_review.xlsx`: the completed joint-review worksheet.
- `packet_provenance.json`: the coordinator's source and exclusion record.
- `development_exposure.csv`: previously reviewed development texts for the packet eligibility record.
- `freeze_record.json`: commit/time and the expected SHA-256 and Git blob IDs for v4, v3, and the guidelines. The old 150 annotation data and provisional AI labels are not scoring inputs.

## Running in a Windows checkout

This folder is intended to live at `submission/week5/parser_validation`. From the repository root, first check the working tree and compare the three committed blob IDs with `freeze_record.json`:

```powershell
git status --short
git rev-parse HEAD:parsing/intent_v4.py
git rev-parse HEAD:parsing/intent_v3.py
git rev-parse HEAD:parsing/annotation_guidelines.md
```

The three blob IDs must match the record and the three files must not have uncommitted edits. Git's blob IDs are independent of checkout line endings. `Get-FileHash` measures the actual file bytes used by the Python scorer; on Windows those bytes may have CRLF line endings, so its SHA-256 can differ from the LF Git-content SHA-256 even when Git reports no changes. Only after verifying the committed blobs and clean parser/guideline files, calculate the checkout's parser hash and run:

```powershell
$parserHash = (Get-FileHash parsing/intent_v4.py -Algorithm SHA256).Hash.ToLower()
python -m scripts.score_annotations --size 100 --batch submission/week5/parser_validation/batch_100.csv --annotator-a submission/week5/parser_validation/isaac_scoring.csv --annotator-b submission/week5/parser_validation/zach_scoring.csv --adjudicated submission/week5/parser_validation/adjudicated_100.csv --parser parsing.intent_v4:parse_intent --parser-sha256 $parserHash --output submission/week5/parser_validation/parser_v4_results.json
```

The scorer refuses to overwrite an existing output. Keep the resulting JSON with the input and freeze records, and do not tune the parser on this batch. This command runs in a local checkout (or another configured execution environment); putting files on GitHub does not itself execute the scorer.
