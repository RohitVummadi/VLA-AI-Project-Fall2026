# October 30 validation

35 CPU tests passed, no skips, Python 3.12.13 using recovered isolated review environment. Full output: logs/cpu-tests-20261030.log. Tests use fake models/synthetic arrays; this verifies software contracts only. Added stock-copy test verifies only SDPA keyword changes, original preservation, exclusive output and refusal on changed API. All three batch/setup shell scripts pass bash syntax checks. CLI help checks pass. Recovered ten dev IDs match selection metadata, are unique, belong to source CSV, and the CSV SHA256 matches provenance. Team checkout is clean and unchanged.

No GPU/remote tests or current HF checks completed. No real plots were generated. Existing historical setup evidence remains explicitly historical. /mnt/data cannot be created because /mnt is on a read-only filesystem; final zip is under this chat's outputs directory.
