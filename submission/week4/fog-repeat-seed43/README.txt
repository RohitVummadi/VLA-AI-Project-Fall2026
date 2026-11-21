Fresh fog comparison, November11,2026

Protocol: one prospective clean/fog repeat on the original fixed20 dev clips, Alpamayo1.5, K8,T0.8,top-p0.98, base seed43 in both arms, severity2 fog and perturb-seed4420. Dataset/checkpoint revisions and original sampling code are unchanged. No outcome-based seed search or selective retries. scripts/run_untouched_perturbation.py logs malformed native slots and returns the original batch unchanged; standard row validation rejects any empty reasoning. Its tests prove no additional model draw and no output mutation. Original default recovery behavior is unchanged outside this explicit launcher.

Job20180427 failed during startup, before any inference sample was saved. HF_HUB_OFFLINE blocked a required pinned dataset metadata request. The offline-only setting was removed; model,seed,clips and inference settings were retained. Corrected job20181036 produced20/20 clean and20/20 fog clips,160 samples per arm, no failures, no malformed records and zero recovery calls.

Latest-parser comparison: mean planar prediction deviation1.116802903m,3/19 comparable majority changes (15.79%), one tied clip. Trajectory deviation uses all20 clips. Parser SHA256:2efba6b713290ed6e89eaf463bdd5a184593bec405cddb32a0e41d15727c0a01. The parser remains provisionally validated. This measures prediction deviation, not ground-truth error. Seed42 results are historical and preserved separately.

GPU allocation:191 seconds startup failure +509 seconds completed run=700 seconds new;31876 tracked Week4 seconds total, below36000. Raw JSONL, sidecars, protocol, job allocation, logs and remote SHA256 receipt are preserved here. Every completed-run downloaded file matches its remote hash. Sampling source digest matches the repository, and wrapper/job/config hashes match the predeclared protocol.

Run the Slurm script only for an explicitly authorized new experiment; do not overwrite these results. Offline evaluation uses eval.week4_perturbation with the preserved parser snapshot and strict complete-run/no-recovery checks.
