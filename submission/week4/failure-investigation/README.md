# Native format investigation

The input checks and one-clip direct official API control passed. The failure itself was reproduced, not repaired: native generation lacks closing reasoning and trajectory markers, and the official extractor therefore returns empty reasoning. No production sampler or model source was changed. See summary.json and ../../../docs/week4_native_failure_findings.txt.

input_check.json covers two real dev clips and the official extractor's response to the earlier saved failure. source/check_failure_inputs.py is the corrected executed CPU probe. failed_cpu_probe_19772108.log and source/failed_probe_v1.py.txt preserve the initial diagnostic-only tokenizer mistake, which did not affect the experiment runner.

gpu-control/result.json records the direct API versus wrapper comparison, actual hardware and budget guard. gpu-control/raw_wrapper_return.json and gpu-control/direct_api_trajectory.npz contain deliberately unvalidated diagnostic outputs. They must not be treated as successful formal samples. prior_generation_results.json preserves the earlier256/512 limit check. source/official_api_control.py reproduces the controlled procedure in the prepared Palmetto environment with a fresh output directory. The current script uses fixed original paths to preserve the executed procedure.

The isolated comparison allocated91 GPU-seconds. Its earlier queued A100-only request was canceled with0 allocated seconds before resubmission for either approved80GB type; the completed comparison actually ran onA10080GB. Both control calls used the same model instance, input tensors, seed and explicitSDPA configuration. Alternative attention backends and other failed clips remain untested. No response was substituted into the formal sweep.

The instructor question is a draft in docs/week4_instructor_failure_question.txt at the repository root. Rohit subsequently sent the guidance question on November8; a reply is pending. The assistant has not sent any message.
