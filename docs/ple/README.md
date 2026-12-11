# CUDA IQ PLE review guide

The CUDA IQ engine accepts external IQ4_NL, Q8_0 and BF16 n-gram tables. RAM remains the default. Append `--ple-gguf /path/to/ngram.gguf --ple-io direct` to an existing Linux qwen4_fast_iq command to read the required rows from disk during inference.

1. Read the [acceptance record](ACCEPTANCE.md) for measured results and open gates. The [implementation report](IMPLEMENTATION.md) maps the feature to its code.
2. Inspect GGUF bounds and row decoding in csrc/ple_table_iq.hpp, then staging, speculative history and buffer reuse in csrc/engine_iq.cu. Compare the RAM and direct lookup paths in csrc/kernels_iq_sm86.cuh.
3. From the repository root, run `bash tests/run_ple_row_check.sh` and `bash docs/ple/gpu/run_gpu_checks.sh selftest`. The CPU runner generates fixtures in a temporary directory under `TMPDIR`.
4. Inspect the [audit logs](gpu/logs/audit-679bdf11/) for the sm_86 build, staging regression and current test results. The [historical GPU logs](gpu/logs/) contain complete token streams for the earlier runs. The service-window script stops and restores a specific systemd user service.

See the [plan](PLAN.md), [task checklist](TASKS.md) and [work log](WORKLOG.md) for the implementation history.
