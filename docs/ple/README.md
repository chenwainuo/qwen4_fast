# CUDA IQ PLE review guide

The CUDA IQ engine accepts external IQ4_NL, Q8_0 and BF16 n-gram tables. RAM remains the default. Append `--ple-gguf /path/to/ngram.gguf --ple-io direct` to an existing Linux qwen4_fast_iq command to read the required rows from disk during inference.

## Choosing the I/O mode

Append one of the following argument sets to your normal `qwen4_fast_iq` command. The same engine arguments apply in stdin server mode. The final I/O mode determines the defaults after all flags have been read. For repeated settings the last value wins.

| Engine arguments | Storage | Row cache capacity | Cross-chunk prefetch |
|---|---|---:|---|
| Omit all PLE I/O flags, or use `--ple-io ram` | Full table in mapped host RAM | 0 | Off |
| `--ple-io direct` | Linux direct I/O | 262,144 rows | On |
| `--ple-io direct --no-ple-prefetch` | Linux direct I/O | 262,144 rows | Off |
| `--ple-io direct --ple-direct-cache 0` | Linux direct I/O | 0 | On |
| `--ple-io direct --ple-direct-cache 0 --no-ple-prefetch` | Linux direct I/O | 0 | Off |

Use `--ple-direct-cache N` for a smaller cache (integer, 0 through 262144 inclusive). Existing explicit `--ple-prefetch` still enables lookahead. Positive cache sizes or explicit prefetch with RAM produce a CLI error. RAM accepts explicit disable flags and never allocates the direct row cache or lookahead buffer. The direct engine prints the effective cache capacity and prefetch setting at startup.

## Why both options default on for direct

While the GPU processes the current prefill chunk, the reader can fetch the known rows for the next one. The engine starts this work only when the next chunk has more than 64 tokens. Single-chunk inputs incur no asynchronous read or lookahead buffer allocation. The row cache serves both prefill and decode. Its data capacity at the default is 18 MiB for IQ4_NL, 34 MiB for Q8_0 and 64 MiB for BF16, plus keys and index storage. A long prompt may also need one extra host staging buffer (9 MiB for IQ4_NL at pf8192). The full direct table stays on disk.

On an RTX 3080 Ti with IQ4_NL PLE and pf8192, two cold 40,962-token prompts gained 25.8% and 27.1% in hybrid prefill with both options on, averaged over three fresh processes per case. Hybrid decode gained 2.0% and 5.9%. Prefetch alone delivered most of the prefill gain. Caching also improved decode on the low-reuse document from 292.1 to 307.4 tok/s compared with prefetch alone.

For a 40-token prompt producing 374 tokens in the resident-process board, mean nospec time to first token moved from 99.6 to 100.4 ms and decode from 126.9 to 128.4 tok/s. Hybrid moved from 97.6 to 88.8 ms and from 254.7 to 280.1 tok/s. These three-pass measurements include reuse across modes; cold, unique short requests may behave differently. CPU row validation covers all three formats. The throughput figures apply to the measured IQ4_NL device and configuration. See the [four-arm comparison and memory measurements](ACCEPTANCE.md#prefill-tuning-track) and [per-request records](../../benchmarks/rtx3080ti_ple_direct_prefill_tuning/).

## Reviewing and testing

1. Read the [acceptance record](ACCEPTANCE.md) for measured results and open gates. The [implementation report](IMPLEMENTATION.md) maps the feature to its code.
2. Inspect GGUF bounds and row decoding in csrc/ple_table_iq.hpp, then staging, speculative history and buffer reuse in csrc/engine_iq.cu. Compare the RAM and direct lookup paths in csrc/kernels_iq_sm86.cuh.
3. From the repository root, run `bash tests/run_ple_row_check.sh` and `bash docs/ple/gpu/run_gpu_checks.sh selftest`. The CPU runner generates fixtures in a temporary directory under `TMPDIR`.
4. Inspect the [audit logs](gpu/logs/audit-679bdf11/) for the sm_86 build, staging regression and current test results. The [historical GPU logs](gpu/logs/) contain complete token streams for the earlier runs. The service-window script stops and restores a specific systemd user service.

See the [plan](PLAN.md), [task checklist](TASKS.md) and [work log](WORKLOG.md) for the implementation history.
