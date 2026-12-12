# PLE acceptance on Linux and RTX 3080 Ti

## Second audit on `cafe772`

### CPU regressions

- `4f058e3` distinguishes missing alignment metadata from a returned `STATX_DIOALIGN` result.
  `0b13298` makes the mask-missing test return nonzero mock fields. The control accepted both
  zero fields and either individual zero field, so the new assertions exited 1. The fixed reader
  rejects those three results with the file name and reason. An absent mask, even with nonzero
  fields, or a failed probe still falls back to 4096 B. Valid larger alignment requirements
  still select 8192 or 16384 B in the mock, and incompatible requirements are rejected. All
  three actual PLE files reported 4 B memory alignment and 512 B file-offset alignment. The
  fixed reader selected 4096 B for each. [Mock control](gpu/logs/audit-cafe772/statx-before.log) ·
  [Actual files](gpu/logs/audit-cafe772/real-statx.log)
- `1419463` validates each other tensor's actual length with the project's GGML block sizes
  and dimensions. It rejects overlap with PLE in either direction using half-open ranges.
  The baseline accepted both overlap fixtures and all three indeterminate or invalid extents.
  The fixed parser rejected those five fixtures for the expected reasons. The overlap fixtures
  hold both claimed ranges within EOF. Both adjacent fixtures still return the expected BF16
  row bytes, including the Q8_0 auxiliary tensor before PLE in data order and after it in
  descriptor order. The first PLE offset in that fixture is 1,344 B absolute and 1,088 B relative.
  [Control](gpu/logs/audit-cafe772/gguf-before.log) · [Fixed suite](gpu/logs/audit-cafe772/tmpdir-default.log)
- `4a624d9` defaults the CPU runner to `/tmp`. With `TMPDIR` unset the previous runner exited
  0 on this host but placed its fixtures under the workstation build cache, failing the path
  check. The new runner exited 0 under both `env -u TMPDIR bash tests/run_ple_row_check.sh` and an
  explicit, fresh writable `TMPDIR`. Each run checked all formats, legal and malformed layouts,
  cross-block rows, EOF tails and 1,500 random direct reads. Each unique child directory was
  removed at exit. The logits artifact selftest also exited 0 after rejecting empty, truncated,
  oversized and missing files. [Old path](gpu/logs/audit-cafe772/tmpdir-before.log) ·
  [Default temp](gpu/logs/audit-cafe772/tmpdir-default.log) · [Explicit temp](gpu/logs/audit-cafe772/tmpdir-explicit.log) ·
  [Logits selftest](gpu/logs/audit-cafe772/logits-selftest.log)

### Profiler and sm_86 validation

- The probe resolves RAM row IDs from the device token and history buffers and compares them
  with direct-mode staged row IDs. The `cafe772` control adds the same measurement without
  changing its inputs. At T=1 its RAM hash changed after warmup while direct kept the initial
  hash. At T=8 the two modes used different history. The comparison exited 1 as expected.
  The final build held the same hash in both modes before warmup, before timing and after
  timing for each width (`3a9426ba8876ca9c` at T=1, `ca8602f2dd54e9b5` at T=8). The comparison
  and independent Python row resolver both exited 0. All four profiler invocations completed
  four-token nospec generation. [Control build](gpu/logs/audit-cafe772/build-profiler-before-cafe772.log) ·
  [Control patch](gpu/logs/audit-cafe772/profile-control-cafe772.patch) ·
  [Final comparison](gpu/logs/audit-cafe772/profile-after-check.log) ·
  [Python reference](gpu/logs/audit-cafe772/profile-oracle.log)
- The final binary was built from `81c898c` with CUDA 13.5.79 and GCC 14.3.1. The binary SHA-256
  matched at build and test time. Resource usage reported `STACK:0 LOCAL:0` for the PLE lookup.
  The stack and local sizes matched for all 686 functions in the comparison against the
  separately built input-preparation control. `k_moe_gu_silu_q8_pf<12>` retained `STACK:8 LOCAL:0`.
  [Final build](gpu/logs/audit-cafe772/build-sm86.log) ·
  [Resource check](gpu/logs/audit-cafe772/resources-summary.log)
- All five `--ple-row-check` cases matched 16,384 GPU and CPU BF16 values per run. IQ4_NL and
  Q8_0 ran in RAM and direct modes, and BF16 ran in direct mode. At `--temp 0`, each case
  matched nospec, DFlash2 and hybrid on all six board prompts, 64 output tokens per prompt.
  IQ4_NL direct also matched with fixed-width tree (`--tree-stop-p 0`), fixed-width linear
  (`--no-tree --df-conf 0`) and confidence-limited verification (`--df-conf 0.5`). With
  `pf_chunk=4096`, the 8192-token board prompt used two chunks. The 32,768-token IQ4_NL direct
  prompt used eight chunks and matched all 16 output tokens across the three modes.
- Each of the five logits dumps contained 16,389,136 bytes, with 33 × 248,320 finite FP16
  values and a nonconstant vector for each input token. IQ4_NL and Q8_0 were byte-identical
  across RAM and direct. BF16 direct passed the size, header and contents checks.
  [GPU window](gpu/logs/audit-cafe772/gpu-window.log) ·
  [Saved artifact verification](gpu/logs/audit-cafe772/final-artifacts.log)

The two windows ran sequentially under the same exclusive lock. The first exited 143 and
restored the service. The final window used the instrumented `cafe772` control and the final
engine. It exited 0 and restored `qwen4-pf8192-restored.service`. A follow-up check confirmed
its original launcher and received HTTP 200 with eight completion tokens from
`/v1/chat/completions`. [First window](gpu/logs/audit-cafe772/gpu-window-initial.log) ·
[Service check](gpu/logs/audit-cafe772/service-restored.log)

The full token streams, logits artifacts and binaries are under
`/mnt/ssassd/build-cache/tmp/opencode/ple-audit-cafe772-final`. This audit covers Linux/sm_86
with greedy decoding up to 32,768 input tokens, plus the non-Linux CPU stub built with
`-U__linux__`. It did not run BF16 RAM, other GPU architectures, native Windows or macOS,
sampled rejection parity, or external accuracy/KLD.
[Non-Linux stub](gpu/logs/audit-cafe772/nonlinux-stub.log)

## First audit on `679bdf11`

### Findings and regressions

1. **Staging reuse.** Two alternating events guarded a single mapped buffer. The next CPU fill
   could wait on an event unrelated to the previous GPU read. A single reusable event now orders
   each fill against the latest consumer submission on the same stream. The source review covered
   prefill, nospec graph replay, linear lookup verification, confidence-limited verification,
   adaptive and fixed-width tree verification, row-check, graph warmup, fixed-input profiler
   replay, and logits. Draft-only and commit-only graphs use no staging. Direct mode splits
   draft and verify, and its profiler omits the fused draft/verify benchmark.

   The direct row-check queues a 500 ms delay before the first batch's lookup, records the
   completion event, immediately requests a different batch, then verifies the first lookup.
   With just that regression added to the audit baseline, 16,369 of 16,384 values differed
   (exit 1). The fixed IQ4_NL build matched all 16,384 values (exit 0). `dump_logits` already
   synchronized its stream at the end of each iteration and was exercised for artifact integrity.

   Testing `--tree-stop-p 0` also exposed a missing copy in the direct draft/verify split. The
   fixed-width draft produced `d_df_block`, while the target forward still read stale `d_tok_ids`.
   The split now copies draft IDs to the forward input on the consumer stream, as the fused
   graph does. The first audit build matched just the first of 64 output tokens on each of the
   six board prompts with fixed-width tree verification. The final build matched all 64 tokens on
   all six prompts with fixed-width tree (`--tree-stop-p 0`) and fixed-width linear verification
   (`--no-tree --df-conf 0`). [Before](gpu/logs/audit-679bdf11/tree-fixed-width-before.log) ·
   [After](gpu/logs/audit-679bdf11/tree-fixed-width-after.log)
2. **GGUF offset.** `a44fa90` calculated the data start after all tensor descriptors. `679bdf11`
   aligned the end of the first descriptor instead. The parser now saves the first tensor's
   offset, aligns the end of all descriptors, and checks padding, offset and row bytes against
   the file before doing the additions or multiplication. The aligned two-tensor fixture read
   offset 192 and incorrect row bytes before the fix (exit 1). It reads the correct offset 256
   and all 128 expected BF16 words after the fix (exit 0). The single-tensor fixtures and malformed
   name, type, dimension, alignment, offset, overflow and truncation cases pass.
3. **Direct-I/O alignment.** The old query used `AT_FDCWD` as a flags value. On all three actual
   PLE files it returned `EINVAL`. `statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, ...)` now succeeds
   on each with mask `0x2373f`, memory alignment 4 B and file-offset alignment 512 B. The reader
   chooses a 4096 B logical block, aligned for both constraints. Injected statx responses also
   exercised larger valid blocks, incompatible requirements, and the 4096 B compatibility path.

`bash tests/run_ple_row_check.sh` and `bash docs/ple/gpu/run_gpu_checks.sh selftest` exited 0.
The CPU suite checked golden resolution and decode across all three formats, 64/128/256
cross-block rows respectively, partial EOF blocks, and 1,500 random direct-read batches.

### Build and scope

The sm_86 build log records the exact `nvcc` command, CUDA 13.5.79 and GCC 14.3.1 versions,
source hashes, exit 0 and binary SHA-256. The RTX 3080 Ti ran that binary with driver 620.85.02.
`cuobjdump` reports `STACK:0 LOCAL:0` for the PLE lookup. Of 686 functions checked, the only
nonzero stack belongs to `k_moe_gu_silu_q8_pf<12>` (`STACK:8 LOCAL:0` in both builds).
The audit logs also contain the CPU output, alignment probes and staging comparison.
[Build log](gpu/logs/audit-679bdf11/build-sm86.log) · [Audit logs](gpu/logs/audit-679bdf11/)

### GPU results

- All five row-checks exited 0 with 16,384 GPU outputs bit-identical to CPU decode per run.
  The cases were IQ4_NL and Q8_0 in RAM and direct modes, plus BF16 direct.
- At `--temp 0`, all ten board runs exited 0. Complete token streams for nospec, dflash2 and
  hybrid matched within each format on six prompts, with 64 generated tokens per prompt.
  IQ4_NL and Q8_0 also matched across RAM and direct. The engine reported `pf_chunk=4096`
  and input lengths of 9, 24, 512, 1536, 3072 and 8192 tokens. The 8192-token prompt used two
  prefill chunks on every run. Confidence-limited verification also matched on all six prompts.
  Direct graph profiling and the subsequent nospec generation exited 0. The final build matched
  all 16 output tokens across the three decode modes for a 32,768-token IQ4_NL direct prompt
  using eight prefill chunks.
- Each logits dump exited 0. Each file contained 16,389,136 bytes with a `Q4LG` header for
  33 × 248,320 FP16 values. All rows contained finite, nonconstant logits. `cmp` exited 0
  for IQ4_NL RAM/direct and Q8_0 RAM/direct. BF16 direct was checked for artifact content.
- The first audit build also ran a 131,008-token IQ4_NL direct input using the default tree
  configuration. At `pf_chunk=4096` it used 32 chunks, and all three decode modes matched on
  16 generated tokens. This run preceded the fixed-width correction.
  [First GPU window](gpu/logs/audit-679bdf11/gpu-window-first.log)

Both GPU windows used the same exclusive local lock. The first exited 1 on fixed-width tree
parity and restored the pf8192 service. The final window exited 0 and restored the same service.
A follow-up request to the service started by the original launcher returned HTTP 200 with a
`chat.completion` and eight completion tokens. [Final GPU window](gpu/logs/audit-679bdf11/gpu-window.log) ·
[Artifact checks](gpu/logs/audit-679bdf11/final-artifacts.log) ·
[Service check](gpu/logs/audit-679bdf11/service-restored.log)

The binary, complete token streams, FP16 artifacts and verification scripts remain in
`/mnt/ssassd/build-cache/tmp/opencode/ple-audit-679bdf11-final` on the validation machine.
The first build and its control runs are in the adjacent `ple-audit-679bdf11` directory.

### Limits

The RTX 3080 Ti results cover Linux and sm_86. The non-Linux CPU stub compiled on Linux with
`__linux__` undefined. Windows/MSVC, other GPU architectures, external accuracy/KLD, sampled
rejection parity and the production binary's logits dumper were outside this audit run. The
final build was tested up to 32,768 input tokens. BF16 has direct-only full-model coverage on
this host. IQ4_NL used NVMe, and Q8_0/BF16 used SAS SSD.

## Historical acceptance before the audit

The five phase2-gen runs completed with exit code zero. Independently parsed both token lists per prompt and compared across runs. For each format, all six prompts (up to 8192 input tokens) produced 64 matching tokens for nospec, dflash2 and hybrid in direct mode. Q8_0 RAM also matched direct. IQ4_NL RAM/direct matched in the earlier six-prompt runs. The CPU golden checks, 1500 random direct-read batches and artifact rejection self-test passed.

For 33 input tokens, each complete logits file contained 16,389,136 bytes. IQ4_NL RAM/direct SHA-256 was bca009f8e1a7caa34fdb59e0af0e8caf44deb78d33a27d0ba8c8c0d0841ce749. Q8_0 RAM/direct was b5f351277278b16353a5f5ab501b22f67891c9b57725ac3fe34d7d670b3cb53e. BF16 direct produced the expected size and passed the GPU vs CPU row comparison. The production dump timed out. Full BF16 RAM exceeded available memory.

Measured process peaks during the logits runs (KiB) were 24,095,968 RAM and 14,234,320 direct for IQ4_NL, and 34,075,928 RAM and 13,975,048 direct for Q8_0. The changed lookup kernel had zero stack and zero local bytes on sm_86. This signs off the tested Linux/sm_86 features. Windows builds, other GPU architectures, 128K prompt parity and a full external accuracy/KLD benchmark are outside the evidence collected here.

The original pf8192 service returned a successful chat completion after the final test window.

IQ4_NL direct used NVMe. Q8_0 and BF16 used SAS SSD. See the [GPU logs](gpu/logs/).

## Larger direct-read batches on RTX 3080 Ti

The original reader used eight workers on this host. The updated reader uses eight
for small batches and 32 for batches of at least 256 distinct blocks. This benchmark
used the same IQ4_NL file on the SAS SSD, 4096-byte logical blocks, sm_86 and the
local 8192-prefill build for both runs. The project default on this GPU remains 4096.
Each process ran the same three prompts twice with `--mode hybrid-both --temp 0
--max-new 64 --max-seq 131072 --kv int8 --vram-reserve-mb 192 --ple-io direct`.

| Input | Earlier hybrid prefill (tok/s) | Updated hybrid prefill (tok/s) | Earlier TTFT (s) | Updated TTFT (s) |
|---|---:|---:|---:|---:|
| Board, 8192 tokens | 2282–2300 | 3590–3600 | 3.562–3.590 | 2.276–2.282 |
| README, 8192 tokens | 3445–3469 | 4401–4417 | 2.362–2.378 | 1.855–1.861 |

The 24-token control decoded at 154.7 and 164.1 tok/s before, and 154.7 and
165.0 tok/s after. The two passes characterize this workstation and input set.
All six prompts produced identical full token sequences across the two builds
and between nospec and hybrid. The README input is the first 8192 IDs of the
repository README at 196479c encoded with tokenizer-compat without special tokens.
The other two inputs are rows 2 and 6 of gpu/prompts_full.txt. Input file SHA-256
(three prompts in that order, repeated twice: short board, long board, README):
`94f68b5d6203433382f02d83987254354940eef53ad01f44ea2bfbd7f966f277`.

[Before](../../benchmarks/rtx3080ti_ple_direct_prefill/before.log) ·
[After](../../benchmarks/rtx3080ti_ple_direct_prefill/after.log)

The stock 4096-prefill build passed CPU/GPU row checks in five configurations,
six-prompt greedy parity for nospec/DFlash2/hybrid, fixed-width tree/linear and
confidence verification, and IQ4_NL direct at 32,768 input tokens. IQ4_NL and Q8_0
each produced byte-identical RAM/direct logits. See the [validation log](../../benchmarks/rtx3080ti_ple_direct_prefill/validation.log)
for binary hashes and results.

## Prefill tuning track

Branch `perf/ple-direct-prefill` (base `a71e645`, commit `713980a`) benchmarked two options under `--ple-io direct`: a bounded exact-row cache
(`--ple-direct-cache N`, ≤262144) and one-chunk-ahead prefetch
(`--ple-prefetch`). Tested on an RTX 3080 Ti (sm_86), IQ4_NL direct (NVMe),
`pf_chunk=8192`, `--kv int8 --vram-reserve-mb 192`, fresh process per request
(cold), `--ids-file`, 384 generated tokens, 3 samples per cell. Control binary
SHA-256 `b0e1e6e9c4ef55cb72b75145cfdd33132d1d64bd54943c6f368a29a8350b3865`;
candidate SHA-256 `b0190f04f090152f1bc1bf947e670a00cf7728b2a73b2074ca341289ed796f15`.

Cold effective config (engine-logged): `max_seq=131072`, 5575 resident
experts, 11.48/11.65 GiB VRAM. Means (tok/s):

| prompt (40,962 ids) | control prefill | cache-only | lookahead-only | combined | hybrid decode (control → combined) | accept |
|---|---:|---:|---:|---:|---:|---:|
| historical | 3870 | 4533 (+17.1%) | 4871 (+25.9%) | 4869 (+25.8%) | 216.0 → 220.3 (+2.0%) | 2.775 (all arms) |
| documents (low reuse) | 3923 | 4069 (+3.7%) | 4973 (+26.8%) | 4987 (+27.1%) | 290.2 → 307.4 (+5.9%) | 4.031 (all arms) |

All 384-token streams are identical per prompt across arms (historical SHA
`c2e55f8f04dbf868…`, documents `e12de2d5255ce000…`). VmHWM means (MiB) range
within each prompt from 13,687.1–13,796.3 (0.798%, historical) and
13,635.3–13,847.7 (1.558%, documents) across the four arms; this spread
exceeds the bounded cache
payload itself (18.0 MiB IQ4_NL), so it is not a measure of the cache's
extra bytes. The warm GEN_S board (resident
process, `max_seq=262144`, 4323 experts, 3 passes × 15 prompt/mode combos,
short prompt ending at EOS with 374 tokens) shows token-identical results
with decode means nospec 125.6→127.8, dflash2 246.3→259.9, hybrid
250.7→274.4 tok/s. Reader-level distinct-block counts (8192 chunk) fall
59.6% (historical) and 19.1% (documents) for the 262144-row cache, verified
against the reader's own counters for all three formats. Defaults
now select the measured combined configuration in direct mode; see the [option matrix](README.md#choosing-the-io-mode). Machine-readable Gate-B records
(24 cold + 90 warm, token arrays trimmed to SHA-256) are saved at
[benchmarks/rtx3080ti_ple_direct_prefill_tuning](../../benchmarks/rtx3080ti_ple_direct_prefill_tuning/);
raw logs remain in `/mnt/ssassd/evaluations/qwen4-prefill-tuning-20261212/direct/`.

### Integrated 40K comparison

[Per-round measurements and generated token hashes](../../benchmarks/rtx3080ti_ple_direct_prefill_tuning/integrated-40k.csv)

The independent MoE scheduling and QSA changes were also measured together on RAM. The final direct candidate adds the row cache and lookahead to those two optimizations. Each row compares against the older engine using the **same** I/O mode. Values are mean paired percentage changes over three rounds on the same RTX 3080 Ti with IQ4_NL PLE, INT8 KV, pf8192, a 131072-token context limit, 40962 input tokens and 384 greedy output tokens.

| I/O and cache state | Mode | Prefill | Decode |
|---|---|---:|---:|
| RAM | nospec | +4.37% | −0.05% |
| RAM | DFlash2 | +4.43% | +0.08% |
| RAM | hybrid | +4.51% | +0.05% |
| Direct, first request | nospec | +29.04% | +0.81% |
| Direct, repeated prompt | DFlash2 | +39.80% | +4.37% |
| Direct, repeated prompt | hybrid | +39.00% | +9.66% |

Each direct process served nospec, DFlash2 and hybrid in that order. The latter two reused rows from the same prompt. Use the independent cold four-arm measurements above to isolate the effects of each direct option. The 18 RAM requests and 114 final direct requests (including 16 stock prompts in three modes on both binaries) matched token for token across matching cases. The performance runs preceded the CLI default change and selected both features explicitly.

### Reproducing the CLI default regression

Run `python3 tests/check_ple_defaults.py ./qwen4_fast_iq` followed by the normal engine arguments for `--model`, `--ple-gguf`, `--dflash`, the expert profile and the target KV/context configuration. Use a Linux GPU host with enough RAM for a full PLE table. The test starts each configuration separately and compares 40- and 8400-token greedy inputs across nospec, DFlash2 and hybrid. It checks the reported effective defaults, both independent opt-outs, both disabled, implicit and explicit RAM, and invalid option combinations. It compares complete generated sequences separately from the historical throughput measurements.

The unmodified upstream chunk-size tier (4096 on this card) was used for this regression build. All seven configurations passed on the RTX 3080 Ti, including both direct defaults together and each opt-out. All 42 generated streams matched their same-input RAM reference. All four invalid combinations exited with a CLI error. Binary SHA-256 `488d265c7a0709cca205925f5185b150d2a2659cea8d6ac6db7f616da2815169`. [Regression output](../../benchmarks/rtx3080ti_ple_direct_prefill_tuning/cli-defaults.txt)
