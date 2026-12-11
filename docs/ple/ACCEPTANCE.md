# PLE acceptance on Linux and RTX 3080 Ti

## Audit of `679bdf11`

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
