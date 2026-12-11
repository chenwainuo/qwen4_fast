# PLE implementation report (docs/ple/PLAN.md)

Worktree `feature/ple-direct-formats`, base `a44fa90` (= production HEAD). Both stages of
`docs/ple/PLAN.md` implemented in `qwen4_fast_iq` (multi-arch CUDA engine). The original binary was preserved. The production service was stopped during bounded GPU checks and restored.

## What was built

### `csrc/ple_table_iq.hpp` (new)
- **GGUF parse + validation** (`ple_parse_gguf`): magic/version/KV/tensor-info walk; validates
  first-tensor name (`per_layer_token_embd.weight`), `ne[0]==128` (fast axis), GGML type ∈
  {IQ4_NL=20, Q8_0=8, BF16=30}, computes row stride from block layout (72/136/256 B) and rejects
  tables whose data section would exceed the file. Every failure carries an explicit message.
  (Row-count vs `PLE_N_ROWS` is enforced in engine init where the model constant lives.)
- **CPU row resolution** (`ple_resolve_rows`): exact mirror of the GPU hash in
  `k_ple_lookup_iq` — linear sliding window with `prev2` fallback, EOS boundary reset
  (`t1==EOS ⇒ t2=EOS`), and TreeSpec `ple_prev[b][2]` indirection (`<0 ⇒ prev_toks[2+idx]`).
  int64 wrap-around semantics identical to CUDA.
- **CPU dequant** (`ple_dequant_row_cpu`): IQ4_NL (f16 scale + kvalues_iq4nl nibbles),
  Q8_0 (f16 scale + int8), BF16 (raw bf16) — f32-bit-exact vs the device kernels
  (`ple_f16_to_f32` is a host mirror of `__half2float`; the scale field is ggml_half, not bf16).
- **Linux O_DIRECT reader** (`PleDirect`): one `O_DIRECT` fd + one buffered fd, `STATX_DIOALIGN`
  probed alignment, persistent pread worker pool, bounded alg-aligned block arena, row assembly
  incl. block-spanning rows, buffered-fallback for the file-tail partial block (O_DIRECT needs
  block-multiple lengths), graceful non-Linux stub (direct mode errors explicitly on Windows).

### `csrc/kernels_iq_sm86.cuh`
- `k_ple_iq4_nl_lookup` → **`k_ple_lookup_iq`**: one unified kernel. RAM mode passes the hash
  constants and hashes on-GPU (IQ4_NL math preserved bit-for-bit); direct mode passes
  `multipliers==nullptr` and reads staged rows by slot index. Decode dispatches on
  `ple_fmt` (IQ4_NL / Q8_0 / BF16) with per-format row stride.

### `csrc/engine_iq.cu`
- `--ple-io ram|direct` (default `ram` = today's production path, byte-identical).
- Direct mode: bounded staging (`max(pf_chunk, max_verify_T, 8) × 16 rows`), double-buffered
  pinned mapped staging slots with event-parity sync, CPU row resolution + O_DIRECT read
  before each batch's lookup.
- **CPU mirror of `k_ple_prev_commit_iq`** (prefill chunks, nospec steps, verify commits —
  linear and tree paths) so host-side row resolution tracks `d_ple_prev` exactly.
- **Mega-graph split in direct mode**: the draft+verify fused graph cannot stage rows for
  tokens produced mid-graph, so direct mode runs `graph_df_draft`, syncs the draft block
  (+TreeSpec when tree-active) to the host, stages the verify rows, then launches the verify
  graph (`graph_t8_*` / `graph_t8_tree_*`). Tree graphs are now captured whenever
  `use_tree && df_conf<=0 && (eff_sp>0 || direct)` (previously only `eff_sp>0`).
- Stage 2: PLE GGUF metadata validated in **both** I/O modes (name/type/dims/rows + head
  offset/vocab ranges from the trunk `ple.*` constants); RAM-mode feasibility guard
  (`MemAvailable + 2 GiB headroom` vs table bytes → explicit "use --ple-io direct" error).
- `--ple-row-check`: fixed 8-token batch run through the process's own I/O path; every bf16
  output compared against CPU dequant of the same rows; exits nonzero on mismatch.
- `dump_logits` staging fixed for direct mode (it drives `forward_target_body` directly).

## Validation

### CPU (ran with the production service up)
`tests/run_ple_row_check.sh` — independent Python golden (`tools/ple_row_golden.py`, shares no
code with the C++): malformed-input rejection (magic/name/type/ne0/truncation), linear + tree
golden row resolution, f32-bit-exact IQ4_NL/Q8_0/BF16 decode, O_DIRECT vs buffered byte identity
(block-boundary + EOF-tail rows). **ALL PASS.** Bugs caught here before any GPU run: double
fclose on validation failure; f16-vs-bf16 scale decoding; O_DIRECT offset/length alignment;
missing `tensor_off` in row assembly; EOF-tail partial block.

### GPU validation on RTX 3080 Ti

The host has an Intel Core Ultra 7 265K and NVIDIA driver 620.85.02. PM verified the actual token streams and file sizes. See ACCEPTANCE.md and gpu/logs for the results and their scope.

The logits path on the 12 GB hybrid-offload profile needs the same CPU MoE pool guard as generation. The old production binary timed out. The corrected build emitted complete FP16 logits. The validation script rejects missing, empty, truncated and oversized artifacts before comparing content.
