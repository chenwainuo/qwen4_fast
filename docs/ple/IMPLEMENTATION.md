# PLE implementation report (docs/ple/PLAN.md)

Worktree `feature/ple-direct-formats`, base `a44fa90` (= production HEAD). Both stages of
`docs/ple/PLAN.md` implemented in `qwen4_fast_iq` (multi-arch CUDA engine). The original binary was preserved. The production service was stopped during bounded GPU checks and restored.

## What was built

### `csrc/ple_table_iq.hpp` (new)
- **GGUF parse + validation** (`ple_parse_gguf`): keeps the first tensor descriptor and its
  relative offset, walks all descriptors, then aligns the end of the descriptor list to
  `general.alignment`. The reader adds the first tensor's offset to that data start. It validates
  the first tensor's name (`per_layer_token_embd.weight`), two-dimensional shape with `ne[0]==128`,
  type (IQ4_NL, Q8_0, BF16), and file extent before multiplying row count by row stride
  (72, 136, or 256 B). It also computes the byte extent of each other tensor using the existing
  GGML block sizes and dimensions, then rejects unknown extents, out-of-file ranges, and overlap
  with PLE. Adjacent ranges and descriptors ordered differently from their payloads are valid.
  Engine init also checks row count against `PLE_N_ROWS`.
- **CPU row resolution** (`ple_resolve_rows`): exact mirror of the GPU hash in
  `k_ple_lookup_iq` — linear sliding window with `prev2` fallback, EOS boundary reset
  (`t1==EOS ⇒ t2=EOS`), and TreeSpec `ple_prev[b][2]` indirection (`<0 ⇒ prev_toks[2+idx]`).
  int64 wrap-around semantics identical to CUDA.
- **CPU dequant** (`ple_dequant_row_cpu`): IQ4_NL (f16 scale + kvalues_iq4nl nibbles),
  Q8_0 (f16 scale + int8), BF16 (raw bf16) — f32-bit-exact vs the device kernels
  (`ple_f16_to_f32` is a host mirror of `__half2float`; the scale field is ggml_half, not bf16).
- **Linux O_DIRECT reader** (`PleDirect`): queries `STATX_DIOALIGN` with `AT_EMPTY_PATH` on the
  open direct fd. A 4096 B logical block is the starting size and the fallback when statx or
  `STATX_DIOALIGN` is unavailable. A reported requirement can enlarge the block. The selected
  size must satisfy both reported alignments, the allocator and the two-block row assembly.
  A reported pair of zero values means direct I/O is unsupported. A single zero means the
  result is inconsistent. Both cases and unsatisfiable alignment requirements yield an error.
  A separate buffered fd reads partial EOF blocks. After block deduplication, batches of
  256 or more distinct blocks use four times the small-batch worker count (up to 32
  concurrent preads). Smaller batches use the original 2–8 workers. The extra workers
  sleep on a separate condition variable between large reads. Both groups share the
  same block list, arena and row assembly.
  The Windows reader (`FILE_FLAG_NO_BUFFERING` overlapped block reads, sector-size alignment via
  `GetDiskFreeSpaceW`, buffered-overlapped fallback with a stderr warning when the NO_BUFFERING
  open fails) mirrors the same block/worker/cache design; other platforms get an explicit
  unsupported error. Validated 2026-12-15 on Windows/sm_120: CPU row-check ALL PASS, GPU
  `--ple-row-check` PASS (direct staged, GPU vs CPU bit-identical), 262144-token replay
  block accounting exact.

### `csrc/kernels_iq_sm86.cuh`
- `k_ple_iq4_nl_lookup` → **`k_ple_lookup_iq`**: one unified kernel. RAM mode passes the hash
  constants and hashes on-GPU (IQ4_NL math preserved bit-for-bit); direct mode passes
  `multipliers==nullptr` and reads staged rows by slot index. Decode dispatches on
  `ple_fmt` (IQ4_NL / Q8_0 / BF16) with per-format row stride.

### `csrc/engine_iq.cu`
- `--ple-io ram|direct` (default `ram` = today's production path, byte-identical).
- **Direct-mode defaults** are resolved once after command-line parsing. An
  unspecified cache size selects 262144 rows for direct and zero for RAM.
  Unspecified prefetch follows the final I/O mode. Explicit zero and
  `--no-ple-prefetch` independently disable each feature. A positive
  `--ple-direct-cache N` (maximum 524288)
  enables the bounded exact-row FIFO cache in `PleDirect` (hits frozen per
  batch, both blocks of crossing misses read, insertion only after assembly).
  For a full prompt of 512 tokens through one chunk, prefetch overlaps staging with embedding and layer 0. Layer 1 waits for staging to finish.
  For longer inputs, `--ple-prefetch` starts the next prefill chunk's reads while the current
  chunk runs, into a pageable host buffer; at the next chunk it waits for that
  read, synchronizes the staging event, and copies the rows into mapped
  staging (no re-read). Both require `--ple-io direct`; parse errors
  (non-integer, >524288, or combined with `--ple-io ram`) exit nonzero.
  Enabling the cache also accelerates decode staging because `read_rows`
  defaults to `use_cache=true`. Lookahead is skipped for tiny chunks
  (`nb <= 64`) so decode graphs are untouched.

### `csrc/ple_table_iq.hpp` (bounded row cache)
- `PleDirect::set_row_cache(cap, err)` allocates `cap` FIFO slots of
  `row_bytes` plus a row→slot `unordered_map`; `cap` is bounded by
  `PLE_DIRECT_CACHE_MAX = 524288`, and allocation failure reports an error.
- `read_rows(..., use_cache=true)`: cache hits are frozen at batch start
  (each becomes an exact-row copy, no block read); misses read the union of
  *all* blocks they touch (crossing rows need both blocks) into the existing
  arena; rows are inserted into the FIFO only after the batch is assembled
  (a crossing row is never half-cached, and eviction cannot overwrite a hit
  still pending in the same batch). The optional `PleReadStats` records counts at the reader.
- Memory at the 262144 default: 18.0 MiB payload (72 B) / 34.0 MiB (136 B) /
  64.0 MiB (256 B), plus the unordered_map index (~8 MiB).
- Direct mode allocates one mapped pinned staging buffer of `max(pf_chunk, max_verify_T, 8) × 16`
  rows. One CUDA event tracks that buffer. The host waits on the event before overwriting the
  buffer and records it on the consumer stream after submitting the lookup, forward pass or
  graph replay. An unrecorded event is complete, so the first fill can proceed.
- Before each shared `--profile-step` case, both modes receive repeated token `1` and history
  `[1, 1]`. T=1 commits keep that history stable, and verify replays retain it. Direct stages
  the rows for that width before warmup. The profiler hashes row IDs before warmup, before timing, and after timing.
  The direct check uses the staged row IDs. The RAM check resolves rows from the device's tokens
  and history. The hashes can be compared with `tests/check_ple_profile.py`. The timings cover
  CUDA graph execution.
  The RAM-only fused draft/verify benchmark runs after the shared cases.
- **CPU mirror of `k_ple_prev_commit_iq`** (prefill chunks, nospec steps, verify commits —
  linear and tree paths) so host-side row resolution tracks `d_ple_prev` exactly.
- **Mega-graph split in direct mode**: the draft+verify fused graph cannot stage rows for
  tokens produced mid-graph, so direct mode runs `graph_df_draft`, syncs the draft block
  (+TreeSpec when tree-active) to the host, stages the verify rows, then launches the verify
  graph (`graph_t8_*` / `graph_t8_tree_*`). The fixed-width split copies `d_df_block`
  to `d_tok_ids` on the same stream, as the fused graph does for the target forward.
  Tree graphs are captured when `use_tree && df_conf<=0 && (eff_sp>0 || direct)`.
- Stage 2: PLE GGUF metadata validated in **both** I/O modes (name/type/dims/rows + head
  offset/vocab ranges from the trunk `ple.*` constants); RAM-mode feasibility guard
  (`MemAvailable + 2 GiB headroom` vs table bytes → explicit "use --ple-io direct" error).
- `--ple-row-check`: fixed 8-token batch run through the process's own I/O path; every bf16
  output compared against CPU dequant of the same rows; exits nonzero on mismatch.
- `dump_logits` stages rows before each direct forward and synchronizes its stream after copying
  logits back each iteration. It records the same staging event as prefill and decode.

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


### Per-request diagnostics for IQ direct mode

Add `--debug=true` to the native `qwen4_fast_iq --ple-io direct` command.
For `tools/serve.py`, put both flags inside the quoted `--engine-cmd`.
Omit the debug flag or use `--debug=false` for normal runs. Both skip the
measurement path. RAM mode has no Direct I/O statistics.

Each completed generation writes two `[ple-debug]` lines to stderr, one for
prefill and one for decode. Counters reset per request. Decode includes speculative verification work.

- `rows`, `hits`, `hit_pct` count PLE row lookups and hits in the row cache.
- `blocks` and `read_bytes` count reads after deduplication within each batch.
  Bytes include alignment overhead and the actual partial file tail. These
  measure file reads at the engine, not physical SSD controller traffic.
- `io_ms` sums wall time from dispatch to completion of each worker batch,
  including prefetch that can overlap GPU execution. `sync_io_ms` is the
  synchronous subset of prefill I/O.
- `prefetch_batches` counts asynchronous staging batches. `prefetch_wait_ms` measures
  host time waiting for those futures, including any unfinished row preparation.
  It can overlap GPU work. Do not add it to `io_ms`.

For a field report include GPU, build revision, PLE format, chunk size,
row-cache settings, plus the two debug lines and corresponding
`[gen]` lines. Label a cold run and its
immediate repeat. Omit prompts, access keys and full command lines.
