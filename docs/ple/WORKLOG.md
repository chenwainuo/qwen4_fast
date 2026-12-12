# PLE direct-I/O work log (worktree `feature/ple-direct-formats`)

Implements and validates `docs/ple/PLAN.md`. Base commit `a44fa90` (= production HEAD).

## Production service record (BEFORE any GPU work)

Recorded 2026-12-11 ~06:55, prior to stopping anything:

- serve.py parent: PID **1133354** (`/home/vincenty/.qwen4_fast/venv/bin/python /home/vincenty/qwen4_fast/tools/serve.py --host 0.0.0.0 --port 8080 --models-dir /home/vincenty/.qwen4_fast/models --track iq3_xxs --engine-cmd '...qwen4_fast_iq_pf8192 --serve-stdin --allow-sampling --model .../iq3_xxs/qwen4_iq.q4iq --ple-gguf .../iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf --dflash .../iq3_xxs/dflash2_q4.q4iq --expert-profile /home/vincenty/qwen4_fast/profiles/expert_profile_q4ep.bin --max-seq 131072 --kv int8 --vram-reserve-mb 192'`)
- engine child: PID **1133411** (`/home/vincenty/qwen4_fast/qwen4_fast_iq_pf8192 ...`, started 06:11, RSS 23.3 GB)
- GPU: RTX 3080 Ti 12 GB (sm_86), 11883/12288 MiB in use by the engine.
- Auth check (verified working while service up):
  `curl -s -H "Authorization: Bearer ${QWEN4_API_KEY}" http://127.0.0.1:8080/v1/models` → 200 JSON.

**Restart command** (to restore after GPU tests; launched detached so it survives this session):

```bash
cd /mnt/ssassd/Projects/qwen4_fast && nohup bash run-iq3-xxs-gsq-rco-128k-pf8192.sh \
  >/mnt/ssassd/build-cache/tmp/opencode/ple-restore-serve.log 2>&1 & disown
```

The script `exec`s serve.py with the configured API key and the production binary
`/home/vincenty/qwen4_fast/qwen4_fast_iq_pf8192` (untouched; we never rebuild inside
/home/vincenty/qwen4_fast). Post-restore verification: same authenticated curl must return 200.

## Environment facts

- Host RAM 46 GB; 20 cores; RTX 3080 Ti 12 GB (sm_86); CUDA 13.5 (`/opt/cuda/bin/nvcc`).
- ngram GGUFs (all single-tensor `per_layer_token_embd.weight [128, 160003584]`, GGUF v3):
  - IQ4_NL: 11,520,258,240 B → 72 B/row (4 × 18-B blocks)
  - Q8_0: 21,760,487,616 B → 136 B/row (4 × 34-B blocks)
  - BF16: 40,960,917,696 B → 256 B/row
  - location: `/mnt/ssassd/PolyStrata-data/models/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/ngram/` (xfs on sda)
  - production copy: `/home/vincenty/.qwen4_fast/models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` (xfs on nvme0n1p4)
- PLE hash constants live in the **trunk** GGUF metadata (`qwen4exp.ple.layer_multipliers`
  = [23703573157769, 20109073645365, 8052911324071], 16 head offsets/vocab sizes summing to
  160,003,584 = PLE_N_ROWS), packed into `qwen4_iq.q4iq` as `ple.multipliers/offsets/vocab_sizes`.
- Current engine loads the whole IQ4_NL table into 11.52 GiB NUMA-interleaved pinned UVA RAM
  (`alloc_numa_interleaved_mapped`, engine_iq.cu:1101-1125); lookup kernel `k_ple_iq4_nl_lookup`
  (kernels_iq_sm86.cuh:1848) hashes on GPU and reads 72 B rows over PCIe inside CUDA graphs.

## Design (settled after code walk)

- New `--ple-io ram|direct` (default `ram` = today's behavior, byte-identical production path).
- `direct` (Linux only): keep an `O_DIRECT` fd + persistent pread worker pool + bounded staging
  buffers (`max(pf_chunk, max_verify_T, 8) × 16 rows`), read only requested rows, assemble into a
  pinned mapped staging buffer the lookup kernel reads via UVA. Row indices are resolved on the CPU
  (exact mirror of the GPU hash incl. EOS reset and TreeSpec `ple_prev` indirection), which requires
  splitting the DFlash2 draft+verify mega graph in direct mode (draft block is synced to host first;
  the tree graphs `graph_t{4,6,8}_tree_*` are captured whenever tree mode is on, not only when
  `eff_sp > 0`).
- One unified device kernel `k_ple_lookup_iq` serves RAM (hash on GPU) and direct (staged rows)
  with per-format decode (IQ4_NL bit-exact preserved; Q8_0 and BF16 added in stage 2).
- Stage 2 validates GGUF metadata (name/shape/type/rows), dispatches BF16/Q8_0/IQ4_NL in both I/O
  modes, adds an init-time RAM feasibility guard (MemAvailable < table bytes → explicit error), and
  a `--ple-row-check` mode (GPU decode vs CPU decode vs Python golden reference).

## Log

### 2026-12-11

- 06:55 Recorded service state, verified authenticated request, confirmed worktree base `a44fa90`
  and production source parity (`engine_iq.cu` md5 identical between main checkout and deployed).
- 07:00 Parsed all three ngram GGUFs; confirmed shapes/types/row strides (see above); read trunk
  metadata for hash constants.
- 07:10 Wrote `csrc/ple_table_iq.hpp` (GGUF parse + validation, CPU row resolution, CPU decode,
  Linux O_DIRECT reader with worker pool). *Correction to an earlier draft of this entry:* the
  claim that `tools/ple_row_golden.py` and `tests/ple_row_check.cpp` were written at 07:10 was
  NOT true at the time — they were written and green later (see 08:40).
- 08:40 Wrote `tools/ple_row_golden.py` (independent Python reference: GGUF writer/parser, exact
  int64-wrapping hash mirror, GGML IQ4_NL/Q8_0/BF16 dequant) and `tests/ple_row_check.cpp` +
  `tests/run_ple_row_check.sh`. Bugs the CPU suite caught before any GPU run:
  - `ple_parse_gguf` double-`fclose` on validation failures (glibc abort),
  - IQ4_NL/Q8_0 scale field decoded as bf16 instead of IEEE f16 (`ple_f16_to_f32` added),
  - O_DIRECT block reads used `tensor_off + block*alg` instead of absolute `block*alg` (EINVAL),
  - `read_rows` assembly omitted `tensor_off` (rows read from file start),
  - file-tail partial block: O_DIRECT needs block-multiple lengths → second buffered fd.
  `tests/run_ple_row_check.sh`: **ALL PASS** (malformed-input rejection; linear + tree golden row
  resolution; f32-bit-exact IQ4_NL/Q8_0/BF16 decode; O_DIRECT vs buffered byte identity incl.
  block-boundary and EOF-tail rows).
- 09:05 Committed implementation + CPU evidence as `d4e0e39`. Built worktree sm_86 binary.
- 09:20 Stopped production service (clean SIGTERM of 1133354/1133411; GPU freed 11883→59 MiB).
  First GPU run revealed two driver-script bugs (`cd` depth, `--stop-ids -` stoll abort); the
  engine-side row checks from that run are valid (absolute paths) and preserved:
  - **rowcheck_direct_iq4nl: PASS** — "16384 bf16 outputs, direct staged, GPU vs CPU bit-identical",
    peak RSS **13 756 MiB** (logs/rowcheck_direct_iq4nl.log)
  - **rowcheck_ram_iq4nl: PASS** — "16384 bf16 outputs, RAM zero-copy, GPU vs CPU bit-identical",
    peak RSS **23 216 MiB** (logs/rowcheck_ram_iq4nl.log)
  → **direct I/O saves ~9.4 GiB RSS** (table no longer resident; production reference was 23.3 GB).
  - prod binary logs `pf_chunk=8192` (deployment build) vs worktree auto-tier 4096 — prefill
    chunking only; Gate A parity compares final tokens/logits.
- 09:4x Re-ran phase 1 (gen parity + logits) with fixed driver (see below for results).
- Gate C (sm_86, changed kernel): `k_ple_lookup_iq` **REG:26 STACK:0 LOCAL:0**
  (logs/cuobjdump_sm86.txt; only STACK:8 kernel in the binary is pre-existing
  `k_moe_gu_silu_q8_pf<12>`, byte-identical resource usage in the production binary).

13:10 AEST: PM verified all five remaining generation cases, committed the raw logs and signed off local features. See ACCEPTANCE.md. Production remains on the original pf8192 binary.

### Second audit on `cafe772`

- Started from a clean `feature/ple-direct-formats` at `cafe772`. The Linux CPU controls reproduced
  the statx zero-field acceptance and both GGUF overlap directions. The two temp-directory runs
  and logits artifact selftest passed before the GPU windows. [CPU evidence](gpu/logs/audit-cafe772/)
- The first profiler measurement read a scratch buffer after graph execution. On the 12 GB profile
  that allocation is reused, so the measurement could change with later work in the graph. The
  first window ended with exit 143 and the original service returned a real HTTP 200 completion.
  The replacement probe uses RAM device history and tokens or the direct reader's staged row IDs.
  [First window](gpu/logs/audit-cafe772/gpu-window-initial.log) ·
  [First restoration](gpu/logs/audit-cafe772/service-initial.log)
- The final exclusive GPU window ran the `81c898c` engine. The script selected the earlier
  instrumented `cafe772` control. Its runtime SHA-256 matches the archived build log and the
  control reproduced the history mismatch in both widths. The final engine matched the
  independent row reference before warmup, before timing and after timing. Offline checks
  confirmed the profiler output counts and rechecked the saved token streams and logits.
  [Final window](gpu/logs/audit-cafe772/gpu-window.log) ·
  [Artifact verification](gpu/logs/audit-cafe772/final-artifacts.log)
- The final window exited 0. The original pf8192 launcher returned to active service, and a
  subsequent chat completion returned HTTP 200 with eight output tokens.
  [Service verification](gpu/logs/audit-cafe772/service-restored.log)
