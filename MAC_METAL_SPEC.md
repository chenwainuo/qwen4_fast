# `qwen4_fast_metal` — Apple Silicon Metal Port Specification

Hand this file directly to an agent running locally on an **Apple Silicon Mac** (starting with **Apple M2 Pro 16 GB**, auto-scaling to every **M1 / M2 / M3 / M4 Base / Pro / Max / Ultra** from **16 GB to 512 GB**).

---

## 1. Mission & Non-Negotiable Rules

Build a **zero-Python, single-binary Objective-C++ / Metal 3 inference engine** (`qwen4_fast_metal`) for **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`) + `DFlash2`** that:

1. **Uses the exact same pre-packed single Hugging Face repo** (`https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast`, `iq3_xxs/` track, ~26.9 GB on disk — zero re-packing required!).
2. **Runs fast with zero swap thrashing on a 16 GB Mac (`M2 Pro 16 GB`)** where stock `llama.cpp` OOMs or thrashes swap (`<5–10 tok/s`).
3. **Auto-scales across all Apple Silicon Macs (`16 GB – 512 GB`)** via `sysctlbyname("hw.memsize")` + `device.recommendedMaxWorkingSetSize` — same binary, same Metal shaders.
4. **Passes strict `0`-diff parity:** `--mode dflash2` and `--mode hybrid` MUST match greedy `--mode nospec` **100% token-for-token** (`256/256` exact) AND match the CUDA engine's verified golden output IDs below (within expected FP16/BF16 tie tolerance; verified on HumanEval-164 >= 89% pass@1).
5. **Beats stock upstream `llama.cpp` Metal (`-ngl 99 -fa 1` or best fit)** on the exact same Mac, with raw saved logs for both engines in `benchmarks/apple_silicon/<chip>/`.

**Anti-slop rules:** Never estimate or extrapolate tok/s; never claim `0`-diff without running the parity check; always log exact macOS version, chip, unified RAM, wired memory used, SSD read MB/s, `raw T=1`, `HE-164 avg`, `peak`, `pp2048`/`pp8192`, and stock `llama.cpp` Metal baseline on the same machine.

---

## 2. Exact Source-of-Truth Files in This Repo

Do **not** guess model dimensions, quantization layouts, or layer math. Read these existing files directly:

| File | What to Reuse / Mirror |
|---|---|
| `csrc/model_format_iq.hpp` | **Pure C++17 (zero CUDA deps) — `#include` directly!** Contains `Q4IQHeader`, `Q4IQTensorEntry`, `GgmlType`, `ggml_blck_size`, `ggml_type_size`, and every exact Qwen4-35B-A3B / GDN / QSA / PLE / DFlash2 constant. |
| `csrc/engine_iq.cu` | Authoritative host loader (`Q4IQFile`, `find_gguf_first_tensor_offset`), tensor names, 40-layer forward pass order (`HC -> GDN/QSA -> PLE@L1 -> MoE`), QSA Top-2048 sparse indexer, `DFlash2` 5-layer drafter (`taps = {20, 24, 28, 32, 36}`), `T=8` verify + exact rollback, and `Hybrid` suffix-array mode. |
| `csrc/kernels_iq_w4.cuh` & `csrc/kernels_iq_sm86.cuh` | Exact bit-level dequantization formulas and lookup tables (`iq3xxs_grid`, `kvalues_iq4nl`, `ksigns_iq2xs`, `IQ3_XXS`, `IQ4_NL`, `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `BF16`). |
| `profiles/expert_profile_q4ep.bin` | Pre-computed hot-expert frequency ranking across all `40 × 256 = 10,240` experts (header + per-layer `(layer, expert)` order) used to keep the hottest experts resident in wired Metal memory on 16 GB Macs. |
| `deploy.sh` | Reference downloader for `chenwainuo/Qwen4-35B-A3B-qwen4_fast` (`iq3_xxs/` + `tokenizer-compat/`). Extend this to detect `uname -s == Darwin && uname -m == arm64` and build `qwen4_fast_metal`! |

### Weight Files (`iq3_xxs/` from `chenwainuo/Qwen4-35B-A3B-qwen4_fast`)

```bash
hf download chenwainuo/Qwen4-35B-A3B-qwen4_fast \
  --include "iq3_xxs/*" "tokenizer-compat/*" \
  --local-dir ./models_hf
```

- `models_hf/iq3_xxs/qwen4_iq.q4iq` — **15.04 GB** (dense weights ~1.78 GB + `embed_tokens` 0.95 GB + 10,240 MoE experts 11.28 GiB)
- `models_hf/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` — **11.52 GB** (10.73 GiB raw `IQ4_NL` PLE/Engram n-gram table)
- `models_hf/iq3_xxs/dflash2_q4.q4iq` — **0.42 GB** (5-layer `DFlash2` drafter + `pred_cb`/`succ_cb` codebooks)
- `models_hf/iq3_xxs/expert_profile_q4ep.bin` — **41 KB** (hot-expert residency order)
- `models_hf/tokenizer-compat/` — Qwen4 tokenizer

---

## 3. Memory Architecture for Apple M2 Pro 16 GB (and Auto-Scaling to 512 GB)

Stock `llama.cpp` chokes on 16 GB Macs because `14.03 GB` trunk + `10.73 GiB` PLE table = `~25 GB > 16 GB`, triggering heavy macOS swap thrashing (`<5–10 tok/s`).

Solve this cleanly with **NVMe-streamed PLE + `embed_tokens`** and **Profile-Guided Wired Metal Experts**:

### 3.1 NVMe-Streamed PLE & `embed_tokens` (Saves `11.68 GiB` of RAM!)
- **PLE table (`10.73 GiB`):** Each token touches only a tiny handful of hashed rows (`PLE_HEAD_DIM=128`, `16` heads, `IQ4_NL` = 72 bytes per 128-dim block → **~1.1 KB per token**, ~10–40 KB per verify block!).
- **Implementation (`macOS` `<sys/mman.h>`, `<fcntl.h>`):**
  - On hosts with `hw.memsize < 48 GiB`:
    1. Open `Qwen4-35B-A3B-ngram-IQ4_NL.gguf` with `open(path, O_RDONLY)` and call `fcntl(fd, F_RDAHEAD, 0)` (disables macOS speculative readahead!).
    2. Either `pread()` the exact hashed `block_iq4_nl` rows directly into a small `MTLResourceStorageModeShared` staging buffer (zero OS page-cache bloat, deterministic `<0.2 ms` latency on Apple NVMe!) **OR** `mmap(..., PROT_READ, MAP_PRIVATE)` + `madvise(MADV_RANDOM)` with periodic `madvise(MADV_DONTNEED)` so RSS stays `<64 MB`. **`pread()` + `F_NOCACHE` (or small LRU cache of 64 MB hot n-grams in RAM!) is strongly preferred** because macOS page-cache pressure won't evict wired Metal pages!
    3. Do the exact same `pread()` lookup for `embed_tokens` (`0.95 GiB`, only 1 row = `4 KB` read per token!).
  - On hosts with `hw.memsize >= 48 GiB`:
    - `mmap` PLE directly into unified RAM with `madvise(MADV_WILLNEED)` for zero-I/O GPU access.

### 3.2 Auto RAM-Tier Layout (`sysctlbyname("hw.memsize")`)

Query `uint64_t mem_bytes` and `uint64_t metal_budget = [device recommendedMaxWorkingSetSize]`:

| Mac RAM Tier | Target Wired Metal Budget | PLE + `embed_tokens` | MoE Experts (`11.28 GiB` total) | KV Cache |
|---|---:|---|---|---|
| **16 GB (M2 Pro / M4 16GB)** | `~10.0–10.5 GiB` (`~85%` of `recommendedMaxWorkingSetSize`) | `pread()` NVMe + 64 MB hot n-gram LRU (`<0.1 GiB` RAM) | Top **~65–72%** hot experts (`~7.4–8.1 GiB`, ranked by `expert_profile_q4ep.bin`) in wired `MTLBuffer`; remaining cold experts `pread()`/`mmap(MADV_RANDOM)` into reusable Metal scratch buffer! *(Optional Phase 4: add `IQ2_S` ~10 GB pack for 100% wired!)* | `INT8` KV (`16K` ctx ≈ `0.25 GiB`) |
| **24 GB** | `~16.0 GiB` | `pread()` NVMe + 256 MB LRU | **100% of 10,240 experts (`11.28 GiB`)** in wired `MTLBuffer`! | `INT8` KV (`64K` ctx) |
| **32–36 GB** | `~22.0 GiB` | `pread()` NVMe + 1 GB LRU | **100%** wired | `BF16` / `INT8` KV (`64K–128K`) |
| **48–512 GB** | `>= 36 GiB` | **100% RAM-resident** zero-copy `MTLBuffer` | **100%** wired | `BF16` KV (`64K–256K+`) |

**Key Metal tip on 16 GB Macs:** Do NOT over-allocate `MTLResourceStorageModeShared` past `recommendedMaxWorkingSetSize - 512 MiB` (on stock 16 GB macOS, `recommendedMaxWorkingSetSize` is typically `~10.67 GiB`). Exceeding it causes silent macOS kernel paging and destroys throughput. Always print exact `[Metal] recommendedMaxWorkingSetSize` and actual wired allocation at startup.

---

## 4. Phased Implementation Plan

### Phase 1: Clean Build + Exact `0`-Diff Correctness (`csrc/metal/`)
Create:
- `csrc/metal/engine_metal.mm` — Objective-C++ host runtime (reusing `csrc/model_format_iq.hpp` directly)
- `csrc/metal/kernels_iq.metal` — Metal 3.0 shaders compiled via `xcrun -sdk macosx metal` + `metallib` (or embedded runtime `newLibraryWithSource` + compiled `.metallib` fallback)
- `csrc/metal/nvme_store.hpp` — POSIX `pread` + `F_RDAHEAD=0` + tiny hot LRU for PLE & cold experts
- `Makefile.metal` / `CMakeLists.txt` target producing `./qwen4_fast_metal`

**Required CLI flags (exact parity with `qwen4_fast_iq` so `tools/eval_accuracy.py` works unmodified!):**
```bash
./qwen4_fast_metal \
  --model ./models_hf/iq3_xxs/qwen4_iq.q4iq \
  --ple-gguf ./models_hf/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash ./models_hf/iq3_xxs/dflash2_q4.q4iq \
  --expert-profile ./profiles/expert_profile_q4ep.bin \
  --max-seq 16384 --kv int8 --mode both --max-new 256 \
  --stop-ids 248044,248046 --prompts-file prompts.txt
```

**Phase 1 Exit Gate:**
1. `--mode both` prints `[PARITY] 256/256 exact match (0-DIFF PASS)` on all 4 board prompts (prose, code, JSON, edit).
2. Output token IDs match the CUDA golden reference in Section 6 (and HumanEval-164 achieves `~90%` pass@1 with `164/164` exact vs `nospec`).

### Phase 2: Apple Silicon Metal Kernel Optimization (Target: `~50–75` Raw `T=1`, `~140–240 tok/s` DFlash2 on M2 Pro 16 GB)
Optimize in this exact order (measure every step with `MTLCommandBuffer.GPUEndTime - GPUStartTime`!):
1. **Single `MTLCommandBuffer` per forward step** (and single `MTLComputeCommandEncoder` across the entire 40-layer step — avoid per-kernel `commit`/`waitUntilCompleted`!).
2. **Fast `IQ3_XXS` / `Q4_K` / `Q6_K` / `Q8_0` SIMD-group matvec (`T=1`):**
   - Put `iq3xxs_grid[256]`, `kvalues_iq4nl[16]`, and `ksigns_iq2xs[128]` in `constant` address space (hits Apple GPU constant cache at full speed).
   - 1–2 SIMD groups (32–64 threads) per output row (or 4 rows per SIMD group for wide `K=2048`), vectorized `uint2`/`uint4` loads, `simd_sum` reduction, zero threadgroup barriers when single-SIMD-group!
   - Fuse **MoE Gate + Up + SiLU** into one Metal kernel per layer (reads `x` once, outputs `TOP_K × 512` intermediate).
   - Fuse **HC RMSNorm + Down/Inj** and **GDN Conv1d + Delta-Rule State Update** into single kernels to cut memory traffic.
3. **Fast Batched Verify (`T=8` for `DFlash2`, `T=16..32` for `Hybrid`):**
   - Reuse loaded weight blocks across all `T=8` tokens in registers (`float acc[8]` per row) so verifying 8 draft tokens reads weights **ONCE** from unified memory!
   - On `200 GB/s` M2 Pro, `T=8` verify should cost only **~1.15×–1.35×** of `T=1`, unlocking **3.5×–4.5×** speculative speedup!
4. **Tiled `simdgroup_matrix` Prefill (`B=32..128`):**
   - Dequantize weight tiles into `threadgroup half` and multiply with `simdgroup_half8x8` MMA (`simdgroup_multiply_accumulate`) for dense projections + MoE + FlashAttention QSA prefill.
5. **Async Cold-Expert Prefetch (16 GB tier only):**
   - When an active expert in layer `l` is cold (not in wired Metal RAM), overlap `pread()` into a small ring staging buffer (`MTLResourceStorageModeShared`, 8 MB) with the GPU executing hot experts + shared expert in the same layer!

### Phase 3: Head-to-Head Benchmark vs. Stock `llama.cpp` Metal
Compile latest upstream `llama.cpp` with `-DGGML_METAL=ON` on the same Mac, symlink `Qwen4-35B-A3B-ngram-IQ4_NL.gguf` as shard `00002-of-00002.gguf` next to `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, and run:
```bash
./llama-bench -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -ngl 99 -fa 1 -p 2048,8192 -n 256 -r 3
```
*(Fallback `-ngl 34 / 30 / 26 / 20` if `-ngl 99` OOMs on 16 GB, recording the exact failure/OOM too!)*
Save all raw logs to `benchmarks/apple_silicon/m2pro_16gb/`.

### Phase 4 (Optional Follow-Up): OpenAI/OpenCode Server + One-Click Packaging
- Share the C++17 OpenAI `/v1/chat/completions` + `/v1/models` server (SSE + Qwen4 tool calling + `<think>` split) so **OpenCode**, **Open WebUI**, and **Tauri** `.dmg` plug straight into `qwen4_fast_metal`.
- If 16 GB cold-expert SSD traffic is >10% of step time, also add an optional `IQ2_S` (`~10 GB` trunk) weight pack so 100% of experts fit wired in a 16 GB Mac with zero cold reads.

---

## 5. Architecture Quick Reference (from `csrc/model_format_iq.hpp`)

- **Layers:** `40` (`l % 4 != 3` = 30 GDN linear-attention layers; `l % 4 == 3` = 10 QSA Top-2048 sparse attention layers)
- **Hidden / Hyper-Connections:** `HIDDEN_SIZE=2048`, `HC_COUNT=4`, `HC_DIM=8192`, `HC_LOW_RANK=256`, `RMS_NORM_EPS=1e-6f`
- **MoE:** `256` routed experts, `TOP_K=8`, `MOE_INTER=512`, plus 1 shared expert (`moe_sh_g/u/d` + sigmoid `moe_sh_gate`)
- **GDN:** `16` K heads, `32` V heads, `head_dim=128`, `conv_k=4`, `qkvz` + `ba` + `neg_A` + `dt_bias` + gated RMSNorm + `out`
- **QSA:** `16` Q heads (output `8192 = Q + gate`), `2` KV heads, `head_dim=256`, partial RoPE `64` (`ROPE_THETA=1e7`), Lightning Indexer (`4` heads × `128`, `QSA_TOP_K=2048`)
- **PLE (injected at Layer 1):** `16` heads × `128 = 2048`, `PLE_CONV_K=4`, `PLE_N_ROWS=160003584` (`IQ4_NL` in GGUF)
- **DFlash2 Drafter:** `5` layers, taps `attn_hyper_connection mixed_out` of target layers `{20, 24, 28, 32, 36}`, `DF_BLOCK_SIZE=8`, `DF_MASK_TOKEN_ID=248077`, `DF_SLIDING_WIN=2048`, `16` Q heads, `2` KV heads, `head_dim=128`, `inter=6144`, vocab `248320`

---

## 6. Golden Verification Vectors (Verified on RTX 4090 / 5080 / 3090 `qwen4_fast_iq`)

Use these exact outputs to sanity-check your Metal port before tuning speed:

1. **`pp2048` repeated prompt:**
   - Prompt: `tok.encode("The quick brown fox jumps over the lazy dog. Modern GPU kernels optimize memory bandwidth and compute intensity. " * 400, add_special_tokens=False)[:2048]`
   - Expected first 16 greedy (`--mode nospec`) token IDs (`INT8` or `BF16` KV):
     `6602,13,733,4098,5638,20459,11,3165,95085,8132,24546,9626,27224,539,21640,286`

2. **`pp8192` repeated prompt:**
   - Prompt: same text sliced `[:8192]`
   - Expected first 16 greedy token IDs:
     `1518,20368,303,40284,417,39100,6602,13,733,4098,5638,20459,11,3165,95085,8132`

3. **`iq_large_edit_hybrid` (2418 tokens, `--mode hybrid`, `INT8` KV):**
   - Expected first 16 output IDs:
     `71093,12305,198,464,43424,198,464,2857,198,464,8132,198,464,6673,198,464`

4. **Full Accuracy + Parity Gate:**
   - Run `python3 tools/eval_accuracy.py --suite humaneval --configs METAL_IQ3 --bin ./qwen4_fast_metal --tokenizer ./models_hf/tokenizer-compat` (the `METAL_IQ3` config supplies the `./models_hf/iq3_xxs` model/PLE/draft paths, `--expert-profile`, `--max-seq 8192` and `--kv int8`).
   - Target: **pass@1 ~89%–92%** (`~146–152 / 164`) AND **`exact_vs_ref = 164/164`** (`0`-diff vs greedy `nospec`)!
