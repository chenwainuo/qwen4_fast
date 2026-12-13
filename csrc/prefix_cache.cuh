#pragma once

#include "model_format_iq.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Fallback so this header also builds standalone; engine_iq.cu defines
// CUDA_CHECK before including it and the real macro wins there.
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)
#endif

namespace q4iq {

// Adapted from upstream qwen4_fast PR #8 (boxabirds) and PR #6 (antondziuin)
// with opt-in slots. Hybrid adaptive DMA and
// DFlash2 tree state are preserved at the call sites in engine_iq.cu.
// ============================================================================
// Hybrid Prefix Cache for Qwen4-35B-A3B (30x GDN + PLE + 10x QSA tail + DF2)
//
// Checkpoints are strictly 64-token aligned (pos % 64 == 0), matching QSA's
// compress_ratio=4. All QSA KV for tokens [0..pos-1] therefore stays valid
// in-place in VRAM; only GDN/PLE/indexer/DFlash state is copied out.
//
// Host RAM footprint per slot (~73 MiB pinned):
//   - 30 x GDN recurrent states : 30 * 32 * 128 * 128 * 4B = 60.00 MiB
//   - 30 x GDN conv1d states    : 30 * 3 * 8192 * 4B       =  2.81 MiB
//   - PLE conv + prev tokens    : 9 * 8192 * 2B + 16B      =  0.14 MiB
//   - 10 x QSA indexer tail     : 10 * 3 * 128 * 2B        =  0.01 MiB
//   - 5 x DFlash2 KV ring (2048): 5 * 2 * 2048 * 256 * 2B  = 10.00 MiB
// ============================================================================
struct HybridPrefixCache {
    static constexpr size_t GDN_STATE_BYTES = 32ULL * 128 * 128 * sizeof(float);       // 2 MiB
    static constexpr size_t GDN_CONV_BYTES  = 3ULL * GDN_QKV_DIM * sizeof(float);      // 96 KiB
    static constexpr size_t PLE_CONV_BYTES  = 9ULL * HC_DIM * sizeof(__nv_bfloat16);   // 144 KiB
    static constexpr size_t PLE_PREV_BYTES  = 2ULL * sizeof(int64_t);                  // 16 B
    static constexpr size_t IDX_TAIL_BYTES  = 3ULL * 128 * sizeof(__nv_bfloat16);      // 768 B
    static constexpr size_t DF_KV_BYTES     = (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16); // 1 MiB

    struct Slot {
        int pos = 0; // token count captured (always > 0 and pos % 64 == 0 when valid)
        uint64_t stamp = 0;
        std::vector<int64_t> prefix_ids;
        uint8_t* h_blob = nullptr;
        size_t blob_bytes = 0;
        bool has_df = false;

        // Offsets inside h_blob
        size_t off_gdn_state = 0;
        size_t off_gdn_conv  = 0;
        size_t off_ple_conv  = 0;
        size_t off_ple_prev  = 0;
        size_t off_idx_tail  = 0;
        size_t off_df_k      = 0;
        size_t off_df_v      = 0;
    };

    // Invariant: every valid slot's prefix_ids is a prefix of the tokens
    // currently resident in KV. A miss/reset invalidates all slots, a hit
    // invalidates slots deeper than the restored pos, and only prefill
    // saves new slots -- so matching compares slot.prefix_ids to the new
    // ids alone, with no separate live-token tracking.
    std::vector<Slot> slots;
    uint64_t clock_tick = 0;
    bool enabled = false;

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

    void init(int num_slots, bool with_dflash) {
        destroy();
        if (num_slots <= 0) {
            enabled = false;
            return;
        }
        slots.resize(num_slots);
        for (int i = 0; i < num_slots; ++i) {
            Slot& s = slots[i];
            s.has_df = with_dflash;
            size_t cur = 0;
            s.off_gdn_state = cur; cur += align64(30ULL * GDN_STATE_BYTES);
            s.off_gdn_conv  = cur; cur += align64(30ULL * GDN_CONV_BYTES);
            s.off_ple_conv  = cur; cur += align64(PLE_CONV_BYTES);
            s.off_ple_prev  = cur; cur += align64(PLE_PREV_BYTES);
            s.off_idx_tail  = cur; cur += align64((size_t)NUM_QSA_LAYERS * IDX_TAIL_BYTES);
            if (with_dflash) {
                s.off_df_k = cur; cur += align64((size_t)DF_NUM_LAYERS * DF_KV_BYTES);
                s.off_df_v = cur; cur += align64((size_t)DF_NUM_LAYERS * DF_KV_BYTES);
            }
            s.blob_bytes = cur;
            cudaError_t rc = cudaHostAlloc(&s.h_blob, s.blob_bytes, cudaHostAllocDefault);
            if (rc != cudaSuccess) {
                cudaGetLastError();
                fprintf(stderr, "WARNING: HybridPrefixCache failed to allocate %.1f MiB pinned RAM for slot %d; truncating to %d slots.\n",
                        (double)s.blob_bytes / (1024.0 * 1024.0), i, i);
                slots.resize(i);
                break;
            }
        }
        enabled = !slots.empty();
        if (enabled) {
            double mb_each = (double)slots[0].blob_bytes / (1024.0 * 1024.0);
            fprintf(stderr, "HybridPrefixCache initialized: %zu slots x %.1f MiB = %.1f MiB pinned RAM\n",
                   slots.size(), mb_each, mb_each * (double)slots.size());
        }
    }

    void destroy() {
        for (auto& s : slots) {
            if (s.h_blob) {
                cudaError_t rc = cudaFreeHost(s.h_blob);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                s.h_blob = nullptr;
            }
        }
        slots.clear();
        enabled = false;
    }

    ~HybridPrefixCache() { destroy(); }

    void invalidate_all() {
        for (auto& s : slots) {
            s.pos = 0;
            s.prefix_ids.clear();
        }
    }

    // Drop checkpoints deeper than the restored prefix (and anything that
    // diverged from it is already gone via invalidate_all on miss).
    void invalidate_after(int valid_len) {
        for (auto& s : slots) {
            if (s.pos > valid_len) {
                s.pos = 0;
                s.prefix_ids.clear();
            }
        }
    }

    // Find the deepest slot whose prefix_ids exactly match new_ids, with
    // pos < new_ids.size() so at least 1 token remains for prefill.
    int find_best_slot(const std::vector<int64_t>& new_ids) const {
        if (!enabled || new_ids.size() <= 64) return -1;
        int best_idx = -1;
        int best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (size_t)s.pos >= new_ids.size()) continue;
            if ((int)s.prefix_ids.size() != s.pos) continue;
            if (std::memcmp(s.prefix_ids.data(), new_ids.data(), (size_t)s.pos * sizeof(int64_t)) == 0) {
                if (s.pos > best_pos) {
                    best_pos = s.pos;
                    best_idx = i;
                }
            }
        }
        return best_idx;
    }

    int choose_victim_slot(int pos) const {
        // Reuse existing slot at exact same pos if present
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == pos) return i;
        }
        // Otherwise pick an empty slot first
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == 0) return i;
        }
        // Otherwise evict LRU slot (keeping slot 0 if it's the earliest shared prefix? LRU naturally keeps hot ones)
        int victim = 0;
        uint64_t min_stamp = slots[0].stamp;
        for (int i = 1; i < (int)slots.size(); ++i) {
            if (slots[i].stamp < min_stamp) {
                min_stamp = slots[i].stamp;
                victim = i;
            }
        }
        return victim;
    }

    void save_checkpoint(
        int pos,
        const int64_t* tokens_ptr,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        const __nv_bfloat16* d_ple_conv_state,
        const int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        if (!enabled || pos <= 0 || (pos & 63) != 0) return;
        int idx = choose_victim_slot(pos);
        Slot& s = slots[idx];
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.prefix_ids.assign(tokens_ptr, tokens_ptr + pos);

        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            d_gdn_state[i], GDN_STATE_BYTES, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            d_gdn_conv_state[i], GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_ple_conv, d_ple_conv_state, PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_ple_prev, d_ple_prev, PLE_PREV_BYTES, cudaMemcpyDeviceToHost, stream));
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            d_idx_tail[q], IDX_TAIL_BYTES, cudaMemcpyDeviceToHost, stream));
        }
        if (has_dflash && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                d_df_k_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                d_df_v_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
            }
        }
    }

    int restore_checkpoint(
        int slot_idx,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        Slot& s = slots[slot_idx];
        s.stamp = ++clock_tick;
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, s.h_blob + s.off_ple_conv, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, s.h_blob + s.off_ple_prev, PLE_PREV_BYTES, cudaMemcpyHostToDevice, stream));
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(d_idx_tail[q], s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            IDX_TAIL_BYTES, cudaMemcpyHostToDevice, stream));
        }
        if (has_dflash && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream));
            }
        }
        return s.pos;
    }

    // Deepest slot whose captured prefix is exactly toks[0..pos-1] (used to
    // attach a checkpoint to the outgoing live context at swap-out time).
    int find_slot_for_tokens(const std::vector<int64_t>& toks) const {
        int best_idx = -1;
        size_t best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (size_t)s.pos > toks.size()) continue;
            if ((int)s.prefix_ids.size() != s.pos) continue;
            if (std::memcmp(s.prefix_ids.data(), toks.data(), (size_t)s.pos * sizeof(int64_t)) == 0) {
                if ((size_t)s.pos > best_pos) { best_pos = (size_t)s.pos; best_idx = i; }
            }
        }
        return best_idx;
    }

    // Deepest valid slot (the #22 invariant makes its prefix_ids a prefix
    // of the currently resident KV). Used by ContextPool swap-out, which
    // needs exactly that prefix + blob; -1 when no slot is valid.
    int find_deepest_valid_slot() const {
        int best_idx = -1;
        int best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (int)s.prefix_ids.size() != s.pos) continue;
            if (s.pos > best_pos) { best_pos = s.pos; best_idx = i; }
        }
        return best_idx;
    }

    // Restore recurrent/DF state from an owned copy of a slot blob (see
    // ContextPool below). Blob layout/offsets are those of slots[0] (all slots
    // share one layout from init()).
    void restore_from_blob(
        const uint8_t* blob,
        bool entry_has_df,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        if (slots.empty() || blob == nullptr) return;
        const Slot& s = slots[0];
        for (int i = 0; i < 30; ++i) {
            cudaMemcpyAsync(d_gdn_state[i], blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_gdn_conv_state[i], blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        }
        cudaMemcpyAsync(d_ple_conv_state, blob + s.off_ple_conv, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_prev, blob + s.off_ple_prev, PLE_PREV_BYTES, cudaMemcpyHostToDevice, stream);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            cudaMemcpyAsync(d_idx_tail[q], blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            IDX_TAIL_BYTES, cudaMemcpyHostToDevice, stream);
        }
        if (has_dflash && entry_has_df && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                cudaMemcpyAsync(d_df_k_cache[l], blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_df_v_cache[l], blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
            }
        }
    }
};

// ============================================================================
// ContextPool: host-RAM snapshots of whole contexts (multi-context KV swap)
//
// The prefix cache above can only resume when the *previous* request left the
// matching QSA KV in VRAM (single global live chain). An interleaved divergent
// request (title generation, a second session, ...) forces reset_state() and
// destroys that chain. The pool fixes this by snapshotting the outgoing
// context to host RAM before it is overwritten:
//
//   - kv[]   : QSA K/V data + scales + indexer groups for tokens
//              [0..resume_pos), per QSA layer, in device layout order.
//              (Pageable host memory: the OS may swap it out under pressure.)
//   - blob[] : owned copy of the aligned recurrent checkpoint slot blob
//              (GDN/conv/PLE/idx-tail/DF state at resume_pos).
//   - tokens : full token stream that was live at swap-out (for matching).
//
// resume_pos is always a HybridPrefixCache slot pos (pf_chunk-aligned), so a
// swap-in resumes through exactly the same chunk-aligned tail re-feed (and
// hence the same logits) as an in-VRAM prefix-cache hit.
// ============================================================================
struct ContextPool {
    struct Entry {
        std::vector<int64_t> tokens;   // full live token stream at swap-out
        int resume_pos = 0;            // aligned checkpoint pos (KV bytes cover [0..resume_pos))
        int live_len = 0;
        uint64_t stamp = 0;
        bool has_df = false;
        size_t blob_bytes = 0;
        std::vector<uint8_t> kv;       // QSA KV/scales/idx-groups snapshot, engine layout
        std::vector<uint8_t> blob;     // recurrent checkpoint copy (slot layout)
    };

    std::vector<Entry> entries;
    int max_entries = 0;
    uint64_t clock_tick = 0;
    uint64_t swap_outs = 0;
    uint64_t swap_ins = 0;
    uint64_t swap_saved_tokens = 0;
    size_t budget_bytes = 0;  // 0 = unbounded; otherwise evict LRU snapshots over this total

    bool enabled() const { return max_entries > 0; }

    size_t total_snapshot_bytes() const {
        size_t t = 0;
        for (const auto& e : entries)
            t += e.kv.capacity() + e.blob.capacity() + e.tokens.capacity() * sizeof(int64_t);
        return t;
    }

    // Evict least-recently-used snapshots until the pool fits the byte budget.
    // Entries are cold (only read on swap-in), so the OS can spill the excess to
    // swap; this just prevents unbounded host-RAM growth (OOM guard).
    void enforce_budget() {
        if (budget_bytes == 0) return;
        while (total_snapshot_bytes() > budget_bytes) {
            int victim = -1;
            uint64_t min_stamp = UINT64_MAX;
            for (int i = 0; i < (int)entries.size(); ++i) {
                if (entries[i].resume_pos <= 0) continue;  // already empty
                if (entries[i].stamp < min_stamp) { min_stamp = entries[i].stamp; victim = i; }
            }
            if (victim < 0) break;
            entries[victim] = Entry{};
        }
    }

    static size_t lcp_len(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        size_t lim = std::min(a.size(), b.size());
        size_t l = 0;
        while (l < lim && a[l] == b[l]) ++l;
        return l;
    }

    // Best resumable entry for ids: deepest resume_pos that is a true prefix
    // of ids (lcp >= resume_pos) and leaves >= 1 token to feed. Touches the
    // winner's stamp so a following swap-out does not evict it.
    int find_best(const std::vector<int64_t>& ids) {
        int best_idx = -1;
        int best_resume = 0;
        uint64_t best_stamp = 0;
        for (int i = 0; i < (int)entries.size(); ++i) {
            const Entry& e = entries[i];
            if (e.resume_pos <= 0 || (size_t)e.resume_pos >= ids.size()) continue;
            if (lcp_len(e.tokens, ids) < (size_t)e.resume_pos) continue;
            if (e.resume_pos > best_resume ||
                (e.resume_pos == best_resume && e.stamp > best_stamp)) {
                best_resume = e.resume_pos;
                best_stamp = e.stamp;
                best_idx = i;
            }
        }
        if (best_idx >= 0) entries[best_idx].stamp = ++clock_tick;
        return best_idx;
    }

    // Entry to fill for `toks`: replaces an identical-token entry if present,
    // else a fresh slot, else the LRU entry. Returned entry is cleared.
    Entry& obtain(const std::vector<int64_t>& toks) {
        for (auto& e : entries) {
            if (e.tokens == toks) {
                e = Entry{};
                e.stamp = ++clock_tick;
                return e;
            }
        }
        if ((int)entries.size() < max_entries) {
            entries.emplace_back();
        } else {
            int victim = 0;
            uint64_t min_stamp = entries[0].stamp;
            for (int i = 1; i < (int)entries.size(); ++i) {
                if (entries[i].stamp < min_stamp) { min_stamp = entries[i].stamp; victim = i; }
            }
            entries[victim] = Entry{};
            entries[victim].stamp = ++clock_tick;
            return entries[victim];
        }
        Entry& e = entries.back();
        e.stamp = ++clock_tick;
        return e;
    }
};

} // namespace q4iq
