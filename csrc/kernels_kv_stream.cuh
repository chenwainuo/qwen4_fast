// csrc/kernels_kv_stream.cuh — --kv-resident: host-backed INT8 QSA K/V + VRAM slot pool.
//
// Ported/adapted from OrpheusFei #11 commit e80d1dc99d4b0b57473dc9efefde409152d091f0
// ("feat(iq-engine): KV streaming"). This version supports INT8 only and uses
// a shared single-layer prefill buffer plus parallel slot assignment for decode.
//
// Model: the flat INT8 K/V/scale arrays stay in pinned, device-mapped host memory and are
// AUTHORITATIVE. The default kernels keep writing/reading exactly those pointers — a
// resident miss is just a slow (UVA) read, never wrong. A small VRAM slot pool caches
// 4-token groups (one indexer group = one page) that the sparse attention actually reads;
// slot contents are IDENTICAL bytes to the host rows, so:
//
// Stores and speculative compact commits refresh slots that already own the written page.
// Reset invalidates all slots. Prefix-cache restore keeps its shared prefix in place.
// A reader uses a slot only while the block and slot mappings agree.
//
// Resolve stamps resident pages and claims misses. The last CTA's 256 lanes assign slots
// with bounded parallel CLOCK probing (disjoint stripes, epoch guard, second
// chance), then the warp-per-page copy kernel fills those slots before attention.
// Long prefill stages the valid prefix with DMA and skips both kernels.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda/atomic>
#include <cstdint>

namespace q4iq {

// ---- INT8 page geometry (page = 4 tokens = one indexer group) ----
// Per token: K = 2 heads x 256 int8 = 512 B, V = 512 B, Ksc = 2 x 8 half = 32 B, Vsc = 32 B.
// Page (4352 B): [K: 4x512 @0][V: 4x512 @2048][Ksc: 4x32 @4096][Vsc: 4x32 @4224]
// Within the K/V region token t occupies [t*512 + kh*256 .. +256); scales [t*32 + kh*16 ..].
__host__ __device__ inline int kResPageBytes() { return 4352; }
__host__ __device__ inline int kResKRegion()   { return 0; }
__host__ __device__ inline int kResVRegion()   { return 2048; }
__host__ __device__ inline int kResKscRegion() { return 4096; }
__host__ __device__ inline int kResVscRegion() { return 4224; }

// Per-layer residency context. Lives in VRAM (one small array for all QSA layers);
// kernels take a pointer to their layer's element. nullptr = feature off (default path).
struct QsaStreamCtx {
    int* page_table;    // [max_groups] block -> slot; -1 unresident, -2 claimed this call
    int* slot_block;    // [n_slots] slot -> block; -1 empty
    int* slot_stamp;    // [n_slots] epoch of the last resolve call that used this slot
    int* slot_ref;      // [n_slots] CLOCK reference bit (second chance)
    int* ctl;           // [0] epoch [1] CLOCK hand [2] miss accumulator [3] overflow flag
                        // [4] done ticket [5] copy task count [6..7] cumulative copied pages (u64)
                        // [8..9] cumulative overflow events (u64) [10..] spare
    int* miss_list;     // [miss_cap] claimed blocks (phase 1) == task blocks (phase 2)
    int* task_slot;     // [miss_cap] slot assigned to miss_list[i], for i < ctl[5]
    uint8_t* slot_pool; // [n_slots][4352] VRAM slot pages
    const uint8_t* h_k;   // authoritative host copies (device pointers into pinned UVA)
    const uint8_t* h_v;
    const uint16_t* h_ks; // half scales reinterpreted as uint16
    const uint16_t* h_vs;
    int n_slots;
    int miss_cap;       // bounded by B*513 (dense worst case) and also by n_slots
    int page_bytes;     // 4352
    int max_groups;     // page_table capacity (block id bound)
};

// Claim one block: resident blocks are stamped with this epoch and marked used; missing
// blocks are CAS-claimed (-1 -> -2) into the miss list. On miss-list overflow the claim is
// released (-2 -> -1) and *overflow is set — the block simply stays unresident (safe).
inline __device__ void stream_claim_block(QsaStreamCtx* s, int blk, int epoch, bool* overflow) {
    if (blk < 0 || blk >= s->max_groups) { *overflow = true; return; }  // out-of-range id: never touch tables
    int old = atomicCAS(&s->page_table[blk], -1, -2);
    if (old == -1) {
        int idx = atomicAdd(&s->ctl[2], 1);
        if (idx < s->miss_cap) {
            s->miss_list[idx] = blk;
        } else {
            atomicCAS(&s->page_table[blk], -2, -1);  // bounded miss list full: release, stay unresident
            *overflow = true;
        }
    } else if (old >= 0 && old < s->n_slots) {
        if (s->slot_block[old] == blk && atomicExch(&s->slot_stamp[old], epoch) != epoch) {
            s->slot_ref[old] = 1;
        }
    }
    // old == -2: already claimed by another query this call
}

// Phase 1+2: mark/claim, then (last finished block) CLOCK-assign victims and build the
// copy task list. topk_grp == nullptr -> dense: mark pages intersecting [0, base_pos+B).
// Grid must be exactly B blocks, with one CTA per sparse query.
__global__ void __launch_bounds__(256) k_kv_resident_resolve_mark(
    QsaStreamCtx* s,
    const int* topk_grp,           // [B][512] group ids (-1 padded), or nullptr for dense
    const int* d_base_pos, int base_pos_imm,
    int B
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int epoch = s->ctl[0];
    __shared__ int s_last;
    __shared__ int s_n_miss;
    __shared__ int s_n_copied;

    if (topk_grp != nullptr) {
        for (int i = tid; i < 512; i += 256) {
            int g = topk_grp[(size_t)b * 512 + i];
            if (g < 0) continue;
            bool ovf = false;
            stream_claim_block(s, g, epoch, &ovf);
            if (ovf) atomicOr(&s->ctl[3], 1);
        }
        int valid_len = base_pos + b + 1;   // linear approx for the tail block (tree remaps fall back safely)
        if (tid == 0 && (valid_len & 3) != 0) {
            bool ovf = false;
            stream_claim_block(s, valid_len >> 2, epoch, &ovf);
            if (ovf) atomicOr(&s->ctl[3], 1);
        }
    } else {
        int end = base_pos + B;
        int dense_n_blocks = min((end >> 2) + ((end & 3) != 0), s->max_groups);
        for (int blk = b * 256 + tid; blk < dense_n_blocks; blk += B * 256) {
            bool ovf = false;
            stream_claim_block(s, blk, epoch, &ovf);
            if (ovf) atomicOr(&s->ctl[3], 1);
        }
    }

    __syncthreads();
    if (tid == 0) {
        // Publish the CTA's claims before the last CTA starts assigning slots.
        cuda::atomic_ref<int, cuda::thread_scope_device> ticket(s->ctl[4]);
        int done = ticket.fetch_add(1, cuda::memory_order_acq_rel);
        s_last = (done == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (!s_last) return;

    // Phase 2 (this CTA only, all 256 lanes): parallel CLOCK slot assignment.
    // Each lane owns the same disjoint slots on both sweeps, even for a
    // partial stripe. Protect current hits and new fills with this epoch.
    __shared__ int s_next_miss;
    __shared__ int s_max_off;
    __shared__ int s_hand0;
    __shared__ int s_nmiss;
    if (tid == 0) {
        s_hand0 = s->ctl[1];
        s_nmiss = min(s->ctl[2], s->miss_cap);
        s_next_miss = 0;
        s_max_off = -1;
    }
    __syncthreads();
    {
        const int n_miss = s_nmiss;
        const int hand0 = s_hand0;
        const int n_slots = s->n_slots;
        for (int pass = 0; pass < 2; ++pass) {
          for (int off = tid; off < n_slots; off += 256) {
            if (atomicAdd(&s_next_miss, 0) >= n_miss) break;
            const int slot = hand0 + off < n_slots ? hand0 + off : hand0 + off - n_slots;
            if (s->slot_stamp[slot] == epoch) continue;
            if (pass == 0 && s->slot_ref[slot]) {
                s->slot_ref[slot] = 0;
                continue;
            }
            const int mi = atomicAdd(&s_next_miss, 1);
            if (mi >= n_miss) break;
            atomicMax(&s_max_off, off);
            s->slot_stamp[slot] = epoch;
            const int blk = s->miss_list[mi];
            const int old_blk = s->slot_block[slot];
            if (old_blk >= 0) s->page_table[old_blk] = -1;
            s->slot_block[slot] = blk;
            s->slot_ref[slot] = 1;
            s->page_table[blk] = slot;  // the fill kernel completes before attention reads this slot
            s->task_slot[mi] = slot;
          }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int n_miss = s_nmiss;
        const int n_copied = min(s_next_miss, n_miss);
        s_n_miss = n_miss;
        s_n_copied = n_copied;
        s->ctl[1] = (s_max_off >= 0) ? (s_hand0 + s_max_off + 1) % s->n_slots : s_hand0;
        s->ctl[5] = n_copied;
        s->ctl[2] = 0;
        cuda::atomic_ref<int, cuda::thread_scope_device>(s->ctl[4]).store(0, cuda::memory_order_relaxed);
        s->ctl[0] = epoch + 1;
        if (n_copied != 0) atomicAdd((unsigned long long*)&s->ctl[6], (unsigned long long)n_copied);
        if (n_copied < n_miss || s->ctl[3]) {
            atomicAdd((unsigned long long*)&s->ctl[8], 1ULL);
            s->ctl[3] = 0;
        }
    }
    __syncthreads();
    for (int i = s_n_copied + tid; i < s_n_miss; i += 256) {
        s->page_table[s->miss_list[i]] = -1;
    }
}

// Each warp copies one page. All tasks have slots assigned by the preceding resolve.
__global__ void __launch_bounds__(256) k_kv_resident_copy(QsaStreamCtx* s) {
    const int n_task = s->ctl[5];
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int n_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (int i = warp; i < n_task; i += n_warps) {
        const size_t blk = s->miss_list[i];
        const int slot = s->task_slot[i];
        uint8_t* pg = s->slot_pool + (size_t)slot * s->page_bytes;
        const uint4* src_k = reinterpret_cast<const uint4*>(s->h_k + blk * 2048);
        const uint4* src_v = reinterpret_cast<const uint4*>(s->h_v + blk * 2048);
        uint4* dst_k = reinterpret_cast<uint4*>(pg + kResKRegion());
        uint4* dst_v = reinterpret_cast<uint4*>(pg + kResVRegion());
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int vec = t * 32 + lane;  // contiguous 512-byte row per warp
            dst_k[vec] = src_k[vec];
            dst_v[vec] = src_v[vec];
        }
        if (lane < 8) {
            reinterpret_cast<uint4*>(pg + kResKscRegion())[lane] = reinterpret_cast<const uint4*>(s->h_ks + blk * 64)[lane];
            reinterpret_cast<uint4*>(pg + kResVscRegion())[lane] = reinterpret_cast<const uint4*>(s->h_vs + blk * 64)[lane];
        }
    }
}

}  // namespace q4iq
