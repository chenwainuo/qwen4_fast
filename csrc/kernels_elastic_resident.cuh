#pragma once
// ElasticKV sparse decode cache. Adapted from csrc/kernels_kv_stream.cuh.
// Original KV streaming design and CLOCK replacement by OrpheusFei
// https://github.com/chenwainuo/qwen4_fast/pull/11 (e80d1dc)
// Parallel CLOCK slot assignment for INT8 decode by skygunner
// https://github.com/chenwainuo/qwen4_fast/pull/46 (3a41429)
// Only complete four-token groups BEFORE the current step are immutable.
// All writes (including tree compaction) target the regular ElasticKV pages.
// Slots pack 16 groups in the original 64-token layout, so attention needs
// no new dequantization path. An unassigned group uses the original page.
#include "elastic_kv.cuh"
#include <cuda/atomic>

namespace q4iq {

struct ResidentLayer {
    int* page_table;    // group -> slot, -1 absent, -2 claimed
    int* slot_block;    // slot -> group
    int* slot_stamp;    // last epoch used
    int* slot_ref;      // CLOCK second chance
    int* ctl;           // epoch, hand, misses, overflow, ticket, tasks, copied (u64), overflow steps (u64)
    int* miss_list;
    int* task_slot;
    uint8_t* pool;
    const uint8_t* host_page;
    int n_slots, miss_cap, max_groups;
};

// On checkpoint restore discard only groups that may be overwritten.
// Entries for older complete groups remain valid through tier migrations.
__global__ void k_resident_truncate(ResidentLayer* layers, int keep_groups) {
    ResidentLayer& s = layers[blockIdx.y];
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= s.n_slots) return;
    int g = s.slot_block[slot];
    if (g >= keep_groups) {
        s.page_table[g] = -1;
        s.slot_block[slot] = -1;
        s.slot_ref[slot] = 0;
    }
}

// Claim one block: resident blocks are stamped with this epoch and marked used; missing
// blocks are CAS-claimed (-1 -> -2) into the miss list. On miss-list overflow the claim is
// released (-2 -> -1) and *overflow is set — the block simply stays unresident (safe).
inline __device__ void stream_claim_block(ResidentLayer* s, int blk, int epoch, bool* overflow) {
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

// One CTA per sparse query. The last CTA performs a parallel CLOCK sweep.
__global__ void __launch_bounds__(256) k_resident_resolve(
    ResidentLayer* s, const int* topk_grp, const int* d_base_pos
) {
    int tid = threadIdx.x;
    int epoch = s->ctl[0];
    int committed = min(*d_base_pos >> 2, s->max_groups);
    __shared__ int s_last, s_n_miss, s_n_copied;
    for (int i = tid; i < 512; i += 256) {
        int g = topk_grp[blockIdx.x * 512 + i];
        if (g < 0 || g >= committed || !s->host_page[g >> 4]) continue;
        bool overflow = false;
        stream_claim_block(s, g, epoch, &overflow);
        if (overflow) atomicOr(&s->ctl[3], 1);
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

// Each warp copies four INT8 K/V rows and their half scales.
__global__ void __launch_bounds__(256) k_resident_fill(const ResidentLayer* s, uint8_t* const* pages) {
    auto layout = get_kv_page_layout(1);
    const int lane = threadIdx.x & 31;
    const int count = s->ctl[5];
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; i < count; i += gridDim.x * 8) {
        int g = s->miss_list[i], slot = s->task_slot[i];
        const uint8_t* src = pages[g >> 4];
        uint8_t* dst = s->pool + (slot >> 4) * layout.page_bytes;
        int src_row = (g & 15) * 128, dst_row = (slot & 15) * 128;
        #pragma unroll
        for (int t = lane; t < 128; t += 32) {
            reinterpret_cast<uint4*>(dst + layout.k_off)[dst_row + t] =
                reinterpret_cast<const uint4*>(src + layout.k_off)[src_row + t];
            reinterpret_cast<uint4*>(dst + layout.v_off)[dst_row + t] =
                reinterpret_cast<const uint4*>(src + layout.v_off)[src_row + t];
        }
        if (lane < 8) {
            int a = (g & 15) * 8 + lane, b = (slot & 15) * 8 + lane;
            reinterpret_cast<uint4*>(dst + layout.ks_off)[b] =
                reinterpret_cast<const uint4*>(src + layout.ks_off)[a];
            reinterpret_cast<uint4*>(dst + layout.vs_off)[b] =
                reinterpret_cast<const uint4*>(src + layout.vs_off)[a];
        }
    }
}

} // namespace q4iq
