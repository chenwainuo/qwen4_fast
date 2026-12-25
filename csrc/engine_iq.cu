// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <memory>
#include <array>
#include <functional>
#include <unordered_map>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <future>
#include <charconv>
#include <optional>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define fseeko _fseeki64
#define ftello _ftelli64
struct WinMmapUVA {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
    void*  view  = nullptr;
    size_t map_len = 0;
    size_t view_delta = 0;
    bool   registered = false;

    WinMmapUVA() = default;
    WinMmapUVA(const WinMmapUVA&) = delete;
    WinMmapUVA& operator=(const WinMmapUVA&) = delete;
    ~WinMmapUVA() { close(); }

    const uint8_t* host_ptr() const {
        return view ? (reinterpret_cast<const uint8_t*>(view) + view_delta) : nullptr;
    }

    void close() {
        if (view) {
            if (registered) {
                cudaError_t rc = cudaHostUnregister(view);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) {
                    cudaGetLastError();
                }
                registered = false;
            }
            UnmapViewOfFile(view);
            view = nullptr;
        }
        map_len = 0;
        view_delta = 0;
        if (hMap) {
            CloseHandle(hMap);
            hMap = nullptr;
        }
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
    }

    // Map [file_off, file_off + nbytes) read-only and pin for zero-copy GPU UVA access.
    // Avoids consuming ~11.5 GiB of Windows pagefile commit charge under WDDM.
    bool open_and_pin(const std::string& path, uint64_t file_off, uint64_t nbytes, const void** out_dev_ptr) {
        close();
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { close(); return false; }
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        uint64_t gran = (si.dwAllocationGranularity > 0) ? (uint64_t)si.dwAllocationGranularity : 65536ULL;
        uint64_t aligned_off = (file_off / gran) * gran;
        uint64_t delta = file_off - aligned_off;
        map_len = (size_t)(delta + nbytes);
        view_delta = (size_t)delta;
        view = MapViewOfFile(hMap, FILE_MAP_READ, (DWORD)(aligned_off >> 32), (DWORD)(aligned_off & 0xFFFFFFFFULL), map_len);
        if (!view) { close(); return false; }
        cudaError_t rc = cudaHostRegister(view, map_len, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        registered = true;
        void* dev_base = nullptr;
        rc = cudaHostGetDevicePointer(&dev_base, view, 0);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        *out_dev_ptr = reinterpret_cast<const uint8_t*>(dev_base) + delta;
        return true;
    }
};
#elif defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "model_format_iq.hpp"
#include "ple_table_iq.hpp"
#include "kernels_iq_sm86.cuh"
#include "cpu_moe_iq.hpp"
#include "gguf_trunk.hpp"
#include "sampling.cuh"

// ---------------------------------------------------------------------------------------
// Generation cancellation: the Python server sends SIGUSR1 when the HTTP client disappears
// mid-stream, so the decode loop can break at the next step instead of burning the remaining
// max_new tokens while the single engine lock is held (see tools/serve.py request_cancel()).
#if defined(SIGUSR1)
static volatile std::sig_atomic_t g_q4_cancel_req = 0;
static void q4_on_cancel_signal(int) { g_q4_cancel_req = 1; }
static inline bool q4_cancel_pending() {
    if (g_q4_cancel_req == 0) return false;
    g_q4_cancel_req = 0;
    return true;
}
#endif

using namespace q4iq;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)

#include "prefix_cache.cuh"  // after CUDA_CHECK so its memcpys are checked; PR #8/#6 (see header)

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// .q4iq Flat Binary Reader (streaming / partial load so experts split cleanly!)
// ============================================================================
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = fopen(p.c_str(), "rb");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (int64_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = fread(p + done, 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
};

// Same manifest surface as Q4IQFile, backed by a direct GGUF trunk
// reader (auto-detected by magic). Entry bytes are pack-identical to
// tools/pack_gguf_iq.py output, streamed per tensor / expert slice.
struct TrunkView {
    std::string path;
    bool is_gguf = false;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;
    Q4IQFile q4iq;
    gguf_trunk::TrunkReader gguf;

    static bool has_gguf_magic(const std::string& p) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        char m[4] = {0};
        const size_t n = std::fread(m, 1, 4, f);
        std::fclose(f);
        return n == 4 && std::memcmp(m, "GGUF", 4) == 0;
    }
    void open(const std::string& p) {
        path = p;
        is_gguf = has_gguf_magic(p);
        if (!is_gguf) {
            q4iq.open(p);
            hdr = q4iq.hdr; map = q4iq.map;
            return;
        }
        std::string err;
        if (!gguf.open(p, err)) {
            fprintf(stderr, "ERROR: GGUF trunk load failed: %s\n", err.c_str());
            std::exit(1);
        }
        hdr.magic = Q4IQ_MAGIC; hdr.version = 1;
        hdr.n_tensors = (uint32_t)gguf.entries.size();
        for (const auto& e : gguf.entries) {
            Q4IQTensorEntry te{};
            std::memset(te.name, 0, sizeof(te.name));
            std::snprintf(te.name, sizeof(te.name), "%s", e.name.c_str());
            te.ggml_type = e.ggml_type; te.ndim = e.ndim; te.nbytes = e.nbytes;
            for (int i = 0; i < 4; ++i) te.shape[i] = e.shape[i];
            map[e.name] = te;
        }
        printf("Direct GGUF trunk: %s (%zu packed entries, pack-identical to .q4iq)\n",
               p.c_str(), gguf.entries.size());
    }
    const Q4IQTensorEntry& entry(const std::string& name) const {
        if (!is_gguf) return q4iq.entry(name);
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }
    bool has(const std::string& name) const {
        return is_gguf ? (map.find(name) != map.end()) : q4iq.has(name);
    }
    void read_tensor_host(const std::string& name, void* dst) {
        if (!is_gguf) { q4iq.read_tensor_host(name, dst); return; }
        std::string err;
        if (!gguf.read(name, dst, err)) {
            fprintf(stderr, "ERROR: GGUF read of '%s' failed: %s\n", name.c_str(), err.c_str());
            std::exit(1);
        }
    }
    void close() { q4iq.close(); gguf.close(); }
};

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        if (is_s8tc) {
            size_t tb = s8tc_tile_bytes_rt(gtype);
            m.ptr += (size_t)(row0 >> 4) * (size_t)(K >> 5) * tb;
            m.nbytes = (size_t)((new_N + 15) >> 4) * (size_t)(K >> 5) * tb;
        } else {
            m.ptr += (size_t)row0 * row_bytes;
            m.nbytes = (size_t)new_N * row_bytes;
        }
        return m;
    }
};

struct LayerWeightsIQ {
    // Hyper-connections
    const float *ahc_norm = nullptr, *mhc_norm = nullptr;
    GMat ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    GMat gdn_qkvz, gdn_ba, gdn_out;
    const float *gdn_conv = nullptr, *gdn_neg_A = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

    // QSA (l % 4 == 3)
    GMat attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *attn_idx_qn = nullptr, *attn_idx_kn = nullptr;

    // MoE Router + Shared Expert
    GMat moe_router, moe_sh_g, moe_sh_u, moe_sh_d;
    const float* moe_sh_gate = nullptr;

    // MoE Routed Experts (256 unified VRAM-or-UVA pointers!)
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    const uint8_t** d_exp_ptrs = nullptr; // device array [256] of VRAM/UVA pointers!
};

struct DFlashLayerIQ {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    GMat qkv, o, gu, dn;
};

// (GGUF parsing/validation for the external PLE table moved to csrc/ple_table_iq.hpp)

static inline bool alloc_numa_interleaved_mapped(uint8_t** out_host, size_t bytes) {
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
#if defined(SYS_mbind)
        unsigned long nodemask = ~0UL;
        (void)syscall(SYS_mbind, p, bytes, 3 /* MPOL_INTERLEAVE */, &nodemask, 64UL, 0U);
#endif
        // Fault pages in parallel across physical CPUs (interleaves across all NUMA nodes even if seccomp blocks mbind!)
        auto pcpus = discover_physical_cpus();
        int n_touch = std::min(4, std::max(1, (int)pcpus.size()));
        const size_t chunk = (bytes + (size_t)n_touch - 1) / (size_t)n_touch;
        std::vector<std::thread> ths;
        for (int ti = 0; ti < n_touch; ++ti) {
            int pin_cpu = pcpus.empty() ? -1 : pcpus[(size_t)ti * pcpus.size() / (size_t)n_touch];
            ths.emplace_back([p, bytes, ti, n_touch, pin_cpu]() {
                if (pin_cpu >= 0) pin_current_thread_cpu(pin_cpu);
                volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(p);
                // Stride by 2 MiB stripes across threads -> 25/25/25/25 NUMA balance!
                const size_t stripe = 2ULL << 20;
                for (size_t base = (size_t)ti * stripe; base < bytes; base += (size_t)n_touch * stripe) {
                    size_t end = std::min(bytes, base + stripe);
                    for (size_t off = base; off < end; off += 4096) vp[off] = 0;
                }
            });
        }
        (void)chunk;
        for (auto& th : ths) th.join();
        if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
            *out_host = reinterpret_cast<uint8_t*>(p);
            return true;
        }
        munmap(p, bytes);
    }
#endif
    return cudaHostAlloc(out_host, bytes, cudaHostAllocMapped) == cudaSuccess;
}

// ============================================================================
// Main Multi-Arch Qwen4 IQ Engine
// ============================================================================
struct Qwen4IQEngine {
    // Device 1 runs [0,20). Device 0 owns all DFlash taps, sampling and the API.
    static constexpr int cut = 20;
    static_assert(cut % 4 == 0 && cut <= DF_TAP_LAYERS[0]);
    Qwen4IQEngine* front = nullptr;
    bool first_half = false;
    int begin_layer() const { return front ? cut : 0; }
    int end_layer() const { return first_half ? cut : NUM_LAYERS; }
    cudaEvent_t handoff = nullptr;
    // Two bridge slots so device 1 can run chunk k+1 while device 0 runs chunk k (prefill only).
    int64_t *bridge_ids = nullptr;
    int *bridge_pos = nullptr;
    int8_t *bridge_path = nullptr;
    TreeSpecIQ *bridge_tree = nullptr;
    __nv_bfloat16 *bridge_hyper = nullptr, *bridge_norm = nullptr;
    block_q8_1 *bridge_q8 = nullptr;
    size_t bridge_rows = 0;
    // Device 1 finished writing slot s (owned by device 1, recorded on front->stream).
    cudaEvent_t slot_ready[2]{};
    // Device 0 finished reading slot s (owned by device 0, recorded on device-0 stream).
    cudaEvent_t slot_free[2]{};

    void init_link() {
        if (first_half || front)
            CUDA_CHECK(cudaEventCreateWithFlags(&handoff, cudaEventDisableTiming));
        // A cudaEvent can only be recorded on the device that created it, so each split engine
        // owns one side: the front half owns slot_ready (it records), device 0 owns slot_free.
        if (first_half) {
            for (int s = 0; s < 2; ++s) {
                CUDA_CHECK(cudaEventCreateWithFlags(&slot_ready[s], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(slot_ready[s]));
            }
        }
        if (!front) return;
        if (pf_chunk != front->pf_chunk || max_verify_T != front->max_verify_T ||
            kv_mode != front->kv_mode || max_verify_T != 8 || !has_dflash) {
            fprintf(stderr, "Split requires matched chunk sizes, KV formats and 8-token verification with DFlash2\n");
            std::exit(1);
        }
        const size_t rows = std::max(pf_chunk, 128);
        auto alloc = [](auto **p, size_t n) {
            CUDA_CHECK(cudaHostAlloc(p,n*sizeof(**p),cudaHostAllocPortable));
        };
        alloc(&bridge_ids,2*rows);
        alloc(&bridge_pos,1);
        alloc(&bridge_path,8);
        alloc(&bridge_tree,1);
        alloc(&bridge_hyper,2*rows*HC_DIM);
        alloc(&bridge_norm,2*rows*HC_DIM);
        alloc(&bridge_q8,2*128*256);
        bridge_rows = rows;
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaEventCreateWithFlags(&slot_free[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(slot_free[s]));
        }
        // Serial paths (single chunk, decode graphs) keep sharing device 0's staging buffer, which
        // the front reads through its own mapping. Pipelined prefill switches to per-device
        // staging (see prefill) so both halves can stage their own rows.
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaHostGetDevicePointer(&front->d_ple_stage, h_ple_stage, 0));
        CUDA_CHECK(cudaSetDevice(0));
    }

    // Pipelined prefill: device 1 reads the rows staged by stage_front_ple() in its own buffer.
    void use_front_ple_buffer(bool own) {
        if (!front) return;
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaHostGetDevicePointer(&front->d_ple_stage, own ? front->h_ple_stage : h_ple_stage, 0));
        CUDA_CHECK(cudaSetDevice(0));
    }

    // Start the front half on chunk [pos, pos+b) into bridge slot s. Called before the
    // current chunk's device-0 stage so both devices work on different chunks at once.
    void launch_front_chunk(int s, int b, bool sparse, int imm, const int64_t* host_ids) {
        auto *ids_s = bridge_ids + (size_t)s * bridge_rows;
        auto *hyper_s = bridge_hyper + (size_t)s * bridge_rows * HC_DIM;
        auto *norm_s = bridge_norm + (size_t)s * bridge_rows * HC_DIM;
        CUDA_CHECK(cudaSetDevice(1));
        // Slot s must be free on device 0 before device 1 overwrites it. The ids copy comes after
        // the wait so it cannot land in a slot device 0 is still reading.
        CUDA_CHECK(cudaStreamWaitEvent(front->stream, slot_free[s], 0));
        CUDA_CHECK(cudaMemcpyAsync(ids_s, host_ids, (size_t)b * sizeof(int64_t), cudaMemcpyHostToDevice, front->stream));
        CUDA_CHECK(cudaMemcpyAsync(front->d_tok_ids, ids_s, (size_t)b * sizeof(int64_t), cudaMemcpyDeviceToDevice, front->stream));
        front->forward_target_body(b, false, sparse, nullptr, imm, false, false, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(hyper_s, front->d_hyper, (size_t)b * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, front->stream));
        CUDA_CHECK(cudaMemcpyAsync(norm_s, front->d_normed, (size_t)b * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, front->stream));
        CUDA_CHECK(cudaEventRecord(front->slot_ready[s], front->stream));
        CUDA_CHECK(cudaEventRecord(front->ple_stage_ev, front->stream));
        CUDA_CHECK(cudaSetDevice(0));
    }

    // Stage the front half's PLE rows (its layer-1 lookup) into front->h_ple_stage. The rows are
    // resolved with the tail of the chunk before this one, saved/restored around the call.
    void stage_front_ple(int p, const std::vector<int64_t>& ids, int b) {
        if (!front || !front->ple_direct_mode) return;
        CUDA_CHECK(cudaEventSynchronize(front->ple_stage_ev));
        std::vector<int64_t> scratch(front->ple_stage_rows);
        ple_resolve_rows(ids.data() + p, b, h_ple_prev_cpu, nullptr, h_ple_mult.data(), h_ple_offs.data(),
                         h_ple_vsz.data(), scratch.data());
        std::string err;
        if (!front->ple_direct.read_rows(scratch.data(), (size_t)b * PLE_NUM_HEADS, front->h_ple_stage, err)) {
            fprintf(stderr, "ERROR: PLE direct staging failed: %s\n", err.c_str());
            std::exit(1);
        }
    }

    // Device-0 half of chunk [pos, pos+b) whose front output sits in bridge slot s.
    void forward_back_chunk(int s, int b, bool sparse, int imm, bool run_lm_head) {
        auto *hyper_s = bridge_hyper + (size_t)s * bridge_rows * HC_DIM;
        auto *norm_s = bridge_norm + (size_t)s * bridge_rows * HC_DIM;
        // Wait for slot s (the front's event), pull it into device 0, release the slot.
        CUDA_CHECK(cudaStreamWaitEvent(stream, front->slot_ready[s], 0));
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, hyper_s, (size_t)b * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_normed, norm_s, (size_t)b * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(slot_free[s], stream));
        forward_target_body(b, false, sparse, nullptr, imm, run_lm_head, false, nullptr, true);
    }

    // Cross-device events join the two streams during graph capture and eager prefill.
    void enter_front() {
        CUDA_CHECK(cudaEventRecord(handoff,stream));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaStreamWaitEvent(front->stream,handoff,0));
    }
    void leave_front() {
        CUDA_CHECK(cudaEventRecord(front->handoff,front->stream));
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamWaitEvent(stream,front->handoff,0));
    }
    void forward_front(int b, bool verify, bool sparse, const int* pos, int imm, bool tree,
                       std::future<void>* fill) {
        auto send = [](auto *host, auto *dev, size_t n, cudaStream_t s) {
            CUDA_CHECK(cudaMemcpyAsync(host,dev,n*sizeof(*dev),cudaMemcpyDeviceToHost,s));
        };
        auto receive = [](auto *dev, auto *host, size_t n, cudaStream_t s) {
            CUDA_CHECK(cudaMemcpyAsync(dev,host,n*sizeof(*dev),cudaMemcpyHostToDevice,s));
        };
        send(bridge_ids,d_tok_ids,b,stream);
        if (pos) send(bridge_pos,pos,1,stream);
        if (tree) send(bridge_tree,d_tree_spec,1,stream);
        enter_front();
        receive(front->d_tok_ids,bridge_ids,b,front->stream);
        if (pos) receive(front->d_pos,bridge_pos,1,front->stream);
        if (tree) receive(front->d_tree_spec,bridge_tree,1,front->stream);
        front->forward_target_body(b,verify,sparse,pos ? front->d_pos : nullptr,imm,false,tree,fill);
        send(bridge_hyper,front->d_hyper,b*HC_DIM,front->stream);
        send(bridge_norm,front->d_normed,b*HC_DIM,front->stream);
        if (verify || b<=64) send(bridge_q8,front->d_q8_8192,b*256,front->stream);
        leave_front();
        receive(d_hyper,bridge_hyper,b*HC_DIM,stream);
        receive(d_normed,bridge_norm,b*HC_DIM,stream);
        if (verify || b<=64) receive(d_q8_8192,bridge_q8,b*256,stream);
    }

    cudaStream_t stream      = nullptr;
    cudaStream_t stream_aux  = nullptr;
    cudaStream_t stream_copy = nullptr;
    cudaEvent_t  ev_fork     = nullptr;
    cudaEvent_t  ev_join     = nullptr;
    cudaEvent_t  ev_dma[2]{};
    cudaEvent_t  ev_comp[2]{};
    cudaEvent_t  ev_adapt_dma = nullptr;
    cudaEvent_t  ev_stage_fork = nullptr;
    cudaEvent_t  ev_stage_join = nullptr;
    bool         adapt_dma_pending = false;
    int          uva_cold_min = 2;
    int          gpu_cold_pct = 75;
    const uint8_t** d_dec_exp_ptrs = nullptr;
    int*         d_gpu_cold_ids    = nullptr;
    struct CapBucket { size_t cap = 0; std::vector<int> slots; };
    std::vector<CapBucket> cap_buckets;
    cublasHandle_t cublas_h  = nullptr;
    void* d_cublas_ws = nullptr;
    int max_seq = 65536;
    int max_groups = 16384;
    bool qsa_packed_i8_prefill = false;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 256;
    int max_verify_T = 8;
    int idx_batch = 64;
    int num_sms = 82;
    bool use_s8tc_packed = false;
    bool disable_wy = false;
    bool force_embed_uva = false;
    bool has_dflash = false;
    bool has_cvec   = false;
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = VOCAB_SIZE;
    float df_conf_thresh = 0.0f;

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4/8: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (compact ~108 MiB @ 98K vocab!)
    bool     df_lm_q4_compact = false;
    size_t   df_lm_q4_bytes   = 0;
    uint8_t* d_exp_vram     = nullptr;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on <=12GB GPUs)
    uint8_t* d_exp_uva_dev  = nullptr;

    // Wave 9: Hybrid CPU+GPU Co-Execution, Dynamic Adaptive VRAM Expert Cache & DMA-Staged Prefill (<=12GB GPUs!)
    static constexpr int PF_STAGE_CAP = 32;
    static constexpr int PF_TILE_CAP  = 2048;
    bool     hybrid_offload = false;
    uint8_t* d_phase_union  = nullptr; // Aliased scratch slab for <=16GB GPUs (saves ~380 MiB at pf_chunk=2048!)
    uint8_t* h_exp_all      = nullptr; // Full host pinned copy of all s8tc_stile experts (0 D2H on eviction!)
    const uint8_t* h_exp_host_ptrs[NUM_LAYERS * NUM_EXPERTS]{};
    const uint8_t* h_ptrs_mirror[NUM_LAYERS][NUM_EXPERTS]{};
    uint8_t  h_exp_in_vram[NUM_LAYERS * NUM_EXPERTS]{};
    uint8_t* d_exp_in_vram  = nullptr; // [40 * 256]
    int32_t* d_step_exp_hits= nullptr; // [40 * 256]
    int32_t  h_step_exp_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int32_t  h_pf_prompt_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int      exp_vram_slot[NUM_LAYERS * NUM_EXPERTS]{};
    float    exp_ema[NUM_LAYERS * NUM_EXPERTS]{};
    size_t   exp_blob_size[NUM_LAYERS * NUM_EXPERTS]{};
    std::vector<int>    slot_owner;
    std::vector<size_t> slot_byte_off;
    std::vector<size_t> slot_cap;
    uint8_t*        d_pf_stage[2]{};
    const uint8_t** d_pf_stage_ptrs[2]{};
    const uint8_t** h_pf_stage_ptrs[2]{};
    int*     d_pf_tile_exp[2]{};
    int*     d_pf_tile_start[2]{};
    int*     d_pf_tile_cnt[2]{};
    int*     d_pf_n_tiles[2]{};
    int*     h_pf_exp_off   = nullptr;
    int*     h_pf_hot_buf   = nullptr; // pinned [3 * 1024 + 1] for HOT work-tiles (disjoint from cold double-buf!)
    int*     h_pf_tile_buf[2]{}; // pinned [3 * 1024 + 1] per cold staging buffer
    HybridMoEDoorbell* h_doorbell = nullptr;
    HybridMoEDoorbell* d_doorbell = nullptr;
    uint32_t* d_doorbell_seq     = nullptr;
    uint32_t* d_doorbell_exp_seq = nullptr;
    HybridCpuMoEPool cpu_pool;
    int adapt_step_ctr = 0;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb (0 MiB VRAM!)
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE IQ4_NL table (11.52 GB host pinned RAM)
    uint8_t* h_ple_uva      = nullptr;
    const block_iq4_nl* d_ple_tbl = nullptr;
    // --ple-io direct (Linux O_DIRECT): bounded per-batch staging instead of the 11.5 GiB UVA table
    bool        ple_direct_mode = false;
    PleDirect   ple_direct;
    uint32_t    ple_fmt = PLE_FMT_IQ4_NL;
    uint32_t    ple_row_bytes = 72;
    std::vector<int64_t> h_ple_mult, h_ple_offs, h_ple_vsz;  // host copies of pack hash constants
    uint8_t*    h_ple_stage = nullptr;    // pinned mapped staging [stage_rows, row_bytes]
    void*       d_ple_stage = nullptr;    // UVA device pointer of h_ple_stage
    size_t      ple_stage_rows = 0;
    std::vector<int64_t> ple_row_scratch;
    cudaEvent_t ple_stage_ev = nullptr;
    int64_t     h_ple_prev_cpu[2] = {PLE_EOS_ID, PLE_EOS_ID};  // replica of d_ple_prev for staging
    bool ple_debug = false;
    PleReadStats ple_pf, ple_dec;
    double ple_prefetch_wait_ms = 0, ple_sync_io_ms = 0;
    int ple_prefetch_batches = 0;

    void log_ple_stats() const {
        if (!ple_debug) return;
        auto report = [](const char* phase, const PleReadStats& stats) {
            fprintf(stderr, "[ple-debug] phase=%s rows=%llu hits=%llu hit_pct=%.2f blocks=%llu read_bytes=%llu io_ms=%.3f",
                    phase, (unsigned long long)stats.rows, (unsigned long long)stats.hits,
                    stats.rows ? 100.0 * stats.hits / stats.rows : 0.0,
                    (unsigned long long)stats.blocks, (unsigned long long)stats.bytes, stats.io_ms);
        };
        report("prefill", ple_pf);
        fprintf(stderr, " sync_io_ms=%.3f prefetch_batches=%d prefetch_wait_ms=%.3f\n",
                ple_sync_io_ms, ple_prefetch_batches, ple_prefetch_wait_ms);
        report("decode", ple_dec);
        fprintf(stderr, "\n");
    }

    // Optional lookahead writes pageable memory while CUDA reads mapped staging.
    bool ple_prefetch = false;
    std::vector<uint8_t> ple_prefetch_stage;
#ifdef _WIN32
    WinMmapUVA win_ple_mmap;
    WinMmapUVA win_embed_mmap;
    WinMmapUVA win_df_pred_mmap;
    WinMmapUVA win_df_succ_mmap;
#endif

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    int prefix_cache_slots = 0;           // opt-in via --prefix-cache-slots (default off); --no-prefix-cache forces 0
    int pf_chunk_override = 0;            // --pf-chunk N (4096|8192); 0 = VRAM-tier auto
    uint64_t pf_last_reused = 0, pf_last_prefilled = 0;  // per-request counts for stderr reporting
    HybridPrefixCache prefix_cache;
    // Persistent incremental 4-gram index (avoids 25-45 ms 128K unordered_map rebuild on follow-up turns)
    struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
    std::unordered_map<uint64_t, PosRing> persist_ngram4_pos;
    std::vector<int64_t>                  persist_ngram4_toks;
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    float* d_gdn_preconv[30]{};           // [8, 8192]
    float** d_gdn_conv_ptrs = nullptr;
    float** d_gdn_preconv_ptrs = nullptr;
    __nv_bfloat16** d_gdn_qkvz_save_ptrs = nullptr;
    float** d_gdn_ba_save_ptrs = nullptr;
    const float** d_gdn_neg_A_ptrs = nullptr;
    const float** d_gdn_dt_bias_ptrs = nullptr;
    float** d_gdn_state_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [8, 64]
    __nv_bfloat16* d_gdn_qkvz_save[30]{}; // [8, 12288] post-conv for exact rollback replay

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // [8, 128]
    // Wave 24D: All-10-layer QSA pointer arrays + speculative tree indexer buffer (<2 KB VRAM!)
    void** d_k_cache_ptrs = nullptr;
    void** d_v_cache_ptrs = nullptr;
    half** d_k_scales_ptrs = nullptr;
    half** d_v_scales_ptrs = nullptr;
    __nv_bfloat16** d_idx_tail_ptrs = nullptr;
    __nv_bfloat16** d_idx_raw_save_ptrs = nullptr;
    int8_t** d_idx_k_grp_ptrs = nullptr;
    float**  d_idx_k_sc_ptrs = nullptr;
    const float** d_idx_kn_ptrs = nullptr;
    int8_t* d_idx_spec_k_s8 = nullptr; // [8, 128]
    float*  d_idx_spec_k_sc = nullptr; // [8]

    // DFlash2 KV Cache (circular window 2048)
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch / Activations (sized for pf_chunk = 256!)
    int64_t* d_tok_ids    = nullptr; // [pf_chunk]
    int64_t* d_out_ids    = nullptr; // [max_verify_T]
    // Exact Qwen4 top-k / top-p / temp sampling buffers (allocated only when enable_sampling==true)
    bool     enable_sampling = false;
    q4_sample::SampleConfig sample_cfg;
    float*   d_sample_logits = nullptr; // [max_verify_T, VOCAB_SIZE]
    float*   d_topk_part_v   = nullptr; // [max_verify_T, 64 * 64]
    int*     d_topk_part_i   = nullptr; // [max_verify_T, 64 * 64]
    float*   d_topk_v        = nullptr; // [max_verify_T, 64]
    int*     d_topk_i        = nullptr; // [max_verify_T, 64]
    float*   h_topk_v_pin    = nullptr; // [max_verify_T, 64]
    int*     h_topk_i_pin    = nullptr; // [max_verify_T, 64]
    int*     d_pos        = nullptr; // [1]
    int*     d_df_ctx_len = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr, *d_ple_gvn_pf = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    int*    d_qsa_topk   = nullptr; // [pf_chunk, 512]
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    float *d_hc_part4 = nullptr;
    float *d_sk2_part = nullptr; // Wave 8: [2, max_verify_T, 2048] Split-K=2 FP32 partials for gdn_out + attn_o
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    float* d_sh_gate_f32 = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr, *d_wy_halo = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;
    half  *d_df_q_rot = nullptr, *d_df_k_draft = nullptr;
    float *d_df_part_m = nullptr, *d_df_part_l = nullptr;
    int   *d_df_verify_len = nullptr, *h_df_verify_len_pin = nullptr;
    // Wave 24D: Lattice-DDTree + Suffix-Grafting buffers & config (<1 KB VRAM!)
    bool  use_tree         = true;
    float tree_temp        = 1.25f;
    float tree_temp_sample = 1.60f;
    float tree_decay       = 0.95f;
    int   tree_max_width   = 4;
    int   suffix_ngram     = 12;
    float tree_stop_p      = -1.0f; // <0 = auto (0.0 on full VRAM; 0.22 adaptive T in {4,6,8} on 8-12GB hybrid_offload!)
    TreeSpecIQ*   d_tree_spec    = nullptr;
    TreeSpecIQ*   h_tree_pin     = nullptr;
    int64_t*      h_df_block_pin = nullptr;
    float*        d_tree_temp    = nullptr;
    SuffixHintIQ* d_suf_hint     = nullptr;
    int8_t*       d_commit_path  = nullptr;

    // CUDA Graphs (0 CPU launch overhead for T=1/2/3/4/5/6/8/16/32/64/128, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t2_dense         = nullptr;
    cudaGraphExec_t graph_t2_sparse        = nullptr;
    cudaGraphExec_t graph_t3_dense         = nullptr;
    cudaGraphExec_t graph_t3_sparse        = nullptr;
    cudaGraphExec_t graph_t4_dense         = nullptr;
    cudaGraphExec_t graph_t4_sparse        = nullptr;
    cudaGraphExec_t graph_t5_dense         = nullptr;
    cudaGraphExec_t graph_t5_sparse        = nullptr;
    cudaGraphExec_t graph_t6_dense         = nullptr;
    cudaGraphExec_t graph_t6_sparse        = nullptr;
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t4_tree_dense    = nullptr;
    cudaGraphExec_t graph_t4_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t6_tree_dense    = nullptr;
    cudaGraphExec_t graph_t6_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t8_tree_dense    = nullptr;
    cudaGraphExec_t graph_t8_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_df_verify_dense  = nullptr;
    cudaGraphExec_t graph_df_verify_sparse = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    cudaGraphExec_t graph_commit_tree[8]{};
    bool graphs_captured = false;

    int cur_pos = 0;
    int df_ctx_len = 0;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;

    // ========================================================================
    // Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
    // ========================================================================
    void matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false,
        cudaStream_t st_override = nullptr
    ) {
        cudaStream_t st = (st_override != nullptr) ? st_override : stream;
        bool use_exact = exact_verify || (B <= 64);
        if (W.gtype == GGML_TYPE_BF16 && use_exact) {
            if (W.N <= 128 && (W.K & 7) == 0) {
                // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048] -> 64 blocks = 78% SM!)
                if (B == 1) {
                    if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g(W.N, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return;
            } else if ((W.K & 15) == 0) {
                // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
                dim3 g((W.N + 15) / 16, (B + 7) / 8);
                if (out_f32) k_bf16_tc_16r_sk4<true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_tc_16r_sk4<false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            } else if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
            if (W.N >= 128 && (W.K & 3) == 0) {
                // Wave 7: High-occupancy 256-block 1-row/block F32 MMV (0.855 ms -> ~0.16 ms, 100% 0-diff B=1..128!)
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_128_exact<true> <<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_128_exact<false><<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
            if (B == 1) {
                dim3 g(W.N, 1);
                if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        }

        // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
        if (W.is_s8tc && X_q8 != nullptr && use_exact) {
            int n_tiles = (W.N + 15) >> 4;
            auto launch_packed = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_S8P(GT) do { \
                    if (W.K == 256) { \
                        int g = (n_tiles + 3) / 4; \
                        if (out_f32) k_s8tc_packed_64r<GT, BT, true>     <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_64r<GT, BT, false>    <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true> <<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk8<GT, BT, false><<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else { \
                        if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true> <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4<GT, BT, false><<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
                #undef CALL_S8P
            };
            if      (B <= 8)  launch_packed(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_packed(std::integral_constant<int, 2>{});
            else              launch_packed(std::integral_constant<int, 4>{});
            return;
        }

        if (!W.is_s8tc && X_q8 != nullptr && B <= 8 && W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
            if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
                int g = (W.N + 15) / 16;
                if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                return;
            }
            if (B >= 2 && W.K == 2048 && W.N >= 512) {
                #define CALL_MMVQ_SX(GT) do { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                    else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
                #undef CALL_MMVQ_SX
                return;
            }
            auto launch_mmvq = [&](auto b_tag) {
                constexpr int BT = decltype(b_tag)::value;
                #define CALL_MMVQ(GT) do { \
                    if (W.K == 256) { \
                        int g = (W.N + 15) / 16; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.K == 512) { \
                        int g = (W.N + 7) / 8; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else { \
                        int g = (W.N + 3) / 4; \
                        if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
                #undef CALL_MMVQ
            };
            if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
            else        launch_mmvq(std::integral_constant<int, 8>{});
            return;
        }

        // Wave 4.6 Prefill (B > 64, or unpacked > 8):
        //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
        //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
        if (!out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr) {
            size_t n_a = (size_t)B * W.K;
            k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(X_bf16, d_pf_A_f16, n_a);
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
            #undef CALL_DQ_S8H
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
                        CUBLAS_CHECK(cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                W.N, B, W.K,
                &al16,
                W_h,        CUDA_R_16F, W.K,
                d_pf_A_f16, CUDA_R_16F, W.K,
                &be16,
                Y,          CUDA_R_16F, W.N,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
            size_t n_y = (size_t)B * W.N;
            k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, stream>>>(Y, n_y);
            return;
        }

        const __nv_bfloat16* W_bf = nullptr;
        int N_eff = W.N;
        if (W.gtype == GGML_TYPE_BF16) {
            W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
        } else if (W.gtype == GGML_TYPE_F32) {
            size_t nw = (size_t)W.N * W.K;
            k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float*>(W.ptr), d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        } else if (W.is_s8tc) {
            // Pad hc_down_inj N=260 -> 264 (multiple of 8) so cuBLAS hits BF16 Tensor Cores (3x faster!)
            if (W.N == 260 && out_f32) N_eff = 264;
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, d_pf_W_bf16, W.N, W.K, N_eff)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
            #undef CALL_DQ_S8BF
            W_bf = d_pf_W_bf16;
        } else {
            int total_sb = W.N * (W.K >> 8);
            int dq_g = (total_sb + 3) / 4;
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
            DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
            #undef CALL_DQ
            size_t nw = (size_t)W.N * W.K;
            k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, stream>>>(d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        }

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N_eff, B, W.K,
            &alpha,
            W_bf,   CUDA_R_16BF, W.K,
            X_bf16, CUDA_R_16BF, W.K,
            &beta,
            Y, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    // ========================================================================
    // Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale,
        const std::string& ple_io, size_t ple_cache_rows, bool prefetch_ple
    ) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_copy, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[i],  cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_adapt_dma, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_join, cudaEventDisableTiming));
        if (const char* ev = std::getenv("QWEN4_GPU_UVA_MIN")) uva_cold_min = std::atoi(ev);
        if (const char* ev = std::getenv("QWEN4_GPU_COLD_PCT")) gpu_cold_pct = std::atoi(ev);
        CUBLAS_CHECK(cublasCreate(&cublas_h));
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        CUDA_CHECK(cudaMalloc(&d_cublas_ws, 4ULL << 20));
        CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
        cvec_scale_mult = cvec_scale;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, first_half ? 1 : 0));
        num_sms = std::max(1, prop.multiProcessorCount);
        qsa_packed_i8_prefill = prop.major == 8 && prop.minor == 6;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
        printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

        TrunkView mf;
        mf.open(model_path);

        // Decide VRAM tier: 24GB+ gets full s8tc_packed + T=64 hybrid + pf_chunk=1024 + Q4_0 DF2 LM-head;
        // 16GB gets s8tc_packed + T=16 + pf_chunk=512; 12GB keeps exact 11.63 GiB footprint!
        size_t eff_total_b = (force_vram_mb > 0) ? ((size_t)force_vram_mb << 20) : total_b;
        size_t mf_total_bytes = 0;
        for (const auto& kv : mf.map) mf_total_bytes += kv.second.nbytes;
        const auto& emb_ent = mf.entry("embed_tokens");
        if (emb_ent.ggml_type != GGML_TYPE_BF16) {
            fprintf(stderr, "ERROR: embed_tokens must be BF16 (got ggml_type=%u). Re-pack with latest tools/pack_gguf_iq.py.\n",
                    emb_ent.ggml_type);
            std::exit(1);
        }
        bool embed_in_uva = force_embed_uva
                         || (eff_total_b < (20ULL << 30))
                         || (mf_total_bytes + (5120ULL << 20) > eff_total_b);
        use_s8tc_packed   = (eff_total_b >= (5ULL << 30));
        if (eff_total_b >= (20ULL << 30))      max_verify_T = (req_max_seq <= 262144) ? 128 : 64;
        else if (eff_total_b >= (14ULL << 30)) max_verify_T = 16;
        else                                   max_verify_T = 8;
        // Wave 6/8/9: Chunked d_sample_logits (max 16 tokens = 15.9 MiB) + compact DF2-Q4 LM (~108 MiB @ 98K vocab)!
        // Wave 9D: Phase-aliased scratch lets 8 GB & 12 GB GPUs run pf_chunk = 4096 (2x fewer PCIe DMA prefill passes!)
        if (eff_total_b >= (20ULL << 30))      pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);
        else if (eff_total_b >= (15ULL << 30)) pf_chunk = 2048;
        else if (eff_total_b >= (10ULL << 30)) pf_chunk = 4096;
        else if (eff_total_b >= (7ULL << 30))  pf_chunk = 2048; // 8 GB GPU tier: frees ~294 MiB for +250 more hot experts!
        else                                   pf_chunk = 1024; // 6 GB GPU tier: frees extra scratch for VRAM expert cache!
        if (pf_chunk_override > 0) pf_chunk = pf_chunk_override;
        bool make_df_lm_q4 = (!first_half && !dflash_path.empty() && eff_total_b >= (5ULL << 30));

        // 1. Partition dense tensors: raw vs coalesced 16x32 s8tc_packed!
        // In the layer split each device loads only the dense weights it executes: its own layer
        // range, the next layer's ahc_norm (the last owned layer's HC combine uses it), the output
        // head on device 0 and the PLE projections on device 1. Single-device keeps everything.
        auto layer_of = [](const std::string& name) -> int {
            if (name.size() < 4 || name[0] != 'L' || name[1] < '0' || name[1] > '9') return -1;
            return std::atoi(name.substr(1, name.find('.') - 1).c_str());
        };
        auto keep_dense = [&](const std::string& name) -> bool {
            if (!front && !first_half) return true;
            if (name == "lm_head" || name.rfind("output_hc.", 0) == 0) return !first_half;
            if (name.rfind("ple.", 0) == 0) {
                if (name == "ple.multipliers" || name == "ple.offsets" || name == "ple.vocab_sizes") return true;
                return first_half;
            }
            int l = layer_of(name);
            if (l >= 0 && (l < begin_layer() || l >= end_layer())) {
                return first_half && l == end_layer() && name == "L" + std::to_string(l) + ".ahc.norm";
            }
            return true;
        };
        size_t dense_slab_bytes = 0, s8tc_slab_bytes = 0, max_pack_raw = 0;
        std::vector<std::string> dense_names, pack_names;
        for (const auto& kv : mf.map) {
            const std::string& name = kv.first;
            if (name.find(".moe.blobs") != std::string::npos) continue;
            if (name.find(".moe.meta")  != std::string::npos) continue;
            if (embed_in_uva && name == "embed_tokens") continue;
            if (!keep_dense(name)) continue;
            const auto& e = kv.second;
            bool can_pack = use_s8tc_packed && (name != "embed_tokens") && gtype_supports_s8tc(e.ggml_type)
                         && e.ndim == 2 && (e.shape[1] % 32 == 0) && e.shape[0] >= 16;
            if (can_pack) {
                pack_names.push_back(name);
                size_t tb = s8tc_tile_bytes_rt(e.ggml_type);
                size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * tb;
                s8tc_slab_bytes += align256(pb);
                if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
            } else {
                dense_names.push_back(name);
                dense_slab_bytes += align256(e.nbytes);
            }
        }
        std::sort(dense_names.begin(), dense_names.end());
        std::sort(pack_names.begin(), pack_names.end());

        double t0 = now_sec();
        CUDA_CHECK(cudaMalloc(&d_dense_slab, dense_slab_bytes));
        if (s8tc_slab_bytes > 0) CUDA_CHECK(cudaMalloc(&d_dense_s8tc, s8tc_slab_bytes));
        std::unordered_map<std::string, uint8_t*> dev_ptrs;
        std::unordered_map<std::string, bool> is_packed;
        {
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : dense_names) {
                const auto& e = mf.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                mf.read_tensor_host(name, hbuf.data());
                CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                dev_ptrs[name] = d_dense_slab + cur;
                is_packed[name] = false;
                cur += align256(e.nbytes);
            }
            if (!pack_names.empty()) {
                uint8_t* d_tmp = nullptr;
                CUDA_CHECK(cudaMalloc(&d_tmp, max_pack_raw));
                size_t pcur = 0;
                for (const auto& name : pack_names) {
                    const auto& e = mf.entry(name);
                    if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                    mf.read_tensor_host(name, hbuf.data());
                    CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = ((N + 15) >> 4) * (K >> 5);
                    #define CALL_RP(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, d_dense_s8tc + pcur, N, K, rb)
                    DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP);
                    #undef CALL_RP
                    if (make_df_lm_q4 && name == "lm_head") {
                        df_lm_q4_compact = (df_vocab_limit > 0 && df_vocab_limit < 248032);
                        int q4_tiles = df_lm_q4_compact ? (((df_vocab_limit + 15) >> 4) + 4) : ((N + 15) >> 4);
                        int q4_total_w = q4_tiles * (K >> 5);
                        df_lm_q4_bytes = (size_t)q4_total_w * sizeof(s8tc_tile_q4_0);
                        CUDA_CHECK(cudaMalloc(&d_df_lm_q4, df_lm_q4_bytes));
                        #define CALL_Q4LM(GT) k_repack_lmhead_to_df_q4_0<GT><<<(q4_total_w + 3) / 4, 128, 0, stream>>>(d_tmp, reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), N, K, rb, df_lm_q4_compact ? df_vocab_limit : 0)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM);
                        #undef CALL_Q4LM
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    dev_ptrs[name] = d_dense_s8tc + pcur;
                    is_packed[name] = true;
                    size_t pb = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                    pcur += align256(pb);
                }
                CUDA_CHECK(cudaFree(d_tmp));
            }
        }
        if (embed_in_uva) {
            const auto& e = mf.entry("embed_tokens");
#ifdef _WIN32
            const void* dev_mapped = nullptr;
            if (!mf.is_gguf && win_embed_mmap.open_and_pin(model_path, e.offset, e.nbytes, &dev_mapped)) {
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_mapped);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA mmap pinned RAM (0 commit, saves VRAM!)\n", e.nbytes / 1073741824.0);
            } else
#endif
            if (front != nullptr && front->h_embed_uva != nullptr) {
                // The front half already pinned embed_tokens for its own lookups; device 0 reads the
                // same pages (DFlash anchor embedding) instead of pinning a second 0.95 GiB copy.
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, front->h_embed_uva, 0));
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
                printf("  embed_tokens (%.2f GiB) -> shared with device 1, zero-copy UVA pinned RAM\n", e.nbytes / 1073741824.0);
            } else {
                CUDA_CHECK(cudaHostAlloc(&h_embed_uva, e.nbytes, cudaHostAllocMapped | (first_half ? cudaHostAllocPortable : 0)));
                mf.read_tensor_host("embed_tokens", h_embed_uva);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.nbytes / 1073741824.0);
            }
        } else {
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs["embed_tokens"]);
        }

        auto is_supported_quant_dispatch = [](uint32_t t) -> bool {
            switch (t) {
                case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ1_M: return true;
                default: return false;
            }
        };
        auto get_mat = [&](const std::string& name) -> GMat {
            const auto& e = mf.entry(name);
            if (e.ggml_type != GGML_TYPE_BF16 && e.ggml_type != GGML_TYPE_F32 && !is_supported_quant_dispatch(e.ggml_type)) {
                fprintf(stderr, "ERROR: unsupported dense tensor '%s' ggml_type=%u\n", name.c_str(), e.ggml_type);
                std::exit(1);
            }
            GMat m;
            if (!dev_ptrs.count(name)) {
                // Not loaded on this device (split front half skips the output head); ptr stays null.
                m.ptr = nullptr;
                m.gtype = e.ggml_type;
                m.N = (int)e.shape[0];
                m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.nbytes;
                m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
                m.is_s8tc = false;
                return m;
            }
            m.ptr = dev_ptrs.at(name);
            m.gtype = e.ggml_type;
            m.N = (int)e.shape[0];
            m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
            m.nbytes = e.nbytes;
            m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
            m.is_s8tc = is_packed[name];
            return m;
        };
        auto get_f32 = [&](const std::string& name) -> const float* {
            const auto& e = mf.entry(name);
            if (e.ggml_type != GGML_TYPE_F32) {
                fprintf(stderr, "ERROR: tensor '%s' must be GGML_TYPE_F32 (0), got ggml_type=%u\n", name.c_str(), e.ggml_type);
                std::exit(1);
            }
            if (!dev_ptrs.count(name)) return nullptr;
            return reinterpret_cast<const float*>(dev_ptrs.at(name));
        };

        w_lm_head     = get_mat("lm_head");
        w_out_hc_norm = get_f32("output_hc.norm");
        w_out_hc_down = get_mat("output_hc.down");
        w_out_hc_up   = get_mat("output_hc.up");
        d_ple_mult    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.multipliers"));
        d_ple_offs    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.offsets"));
        d_ple_vsz     = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.vocab_sizes"));
        w_ple_key     = get_mat("ple.key_proj");
        w_ple_val     = get_mat("ple.value_proj");
        w_ple_nk      = get_f32("ple.norm_key");
        w_ple_nq      = get_f32("ple.norm_query");
        w_ple_nc      = get_f32("ple.norm_conv");
        w_ple_conv    = dev_ptrs.count("ple.conv1d") ? reinterpret_cast<const __nv_bfloat16*>(dev_ptrs.at("ple.conv1d")) : nullptr;

        size_t total_exp_bytes = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::string lp = "L" + std::to_string(l) + ".";
            lw.ahc_norm     = get_f32(lp + "ahc.norm");
            lw.ahc_down_inj = get_mat(lp + "ahc.down_inj");
            lw.ahc_up       = get_mat(lp + "ahc.up");
            lw.mhc_norm     = get_f32(lp + "mhc.norm");
            lw.mhc_down_inj = get_mat(lp + "mhc.down_inj");
            lw.mhc_up       = get_mat(lp + "mhc.up");
            if (l % 4 != 3) {
                lw.gdn_qkvz    = get_mat(lp + "gdn.qkvz");
                lw.gdn_ba      = get_mat(lp + "gdn.ba");
                lw.gdn_conv    = get_f32(lp + "gdn.conv");
                lw.gdn_neg_A   = get_f32(lp + "gdn.neg_A");
                lw.gdn_dt_bias = get_f32(lp + "gdn.dt_bias");
                lw.gdn_norm    = get_f32(lp + "gdn.norm");
                lw.gdn_out     = get_mat(lp + "gdn.out");
            } else {
                lw.attn_q      = get_mat(lp + "attn.q");
                lw.attn_k      = get_mat(lp + "attn.k");
                lw.attn_v      = get_mat(lp + "attn.v");
                lw.attn_q_norm = get_f32(lp + "attn.q_norm");
                lw.attn_k_norm = get_f32(lp + "attn.k_norm");
                lw.attn_o      = get_mat(lp + "attn.o");
                lw.attn_idx_qk = get_mat(lp + "attn.idx_qk");
                lw.attn_idx_qn = get_f32(lp + "attn.idx_qn");
                lw.attn_idx_kn = get_f32(lp + "attn.idx_kn");
            }
            lw.moe_router  = get_mat(lp + "moe.router");
            lw.moe_sh_gate = get_f32(lp + "moe.sh_gate");
            lw.moe_sh_g    = get_mat(lp + "moe.sh_g");
            lw.moe_sh_u    = get_mat(lp + "moe.sh_u");
            lw.moe_sh_d    = get_mat(lp + "moe.sh_d");

            int64_t meta[7];
            mf.read_tensor_host(lp + "moe.meta", meta);
            lw.gu_type      = (uint32_t)meta[0];
            lw.dn_type      = (uint32_t)meta[1];
            lw.gu_row_bytes = (size_t)meta[2];
            lw.dn_row_bytes = (size_t)meta[3];
            lw.up_off       = (size_t)meta[4];
            lw.dn_off       = (size_t)meta[5];
            lw.blob_bytes   = (size_t)meta[6];
            total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
        }
        printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s) in %.2fs\n",
               dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
               d_df_lm_q4 ? (df_lm_q4_compact ? " + compact DF2-Q4 LM" : " + 0.27 GiB DF2-Q4 LM") : "", now_sec() - t0);

        // 2. Load DFlash2 (compact Q4_0/Q8_0 ~165 MiB VRAM, repacked IN-PLACE to s8tc_packed + 0-VRAM UVA codebooks!)
        // The split front half (device 1) never drafts: skip the drafter so its ~270 MiB VRAM and
        // 242 MiB pinned codebooks stay on device 0 only.
        if (!first_half && !dflash_path.empty()) {
            Q4IQFile df;
            df.open(dflash_path);
            size_t df_gpu_bytes = 0, df_max_raw = 0;
            std::vector<std::string> df_gpu_names;
            for (const auto& kv : df.map) {
                if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                df_gpu_names.push_back(kv.first);
                const auto& e = kv.second;
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(e.ggml_type)) : e.nbytes;
                df_gpu_bytes += align256(bsz);
                if (can_p && e.nbytes > df_max_raw) df_max_raw = e.nbytes;
            }
            std::sort(df_gpu_names.begin(), df_gpu_names.end());
            CUDA_CHECK(cudaMalloc(&d_df_slab, df_gpu_bytes));
            uint8_t* d_df_tmp = nullptr;
            if (df_max_raw > 0) CUDA_CHECK(cudaMalloc(&d_df_tmp, df_max_raw));
            std::unordered_map<std::string, uint8_t*> df_ptrs;
            std::unordered_map<std::string, bool> df_packed;
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : df_gpu_names) {
                const auto& e = df.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                df.read_tensor_host(name, hbuf.data());
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                if (can_p) {
                    CUDA_CHECK(cudaMemcpy(d_df_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = (N >> 4) * (K >> 5);
                    if (e.ggml_type == GGML_TYPE_Q4_0) k_repack_to_s8tc<GGML_TYPE_Q4_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    else                               k_repack_to_s8tc<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = true;
                    cur += align256((size_t)(N >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type));
                } else {
                    CUDA_CHECK(cudaMemcpy(d_df_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = false;
                    cur += align256(e.nbytes);
                }
            }
            if (d_df_tmp) CUDA_CHECK(cudaFree(d_df_tmp));
            // pred_cb + succ_cb in zero-copy UVA pinned RAM (0 MiB VRAM!)
            const auto& ep = df.entry("sel.pred_cb");
            const auto& es = df.entry("sel.succ_cb");
#ifdef _WIN32
            const void *dev_p_cb = nullptr, *dev_s_cb = nullptr;
            if (win_df_pred_mmap.open_and_pin(dflash_path, ep.offset, ep.nbytes, &dev_p_cb) &&
                win_df_succ_mmap.open_and_pin(dflash_path, es.offset, es.nbytes, &dev_s_cb)) {
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_p_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(dev_s_cb);
            } else {
                win_df_pred_mmap.close();
                win_df_succ_mmap.close();
#else
            {
#endif
                size_t cb_tot = align256(ep.nbytes) + align256(es.nbytes);
                CUDA_CHECK(cudaHostAlloc(&h_df_cb_uva, cb_tot, cudaHostAllocMapped));
                df.read_tensor_host("sel.pred_cb", h_df_cb_uva);
                df.read_tensor_host("sel.succ_cb", h_df_cb_uva + align256(ep.nbytes));
                void* dev_cb = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_cb, h_df_cb_uva, 0));
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uint8_t*>(dev_cb) + align256(ep.nbytes));
            }

            auto df_mat = [&](const std::string& name) -> GMat {
                const auto& e = df.entry(name);
                GMat m; m.ptr = df_ptrs.at(name); m.gtype = e.ggml_type;
                m.N = (int)e.shape[0]; m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.nbytes; m.row_bytes = e.nbytes / (size_t)m.N;
                m.is_s8tc = df_packed[name];
                return m;
            };
            df_fc        = df_mat("fc");
            df_hnorm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("hidden_norm"));
            df_norm      = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("norm"));
            df_sel_hproj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("sel.hproj"));
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                std::string dp = "D" + std::to_string(l) + ".";
                auto& dl = df_layers[l];
                dl.in_norm    = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "in_norm"));
                dl.post_norm  = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "post_norm"));
                dl.q_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "q_norm"));
                dl.k_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "k_norm"));
                dl.qkv        = df_mat(dp + "qkv");
                dl.o          = df_mat(dp + "o");
                dl.gu         = df_mat(dp + "gu");
                dl.dn         = df_mat(dp + "dn");
                dl.aconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.base"));
                dl.aconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.proj"));
                dl.mconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.base"));
                dl.mconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.proj"));
            }
            df.close();
            has_dflash = true;
            printf("Loaded DFlash2 drafter (%.1f MiB VRAM + 0-VRAM UVA codebooks)\n", df_gpu_bytes / 1048576.0);
        }

        // 3. Load optional Control Vector (--cvec)
        if (!cvec_path.empty()) {
            Q4IQFile cf;
            cf.open(cvec_path);
            std::vector<float> dirs(NUM_LAYERS * HIDDEN_SIZE);
            cf.read_tensor_host("cvec.dirs", dirs.data());
            cf.read_tensor_host("cvec.scales", h_cvec_scales);
            CUDA_CHECK(cudaMalloc(&d_cvec_dirs, dirs.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_cvec_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice));
            cf.close();
            has_cvec = true;
            printf("Loaded refusal control vector (%s, scale=%.2f)\n", cvec_path.c_str(), cvec_scale_mult);
        }

        // 4. Load PLE table: --ple-io ram (full zero-copy UVA pinned RAM, default)
        //    or direct (Linux O_DIRECT: fd + bounded per-batch staging, page cache bypassed)
        {
            double tp = now_sec();
            PleGgufInfo pinfo;
            if (!ple_parse_gguf(ple_gguf_path, pinfo, true)) {
                fprintf(stderr, "ERROR: %s\n", pinfo.err.c_str());
                std::exit(1);
            }
            ple_fmt = ple_fmt_of_type(pinfo.ggml_type);  // IQ4_NL / Q8_0 / BF16 (parse validated)
            ple_row_bytes = pinfo.row_bytes;
            if (pinfo.rows != (uint64_t)PLE_N_ROWS) {
                fprintf(stderr, "ERROR: PLE GGUF rows=%llu, expected %lld for the Qwen4 PLE pack (%s)\n",
                        (unsigned long long)pinfo.rows, (long long)PLE_N_ROWS, ple_gguf_path.c_str());
                std::exit(1);
            }
            // Host copies of the pack's hash constants (mirror of the device arrays) — both I/O modes
            h_ple_mult.resize(3); h_ple_offs.resize(16); h_ple_vsz.resize(16);
            {
                const auto& em = mf.entry("ple.multipliers");
                const auto& eo = mf.entry("ple.offsets");
                const auto& ev = mf.entry("ple.vocab_sizes");
                if (em.nbytes != 24 || eo.nbytes != 128 || ev.nbytes != 128) {
                    fprintf(stderr, "ERROR: ple.* metadata arrays malformed in %s\n", model_path.c_str());
                    std::exit(1);
                }
                mf.read_tensor_host("ple.multipliers", h_ple_mult.data());
                mf.read_tensor_host("ple.offsets",     h_ple_offs.data());
                mf.read_tensor_host("ple.vocab_sizes", h_ple_vsz.data());
            }
            for (int h = 0; h < PLE_NUM_HEADS; ++h) {
                if (h_ple_offs[h] < 0 || h_ple_vsz[h] <= 0 ||
                    h_ple_offs[h] + h_ple_vsz[h] > (int64_t)pinfo.rows) {
                    fprintf(stderr, "ERROR: PLE head %d range [%lld, %lld) exceeds table rows %llu\n",
                            h, (long long)h_ple_offs[h], (long long)(h_ple_offs[h] + h_ple_vsz[h]),
                            (unsigned long long)pinfo.rows);
                    std::exit(1);
                }
            }
            if (ple_io == "direct") {
#if defined(__linux__) || defined(_WIN32)
                std::string derr;
                if (!ple_direct.open(ple_gguf_path, pinfo, derr)) {
                    fprintf(stderr, "ERROR: %s\n", derr.c_str());
                    std::exit(1);
                }
                ple_direct_mode = true;
                ple_stage_rows = (size_t)std::max(std::max(pf_chunk, max_verify_T), 8) * 16;
                CUDA_CHECK(cudaHostAlloc(&h_ple_stage, ple_stage_rows * ple_row_bytes, cudaHostAllocMapped | (front ? cudaHostAllocPortable : 0)));
                CUDA_CHECK(cudaHostGetDevicePointer(&d_ple_stage, h_ple_stage, 0));
                ple_row_scratch.resize(ple_stage_rows);
                CUDA_CHECK(cudaEventCreateWithFlags(&ple_stage_ev, cudaEventDisableTiming));
                if (ple_cache_rows && !ple_direct.set_row_cache(ple_cache_rows, derr)) {
                    fprintf(stderr, "ERROR: %s\n", derr.c_str());
                    std::exit(1);
                }
                ple_prefetch = prefetch_ple;
#if defined(_WIN32)
                printf("PLE %s table (%.2f GiB on disk) via Windows unpinned mmap: "
                       "staging %.1f MiB/batch, 0.00 GiB pinned RAM (%.2fs)\n",
                       ple_fmt_name(ple_fmt), pinfo.table_bytes / 1073741824.0,
                       ple_stage_rows * ple_row_bytes / 1048576.0, now_sec() - tp);
#else
                printf("PLE %s table (%.2f GiB on disk) via direct I/O (fd %d, alg %u B): "
                       "staging %.1f MiB/batch, page cache bypassed, table NOT resident in RAM (%.2fs)\n",
                       ple_fmt_name(ple_fmt), pinfo.table_bytes / 1073741824.0, ple_direct.fd,
                       ple_direct.alg, ple_stage_rows * ple_row_bytes / 1048576.0, now_sec() - tp);
                printf("PLE direct: row cache %zu rows (%.2f MiB data), prefetch %s\n",
                       ple_cache_rows, ple_cache_rows * ple_row_bytes / 1048576.0,
                       ple_prefetch ? "on" : "off");
#endif
#else
                fprintf(stderr, "ERROR: --ple-io direct is only supported on Linux and Windows builds\n");
                std::exit(1);
#endif
            } else if (ple_io == "ram") {
                uint64_t ple_bytes = pinfo.table_bytes;
                // Feasibility guard: the whole table must fit in available RAM (pinned, unswappable)
                {
                    unsigned long long mem_avail_kb = 0;
                    FILE* mif = fopen("/proc/meminfo", "r");
                    if (mif) {
                        char line[256];
                        while (fgets(line, sizeof(line), mif))
                            if (sscanf(line, "MemAvailable: %llu kB", &mem_avail_kb) == 1) break;
                        fclose(mif);
                    }
                    if (mem_avail_kb && ple_bytes + (2ULL << 30) > mem_avail_kb * 1024ULL) {
                        fprintf(stderr,
                                "ERROR: --ple-io ram needs %.2f GiB (+2 GiB headroom) for the PLE table but only "
                                "%.2f GiB is available. Use --ple-io direct (Linux) or free memory.\n",
                                ple_bytes / 1073741824.0, mem_avail_kb * 1024.0 / 1073741824.0);
                        std::exit(1);
                    }
                }
#ifdef _WIN32
                const void* dev_mapped = nullptr;
                if (win_ple_mmap.open_and_pin(ple_gguf_path, pinfo.data_off, ple_bytes, &dev_mapped)) {
                    d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_mapped);
                    printf("Loaded PLE %s table (%.2f GiB) via zero-copy UVA mmap in %.2fs\n",
                           ple_fmt_name(ple_fmt), ple_bytes / 1073741824.0, now_sec() - tp);
                } else
#endif
                {
                    if (!alloc_numa_interleaved_mapped(&h_ple_uva, ple_bytes)) {
                        fprintf(stderr, "ERROR: Failed to allocate pinned PLE buffer (%.2f GiB)\n", ple_bytes / 1073741824.0);
                        std::exit(1);
                    }
                    FILE* pf = fopen(ple_gguf_path.c_str(), "rb");
                    fseeko(pf, (int64_t)pinfo.data_off, SEEK_SET);
                    size_t done = 0;
                    while (done < ple_bytes) {
                        size_t chunk = std::min<size_t>(ple_bytes - done, 256ULL << 20);
                        size_t got = fread(h_ple_uva + done, 1, chunk, pf);
                        if (got == 0) { fprintf(stderr, "Short PLE read\n"); std::exit(1); }
                        done += got;
                    }
                    fclose(pf);
                    void* dev_p = nullptr;
                    CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_ple_uva, 0));
                    d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_p);
                    printf("Loaded PLE %s table (%.2f GiB) into zero-copy UVA RAM in %.2fs\n",
                           ple_fmt_name(ple_fmt), ple_bytes / 1073741824.0, now_sec() - tp);
                }
            } else {
                fprintf(stderr, "ERROR: --ple-io must be ram|direct (got '%s')\n", ple_io.c_str());
                std::exit(1);
            }
        }

        // 5. Auto-select highest-precision KV mode & allocate states + KV + scratch!
        max_seq = req_max_seq;
        max_groups = (max_seq + 3) / 4;
        if (req_kv_mode >= 0) {
            kv_mode = req_kv_mode;
        } else {
            // Auto: pick BF16 <= 64K if >=20GB, else INT8 if fits with 100% experts (or <=128K on 12GB), else INT4!
            if (eff_total_b >= (20ULL << 30)) {
                if (max_seq <= 65536) kv_mode = 0;
                else if (max_seq <= 524544) kv_mode = 1;
                else kv_mode = 2;
            } else if (eff_total_b >= (10ULL << 30)) {
                kv_mode = (max_seq <= 131072) ? 1 : 2;
            } else if (eff_total_b >= (7ULL << 30)) {
                kv_mode = (max_seq <= 32768) ? 1 : 2; // 8 GB GPU tier: INT8 up to 32K, INT4 above 32K
            } else {
                kv_mode = 2; // 6 GB GPU tier: INT4 KV preserves VRAM for hot experts!
            }
        }
        allocate_states_and_scratch(!disable_wy && eff_total_b >= (5ULL << 30), eff_total_b < (20ULL << 30));

        // 6. Auto-Resident Expert Placement (100% VRAM on >=16GB; Wave 9 Hybrid CPU+GPU + Adaptive Cache + DMA Prefill on <=12GB!)
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t avail_for_exp = 0;
        size_t res_b = (size_t)((eff_total_b < (10ULL << 30) && vram_reserve_mb == 384) ? 224 : vram_reserve_mb) << 20;
        if (force_vram_mb > 0) {
            size_t used_now = total_b - free_b;
            size_t cap_b = (size_t)force_vram_mb << 20;
            avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
        } else {
            avail_for_exp = (free_b > res_b) ? (free_b - res_b) : 0;
        }

        // Check whether all experts fit in VRAM; if not and all layers support Hybrid CPU+DMA, enable Wave 9 Hybrid Offload!
        auto gtype_supports_hybrid = [](uint32_t gt) -> bool {
            return gtype_supports_moe_stile(gt) || gtype_supports_moe_s8tc(gt);
        };
        size_t all_exp_aligned_bytes = 0, max_bsz_a = 0;
        bool all_hybrid = true;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            size_t bsz_a = align256(layers[l].blob_bytes);
            all_exp_aligned_bytes += (size_t)NUM_EXPERTS * bsz_a;
            if (bsz_a > max_bsz_a) max_bsz_a = bsz_a;
            if (!gtype_supports_hybrid(layers[l].gu_type) || !gtype_supports_hybrid(layers[l].dn_type)) {
                all_hybrid = false;
            }
        }
        bool want_hybrid = !front && !first_half && (all_exp_aligned_bytes > avail_for_exp) && all_hybrid;
        size_t stage_reserve = want_hybrid ? (2ULL * PF_STAGE_CAP * max_bsz_a + (4ULL << 20)) : 0ULL;
        if (want_hybrid && avail_for_exp > stage_reserve + (256ULL << 20)) {
            avail_for_exp -= stage_reserve;
        } else {
            want_hybrid = false;
        }

        // Build priority order of (layer, expert) from Q4EP measured histogram if present!
        std::vector<std::pair<int, int>> order;
        order.reserve(NUM_LAYERS * NUM_EXPERTS);
        std::vector<uint32_t> prof_cnts(NUM_LAYERS * NUM_EXPERTS, 0);
        bool loaded_prof = false;
        if (!exp_prof_path.empty()) {
            FILE* ef = fopen(exp_prof_path.c_str(), "rb");
            if (ef) {
                uint32_t magic = 0;
                if (fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) { // "Q4EP"
                    if (fread(prof_cnts.data(), 4, prof_cnts.size(), ef) == prof_cnts.size()) {
                        std::vector<std::pair<uint32_t, int>> ranked;
                        ranked.reserve(prof_cnts.size());
                        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
                            ranked.push_back({prof_cnts[idx], idx});
                        }
                        std::stable_sort(ranked.begin(), ranked.end(),
                            [](const auto& a, const auto& b){ return a.first > b.first; });
                        for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
                        loaded_prof = true;
                    }
                }
                fclose(ef);
            }
        }
        if (!loaded_prof) {
            order.clear();
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l)
                    order.push_back({l, e});
        }

        // Partition experts into VRAM vs Host RAM
        std::vector<bool> in_vram(NUM_LAYERS * NUM_EXPERTS, false);
        size_t vram_exp_bytes = 0, uva_exp_bytes = 0;
        vram_experts = 0;
        total_experts = (end_layer()-begin_layer())*NUM_EXPERTS;
        for (const auto& le : order) {
            if (le.first < begin_layer() || le.first >= end_layer()) continue;
            size_t bsz = align256(layers[le.first].blob_bytes);
            if (vram_exp_bytes + bsz <= avail_for_exp) {
                in_vram[le.first * 256 + le.second] = true;
                vram_exp_bytes += bsz;
                vram_experts++;
            } else {
                uva_exp_bytes += bsz;
            }
        }

        if ((front || first_half) && uva_exp_bytes) {
            fprintf(stderr,"Split requires enough VRAM for all local experts\n");
            std::exit(1);
        }
        double te = now_sec();
        // Allocate host-mapped UVA/hybrid expert buffer BEFORE the large VRAM expert slab so
        // Windows WDDM does not starve GART/page-table mappings after VRAM reaches ~98%.
        if (want_hybrid) {
            // NUMA-interleaved pinned host allocation for ALL experts (4x higher RAM BW on multi-NUMA EPYC, 0 D2H on eviction!)
            if (alloc_numa_interleaved_mapped(&h_exp_all, all_exp_aligned_bytes)) {
                hybrid_offload = true;
                void* dp = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_all, 0));
                d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
            } else {
                // Low host RAM fallback -> standard static UVA
                cudaGetLastError();
                want_hybrid = false;
            }
        }
        if (!hybrid_offload && uva_exp_bytes > 0) {
            CUDA_CHECK(cudaHostAlloc(&h_exp_uva, uva_exp_bytes, cudaHostAllocMapped));
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_uva, 0));
            d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
        }
        if (vram_exp_bytes > 0) CUDA_CHECK(cudaMalloc(&d_exp_vram, vram_exp_bytes));

        // Seed initial EMA scores from profile for Adaptive VRAM Expert Cache
        uint32_t max_pc = 1;
        for (auto c : prof_cnts) if (c > max_pc) max_pc = c;
        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
            exp_vram_slot[idx] = -1;
            h_exp_in_vram[idx] = in_vram[idx] ? 1 : 0;
            exp_ema[idx] = loaded_prof ? (0.3f + 2.5f * ((float)prof_cnts[idx] / (float)max_pc)) : 0.5f;
        }
        if (hybrid_offload) {
            slot_owner.assign(vram_experts, -1);
            slot_byte_off.assign(vram_experts, 0);
            slot_cap.assign(vram_experts, 0);
        }

        size_t v_cur = 0, u_cur = 0, all_cur = 0;
        int slot_cur = 0;
        std::vector<uint8_t> layer_buf;
        for (int l = begin_layer(); l < end_layer(); ++l) {
            std::string bname = "L" + std::to_string(l) + ".moe.blobs";
            const auto& e_ent = mf.entry(bname);
            if (layer_buf.size() < e_ent.nbytes) layer_buf.resize(e_ent.nbytes);
            mf.read_tensor_host(bname, layer_buf.data());
            size_t bsz = layers[l].blob_bytes;
            size_t bsz_a = align256(bsz);
            uint32_t l_gu_t = layers[l].gu_type;
            uint32_t l_dn_t = layers[l].dn_type;
            bool rp_gu = gtype_supports_moe_stile(l_gu_t);
            bool rp_dn = gtype_supports_moe_stile(l_dn_t);
            if (rp_gu || rp_dn) {
                const size_t up_off_l = layers[l].up_off;
                const size_t dn_off_l = layers[l].dn_off;
                auto worker = [&](int e0, int e1) {
                    for (int e = e0; e < e1; ++e) {
                        uint8_t* ptr = layer_buf.data() + (size_t)e * bsz;
                        if (rp_gu) {
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr,            MOE_INTER,   HIDDEN_SIZE);
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr + up_off_l, MOE_INTER,   HIDDEN_SIZE);
                        }
                        if (rp_dn) {
                            repack_moe_matrix_to_stile_host(l_dn_t, ptr + dn_off_l, HIDDEN_SIZE, MOE_INTER);
                        }
                    }
                };
                std::thread t0(worker,   0,  64);
                std::thread t1(worker,  64, 128);
                std::thread t2(worker, 128, 192);
                worker(192, 256);
                t0.join(); t1.join(); t2.join();
            }
            const uint8_t* h_ptrs[NUM_EXPERTS];
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                const int idx = l * NUM_EXPERTS + e;
                const uint8_t* src = layer_buf.data() + (size_t)e * bsz;
                exp_blob_size[idx] = bsz;
                if (hybrid_offload) {
                    memcpy(h_exp_all + all_cur, src, bsz);
                    h_exp_host_ptrs[idx] = h_exp_all + all_cur;
                    if (in_vram[idx]) {
                        CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                        h_ptrs[e] = d_exp_vram + v_cur;
                        exp_vram_slot[idx] = slot_cur;
                        slot_owner[slot_cur] = idx;
                        slot_byte_off[slot_cur] = v_cur;
                        slot_cap[slot_cur] = bsz_a;
                        slot_cur++;
                        v_cur += bsz_a;
                    } else {
                        h_ptrs[e] = d_exp_uva_dev + all_cur;
                    }
                    h_ptrs_mirror[l][e] = h_ptrs[e];
                    all_cur += bsz_a;
                } else if (in_vram[idx]) {
                    CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                    h_ptrs[e] = d_exp_vram + v_cur;
                    v_cur += bsz_a;
                } else {
                    memcpy(h_exp_uva + u_cur, src, bsz);
                    h_ptrs[e] = d_exp_uva_dev + u_cur;
                    u_cur += bsz_a;
                }
            }
            CUDA_CHECK(cudaMalloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        mf.close();

        if (hybrid_offload) {
            CUDA_CHECK(cudaMalloc(&d_exp_in_vram,   NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpy(d_exp_in_vram, h_exp_in_vram, NUM_LAYERS * NUM_EXPERTS, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_step_exp_hits, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_step_exp_hits, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_seq,     sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_exp_seq, 3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_seq,     0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_exp_seq, 0, 3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_dec_exp_ptrs,     NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMalloc(&d_gpu_cold_ids,     PF_STAGE_CAP * sizeof(int)));
            cap_buckets.clear();
            for (int s = 0; s < vram_experts; ++s) {
                size_t cap = slot_cap[s];
                bool found = false;
                for (auto& b : cap_buckets) {
                    if (b.cap == cap) { b.slots.push_back(s); found = true; break; }
                }
                if (!found) {
                    CapBucket nb; nb.cap = cap; nb.slots.push_back(s);
                    cap_buckets.push_back(std::move(nb));
                }
            }
            CUDA_CHECK(cudaHostAlloc(&h_doorbell, sizeof(HybridMoEDoorbell), cudaHostAllocMapped));
            memset(h_doorbell, 0, sizeof(HybridMoEDoorbell));
            void* dp_db = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp_db, h_doorbell, 0));
            d_doorbell = reinterpret_cast<HybridMoEDoorbell*>(dp_db);

            for (int b = 0; b < 2; ++b) {
                CUDA_CHECK(cudaMalloc(&d_pf_stage[b],      (size_t)PF_STAGE_CAP * max_bsz_a));
                CUDA_CHECK(cudaMalloc(&d_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*), cudaHostAllocDefault));
                memset(h_pf_stage_ptrs[b], 0, NUM_EXPERTS * sizeof(uint8_t*));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_exp[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_start[b], PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_cnt[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_n_tiles[b],    sizeof(int)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_tile_buf[b], (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));
            }
            CUDA_CHECK(cudaHostAlloc(&h_pf_exp_off, 257 * sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_pf_hot_buf, (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));

            uint32_t gu_t[NUM_LAYERS], dn_t[NUM_LAYERS];
            size_t gu_rb[NUM_LAYERS], dn_rb[NUM_LAYERS], up_o[NUM_LAYERS], dn_o[NUM_LAYERS];
            for (int l = 0; l < NUM_LAYERS; ++l) {
                gu_t[l]  = layers[l].gu_type;      dn_t[l]  = layers[l].dn_type;
                gu_rb[l] = layers[l].gu_row_bytes; dn_rb[l] = layers[l].dn_row_bytes;
                up_o[l]  = layers[l].up_off;       dn_o[l]  = layers[l].dn_off;
            }
            int req_cpu = 0;
            if (const char* ev = std::getenv("QWEN4_CPU_THREADS")) req_cpu = std::atoi(ev);
            cpu_pool.start(h_doorbell, h_exp_host_ptrs, gu_t, dn_t, gu_rb, dn_rb, up_o, dn_o, req_cpu);
        }

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
        printf("Experts resident: %d/%d (%.1f%% VRAM = %.2f GiB, %s RAM = %.2f GiB, profile=%s%s) loaded in %.2fs\n",
               vram_experts, total_experts, 100.0 * vram_experts / total_experts,
               vram_exp_bytes / 1073741824.0,
               hybrid_offload ? "Hybrid-CPU+DMA" : "UVA",
               (hybrid_offload ? all_exp_aligned_bytes : uva_exp_bytes) / 1073741824.0,
               loaded_prof ? "yes" : "round-robin",
               hybrid_offload ? (cpu_pool.use_avx2 ? ", AVX2+AdaptCache" : ", Scalar+AdaptCache") : "",
               now_sec() - te);
        if (hybrid_offload) {
            printf("Wave 9 Hybrid Offload ON: %d CPU threads (%s) + %d-slot Adaptive VRAM Cache + 2x%d DMA Prefill Staging\n",
                   cpu_pool.n_threads, cpu_pool.use_avx2 ? "AVX2+FMA exact-INT8" : "scalar", vram_experts, PF_STAGE_CAP);
        }
        printf("Ready! max_seq=%d (%s KV, QSA-Top2048 INT8-TC) | VRAM used: %.2f / %.2f GiB (%.2f GiB free)\n",
               max_seq, kv_str, (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, free_b / 1073741824.0);

        // Warm up cuBLAS BF16-TC + FP16-TC kernels during init() so the very first cold prefill pays ZERO JIT overhead!
        {
            float al = 1.0f, be = 0.0f;
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            int wb = pf_chunk;
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 264, wb, 8192, &al,
                d_pf_W_bf16, CUDA_R_16BF, 8192, d_normed, CUDA_R_16BF, 8192, &be,
                d_hc_down_inj_f32, CUDA_R_32F, 264, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al,
                d_pf_W_bf16, CUDA_R_16BF, 2048, d_mixed, CUDA_R_16BF, 2048, &be,
                d_gdn_qkvz, CUDA_R_16BF, 12288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (d_pf_A_f16 != nullptr) {
                CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al16,
                    d_pf_W_bf16, CUDA_R_16F, 2048, d_pf_A_f16, CUDA_R_16F, 2048, &be16,
                    d_gdn_qkvz, CUDA_R_16F, 12288, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        init_link();
        if (first_half) {
            // The split front half keeps its own checkpoints (layers 0-19 state only).
            prefix_cache.init(prefix_cache_slots, has_dflash);
            return;  // Device 0 captures both streams in the same graph.
        }
        prefix_cache.init(prefix_cache_slots, has_dflash);
        reset_state();
        capture_graphs();
#ifdef _WIN32
        {
            size_t post_free = 0, post_total = 0;
            if (cudaMemGetInfo(&post_free, &post_total) == cudaSuccess && post_free < (192ULL << 20)) {
                printf("  [WDDM-WARN] Only %.2f GiB VRAM free after graph capture (reserve=%d MiB); Windows WDDM may silently page VRAM!\n"
                       "              Consider increasing --vram-reserve-mb (e.g. %d).\n",
                       post_free / 1073741824.0, vram_reserve_mb, vram_reserve_mb + 256);
            }
        }
#endif
    }

    void allocate_states_and_scratch(bool enable_wy, bool use_phase_alias = false) {
        CUDA_CHECK(cudaMalloc(&d_ple_prev, 2 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)));
        // In the layer split each device allocates states only for the layers it runs; the
        // pointer arrays keep nulls elsewhere and the commit kernels index their own range.
        const int gi_lo = begin_layer() / 4 * 3, gi_hi = end_layer() / 4 * 3;
        const int q_lo  = begin_layer() / 4,     q_hi  = end_layer() / 4;
        for (int i = gi_lo; i < gi_hi; ++i) {
            CUDA_CHECK(cudaMalloc(&d_gdn_state[i],     32 * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_conv_state[i], 3 * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_preconv[i],    (size_t)max_verify_T * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_save[i],    (size_t)max_verify_T * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save[i],  (size_t)max_verify_T * 12288 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_conv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_preconv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_conv_ptrs, d_gdn_conv_state, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_preconv_ptrs, d_gdn_preconv, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        const float* h_neg_A[30]{};
        const float* h_dt_bias[30]{};
        for (int gi = gi_lo; gi < gi_hi; ++gi) {
            int l = gi + gi / 3;
            h_neg_A[gi]   = layers[l].gdn_neg_A;
            h_dt_bias[gi] = layers[l].gdn_dt_bias;
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save_ptrs, 30 * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_ba_save_ptrs,   30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_neg_A_ptrs,     30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_dt_bias_ptrs,   30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_state_ptrs,     30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_qkvz_save_ptrs, d_gdn_qkvz_save, 30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_ba_save_ptrs,   d_gdn_ba_save,   30 * sizeof(float*),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_neg_A_ptrs,     h_neg_A,         30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_dt_bias_ptrs,   h_dt_bias,       30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_state_ptrs,     d_gdn_state,     30 * sizeof(float*),         cudaMemcpyHostToDevice));

        // KV Cache (10 QSA layers)
        for (int q = q_lo; q < q_hi; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(int8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            } else {
                size_t kb = (size_t)max_seq * 2 * 128 * sizeof(uint8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            }
            CUDA_CHECK(cudaMalloc(&d_idx_k_grp[q], (size_t)max_groups * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_k_sc[q],  (size_t)max_groups * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_tail[q],  3 * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_raw_save[q], (size_t)max_verify_T * 128 * sizeof(__nv_bfloat16)));
        }
        // Wave 24D: All-10-layer QSA pointer arrays + speculative tree indexer buffer (<2 KB VRAM)
        const float* h_idx_kn[NUM_QSA_LAYERS]{};
        for (int q = q_lo; q < q_hi; ++q) h_idx_kn[q] = layers[q * 4 + 3].attn_idx_kn;
        CUDA_CHECK(cudaMalloc(&d_k_cache_ptrs,      NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_v_cache_ptrs,      NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_k_scales_ptrs,     NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMalloc(&d_v_scales_ptrs,     NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMalloc(&d_idx_tail_ptrs,     NUM_QSA_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_idx_raw_save_ptrs, NUM_QSA_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_grp_ptrs,    NUM_QSA_LAYERS * sizeof(int8_t*)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_sc_ptrs,     NUM_QSA_LAYERS * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_idx_kn_ptrs,       NUM_QSA_LAYERS * sizeof(const float*)));
        CUDA_CHECK(cudaMemcpy(d_k_cache_ptrs,      d_k_cache,      NUM_QSA_LAYERS * sizeof(void*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_cache_ptrs,      d_v_cache,      NUM_QSA_LAYERS * sizeof(void*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_scales_ptrs,     d_k_scales,     NUM_QSA_LAYERS * sizeof(half*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_scales_ptrs,     d_v_scales,     NUM_QSA_LAYERS * sizeof(half*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_tail_ptrs,     d_idx_tail,     NUM_QSA_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_raw_save_ptrs, d_idx_raw_save, NUM_QSA_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_k_grp_ptrs,    d_idx_k_grp,    NUM_QSA_LAYERS * sizeof(int8_t*),        cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_k_sc_ptrs,     d_idx_k_sc,     NUM_QSA_LAYERS * sizeof(float*),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_kn_ptrs,       h_idx_kn,       NUM_QSA_LAYERS * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_idx_spec_k_s8, 8 * 128 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_idx_spec_k_sc, 8 * sizeof(float)));

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMalloc(&d_df_k_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_df_v_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
            }
        }

        int C = pf_chunk;
        CUDA_CHECK(cudaMalloc(&d_tok_ids, C * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_out_ids, (size_t)max_verify_T * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_len, sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_hyper,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_normed, (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_inj_f32, (size_t)C * 264 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hc_down, (size_t)C * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mixed,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_inj_w,   (size_t)C * 4 * sizeof(float)));

        size_t exact_max_B = (size_t)std::max(max_verify_T, 64);
        CUDA_CHECK(cudaMalloc(&d_q8_8192, exact_max_B * 256 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_256,  exact_max_B * 8   * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_2048, (size_t)C * 64  * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_4096, exact_max_B * 128 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_512,  exact_max_B * 16  * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_block_out, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        // Verify-only persistent d_ple_gvn (read by commit_verify_state_body after Layer 39); prefill aliases Phase A!
        CUDA_CHECK(cudaMalloc(&d_ple_gvn, (size_t)(use_phase_alias ? max_verify_T : C) * HC_DIM * sizeof(__nv_bfloat16)));

        // Score buffer: idx_batch tokens * max_groups floats (4 MiB at 64K, 16 MiB at 1M!)
        idx_batch = (max_groups <= 32768) ? 64 : 16;
        CUDA_CHECK(cudaMalloc(&d_qsa_scores, (size_t)idx_batch * max_groups * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_topk_ids,      (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_topk_w,        (size_t)C * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_cnt,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exp_off,       257 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act_exp,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_act,         sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_tok,    (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_slot,   (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_exp,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_start,    PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_cnt,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_tiles,       sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hc_part4,      (size_t)8 * exact_max_B * 260 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sk2_part,      (size_t)2 * exact_max_B * HIDDEN_SIZE * sizeof(float)));

        size_t max_part_slots = std::max<size_t>((size_t)max_verify_T * 16 * 16, (size_t)C * 16 * 1);
        int C_pad = ((C + 63) / 64) * 64;
        int n_ch_max = C_pad / 64;

        if (use_phase_alias) {
            // Wave 9/12.5: Alias 5 strictly disjoint per-phase slabs inside d_phase_union (~480 MiB saved!)
            size_t szA = align256((size_t)C * PLE_IN_DIM * 2) + align256((size_t)C * HC_DIM * 2) * 5
                       + align256((size_t)C * HIDDEN_SIZE * 2);
            size_t szB = align256((size_t)C * 12288 * 2) + align256((size_t)C * 64 * 4) + align256((size_t)C * 4096 * 2);
            if (enable_wy) {
                szB += align256((size_t)32 * C_pad * 128 * 2) * 4
                     + align256((size_t)32 * n_ch_max * 64 * 64 * 2)
                     + align256((size_t)32 * n_ch_max * 4)
                     + align256((size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * 4);
            }
            size_t szC = align256((size_t)C * 8192 * 2) + align256((size_t)C * 512 * 2) * 2
                       + align256((size_t)C * 640 * 2) + align256((size_t)C * 4096 * 2) * 3
                       + align256((size_t)C * 4 * 128) + align256((size_t)C * 4 * 4)
                       + align256((size_t)C * 512 * 4)
                       + align256(max_part_slots * 256 * 4) + align256(max_part_slots * 4) * 2;
            size_t szD = align256((size_t)C * 256 * 4) + align256((size_t)C * 8 * 16 * sizeof(block_q8_1))
                       + align256((size_t)C * 8 * HIDDEN_SIZE * 4)
                       + align256((size_t)C * 512 * 2) * 3 + align256((size_t)C * HIDDEN_SIZE * 2)
                       + align256((size_t)C * 4);
            size_t szE = align256((size_t)C * HC_DIM * 2);
            size_t union_sz = std::max({szA, szB, szC, szD, szE});
            CUDA_CHECK(cudaMalloc(&d_phase_union, union_sz));

            // Phase A (Layer 1 PLE)
            size_t o = 0;
            d_ple_emb = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * PLE_IN_DIM * 2);
            d_ple_k   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_kn  = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_qn  = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_v      = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            d_ple_gv     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);
            d_ple_gvn_pf = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HC_DIM * 2);

            // Phase B (GDN + WY workspace)
            o = 0;
            d_gdn_qkvz   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 12288 * 2);
            d_gdn_ba_f32 = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)C * 64 * 4);
            d_gdn_core   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            if (enable_wy) {
                d_wy_W     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_U     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_Q     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_K     = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * C_pad * 128 * 2);
                d_wy_Mqk   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)32 * n_ch_max * 64 * 64 * 2);
                d_wy_Glast = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)32 * n_ch_max * 4);
                d_wy_halo  = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * 4);
            }

            // Phase C (QSA Attention + DFlash2 Split-KV part_O)
            o = 0;
            d_q_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 8192 * 2);
            d_k_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_v_raw    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_idx_qk   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 640 * 2);
            d_q_rot    = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_q_gate   = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_attn_out = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 4096 * 2);
            d_idx_q_s8 = reinterpret_cast<int8_t*>(d_phase_union + o);        o += align256((size_t)C * 4 * 128);
            d_idx_q_sc = reinterpret_cast<float*>(d_phase_union + o);         o += align256((size_t)C * 4 * 4);
            d_qsa_topk = reinterpret_cast<int*>(d_phase_union + o);           o += align256((size_t)C * 512 * 4);
            d_part_O   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 256 * 4);
            d_part_m   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 4);
            d_part_l   = reinterpret_cast<float*>(d_phase_union + o);         o += align256(max_part_slots * 4);

            // Phase D (MoE + Shared Expert running in parallel)
            o = 0;
            d_router_logits = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 256 * 4);
            d_moe_inter_q8  = reinterpret_cast<block_q8_1*>(d_phase_union + o); o += align256((size_t)C * 8 * 16 * sizeof(block_q8_1));
            d_moe_part8     = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 8 * HIDDEN_SIZE * 4);
            d_sh_g          = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_u          = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_act        = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * 512 * 2);
            d_sh_out        = reinterpret_cast<__nv_bfloat16*>(d_phase_union + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            d_sh_gate_f32   = reinterpret_cast<float*>(d_phase_union + o);      o += align256((size_t)C * 4);

            // Phase E (HC Up prefill scratch)
            d_hc_up = reinterpret_cast<__nv_bfloat16*>(d_phase_union);
        } else {
            CUDA_CHECK(cudaMalloc(&d_hc_up,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_emb, (size_t)C * PLE_IN_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_k,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_kn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_qn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_v,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ple_gv,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));

            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz,  (size_t)C * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_f32,(size_t)C * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_core,  (size_t)C * 4096 * sizeof(__nv_bfloat16)));

            CUDA_CHECK(cudaMalloc(&d_q_raw,    (size_t)C * 8192 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_k_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_v_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_qk,   (size_t)C * 640 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q_rot,    (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q_gate,   (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)C * 4096 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_s8, (size_t)C * 4 * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_q_sc, (size_t)C * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_qsa_topk, (size_t)C * 512 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_part_O, max_part_slots * 256 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_part_m, max_part_slots * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_part_l, max_part_slots * sizeof(float)));

            CUDA_CHECK(cudaMalloc(&d_router_logits, (size_t)C * 256 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_moe_inter_q8,  (size_t)C * 8 * 16 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_moe_part8,     (size_t)C * 8 * HIDDEN_SIZE * sizeof(float)));

            CUDA_CHECK(cudaMalloc(&d_sh_g,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_u,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_act,      (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_out,      (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_sh_gate_f32, (size_t)C * sizeof(float)));

            if (enable_wy) {
                CUDA_CHECK(cudaMalloc(&d_wy_W,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_U,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Q,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_K,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Mqk,   (size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_wy_Glast, (size_t)32 * n_ch_max * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_wy_halo,  (size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * sizeof(float)));
            }
        }

        CUDA_CHECK(cudaMalloc(&d_lm_part_v, (size_t)max_verify_T * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_part_i, (size_t)max_verify_T * 512 * sizeof(int)));
        if (enable_sampling) {
            using namespace q4_sample;
            int sample_chunk = std::min(max_verify_T, 16); // <= 15.9 MiB even when max_verify_T=128!
            CUDA_CHECK(cudaMalloc(&d_sample_logits, (size_t)sample_chunk * VOCAB_SIZE * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_v,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_i,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_topk_v,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_i,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_topk_v_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_topk_i_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int),   cudaHostAllocDefault));
        }

        // Prefill cuBLAS workspace: W [12288, 2048] = 48 MiB + A_f16 [C, 4096] = 8-16 MiB (for 114-TFLOPS FP16-TC!)
        CUDA_CHECK(cudaMalloc(&d_pf_W_bf16, (size_t)12288 * 2048 * sizeof(__nv_bfloat16)));
        if (enable_wy) CUDA_CHECK(cudaMalloc(&d_pf_A_f16, (size_t)C * 4096 * sizeof(half)));

        if (has_dflash) {
            CUDA_CHECK(cudaMalloc(&d_df_taps,     (size_t)C * 10240 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_h,    (size_t)C * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_kv,   (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_x,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_xn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_c1,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_coeffs,   8 * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_qkv,      8 * 2560 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_attn,     8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_o,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_gu,       8 * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_dn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_hproj,    8 * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_10240, 64 * 320 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_2048,  64 * 64 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_6144,  8 * 192 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_part_v,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_i,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_v,  7 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_i,  7 * 16 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_anchor,   sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_block,    8 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_q_rot,    2 * 64 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_k_draft,  8 * 2 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_part_m,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_l,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_verify_len, sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_df_verify_len_pin, sizeof(int), cudaHostAllocDefault));
        }
        // The split front half needs the tree spec and commit path too: device 0 copies both over
        // the bridge before calling it, so they must exist even though no drafter is loaded.
        if (has_dflash || first_half) {
            CUDA_CHECK(cudaMalloc(&d_tree_spec, sizeof(TreeSpecIQ)));
            CUDA_CHECK(cudaHostAlloc(&h_tree_pin, sizeof(TreeSpecIQ), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_df_block_pin, 8 * sizeof(int64_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d_tree_temp, sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_suf_hint, sizeof(SuffixHintIQ)));
            CUDA_CHECK(cudaMalloc(&d_commit_path, 8 * sizeof(int8_t)));
            k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
            float t0_v = use_tree ? tree_temp : 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(d_tree_temp, &t0_v, sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
            int8_t lin_p[8] = {0,1,2,3,4,5,6,7};
            CUDA_CHECK(cudaMemcpyAsync(d_commit_path, lin_p, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
        }
    }

    struct PoolGuard {
        HybridCpuMoEPool& pool;
        bool en;
        PoolGuard(HybridCpuMoEPool& p, bool enable) : pool(p), en(enable) {
            if (en) pool.set_active(true);
        }
        ~PoolGuard() {
            if (en) pool.set_active(false);
        }
    };

    // Wave 10.5: Zero-Thrash, Async-Overlapped Adaptive Dynamic VRAM Expert Cache Swapper!
    void maybe_adapt_vram_cache(int max_swaps, float decay, bool from_prefill, bool async_copy = false) {
        if (!hybrid_offload || vram_experts <= 0) return;
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        const int total_e = NUM_LAYERS * NUM_EXPERTS;
        const int32_t* hits = nullptr;
        cudaStream_t cstream = async_copy ? stream_copy : stream;
        if (from_prefill) {
            hits = h_pf_prompt_hits;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_step_exp_hits, d_step_exp_hits, total_e * sizeof(int32_t), cudaMemcpyDeviceToHost, cstream));
            CUDA_CHECK(cudaMemsetAsync(d_step_exp_hits, 0, total_e * sizeof(int32_t), cstream));
            CUDA_CHECK(cudaStreamSynchronize(cstream));
            hits = h_step_exp_hits;
        }

        // Update EMA scores & collect genuinely hot cold-candidates (prevent 1-hit PCIe thrashing!)
        float h_scale = 1.0f;
        int64_t tot_lookups = 0, vram_hits = 0;
        if (from_prefill) {
            int32_t max_h = 1;
            for (int idx = 0; idx < total_e; ++idx) if (hits[idx] > max_h) max_h = hits[idx];
            h_scale = 4.0f / (float)max_h;
        }
        const float min_admit_sc = from_prefill ? 0.50f : 0.0f;
        std::vector<std::pair<float, int>> cold_cands;
        cold_cands.reserve(256);
        for (int idx = 0; idx < total_e; ++idx) {
            int32_t h = hits[idx];
            if (!from_prefill && h > 0) {
                tot_lookups += h;
                if (exp_vram_slot[idx] >= 0) vram_hits += h;
            }
            float sc = exp_ema[idx] * decay + (float)h * h_scale;
            exp_ema[idx] = sc;
            if (exp_vram_slot[idx] < 0 && h > 0 && sc >= min_admit_sc) {
                cold_cands.push_back({sc, idx});
            }
        }
        if (cold_cands.empty()) return;
        int top_c = std::min((int)cold_cands.size(), max_swaps * 2);
        std::partial_sort(cold_cands.begin(), cold_cands.begin() + top_c, cold_cands.end(),
            [](const auto& a, const auto& b){ return a.first > b.first; });

        // Fast O(N) top-K coldest victims per precomputed size bucket (no unordered_map, no full sort!)
        std::vector<std::vector<std::pair<float, int>>> b_victims(cap_buckets.size());
        std::vector<size_t> b_cur(cap_buckets.size(), 0);
        for (size_t bi = 0; bi < cap_buckets.size(); ++bi) {
            const auto& slots = cap_buckets[bi].slots;
            auto& v = b_victims[bi];
            v.reserve(slots.size());
            for (int s : slots) v.push_back({exp_ema[slot_owner[s]], s});
            int k_need = std::min((int)v.size(), max_swaps);
            if (k_need > 0 && k_need < (int)v.size()) {
                std::nth_element(v.begin(), v.begin() + k_need, v.end(),
                    [](const auto& a, const auto& b){ return a.first < b.first; });
                v.resize(k_need);
            }
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        }

        bool layer_dirty[NUM_LAYERS]{};
        int swaps = 0;
        const float min_margin = from_prefill ? 0.25f : 0.45f;
        for (int ci = 0; ci < top_c && swaps < max_swaps; ++ci) {
            int c_idx = cold_cands[ci].second;
            float c_sc = cold_cands[ci].first;
            size_t need_bsz = align256(exp_blob_size[c_idx]);
            size_t bi = 0;
            for (; bi < cap_buckets.size(); ++bi) if (cap_buckets[bi].cap == need_bsz) break;
            if (bi >= cap_buckets.size()) continue;
            size_t& vi = b_cur[bi];
            if (vi >= b_victims[bi].size()) continue;
            int s = b_victims[bi][vi].second;
            int h_idx = slot_owner[s];
            if (c_sc < exp_ema[h_idx] + min_margin) continue;
            vi++;

            size_t bsz = exp_blob_size[c_idx];
            uint8_t* vptr = d_exp_vram + slot_byte_off[s];
            CUDA_CHECK(cudaMemcpyAsync(vptr, h_exp_host_ptrs[c_idx], bsz, cudaMemcpyHostToDevice, cstream));

            int hl = h_idx / NUM_EXPERTS, he = h_idx % NUM_EXPERTS;
            int cl = c_idx / NUM_EXPERTS, ce = c_idx % NUM_EXPERTS;
            exp_vram_slot[h_idx] = -1;
            h_exp_in_vram[h_idx] = 0;
            h_ptrs_mirror[hl][he] = d_exp_uva_dev + (size_t)(h_exp_host_ptrs[h_idx] - h_exp_all);
            layer_dirty[hl] = true;

            exp_vram_slot[c_idx] = s;
            slot_owner[s] = c_idx;
            h_exp_in_vram[c_idx] = 1;
            h_ptrs_mirror[cl][ce] = vptr;
            layer_dirty[cl] = true;
            swaps++;
        }

        if (swaps > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_exp_in_vram, h_exp_in_vram, total_e * sizeof(uint8_t), cudaMemcpyHostToDevice, cstream));
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layer_dirty[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(layers[l].d_exp_ptrs, h_ptrs_mirror[l], NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, cstream));
                }
            }
            if (async_copy) {
                CUDA_CHECK(cudaEventRecord(ev_adapt_dma, cstream));
                adapt_dma_pending = true;
            }
        }
        static const bool log_cache = (std::getenv("QWEN4_LOG_CACHE") != nullptr);
        if (log_cache) {
            if (from_prefill) fprintf(stderr, "[AdaptCache prefill] swaps=%d\n", swaps);
            else if (tot_lookups > 0) fprintf(stderr, "[AdaptCache decode] hit=%.1f%% (%lld/%lld) swaps=%d\n",
                100.0 * (double)vram_hits / (double)tot_lookups, (long long)vram_hits, (long long)tot_lookups, swaps);
        }
    }

    void reset_state() {
        if (front) {
            CUDA_CHECK(cudaSetDevice(1));
            front->reset_state();
            CUDA_CHECK(cudaSetDevice(0));
        }
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        cur_pos = 0;
        df_ctx_len = 0;
        prefix_cache.invalidate_all();  // PR #8/#6: cold reset drops all checkpoints
        if (front) front->prefix_cache.invalidate_all();
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        h_ple_prev_cpu[0] = h_ple_prev_cpu[1] = PLE_EOS_ID;
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = begin_layer() / 4 * 3; i < end_layer() / 4 * 3; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
        }
        for (int q = begin_layer() / 4; q < end_layer() / 4; ++q) {
            CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
        int z = 0;
        int64_t one = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (has_dflash) {
            CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            if (d_tree_spec) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
            if (d_suf_hint)  CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8 verify, or B<=256 prefill!)
    // ========================================================================
    // Stage PLE rows for the upcoming batch (direct mode only). Resolves rows on the CPU
    // (exact mirror of the RAM-mode GPU hash; h_ple_prev_cpu tracks d_ple_prev) and reads
    // them from the table via O_DIRECT into the pinned staging buffer the kernel reads.
    void ple_stage_batch(const int64_t* ids, int B, const TreeSpecIQ* hts) {
        if (!ple_direct_mode) return;
        if ((size_t)B * 16 > ple_stage_rows) {
            fprintf(stderr, "ERROR: PLE staging batch %d exceeds capacity %zu rows\n", B, ple_stage_rows);
            std::exit(1);
        }
        // An unrecorded CUDA event is already complete, including on the first fill.
        CUDA_CHECK(cudaEventSynchronize(ple_stage_ev));
        ple_resolve_rows(ids, B, h_ple_prev_cpu, hts, h_ple_mult.data(), h_ple_offs.data(),
                         h_ple_vsz.data(), ple_row_scratch.data());
        std::string err;
        if (!ple_direct.read_rows(ple_row_scratch.data(), (size_t)B * 16, h_ple_stage, err)) {
            fprintf(stderr, "ERROR: PLE direct staging failed: %s\n", err.c_str());
            std::exit(1);
        }
    }
    void ple_stage_done() {
        if (ple_direct_mode) CUDA_CHECK(cudaEventRecord(ple_stage_ev, stream));
    }
    static void CUDART_CB ple_row_check_delay(void*) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    // --ple-row-check: run the unified PLE lookup kernel for a fixed token batch through
    // this process's I/O path and compare every bf16 output against the CPU dequant of
    // the same rows (RAM: table buffer | direct: O_DIRECT staged rows). Exits nonzero on
    // any mismatch. GPU hash+decode (RAM) and O_DIRECT staging+decode (direct) validated.
    bool ple_row_check_gpu() {
        const int B = 8;
        const std::vector<int64_t> toks = {1, 42, 999, 248044, 123456, 7, 248043, 8};
        const int64_t prev2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        printf("PLE row check: fmt=%s row_bytes=%u mode=%s\n",
               ple_fmt_name(ple_fmt), ple_row_bytes, ple_direct_mode ? "direct" : "ram");

        // CPU expectation: resolve rows, fetch row bytes via the active I/O path, dequant, to bf16 RN
        std::vector<int64_t> rows((size_t)B * PLE_NUM_HEADS);
        ple_resolve_rows(toks.data(), B, prev2, nullptr, h_ple_mult.data(), h_ple_offs.data(),
                         h_ple_vsz.data(), rows.data());
        std::vector<uint16_t> expect((size_t)B * PLE_IN_DIM);
        // decode + convert per row (shared by both modes)
        auto decode_all = [&](const uint8_t* staged) {
            std::vector<float> f(PLE_HEAD_DIM);
            for (size_t i = 0; i < rows.size(); ++i) {
                ple_dequant_row_cpu(ple_fmt, staged + i * ple_row_bytes, f.data());
                for (int d = 0; d < PLE_HEAD_DIM; ++d)
                    expect[i * PLE_HEAD_DIM + d] = ple_f32_to_bf16_rn(f[d]);
            }
        };
        if (ple_direct_mode) {
            std::vector<uint8_t> staged((size_t)rows.size() * ple_row_bytes);
            std::string err;
            if (!ple_direct.read_rows(rows.data(), rows.size(), staged.data(), err)) {
                fprintf(stderr, "PLE row check: direct read failed: %s\n", err.c_str());
                return false;
            }
            decode_all(staged.data());
        } else {
            const uint8_t* ple_host = h_ple_uva;
#ifdef _WIN32
            if (!ple_host) ple_host = win_ple_mmap.host_ptr();
#endif
            std::vector<uint8_t> staged((size_t)rows.size() * ple_row_bytes);
            for (size_t i = 0; i < rows.size(); ++i)
                memcpy(staged.data() + i * ple_row_bytes, ple_host + (size_t)rows[i] * ple_row_bytes, ple_row_bytes);
            decode_all(staged.data());
        }

        // GPU run through the exact forward-pass launch shape
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, toks.data(), B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, prev2, sizeof(prev2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (ple_direct_mode) {
            ple_stage_batch(toks.data(), B, nullptr);
            // Give the next CPU fill time to overtake this lookup if the fence is wrong.
            CUDA_CHECK(cudaLaunchHostFunc(stream, ple_row_check_delay, nullptr));
            k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                (const uint8_t*)d_ple_stage, ple_fmt, ple_row_bytes,
                nullptr, nullptr, nullptr, nullptr, nullptr, d_ple_emb);
            ple_stage_done();
            auto next_toks = toks;
            for (auto& tok : next_toks) ++tok;
            ple_stage_batch(next_toks.data(), B, nullptr);
        } else {
            k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(d_ple_tbl), ple_fmt, ple_row_bytes,
                d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_prev, d_tok_ids, d_ple_emb, nullptr);
        }
        std::vector<uint16_t> got((size_t)B * PLE_IN_DIM);
        CUDA_CHECK(cudaMemcpy(got.data(), d_ple_emb, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        size_t bad = 0, first = SIZE_MAX;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != expect[i]) { ++bad; if (first == SIZE_MAX) first = i; }
        }
        if (bad == 0) {
            printf("PLE row check: PASS (%zu bf16 outputs, %s, GPU vs CPU bit-identical)\n",
                   got.size(), ple_direct_mode ? "direct staged" : "RAM zero-copy");
            return true;
        }
        size_t b = first / PLE_IN_DIM, s = (first % PLE_IN_DIM) / PLE_HEAD_DIM, d = first % PLE_HEAD_DIM;
        fprintf(stderr, "PLE row check: FAIL %zu/%zu mismatches (first b=%zu head=%zu d=%zu got=0x%04x want=0x%04x row=%lld)\n",
                bad, got.size(), b, s, d, got[first], expect[first], (long long)rows[b * PLE_NUM_HEADS + s]);
        return false;
    }

    void forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head, bool use_tree_spec = false,
                             std::future<void>* ple_fill = nullptr, bool skip_front_link = false) {
        // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
        // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
        bool exact_path    = (is_verify || B <= 64);
        bool need_dense_q8 = exact_path;
        const TreeSpecIQ* ts = (use_tree_spec && is_verify && B <= 8) ? d_tree_spec : nullptr;

        if (front && !skip_front_link) {
            forward_front(B, is_verify, use_sparse, pos_ptr, pos_imm, use_tree_spec, ple_fill);
        } else if (!skip_front_link) {
            k_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
            // Initial grouped RMSNorm for Layer 0 attn HC
            k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
        }
        // skip_front_link: d_hyper/d_normed already hold the front half's output from the bridge.
        int gdn_idx = begin_layer()/4*3, qsa_idx = begin_layer()/4, tap_idx = 0;

        // Wave 7: 8-way multi-block split-K HC down_inj (17*8=136 blocks = 100% SM saturation!)
        auto run_hc_down_inj = [&](const GMat& W) {
            if (exact_path && W.is_s8tc && (W.K & 255) == 0 && d_hc_part4 != nullptr) {
                int n_tiles = (W.N + 15) >> 4;
                #define CALL_HC_SK8_1(GT) k_s8tc_packed_16r_sk8x4_part<GT, 1><<<dim3(n_tiles, 8, (B + 7) / 8),   128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_2(GT) k_s8tc_packed_16r_sk8x4_part<GT, 2><<<dim3(n_tiles, 8, (B + 15) / 16), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_4(GT) k_s8tc_packed_16r_sk8x4_part<GT, 4><<<dim3(n_tiles, 8, (B + 31) / 32), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_2); }
                else              { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_4); }
                #undef CALL_HC_SK8_1
                #undef CALL_HC_SK8_2
                #undef CALL_HC_SK8_4
                k_hc_down_silu_q8_inj_sk8<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
            } else {
                matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
                int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 264 : W.N;
                k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
            }
        };

        // Wave 7: Fused 80x HC Up + Mix + Q8_1 (eliminates 80 launches + 20 MB/step d_hc_up!)
        auto run_hc_up_mix = [&](const GMat& W_up, block_q8_1* q8_out) {
            if (exact_path && W_up.is_s8tc && W_up.N == HC_DIM && W_up.K == HC_LOW_RANK) {
                #define CALL_HC_UM_1(GT) k_hc_up_mix_q8_fused<GT, 1><<<dim3(64, (B + 7) / 8),   256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_2(GT) k_hc_up_mix_q8_fused<GT, 2><<<dim3(64, (B + 15) / 16), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_4(GT) k_hc_up_mix_q8_fused<GT, 4><<<dim3(64, (B + 31) / 32), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_2); }
                else              { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_4); }
                #undef CALL_HC_UM_1
                #undef CALL_HC_UM_2
                #undef CALL_HC_UM_4
            } else {
                matmul_iq(W_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
                if (B <= 32) k_hc_mix_finalize_q8<<<dim3(B, 4), 64, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
                else         k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
            }
        };

        for (int l = begin_layer(); l < end_layer(); ++l) {
            const auto& lw = layers[l];

            // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
            if (l == 1) {
                if (ple_direct_mode) {
                    if (ple_fill && ple_fill->valid()) {  // single-chunk direct staging overlapped with layer 0
                        const double wait_start = ple_debug ? now_sec() : 0;
                        ple_fill->get();
                        if (ple_debug) ple_prefetch_wait_ms += (now_sec() - wait_start) * 1000;
                    }
                    k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                        (const uint8_t*)d_ple_stage, ple_fmt, ple_row_bytes,
                        nullptr, nullptr, nullptr, nullptr, nullptr, d_ple_emb);
                } else {
                    k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_ple_tbl), ple_fmt, ple_row_bytes,
                        d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_prev, d_tok_ids, d_ple_emb, ts);
                }
                matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, B, false, false, exact_path);
                matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, B, false, false, exact_path);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                __nv_bfloat16* ple_gvn_buf = (is_verify || d_ple_gvn_pf == nullptr) ? d_ple_gvn : d_ple_gvn_pf;
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, ple_gvn_buf);
                k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, ple_gvn_buf, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B, ts, nullptr);
                if (!is_verify) {
                    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B, nullptr);
                }
                // Re-norm hyper after PLE residual add before Layer 1 attn HC!
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
            }

            // Attention Hyper-Connection Input Mix
            run_hc_down_inj(lw.ahc_down_inj);
            run_hc_up_mix(lw.ahc_up, need_dense_q8 ? d_q8_2048 : nullptr);

            // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}!
            if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, d_df_taps, tap_idx);
                tap_idx++;
            }

            // Attention / GDN Sub-Block
            bool used_sk2_out = false;
            auto launch_out_sk2 = [&](const GMat& W_out) -> bool {
                if (exact_path && W_out.is_s8tc && W_out.N == HIDDEN_SIZE && W_out.K == 4096 && d_sk2_part != nullptr) {
                    int n_tiles = (W_out.N + 15) >> 4; // 128 * 2 = 256 blocks = 3.12 waves on 82 SMs!
                    #define CALL_OUT_SK2_1(GT) k_s8tc_packed_16r_sk2x4_part<GT, 1><<<dim3(n_tiles, 2, (B + 7) / 8),   128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_2(GT) k_s8tc_packed_16r_sk2x4_part<GT, 2><<<dim3(n_tiles, 2, (B + 15) / 16), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_4(GT) k_s8tc_packed_16r_sk2x4_part<GT, 4><<<dim3(n_tiles, 2, (B + 31) / 32), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_1); }
                    else if (B <= 16) { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_2); }
                    else              { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_4); }
                    #undef CALL_OUT_SK2_1
                    #undef CALL_OUT_SK2_2
                    #undef CALL_OUT_SK2_4
                    return true;
                }
                return false;
            };
            if (l % 4 != 3) {
                int gi = gdn_idx++;
                // Wave 7/8: Direct save buffer + 2-stream concurrent overlap of gdn_ba on stream_aux!
                __nv_bfloat16* qkvz_buf = is_verify ? d_gdn_qkvz_save[gi] : d_gdn_qkvz;
                float*         ba_buf   = is_verify ? d_gdn_ba_save[gi]   : d_gdn_ba_f32;
                bool par_ba = (exact_path && B <= 16);
                if (par_ba) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, exact_path, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                }
                matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, qkvz_buf, B, false, false, exact_path);
                if (!par_ba) {
                    matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, exact_path);
                }
                if (!is_verify && B >= 64 && d_wy_W != nullptr) {
                    // Wave 4.5: Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (53ms -> ~15ms!)
                    int n_ch  = (B + 63) / 64;
                    int C_pad = n_ch * 64;
                    k_pf_gdn_conv1d_save_halo_iq<<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                        qkvz_buf, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
                    k_pf_gdn_conv1d_silu_par_iq<<<dim3(64, n_ch), 128, 0, stream>>>(
                        qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
                } else {
                    k_gdn_conv1d_silu_fast_iq<<<128, 64, 0, stream>>>(
                        qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                        is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B, ts);
                    if (par_ba) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                    }
                    // Unified 8-token chunked exact GDN recurrence (TREE_MODE=true for Wave 24D Lattice-DDTree!)
                    if (ts != nullptr) {
                        k_gdn_recurrence_iq<true><<<dim3(32, 16), 128, 0, stream>>>(
                            qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], nullptr, nullptr, d_gdn_core, B, ts);
                    } else {
                        k_gdn_recurrence_iq<false><<<dim3(32, 16), 128, 0, stream>>>(
                            qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                            d_gdn_core, B, nullptr);
                    }
                }
                k_gdn_norm_gate_q8<<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
                used_sk2_out = launch_out_sk2(lw.gdn_out);
                if (!used_sk2_out) {
                    matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
                }
            } else {
                int qi = qsa_idx++;
                bool par_qsa = (exact_path && B <= 16);
                if (par_qsa) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw,  B, false, false, exact_path, stream_aux);
                    matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw,  B, false, false, exact_path, stream_aux);
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                    matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw,  B, false, false, exact_path);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                } else {
                    matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw, B, false, false, exact_path);
                    matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                    matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path);
                }

                k_qsa_qkv_rope_store_kv_iq<<<dim3(B, 25), 256, 0, stream>>>(
                    d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                    lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                    d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                    d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_idx_k_grp[qi], d_idx_k_sc[qi],
                    is_verify ? d_idx_raw_save[qi] : nullptr,
                    pos_ptr, pos_imm, kv_mode, ts,
                    ts ? d_idx_spec_k_s8 : nullptr, ts ? d_idx_spec_k_sc : nullptr);
                if (!is_verify) {
                    k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(
                        d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
                }

                // Native QSA Top-512 Groups Sparse Selection when use_sparse (else exact dense!)
                const int* topk_arg = nullptr;
                if (use_sparse) {
                    if (B == 1) {
                        k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, 1, nullptr);
                        k_qsa_topk_512grp_iq<<<1, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, nullptr);
                    } else if (B <= 8) {
                        k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, B, ts);
                        if (ts != nullptr) {
                            k_qsa_idx_score_spec_tail_iq<<<dim3(B, 2), 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, d_idx_spec_k_s8, d_idx_spec_k_sc,
                                d_qsa_scores, pos_ptr, pos_imm, max_groups, ts);
                        }
                        k_qsa_topk_512grp_iq<<<B, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, ts);
                    } else {
                        // Wave 4.5: Batched 64-query concurrent QSA indexer (27ms -> ~3ms at B=1024!)
                        for (int q0 = 0; q0 < B; q0 += idx_batch) {
                            int qb = std::min(idx_batch, B - q0);
                            int n_q8 = (qb + 7) / 8;
                            int n_sp = (n_q8 >= 4) ? 64 : 128;
                            k_qsa_idx_score_s8tc_batched<<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores,
                                pos_ptr, pos_imm + q0, max_groups, qb);
                            k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                                d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups, nullptr);
                        }
                    }
                    topk_arg = d_qsa_topk;
                }

                // Wave 5/24D: Universal GQA-8 FP16-TC QSA Attention (0-overhead 1-CTA-per-query Tree-QSA!)
                int n_splits = (is_verify || B == 1) ? 16 : 1;
                if (kv_mode == 0) {
                    k_qsa_gqa8_f16tc_iq<0><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts);
                } else if (kv_mode == 1 && qsa_packed_i8_prefill && !exact_path && pos_ptr == nullptr) {
                    k_qsa_gqa8_f16tc_iq<1, true><<<dim3(B, 2, 1), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, nullptr, pos_imm, 1);
                } else if (kv_mode == 1) {
                    k_qsa_gqa8_f16tc_iq<1><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts);
                } else {
                    k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts);
                }
                k_qsa_splitkv_stage2_gate_q8<<<dim3(B, 16), 256, 0, stream>>>(
                    d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits);
                used_sk2_out = launch_out_sk2(lw.attn_o);
                if (!used_sk2_out) {
                    matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
                }
            }

            // Attn HC Combine (fused Split-K=2 sum!) + Next FFN HC Norm + Inline Q8_1
            k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr,
                used_sk2_out ? d_sk2_part : nullptr, used_sk2_out ? B : 0);

            // FFN Hyper-Connection Input Mix (always emit d_q8_2048 for MoE_GU!)
            run_hc_down_inj(lw.mhc_down_inj);
            run_hc_up_mix(lw.mhc_up, d_q8_2048);

            // Wave 7: Overlap Shared Expert on stream_aux concurrently behind Router + topk8 + group + MoE!
            bool par_shared = (exact_path && (B <= 8 || lw.moe_sh_d.is_s8tc));
            cudaStream_t sh_st = par_shared ? stream_aux : stream;
            if (par_shared) {
                CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            }
            k_sh_gate_dot_f32<<<B, 256, 0, sh_st>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
            if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
                && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
                int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4); // 64 blocks = 78% SM in 1 launch!
                auto launch_sh_dual = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gy = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(dual_g, gy), 128, 0, sh_st>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                    DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                    #undef CALL_SH_DUAL
                };
                if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
                else              launch_sh_dual(std::integral_constant<int, 4>{});
            } else {
                matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path, sh_st);
                matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path, sh_st);
            }
            k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, sh_st>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
            matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path, sh_st);
            if (par_shared) {
                CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
            }

            // MoE Router (F32) -> Wave 8/9 Fused Top-8 Softmax + Group Sort (or Hybrid GPU+CPU Doorbell on <=12GB!)
            matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
            bool use_stile_gu = gtype_supports_moe_stile(lw.gu_type);
            bool use_stile_dn = gtype_supports_moe_stile(lw.dn_type);
            bool use_hyb_gu   = use_stile_gu || gtype_supports_moe_s8tc(lw.gu_type);
            bool use_hyb_dn   = use_stile_dn || gtype_supports_moe_s8tc(lw.dn_type);
            bool use_hybrid_dec = (hybrid_offload && exact_path && B <= 8 && d_exp_hist == nullptr && use_hyb_gu && use_hyb_dn);
            bool use_fused_rg   = (exact_path && B <= 8 && d_exp_hist == nullptr && (use_stile_gu || use_stile_dn));
            if (use_hybrid_dec) {
                size_t bsz_a = align256(lw.blob_bytes);
                k_router_topk8_group_hybrid_iq<<<1, 256, 0, stream>>>(
                    d_router_logits, B, l, d_exp_in_vram + l * NUM_EXPERTS, d_q8_2048,
                    d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                    d_step_exp_hits + l * NUM_EXPERTS, d_doorbell_seq, d_doorbell_exp_seq, d_doorbell,
                    lw.d_exp_ptrs, d_dec_exp_ptrs, d_gpu_cold_ids, d_pf_stage[0], bsz_a, PF_STAGE_CAP, uva_cold_min, gpu_cold_pct);
                // Wave 12.5: 16 persistent blocks on stream_copy (saturates 25 GB/s PCIe with ZERO SM starvation of HOT MoE!)
                CUDA_CHECK(cudaEventRecord(ev_stage_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_stage_fork, 0));
                k_stage_uva_cold_iq<<<16, 256, 0, stream_copy>>>(
                    lw.d_exp_ptrs, d_gpu_cold_ids, d_doorbell_exp_seq, d_pf_stage[0], lw.blob_bytes, bsz_a);
                CUDA_CHECK(cudaEventRecord(ev_stage_join, stream_copy));
            } else if (use_fused_rg) {
                k_router_topk8_group_b8_iq<<<1, 256, 0, stream>>>(
                    d_router_logits, B, d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot);
            } else {
                k_router_topk8_1bar_iq<<<(B + 7) / 8, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w, B);
                if (d_exp_hist != nullptr && !is_verify) {
                    launch_acc_exp_hist(l, B);
                }
            }

            // MoE Routed Experts (Unified Hot-VRAM / Wave 9 Hybrid CPU+DMA!)
            if (exact_path && B == 1 && !use_stile_gu && !use_stile_dn && !use_hybrid_dec) {
                #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
                #undef CALL_MOE_GU_T1
                #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
                #undef CALL_MOE_DN_T1
            } else {
                bool use_wl = (!exact_path);
                if (!use_fused_rg && !use_hybrid_dec) {
                    k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(
                        d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        use_wl ? d_tile_exp : nullptr, use_wl ? d_tile_start : nullptr,
                        use_wl ? d_tile_cnt : nullptr, use_wl ? d_n_tiles : nullptr);
                }
                int max_exp_grid = (B == 1) ? 8 : ((B <= 8) ? 64 : ((B <= 16) ? 128 : 256));
                int gu_grid = (B == 1) ? std::max(128, num_sms * 2) : (num_sms * 4);
                int dn_grid = (B == 1) ? std::max(256, num_sms * 6) : (num_sms * 8);
                if (exact_path) {
                    // 1. Run HOT VRAM experts IMMEDIATELY on `stream` (100% pure HBM, overlapped with cold PCIe staging + CPU!)
                    const uint8_t* const* hot_ptrs = lw.d_exp_ptrs;
                    if (use_stile_gu) {
                        #define CALL_MOE_GU_ST(GT) k_moe_gu_silu_s8tc_stile<GT><<<gu_grid, 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                        DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_ST);
                        #undef CALL_MOE_GU_ST
                    } else {
                        #define CALL_MOE_GU_PF8(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF8);
                        #undef CALL_MOE_GU_PF8
                    }
                    if (use_stile_dn) {
                        #define CALL_MOE_DN_ST(GT) k_moe_down_s8tc_stile<GT><<<dn_grid, 128, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                        DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_ST);
                        #undef CALL_MOE_DN_ST
                    } else {
                        #define CALL_MOE_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(max_exp_grid, 256), 128, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                        #undef CALL_MOE_DN_GRP
                    }
                    if (use_hybrid_dec) {
                        // 2. Join overlapped PCIe staging on stream_copy -> compute STAGED cold experts from pure HBM!
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_join, 0));
                        const int* d_n_gc = reinterpret_cast<const int*>(d_doorbell_exp_seq + 2);
                        int stg_gu_grid = num_sms * 2;
                        int stg_dn_grid = num_sms * 4;
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_ST2(GT) k_moe_gu_silu_s8tc_stile<GT><<<stg_gu_grid, 256, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_ST2);
                            #undef CALL_MOE_GU_ST2
                        } else {
                            #define CALL_MOE_GU_PF2(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(PF_STAGE_CAP, 16), 256, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF2);
                            #undef CALL_MOE_GU_PF2
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_ST2(GT) k_moe_down_s8tc_stile<GT><<<stg_dn_grid, 128, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_ST2);
                            #undef CALL_MOE_DN_ST2
                        } else {
                            #define CALL_MOE_DN_GRP2(GT) k_moe_down_grouped<GT><<<dim3(PF_STAGE_CAP, 256), 128, 0, stream>>>(d_dec_exp_ptrs, d_gpu_cold_ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP2);
                            #undef CALL_MOE_DN_GRP2
                        }
                        // 3. Wait for NUMA-interleaved CPU AVX2 cold experts and scatter cold rows into d_moe_part8!
                        k_hybrid_wait_cpu_iq<<<1, 32, 0, stream>>>(d_doorbell, d_doorbell_exp_seq);
                        k_hybrid_scatter_cold_iq<<<64, 256, 0, stream>>>(d_doorbell, d_doorbell_exp_seq, d_moe_part8);
                    }
                } else if (hybrid_offload && use_hyb_gu && use_hyb_dn) {
                    // Wave 9 Prefill (B > 64 on <=12GB GPUs): Overlap HOT-VRAM MoE with Double-Buffered 25 GB/s DMA Staging!
                    CUDA_CHECK(cudaMemcpyAsync(h_pf_exp_off, d_exp_off, 257 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    // Build HOT work-tiles (into dedicated h_pf_hot_buf!) & active COLD expert list
                    int n_hot_tiles = 0;
                    int* hot_exp   = h_pf_hot_buf;
                    int* hot_start = hot_exp + PF_TILE_CAP;
                    int* hot_cnt   = hot_start + PF_TILE_CAP;
                    int cold_list[NUM_EXPERTS];
                    int n_cold_act = 0;
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        int st = h_pf_exp_off[e];
                        int cnt = h_pf_exp_off[e + 1] - st;
                        if (cnt <= 0) continue;
                        h_pf_prompt_hits[l * NUM_EXPERTS + e] += cnt;
                        if (exp_vram_slot[l * NUM_EXPERTS + e] >= 0) {
                            for (int off = 0; off < cnt; off += 64) {
                                hot_exp[n_hot_tiles]   = e;
                                hot_start[n_hot_tiles] = st + off;
                                hot_cnt[n_hot_tiles]   = std::min(64, cnt - off);
                                n_hot_tiles++;
                            }
                        } else {
                            cold_list[n_cold_act++] = e;
                        }
                    }

                    const size_t bsz = lw.blob_bytes;
                    const size_t bsz_a = align256(bsz);
                    auto stage_cold_batch = [&](int b_idx, int c0, int c1) -> int {
                        const int buf = b_idx & 1;
                        if (b_idx >= 2) {
                            // Ensure host staging arrays for `buf` are done transferring and GPU compute is done!
                            CUDA_CHECK(cudaEventSynchronize(ev_dma[buf]));
                            CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_comp[buf], 0));
                        }
                        int n_btiles = 0;
                        int* te = h_pf_tile_buf[buf];
                        int* ts = te + PF_TILE_CAP;
                        int* tc = ts + PF_TILE_CAP;
                        int slot = 0;
                        for (int ci = c0; ci < c1; ) {
                            int e_start = cold_list[ci];
                            int run = 1;
                            while (ci + run < c1 && cold_list[ci + run] == e_start + run) run++;
                            size_t copy_bytes = (size_t)(run - 1) * bsz_a + bsz;
                            CUDA_CHECK(cudaMemcpyAsync(
                                d_pf_stage[buf] + (size_t)slot * bsz_a,
                                h_exp_host_ptrs[l * NUM_EXPERTS + e_start],
                                copy_bytes, cudaMemcpyHostToDevice, stream_copy));
                            for (int r = 0; r < run; ++r) {
                                int e = e_start + r;
                                h_pf_stage_ptrs[buf][e] = d_pf_stage[buf] + (size_t)(slot + r) * bsz_a;
                                int st = h_pf_exp_off[e];
                                int cnt = h_pf_exp_off[e + 1] - st;
                                for (int off = 0; off < cnt; off += 64) {
                                    te[n_btiles] = e;
                                    ts[n_btiles] = st + off;
                                    tc[n_btiles] = std::min(64, cnt - off);
                                    n_btiles++;
                                }
                            }
                            slot += run;
                            ci += run;
                        }
                        te[3 * PF_TILE_CAP] = n_btiles;
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_stage_ptrs[buf], h_pf_stage_ptrs[buf], NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_exp[buf],   te, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_start[buf], ts, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_cnt[buf],   tc, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_n_tiles[buf],    &te[3 * PF_TILE_CAP], sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaEventRecord(ev_dma[buf], stream_copy));
                        return n_btiles;
                    };

                    // Queue HOT metadata first: on the measured GPU, cold DMA delayed its upload.
                    if (n_hot_tiles > 0) {
                        hot_exp[3 * PF_TILE_CAP] = n_hot_tiles;
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_exp,   hot_exp,   n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_start, hot_start, n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_tile_cnt,   hot_cnt,   n_hot_tiles * sizeof(int), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_n_tiles,    &hot_exp[3 * PF_TILE_CAP], sizeof(int), cudaMemcpyHostToDevice, stream));
                    }
                    // 1. Stage the first cold batch on stream_copy for overlap with HOT compute.
                    int n_batches = (n_cold_act + PF_STAGE_CAP - 1) / PF_STAGE_CAP;
                    int next_ntiles = 0;
                    if (n_batches > 0) {
                        next_ntiles = stage_cold_batch(0, 0, std::min(PF_STAGE_CAP, n_cold_act));
                    }

                    // 2. Launch HOT VRAM MoE on stream while Batch 0 is staging.
                    if (n_hot_tiles > 0) {
                        int hot_grid = std::max(1, n_hot_tiles);
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_HOT(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(hot_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_HOT);
                            #undef CALL_MOE_GU_HOT
                        } else {
                            #define CALL_MOE_GU_HOTW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(hot_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_HOTW);
                            #undef CALL_MOE_GU_HOTW
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_HOT(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(hot_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_HOT);
                            #undef CALL_MOE_DN_HOT
                        } else {
                            #define CALL_MOE_DN_HOTW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(hot_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_HOTW);
                            #undef CALL_MOE_DN_HOTW
                        }
                    }

                    // 3. Double-buffered async DMA staging for remaining COLD experts!
                    for (int b = 0; b < n_batches; ++b) {
                        const int buf = b & 1;
                        const int cur_ntiles = next_ntiles;
                        // Kick off next batch DMA into the other buffer BEFORE launching compute!
                        if (b + 1 < n_batches) {
                            int c0 = (b + 1) * PF_STAGE_CAP;
                            int c1 = std::min(c0 + PF_STAGE_CAP, n_cold_act);
                            next_ntiles = stage_cold_batch(b + 1, c0, c1);
                        }
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_dma[buf], 0));
                        int cg = std::max(1, cur_ntiles);
                        if (use_stile_gu) {
                            #define CALL_MOE_GU_STG(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(cg, 16), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                            DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_STG);
                            #undef CALL_MOE_GU_STG
                        } else {
                            #define CALL_MOE_GU_STGW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(cg, 16), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_STGW);
                            #undef CALL_MOE_GU_STGW
                        }
                        if (use_stile_dn) {
                            #define CALL_MOE_DN_STG(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(cg, 64), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                            DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_STG);
                            #undef CALL_MOE_DN_STG
                        } else {
                            #define CALL_MOE_DN_STGW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(cg, 64), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_STGW);
                            #undef CALL_MOE_DN_STGW
                        }
                        CUDA_CHECK(cudaEventRecord(ev_comp[buf], stream));
                    }
                    // Ensure stream_copy is synchronized before next layer touches h_pf_tile_buf[0]
                    if (n_batches > 0) {
                        CUDA_CHECK(cudaStreamSynchronize(stream_copy));
                    }
                } else {
                    // Wave 4.6/6 Prefill (B > 64, 100% VRAM): Coalesced Super-Tile & 64-Token Work-Tile Direct-INT8-TC!
                    // The non-stile kernels handle one tile per block. Each expert can waste 63 rows.
                    constexpr auto max_tiles = [](int rows) { return (rows * TOP_K + 63 * NUM_EXPERTS) / 64; };
                    // 4096 tokens can route 129 rows to 252 experts and 65 rows to the other four.
                    static_assert(max_tiles(4096) >= 252 * 3 + 4 * 2 && max_tiles(8192) <= PF_TILE_CAP);
                    const int wl_grid = max_tiles(B);
                    if (use_stile_gu) {
                        #define CALL_MOE_GU_PFST(GT) k_moe_gu_silu_s8tc_pf_stile<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.up_off)
                        DISPATCH_MOE_STILE_TYPE(lw.gu_type, CALL_MOE_GU_PFST);
                        #undef CALL_MOE_GU_PFST
                    } else if (gtype_supports_moe_s8tc(lw.gu_type)) {
                        #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                        #undef CALL_MOE_GU_WL
                    } else {
                        #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                        #undef CALL_MOE_GU_PF
                    }
                    if (use_stile_dn) {
                        #define CALL_MOE_DN_PFST(GT) k_moe_down_s8tc_pf_stile<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off)
                        DISPATCH_MOE_STILE_TYPE(lw.dn_type, CALL_MOE_DN_PFST);
                        #undef CALL_MOE_DN_PFST
                    } else if (gtype_supports_moe_s8tc(lw.dn_type)) {
                        #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                        #undef CALL_MOE_DN_WL
                    } else {
                        #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                        #undef CALL_MOE_DN_PF
                    }
                }
            }

            if (par_shared) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
            }

            // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
            // Wave 5: 1-read MoE[8]+Shared pre-reducer for ALL B (100% bit-identical BF16, eliminates 4x moe_part8 reads!)
            const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
            const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
            float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
            if (B <= 32) k_moe_reduce8_shared_iq<<<dim3(B, 4), 64, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
            else         k_moe_reduce8_shared_iq<<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
            k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                cvec_v, cvec_s, next_nw, d_normed, (l + 1 < NUM_LAYERS && need_dense_q8) ? d_q8_8192 : nullptr);
        }

        // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
        if (run_lm_head) {
            int lm_B = is_verify ? B : 1;
            const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
            launch_output_hc_and_lmhead(norm_src, lm_B);
        }
    }

    // Defined right below in global scope (tiny 20-line kernel)
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B);
    void dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path);
    void launch_acc_exp_hist(int layer, int B);
    void enable_expert_profiler() {
        if (!d_exp_hist) {
            CUDA_CHECK(cudaMalloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            // Re-capture T=1 graphs with profiler enabled!
            capture_graphs();
        }
    }
    void dump_expert_profile(const std::string& path) {
        if (!d_exp_hist) return;
        std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u; // "Q4EP"
        fwrite(&magic, 4, 1, f);
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
        uint64_t tot = 0; for (auto c : h) tot += c;
        printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
    }
    void profile_step_latency() {
        PoolGuard _pg(cpu_pool, hybrid_offload);
        const std::vector<int64_t> ids(max_verify_T, 1);
        auto prepare_ple = [&](int width) {
            if (!width) return;
            h_ple_prev_cpu[0] = h_ple_prev_cpu[1] = ids.front();
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data(), (size_t)width * sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, h_ple_prev_cpu, sizeof(h_ple_prev_cpu),
                                       cudaMemcpyHostToDevice, stream));
            ple_stage_batch(ids.data(), width, nullptr);
        };
        auto ple_rows_hash = [&](int width) {
            const size_t count = (size_t)width * PLE_NUM_HEADS;
            std::vector<int64_t> ram_rows;
            const int64_t* rows = ple_row_scratch.data();
            if (!ple_direct_mode) {
                std::vector<int64_t> tokens(width);
                int64_t prev[2];
                CUDA_CHECK(cudaMemcpyAsync(tokens.data(), d_tok_ids, tokens.size() * sizeof(tokens[0]),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(prev, d_ple_prev, sizeof(prev), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                ram_rows.resize(count);
                ple_resolve_rows(tokens.data(), width, prev, nullptr, h_ple_mult.data(),
                                 h_ple_offs.data(), h_ple_vsz.data(), ram_rows.data());
                rows = ram_rows.data();
            }
            uint64_t hash = 14695981039346656037ULL;
            for (size_t i = 0; i < count; ++i) hash = (hash ^ (uint64_t)rows[i]) * 1099511628211ULL;
            return hash;
        };
        auto bench = [&](const char* name, auto fn, int iters, int ple_width = 0) {
            prepare_ple(ple_width);
            const uint64_t first = ple_width ? ple_rows_hash(ple_width) : 0;
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const uint64_t timed = ple_width ? ple_rows_hash(ple_width) : 0;
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            ple_stage_done();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
            printf("  [PROFILE] %-22s: %.3f ms GPU graph time\n", name, ms / iters);
            if (ple_width) {
                const uint64_t after = ple_rows_hash(ple_width);
                printf("  [PROFILE PLE] T=%d first=%016llx timed=%016llx after=%016llx\n", ple_width,
                       (unsigned long long)first, (unsigned long long)timed, (unsigned long long)after);
            }
        };
        int p0 = 64;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        bench("T=1 dense (graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); }, 30, 1);
        bench("T=8 verify (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_dense, stream)); }, 20, 8);
        if (graph_t16_dense) bench("T=16 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t16_dense, stream)); }, 15, 16);
        if (graph_t32_dense) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10, 32);
        if (graph_t64_dense) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10, 64);
        if (graph_t128_dense) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8, 128);
        if (has_dflash) {
            bench("DFlash2 draft (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 50);
            bench("commit(acc=5, graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
            // The RAM-only fused graph overwrites d_tok_ids, so run it after the shared cases.
            if (!ple_direct_mode)
                bench("DF+Verify mega (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_dense, stream)); }, 20);
        }
        reset_state();
    }

    // ========================================================================
    // DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
    // ========================================================================
    // tap_row0 (PR #8/#6): row of d_df_taps holding the first of the n_tok tokens; prefill commits a chunk tail in place.
    void dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm, cudaStream_t st_override = nullptr,
                            int tap_row0 = 0) {
        if (!has_dflash || n_tok <= 0) return;
        cudaStream_t st = (st_override != nullptr) ? st_override : stream;
        const __nv_bfloat16* taps = d_df_taps + (size_t)tap_row0 * 10240;
        bool need_q8 = (n_tok <= 64);
        if (need_q8) k_quantize_bf16_to_q8_1<<<dim3(n_tok, 10240 / 128), 128, 0, st>>>(taps, d_df_q8_10240, 10240);
        matmul_iq(df_fc, taps, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false, false, false, st);
        k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, st>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
            GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false, false, false, st);
            k_df_store_ctx_kv<<<dim3(n_tok, 2), 128, 0, st>>>(
                d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
        }
        if (pos_ptr == nullptr) df_ctx_len = base_pos_imm + n_tok;
    }

    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm) {
        k_df_embed_block_iq<<<dim3(8, 8), 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
        k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);

            matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
            // Wave 5: Shared-KV Batched B=8 x GQA-8 FP16-TC Split-KV DFlash2 Attention (1.74ms -> ~0.10ms at 18K!)
            k_df_attn_qkv_prep_iq<<<dim3(8, 18), 128, 0, stream>>>(
                d_df_qkv, dl.q_norm, dl.k_norm, d_df_q_rot, d_df_k_draft, ctx_len_ptr, ctx_len_imm);
            k_df_attn_gqa8_b8_f16tc_iq<<<dim3(2, DF_ATTN_SPLITS), 256, 0, stream>>>(
                d_df_q_rot, d_df_k_draft, d_df_qkv, d_df_k_cache[l], d_df_v_cache[l],
                d_part_O, d_df_part_m, d_df_part_l, ctx_len_ptr, ctx_len_imm);
            k_df_attn_splitkv_reduce_iq<<<dim3(8, 16), 128, 0, stream>>>(
                d_part_O, d_df_part_m, d_df_part_l, d_df_attn);
            k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
            matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);

            GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
            matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
            k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
            matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
        }

        // Wave 4/8: 8-Warp High-Occupancy Coalesced INT8-TC DFlash2 Top-16 LM-Head (~0.16 ms @ 98K vocab!)
        if (d_df_lm_q4 != nullptr) {
            k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<DF_TOPK_BLOCKS_IQ, 256, 0, stream>>>(
                d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, df_lm_q4_compact);
        } else if (w_lm_head.is_s8tc) {
            #define CALL_DFLM_P(GT) k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 256, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, false)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
            #undef CALL_DFLM_P
        } else {
            switch (w_lm_head.gtype) {
                case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
            }
        }
        k_df_lmhead_topk16_stage2_iq<<<7, 256, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i);

        GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
        matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
        if (use_tree && df_conf_thresh <= 0.0f) {
            float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
            k_df_selector_tree_iq<<<1, 512, 0, stream>>>(
                d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb,
                d_df_block, d_tree_spec, d_tree_temp, tree_decay, tree_max_width, d_suf_hint,
                d_df_verify_len, eff_sp);
            if (eff_sp > 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            }
        } else {
            k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
                d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block,
                d_df_verify_len, df_conf_thresh);
            if (d_tree_spec != nullptr) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
            if (df_conf_thresh > 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    // ========================================================================
    // Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
    // ========================================================================
    void capture_graphs() {
        auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        clr(graph_t1_dense);         clr(graph_t1_sparse);
        clr(graph_t2_dense);         clr(graph_t2_sparse);
        clr(graph_t3_dense);         clr(graph_t3_sparse);
        clr(graph_t4_dense);         clr(graph_t4_sparse);
        clr(graph_t5_dense);         clr(graph_t5_sparse);
        clr(graph_t6_dense);         clr(graph_t6_sparse);
        clr(graph_t8_dense);         clr(graph_t8_sparse);
        clr(graph_t4_tree_dense);    clr(graph_t4_tree_sparse);
        clr(graph_t6_tree_dense);    clr(graph_t6_tree_sparse);
        clr(graph_t8_tree_dense);    clr(graph_t8_tree_sparse);
        clr(graph_t16_dense);        clr(graph_t16_sparse);
        clr(graph_t32_dense);        clr(graph_t32_sparse);
        clr(graph_t64_dense);        clr(graph_t64_sparse);
        clr(graph_t128_dense);       clr(graph_t128_sparse);
        clr(graph_df_draft);
        clr(graph_df_verify_dense);  clr(graph_df_verify_sparse);
        for (int i = 0; i < 8; ++i) { clr(graph_commit[i]); clr(graph_commit_tree[i]); }

        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        int64_t dummy[128];
        for (int i = 0; i < 128; ++i) dummy[i] = 1;
        {
            PoolGuard _pg(cpu_pool, hybrid_offload);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            ple_stage_batch(dummy, 1, nullptr);
            forward_target_body(1, false, false, d_pos, 0, true);
            ple_stage_done();
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        reset_state();

        graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
        graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
        if (has_dflash && df_conf_thresh > 0.0f) {
            graph_t2_dense  = cap([&]() { forward_target_body(2, true, false, d_pos, 0, true); });
            graph_t2_sparse = cap([&]() { forward_target_body(2, true, true,  d_pos, 0, true); });
            graph_t3_dense  = cap([&]() { forward_target_body(3, true, false, d_pos, 0, true); });
            graph_t3_sparse = cap([&]() { forward_target_body(3, true, true,  d_pos, 0, true); });
            graph_t4_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true); });
            graph_t4_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true); });
            graph_t5_dense  = cap([&]() { forward_target_body(5, true, false, d_pos, 0, true); });
            graph_t5_sparse = cap([&]() { forward_target_body(5, true, true,  d_pos, 0, true); });
            graph_t6_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true); });
            graph_t6_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true); });
        }
        graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
        graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
        if (max_verify_T >= 16) {
            graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
            graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 32) {
            graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
            graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 64) {
            graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
            graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 128) {
            graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
            graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
        }
        if (has_dflash) {
            const float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
            const bool tree_mega = (use_tree && df_conf_thresh <= 0.0f && eff_sp <= 0.0f);
            graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
            if (use_tree && df_conf_thresh <= 0.0f && (eff_sp > 0.0f || ple_direct_mode)) {
                graph_t4_tree_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true, true); });
                graph_t4_tree_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true, true); });
                graph_t6_tree_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true, true); });
                graph_t6_tree_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true, true); });
                graph_t8_tree_dense  = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, true); });
                graph_t8_tree_sparse = cap([&]() { forward_target_body(8, true, true,  d_pos, 0, true, true); });
            }
            graph_df_verify_dense = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                if (tree_mega) {
                    // Overlap 256 B D2H (block + TreeSpecIQ) on stream_aux behind Layer 0 verify!
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_aux));
                    CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream_aux));
                }
                forward_target_body(8, true, false, d_pos, 0, true, tree_mega);
            });
            graph_df_verify_sparse = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                if (tree_mega) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_aux));
                    CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream_aux));
                }
                forward_target_body(8, true, true, d_pos, 0, true, tree_mega);
            });
        }
        for (int n_acc = 1; n_acc <= 8; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0, false); });
            if (has_dflash) {
                graph_commit_tree[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0, true); });
            }
        }
        graphs_captured = true;
        printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, commit[1..8]%s, df_vocab=%d%s)!\n",
               max_verify_T, pf_chunk, has_dflash ? ", DFlash2+Verify mega" : "", df_vocab_limit,
               (has_dflash && use_tree && df_conf_thresh <= 0.0f) ? ", Lattice-DDTree ON" : "");
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int64_t prefill(const std::vector<int64_t>& ids, std::mt19937_64* rng = nullptr,
                    const q4_sample::TokenTracker* tracker = nullptr) {
        int N = (int)ids.size();
        pf_last_reused = 0;
        pf_last_prefilled = 0;
        // PR #8/#6 (opt-in): resume from the deepest checkpoint still resident in KV.
        // A hit also needs to restore the DFlash anchor and reset the tree state.
        int start_pos = 0;
        int slot_idx = prefix_cache.find_best_slot(ids);
        if (slot_idx >= 0 && front) {
            // The split front half keeps its own copy of every checkpoint. A hit only counts when
            // both caches hold the same prefix at the same depth; otherwise both start cold.
            const int fs = front->prefix_cache.find_best_slot(ids);
            if (fs < 0 || front->prefix_cache.slots[fs].pos != prefix_cache.slots[slot_idx].pos) slot_idx = -1;
        }
        if (slot_idx >= 0) {
            if (adapt_dma_pending) {  // adaptive-DMA safety: never restore over in-flight swaps
                CUDA_CHECK(cudaStreamSynchronize(stream_copy));
                adapt_dma_pending = false;
            }
            start_pos = prefix_cache.restore_checkpoint(
                slot_idx, d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream);
            if (front) {
                const int fs = front->prefix_cache.find_best_slot(ids);
                CUDA_CHECK(cudaSetDevice(1));
                const int fpos = front->prefix_cache.restore_checkpoint(
                    fs, front->d_gdn_state, front->d_gdn_conv_state, front->d_ple_conv_state,
                    front->d_ple_prev, front->d_idx_tail, front->d_df_k_cache, front->d_df_v_cache,
                    false, front->stream);
                CUDA_CHECK(cudaStreamSynchronize(front->stream));
                CUDA_CHECK(cudaSetDevice(0));
                if (fpos != start_pos) {
                    fprintf(stderr, "WARNING: split prefix caches disagree; cold reset\n");
                    reset_state();
                    start_pos = 0;
                }
            }
            if (start_pos > 0) {
            cur_pos = start_pos;
            df_ctx_len = start_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
            if (has_dflash) {
                const int64_t anchor_tok = ids[start_pos - 1];  // last restored token
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &anchor_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                if (d_tree_spec) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
                if (d_suf_hint) CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
            }
            // Mirror restored d_ple_prev on CPU for --ple-io direct mode
            h_ple_prev_cpu[0] = (start_pos >= 2) ? ids[start_pos - 2] : PLE_EOS_ID;
            h_ple_prev_cpu[1] = (start_pos >= 1) ? ids[start_pos - 1] : PLE_EOS_ID;
            prefix_cache.invalidate_after(start_pos);
            if (front) front->prefix_cache.invalidate_after(start_pos);
            pf_last_reused = (uint64_t)start_pos;
            }
        } else {
            reset_state();
        }
        if (ple_debug) {
            ple_pf = {};
            ple_dec = {};
            ple_prefetch_wait_ms = ple_sync_io_ms = 0;
            ple_prefetch_batches = 0;
            ple_direct.stats = &ple_pf;
        }
        if (hybrid_offload) {
            memset(h_pf_prompt_hits, 0, sizeof(h_pf_prompt_hits));
        }
        // PR #8/#6: checkpoint at the last boundary this loop reaches anyway, so chunk boundaries stay
        // identical with cache on/off and on resume; DFlash window is anchored to it for independence from N.
        int ckpt_target = prefix_cache.enabled ? (((N - 1) / pf_chunk) * pf_chunk) : 0;
        int df_win_start = std::max(0, (prefix_cache.enabled ? ckpt_target : N) - DF_SLIDING_WIN);
        // Multi-chunk split prefill: device 1 runs chunk k+1 while device 0 runs chunk k.
        // Each chunk depends only on its predecessor's state, and the two devices own
        // disjoint state, so the pipelined result is bit-identical to the serial one.
        const bool pipelined = front != nullptr && pf_chunk > 0 && N - start_pos > pf_chunk;
        if (front) use_front_ple_buffer(pipelined);
        if (pipelined) {
            auto advance_prev = [&](int p, int B) {
                if (B >= 2) { h_ple_prev_cpu[0] = ids[p + B - 2]; h_ple_prev_cpu[1] = ids[p + B - 1]; }
                else        { h_ple_prev_cpu[0] = h_ple_prev_cpu[1]; h_ple_prev_cpu[1] = ids[p]; }
            };
            auto start_front = [&](int s, int p, int B) {
                // Stage device 1's own PLE rows, then queue its half into slot s.
                if (front->ple_direct_mode) stage_front_ple(p, ids, B);
                launch_front_chunk(s, B, (p + B > 2051), p, ids.data() + p);
            };
            // Chunk 0: stage device-0 rows, then start its front half into slot 0.
            {
                int B0 = std::min(pf_chunk, N - start_pos);
                const double before = ple_debug ? ple_pf.io_ms : 0;
                ple_stage_batch(ids.data() + start_pos, B0, nullptr);
                if (ple_debug) ple_sync_io_ms += ple_pf.io_ms - before;
                ple_stage_done();
                start_front(0, start_pos, B0);
            }
            int chunk_idx = 0;
            for (int p = start_pos; p < N; p += pf_chunk, ++chunk_idx) {
                int B = std::min(pf_chunk, N - p);
                bool sparse = (p + B > 2051);
                const int s = chunk_idx & 1;
                const int np = p + B;
                const int nB = (np < N) ? std::min(pf_chunk, N - np) : 0;
                // Snapshot on the front stream before lookahead advances its recurrent state.
                if (prefix_cache.enabled && np == ckpt_target) {
                    CUDA_CHECK(cudaSetDevice(1));
                    front->prefix_cache.save_checkpoint(
                        np, ids.data(), front->d_gdn_state, front->d_gdn_conv_state,
                        front->d_ple_conv_state, front->d_ple_prev, front->d_idx_tail,
                        front->d_df_k_cache, front->d_df_v_cache, false, front->stream);
                    CUDA_CHECK(cudaStreamSynchronize(front->stream));
                    CUDA_CHECK(cudaSetDevice(0));
                }
                // Kick off the next chunk's front half into the other slot while device 0 runs this one.
                // Its PLE resolver needs the tail of the chunk before it (this chunk's last tokens).
                if (nB > 0) {
                    const std::array<int64_t, 2> tail{ids[np - 2], ids[np - 1]};
                    const std::array<int64_t, 2> saved{h_ple_prev_cpu[0], h_ple_prev_cpu[1]};
                    h_ple_prev_cpu[0] = tail[0]; h_ple_prev_cpu[1] = tail[1];
                    start_front(s ^ 1, np, nB);
                    h_ple_prev_cpu[0] = saved[0]; h_ple_prev_cpu[1] = saved[1];
                }
                forward_back_chunk(s, B, sparse, p, p + B == N);
                ple_stage_done();
                advance_prev(p, B);
                if (nB > 0) {
                    // Device-0 PLE rows for the next chunk: its front half is already queued.
                    ple_stage_batch(ids.data() + np, nB, nullptr);
                    ple_stage_done();
                }
                if (has_dflash && p + B > df_win_start) {
                    int skip = std::max({0, df_win_start - p, B - DF_SLIDING_WIN});
                    dflash2_commit_ctx(B - skip, nullptr, p + skip, nullptr, skip);
                }
                cur_pos = p + B;
                if (prefix_cache.enabled && cur_pos == ckpt_target && cur_pos > start_pos) {
                    prefix_cache.save_checkpoint(
                        cur_pos, ids.data(), d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                        d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream);
                }
            }
            pf_last_prefilled = (uint64_t)(N - start_pos);
            int64_t next_tok_p = 0;
            if (enable_sampling && sample_cfg.needs_topk() && rng != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                next_tok_p = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg, tracker), *rng);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&next_tok_p, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            if (hybrid_offload && N >= 128) {
                maybe_adapt_vram_cache(192, 0.60f, true, false);
            }
            if (ple_debug) ple_direct.stats = &ple_dec;
            use_front_ple_buffer(false);
            return next_tok_p;
        }
        std::future<std::string> next_ple;
        for (int p = start_pos; p < N; p += pf_chunk) {
            int B = std::min(pf_chunk, N - p);
            PoolGuard _pg_tail(cpu_pool, hybrid_offload && B <= 8);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            std::future<void> single_ple;
            if (next_ple.valid()) {
                const double wait_start = ple_debug ? now_sec() : 0;
                const std::string err = next_ple.get();
                if (ple_debug) {
                    ++ple_prefetch_batches;
                    ple_prefetch_wait_ms += (now_sec() - wait_start) * 1000;
                }
                if (!err.empty()) {
                    fprintf(stderr, "ERROR: PLE lookahead failed: %s\n", err.c_str());
                    std::exit(1);
                }
                CUDA_CHECK(cudaEventSynchronize(ple_stage_ev));
                memcpy(h_ple_stage, ple_prefetch_stage.data(), (size_t)B * PLE_NUM_HEADS * ple_row_bytes);
            } else if (ple_direct_mode && ple_prefetch && B >= 512 && p == start_pos && p + B == N) {
                // Single-chunk prefill (cold or prefix-cache hit): overlap the whole direct staging with embed/L0.
                single_ple = std::async(std::launch::async, [this, toks = ids.data() + p, B] {
                    ple_stage_batch(toks, B, nullptr);
                });
                if (ple_debug) ++ple_prefetch_batches;
            } else {
                const double before = ple_debug ? ple_pf.io_ms : 0;
                ple_stage_batch(ids.data() + p, B, nullptr);
                if (ple_debug) ple_sync_io_ms += ple_pf.io_ms - before;
            }
            // Launch the next chunk rows (overlapping with this chunk forward).
            const int nb = std::min(pf_chunk, N - (p + B));
            if (ple_prefetch && nb > 64) {
                ple_prefetch_stage.resize((size_t)nb * PLE_NUM_HEADS * ple_row_bytes);
                std::array<int64_t, 2> prev{ids[p + B - 2], ids[p + B - 1]};
                next_ple = std::async(std::launch::async, [this, toks = ids.data() + p + B, nb, prev] {
                    ple_resolve_rows(toks, nb, prev.data(), nullptr, h_ple_mult.data(), h_ple_offs.data(),
                                     h_ple_vsz.data(), ple_row_scratch.data());
                    std::string err;
                    if (!ple_direct.read_rows(ple_row_scratch.data(), (size_t)nb * PLE_NUM_HEADS,
                                               ple_prefetch_stage.data(), err)) err = err.empty() ? std::string("read_rows failed") : err;
                    return err;
                });
            }
            forward_target_body(B, false, sparse, nullptr, p, is_last, false, &single_ple);
            ple_stage_done();
            // Mirror k_ple_prev_commit_iq (non-verify: commits the chunk's last two tokens)
            if (B >= 2) { h_ple_prev_cpu[0] = ids[p + B - 2]; h_ple_prev_cpu[1] = ids[p + B - 1]; }
            else        { h_ple_prev_cpu[0] = h_ple_prev_cpu[1]; h_ple_prev_cpu[1] = ids[p]; }
            if (hybrid_offload && B <= 8) CUDA_CHECK(cudaStreamSynchronize(stream));
            if (has_dflash && p + B > df_win_start) {
                // PR #8/#6: commit chunk tail in place via tap_row0 (overlapping D2D copy was unsafe);
                // cap at DF_SLIDING_WIN so each chunk commits its own window tail only.
                int skip = std::max({0, df_win_start - p, B - DF_SLIDING_WIN});
                dflash2_commit_ctx(B - skip, nullptr, p + skip, nullptr, skip);
            }
            cur_pos = p + B;
            if (prefix_cache.enabled && cur_pos == ckpt_target && cur_pos > start_pos) {
                prefix_cache.save_checkpoint(
                    cur_pos, ids.data(), d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                    d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream);
                if (front) {
                    CUDA_CHECK(cudaSetDevice(1));
                    front->prefix_cache.save_checkpoint(
                        cur_pos, ids.data(), front->d_gdn_state, front->d_gdn_conv_state,
                        front->d_ple_conv_state, front->d_ple_prev, front->d_idx_tail,
                        front->d_df_k_cache, front->d_df_v_cache, false, front->stream);
                    CUDA_CHECK(cudaStreamSynchronize(front->stream));
                    CUDA_CHECK(cudaSetDevice(0));
                }
            }
        }
        pf_last_prefilled = (uint64_t)(N - start_pos);
        int64_t next_tok = 0;
        if (enable_sampling && sample_cfg.needs_topk() && rng != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            next_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg, tracker), *rng);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (hybrid_offload && N >= 128) {
            // Promote this prompt's hottest cold experts into VRAM BEFORE Token 1 decode!
            maybe_adapt_vram_cache(192, 0.60f, true, false);
        }
        if (ple_debug) ple_direct.stats = &ple_dec;
        return next_tok;
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.needs_topk());
        std::mt19937_64 rng(sample_cfg.seed);
        q4_sample::TokenTracker tracker;
        if (use_sampling) tracker.init(prompt_ids, sample_cfg);
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids, &rng, use_sampling ? &tracker : nullptr);
        pf_sec = now_sec() - t0;
        if (use_sampling) tracker.on_emit(tok);

        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        double td0 = now_sec();
        PoolGuard _pg(cpu_pool, hybrid_offload);
        int ns_steps = 0;
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
#if defined(SIGUSR1)
            if (q4_cancel_pending()) break;  // client disconnected mid-stream: free the GPU now
#endif
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            ple_stage_batch(&tok, 1, nullptr);
            cudaGraphExec_t g = (cur_pos + 1 > 2051) ? graph_t1_sparse : graph_t1_dense;
            CUDA_CHECK(cudaGraphLaunch(g, stream));
            ple_stage_done();
            h_ple_prev_cpu[0] = h_ple_prev_cpu[1]; h_ple_prev_cpu[1] = tok;
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg, &tracker), rng);
                tracker.on_emit(tok);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            ns_steps++;
            if (hybrid_offload && (ns_steps % 8 == 0)) {
                maybe_adapt_vram_cache(48, 0.92f, false, false);
            }
            cur_pos += 1;
            out.push_back(tok);
            if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    // Commit exactly n_acc (1..128) verified tokens (linear OR Wave 24D DFS tree commit_path!)
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm, bool tree_commit = false) {
        const int8_t* cpath = (tree_commit && d_commit_path != nullptr) ? d_commit_path : nullptr;
        const int qi = begin_layer()/4, gi = qi*3;
        const int nq = (end_layer()-begin_layer())/4, ng = nq*3;
        if (front) {
            if (cpath) CUDA_CHECK(cudaMemcpyAsync(bridge_path,cpath,8,cudaMemcpyDeviceToHost,stream));
            enter_front();
            if (cpath) CUDA_CHECK(cudaMemcpyAsync(front->d_commit_path,bridge_path,8,cudaMemcpyHostToDevice,front->stream));
            front->commit_verify_state_body(n_acc,pos_ptr ? front->d_pos : nullptr,base_pos_imm,tree_commit);
            leave_front();
        }
        // Wave 7/24D: Overlap in-place tap gather + dflash2_commit_ctx on stream_aux behind all-30-layer GDN commit!
        bool par_df = (!first_half && has_dflash && n_acc <= 64 && (n_acc <= 8 || df_fc.is_s8tc));
        if (par_df) {
            CUDA_CHECK(cudaEventRecord(ev_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream_aux>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream_aux);
            CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
        }
        // Commit only the GDN and QSA state owned by this device.
        k_gdn_recurrence_commit_all30_iq<<<dim3(32, 16, ng), 128, 0, stream>>>(
            d_gdn_qkvz_save_ptrs + gi, d_gdn_ba_save_ptrs + gi, d_gdn_neg_A_ptrs + gi, d_gdn_dt_bias_ptrs + gi,
            d_gdn_state_ptrs + gi, n_acc, cpath);
        k_gdn_conv_commit_all30_any_iq<<<dim3(32, ng), 256, 0, stream>>>(d_gdn_conv_ptrs + gi, d_gdn_preconv_ptrs + gi, n_acc, cpath);
        if (!front) k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc, nullptr, cpath);
        if (!front) k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc, cpath);
        if (cpath != nullptr && n_acc > 1) {
            if (kv_mode == 0) {
                k_qsa_kv_compact_commit_iq<0><<<dim3(nq, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs + qi, d_v_cache_ptrs + qi, d_k_scales_ptrs + qi, d_v_scales_ptrs + qi, pos_ptr, base_pos_imm, cpath, n_acc);
            } else if (kv_mode == 1) {
                k_qsa_kv_compact_commit_iq<1><<<dim3(nq, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs + qi, d_v_cache_ptrs + qi, d_k_scales_ptrs + qi, d_v_scales_ptrs + qi, pos_ptr, base_pos_imm, cpath, n_acc);
            } else {
                k_qsa_kv_compact_commit_iq<2><<<dim3(nq, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs + qi, d_v_cache_ptrs + qi, d_k_scales_ptrs + qi, d_v_scales_ptrs + qi, pos_ptr, base_pos_imm, cpath, n_acc);
            }
        }
        // Each group of four layers contains three GDN layers and one QSA layer.
        k_qsa_idx_commit_tree_iq<<<nq, 128, 0, stream>>>(
            d_idx_tail_ptrs + qi, d_idx_raw_save_ptrs + qi, d_idx_k_grp_ptrs + qi, d_idx_k_sc_ptrs + qi, d_idx_kn_ptrs + qi,
            pos_ptr, base_pos_imm, n_acc, cpath);
        if (par_df) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        } else if (!first_half && has_dflash) {
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm);
        }
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.needs_topk());
        std::mt19937_64 rng(sample_cfg.seed);
        q4_sample::TokenTracker tracker;
        if (use_sampling) tracker.init(prompt_ids, sample_cfg);
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids, &rng, use_sampling ? &tracker : nullptr);
        pf_sec = now_sec() - t0;
        if (use_sampling) tracker.on_emit(anchor);

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { printf("T %lld\n", (long long)anchor); fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
        // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
        // Persistent incremental index: on follow-up turns sharing a prefix, only index the newly appended tail.
        auto& ngram4_pos = persist_ngram4_pos;
        auto hash4 = [](int64_t a, int64_t b, int64_t c, int64_t d) -> uint64_t {
            uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t)c * 0x94D049BB133111EBULL;
            h ^= (uint64_t)d * 0x517CC1B727220A95ULL;
            return h;
        };
        auto insert4 = [&](int idx) {
            if (idx < 3) return;
            auto& ring = ngram4_pos[hash4(hist[idx-3], hist[idx-2], hist[idx-1], hist[idx])];
            ring.p[ring.n & 3] = idx;
            ring.n++;
        };
        if (use_prompt_lookup) {
            const int target_idx_len = (int)hist.size() - 1;  // prompt_ids.size()
            const bool prefix_match = !persist_ngram4_toks.empty()
                && persist_ngram4_toks.size() <= (size_t)target_idx_len
                && std::memcmp(persist_ngram4_toks.data(), hist.data(),
                               persist_ngram4_toks.size() * sizeof(int64_t)) == 0;
            int idx_start = 3;
            if (prefix_match) {
                idx_start = std::max(3, (int)persist_ngram4_toks.size());
            } else {
                ngram4_pos.clear();
                ngram4_pos.reserve(std::min<size_t>((size_t)target_idx_len + 4096, 262144));
            }
            for (int i = idx_start; i < target_idx_len; ++i) insert4(i);
            persist_ngram4_toks.assign(hist.begin(), hist.begin() + target_idx_len);
        }

        double td0 = now_sec();
        PoolGuard _pg(cpu_pool, hybrid_offload);
        int steps = 0, total_acc = 0;
        int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
        int64_t draft_blk[128], verify_ids[128], emitted[128];
        const bool tree_active = (has_dflash && use_tree && df_conf_thresh <= 0.0f);
        const float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
        const bool tree_adapt = (tree_active && eff_sp > 0.0f);
        if (tree_active && d_tree_temp != nullptr) {
            float eff_tt = (sample_cfg.temp > 0.0f) ? tree_temp_sample : tree_temp;
            CUDA_CHECK(cudaMemcpyAsync(d_tree_temp, &eff_tt, sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
#if defined(SIGUSR1)
            if (q4_cancel_pending()) break;  // client disconnected mid-stream: free the GPU now
#endif
            int T = 8;
            bool got_lookup = false;
            SuffixHintIQ suf_hint{};
            suf_hint.match_len = 0;
            if (use_prompt_lookup && hist.size() >= 4) {
                size_t hs = hist.size();
                int mpos = -1, best_ctx = -1, best_avail = 0;
                auto it4 = ngram4_pos.find(hash4(hist[hs-4], hist[hs-3], hist[hs-2], hist[hs-1]));
                if (it4 != ngram4_pos.end()) {
                    const auto& ring = it4->second;
                    int cnt = std::min(4, ring.n);
                    for (int r = 0; r < cnt; ++r) {
                        int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                        if (cand < 3 || cand >= (int)hs - 1) continue;
                        if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                            hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                        int avail = (int)hs - 1 - cand;
                        if (avail < 4) continue;
                        int ctx = 4;
                        while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                               hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                        if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                            best_ctx = ctx; best_avail = avail; mpos = cand;
                        }
                    }
                }
                int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
                if (avail >= 4) {
                    bool do_linear_bypass = !tree_active
                                         || (suffix_ngram >= 4 && best_ctx >= suffix_ngram)
                                         || (pl_win >= 16 && best_ctx >= 6);
                    if (do_linear_bypass) {
                        int rem_new = max_new - (int)out.size();
                        // High-confidence verbatim block match (>=8 consecutive tokens matching source file) -> fast ramp!
                        if (best_ctx >= 8 && avail >= 32) pl_win = std::max(pl_win, std::min(32, max_verify_T));
                        int cap_win = std::min(pl_win, max_verify_T);
                        if      (cap_win >= 128 && avail >= 64 && rem_new >= 64 && cur_pos + 128 < max_seq) T = 128;
                        else if (cap_win >= 64  && avail >= 32 && rem_new >= 32 && cur_pos + 64  < max_seq) T = 64;
                        else if (cap_win >= 32  && avail >= 16 && rem_new >= 16 && cur_pos + 32  < max_seq) T = 32;
                        else if (cap_win >= 16  && avail >= 8  && rem_new >= 8  && cur_pos + 16  < max_seq) T = 16;
                        else T = 8;
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : hist[mpos + avail];
                        }
                        got_lookup = true;
                    } else if (best_ctx >= 6) {
                        // Wave 24D: Graft 6..11-gram suffix match directly into Lattice-DDTree (cures 2K window blindness!)
                        suf_hint.match_len = best_ctx;
                        for (int k = 0; k < 7; ++k) {
                            suf_hint.tok[k] = (k + 1 <= avail) ? hist[mpos + 1 + k] : hist[mpos + avail];
                        }
                    }
                }
            }

            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (cur_pos + T > 2051);
            if (got_lookup) {
                if (adapt_dma_pending) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                    adapt_dma_pending = false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                ple_stage_batch(draft_blk, T, nullptr);
                cudaGraphExec_t g = nullptr;
                if      (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                CUDA_CHECK(cudaGraphLaunch(g, stream));
                ple_stage_done();
            } else if (has_dflash) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &anchor, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
                if (df_conf_thresh > 0.0f) {
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = h_df_verify_len_pin[0];
                    bool sp_df = (cur_pos + T > 2051);
                    cudaGraphExec_t gd = nullptr;
                    if      (T == 2) gd = sp_df ? graph_t2_sparse : graph_t2_dense;
                    else if (T == 3) gd = sp_df ? graph_t3_sparse : graph_t3_dense;
                    else if (T == 4) gd = sp_df ? graph_t4_sparse : graph_t4_dense;
                    else if (T == 5) gd = sp_df ? graph_t5_sparse : graph_t5_dense;
                    else if (T == 6) gd = sp_df ? graph_t6_sparse : graph_t6_dense;
                    else           { T = 8; gd = sp_df ? graph_t8_sparse : graph_t8_dense; }
                    ple_stage_batch(draft_blk, T, nullptr);
                    CUDA_CHECK(cudaGraphLaunch(gd, stream));
                    ple_stage_done();
                } else if (tree_adapt) {
                    if (d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = h_df_verify_len_pin[0];
                    bool sp_df = (cur_pos + T > 2051);
                    cudaGraphExec_t gt = nullptr;
                    if      (T == 4) gt = sp_df ? graph_t4_tree_sparse : graph_t4_tree_dense;
                    else if (T == 6) gt = sp_df ? graph_t6_tree_sparse : graph_t6_tree_dense;
                    else           { T = 8; gt = sp_df ? graph_t8_tree_sparse : graph_t8_tree_dense; }
                    ple_stage_batch(h_df_block_pin, T, h_tree_pin);
                    CUDA_CHECK(cudaGraphLaunch(gt, stream));
                    ple_stage_done();
                } else if (ple_direct_mode) {
                    // Direct I/O cannot stage rows for tokens produced mid-graph: split the
                    // draft+verify mega graph, sync the draft block + tree spec to the host,
                    // stage rows for the 8 verify tokens, then launch the verify-only graph.
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = 8;
                    if (tree_active && d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    // Match the fused graph's device-side input for fixed-width verify.
                    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    if (tree_active) {
                        CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    memcpy(draft_blk, h_df_block_pin, 8 * sizeof(int64_t));
                    bool sp8 = (cur_pos + 8 > 2051);
                    if (tree_active && h_tree_pin->is_linear == 0) {
                        ple_stage_batch(draft_blk, 8, h_tree_pin);
                        CUDA_CHECK(cudaGraphLaunch(sp8 ? graph_t8_tree_sparse : graph_t8_tree_dense, stream));
                    } else {
                        ple_stage_batch(draft_blk, 8, nullptr);
                        CUDA_CHECK(cudaGraphLaunch(sp8 ? graph_t8_sparse : graph_t8_dense, stream));
                    }
                    ple_stage_done();
                } else {
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = 8;
                    if (tree_active && d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                    CUDA_CHECK(cudaGraphLaunch(sparse ? graph_df_verify_sparse : graph_df_verify_dense, stream));
                    if (!tree_active) {
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    }
                }
            } else {
                break;
            }
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (!got_lookup && tree_active) {
                memcpy(draft_blk, h_df_block_pin, 8 * sizeof(int64_t));
            }
            const bool is_tree_step = (!got_lookup && tree_active && h_tree_pin->is_linear == 0);
            int8_t h_cpath[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            int n_acc = 0;

            if (is_tree_step) {
                // Exact lossless tree verification (100.000% 0-diff vs nospec for temp=0 AND temp>0 same seed!)
                int cur = 0;
                while (n_acc < T) {
                    h_cpath[n_acc] = (int8_t)cur;
                    int64_t pred = 0;
                    if (use_sampling) {
                        auto dist = q4_sample::build_sample_dist(
                            h_topk_v_pin + cur * q4_sample::SAMPLE_TOPK,
                            h_topk_i_pin + cur * q4_sample::SAMPLE_TOPK,
                            sample_cfg,
                            &tracker
                        );
                        pred = q4_sample::sample_from_dist(dist, rng);
                        tracker.on_emit(pred);
                    } else {
                        pred = verify_ids[cur];
                    }
                    emitted[n_acc++] = pred;
                    int next_c = -1;
                    for (int c = cur + 1; c < T; ++c) {
                        if ((int)h_tree_pin->parent[c] == cur && draft_blk[c] == pred) {
                            next_c = c;
                            break;
                        }
                    }
                    if (next_c < 0) break;
                    cur = next_c;
                }
            } else {
                // Linear verification (exact 1-RNG-call-per-token sampling for 100.000% 0-diff parity!)
                n_acc = 1;
                if (use_sampling) {
                    for (int k = 0; k < T; ++k) {
                        auto dist = q4_sample::build_sample_dist(
                            h_topk_v_pin + k * q4_sample::SAMPLE_TOPK,
                            h_topk_i_pin + k * q4_sample::SAMPLE_TOPK,
                            sample_cfg,
                            &tracker
                        );
                        int64_t pred = q4_sample::sample_from_dist(dist, rng);
                        tracker.on_emit(pred);
                        emitted[k] = pred;
                        if (k + 1 < T && pred == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                } else {
                    for (int k = 0; k < T; ++k) {
                        emitted[k] = verify_ids[k];
                        if (k + 1 < T && verify_ids[k] == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                }
            }
            if (got_lookup) {
                if (n_acc == T)          pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T)  pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 8;
            }
            if (is_tree_step) {
                CUDA_CHECK(cudaMemcpyAsync(d_commit_path, h_cpath, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(graph_commit_tree[n_acc - 1], stream));
            } else if (n_acc <= 8) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else {
                commit_verify_state_body(n_acc, d_pos, 0, false);
            }
            if (ple_direct_mode) {
                // Host mirror of k_ple_prev_commit_iq (indexes verify-input tokens, linear or tree path)
                if (n_acc >= 2) {
                    int i0 = is_tree_step ? h_cpath[n_acc - 2] : (n_acc - 2);
                    int i1 = is_tree_step ? h_cpath[n_acc - 1] : (n_acc - 1);
                    h_ple_prev_cpu[0] = draft_blk[i0];
                    h_ple_prev_cpu[1] = draft_blk[i1];
                } else {
                    h_ple_prev_cpu[0] = h_ple_prev_cpu[1];
                    h_ple_prev_cpu[1] = draft_blk[is_tree_step ? h_cpath[0] : 0];
                }
            }
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;
            if (hybrid_offload && ((steps <= 12 && (steps & 1) == 0) || (steps > 12 && (steps % 4 == 0)))) {
                maybe_adapt_vram_cache((steps <= 12) ? 128 : 64, (steps <= 12) ? 0.90f : 0.92f, false, true);
            }

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = emitted[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_prompt_lookup) {
                    const int new_idx = (int)hist.size() - 2;
                    if (new_idx >= 3) insert4(new_idx);
                    if (persist_ngram4_toks.size() == (size_t)new_idx) {
                        persist_ngram4_toks.push_back(hist[new_idx]);
                    }
                }
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                printf("\n");
                fflush(stdout);
            }
            if (stopped) break;
            anchor = emitted[n_acc - 1];
        }
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        return out;
    }
};

__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

// Tiny exact stride-256 SiLU(x/4) helper for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf  // [B, 256]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    out_bf[(size_t)b * 256 + tid] = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B) {
    matmul_iq(w_out_hc_down, norm_src, nullptr, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
    matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, d_q8_2048);

    if (enable_sampling) {
        using namespace q4_sample;
        for (int b0 = 0; b0 < lm_B; b0 += 16) {
            int cb = std::min(16, lm_B - b0);
            matmul_iq(w_lm_head, d_mixed + (size_t)b0 * HIDDEN_SIZE, d_q8_2048 + (size_t)b0 * 64,
                      d_sample_logits, cb, true, false, true);
            size_t part_off = (size_t)b0 * SAMPLE_TOPK_PARTS * SAMPLE_TOPK;
            k_logits_topk64_stage1<<<dim3(SAMPLE_TOPK_PARTS, cb), 256, 0, stream>>>(
                d_sample_logits, d_topk_part_v + part_off, d_topk_part_i + part_off
            );
        }
        k_logits_topk64_stage2<<<lm_B, 256, 0, stream>>>(
            d_topk_part_v, d_topk_part_i, d_topk_v, d_topk_i, d_out_ids
        );
        return;
    }

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
    constexpr int lm_parts = 492;
    if (w_lm_head.is_s8tc) {
        auto launch_lm_p = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            int gy = (lm_B + BT * 8 - 1) / (BT * 8);
            #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
            #undef CALL_LMP
        };
        if      (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{});
        else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{});
        else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{});
        else                 launch_lm_p(std::integral_constant<int, 8>{});
    } else if (lm_B == 1) {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
}

__global__ void __launch_bounds__(256) k_f32_to_f16_vec_iq(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

void Qwen4IQEngine::dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path) {
    constexpr int CHUNK = 8;
    // Hybrid offload: the exact-path MoE kernel publishes a doorbell and spins in
    // k_hybrid_wait_cpu_iq until the host MoE pool answers. generate_*/prefill
    // activate it with PoolGuard; this direct forward_target_body loop must too,
    // otherwise a dump on a <=12 GB hybrid profile hangs forever after init.
    PoolGuard _pg(cpu_pool, hybrid_offload);
    uint32_t total_toks = 0;
    for (const auto& pr : prompts) total_toks += (uint32_t)pr.size();
    FILE* fout = fopen(out_path.c_str(), "wb");
    if (!fout) { fprintf(stderr, "Cannot open %s for writing\n", out_path.c_str()); std::exit(1); }
    uint32_t hdr[4] = {0x474C3451u, total_toks, (uint32_t)VOCAB_SIZE, 16u}; // "Q4LG", N, V, FP16
    fwrite(hdr, sizeof(uint32_t), 4, fout);

    float* d_logits_f32 = nullptr;
    __half* d_logits_f16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits_f32, (size_t)CHUNK * VOCAB_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)CHUNK * VOCAB_SIZE * sizeof(__half)));
    std::vector<uint16_t> h_f16((size_t)CHUNK * VOCAB_SIZE);

    double t0 = now_sec();
    size_t pi = 0;
    for (const auto& pr : prompts) {
        fprintf(stderr, "[KLD] prompt %zu/%zu (%zu tokens)\n", ++pi, prompts.size(), pr.size());
        fflush(stderr);
        reset_state();
        int N = (int)pr.size();
        for (int p = 0; p < N; p += CHUNK) {
            int C = std::min(CHUNK, N - p);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, pr.data() + p, (size_t)C * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &p, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (p + C > 2051);
            ple_stage_batch(pr.data() + p, C, nullptr);
            forward_target_body(C, false, sparse, d_pos, p, false);
            ple_stage_done();
            if (C >= 2) { h_ple_prev_cpu[0] = pr[p + C - 2]; h_ple_prev_cpu[1] = pr[p + C - 1]; }
            else        { h_ple_prev_cpu[0] = h_ple_prev_cpu[1]; h_ple_prev_cpu[1] = pr[p]; }
            matmul_iq(w_out_hc_down, d_normed, nullptr, d_hc_down_inj_f32, C, true, false, true);
            k_out_hc_silu_256<<<C, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
            matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, C, false, false, true);
            k_hc_mix_finalize_q8<<<C, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, d_q8_2048);
            matmul_iq(w_lm_head, d_mixed, d_q8_2048, d_logits_f32, C, true, false, true);
            size_t tot = (size_t)C * VOCAB_SIZE;
            k_f32_to_f16_vec_iq<<<(tot + 255) / 256, 256, 0, stream>>>(d_logits_f32, d_logits_f16, tot);
            CUDA_CHECK(cudaMemcpyAsync(h_f16.data(), d_logits_f16, tot * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            fwrite(h_f16.data(), sizeof(uint16_t), tot, fout);
        }
    }
    fclose(fout);
    CUDA_CHECK(cudaFree(d_logits_f32));
    CUDA_CHECK(cudaFree(d_logits_f16));
    printf("[KLD] Dumped %u x %d FP16 logits to %s in %.2fs\n", total_toks, VOCAB_SIZE, out_path.c_str(), now_sec() - t0);
    fflush(stdout);
}

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    return q4iq::parse_i64_csv_fast(s);
}

int main(int argc, char** argv) {
    std::string model_path   = "/root/models/qwen4_iq.q4iq";
    std::string ple_path     = "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string dump_logits  = "";
    bool split = false;
    std::string ple_io       = "ram";
    bool ple_row_check_flag  = false;
    std::optional<size_t> ple_cache_rows_cli;
    std::optional<bool> ple_prefetch_cli;
    std::string mode         = "both";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
#ifdef _WIN32
    int max_seq = 65536, max_new = 128, kv_mode = -1, vram_res = 768, force_vram = 0, df_vocab = 98304;
#else
    int max_seq = 65536, max_new = 128, kv_mode = -1, vram_res = 384, force_vram = 0, df_vocab = 98304;
#endif
    int prefix_cache_slots = 0;  // PR #8/#6 opt-in (default off)
    int pf_chunk_cli = 0;
    float cvec_scale = 1.0f, df_conf = -1.0f;
    bool use_tree = true;
    float tree_temp = 1.25f, tree_temp_sample = 1.60f, tree_decay = 0.95f, tree_stop_p = -1.0f;
    int tree_max_width = 4, suffix_ngram = 12;
    bool profile_step = false;
    bool no_wy = false;
    bool embed_uva = false;
    bool serve_stdin = false;
    bool debug = false;
    bool allow_sampling = false;
    q4_sample::SampleConfig sample_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--split-layers")    split = true;
        else if (a == "--ple-io")          ple_io       = next();
        else if (a == "--debug=true") debug = true;
        else if (a == "--debug=false") debug = false;
        else if (a == "--debug" || a.rfind("--debug=", 0) == 0) {
            fprintf(stderr, "ERROR: expected --debug=true or --debug=false\n");
            return 1;
        }
        else if (a == "--ple-direct-cache") {
            const std::string value = next();
            const auto end = value.data() + value.size();
            size_t rows = 0;
            const auto parsed = std::from_chars(value.data(), end, rows);
            if (parsed.ec != std::errc{} || parsed.ptr != end || rows > PLE_DIRECT_CACHE_MAX) {
                fprintf(stderr, "ERROR: --ple-direct-cache expects an integer from 0 to %zu\n", PLE_DIRECT_CACHE_MAX);
                return 1;
            }
            ple_cache_rows_cli = rows;
        }
        else if (a == "--ple-prefetch")    ple_prefetch_cli = true;
        else if (a == "--no-ple-prefetch") ple_prefetch_cli = false;
        else if (a == "--ple-row-check")   ple_row_check_flag = true;
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--df-conf")         df_conf      = std::stof(next());
        else if (a == "--no-tree")         use_tree     = false;
        else if (a == "--tree-temp")       tree_temp    = std::stof(next());
        else if (a == "--tree-temp-sample") tree_temp_sample = std::stof(next());
        else if (a == "--tree-decay")      tree_decay   = std::stof(next());
        else if (a == "--tree-max-width")  tree_max_width = std::stoi(next());
        else if (a == "--tree-stop-p")     tree_stop_p  = std::stof(next());
        else if (a == "--suffix-n")        suffix_ngram = std::stoi(next());
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--dump-logits")         dump_logits = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--embed-uva")       embed_uva    = true;
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--prefix-cache-slots") {
            const std::string value = next();
            const auto end = value.data() + value.size();
            long long n = 0;
            const auto parsed = std::from_chars(value.data(), end, n);
            if (parsed.ec != std::errc{} || parsed.ptr != end || n < 0 || n > 32) {
                fprintf(stderr, "ERROR: --prefix-cache-slots expects an integer from 0 to 32\n");
                return 1;
            }
            prefix_cache_slots = (int)n;
        }
        else if (a == "--no-prefix-cache") prefix_cache_slots = 0;
        else if (a == "--pf-chunk") {
            const std::string value = next();
            const auto end = value.data() + value.size();
            long long n = 0;
            const auto parsed = std::from_chars(value.data(), end, n);
            if (parsed.ec != std::errc{} || parsed.ptr != end || (n != 4096 && n != 8192)) {
                fprintf(stderr, "ERROR: --pf-chunk expects 4096 or 8192\n");
                return 1;
            }
            pf_chunk_cli = (int)n;
        }
        else if (a == "--allow-sampling")  allow_sampling = true;
        else if (a == "--temp")               { sample_cfg.temp = std::stof(next()); if (sample_cfg.temp > 0.0f) allow_sampling = true; }
        else if (a == "--top-p")              sample_cfg.top_p = std::stof(next());
        else if (a == "--top-k")              sample_cfg.top_k = std::stoi(next());
        else if (a == "--seed")               sample_cfg.seed  = (uint64_t)std::stoull(next());
        else if (a == "--presence-penalty")   { sample_cfg.presence_penalty = std::stof(next()); if (sample_cfg.presence_penalty != 0.0f) allow_sampling = true; }
        else if (a == "--frequency-penalty")  { sample_cfg.frequency_penalty = std::stof(next()); if (sample_cfg.frequency_penalty != 0.0f) allow_sampling = true; }
        else if (a == "--repetition-penalty") { sample_cfg.repetition_penalty = std::stof(next()); if (sample_cfg.repetition_penalty != 1.0f) allow_sampling = true; }
        else if (a == "--min-p")              sample_cfg.min_p = std::stof(next());
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--vram-reserve-mb") vram_res     = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    if (split) {
        if (ple_io != "direct" || dflash_path.empty() || force_vram) {
            fprintf(stderr, "ERROR: --split-layers requires --ple-io direct, --dflash and no VRAM override\n");
            return 1;
        }
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        if (count < 2) {
            fprintf(stderr,"ERROR: --split-layers requires two visible GPUs\n");
            return 1;
        }

    }
    const bool direct = ple_io == "direct";
    const size_t ple_cache_rows = ple_cache_rows_cli.value_or(direct ? PLE_DIRECT_CACHE_DEFAULT : 0);
    const bool ple_prefetch = ple_prefetch_cli.value_or(direct);
    if (!direct && (ple_cache_rows || ple_prefetch)) {
        fprintf(stderr, "ERROR: PLE cache and lookahead require --ple-io direct\n");
        return 1;
    }
    Qwen4IQEngine eng;
    eng.df_vocab_limit = df_vocab;
    eng.use_tree = use_tree && (tree_temp > 0.0f);
    eng.tree_temp = tree_temp;
    eng.tree_temp_sample = tree_temp_sample;
    eng.tree_decay = tree_decay;
    eng.tree_max_width = tree_max_width;
    eng.tree_stop_p = tree_stop_p;
    eng.suffix_ngram = suffix_ngram;
    eng.df_conf_thresh = (df_conf >= 0.0f) ? df_conf : (eng.use_tree ? 0.0f : 0.35f);
    if (eng.df_conf_thresh > 0.0f) eng.use_tree = false;
    eng.disable_wy = no_wy;
    eng.prefix_cache_slots = prefix_cache_slots;
    eng.pf_chunk_override = pf_chunk_cli;
    eng.force_embed_uva = embed_uva;
    eng.enable_sampling = allow_sampling;
    eng.sample_cfg = sample_cfg;
    std::unique_ptr<Qwen4IQEngine> first;
    if (split) {
        CUDA_CHECK(cudaSetDevice(1));
        first.reset(new Qwen4IQEngine());
        first->first_half = true;
        first->disable_wy = no_wy;
        first->pf_chunk_override = pf_chunk_cli;
        first->force_embed_uva = embed_uva;
        first->df_vocab_limit = df_vocab;
        first->enable_sampling = allow_sampling;
        first->prefix_cache_slots = prefix_cache_slots;
        first->init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale, ple_io, 0, false);
        CUDA_CHECK(cudaSetDevice(0));
        eng.front = first.get();
        printf("Layer split: GPU 1 [0,20), GPU 0 [20,40), PLE direct\n");
    }
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale, ple_io, ple_cache_rows, ple_prefetch);
    if (ple_row_check_flag) {
        return eng.ple_row_check_gpu() ? 0 : 1;
    }
    eng.ple_debug = debug && direct;
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_step) eng.profile_step_latency();

    auto stop_ids = parse_i64_csv(stop_str);

    if (!dump_logits.empty()) {
        std::vector<std::vector<int64_t>> kprompts;
        if (!ids_file.empty()) {
            std::ifstream ifs(ids_file);
            if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
            std::string line;
            while (std::getline(ifs, line)) {
                if (!line.empty()) kprompts.push_back(parse_i64_csv(line));
            }
        } else {
            kprompts.push_back(parse_i64_csv(ids_str));
        }
        eng.dump_logits(kprompts, dump_logits);
        return 0;
    }

    if (serve_stdin) {
        const auto default_sample = eng.sample_cfg;
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
#if defined(SIGUSR1)
        // Advertise cancellation + delta_prompt + sample_penalties IPC so tools/serve.py knows all are supported.
        std::signal(SIGUSR1, q4_on_cancel_signal);
        printf("CAPS cancel_sigusr1 delta_prompt sample_penalties\n");
        fflush(stdout);
#else
        printf("CAPS delta_prompt sample_penalties\n");
        fflush(stdout);
#endif
        printf("READY\n");
        fflush(stdout);
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::vector<int64_t> last_prompt_ids;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            // Parse header tokens without copying the potentially 850 KB CSV payload into istringstream.
            const char* p = line.data();
            const char* end = p + line.size();
            auto next_tok = [&]() -> std::pair<const char*, size_t> {
                while (p < end && (*p == ' ' || *p == '\t')) ++p;
                const char* s0 = p;
                while (p < end && *p != ' ' && *p != '\t') ++p;
                return {s0, (size_t)(p - s0)};
            };
            auto parse_i32_tok = [&](int& out_v) -> bool {
                auto t = next_tok();
                if (t.second == 0) return false;
                auto r = std::from_chars(t.first, t.first + t.second, out_v);
                return r.ec == std::errc{} && r.ptr == t.first + t.second;
            };
            auto parse_u64_tok = [&](uint64_t& out_v, int base = 10) -> bool {
                auto t = next_tok();
                if (t.second == 0) return false;
                auto r = std::from_chars(t.first, t.first + t.second, out_v, base);
                return r.ec == std::errc{} && r.ptr == t.first + t.second;
            };
            auto parse_f32_tok = [&](float& out_v) -> bool {
                auto t = next_tok();
                if (t.second == 0) return false;
                std::string tmp(t.first, t.second);
                char* ep = nullptr;
                out_v = std::strtof(tmp.c_str(), &ep);
                return ep == tmp.c_str() + tmp.size();
            };

            auto cmd_t = next_tok();
            std::string cmd(cmd_t.first, cmd_t.second);
            std::string req_mode, req_stops_str;
            int req_max_new = 512;
            eng.sample_cfg = default_sample;
            bool is_delta = false;
            size_t delta_plen = 0;
            uint32_t delta_crc = 0;

            if (cmd == "GEN_S" || cmd == "GEN_DS" || cmd == "GEN_SP" || cmd == "GEN_DSP") {
                is_delta = (cmd == "GEN_DS" || cmd == "GEN_DSP");
                const bool has_pen = (cmd == "GEN_SP" || cmd == "GEN_DSP");
                auto mode_t = next_tok();
                float r_temp = 0.0f, r_top_p = 1.0f;
                float r_pres = 0.0f, r_freq = 0.0f, r_rep = 1.0f, r_minp = 0.0f;
                int r_top_k = 0;
                uint64_t r_seed = 42ULL;
                if (mode_t.second == 0 || !parse_i32_tok(req_max_new) || !parse_f32_tok(r_temp) ||
                    !parse_f32_tok(r_top_p) || !parse_i32_tok(r_top_k) || !parse_u64_tok(r_seed)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                if (has_pen) {
                    if (!parse_f32_tok(r_pres) || !parse_f32_tok(r_freq) ||
                        !parse_f32_tok(r_rep) || !parse_f32_tok(r_minp)) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                }
                req_mode.assign(mode_t.first, mode_t.second);
                auto stops_t = next_tok();
                if (stops_t.second == 0) { printf("ERR bad_request\n"); fflush(stdout); continue; }
                req_stops_str.assign(stops_t.first, stops_t.second);
                if (is_delta) {
                    uint64_t plen_u = 0, crc_u = 0;
                    if (!parse_u64_tok(plen_u, 10) || !parse_u64_tok(crc_u, 16)) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                    delta_plen = (size_t)plen_u;
                    delta_crc  = (uint32_t)crc_u;
                }
                eng.sample_cfg.temp               = r_temp;
                eng.sample_cfg.top_p              = r_top_p;
                eng.sample_cfg.top_k              = r_top_k;
                eng.sample_cfg.seed               = r_seed;
                eng.sample_cfg.presence_penalty   = r_pres;
                eng.sample_cfg.frequency_penalty  = r_freq;
                eng.sample_cfg.repetition_penalty = r_rep;
                eng.sample_cfg.min_p              = r_minp;
            } else if (cmd == "GEN" || cmd == "GEN_D") {
                is_delta = (cmd == "GEN_D");
                auto mode_t = next_tok();
                if (mode_t.second == 0 || !parse_i32_tok(req_max_new)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                req_mode.assign(mode_t.first, mode_t.second);
                auto stops_t = next_tok();
                if (stops_t.second == 0) { printf("ERR bad_request\n"); fflush(stdout); continue; }
                req_stops_str.assign(stops_t.first, stops_t.second);
                if (is_delta) {
                    uint64_t plen_u = 0, crc_u = 0;
                    if (!parse_u64_tok(plen_u, 10) || !parse_u64_tok(crc_u, 16)) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                    delta_plen = (size_t)plen_u;
                    delta_crc  = (uint32_t)crc_u;
                }
            } else {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            auto ids_t = next_tok();
            if (ids_t.second == 0) {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            std::vector<int64_t> req_prompt;
            if (is_delta) {
                if (delta_plen > last_prompt_ids.size() ||
                    q4iq::crc32_i64_prefix(last_prompt_ids.data(), delta_plen) != delta_crc) {
                    printf("ERR prefix_mismatch\n");
                    fflush(stdout);
                    continue;
                }
                std::vector<int64_t> suf;
                if (!(ids_t.second == 1 && ids_t.first[0] == '-')) {
                    suf = q4iq::parse_i64_csv_fast(ids_t.first, ids_t.second);
                }
                req_prompt.reserve(delta_plen + suf.size());
                req_prompt.assign(last_prompt_ids.begin(), last_prompt_ids.begin() + delta_plen);
                req_prompt.insert(req_prompt.end(), suf.begin(), suf.end());
            } else {
                req_prompt = q4iq::parse_i64_csv_fast(ids_t.first, ids_t.second);
            }
            if (req_prompt.empty()) {
                printf("ERR empty_prompt\n");
                fflush(stdout);
                continue;
            }
            last_prompt_ids = req_prompt;
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (avail < 1) {
                printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eng.max_seq);
                fflush(stdout);
                continue;
            }
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            auto req_stops = (req_stops_str == "-") ? stop_ids : parse_i64_csv(req_stops_str);
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
#if defined(SIGUSR1)
            g_q4_cancel_req = 0;  // clear any late SIGUSR1 from the previous request
#endif
            if (req_mode == "nospec" || !eng.has_dflash) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true);
            } else {
                bool use_pl = (req_mode == "hybrid");
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true);
            }
            if (eng.prefix_cache.enabled) {
                fprintf(stderr, "[prefix-cache] reused=%llu prefilled=%llu\n",
                        (unsigned long long)eng.pf_last_reused, (unsigned long long)eng.pf_last_prefilled);
                fflush(stderr);
            }
            eng.log_ple_stats();
            // PR #8/#6: on a cache hit only the unreused suffix is freshly prefilled.
            double pf_tps = (pf_s > 0.0) ? ((double)eng.pf_last_prefilled / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            fflush(stdout);
        }
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, max_new, stop_ids, pf_s, dec_s);
            eng.log_ple_stats();
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, (double)eng.pf_last_prefilled / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            df_out = eng.generate_spec(pr, max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            eng.log_ple_stats();
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, (double)eng.pf_last_prefilled / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        fflush(stdout);
    }
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return 0;
}
