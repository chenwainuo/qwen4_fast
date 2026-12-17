// ple_table_iq.hpp — external PLE n-gram GGUF table: metadata parse/validation, CPU row
// resolution (exact mirror of k_ple_lookup_iq's GPU hash), CPU dequant, and O_DIRECT /
// FILE_FLAG_NO_BUFFERING readers with bounded staging. Pure C++ (no CUDA), shared by qwen4_fast_iq and CPU tests.
//
// The PLE table is the first GGUF tensor: per_layer_token_embd.weight [128, rows]
// (ne0 = 128 fast axis => one row per n-gram head entry, row_bytes = 4 blocks):
//   IQ4_NL: 4 x 18 B = 72 B/row, Q8_0: 4 x 34 B = 136 B/row, BF16: 128 x 2 B = 256 B/row.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <algorithm>
#include <functional>
#include <unordered_map>

#include "model_format_iq.hpp"

#if defined(_WIN32) && !defined(ftello)
#define ftello _ftelli64
#endif
#if defined(_WIN32) && !defined(fseeko)
#define fseeko _fseeki64
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <cerrno>
#include <sys/stat.h>
#include <sys/syscall.h>
#endif

namespace q4iq {

static inline uint32_t ple_fmt_of_type(uint32_t ggml_type) {
    if (ggml_type == GGML_TYPE_IQ4_NL) return PLE_FMT_IQ4_NL;
    if (ggml_type == GGML_TYPE_Q8_0)   return PLE_FMT_Q8_0;
    if (ggml_type == GGML_TYPE_BF16)   return PLE_FMT_BF16;
    return 0xFFFFFFFFu;
}
static inline const char* ple_fmt_name(uint32_t fmt) {
    switch (fmt) {
        case PLE_FMT_IQ4_NL: return "IQ4_NL";
        case PLE_FMT_Q8_0:   return "Q8_0";
        case PLE_FMT_BF16:   return "BF16";
    }
    return "?";
}

// ============================================================================
// GGUF first-tensor parse + PLE validation
// ============================================================================

struct PleGgufInfo {
    std::string tensor_name;
    uint32_t    ggml_type   = 0;
    uint64_t    data_off    = 0;   // absolute file offset of tensor data
    uint64_t    ne0 = 0, ne1 = 0;  // dims (ne0 = fast axis = row width)
    uint64_t    rows = 0;          // ne1
    uint32_t    row_bytes = 0;     // ne0 / blck * type_size
    uint64_t    table_bytes = 0;   // rows * row_bytes
    uint64_t    file_size = 0;
    std::string err;
};

static bool ple_parse_gguf(const std::string& path, PleGgufInfo& out, bool validate) {
    out = PleGgufInfo{};
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { out.err = "cannot open " + path; return false; }
    auto fail = [&](const std::string& m) { out.err = m; fclose(f); return false; };
    if (fseeko(f, 0, SEEK_END) != 0) return fail("cannot seek GGUF: " + path);
    const auto size = ftello(f);
    if (size < 0 || fseeko(f, 0, SEEK_SET) != 0) return fail("cannot size GGUF: " + path);
    out.file_size = (uint64_t)size;

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) return fail("not a GGUF: " + path);
    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; if (fread(&v, 4, 1, f) != 1) { out.err = "truncated GGUF header"; return 0; } return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; if (fread(&v, 8, 1, f) != 1) { out.err = "truncated GGUF header"; return 0; } return v; };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t l = rd_u64();
        if (l > (1u << 20)) { out.err = "GGUF string too long"; return false; }
        s.resize((size_t)l);
        if (l && fread(&s[0], 1, (size_t)l, f) != l) { out.err = "truncated GGUF header"; return false; }
        return out.err.empty();
    };
    auto skip_bytes = [&](uint64_t n) {
        const auto pos = ftello(f);
        return out.err.empty() && pos >= 0 && (uint64_t)pos <= out.file_size &&
               n <= out.file_size - (uint64_t)pos && fseeko(f, (int64_t)n, SEEK_CUR) == 0;
    };
    std::function<bool(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt == 0 || vt == 1 || vt == 7) return skip_bytes(1);
        if (vt == 2 || vt == 3) return skip_bytes(2);
        if (vt == 4 || vt == 5 || vt == 6) return skip_bytes(4);
        if (vt == 10 || vt == 11 || vt == 12) return skip_bytes(8);
        if (vt == 8) return skip_bytes(rd_u64());
        if (vt != 9) return false;
        uint32_t et = rd_u32();
        uint64_t n = rd_u64();
        for (uint64_t i = 0; i < n; ++i) {
            if (!skip_val(et)) return false;
        }
        return out.err.empty();
    };

    uint32_t ver = rd_u32();
    if (ver < 2 || ver > 3) return fail("unsupported GGUF version " + std::to_string(ver) + ": " + path);
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k;
        if (!rd_str(k)) return fail(out.err);
        uint32_t vt = rd_u32();
        if (k == "general.alignment") {
            if (vt != 4) return fail("invalid GGUF general.alignment type: " + path);
            align = rd_u32();
        } else if (!skip_val(vt)) {
            return fail("invalid or truncated GGUF metadata: " + path);
        }
    }
    if (align == 0 || align % 8 != 0) return fail("invalid GGUF general.alignment: " + path);
    if (nt == 0) return fail("no tensors in GGUF: " + path);

    uint64_t tensor_off = 0;
    struct TensorRange { uint64_t offset, bytes; };
    std::vector<TensorRange> other_tensors;
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name;
        if (!rd_str(name)) return fail(out.err);
        uint32_t nd = rd_u32();
        if (nd > 4 || (i == 0 && validate && nd != 2))
            return fail("unsupported GGUF tensor rank in " + path);
        uint64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; ++d) ne[d] = rd_u64();
        uint32_t tt = rd_u32();
        uint64_t toff = rd_u64();
        if (!out.err.empty()) return fail(out.err);
        if (i == 0) {
            out.tensor_name = name;
            out.ggml_type = tt;
            out.ne0 = ne[0];
            out.ne1 = ne[1];
            tensor_off = toff;
        } else if (validate) {
            const size_t block = ggml_blck_size(tt), type_bytes = ggml_type_size(tt);
            if (block == 0 || type_bytes == 0 || ne[0] % block != 0)
                return fail("cannot determine GGUF tensor extent for '" + name + "': " + path);
            if (toff % align != 0 || toff > out.file_size)
                return fail("invalid GGUF tensor data offset for '" + name + "': " + path);
            ne[0] /= block;
            uint64_t bytes = type_bytes;
            const uint64_t limit = out.file_size - toff;
            for (uint64_t dim : ne) {
                if (dim == 0) return fail("cannot determine GGUF tensor extent for '" + name + "': " + path);
                if (bytes > limit / dim)
                    return fail("tensor '" + name + "' exceeds GGUF file extent: " + path);
                bytes *= dim;
            }
            other_tensors.push_back({toff, bytes});
        }
    }
    const auto pos = ftello(f);
    if (pos < 0 || (uint64_t)pos > out.file_size) return fail("truncated GGUF descriptors: " + path);
    const uint64_t cur = (uint64_t)pos;
    const uint64_t padding = (align - cur % align) % align;
    if (padding > out.file_size - cur || tensor_off % align != 0 ||
        tensor_off > out.file_size - cur - padding)
        return fail("invalid GGUF tensor data offset: " + path);
    const uint64_t data_start = cur + padding;
    out.data_off = data_start + tensor_off;
    fclose(f);

    if (!validate) return true;

    // parse phase is done and `f` is closed; validation only records the error
    auto verr = [&](const std::string& m) { out.err = m; return false; };

    if (out.tensor_name != "per_layer_token_embd.weight")
        return verr("PLE GGUF first tensor is '" + out.tensor_name + "', expected per_layer_token_embd.weight: " + path);
    if (out.ne0 != (uint64_t)PLE_HEAD_DIM)
        return verr("PLE GGUF ne[0]=" + std::to_string(out.ne0) + ", expected 128: " + path);
    if (out.ggml_type != GGML_TYPE_IQ4_NL && out.ggml_type != GGML_TYPE_Q8_0 && out.ggml_type != GGML_TYPE_BF16)
        return verr("PLE GGUF tensor type " + std::to_string(out.ggml_type) +
                    " unsupported (supported: IQ4_NL, Q8_0, BF16): " + path);
    out.rows = out.ne1;
    out.row_bytes = (uint32_t)((out.ne0 / ggml_blck_size(out.ggml_type)) * ggml_type_size(out.ggml_type));
    if (out.rows == 0 || out.rows > (out.file_size - out.data_off) / out.row_bytes)
        return verr("invalid PLE GGUF row count or truncated table: " + path);
    out.table_bytes = out.rows * out.row_bytes;
    const uint64_t data_bytes = out.file_size - data_start;
    const uint64_t ple_end = tensor_off + out.table_bytes;
    for (const auto& tensor : other_tensors) {
        if (tensor.offset > data_bytes || tensor.bytes > data_bytes - tensor.offset)
            return verr("another tensor exceeds GGUF file extent: " + path);
        if (tensor.offset < ple_end && tensor_off < tensor.offset + tensor.bytes)
            return verr("tensor at relative offset " + std::to_string(tensor.offset) + " overlaps PLE: " + path);
    }
    return true;
}

// ============================================================================
// CPU row resolution — exact mirror of the k_ple_lookup_iq RAM-mode hash
// (linear sliding window, EOS boundary reset, TreeSpec ple_prev indirection).
// ============================================================================
static void ple_resolve_rows(const int64_t* tok, int B, const int64_t* prev2, const TreeSpecIQ* ts,
                             const int64_t* mult, const int64_t* offs, const int64_t* vsz,
                             int64_t* out_rows /* [B*16] token-major, head-major */) {
    for (int b = 0; b < B; ++b) {
        int64_t t0 = tok[b];
        int64_t t1, t2;
        if (ts != nullptr && !ts->is_linear) {
            int p0 = (int)ts->ple_prev[b][0];
            int p1 = (int)ts->ple_prev[b][1];
            t2 = (p0 >= 0) ? tok[p0] : prev2[2 + p0];
            t1 = (p1 >= 0) ? tok[p1] : prev2[2 + p1];
        } else {
            t1 = (b >= 1) ? tok[b - 1] : prev2[1];
            t2 = (b >= 2) ? tok[b - 2] : ((b == 1) ? prev2[1] : prev2[0]);
        }
        if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
        for (int h = 0; h < PLE_NUM_HEADS; ++h) {
            int64_t mixed = (t0 * mult[0]) ^ (t1 * mult[1]);
            if (h >= 8) mixed ^= (t2 * mult[2]);
            int64_t vs = vsz[h];
            int64_t rem = mixed % vs;
            if (rem < 0) rem += vs;
            out_rows[(size_t)b * PLE_NUM_HEADS + h] = rem + offs[h];
        }
    }
}

// ============================================================================
// CPU dequant (one row = PLE_HEAD_DIM elements) for row checks / tests
// ============================================================================
// Host copy of kvalues_iq4nl (ggml-common.h) for CPU decode — used by tests/row-checks.
static const int8_t kvalues_iq4nl_host[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                               1,   13,  25, 38, 53, 69, 89, 113};

static inline uint16_t ple_f32_to_bf16_rn(float v) {
    // round-to-nearest-even f32 -> bf16 (host mirror of __float2bfloat16)
    uint32_t u;
    memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);  // NaN/Inf passthrough
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float ple_f16_to_f32(uint16_t h) {
    // IEEE half -> float (host mirror of __half2float; scale fields are ggml_half)
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;  // +-0
        } else {          // subnormal -> normalized
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);  // inf/NaN
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static void ple_dequant_row_cpu(uint32_t fmt, const uint8_t* row, float* out128) {
    if (fmt == PLE_FMT_BF16) {
        // bf16 -> f32 is exact: bits << 16
        for (int d = 0; d < PLE_HEAD_DIM; ++d) {
            uint16_t bits = (uint16_t)row[(size_t)d * 2] | ((uint16_t)row[(size_t)d * 2 + 1] << 8);
            uint32_t u = (uint32_t)bits << 16;
            memcpy(&out128[d], &u, 4);
        }
        return;
    }
    const uint32_t blk_bytes = (fmt == PLE_FMT_Q8_0) ? 34 : 18;
    for (int d = 0; d < PLE_HEAD_DIM; ++d) {
        int blk = d >> 5, inb = d & 31;
        const uint8_t* bp = row + (size_t)blk * blk_bytes;
        float scale = ple_f16_to_f32((uint16_t)(bp[0] | (bp[1] << 8)));
        float val;
        if (fmt == PLE_FMT_IQ4_NL) {
            uint8_t byte_q = bp[2 + (inb & 15)];
            int nib = (inb < 16) ? (byte_q & 0xF) : (byte_q >> 4);
            val = scale * (float)kvalues_iq4nl_host[nib];
        } else {
            val = scale * (float)(int8_t)bp[2 + inb];
        }
        out128[d] = val;
    }
}

struct PleReadStats {
    uint64_t rows = 0, hits = 0, blocks = 0, bytes = 0;
    double io_ms = 0;
};

static constexpr size_t PLE_DIRECT_CACHE_DEFAULT = 262144;
static constexpr size_t PLE_DIRECT_CACHE_MAX = 524288;

// ============================================================================
// Linux O_DIRECT reader: one fd, persistent pread worker pool, bounded staging
// ============================================================================
#if defined(__linux__)

struct PleDirect {
    std::string path;
    int      fd = -1;      // O_DIRECT
    int      fd_buf = -1;  // plain buffered fd for the file-tail partial block (O_DIRECT needs full blocks)
    uint64_t tensor_off = 0;
    uint64_t rows_total = 0;
    uint64_t file_size = 0;
    uint32_t row_bytes = 0;
    uint32_t alg = 4096;          // logical read block size and arena stride
    uint32_t fmt = PLE_FMT_IQ4_NL;

    // bounded read arena (n_blocks * alg) + staging happens in caller-owned pinned buffer
    uint8_t* arena = nullptr;
    size_t   arena_blocks = 0;

    // A FIFO of complete rows. The reader is used by one caller at a time.
    size_t cache_next = 0;
    std::unordered_map<uint32_t, uint32_t> cache_map;
    std::vector<uint32_t> cache_keys;
    std::vector<uint8_t> cache_data;
    PleReadStats* stats = nullptr;

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_bulk, cv_done;
    size_t small_workers = 0;
    bool bulk_batch = false;
    const std::vector<uint32_t>* blocks = nullptr;  // set by main per batch, stable until done
    uint64_t gen = 0;                               // batch generation (pool handshake)
    std::atomic<size_t> next_idx{0}, done_cnt{0};
    bool quit = false;
    std::atomic<bool> io_failed{false};
    std::string io_err;

    bool open(const std::string& p, const PleGgufInfo& info, std::string& err) {
        path = p;
        tensor_off = info.data_off;
        rows_total = info.rows;
        file_size = info.file_size;
        row_bytes = info.row_bytes;
        fmt = ple_fmt_of_type(info.ggml_type);
        fd = ::open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            err = "open(O_DIRECT) failed for " + p + ": " + strerror(errno) +
                  " (filesystem does not support O_DIRECT? use --ple-io ram)";
            return false;
        }
        alg = 4096;
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(AT_EMPTY_PATH)
        struct statx stx{};
        if (::statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN)) {
            const uint32_t mem = stx.stx_dio_mem_align, off = stx.stx_dio_offset_align;
            if (mem == 0 && off == 0) {
                err = "statx reports that the file does not support direct I/O: " + p;
                return false;
            }
            if (mem == 0 || off == 0) {
                err = "statx reports inconsistent direct-I/O alignment (memory=" + std::to_string(mem) +
                      ", offset=" + std::to_string(off) + "): " + p;
                return false;
            }
            alg = std::max({alg, mem, off});
            // Every block's address and file offset advance by the same stride.
            if (alg > 65536 || (alg & (alg - 1)) || alg % sizeof(void*) || alg % mem || alg % off) {
                err = "unsupported direct-I/O alignment (memory=" + std::to_string(mem) +
                      ", offset=" + std::to_string(off) + "): " + p;
                return false;
            }
        }
#endif
        if (row_bytes == 0 || row_bytes > alg) {
            err = "PLE row size does not fit direct-I/O block size " + std::to_string(alg);
            return false;
        }
        if ((tensor_off + info.table_bytes - 1) / alg > UINT32_MAX) {
            err = "PLE table exceeds direct-I/O block index range: " + p;
            return false;
        }
        fd_buf = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_buf < 0) {
            err = "cannot open buffered PLE tail reader for " + p + ": " + strerror(errno);
            return false;
        }
        small_workers = std::min<size_t>(8, std::max<size_t>(2, std::thread::hardware_concurrency() / 2));
        for (size_t i = 0; i < 4 * small_workers; ++i) {
            workers.emplace_back([this, bulk_only = i >= small_workers]() { worker_loop(bulk_only); });
        }
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_work.notify_all();
        cv_bulk.notify_all();
        for (auto& t : workers) t.join();
        workers.clear();
        free(arena); arena = nullptr; arena_blocks = 0;
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (fd_buf >= 0) { ::close(fd_buf); fd_buf = -1; }
    }

    ~PleDirect() { close(); }

    void worker_loop(bool bulk_only) {
        auto& wake = bulk_only ? cv_bulk : cv_work;
        uint64_t seen = 0;
        for (;;) {
            const std::vector<uint32_t>* my = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                wake.wait(lk, [&] { return quit || (gen != seen && (!bulk_only || bulk_batch)); });
                if (quit) return;
                seen = gen;
                my = blocks;
            }
            for (;;) {
                size_t i = next_idx.fetch_add(1);
                if (i >= my->size()) break;
                uint64_t off = (uint64_t)(*my)[i] * alg;  // absolute alg-aligned file offset
                uint8_t* dst = arena + i * alg;
                size_t done = 0;
                size_t want = (off >= file_size) ? 0 : std::min<size_t>(alg, (size_t)std::min<uint64_t>(alg, file_size - off));
                int rfd = (want < alg) ? fd_buf : fd;  // partial tail block: buffered fd (O_DIRECT length must be block-aligned)
                while (done < want) {
                    ssize_t g = ::pread(rfd, dst + done, want - done, (off_t)(off + done));
                    if (g < 0) {
                        if (errno == EINTR) continue;
                        if (!io_failed.exchange(true)) io_err = std::string("pread failed at block ") +
                            std::to_string((*my)[i]) + ": " + strerror(errno);
                        break;
                    }
                    if (g == 0) {
                        if (!io_failed.exchange(true)) io_err = "pread hit EOF (truncated PLE table)";
                        break;
                    }
                    done += (size_t)g;
                }
                if (want < alg) memset(dst + want, 0, alg - want);  // tail block: zero-pad past EOF
                if (done < want) next_idx.store(my->size());  // short read: bail out of remaining reads
            }
            {
                std::lock_guard<std::mutex> lk(mu);  // predicate under mu: no lost wakeup
                done_cnt.fetch_add(1);
            }
            cv_done.notify_all();
        }
    }

    bool set_row_cache(size_t cap_rows, std::string& err) {
        if (cap_rows > PLE_DIRECT_CACHE_MAX || (cap_rows && (fd < 0 || rows_total > UINT32_MAX))) {
            err = "unsupported PLE row cache capacity or table";
            return false;
        }
        cache_map.clear();
        cache_next = 0;
        try {
            cache_keys.assign(cap_rows, UINT32_MAX);
            cache_data.resize(cap_rows * row_bytes);
            cache_map.reserve(cap_rows);
        } catch (const std::bad_alloc&) {
            cache_keys.clear();
            cache_data.clear();
            cache_map.clear();
            err = "failed to allocate a " + std::to_string(cap_rows) + "-row PLE cache";
            return false;
        }
        return true;
    }

    // Reads `rows[n]` (validated table row indices) into dst[n * row_bytes] using O_DIRECT.
    bool read_rows(const int64_t* rows, size_t n, uint8_t* dst, std::string& err, bool use_cache = true) {
        if (stats) return read_batch<true>(rows, n, dst, err, use_cache);
        return read_batch<false>(rows, n, dst, err, use_cache);
    }

    template<bool measure>
    bool read_batch(const int64_t* rows, size_t n, uint8_t* dst, std::string& err, bool use_cache) {
        if (n == 0) return true;
        if constexpr (measure) stats->rows += n;
        io_failed = false;
        io_err.clear();
        // Freeze hits before collecting both blocks of each crossing miss.
        const bool cached = use_cache && !cache_keys.empty();
        std::vector<uint32_t> row_slots;
        if (cached) row_slots.resize(n, UINT32_MAX);
        std::vector<uint32_t> blocks_v;
        blocks_v.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) {
            int64_t r = rows[i];
            if (r < 0 || (uint64_t)r >= rows_total) { err = "row index out of range"; return false; }
            if (cached) {
                auto it = cache_map.find((uint32_t)r);
                if (it != cache_map.end()) {
                    row_slots[i] = it->second;
                    if constexpr (measure) ++stats->hits;
                    continue;
                }
            }
            uint64_t off = tensor_off + (uint64_t)r * row_bytes;
            blocks_v.push_back((uint32_t)(off / alg));
            if (off % alg + row_bytes > alg) blocks_v.push_back((uint32_t)(off / alg + 1));
        }
        std::sort(blocks_v.begin(), blocks_v.end());
        blocks_v.erase(std::unique(blocks_v.begin(), blocks_v.end()), blocks_v.end());
        if (!blocks_v.empty()) {
            // 2. ensure arena
            if (arena_blocks < blocks_v.size()) {
                free(arena);
                arena_blocks = blocks_v.size();
                if (posix_memalign((void**)&arena, alg, arena_blocks * (size_t)alg) != 0) {
                    arena = nullptr; arena_blocks = 0;
                    err = "failed to allocate direct-I/O arena";
                    return false;
                }
            }
            // Keep the extra I/O workers asleep for small decode/verify batches.
            using Clock = std::chrono::steady_clock;
            Clock::time_point start;
            if constexpr (measure) start = Clock::now();
            const bool bulk = blocks_v.size() >= 256;
            const size_t participants = bulk ? workers.size() : small_workers;
            {
                std::lock_guard<std::mutex> lk(mu);
                next_idx.store(0);
                done_cnt.store(0);
                gen++;
                bulk_batch = bulk;
                blocks = &blocks_v;
                cv_work.notify_all();
                if (bulk) cv_bulk.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&] { return done_cnt.load() == participants; });
            }
            if (io_failed) { err = io_err; return false; }
            if constexpr (measure) {
                stats->io_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                stats->blocks += blocks_v.size();
                // Successful reads fill every unique block except the buffered EOF tail.
                uint64_t last = uint64_t(blocks_v.back()) * alg;
                stats->bytes += (blocks_v.size() - 1) * uint64_t(alg) + std::min<uint64_t>(alg, file_size - last);
            }
        }
        // 3. assemble rows into the caller's (pinned) staging buffer; cache hits come
        //    from the row cache, misses from the arena.
        for (size_t i = 0; i < n; ++i) {
            int64_t r = rows[i];
            uint8_t* d = dst + i * row_bytes;
            if (cached && row_slots[i] != UINT32_MAX) {
                memcpy(d, cache_data.data() + (size_t)row_slots[i] * row_bytes, row_bytes);
                continue;
            }
            uint64_t off = tensor_off + (uint64_t)r * row_bytes;
            uint64_t b0 = off / alg;
            size_t   in  = (size_t)(off % alg);
            size_t   slot = (size_t)(std::lower_bound(blocks_v.begin(), blocks_v.end(), (uint32_t)b0) - blocks_v.begin());
            const uint8_t* src = arena + slot * alg + in;
            if (in + row_bytes <= alg) {
                memcpy(d, src, row_bytes);
            } else {
                size_t first = alg - in;
                memcpy(d, src, first);
                memcpy(d + first, arena + (slot + 1) * alg, row_bytes - first);
            }
        }
        // 4. insert this batch's misses only after every row was assembled, so cache
        //    eviction can never overwrite a hit slot still pending in step 3.
        if (cached) {
            for (size_t i = 0; i < n; ++i) {
                if (row_slots[i] != UINT32_MAX) continue;
                uint32_t row = (uint32_t)rows[i];
                if (cache_map.find(row) != cache_map.end()) continue;
                uint32_t old = cache_keys[cache_next];
                if (old != UINT32_MAX) cache_map.erase(old);
                memcpy(cache_data.data() + cache_next * row_bytes, dst + i * row_bytes, row_bytes);
                cache_keys[cache_next] = row;
                cache_map.emplace(row, (uint32_t)cache_next);
                cache_next = (cache_next + 1) % cache_keys.size();
            }
        }
        return true;
    }

};


#elif defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>

// Windows direct-I/O reader for `--ple-io direct`: FILE_FLAG_NO_BUFFERING overlapped
// block reads — the Win32 counterpart of the Linux O_DIRECT reader above (same block
// arena, worker-pool handshake, row cache and stats; cf. Strata-3090 hy4_engram
// PageFile). The page cache is bypassed and the table is NOT resident in RAM; reads
// land in an alg-aligned arena and are assembled into the caller's staging buffer.
struct PleDirect {
    std::string path;
    int      fd = -1;                        // unused on Windows (kept for field parity)
    HANDLE   h_dir = INVALID_HANDLE_VALUE;   // NO_BUFFERING overlapped handle (buffered fallback)
    HANDLE   h_buf = INVALID_HANDLE_VALUE;   // plain buffered handle for the file-tail partial block
    bool     direct_ok = false;              // false when NO_BUFFERING fell back to buffered reads
    uint64_t tensor_off = 0;
    uint64_t rows_total = 0;
    uint64_t file_size = 0;
    uint32_t row_bytes = 0;
    uint32_t alg = 4096;          // logical read block size and arena stride
    uint32_t fmt = PLE_FMT_IQ4_NL;

    // bounded read arena (n_blocks * alg) + staging happens in caller-owned pinned buffer
    uint8_t* arena = nullptr;
    size_t   arena_blocks = 0;

    // A FIFO of complete rows. The reader is used by one caller at a time.
    size_t cache_next = 0;
    std::unordered_map<uint32_t, uint32_t> cache_map;
    std::vector<uint32_t> cache_keys;
    std::vector<uint8_t> cache_data;
    PleReadStats* stats = nullptr;

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_bulk, cv_done;
    size_t small_workers = 0;
    bool bulk_batch = false;
    const std::vector<uint32_t>* blocks = nullptr;  // set by main per batch, stable until done
    uint64_t gen = 0;                               // batch generation (pool handshake)
    std::atomic<size_t> next_idx{0}, done_cnt{0};
    bool quit = false;
    std::atomic<bool> io_failed{false};
    std::string io_err;

    static std::wstring widen(const std::string& s) {
        int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
        std::wstring w((size_t)std::max(n, 1), L'\0');
        if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
        w.resize(n > 0 ? (size_t)n - 1 : 0);
        return w;
    }

    // Reads up to `want` bytes at absolute offset `off` into dst (alg-aligned when h is a
    // NO_BUFFERING handle). Returns bytes read (< want only at EOF), or -1 on hard error
    // with *err_out set to the Win32 error code.
    static long long win_read_full(HANDLE h, uint8_t* dst, size_t want, uint64_t off, HANDLE ev, DWORD* err_out) {
        size_t done = 0;
        while (done < want) {
            OVERLAPPED ov{};
            ov.Offset = (DWORD)((off + done) & 0xFFFFFFFFu);
            ov.OffsetHigh = (DWORD)((off + done) >> 32);
            ov.hEvent = ev;
            if (ev) ResetEvent(ev);
            DWORD got = 0;
            BOOL ok = ReadFile(h, dst + done, (DWORD)(want - done), &got, &ov);
            if (!ok) {
                DWORD e = GetLastError();
                if (e == ERROR_HANDLE_EOF) { *err_out = e; break; }  // at/past EOF: return partial
                if (e != ERROR_IO_PENDING) { *err_out = e; return -1; }
                if (!GetOverlappedResult(h, &ov, &got, TRUE)) { *err_out = GetLastError(); return -1; }
            }
            if (got == 0) { *err_out = ERROR_HANDLE_EOF; break; }
            done += got;
        }
        return (long long)done;
    }

    bool open(const std::string& p, const PleGgufInfo& info, std::string& err) {
        close();
        path = p;
        tensor_off = info.data_off;
        rows_total = info.rows;
        file_size = info.file_size;
        row_bytes = info.row_bytes;
        fmt = ple_fmt_of_type(info.ggml_type);
        // Alignment: volume logical sector size, floored at 4096 (mirrors the Linux
        // statx guards; NO_BUFFERING needs offset/length/buffer multiples of it).
        alg = 4096;
        {
            std::wstring wp = widen(p);
            std::wstring root;
            if (wp.rfind(L"\\\\", 0) == 0) {  // UNC \\server\share\...
                size_t b1 = wp.find(L'\\', 2);
                size_t b2 = (b1 == std::wstring::npos) ? std::wstring::npos : wp.find(L'\\', b1 + 1);
                root = (b2 == std::wstring::npos) ? wp : wp.substr(0, b2 + 1);
            } else {
                size_t bs = wp.find(L'\\');
                root = (bs == std::wstring::npos) ? std::wstring(L".") : wp.substr(0, bs + 1);
            }
            DWORD spc = 0, bps = 0, free_clusters = 0, total_clusters = 0;
            if (GetDiskFreeSpaceW(root.c_str(), &spc, &bps, &free_clusters, &total_clusters) && bps >= 4096) {
                alg = std::max<uint32_t>(4096, bps);
            }
        }
        if (row_bytes == 0 || row_bytes > alg) {
            err = "PLE row size does not fit direct-I/O block size " + std::to_string(alg);
            return false;
        }
        if ((tensor_off + info.table_bytes - 1) / alg > UINT32_MAX) {
            err = "PLE table exceeds direct-I/O block index range: " + p;
            return false;
        }
        if (alg > 65536 || (alg & (alg - 1)) || alg % sizeof(void*)) {
            err = "unsupported direct-I/O alignment (" + std::to_string(alg) + "): " + p;
            return false;
        }
        h_dir = CreateFileW(widen(p).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        direct_ok = (h_dir != INVALID_HANDLE_VALUE);
        if (!direct_ok) {
            DWORD e = GetLastError();
            h_dir = CreateFileW(widen(p).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h_dir == INVALID_HANDLE_VALUE) {
                err = "CreateFileW failed for PLE file: " + p + " (error " + std::to_string(GetLastError()) + ")";
                return false;
            }
            fprintf(stderr, "[ple] FILE_FLAG_NO_BUFFERING open failed (error %lu) for %s; "
                            "using buffered overlapped reads (page cache NOT bypassed)\n",
                    (unsigned long)e, p.c_str());
        }
        h_buf = CreateFileW(widen(p).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_buf == INVALID_HANDLE_VALUE) {
            err = "cannot open buffered PLE tail reader for " + p + " (error " + std::to_string(GetLastError()) + ")";
            close();
            return false;
        }
        quit = false;
        small_workers = std::min<size_t>(8, std::max<size_t>(2, std::thread::hardware_concurrency() / 2));
        for (size_t i = 0; i < 4 * small_workers; ++i) {
            workers.emplace_back([this, bulk_only = i >= small_workers]() { worker_loop(bulk_only); });
        }
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_work.notify_all();
        cv_bulk.notify_all();
        for (auto& t : workers) t.join();
        workers.clear();
        if (arena) { _aligned_free(arena); arena = nullptr; arena_blocks = 0; }
        if (h_dir != INVALID_HANDLE_VALUE) { CloseHandle(h_dir); h_dir = INVALID_HANDLE_VALUE; }
        if (h_buf != INVALID_HANDLE_VALUE) { CloseHandle(h_buf); h_buf = INVALID_HANDLE_VALUE; }
        direct_ok = false;
        fd = -1;
    }

    ~PleDirect() { close(); }

    void worker_loop(bool bulk_only) {
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        auto& wake = bulk_only ? cv_bulk : cv_work;
        uint64_t seen = 0;
        for (;;) {
            const std::vector<uint32_t>* my = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                wake.wait(lk, [&] { return quit || (gen != seen && (!bulk_only || bulk_batch)); });
                if (quit) return;
                seen = gen;
                my = blocks;
            }
            for (;;) {
                size_t i = next_idx.fetch_add(1);
                if (i >= my->size()) break;
                uint64_t off = (uint64_t)(*my)[i] * alg;  // absolute alg-aligned file offset
                uint8_t* dst = arena + i * alg;
                size_t want = (off >= file_size) ? 0 : std::min<size_t>(alg, (size_t)std::min<uint64_t>(alg, file_size - off));
                HANDLE rh = (want < alg) ? h_buf : h_dir;  // partial tail block: buffered handle (NO_BUFFERING needs full blocks)
                DWORD rerr = 0;
                long long got = win_read_full(rh, dst, want, off, ev, &rerr);
                if (got < 0) {
                    if (!io_failed.exchange(true)) io_err = std::string("ReadFile failed at block ") +
                        std::to_string((*my)[i]) + ": error " + std::to_string(rerr);
                    next_idx.store(my->size());  // hard error: bail out of remaining reads
                    break;
                }
                if (want < alg && (size_t)got < alg) memset(dst + (size_t)got, 0, alg - (size_t)got);  // tail block: zero-pad past EOF
                if ((size_t)got < want) {
                    if (!io_failed.exchange(true)) io_err = "ReadFile hit EOF (truncated PLE table)";
                    next_idx.store(my->size());
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);  // predicate under mu: no lost wakeup
                done_cnt.fetch_add(1);
            }
            cv_done.notify_all();
        }
        if (ev) CloseHandle(ev);
    }

    bool set_row_cache(size_t cap_rows, std::string& err) {
        if (cap_rows > PLE_DIRECT_CACHE_MAX || (cap_rows && (h_dir == INVALID_HANDLE_VALUE || rows_total > UINT32_MAX))) {
            err = "unsupported PLE row cache capacity or table";
            return false;
        }
        cache_map.clear();
        cache_next = 0;
        try {
            cache_keys.assign(cap_rows, UINT32_MAX);
            cache_data.resize(cap_rows * row_bytes);
            cache_map.reserve(cap_rows);
        } catch (const std::bad_alloc&) {
            cache_keys.clear();
            cache_data.clear();
            cache_map.clear();
            err = "failed to allocate a " + std::to_string(cap_rows) + "-row PLE cache";
            return false;
        }
        return true;
    }

    size_t row_cache_rows() const { return cache_keys.size(); }

    // Reads `rows[n]` (validated table row indices) into dst[n * row_bytes] using NO_BUFFERING.
    bool read_rows(const int64_t* rows, size_t n, uint8_t* dst, std::string& err, bool use_cache = true) {
        if (stats) return read_batch<true>(rows, n, dst, err, use_cache);
        return read_batch<false>(rows, n, dst, err, use_cache);
    }

    template<bool measure>
    bool read_batch(const int64_t* rows, size_t n, uint8_t* dst, std::string& err, bool use_cache) {
        if (n == 0) return true;
        if constexpr (measure) stats->rows += n;
        io_failed = false;
        io_err.clear();
        // Freeze hits before collecting both blocks of each crossing miss.
        const bool cached = use_cache && !cache_keys.empty();
        std::vector<uint32_t> row_slots;
        if (cached) row_slots.resize(n, UINT32_MAX);
        std::vector<uint32_t> blocks_v;
        blocks_v.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) {
            int64_t r = rows[i];
            if (r < 0 || (uint64_t)r >= rows_total) { err = "row index out of range"; return false; }
            if (cached) {
                auto it = cache_map.find((uint32_t)r);
                if (it != cache_map.end()) {
                    row_slots[i] = it->second;
                    if constexpr (measure) ++stats->hits;
                    continue;
                }
            }
            uint64_t off = tensor_off + (uint64_t)r * row_bytes;
            blocks_v.push_back((uint32_t)(off / alg));
            if (off % alg + row_bytes > alg) blocks_v.push_back((uint32_t)(off / alg + 1));
        }
        std::sort(blocks_v.begin(), blocks_v.end());
        blocks_v.erase(std::unique(blocks_v.begin(), blocks_v.end()), blocks_v.end());
        if (!blocks_v.empty()) {
            // 2. ensure arena
            if (arena_blocks < blocks_v.size()) {
                if (arena) { _aligned_free(arena); arena = nullptr; }
                arena_blocks = blocks_v.size();
                arena = (uint8_t*)_aligned_malloc(arena_blocks * (size_t)alg, alg);
                if (!arena) {
                    arena_blocks = 0;
                    err = "failed to allocate direct-I/O arena";
                    return false;
                }
            }
            // Keep the extra I/O workers asleep for small decode/verify batches.
            using Clock = std::chrono::steady_clock;
            Clock::time_point start;
            if constexpr (measure) start = Clock::now();
            const bool bulk = blocks_v.size() >= 256;
            const size_t participants = bulk ? workers.size() : small_workers;
            {
                std::lock_guard<std::mutex> lk(mu);
                next_idx.store(0);
                done_cnt.store(0);
                gen++;
                bulk_batch = bulk;
                blocks = &blocks_v;
                cv_work.notify_all();
                if (bulk) cv_bulk.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&] { return done_cnt.load() == participants; });
            }
            if (io_failed) { err = io_err; return false; }
            if constexpr (measure) {
                stats->io_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                stats->blocks += blocks_v.size();
                // Successful reads fill every unique block except the buffered EOF tail.
                uint64_t last = uint64_t(blocks_v.back()) * alg;
                stats->bytes += (blocks_v.size() - 1) * uint64_t(alg) + std::min<uint64_t>(alg, file_size - last);
            }
        }
        // 3. assemble rows into the caller's (pinned) staging buffer; cache hits come
        //    from the row cache, misses from the arena.
        for (size_t i = 0; i < n; ++i) {
            int64_t r = rows[i];
            uint8_t* d = dst + i * row_bytes;
            if (cached && row_slots[i] != UINT32_MAX) {
                memcpy(d, cache_data.data() + (size_t)row_slots[i] * row_bytes, row_bytes);
                continue;
            }
            uint64_t off = tensor_off + (uint64_t)r * row_bytes;
            uint64_t b0 = off / alg;
            size_t   in  = (size_t)(off % alg);
            size_t   slot = (size_t)(std::lower_bound(blocks_v.begin(), blocks_v.end(), (uint32_t)b0) - blocks_v.begin());
            const uint8_t* src = arena + slot * alg + in;
            if (in + row_bytes <= alg) {
                memcpy(d, src, row_bytes);
            } else {
                size_t first = alg - in;
                memcpy(d, src, first);
                memcpy(d + first, arena + (slot + 1) * alg, row_bytes - first);
            }
        }
        // 4. insert this batch's misses only after every row was assembled, so cache
        //    eviction can never overwrite a hit slot still pending in step 3.
        if (cached) {
            for (size_t i = 0; i < n; ++i) {
                if (row_slots[i] != UINT32_MAX) continue;
                uint32_t row = (uint32_t)rows[i];
                if (cache_map.find(row) != cache_map.end()) continue;
                uint32_t old = cache_keys[cache_next];
                if (old != UINT32_MAX) cache_map.erase(old);
                memcpy(cache_data.data() + cache_next * row_bytes, dst + i * row_bytes, row_bytes);
                cache_keys[cache_next] = row;
                cache_map.emplace(row, (uint32_t)cache_next);
                cache_next = (cache_next + 1) % cache_keys.size();
            }
        }
        return true;
    }

};

#else  // !__linux__ && !_WIN32

struct PleDirect {
    bool open(const std::string&, const PleGgufInfo&, std::string& err) {
        err = "PLE direct I/O requires Linux (O_DIRECT) or Windows (FILE_FLAG_NO_BUFFERING)";
        return false;
    }
    bool set_row_cache(size_t, std::string&) { return false; }
    PleReadStats* stats = nullptr;
    size_t row_cache_rows() const { return 0; }
    void close() {}
    bool read_rows(const int64_t*, size_t, uint8_t*, std::string& err, bool = true) { err = "direct I/O unavailable"; return false; }
};

#endif  // __linux__ / _WIN32

}  // namespace q4iq
