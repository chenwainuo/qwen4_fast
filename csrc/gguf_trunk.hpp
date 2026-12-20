#pragma once
// Direct GGUF v3 trunk reader for engine_iq (Qwen4-35B-A3B).
//
// Produces, per entry name, exactly the bytes tools/pack_gguf_iq.py
// pack_target_gguf() would write into a .q4iq file (raw pass-through,
// F16/BF16/F32 conversions, dequant->BF16, indexer q||k concat, PLE
// int64 arrays from GGUF KV, per-layer moe.meta, and the combined
// 256-expert [gate|up|down] padded blobs). Reads are per-tensor /
// per-expert-slice from file: no intermediate file, no full second
// model in RAM. Pure C++17, no CUDA.
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <sys/stat.h>

#include "model_format_iq.hpp"

namespace gguf_trunk {
// Portable >2GiB seek / file-size (MSVC: _fseeki64/_stat64; POSIX: fseeko/stat).
// Deliberately not named fseeko(): engine_iq.cu macro-defines that token on Windows.
inline int seek64(FILE* fp, int64_t off) {
#ifdef _WIN32
    return _fseeki64(fp, off, SEEK_SET);
#else
    // NB: not std::fseek (32-bit on some targets). ::fseeko here is safe:
    // engine_iq.cu's `#define fseeko _fseeki64` is Windows-only, and this
    // branch is compiled out on Windows.
    return ::fseeko(fp, (off_t)off, SEEK_SET);
#endif
}
inline bool file_size_of(const std::string& path, uint64_t& sz) {
#ifdef _WIN32
    struct _stat64 st;
    if (::_stat64(path.c_str(), &st) != 0) return false;
#else
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return false;
#endif
    if (st.st_size <= 0) return false;
    sz = (uint64_t)st.st_size;
    return true;
}
inline bool file_exists(const std::string& path) { uint64_t s; return file_size_of(path, s); }
using namespace q4iq;  // GgmlType values + ggml_blck_size/ggml_type_size

// Architectural dimensions every expected shape derives from. Defaults
// are the real Qwen4-35B-A3B trunk; tests may shrink them.
struct TrunkSpec {
    int n_layers  = NUM_LAYERS;      // 40 (blk.40 MTP trunk tier is stripped)
    int hidden    = HIDDEN_SIZE;     // 2048
    int vocab     = VOCAB_SIZE;      // 248320
    int experts   = NUM_EXPERTS;     // 256
    int moe_inter = MOE_INTER;       // 512
    int hc_count  = HC_COUNT;        // 4
    int hc_low    = HC_LOW_RANK;     // 256
    int ple_heads = PLE_NUM_HEADS;   // 16
    int hc_dim() const { return hc_count * hidden; }        // 8192
    int kv_dim() const { return hidden / 4; }                // 512 (2 kv heads x 256)
    int qkvz_rows() const { return 6 * hidden; }             // q+k+v+z = 2048+2048+4096+4096
    int v_dim() const { return 2 * hidden; }                 // 4096
    static uint64_t align64(uint64_t x) { return (x + 63) & ~63ULL; }
};

inline bool type_in(uint32_t t, const uint32_t* set, size_t n) {
    for (size_t i = 0; i < n; ++i) if (set[i] == t) return true;
    return false;
}
//Exactly pack_target_gguf's SUPPORTED_QUANT_TYPES / SUPPORTED_DENSE_TYPES.
inline bool supported_quant(uint32_t t) {
    static const uint32_t s[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S,
                                 GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS,
                                 GGML_TYPE_IQ1_M};
    return type_in(t, s, sizeof(s) / sizeof(s[0]));
}
inline bool supported_dense(uint32_t t) {
    return supported_quant(t) || t == GGML_TYPE_F32 || t == GGML_TYPE_BF16;
}
//Types pack_gguf_iq.py dequant_ggml_blocks_f32() can turn into BF16.
inline bool dequantable_to_bf16(uint32_t t) {
    static const uint32_t s[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
                                 GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                                 GGML_TYPE_Q6_K};
    return type_in(t, s, sizeof(s) / sizeof(s[0]));
}

// ---------- scalar helpers mirroring pack_gguf_iq.py float32 semantics ----------
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1F;
    const uint32_t frac = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (!frac) { u = sign; }
        else {  // subnormal: value = frac * 2^-24; normalize mantissa (e is unbiased exp of leading bit)
            int e = -14; uint32_t f = frac;
            while (!(f & 0x400u)) { f <<= 1; --e; }
            u = sign | ((uint32_t)(e + 127) << 23) | ((f & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (frac << 13);
    } else {
        u = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    }
    float f; std::memcpy(&f, &u, 4); return f;
}
//IEEE round-to-nearest-even FP32 -> BF16, incl. packer's NaN rule.
inline uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    if (is_nan) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + rb) >> 16);
}
static const float kIq4NlK[16] = {-127.f,-104.f,-83.f,-65.f,-49.f,-35.f,-22.f,-10.f,
                                  1.f,13.f,25.f,38.f,53.f,69.f,89.f,113.f};
//Dequantize one block (blocksize elements) exactly as the packer does.
inline void dequant_block(float* out, const uint8_t* b, uint32_t t) {
    switch (t) {
        case GGML_TYPE_Q8_0: {
            const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            for (int i = 0; i < 32; ++i) out[i] = d * (float)(int8_t)b[2 + i];
            break; }
        case GGML_TYPE_Q4_0: {
            const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            for (int i = 0; i < 16; ++i) {
                out[i]      = d * ((float)(b[2 + i] & 0x0F) - 8.0f);
                out[i + 16] = d * ((float)(b[2 + i] >> 4) - 8.0f);
            }
            break; }
        case GGML_TYPE_IQ4_NL: {
            const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            for (int i = 0; i < 16; ++i) {
                out[i]      = d * kIq4NlK[b[2 + i] & 0x0F];
                out[i + 16] = d * kIq4NlK[b[2 + i] >> 4];
            }
            break; }
        case GGML_TYPE_IQ4_XS: {
            const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            const uint32_t sh = (uint32_t)(b[2] | (b[3] << 8));
            const uint8_t* sl = b + 4; const uint8_t* qs = b + 8;
            for (int s = 0; s < 8; ++s) {
                const uint32_t ls = ((sl[s >> 1] >> ((s & 1) << 2)) & 0x0F) | ((sh >> (2 * s)) & 0x03) << 4;
                const float dw = d * ((float)ls - 32.0f);
                for (int i = 0; i < 16; ++i) {
                    out[s * 32 + i]      = dw * kIq4NlK[qs[s * 16 + i] & 0x0F];
                    out[s * 32 + 16 + i] = dw * kIq4NlK[qs[s * 16 + i] >> 4];
                }
            }
            break; }
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: {
            const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
            const float dmin = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
            const uint8_t* sc = b + 4;
            const uint8_t* qh = (t == GGML_TYPE_Q5_K) ? b + 16 : nullptr;
            const uint8_t* qs = (t == GGML_TYPE_Q5_K) ? b + 48 : b + 16;
            for (int s = 0; s < 8; ++s) {
                float fsc, fm;
                if (s < 4) { fsc = (float)(sc[s] & 63); fm = (float)(sc[s + 4] & 63); }
                else {
                    fsc = (float)((sc[s + 4] & 0x0F) | ((sc[s - 4] >> 6) << 4));
                    fm  = (float)((sc[s + 4] >> 4) | ((sc[s] >> 6) << 4));
                }
                const float ds = d * fsc;
                const float mm = dmin * fm;
                const int chunk = s >> 1, shift = (s & 1) * 4;
                for (int i = 0; i < 32; ++i) {
                    float q = (float)((qs[chunk * 32 + i] >> shift) & 0x0F);
                    if (qh) q += (float)(((qh[i] >> s) & 1) << 4);
                    const float v = ds * q;
                    out[s * 32 + i] = v - mm;
                }
            }
            break; }
        case GGML_TYPE_Q6_K: {
            const uint8_t* ql = b; const uint8_t* qh = b + 128; const uint8_t* sc = b + 192;
            const float d = f16_to_f32((uint16_t)(b[208] | (b[209] << 8)));
            for (int s = 0; s < 8; ++s) {
                const int ip = s >> 2, qg = s & 3;
                const int ql_off = 64 * ip + 32 * (qg & 1), ql_sh = (qg >= 2) ? 4 : 0;
                const int qh_off = 32 * ip, qh_sh = 2 * qg;
                const float d0 = d * (float)(int8_t)sc[2 * s];
                const float d1 = d * (float)(int8_t)sc[2 * s + 1];
                for (int i = 0; i < 32; ++i) {
                    const float q = (float)((int)(((ql[ql_off + i] >> ql_sh) & 0x0F) |
                                              (((qh[qh_off + i] >> qh_sh) & 0x03) << 4)) - 32);
                    out[s * 32 + i] = (i < 16 ? d0 : d1) * q;
                }
            }
            break; }
        default: break;  // caller validates via dequantable_to_bf16()
    }
}

// ---------- GGUF v3 reader (single file or llama.cpp-style shards) ----------
struct TensorInfo {
    std::string name;
    uint32_t type = 0;
    uint32_t ndim = 0;
    uint64_t dims[4] = {0, 0, 0, 0};  // GGUF order (ne0, ne1, ...)
    uint64_t numel = 0;
    uint64_t nbytes = 0;              // valid only if type_known
    bool type_known = false;
    int shard = -1;
    uint64_t abs_off = 0;             // absolute offset inside its shard file
};

struct Entry {
    std::string name;
    uint32_t ggml_type = 0;           // packed (.q4iq) type
    uint32_t ndim = 0;                // C row-major shape rank
    int64_t shape[4] = {0, 0, 0, 0};
    uint64_t nbytes = 0;
    enum Kind { Raw, ToF32, ToBF16, ConcatBF16, PleArray, MoeMeta, MoeBlobs } kind = Raw;
    const TensorInfo* src = nullptr;  // Raw/ToF32/ToBF16; gate for Moe*
    const TensorInfo* src2 = nullptr; // up (MoeBlobs), k (ConcatBF16)
    const TensorInfo* src3 = nullptr; // down (MoeBlobs)
    std::vector<int64_t> ple;         // PleArray payload
    // MoeBlobs geometry (pack_target_gguf)
    uint64_t ge_sz = 0, ue_sz = 0, de_sz = 0, up_off = 0, dn_off = 0, blob_sz = 0;
    uint32_t gate_t = 0, down_t = 0;
};

class TrunkReader {
public:
    TrunkSpec spec;
    std::vector<Entry> entries;
    std::unordered_map<std::string, size_t> by_name;

    ~TrunkReader() { close(); }
    void close() {
        for (auto& s : shards_) if (s.fp) { std::fclose(s.fp); s.fp = nullptr; }
        shards_.clear(); tensors_.clear(); entries.clear(); by_name.clear();
        ple_mult_.clear(); ple_offs_.clear(); ple_vsz_.clear();
    }
    bool is_open() const { return !shards_.empty(); }
    const Entry* find(const std::string& n) const {
        auto it = by_name.find(n);
        return (it == by_name.end()) ? nullptr : &entries[it->second];
    }

    bool open(const std::string& path, std::string& err) {
        close();
        spec = TrunkSpec();
        return open_with_spec(spec, path, err);
    }

    bool open_with_spec(const TrunkSpec& sp, const std::string& path, std::string& err) {
        close();
        spec = sp;
        if (!parse_shard(path, err)) return false;
        // Discover llama.cpp split siblings: "<base>-00001-of-0000N.gguf".
        // Exclude the already-open shard by its parsed index (bare filename
        // would otherwise re-open as "./<same>.gguf" and duplicate tensors).
        const auto sibs = sibling_shards(path);
        const int self_idx = shard_index_of(path);
        for (const auto& s : sibs) {
            if (self_idx >= 0 && shard_index_of(s) == self_idx) continue;
            if (!parse_shard(s, err)) return false;
        }
        if (!build_manifest(err)) { close(); return false; }
        return true;
    }

    // Write the packed bytes for entry `name` into dst (entry.nbytes bytes).
    bool read(const std::string& name, void* dst, std::string& err) const {
        const Entry* e = find(name);
        if (!e) { err = "no such packed entry: " + name; return false; }
        return read_entry(*e, dst, err);
    }
    bool read_entry(const Entry& e, void* dst, std::string& err) const {
        switch (e.kind) {
            case Entry::Raw:    return read_raw(*e.src, dst, err);
            case Entry::ToF32:  return convert_to_f32(*e.src, dst, err);
            case Entry::ToBF16: return convert_to_bf16(*e.src, dst, 0, err);
            case Entry::ConcatBF16: {
                if (!convert_to_bf16(*e.src, dst, 0, err)) return false;
                return convert_to_bf16(*e.src2, dst, e.src->numel * 2, err);
            }
            case Entry::PleArray:
                std::memcpy(dst, e.ple.data(), e.nbytes); return true;
            case Entry::MoeMeta: {
                // packer: [g_t, d_t, ge_sz//512, de_sz//2048, up_off, dn_off, blob_sz]
                // (512==moe_inter, 2048==hidden at real dims; same values there).
                const int64_t meta[7] = {(int64_t)e.gate_t, (int64_t)e.down_t,
                    (int64_t)(e.ge_sz / (uint64_t)spec.moe_inter),
                    (int64_t)(e.de_sz / (uint64_t)spec.hidden),
                    (int64_t)e.up_off, (int64_t)e.dn_off, (int64_t)e.blob_sz};
                std::memcpy(dst, meta, sizeof(meta)); return true;
            }
            case Entry::MoeBlobs:
                return read_moe_blobs(e, dst, err);
        }
        err = "internal: bad entry kind"; return false;
    }

private:
    struct Shard { FILE* fp = nullptr; uint64_t size = 0; };
    std::vector<Shard> shards_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    std::vector<int64_t> ple_mult_, ple_offs_, ple_vsz_;
    uint64_t alignment_ = 32;

    static bool checked_mul(uint64_t a, uint64_t b, uint64_t& r) {
        if (a && b > UINT64_MAX / a) return false;
        r = a * b; return true;
    }
    // Sequential expert read: projection-major (gate, then up, then down),
    // experts forward within each projection. Each source tensor is read
    // front-to-back, so reads in a shard are (near-)sequential instead of
    // gate/up/down-per-expert scattered seeks. Writes go straight into the
    // caller's preallocated layer slots (no model-size temporary); padding
    // gaps are zeroed only when a gap actually exists.
    bool read_moe_blobs(const Entry& e, void* dst, std::string& err) const {
        uint8_t* out = (uint8_t*)dst;
        const TensorInfo* srcs[3] = {e.src, e.src2, e.src3};
        const uint64_t esz[3] = {e.ge_sz, e.ue_sz, e.de_sz};
        const uint64_t offs[3] = {0, e.up_off, e.dn_off};
        for (int p = 0; p < 3; ++p) {
            if (p > 0 && offs[p] > offs[p - 1] + esz[p - 1]) {
                // zero the padding gap before this projection (only if any)
                const uint64_t gap = offs[p] - (offs[p - 1] + esz[p - 1]);
                for (int ex = 0; ex < spec.experts; ++ex)
                    std::memset(out + (size_t)ex * e.blob_sz + offs[p - 1] + esz[p - 1], 0, (size_t)gap);
            }
            if (!read_sequential_experts(*srcs[p], esz[p], out, e.blob_sz, offs[p], err)) return false;
        }
        if (e.blob_sz > e.dn_off + e.de_sz)
            for (int ex = 0; ex < spec.experts; ++ex)
                std::memset(out + (size_t)ex * e.blob_sz + e.dn_off + e.de_sz, 0,
                            (size_t)(e.blob_sz - (e.dn_off + e.de_sz)));
        return true;
    }
    // Stream one expert tensor front-to-back into strided dst slots.
    bool read_sequential_experts(const TensorInfo& t, uint64_t esz, uint8_t* out,
                                   uint64_t blob_sz, uint64_t slot_off, std::string& err) const {
        if (esz == 0 || esz > t.nbytes) { err = "bad expert slice size: " + t.name; return false; }
        if (t.shard < 0 || (size_t)t.shard >= shards_.size() || !shards_[t.shard].fp) { err = "bad shard"; return false; }
        const Shard& s = shards_[t.shard];
        if (t.abs_off > s.size || t.nbytes > s.size - t.abs_off) { err = "read past end of GGUF shard"; return false; }
        if (esz > t.nbytes / (uint64_t)spec.experts) { err = "expert slice size mismatch: " + t.name; return false; }
        FILE* fp = s.fp;
        uint64_t total = 0;
        if (spec.experts <= 0 || !checked_mul(esz, (uint64_t)spec.experts, total) || total != t.nbytes) {
            err = "expert slice size does not cover tensor: " + t.name; return false;
        }
        if (seek64(fp, (int64_t)t.abs_off) != 0) { err = "seek failed in GGUF"; return false; }
        for (int ex = 0; ex < spec.experts; ++ex) {
            uint8_t* slot = out + (size_t)ex * blob_sz + slot_off;
            if (std::fread(slot, 1, (size_t)esz, fp) != (size_t)esz) { err = "short read in GGUF"; return false; }
        }
        return true;
    }
    bool read_exact(int shard, uint64_t off, void* dst, size_t n, std::string& err) const {
        if (shard < 0 || (size_t)shard >= shards_.size() || !shards_[shard].fp) { err = "bad shard"; return false; }
        const Shard& s = shards_[shard];
        if (off > s.size || (uint64_t)n > s.size - off) { err = "read past end of GGUF shard"; return false; }
        FILE* fp = s.fp;
        if (seek64(fp, (int64_t)off) != 0) { err = "seek failed in GGUF"; return false; }
        uint8_t* p = (uint8_t*)dst; size_t done = 0;
        while (done < n) {
            const size_t got = std::fread(p + done, 1, n - done, fp);
            if (!got) { err = "short read in GGUF"; return false; }
            done += got;
        }
        return true;
    }
    bool read_raw(const TensorInfo& t, void* dst, std::string& err) const {
        return read_exact(t.shard, t.abs_off, dst, (size_t)t.nbytes, err);
    }
    bool read_raw_at(const TensorInfo& t, uint64_t within, void* dst, size_t n, std::string& err) const {
        if (within > t.nbytes || (uint64_t)n > t.nbytes - within) { err = "expert slice out of range: " + t.name; return false; }
        return read_exact(t.shard, t.abs_off + within, dst, n, err);
    }

    // Streamed conversions (bounded buffers; dst is the caller's full entry buffer).
    bool convert_to_f32(const TensorInfo& t, void* dst, std::string& err) const {
        float* out = (float*)dst;
        const uint64_t n = t.numel;
        if (t.type == GGML_TYPE_F32) return read_raw(t, dst, err);
        std::vector<uint8_t> buf((size_t)std::min<uint64_t>(n, 1 << 16) * 2);
        for (uint64_t i0 = 0; i0 < n; ) {
            const uint64_t cnt = std::min<uint64_t>(n - i0, 1 << 16);
            if (!read_raw_at(t, i0 * 2, buf.data(), (size_t)cnt * 2, err)) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                const uint16_t v = (uint16_t)(buf[2 * i] | (buf[2 * i + 1] << 8));
                if (t.type == GGML_TYPE_F16) out[i0 + i] = f16_to_f32(v);
                else { const uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); out[i0 + i] = f; }
            }
            i0 += cnt;
        }
        return true;
    }
    bool convert_to_bf16(const TensorInfo& t, void* dst, uint64_t byte_off, std::string& err) const {
        uint16_t* out = (uint16_t*)((uint8_t*)dst + byte_off);
        const uint64_t n = t.numel;
        if (t.type == GGML_TYPE_BF16) return read_exact(t.shard, t.abs_off, out, (size_t)(n * 2), err);
        if (t.type == GGML_TYPE_F32 || t.type == GGML_TYPE_F16) {
            const uint64_t esz = (t.type == GGML_TYPE_F32) ? 4 : 2;
            std::vector<uint8_t> buf((size_t)std::min<uint64_t>(n, 1 << 16) * esz);
            for (uint64_t i0 = 0; i0 < n; ) {
                const uint64_t cnt = std::min<uint64_t>(n - i0, 1 << 16);
                if (!read_raw_at(t, i0 * esz, buf.data(), (size_t)(cnt * esz), err)) return false;
                for (uint64_t i = 0; i < cnt; ++i) {
                    float f;
                    if (t.type == GGML_TYPE_F32) std::memcpy(&f, buf.data() + 4 * i, 4);
                    else f = f16_to_f32((uint16_t)(buf[2 * i] | (buf[2 * i + 1] << 8)));
                    out[i0 + i] = f32_to_bf16(f);
                }
                i0 += cnt;
            }
            return true;
        }
        const uint64_t bs = ggml_blck_size(t.type), tb = ggml_type_size(t.type);
        if (!bs || !tb || n % bs) { err = "tensor not block-aligned for BF16 dequant: " + t.name; return false; }
        const uint64_t nblocks = n / bs;
        const uint64_t per = 8192;
        std::vector<uint8_t> blk((size_t)per * tb);
        std::vector<float> tmp((size_t)per * bs);
        for (uint64_t b0 = 0; b0 < nblocks; ) {
            const uint64_t cnt = std::min(per, nblocks - b0);
            if (!read_raw_at(t, b0 * tb, blk.data(), (size_t)(cnt * tb), err)) return false;
            for (uint64_t b = 0; b < cnt; ++b) dequant_block(tmp.data() + b * bs, blk.data() + b * tb, t.type);
            for (uint64_t i = 0; i < cnt * bs; ++i) out[b0 * bs + i] = f32_to_bf16(tmp[(size_t)i]);
            b0 += cnt;
        }
        return true;
    }

    // ---- shard discovery: "<dir>/<base>-00001-of-0000N.gguf" siblings ----
    static size_t base_name_off(const std::string& path) {
        const size_t s = path.find_last_of("/\\");
        return (s == std::string::npos) ? 0 : s + 1;
    }
    // Parsed 5-digit shard index of a split filename, or -1. Matches both
    // '/' and '\\' separators (Windows paths).
    static int shard_index_of(const std::string& path) {
        const std::string name = path.substr(base_name_off(path));
        const size_t of = name.find("-of-");
        if (of == std::string::npos || of < 5 || name.size() < of + 9) return -1;
        const std::string idx = name.substr(of - 5, 5);
        for (char c : idx) if (c < '0' || c > '9') return -1;
        return std::atoi(idx.c_str());
    }
    static std::vector<std::string> sibling_shards(const std::string& path) {
        std::vector<std::string> out;
        const size_t slash = path.find_last_of("/\\");
        const std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
        const size_t of = name.find("-of-");
        if (of == std::string::npos || of < 5 || name.size() < of + 9) return out;
        const std::string idx = name.substr(of - 5, 5);
        for (char c : idx) if (c < '0' || c > '9') return out;
        const std::string total = name.substr(of + 4, 5);
        for (char c : total) if (c < '0' || c > '9') return out;
        const int ntot = std::atoi(total.c_str());
        if (ntot <= 0 || ntot > 9999) return out;
        // Bare filename (no separator): siblings are in cwd -- NOT "./name",
        // which string-differs from `path` and double-opens the same shard.
        const bool bare = (slash == std::string::npos);
        const std::string dir = bare ? std::string() : path.substr(0, slash + 1);
        for (int i = 1; i <= ntot; ++i) {
            char num[16]; std::snprintf(num, sizeof(num), "%05d", i);
            const std::string cand = dir + name.substr(0, of - 5) + num + name.substr(of);
            if (file_exists(cand)) out.push_back(cand);
        }
        return out;
    }

    // Bounds-checked little-endian cursor over one shard's header region.
    struct Cursor {
        const uint8_t* base = nullptr; uint64_t size = 0; uint64_t pos = 0;
        bool take(void* dst, size_t n) {
            if (pos > size || (uint64_t)n > size - pos) return false;
            std::memcpy(dst, base + pos, n); pos += n; return true;
        }
        bool u32(uint32_t& v) { return take(&v, 4); }
        bool u64(uint64_t& v) { return take(&v, 8); }
        bool str(std::string& s) {
            uint64_t len; if (!u64(len) || len > (64ULL << 20)) return false;
            if (pos > size || len > size - pos) return false;
            s.assign((const char*)base + pos, (size_t)len); pos += len; return true;
        }
    };

    // Skip one KV value; if `capture` matches an int-array key, keep its values.
    bool skip_value(Cursor& c, uint32_t vt, const std::string& key,
                    std::vector<int64_t>* capture, std::string& err) {
        auto scalar = [&](size_t sz, int64_t& v) -> bool {
            uint8_t b[8];
            if (!c.take(b, sz)) return false;
            v = 0; std::memcpy(&v, b, sz);  // sign-extended below for narrow ints
            return true;
        };
        switch (vt) {
            case 0: case 1: case 7: { int64_t v; return scalar(1, v); }
            case 2: case 3: { int64_t v; return scalar(2, v); }
            case 4: case 5: case 6: { int64_t v; return scalar(4, v); }
            case 10: case 11: case 12: { int64_t v; return scalar(8, v); }
            case 8: { std::string s; return c.str(s); }
            case 9: {
                uint32_t et; uint64_t n;
                if (!c.u32(et) || !c.u64(n)) return false;
                size_t esz; bool is_int;
                switch (et) {
                    case 0: case 1: case 7: esz = 1; is_int = true; break;
                    case 2: case 3: esz = 2; is_int = true; break;
                    case 4: case 5: case 6: esz = 4; is_int = (et != 6); break;
                    case 10: case 11: case 12: esz = 8; is_int = (et != 12); break;
                    case 8: esz = 0; is_int = false; break;
                    default: err = "unknown GGUF KV array element type"; return false;
                }
                if (n > (1ULL << 26)) { err = "GGUF KV array too large: " + key; return false; }
                if (capture) {
                    if (!is_int) { err = "PLE KV array must be integer typed: " + key; return false; }
                    capture->clear(); capture->reserve((size_t)n);
                }
                for (uint64_t i = 0; i < n; ++i) {
                    if (et == 8) { std::string s; if (!c.str(s)) return false; continue; }
                    int64_t v = 0;
                    if (capture) {
                        uint8_t b[8] = {0};
                        if (!c.take(b, esz)) return false;
                        if (esz == 1) v = (int8_t)b[0];
                        else if (esz == 2) { const uint16_t u = (uint16_t)(b[0] | (b[1] << 8)); v = (et == 3) ? (int16_t)u : u; }
                        else if (esz == 4) { const uint32_t u = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24); v = (et == 5) ? (int32_t)u : u; }
                        else { uint64_t u; std::memcpy(&u, b, 8); v = (et == 11) ? (int64_t)u : (int64_t)u; }
                        capture->push_back(v);
                    } else {
                        uint8_t b[8];
                        if (!c.take(b, esz)) return false;
                    }
                }
                return true;
            }
            default: err = "unknown GGUF KV value type"; return false;
        }
    }

    bool parse_shard(const std::string& path, std::string& err) {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) { err = "cannot open GGUF: " + path; return false; }
        uint64_t fsize = 0;
        if (!file_size_of(path, fsize)) { std::fclose(fp); err = "cannot stat GGUF: " + path; return false; }
        // Header region is parsed from a bounded in-memory prefix; tensor
        // payloads are never loaded wholesale.
        const uint64_t hdr_cap = std::min<uint64_t>(fsize, 64ULL << 20);
        std::vector<uint8_t> hdr((size_t)hdr_cap);
        if (std::fread(hdr.data(), 1, hdr.size(), fp) != hdr.size()) { std::fclose(fp); err = "short GGUF header read: " + path; return false; }
        Cursor c; c.base = hdr.data(); c.size = hdr_cap;
        char magic[4];
        if (!c.take(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(fp); err = "not a GGUF file: " + path; return false; }
        uint32_t version; uint64_t n_tensors, n_kv;
        if (!c.u32(version) || !c.u64(n_tensors) || !c.u64(n_kv)) { std::fclose(fp); err = "truncated GGUF header: " + path; return false; }
        if (version != 3) { std::fclose(fp); err = "unsupported GGUF version " + std::to_string(version) + " (expected v3): " + path; return false; }
        if (n_tensors > (1ULL << 20) || n_kv > (1ULL << 20)) { std::fclose(fp); err = "implausible GGUF counts: " + path; return false; }
        const bool first_shard = shards_.empty();
        uint64_t align = 32;
        struct RawInfo { std::string name; uint32_t ndim; uint64_t dims[4]; uint32_t type; uint64_t off; };
        std::vector<RawInfo> infos;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key; uint32_t vt;
            if (!c.str(key) || !c.u32(vt)) { std::fclose(fp); err = "truncated GGUF KV: " + path; return false; }
            std::vector<int64_t>* cap = nullptr;
            if (first_shard) {
                if (key == "qwen4exp.ple.layer_multipliers") cap = &ple_mult_;
                else if (key == "qwen4exp.ple.head_offsets") cap = &ple_offs_;
                else if (key == "qwen4exp.ple.head_vocab_sizes") cap = &ple_vsz_;
            }
            if (key == "general.alignment") {
                uint32_t v32;
                if (!c.u32(v32)) { std::fclose(fp); err = "truncated alignment KV"; return false; }
                if (vt == 4) align = v32;
                else { std::fclose(fp); err = "general.alignment must be uint32"; return false; }
                if (!align || (align & (align - 1)) || align > (1ULL << 20)) { std::fclose(fp); err = "general.alignment must be a power of two <= 1MiB"; return false; }
                continue;
            }
            if (!skip_value(c, vt, key, cap, err)) { std::fclose(fp); err += " in " + path; return false; }
        }
        if (first_shard) alignment_ = align;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawInfo ri{};
            if (!c.str(ri.name) || !c.u32(ri.ndim) || ri.ndim > 4) { std::fclose(fp); err = "bad GGUF tensor header: " + path; return false; }
            for (uint32_t d = 0; d < ri.ndim; ++d) if (!c.u64(ri.dims[d]) || !ri.dims[d]) { std::fclose(fp); err = "bad GGUF tensor dims: " + ri.name; return false; }
            if (!c.u32(ri.type) || !c.u64(ri.off)) { std::fclose(fp); err = "truncated GGUF tensor info: " + path; return false; }
            infos.push_back(ri);
        }
        const uint64_t data_start = (c.pos + align - 1) & ~(align - 1);
        if (data_start > fsize) { std::fclose(fp); err = "GGUF data start past EOF: " + path; return false; }
        const int shard_idx = (int)shards_.size();
        for (const auto& ri : infos) {
            TensorInfo t;
            t.name = ri.name; t.type = ri.type; t.ndim = ri.ndim; t.shard = shard_idx;
            std::memcpy(t.dims, ri.dims, sizeof(t.dims));
            t.abs_off = data_start + ri.off;
            if (t.abs_off < data_start) { std::fclose(fp); err = "GGUF tensor offset overflow: " + ri.name; return false; }
            const size_t bs = ggml_blck_size(ri.type), tb = ggml_type_size(ri.type);
            t.type_known = (bs != 0 && tb != 0);
            uint64_t numel = 1;
            for (uint32_t d = 0; d < ri.ndim; ++d)
                if (!checked_mul(numel, ri.dims[d], numel)) { std::fclose(fp); err = "GGUF tensor numel overflow: " + ri.name; return false; }
            t.numel = numel;
            if (t.type_known) {
                if (bs > 1 && numel % bs) { std::fclose(fp); err = "GGUF tensor numel not block-aligned: " + ri.name; return false; }
                if (!checked_mul(numel / bs, tb, t.nbytes)) { std::fclose(fp); err = "GGUF tensor size overflow: " + ri.name; return false; }
                if (t.abs_off > fsize || t.nbytes > fsize - t.abs_off) { std::fclose(fp); err = "GGUF tensor extends past EOF: " + ri.name + " in " + path; return false; }
            }
            if (tensors_.count(t.name)) { std::fclose(fp); err = "duplicate tensor across shards: " + t.name; return false; }
            tensors_[t.name] = t;
        }
        shards_.push_back(Shard{fp, fsize});
        return true;
    }

    const TensorInfo* need(const std::string& name, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return nullptr; }
        if (!it->second.type_known) { err = "unsupported GGML type " + std::to_string(it->second.type) + " for tensor: " + name; return nullptr; }
        return &it->second;
    }
    // GGUF dims are (ne0, ne1, ...); C shape is the reverse. Validate both.
    bool check_shape(const TensorInfo& t, const int64_t* cshape, uint32_t ndim, std::string& err) const {
        if (t.ndim != ndim) { err = "shape rank mismatch for " + t.name; return false; }
        for (uint32_t i = 0; i < ndim; ++i)
            if ((int64_t)t.dims[i] != cshape[ndim - 1 - i]) { err = "shape mismatch for " + t.name; return false; }
        return true;
    }
    bool add_entry(Entry e, std::string& err) {
        if (by_name.count(e.name)) { err = "duplicate packed entry: " + e.name; return false; }
        by_name[e.name] = entries.size();
        entries.push_back(std::move(e));
        return true;
    }
    // copy_gguf() semantics: F16 -> BF16, else raw pass-through of supported dense.
    bool add_copy(const std::string& dst, const std::string& src_name, const int64_t* cshape, uint32_t ndim, std::string& err) {
        const TensorInfo* t = need(src_name, err); if (!t) return false;
        if (!check_shape(*t, cshape, ndim, err)) return false;
        Entry e; e.name = dst; e.src = t; e.ndim = ndim;
        for (uint32_t i = 0; i < ndim; ++i) e.shape[i] = cshape[i];
        if (t->type == GGML_TYPE_F16) {
            e.kind = Entry::ToBF16; e.ggml_type = GGML_TYPE_BF16; e.nbytes = t->numel * 2;
        } else {
            if (!supported_dense(t->type)) { err = "unsupported dense type for " + src_name; return false; }
            e.kind = Entry::Raw; e.ggml_type = t->type; e.nbytes = t->nbytes;
        }
        return add_entry(std::move(e), err);
    }
    bool add_as_f32(const std::string& dst, const std::string& src_name, const int64_t* cshape, uint32_t ndim, std::string& err) {
        const TensorInfo* t = need(src_name, err); if (!t) return false;
        if (!check_shape(*t, cshape, ndim, err)) return false;
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
            err = "expected F32-convertible tensor for " + src_name; return false;
        }
        Entry e; e.name = dst; e.src = t; e.ndim = ndim; e.kind = (t->type == GGML_TYPE_F32) ? Entry::Raw : Entry::ToF32;
        e.ggml_type = GGML_TYPE_F32; e.nbytes = t->numel * 4;
        for (uint32_t i = 0; i < ndim; ++i) e.shape[i] = cshape[i];
        return add_entry(std::move(e), err);
    }
    bool add_as_bf16(const std::string& dst, const std::string& src_name, const int64_t* cshape, uint32_t ndim, std::string& err) {
        const TensorInfo* t = need(src_name, err); if (!t) return false;
        if (!check_shape(*t, cshape, ndim, err)) return false;
        if (!dequantable_to_bf16(t->type)) { err = "tensor type cannot be dequantized to BF16: " + src_name; return false; }
        Entry e; e.name = dst; e.src = t; e.ndim = ndim;
        e.kind = (t->type == GGML_TYPE_BF16) ? Entry::Raw : Entry::ToBF16;
        e.ggml_type = GGML_TYPE_BF16; e.nbytes = t->numel * 2;
        for (uint32_t i = 0; i < ndim; ++i) e.shape[i] = cshape[i];
        return add_entry(std::move(e), err);
    }

    bool build_manifest(std::string& err) {
        const TrunkSpec& sp = spec;
        const int64_t H = sp.hidden, HC = sp.hc_dim();
        // Globals (pack_target_gguf order).
        { const int64_t s[2] = {sp.vocab, H}; if (!add_as_bf16("embed_tokens", "token_embd.weight", s, 2, err)) return false; }
        { const int64_t s[2] = {sp.vocab, H}; if (!add_copy("lm_head", "output.weight", s, 2, err)) return false; }
        { const int64_t s[1] = {HC}; if (!add_as_f32("output_hc.norm", "output_hc_norm.weight", s, 1, err)) return false; }
        { const int64_t s[2] = {sp.hc_low, HC}; if (!add_as_bf16("output_hc.down", "output_hc_down.weight", s, 2, err)) return false; }
        { const int64_t s[2] = {HC, sp.hc_low}; if (!add_as_bf16("output_hc.up", "output_hc_up.weight", s, 2, err)) return false; }
        // PLE metadata arrays from GGUF KV (packer writes them as I64).
        auto add_ple = [&](const char* dst, const std::vector<int64_t>& v, uint64_t expect_n) -> bool {
            if ((uint64_t)v.size() != expect_n) { err = std::string("PLE KV array length mismatch for ") + dst; return false; }
            Entry e; e.name = dst; e.kind = Entry::PleArray; e.ggml_type = GGML_TYPE_I64;
            e.ndim = 1; e.shape[0] = (int64_t)expect_n; e.nbytes = expect_n * 8; e.ple = v;
            return add_entry(std::move(e), err);
        };
        if (!add_ple("ple.multipliers", ple_mult_, 3)) return false;
        if (!add_ple("ple.offsets", ple_offs_, (uint64_t)sp.ple_heads)) return false;
        if (!add_ple("ple.vocab_sizes", ple_vsz_, (uint64_t)sp.ple_heads)) return false;
        { const int64_t s[2] = {HC, H}; if (!add_as_bf16("ple.key_proj", "blk.1.ple_key.weight", s, 2, err)) return false; }
        { const int64_t s[2] = {H, H}; if (!add_as_bf16("ple.value_proj", "blk.1.ple_value.weight", s, 2, err)) return false; }
        { const int64_t s[1] = {HC};
          if (!add_as_f32("ple.norm_key", "blk.1.ple_norm_key.weight", s, 1, err)) return false;
          if (!add_as_f32("ple.norm_query", "blk.1.ple_norm_query.weight", s, 1, err)) return false;
          if (!add_as_f32("ple.norm_conv", "blk.1.ple_norm_conv.weight", s, 1, err)) return false; }
        { const int64_t s[2] = {HC, PLE_CONV_K}; if (!add_as_bf16("ple.conv1d", "blk.1.ple_conv1d.weight", s, 2, err)) return false; }

        for (int l = 0; l < sp.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const std::string p = "L" + std::to_string(l) + ".";
            { const int64_t s[1] = {HC}; if (!add_as_f32(p + "ahc.norm", b + "hc_attn_norm.weight", s, 1, err)) return false; }
            { const int64_t s[2] = {sp.hc_low + HC / H, HC}; if (!add_copy(p + "ahc.down_inj", b + "hc_attn_down_inject.weight", s, 2, err)) return false; }
            { const int64_t s[2] = {HC, sp.hc_low}; if (!add_copy(p + "ahc.up", b + "hc_attn_up.weight", s, 2, err)) return false; }
            { const int64_t s[1] = {HC}; if (!add_as_f32(p + "mhc.norm", b + "hc_ffn_norm.weight", s, 1, err)) return false; }
            { const int64_t s[2] = {sp.hc_low + HC / H, HC}; if (!add_copy(p + "mhc.down_inj", b + "hc_ffn_down_inject.weight", s, 2, err)) return false; }
            { const int64_t s[2] = {HC, sp.hc_low}; if (!add_copy(p + "mhc.up", b + "hc_ffn_up.weight", s, 2, err)) return false; }
            if (l % 4 != 3) {
                { const int64_t s[2] = {sp.qkvz_rows(), H}; if (!add_copy(p + "gdn.qkvz", b + "attn_qkv_gate.weight", s, 2, err)) return false; }
                { const int64_t s[2] = {64, H}; if (!add_copy(p + "gdn.ba", b + "ssm_beta_alpha.weight", s, 2, err)) return false; }
                { const int64_t s[2] = {sp.hc_dim(), GDN_CONV_K}; if (!add_as_f32(p + "gdn.conv", b + "ssm_conv1d.weight", s, 2, err)) return false; }
                { const int64_t s[1] = {GDN_NUM_V_HEADS}; if (!add_as_f32(p + "gdn.neg_A", b + "ssm_a", s, 1, err)) return false; }
                { const int64_t s[1] = {GDN_NUM_V_HEADS}; if (!add_as_f32(p + "gdn.dt_bias", b + "ssm_dt.bias", s, 1, err)) return false; }
                { const int64_t s[1] = {GDN_HEAD_DIM}; if (!add_as_f32(p + "gdn.norm", b + "ssm_norm.weight", s, 1, err)) return false; }
                { const int64_t s[2] = {H, sp.v_dim()}; if (!add_copy(p + "gdn.out", b + "ssm_out.weight", s, 2, err)) return false; }
            } else {
                { const int64_t s[2] = {4 * H, H}; if (!add_copy(p + "attn.q", b + "attn_q.weight", s, 2, err)) return false; }
                { const int64_t s[2] = {sp.kv_dim(), H}; if (!add_copy(p + "attn.k", b + "attn_k.weight", s, 2, err)) return false; }
                { const int64_t s[2] = {sp.kv_dim(), H}; if (!add_copy(p + "attn.v", b + "attn_v.weight", s, 2, err)) return false; }
                { const int64_t s[1] = {ATTN_HEAD_DIM}; if (!add_as_f32(p + "attn.q_norm", b + "attn_q_norm.weight", s, 1, err)) return false; }
                { const int64_t s[1] = {ATTN_HEAD_DIM}; if (!add_as_f32(p + "attn.k_norm", b + "attn_k_norm.weight", s, 1, err)) return false; }
                { const int64_t s[2] = {H, 2 * H}; if (!add_copy(p + "attn.o", b + "attn_output.weight", s, 2, err)) return false; }
                const TensorInfo* qt = need(b + "indexer.q_proj.weight", err); if (!qt) return false;
                const TensorInfo* kt = need(b + "indexer.k_proj.weight", err); if (!kt) return false;
                { const int64_t s[2] = {IDX_Q_HEADS * IDX_HEAD_DIM, H}; if (!check_shape(*qt, s, 2, err)) return false; }
                { const int64_t s[2] = {IDX_HEAD_DIM, H}; if (!check_shape(*kt, s, 2, err)) return false; }
                if (!dequantable_to_bf16(qt->type) || !dequantable_to_bf16(kt->type)) { err = "indexer proj type cannot convert to BF16: " + b; return false; }
                Entry e; e.name = p + "attn.idx_qk"; e.kind = Entry::ConcatBF16; e.ggml_type = GGML_TYPE_BF16;
                e.ndim = 2; e.shape[0] = IDX_Q_HEADS * IDX_HEAD_DIM + IDX_HEAD_DIM; e.shape[1] = H;
                e.nbytes = (qt->numel + kt->numel) * 2; e.src = qt; e.src2 = kt;
                if (!add_entry(std::move(e), err)) return false;
                { const int64_t s[1] = {IDX_HEAD_DIM}; if (!add_as_f32(p + "attn.idx_qn", b + "indexer.q_norm.weight", s, 1, err)) return false; }
                { const int64_t s[1] = {IDX_HEAD_DIM}; if (!add_as_f32(p + "attn.idx_kn", b + "indexer.k_norm.weight", s, 1, err)) return false; }
            }
            { const int64_t s[2] = {sp.experts, H}; if (!add_copy(p + "moe.router", b + "ffn_gate_inp.weight", s, 2, err)) return false; }
            { const int64_t s[1] = {H}; if (!add_as_f32(p + "moe.sh_gate", b + "ffn_gate_inp_shexp.weight", s, 1, err)) return false; }
            { const int64_t s[2] = {sp.moe_inter, H}; if (!add_copy(p + "moe.sh_g", b + "ffn_gate_shexp.weight", s, 2, err)) return false; }
            { const int64_t s[2] = {sp.moe_inter, H}; if (!add_copy(p + "moe.sh_u", b + "ffn_up_shexp.weight", s, 2, err)) return false; }
            { const int64_t s[2] = {H, sp.moe_inter}; if (!add_copy(p + "moe.sh_d", b + "ffn_down_shexp.weight", s, 2, err)) return false; }
            // Experts: gate/up share a quant type; combine like the packer.
            const TensorInfo* gt = need(b + "ffn_gate_exps.weight", err); if (!gt) return false;
            const TensorInfo* ut = need(b + "ffn_up_exps.weight", err); if (!ut) return false;
            const TensorInfo* dt = need(b + "ffn_down_exps.weight", err); if (!dt) return false;
            { const int64_t s[3] = {sp.experts, sp.moe_inter, H}; if (!check_shape(*gt, s, 3, err)) return false; }
            { const int64_t s[3] = {sp.experts, sp.moe_inter, H}; if (!check_shape(*ut, s, 3, err)) return false; }
            { const int64_t s[3] = {sp.experts, H, sp.moe_inter}; if (!check_shape(*dt, s, 3, err)) return false; }
            if (gt->type != ut->type) { err = "gate/up expert type mismatch in " + b; return false; }
            if (!supported_quant(gt->type) || !supported_quant(dt->type)) { err = "unsupported MoE quant type in " + b; return false; }
            if (gt->nbytes % (uint64_t)sp.experts || ut->nbytes % (uint64_t)sp.experts || dt->nbytes % (uint64_t)sp.experts) {
                err = "expert tensor size not divisible by expert count in " + b; return false;
            }
            Entry meta; meta.name = p + "moe.meta"; meta.kind = Entry::MoeMeta;
            meta.ggml_type = GGML_TYPE_I64; meta.ndim = 1; meta.shape[0] = 7; meta.nbytes = 56;
            Entry bl; bl.name = p + "moe.blobs"; bl.kind = Entry::MoeBlobs;
            bl.ggml_type = gt->type; bl.ndim = 2; bl.src = gt; bl.src2 = ut; bl.src3 = dt;
            bl.gate_t = gt->type; bl.down_t = dt->type;
            bl.ge_sz = gt->nbytes / (uint64_t)sp.experts;
            bl.ue_sz = ut->nbytes / (uint64_t)sp.experts;
            bl.de_sz = dt->nbytes / (uint64_t)sp.experts;
            bl.up_off = TrunkSpec::align64(bl.ge_sz);
            bl.dn_off = TrunkSpec::align64(bl.up_off + bl.ue_sz);
            bl.blob_sz = TrunkSpec::align64(bl.dn_off + bl.de_sz);
            bl.shape[0] = sp.experts; bl.shape[1] = (int64_t)bl.blob_sz;
            bl.nbytes = (uint64_t)sp.experts * bl.blob_sz;
            meta.src = gt; meta.src2 = ut; meta.src3 = dt; meta.gate_t = bl.gate_t; meta.down_t = bl.down_t;
            meta.ge_sz = bl.ge_sz; meta.ue_sz = bl.ue_sz; meta.de_sz = bl.de_sz;
            meta.up_off = bl.up_off; meta.dn_off = bl.dn_off; meta.blob_sz = bl.blob_sz;
            if (!add_entry(std::move(meta), err)) return false;
            if (!add_entry(std::move(bl), err)) return false;
        }
        return true;
    }
};

}  // namespace gguf_trunk
