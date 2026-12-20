// CPU-only regression test for csrc/gguf_trunk.hpp (direct GGUF trunk loading).
//
// Mode 1 (no args): builds a tiny synthetic GGUF v3 with a shrunk TrunkSpec,
//   then checks every packed entry kind (raw pass-through, F16->BF16,
//   BF16->F32, Q8_0 dequant->BF16 inside the indexer concat, PLE I64 arrays
//   from KV, moe.meta values, combined expert blobs with zero padding)
//   against independently computed expectations, and checks that malformed
//   inputs (bad version, bad shape, truncated payload) are rejected.
// Mode 2: test_gguf_trunk <gguf> [reference.q4iq]
//   Opens the real GGUF with the production spec; with a reference .q4iq,
//   compares EVERY packed entry byte-for-byte (type/shape/nbytes/content).
//   Without a reference, validates the manifest and reads every entry.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <random>

#include "../csrc/gguf_trunk.hpp"

using namespace gguf_trunk;
using namespace q4iq;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

namespace fs = std::filesystem;

// Unique private temp dir for synthetic fixtures; removes only the files
// this test created (by name) and then the (now empty) directory.
struct TempFixtureDir {
    fs::path dir;
    std::vector<fs::path> files;
    bool ok = false;
    TempFixtureDir() {
        std::error_code ec;
        const fs::path base = fs::temp_directory_path(ec);
        if (ec) return;
        std::mt19937_64 rng(std::random_device{}() ^
            (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
        for (int i = 0; i < 100 && !ok; ++i) {
            dir = base / ("test_gguf_trunk_" + std::to_string(rng()));
            ok = fs::create_directory(dir, ec);  // fails if it already exists
        }
        if (ok) {
#ifndef _WIN32
            fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace, ec);
#endif
            ok = !ec;
        }
    }
    ~TempFixtureDir() {
        std::error_code ec;
        for (const auto& f : files) fs::remove(f, ec);
        fs::remove(dir, ec);
    }
    TempFixtureDir(const TempFixtureDir&) = delete;
    TempFixtureDir& operator=(const TempFixtureDir&) = delete;
    std::string file(const char* name) {
        const fs::path p = dir / name;
        files.push_back(p);
        return p.string();
    }
};

// Portable >2GiB seek for the reference .q4iq read (mirrors gguf_trunk::seek64).
static int seek64_test(FILE* fp, int64_t off) {
#ifdef _WIN32
    return _fseeki64(fp, off, SEEK_SET);
#else
    return ::fseeko(fp, (off_t)off, SEEK_SET);
#endif
}

// ---- f16 -> f32: named extremes + exhaustive vs independent double math ----
static void f16_checks() {
    auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
    auto fb = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    // Smallest subnormal (0x0001 = 2^-24) and largest subnormal (0x03FF),
    // both signs; smallest normal; largest finite (0x7BFF = 65504).
    CHECK(gguf_trunk::f16_to_f32(0x0001) == std::ldexp(1.0f, -24), "f16 smallest subnormal 0x0001");
    CHECK(gguf_trunk::f16_to_f32(0x8001) == -std::ldexp(1.0f, -24), "f16 -smallest subnormal 0x8001");
    CHECK(gguf_trunk::f16_to_f32(0x03FF) == std::ldexp(1.0f, -14) - std::ldexp(1.0f, -24), "f16 largest subnormal 0x03FF");
    CHECK(gguf_trunk::f16_to_f32(0x83FF) == -(std::ldexp(1.0f, -14) - std::ldexp(1.0f, -24)), "f16 -largest subnormal 0x83FF");
    CHECK(gguf_trunk::f16_to_f32(0x0400) == std::ldexp(1.0f, -14), "f16 smallest normal 0x0400");
    CHECK(gguf_trunk::f16_to_f32(0x7BFF) == 65504.0f, "f16 largest finite 0x7BFF");
    CHECK(gguf_trunk::f16_to_f32(0xFBFF) == -65504.0f, "f16 -largest finite 0xFBFF");
    CHECK(bits(gguf_trunk::f16_to_f32(0x0000)) == 0x00000000u, "f16 +zero");
    CHECK(bits(gguf_trunk::f16_to_f32(0x8000)) == 0x80000000u, "f16 -zero");
    CHECK(bits(gguf_trunk::f16_to_f32(0x7C00)) == 0x7F800000u, "f16 +inf");
    CHECK(bits(gguf_trunk::f16_to_f32(0xFC00)) == 0xFF800000u, "f16 -inf");
    CHECK(std::isnan(gguf_trunk::f16_to_f32(0x7E00)), "f16 NaN");
    // Exhaustive: every one of the 65536 patterns vs double reference
    // (f16->f32 is exact, so bit-equality must hold; NaN payload aside).
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const double sign = (h & 0x8000) ? -1.0 : 1.0;
        const int exp = (int)((h >> 10) & 0x1F);
        const int frac = (int)(h & 0x3FF);
        bool ok;
        if (exp == 31 && frac) ok = std::isnan(gguf_trunk::f16_to_f32((uint16_t)h));
        else {
            const double ref = (exp == 31) ? sign * HUGE_VAL
                : (exp == 0) ? sign * std::ldexp((double)frac / 1024.0, -14)
                             : sign * std::ldexp(1.0 + frac / 1024.0, exp - 15);
            ok = bits(gguf_trunk::f16_to_f32((uint16_t)h)) == bits((float)ref);
        }
        if (!ok && ++bad > 5) break;
    }
    CHECK(bad == 0, "f16 exhaustive 65536 patterns");
    (void)fb;
}

// ---------------- tiny GGUF writer (test fixture only) ----------------
struct W {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t)(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i))); }
    void i64(int64_t v) { u64((uint64_t)v); }
    void str(const std::string& s) { u64(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void raw(const uint8_t* p, size_t n) { b.insert(b.end(), p, p + n); }
};

struct TensorDef {
    std::string name;
    std::vector<uint64_t> dims;  // GGUF order (ne0, ne1, ...)
    uint32_t type;
    std::vector<uint8_t> payload;
};

static std::vector<uint8_t> lcg_bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed ? seed : 1;
    for (size_t i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u; v[i] = (uint8_t)(x >> 24); }
    return v;
}
static uint64_t numel_of(const std::vector<uint64_t>& d) {
    uint64_t n = 1; for (auto v : d) n *= v; return n;
}
static std::vector<uint8_t> payload_for(uint32_t type, uint64_t numel, uint32_t seed) {
    const size_t bs = ggml_blck_size(type), tb = ggml_type_size(type);
    const size_t nb = bs ? (size_t)(numel / bs) * tb : (size_t)numel * tb;
    return lcg_bytes(nb, seed);
}

// Write a complete GGUF file. `truncate_payload` cuts the last tensor short.
static bool write_gguf(const std::string& path, uint32_t version,
                       const std::vector<TensorDef>& tensors, bool truncate_payload) {
    W w;
    w.raw((const uint8_t*)"GGUF", 4);
    w.u32(version);
    w.u64(tensors.size());
    const int n_kv = 7;
    w.u64(n_kv);
    w.str("general.alignment"); w.u32(4); w.u32(32);
    w.str("tokenizer.chat_template"); w.u32(8); w.str("{{template}}");  // skipped KV
    w.str("qwen4exp.ple.layer_multipliers"); w.u32(9); w.u32(11); w.u64(3);
    w.i64(100); w.i64(200); w.i64(300);
    w.str("qwen4exp.ple.head_offsets"); w.u32(9); w.u32(11); w.u64(2);
    w.i64(0); w.i64(5000);
    w.str("qwen4exp.ple.head_vocab_sizes"); w.u32(9); w.u32(11); w.u64(2);
    w.i64(5000); w.i64(2500);
    w.str("some.float_kv"); w.u32(6); w.raw((const uint8_t*)"\x00\x00\x80\x3f", 4);
    w.str("some.double_array"); w.u32(9); w.u32(12); w.u64(1); w.u64(0);
    // tensor infos with relative offsets, 32-aligned
    std::vector<uint64_t> offs(tensors.size());
    uint64_t rel = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        rel = (rel + 31) & ~31ULL;
        offs[i] = rel;
        rel += tensors[i].payload.size();
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        w.str(t.name);
        w.u32((uint32_t)t.dims.size());
        for (auto d : t.dims) w.u64(d);
        w.u32(t.type); w.u64(offs[i]);
    }
    while (w.b.size() % 32) w.b.push_back(0);
    const size_t data_start = w.b.size();
    size_t total = 0;
    for (auto& t : tensors) total = std::max(total, (size_t)offs[&t - &tensors[0]] + t.payload.size());
    w.b.resize(data_start + total, 0);
    for (size_t i = 0; i < tensors.size(); ++i)
        std::memcpy(w.b.data() + data_start + offs[i], tensors[i].payload.data(), tensors[i].payload.size());
    if (truncate_payload && !tensors.empty()) w.b.resize(w.b.size() - 7);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(w.b.data(), 1, w.b.size(), f) == w.b.size();
    std::fclose(f);
    return ok;
}

// ---------------- synthetic fixture ----------------
static TrunkSpec tiny_spec() {
    TrunkSpec sp;
    sp.n_layers = 4; sp.hidden = 64; sp.vocab = 100; sp.experts = 4;
    sp.moe_inter = 32; sp.hc_low = 16; sp.ple_heads = 2;
    return sp;
}
// dims are GGUF order = reverse of C shape. Helper builds C{...} -> GGUF dims.
static TensorDef T(const std::string& name, std::vector<uint64_t> cshape, uint32_t type,
                   uint32_t seed, std::vector<uint8_t> payload = {}) {
    TensorDef t; t.name = name; t.type = type;
    t.dims.assign(cshape.rbegin(), cshape.rend());
    t.payload = payload.empty() ? payload_for(type, numel_of(cshape), seed) : payload;
    return t;
}

static std::vector<TensorDef> tiny_tensors() {
    TrunkSpec sp = tiny_spec();
    const uint64_t H = sp.hidden, HC = sp.hc_dim();
    std::vector<TensorDef> v;
    uint32_t s = 1000;
    // embed: F16 pattern for known F16->BF16 expectations (first 5 values)
    {
        std::vector<uint8_t> p((size_t)sp.vocab * H * 2);
        const uint16_t pat[5] = {0x3C00, 0x4000, 0xC000, 0x0000, 0x3800};  // 1, 2, -2, 0, .5 (F16 0.5=0x3800)
        for (size_t i = 0; i < p.size() / 2; ++i) {
            const uint16_t h = pat[i % 5];
            p[2 * i] = (uint8_t)h; p[2 * i + 1] = (uint8_t)(h >> 8);
        }
        v.push_back(T("token_embd.weight", {(uint64_t)sp.vocab, H}, GGML_TYPE_F16, s++, p));
    }
    v.push_back(T("output.weight", {(uint64_t)sp.vocab, H}, GGML_TYPE_Q8_0, s++));
    { const int64_t x[1] = {(int64_t)HC}; (void)x; }
    v.push_back(T("output_hc_norm.weight", {HC}, GGML_TYPE_F32, s++));
    v.push_back(T("output_hc_down.weight", {(uint64_t)sp.hc_low, HC}, GGML_TYPE_BF16, s++));
    v.push_back(T("output_hc_up.weight", {HC, (uint64_t)sp.hc_low}, GGML_TYPE_BF16, s++));
    v.push_back(T("blk.1.ple_key.weight", {HC, H}, GGML_TYPE_BF16, s++));
    v.push_back(T("blk.1.ple_value.weight", {H, H}, GGML_TYPE_BF16, s++));
    {   // ple.norm_key as BF16 -> expect F32 conversion to bits<<16
        std::vector<uint8_t> p((size_t)HC * 2, 0);
        auto set16 = [&](size_t i, uint16_t h) { p[2 * i] = (uint8_t)h; p[2 * i + 1] = (uint8_t)(h >> 8); };
        set16(0, 0x3F80); set16(1, 0xBF80); set16(2, 0x4000);
        v.push_back(T("blk.1.ple_norm_key.weight", {HC}, GGML_TYPE_BF16, s++, p));
    }
    v.push_back(T("blk.1.ple_norm_query.weight", {HC}, GGML_TYPE_F32, s++));
    v.push_back(T("blk.1.ple_norm_conv.weight", {HC}, GGML_TYPE_F32, s++));
    v.push_back(T("blk.1.ple_conv1d.weight", {HC, PLE_CONV_K}, GGML_TYPE_BF16, s++));
    for (int l = 0; l < sp.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const uint64_t down_rows = (uint64_t)(sp.hc_low + 4);
        v.push_back(T(b + "hc_attn_norm.weight", {HC}, GGML_TYPE_F32, s++));
        v.push_back(T(b + "hc_attn_down_inject.weight", {down_rows, HC}, GGML_TYPE_Q8_0, s++));
        v.push_back(T(b + "hc_attn_up.weight", {HC, (uint64_t)sp.hc_low}, GGML_TYPE_Q8_0, s++));
        v.push_back(T(b + "hc_ffn_norm.weight", {HC}, GGML_TYPE_F32, s++));
        v.push_back(T(b + "hc_ffn_down_inject.weight", {down_rows, HC}, GGML_TYPE_Q8_0, s++));
        v.push_back(T(b + "hc_ffn_up.weight", {HC, (uint64_t)sp.hc_low}, GGML_TYPE_Q8_0, s++));
        if (l % 4 != 3) {
            v.push_back(T(b + "attn_qkv_gate.weight", {(uint64_t)sp.qkvz_rows(), H}, GGML_TYPE_IQ3_XXS, s++));
            v.push_back(T(b + "ssm_beta_alpha.weight", {64, H}, GGML_TYPE_F16, s++));
            v.push_back(T(b + "ssm_conv1d.weight", {HC, GDN_CONV_K}, GGML_TYPE_F32, s++));
            v.push_back(T(b + "ssm_a", {(uint64_t)GDN_NUM_V_HEADS}, GGML_TYPE_F32, s++));
            v.push_back(T(b + "ssm_dt.bias", {(uint64_t)GDN_NUM_V_HEADS}, GGML_TYPE_F32, s++));
            v.push_back(T(b + "ssm_norm.weight", {(uint64_t)GDN_HEAD_DIM}, GGML_TYPE_F32, s++));
            v.push_back(T(b + "ssm_out.weight", {H, (uint64_t)sp.v_dim()}, GGML_TYPE_Q6_K, s++));
        } else {
            v.push_back(T(b + "attn_q.weight", {4 * H, H}, GGML_TYPE_Q4_K, s++));
            v.push_back(T(b + "attn_k.weight", {(uint64_t)sp.kv_dim(), H}, GGML_TYPE_BF16, s++));
            v.push_back(T(b + "attn_v.weight", {(uint64_t)sp.kv_dim(), H}, GGML_TYPE_BF16, s++));
            v.push_back(T(b + "attn_q_norm.weight", {(uint64_t)ATTN_HEAD_DIM}, GGML_TYPE_F32, s++));
            v.push_back(T(b + "attn_k_norm.weight", {(uint64_t)ATTN_HEAD_DIM}, GGML_TYPE_F32, s++));
            v.push_back(T(b + "attn_output.weight", {H, 2 * H}, GGML_TYPE_Q5_K, s++));
            v.push_back(T(b + "indexer.q_proj.weight", {(uint64_t)(IDX_Q_HEADS * IDX_HEAD_DIM), H}, GGML_TYPE_BF16, s++));
            {   // indexer.k as Q8_0 with known blocks: d=1.0 (f16 0x3C00), qs = i-16 repeating
                std::vector<uint8_t> p;
                const uint64_t nblocks = (IDX_HEAD_DIM * H) / 32;
                for (uint64_t bl = 0; bl < nblocks; ++bl) {
                    p.push_back(0x00); p.push_back(0x3C);
                    for (int i = 0; i < 32; ++i) p.push_back((uint8_t)(int8_t)(i - 16));
                }
                v.push_back(T(b + "indexer.k_proj.weight", {(uint64_t)IDX_HEAD_DIM, H}, GGML_TYPE_Q8_0, s++, p));
            }
            v.push_back(T(b + "indexer.q_norm.weight", {(uint64_t)IDX_HEAD_DIM}, GGML_TYPE_F32, s++));
            v.push_back(T(b + "indexer.k_norm.weight", {(uint64_t)IDX_HEAD_DIM}, GGML_TYPE_F32, s++));
        }
        v.push_back(T(b + "ffn_gate_inp.weight", {(uint64_t)sp.experts, H}, GGML_TYPE_F32, s++));
        v.push_back(T(b + "ffn_gate_inp_shexp.weight", {H}, GGML_TYPE_F32, s++));
        v.push_back(T(b + "ffn_gate_shexp.weight", {(uint64_t)sp.moe_inter, H}, GGML_TYPE_Q8_0, s++));
        v.push_back(T(b + "ffn_up_shexp.weight", {(uint64_t)sp.moe_inter, H}, GGML_TYPE_Q8_0, s++));
        v.push_back(T(b + "ffn_down_shexp.weight", {H, (uint64_t)sp.moe_inter}, GGML_TYPE_Q8_0, s++));
        v.push_back(T(b + "ffn_gate_exps.weight", {(uint64_t)sp.experts, (uint64_t)sp.moe_inter, H}, GGML_TYPE_IQ3_XXS, s++));
        v.push_back(T(b + "ffn_up_exps.weight", {(uint64_t)sp.experts, (uint64_t)sp.moe_inter, H}, GGML_TYPE_IQ3_XXS, s++));
        v.push_back(T(b + "ffn_down_exps.weight", {(uint64_t)sp.experts, H, (uint64_t)sp.moe_inter}, GGML_TYPE_IQ2_S, s++));
    }
    // Stripped MTP-tier tensor: must be ignored by the trunk manifest.
    v.push_back(T("blk.40.ffn_gate_exps.weight", {1, 32, 64}, GGML_TYPE_IQ3_XXS, s++));
    return v;
}

static const TensorDef* find_tensor(const std::vector<TensorDef>& v, const std::string& n) {
    for (auto& t : v) if (t.name == n) return &t;
    return nullptr;
}

static int synthetic_main() {
    f16_checks();
    TempFixtureDir tmp;
    if (!tmp.ok) { std::fprintf(stderr, "FAIL: cannot create temp fixture dir\n"); return 1; }
    const std::string path = tmp.file("synth.gguf");
    const auto tensors = tiny_tensors();
    if (!write_gguf(path, 3, tensors, false)) { std::fprintf(stderr, "FAIL: cannot write fixture\n"); return 1; }

    TrunkReader r;
    std::string err;
    if (!r.open_with_spec(tiny_spec(), path, err)) {
        std::fprintf(stderr, "FAIL: open_with_spec: %s\n", err.c_str()); return 1;
    }
    auto rd = [&](const std::string& name) {
        const Entry* e = r.find(name);
        if (!e) { CHECK(false, ("missing entry " + name).c_str()); return std::vector<uint8_t>(); }
        std::vector<uint8_t> buf((size_t)e->nbytes);
        std::string e2;
        if (!r.read_entry(*e, buf.data(), e2)) { CHECK(false, ("read " + name + ": " + e2).c_str()); return buf; }
        return buf;
    };

    // Manifest shape sanity for a couple of entries.
    const Entry* emb = r.find("embed_tokens");
    CHECK(emb && emb->ggml_type == GGML_TYPE_BF16 && emb->ndim == 2 && emb->shape[0] == 100 && emb->shape[1] == 64,
          "embed_tokens manifest");

    // F16 -> BF16 with known values.
    {
        const auto buf = rd("embed_tokens");
        const uint16_t expect[5] = {0x3F80, 0x4000, 0xC000, 0x0000, 0x3F00};  // 1,2,-2,0,.5 (BF16 0.5=0x3F00)
        bool ok = buf.size() >= 10;
        for (int i = 0; ok && i < 5; ++i) {
            const uint16_t got = (uint16_t)(buf[2 * i] | (buf[2 * i + 1] << 8));
            ok = got == expect[i];
        }
        CHECK(ok, "F16->BF16 values");
        // full-buffer check against independently converted source payload
        const TensorDef* src = find_tensor(tensors, "token_embd.weight");
        bool full = src && buf.size() == src->payload.size();
        for (size_t i = 0; full && i + 1 < src->payload.size(); i += 2) {
            const uint16_t h = (uint16_t)(src->payload[i] | (src->payload[i + 1] << 8));
            const float f = gguf_trunk::f16_to_f32(h);
            const uint16_t want = gguf_trunk::f32_to_bf16(f);
            const uint16_t got = (uint16_t)(buf[i] | (buf[i + 1] << 8));
            full = got == want;
        }
        CHECK(full, "F16->BF16 full buffer");
    }
    // Raw pass-through: lm_head bytes identical to GGUF payload.
    {
        const auto buf = rd("lm_head");
        const TensorDef* src = find_tensor(tensors, "output.weight");
        CHECK(src && buf == src->payload, "lm_head raw pass-through");
    }
    // BF16 -> F32 conversion (ple.norm_key).
    {
        const auto buf = rd("ple.norm_key");
        bool ok = buf.size() == (size_t)(tiny_spec().hc_dim() * 4);
        auto f32at = [&](size_t i) { float f; std::memcpy(&f, buf.data() + 4 * i, 4); return f; };
        ok = ok && f32at(0) == 1.0f && f32at(1) == -1.0f && f32at(2) == 2.0f && f32at(3) == 0.0f;
        CHECK(ok, "BF16->F32 conversion");
    }
    // PLE arrays from KV.
    {
        auto m = rd("ple.multipliers"); auto o = rd("ple.offsets"); auto vs = rd("ple.vocab_sizes");
        auto at = [](const std::vector<uint8_t>& b, size_t i) { int64_t v; std::memcpy(&v, b.data() + 8 * i, 8); return v; };
        CHECK(m.size() == 24 && at(m, 0) == 100 && at(m, 1) == 200 && at(m, 2) == 300, "ple.multipliers values");
        CHECK(o.size() == 16 && at(o, 0) == 0 && at(o, 1) == 5000, "ple.offsets values");
        CHECK(vs.size() == 16 && at(vs, 0) == 5000 && at(vs, 1) == 2500, "ple.vocab_sizes values");
    }
    // Indexer concat: q raw BF16 prefix + k Q8_0 dequantized to BF16.
    {
        const auto buf = rd("L3.attn.idx_qk");
        const TensorDef* q = find_tensor(tensors, "blk.3.indexer.q_proj.weight");
        const size_t qbytes = q ? q->payload.size() : 0;
        bool ok = q && buf.size() == qbytes + (size_t)IDX_HEAD_DIM * 64 * 2;
        ok = ok && std::memcmp(buf.data(), q->payload.data(), qbytes) == 0;
        // first k block: qs = -16..15, d=1 -> bf16 of those integers
        for (int i = 0; ok && i < 32; ++i) {
            const float f = (float)(i - 16);
            uint32_t bits; std::memcpy(&bits, &f, 4);
            const uint16_t want = (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
            const uint16_t got = (uint16_t)(buf[qbytes + 2 * i] | (buf[qbytes + 2 * i + 1] << 8));
            ok = got == want;
        }
        CHECK(ok, "indexer concat + Q8_0 dequant->BF16");
    }
    // MoE meta + blobs geometry and zero padding.
    {
        const auto meta = rd("L0.moe.meta");
        const TensorDef* g = find_tensor(tensors, "blk.0.ffn_gate_exps.weight");
        const TensorDef* d = find_tensor(tensors, "blk.0.ffn_down_exps.weight");
        const uint64_t ge = g->payload.size() / 4, de = d->payload.size() / 4;
        const uint64_t up_off = (ge + 63) & ~63ULL;
        const uint64_t dn_off = (up_off + ge + 63) & ~63ULL;  // ue_sz == ge_sz here
        const uint64_t blob = (dn_off + de + 63) & ~63ULL;
        bool ok = meta.size() == 56;
        auto at = [&](size_t i) { int64_t v; std::memcpy(&v, meta.data() + 8 * i, 8); return v; };
        ok = ok && at(0) == GGML_TYPE_IQ3_XXS && at(1) == GGML_TYPE_IQ2_S;
        ok = ok && at(2) == (int64_t)(ge / 32) && at(3) == (int64_t)(de / 64);
        ok = ok && at(4) == (int64_t)up_off && at(5) == (int64_t)dn_off && at(6) == (int64_t)blob;
        CHECK(ok, "moe.meta values");
        // Read blobs into a sentinel-filled buffer: proves the reader itself
        // zeroes padding (a zero-initialized rd() buffer would pass vacuously).
        std::vector<uint8_t> bl;
        {
            const Entry* be = r.find("L0.moe.blobs");
            bl.assign((size_t)be->nbytes, 0xAB);
            std::string e2;
            CHECK(r.read_entry(*be, bl.data(), e2), "moe.blobs sentinel read");
        }
        const TensorDef* u = find_tensor(tensors, "blk.0.ffn_up_exps.weight");
        bool bok = bl.size() == 4 * blob;
        for (int e = 0; bok && e < 4; ++e) {
            const uint8_t* bptr = bl.data() + (size_t)e * blob;
            bok = bok && std::memcmp(bptr, g->payload.data() + e * ge, (size_t)ge) == 0;
            bok = bok && std::memcmp(bptr + up_off, u->payload.data() + e * ge, (size_t)ge) == 0;
            bok = bok && std::memcmp(bptr + dn_off, d->payload.data() + e * de, (size_t)de) == 0;
            for (uint64_t i = ge; bok && i < up_off; ++i) bok = bptr[i] == 0;
            for (uint64_t i = up_off + ge; bok && i < dn_off; ++i) bok = bptr[i] == 0;
            for (uint64_t i = dn_off + de; bok && i < blob; ++i) bok = bptr[i] == 0;
        }
        CHECK(bok, "moe.blobs combine + zero padding");
    }
    // Stripped tier must not appear in the manifest.
    CHECK(r.find("L40.moe.blobs") == nullptr, "blk.40 stripped");
    r.close();

    // --- rejection cases ---
    {
        TrunkReader r2; std::string e2;
        write_gguf(path, 2, tensors, false);
        CHECK(!r2.open_with_spec(tiny_spec(), path, e2), "reject GGUF v2");
        write_gguf(path, 3, tensors, true);
        CHECK(!r2.open_with_spec(tiny_spec(), path, e2), "reject truncated payload");
        auto bad = tensors;
        for (auto& t : bad) if (t.name == "output.weight") t.dims = {64, 999};  // wrong vocab
        write_gguf(path, 3, bad, false);
        CHECK(!r2.open_with_spec(tiny_spec(), path, e2), "reject shape mismatch");
        auto bad2 = tensors;
        for (auto& t : bad2) if (t.name == "blk.0.ffn_gate_exps.weight") t.type = GGML_TYPE_Q2_K;
        write_gguf(path, 3, bad2, false);
        CHECK(!r2.open_with_spec(tiny_spec(), path, e2), "reject unsupported MoE type");
    }

    // --- split-shard naming: bare filename must not double-open itself ---
    // (old code built "./<same>" candidates and compared strings: duplicate
    // tensors across shards). Two tiny shards split the tensor list; opens
    // via bare name and absolute path must both succeed.
    {
        const auto all = tiny_tensors();
        const size_t half = all.size() / 2;
        std::vector<TensorDef> s1(all.begin(), all.begin() + (long)half);
        std::vector<TensorDef> s2(all.begin() + (long)half, all.end());
        const std::string p1 = tmp.file("tiny-00001-of-00002.gguf");
        const std::string p2 = tmp.file("tiny-00002-of-00002.gguf");
        CHECK(write_gguf(p1, 3, s1, false), "write split shard 1");
        CHECK(write_gguf(p2, 3, s2, false), "write split shard 2");
        TrunkReader rs; std::string es;
        CHECK(rs.open_with_spec(tiny_spec(), p1, es), "open split shard 1 (abs path)");
        if (rs.is_open()) {
            const Entry* be = rs.find("L0.moe.blobs");
            CHECK(be != nullptr, "split manifest has moe blobs");
            if (be) {
                std::vector<uint8_t> buf((size_t)be->nbytes, 0xCD);
                CHECK(rs.read_entry(*be, buf.data(), es), "split moe read");
            }
        }
        rs.close();
        // Bare filename: chdir into the fixture dir, open without any separator.
        {
            std::error_code ec;
            const fs::path oldcwd = fs::current_path(ec);
            CHECK(!ec, "current_path for restore");
            fs::current_path(tmp.dir, ec);
            CHECK(!ec, "chdir split dir");
            if (!ec) {
                TrunkReader rb; std::string eb;
                CHECK(rb.open_with_spec(tiny_spec(), "tiny-00001-of-00002.gguf", eb),
                      "open split via bare filename (no ./ re-open)");
                rb.close();
                std::error_code ec2;
                fs::current_path(oldcwd, ec2);
                CHECK(!ec2, "chdir back");
            }
        }
#ifdef _WIN32
        // Backslash-separated path must resolve to the same shard files.
        {
            TrunkReader rw; std::string ew;
            std::string win = p1;
            std::replace(win.begin(), win.end(), '/', '\\');
            CHECK(rw.open_with_spec(tiny_spec(), win, ew),
                  "open split via backslash path");
            rw.close();
        }
#endif
    }

    std::printf("synthetic: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}

// ---------------- real-file mode ----------------
static int real_main(const char* gguf_path, const char* q4iq_path) {
    TrunkReader r;
    std::string err;
    if (!r.open(gguf_path, err)) { std::fprintf(stderr, "FAIL: open %s: %s\n", gguf_path, err.c_str()); return 1; }
    std::printf("entries: %zu\n", r.entries.size());

    FILE* qf = nullptr;
    std::unordered_map<std::string, Q4IQTensorEntry> ref;
    if (q4iq_path) {
        qf = std::fopen(q4iq_path, "rb");
        if (!qf) { std::fprintf(stderr, "FAIL: open q4iq %s\n", q4iq_path); return 1; }
        Q4IQHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, qf) != 1 || hdr.magic != Q4IQ_MAGIC) {
            std::fprintf(stderr, "FAIL: bad q4iq header\n"); return 1;
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (std::fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, qf) != hdr.n_tensors) {
            std::fprintf(stderr, "FAIL: truncated q4iq table\n"); return 1;
        }
        for (auto& e : ents) ref[std::string(e.name)] = e;
    }

    size_t compared = 0;
    std::vector<uint8_t> buf;
    for (const auto& e : r.entries) {
        if (buf.size() < e.nbytes) buf.resize((size_t)e.nbytes);
        std::string e2;
        if (!r.read_entry(e, buf.data(), e2)) {
            std::fprintf(stderr, "FAIL: read %s: %s\n", e.name.c_str(), e2.c_str()); ++g_fail; continue;
        }
        if (qf) {
            auto it = ref.find(e.name);
            if (it == ref.end()) { std::fprintf(stderr, "FAIL: %s missing in reference\n", e.name.c_str()); ++g_fail; continue; }
            const auto& re = it->second;
            bool ok = re.ggml_type == e.ggml_type && re.ndim == e.ndim && re.nbytes == e.nbytes;
            for (int i = 0; ok && i < (int)e.ndim; ++i) ok = re.shape[i] == e.shape[i];
            if (!ok) { std::fprintf(stderr, "FAIL: %s header mismatch vs reference\n", e.name.c_str()); ++g_fail; continue; }
            std::vector<uint8_t> rbuf((size_t)re.nbytes);
            if (seek64_test(qf, (int64_t)re.offset) != 0 ||
                std::fread(rbuf.data(), 1, rbuf.size(), qf) != rbuf.size()) {
                std::fprintf(stderr, "FAIL: reference read %s\n", e.name.c_str()); ++g_fail; continue;
            }
            if (std::memcmp(buf.data(), rbuf.data(), (size_t)e.nbytes) != 0) {
                std::fprintf(stderr, "FAIL: %s bytes differ from reference\n", e.name.c_str()); ++g_fail; continue;
            }
            ++compared;
        }
    }
    if (qf) std::fclose(qf);
    std::printf("real mode: %s (%zu entries %s, %d failures)\n",
                g_fail ? "FAILED" : "OK", r.entries.size(),
                q4iq_path ? ("byte-compared " + std::to_string(compared)).c_str() : "read",
                g_fail);
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc >= 2) return real_main(argv[1], argc >= 3 ? argv[2] : nullptr);
    return synthetic_main();
}
