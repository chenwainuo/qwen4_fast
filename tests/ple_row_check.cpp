// ple_row_check.cpp — CPU-only PLE table validation (runs with NO GPU and while the
// production service is up). Validates csrc/ple_table_iq.hpp against the independent
// Python golden reference (tools/ple_row_golden.py):
//   1. GGUF parse + malformed-input rejection (magic/name/dims/type/rows/truncation)
//   2. Golden row resolution: linear + tree (TreeSpec ple_prev) sequences
//   3. Golden decode parity: f32-bit-exact IQ4_NL / Q8_0 / BF16 row dequant
//   4. O_DIRECT reader vs buffered pread: byte-identical rows incl. block-boundary rows
//
// Build+run via tests/run_ple_row_check.sh (writes fixtures with the Python tool first).
#include "csrc/ple_table_iq.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace q4iq;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what.c_str()); ++g_fail; }
}

static std::string fx(const std::string& dir, const std::string& name) { return dir + "/" + name; }

// --- tiny line-based golden parser -----------------------------------------
struct Golden {
    std::string gguf;
    uint32_t fmt = 0;
    uint64_t rows = 0;
    std::vector<int64_t> mult, offs, vsz, prev2, seq, rowsout, trows;
    std::vector<std::pair<int8_t, int8_t>> treeprev;
    struct Sample { int tok = 0, head = 0; float vals[PLE_HEAD_DIM] = {}; };
    std::vector<Sample> samples;
};

static std::vector<int64_t> parse_ints(const char* line, const char* tag) {
    std::vector<int64_t> out;
    const char* p = line + strlen(tag);
    long long v;
    int adv;
    while (sscanf(p, "%lld%n", &v, &adv) == 1) { out.push_back(v); p += adv; }
    return out;
}

static bool load_golden(const std::string& path, Golden& g) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return false;
    char line[1 << 16], tok[32], buf[256];
    int nvals_pending = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "%31s", tok) != 1) continue;
        if (!strcmp(tok, "GGUF")) { sscanf(line, "%*s %255s", buf); g.gguf = buf; }
        else if (!strcmp(tok, "FMT")) sscanf(line, "%*s %u", &g.fmt);
        else if (!strcmp(tok, "ROWS")) { unsigned long long r; sscanf(line, "%*s %llu", &r); g.rows = r; }
        else if (!strcmp(tok, "MULT")) g.mult = parse_ints(line, "MULT");
        else if (!strcmp(tok, "PREV2")) g.prev2 = parse_ints(line, "PREV2");
        else if (!strcmp(tok, "OFFS")) g.offs = parse_ints(line, "OFFS");
        else if (!strcmp(tok, "VSZ")) g.vsz = parse_ints(line, "VSZ");
        else if (!strcmp(tok, "SEQ")) g.seq = parse_ints(line, "SEQ");
        else if (!strcmp(tok, "ROWSOUT")) g.rowsout = parse_ints(line, "ROWSOUT");
        else if (!strcmp(tok, "TREEROWS")) g.trows = parse_ints(line, "TREEROWS");
        else if (!strcmp(tok, "TREEPREV")) {
            g.treeprev.clear();
            const char* p = line + 8;
            int a, b, adv;
            while (sscanf(p, "%d,%d%n", &a, &b, &adv) == 2) { g.treeprev.push_back({(int8_t)a, (int8_t)b}); p += adv; }
        } else if (!strcmp(tok, "VALS")) {
            sscanf(line, "%*s %d", &nvals_pending);
            g.samples.clear();
        } else if (!strcmp(tok, "S") && (int)g.samples.size() < nvals_pending) {
            Golden::Sample smp;
            const char* p = line + 1;
            int adv;
            if (sscanf(p, "%d %d%n", &smp.tok, &smp.head, &adv) != 2) continue;
            p += adv;
            for (int d = 0; d < PLE_HEAD_DIM; ++d) {
                unsigned bits;
                if (sscanf(p, "%x%n", &bits, &adv) != 1) break;
                p += adv;
                memcpy(&smp.vals[d], &bits, 4);
            }
            g.samples.push_back(smp);
        }
    }
    fclose(f);
    return !g.gguf.empty() && !g.seq.empty() && !g.rowsout.empty();
}

int main(int argc, char** argv) {
    std::string dir = (argc > 1) ? argv[1] : "tests/ple_fixtures";

    // ---- 1. malformed-input rejection -------------------------------------
    {
        PleGgufInfo info;
        check(ple_parse_gguf(fx(dir, "synth_IQ4_NL.gguf"), info, true), "parse valid IQ4_NL");
        check(info.ggml_type == GGML_TYPE_IQ4_NL && info.ne0 == PLE_HEAD_DIM && info.rows == 4096 &&
              info.row_bytes == 72 && info.tensor_name == "per_layer_token_embd.weight",
              "IQ4_NL parse fields");

        std::string src;
        {
            FILE* f = fopen(fx(dir, "synth_IQ4_NL.gguf").c_str(), "rb");
            if (!f) { fprintf(stderr, "FAIL: fixture missing (run tests/run_ple_row_check.sh)\n"); return 2; }
            fseeko(f, 0, SEEK_END);
            size_t sz = (size_t)ftello(f);
            fseeko(f, 0, SEEK_SET);
            src.resize(sz);
            if (fread(&src[0], 1, sz, f) != sz) { fprintf(stderr, "fixture read failed\n"); return 2; }
            fclose(f);
        }
        const size_t name_pos = src.find("per_layer_token_embd.weight");
        const size_t align_pos = src.find("general.alignment");
        if (name_pos == std::string::npos || align_pos == std::string::npos) return 2;
        const size_t ne0_pos = name_pos + strlen("per_layer_token_embd.weight") + sizeof(uint32_t);
        const size_t type_pos = ne0_pos + 2 * sizeof(uint64_t);
        const size_t offset_pos = type_pos + sizeof(uint32_t);
        const size_t align_value_pos = align_pos + strlen("general.alignment") + sizeof(uint32_t);

        struct Mut { const char* name; int kind; };
        const Mut muts[] = {
            {"bad_magic.gguf", 0}, {"bad_name.gguf", 1}, {"bad_type.gguf", 2},
            {"bad_ne0.gguf", 3}, {"trunc.gguf", 4}, {"bad_alignment.gguf", 5},
            {"unaligned_offset.gguf", 6}, {"overflow_offset.gguf", 7}, {"overflow_rows.gguf", 8},
        };
        for (const auto& m : muts) {
            std::string mut = src;
            if (m.kind == 0) mut[0] = 'X';
            else if (m.kind == 1) mut[name_pos] = 'X';
            else if (m.kind == 2) mut[type_pos] = 99;
            else if (m.kind == 3) mut[ne0_pos] = 127;
            else if (m.kind == 4) mut.resize(mut.size() - 128);
            else if (m.kind == 5) mut[align_value_pos] = 0;
            else if (m.kind == 6) mut[offset_pos] = 1;
            else {
                // Values that could wrap either data_start + offset or rows * row_bytes.
                uint64_t value = m.kind == 7 ? UINT64_MAX - 31 : uint64_t{1} << 61;
                memcpy(&mut[m.kind == 7 ? offset_pos : ne0_pos + sizeof(uint64_t)], &value, sizeof(value));
            }
            std::string p2 = fx(dir, m.name);
            FILE* f = fopen(p2.c_str(), "wb");
            fwrite(mut.data(), 1, mut.size(), f);
            fclose(f);
            PleGgufInfo bad;
            check(!ple_parse_gguf(p2, bad, true) && !bad.err.empty(), std::string("reject malformed: ") + m.name);
            remove(p2.c_str());
        }

        // Deeply nested array-of-array metadata must be rejected, not recurse
        // until stack overflow. Build a minimal GGUF by hand: GGUF magic,
        // version 3, 0 tensors, 1 kv pair whose value is an array nested
        // `depth` levels deep (each level: elem type 9 = array of array,
        // count 1), innermost element type 4 (uint32) with one value.
        {
            auto w32 = [](std::string& b, uint32_t v) { b.append((char*)&v, 4); };
            auto w64 = [](std::string& b, uint64_t v) { b.append((char*)&v, 8); };
            auto build = [&](int depth) {
                std::string b = "GGUF";
                w32(b, 3); w64(b, 1); w64(b, 1);          // version, 1 tensor, 1 kv
                w64(b, 1); b += 'k';                       // key "k"
                w32(b, 9);                                 // value type: array
                for (int i = 0; i < depth; ++i) { w32(b, 9); w64(b, 1); }
                w32(b, 4); w64(b, 1);                      // innermost: array of uint32, count 1
                w32(b, 42);                                // the value
                // minimal tensor descriptor so parse reaches end-of-input cleanly
                w64(b, 1); b += 't';                       // name "t"
                w32(b, 0);                                 // ndims = 0
                w32(b, 0);                                 // type F32
                w64(b, 0);                                 // offset 0
                // pad to general.alignment (32) and append 32 bytes of tensor
                // data so the data-offset extent check passes
                while (b.size() % 32) b += '\0';
                b.append(32, '\0');
                return b;
            };
            for (int depth : {1, 4, 15}) {
                const std::string blob = build(depth);
                const std::string p2 = fx(dir, "nested_array_ok.gguf");
                FILE* f = fopen(p2.c_str(), "wb");
                fwrite(blob.data(), 1, blob.size(), f);
                fclose(f);
                PleGgufInfo info;
                const bool ok = ple_parse_gguf(p2, info, false);
                check(ok, "accept shallow nested array depth=" + std::to_string(depth) +
                      (ok ? "" : " (" + info.err + ")"));
                remove(p2.c_str());
            }
            for (int depth : {17, 100, 10000}) {
                const std::string blob = build(depth);
                const std::string p2 = fx(dir, "nested_array_deep.gguf");
                FILE* f = fopen(p2.c_str(), "wb");
                fwrite(blob.data(), 1, blob.size(), f);
                fclose(f);
                PleGgufInfo info;
                const bool accepted = ple_parse_gguf(p2, info, false);
                check(!accepted && info.err.find("nesting too deep") != std::string::npos,
                      "reject deep nested array depth=" + std::to_string(depth) +
                      (accepted ? " (accepted)" : " (" + info.err + ")"));
                remove(p2.c_str());
            }
        }
    }

    struct ValidLayout { const char* file; uint64_t offset; };
    for (auto layout : {ValidLayout{"two_tensors.gguf", 256}, ValidLayout{"two_adjacent_reversed.gguf", 1344}}) {
        const auto path = fx(dir, layout.file);
        PleGgufInfo info;
        check(ple_parse_gguf(path, info, true), std::string("parse adjacent tensors: ") + layout.file);
        check(info.data_off == layout.offset && info.rows == 1 && info.row_bytes == 256,
              std::string(layout.file) + " absolute offset and row shape (offset " + std::to_string(info.data_off) + ")");
        uint16_t row[PLE_HEAD_DIM]{};
        FILE* f = fopen(path.c_str(), "rb");
        bool read_ok = f && fseeko(f, (int64_t)info.data_off, SEEK_SET) == 0 &&
                       fread(row, sizeof(row[0]), PLE_HEAD_DIM, f) == PLE_HEAD_DIM;
        if (f) fclose(f);
        for (int i = 0; i < PLE_HEAD_DIM; ++i) read_ok &= row[i] == 0x3F80 + i;
        check(read_ok, std::string(layout.file) + " first tensor row bytes");
        if (read_ok) printf("Read adjacent tensors in %s at offset %llu\n", layout.file, (unsigned long long)info.data_off);
    }
    struct InvalidLayout { const char* file; const char* error; };
    for (auto layout : {InvalidLayout{"two_overlap_start.gguf", "overlaps PLE"},
                        InvalidLayout{"two_overlap_from_before.gguf", "overlaps PLE"},
                        InvalidLayout{"two_unknown_extent.gguf", "cannot determine GGUF tensor extent"},
                        InvalidLayout{"two_bad_block_width.gguf", "cannot determine GGUF tensor extent"},
                        InvalidLayout{"two_overflow_extent.gguf", "exceeds GGUF file extent"}}) {
        PleGgufInfo info;
        const bool accepted = ple_parse_gguf(fx(dir, layout.file), info, true);
        check(!accepted && info.err.find(layout.error) != std::string::npos,
              std::string("reject ") + layout.file + (accepted ? " (accepted)" : " (" + info.err + ")"));
        if (!accepted) printf("Rejected %s: %s\n", layout.file, info.err.c_str());
    }

    // ---- 2/3/4. golden parity + O_DIRECT per format ------------------------
    const char* fmts[3] = {"IQ4_NL", "Q8_0", "BF16"};
    for (int fi = 0; fi < 3; ++fi) {
        Golden g;
        if (!load_golden(fx(dir, std::string("golden_") + fmts[fi] + ".txt"), g)) {
            check(false, std::string("load golden ") + fmts[fi]);
            continue;
        }
        PleGgufInfo info;
        check(ple_parse_gguf(fx(dir, g.gguf), info, true), std::string("parse ") + fmts[fi]);
        check((uint32_t)g.fmt == ple_fmt_of_type(info.ggml_type), std::string("fmt id ") + fmts[fi]);

        // row resolution (linear)
        std::vector<int64_t> rows((size_t)g.seq.size() * PLE_NUM_HEADS);
        ple_resolve_rows(g.seq.data(), (int)g.seq.size(), g.prev2.data(), nullptr,
                         g.mult.data(), g.offs.data(), g.vsz.data(), rows.data());
        check(rows == g.rowsout, std::string("linear row resolution ") + fmts[fi]);

        // row resolution (tree indirection via TreeSpec ple_prev)
        if (!g.treeprev.empty() && !g.trows.empty()) {
            TreeSpecIQ ts;
            memset(&ts, 0, sizeof(ts));
            ts.is_linear = 0;
            for (size_t b = 0; b < g.treeprev.size() && b < 8; ++b) {
                ts.ple_prev[b][0] = g.treeprev[b].first;   // [b][0] = t-2 source
                ts.ple_prev[b][1] = g.treeprev[b].second;  // [b][1] = t-1 source
            }
            std::vector<int64_t> trows((size_t)g.treeprev.size() * PLE_NUM_HEADS);
            ple_resolve_rows(g.seq.data(), (int)g.treeprev.size(), g.prev2.data(), &ts,
                             g.mult.data(), g.offs.data(), g.vsz.data(), trows.data());
            check(trows == g.trows, std::string("tree row resolution ") + fmts[fi]);
        }

        // decode parity: golden samples are (token, head) pairs; row = rowsout[tok*16+head]
        std::vector<uint8_t> row(info.row_bytes);
        FILE* rf = fopen(fx(dir, g.gguf).c_str(), "rb");
        for (const auto& s : g.samples) {
            int64_t r = g.rowsout[(size_t)s.tok * PLE_NUM_HEADS + s.head];
            fseeko(rf, (int64_t)(info.data_off + (uint64_t)r * info.row_bytes), SEEK_SET);
            if (fread(row.data(), 1, info.row_bytes, rf) != info.row_bytes) { check(false, "row read"); break; }
            float out128[PLE_HEAD_DIM];
            ple_dequant_row_cpu(g.fmt, row.data(), out128);
            bool same = true;
            for (int d = 0; d < PLE_HEAD_DIM; ++d) {
                if (std::isnan(out128[d]) && std::isnan(s.vals[d])) continue;
                if (memcmp(&out128[d], &s.vals[d], sizeof(float)) != 0) { same = false; break; }
            }
            check(same, std::string("decode parity ") + fmts[fi] +
                  " tok=" + std::to_string(s.tok) + " head=" + std::to_string(s.head));
        }
        fclose(rf);

#if defined(__linux__)
        // O_DIRECT rows byte-identical to buffered pread (rows 0,1,2,tail + block-boundary rows)
        PleDirect pd;
        std::string err;
        if (!pd.open(fx(dir, g.gguf), info, err)) {
            if (err.find("O_DIRECT") != std::string::npos)
                printf("SKIP direct-vs-buffered (%s): O_DIRECT unsupported here\n", err.c_str());
            else
                check(false, std::string("direct open: ") + err);
        } else {
            std::vector<int64_t> probe{0, 1, 2, (int64_t)info.rows - 2, (int64_t)info.rows - 1};
            size_t crossings = 0;
            int64_t crossing_row = -1;
            for (uint64_t off = pd.alg; off < info.data_off + info.table_bytes; off += pd.alg) {
                if (off > info.data_off && (off - info.data_off) % info.row_bytes != 0) {
                    const int64_t r = (int64_t)((off - info.data_off) / info.row_bytes);
                    probe.push_back(r);
                    if (crossing_row < 0) crossing_row = r;
                    ++crossings;
                }
            }
            const uint64_t last_row_off = info.data_off + (info.rows - 1) * info.row_bytes;
            check(crossings > 0, std::string("fixture crosses read blocks ") + fmts[fi]);
            check(info.file_size % pd.alg && last_row_off + info.row_bytes > info.file_size / pd.alg * pd.alg,
                  std::string("fixture reads EOF tail ") + fmts[fi]);
            std::sort(probe.begin(), probe.end());
            probe.erase(std::unique(probe.begin(), probe.end()), probe.end());

            std::vector<uint8_t> staged((size_t)probe.size() * info.row_bytes);
            std::vector<uint8_t> direct_ref;
            if (!pd.read_rows(probe.data(), probe.size(), staged.data(), err)) {
                check(false, std::string("direct read_rows: ") + err);
            } else {
                std::vector<uint8_t> ref(staged.size());
                FILE* bf = fopen(fx(dir, g.gguf).c_str(), "rb");
                for (size_t i = 0; i < probe.size(); ++i) {
                    fseeko(bf, (int64_t)(info.data_off + (uint64_t)probe[i] * info.row_bytes), SEEK_SET);
                    if (fread(ref.data() + i * info.row_bytes, 1, info.row_bytes, bf) != info.row_bytes)
                        { check(false, "buffered row read"); break; }
                }
                fclose(bf);
                const bool identical = staged == ref;
                check(identical, std::string("direct-vs-buffered row bytes ") + fmts[fi]);
                if (identical) direct_ref = staged;
                if (g.fmt == PLE_FMT_BF16) {
                    // Alternate >256 distinct blocks with single-row reads on the same pool.
                    for (int pass = 0; pass < 12; ++pass) {
                        size_t count = pass % 2 ? probe.size() : 1;
                        std::fill(staged.begin(), staged.end(), 0xa5);
                        check(pd.read_rows(probe.data(), count, staged.data(), err) &&
                              !memcmp(staged.data(), ref.data(), count * info.row_bytes),
                              "bulk/small pool transition");
                    }
                }
                if (identical) printf("%s direct reads: %zu rows including %zu crossings and EOF tail, block=%u\n",
                                      fmts[fi], probe.size(), crossings, pd.alg);
            }
            pd.close();

            // Bounded row cache: cold/warm byte identity, all-hit accounting, and
            // eviction with a tiny capacity (crossing rows included in probe).
            PleReadStats stats;
            PleDirect cd;
            cd.stats = &stats;
            if (cd.open(fx(dir, g.gguf), info, err)) {
                check(!cd.set_row_cache(PLE_DIRECT_CACHE_MAX + 1, err),
                      std::string("reject excessive row cache ") + fmts[fi]);
                check(cd.set_row_cache(probe.size(), err), std::string("row cache alloc ") + fmts[fi]);
                std::vector<uint8_t> got((size_t)probe.size() * info.row_bytes);
                const bool cold = cd.read_rows(probe.data(), probe.size(), got.data(), err);
                check(cold && got == direct_ref, std::string("cache cold read ") + fmts[fi]);
                const PleReadStats first = stats;
                check(first.rows == probe.size() && first.hits == 0 && first.blocks > 0 &&
                      first.bytes == (first.blocks - 1) * cd.alg + info.file_size % cd.alg,
                      std::string("cold read counts partial EOF block ") + fmts[fi]);
                std::fill(got.begin(), got.end(), 0);
                const bool warm = cd.read_rows(probe.data(), probe.size(), got.data(), err);
                check(warm && got == direct_ref, std::string("cache warm read ") + fmts[fi]);
                check(stats.rows == 2 * probe.size() && stats.hits == probe.size(),
                      std::string("cache warm rows all hit ") + fmts[fi]);
                check(stats.blocks == first.blocks && stats.bytes == first.bytes && stats.io_ms == first.io_ms,
                      std::string("cache warm read skips blocks ") + fmts[fi]);

                // 4-row FIFO with 8 distinct rows: two passes must still be byte-exact.
                check(cd.set_row_cache(4, err), std::string("row cache resize ") + fmts[fi]);
                std::vector<int64_t> ev{crossing_row};
                for (int64_t r : probe) {
                    if (r != crossing_row) ev.push_back(r);
                    if (ev.size() == 8) break;
                }
                std::vector<uint8_t> eg(ev.size() * info.row_bytes), er(eg.size());
                for (int pass = 0; pass < 2; ++pass) {
                    check(cd.read_rows(ev.data(), ev.size(), eg.data(), err),
                          std::string("cache eviction read ") + fmts[fi]);
                    FILE* bf2 = fopen(fx(dir, g.gguf).c_str(), "rb");
                    for (size_t i = 0; i < ev.size(); ++i) {
                        fseeko(bf2, (int64_t)(info.data_off + (uint64_t)ev[i] * info.row_bytes), SEEK_SET);
                        if (fread(er.data() + i * info.row_bytes, 1, info.row_bytes, bf2) != info.row_bytes)
                            { check(false, "cache eviction ref read"); break; }
                    }
                    fclose(bf2);
                    check(eg == er, std::string("cache eviction bytes ") + fmts[fi]);
                }
                check(stats.hits > probe.size(),
                      std::string("cache eviction produced hits ") + fmts[fi]);
                cd.close();
                printf("%s row cache: cold/warm/hit/evict PASS\n", fmts[fi]);
            }
        }

        // Pool regression stress (lost-wakeup guard): random batches, byte-identical to pread,
        // bounded by a 60 s no-progress watchdog so a deadlock fails instead of hanging CI.
        if (fi == 0) {
            PleDirect sp;
            if (sp.open(fx(dir, g.gguf), info, err)) {
                std::atomic<int> prog{0};
                std::atomic<bool> done{false};
                std::thread wd([&] {
                    int last = -1, stall = 0;
                    while (!done.load()) {
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        int cur = prog.load();
                        stall = (cur == last) ? stall + 1 : 0;
                        last = cur;
                        if (stall >= 60) {
                            fprintf(stderr, "FAIL: PleDirect stress made no progress for 60s (deadlock)\n");
                            std::_Exit(3);
                        }
                    }
                });
                uint64_t x = 0x9E3779B97F4A7C15ull;
                auto rnd = [&]() { x = x * 6364136223846793005ull + 1442695040888963407ull; return x >> 33; };
                FILE* sf = fopen(fx(dir, g.gguf).c_str(), "rb");
                for (int it = 0; it < 1500; ++it) {
                    size_t n = 1 + rnd() % 200;
                    std::vector<int64_t> rows(n);
                    for (size_t i = 0; i < n; ++i) rows[i] = (int64_t)(rnd() % info.rows);
                    std::vector<uint8_t> got(n * info.row_bytes), ref(n * info.row_bytes);
                    if (!sp.read_rows(rows.data(), n, got.data(), err)) { check(false, "stress read: " + err); break; }
                    for (size_t i = 0; i < n; ++i) {
                        fseeko(sf, (int64_t)(info.data_off + (uint64_t)rows[i] * info.row_bytes), SEEK_SET);
                        if (fread(ref.data() + i * info.row_bytes, 1, info.row_bytes, sf) != info.row_bytes) break;
                    }
                    if (memcmp(got.data(), ref.data(), ref.size())) { check(false, "stress byte mismatch"); break; }
                    prog.fetch_add(1);
                }
                fclose(sf);
                sp.close();
                done = true;
                wd.join();
                check(prog.load() == 1500, "stress iterations completed");
                printf("PleDirect stress: 1500 random batches PASS\n");
            }
        }
#endif
    }

    if (g_fail == 0) { printf("ple_row_check: ALL PASS\n"); return 0; }
    printf("ple_row_check: %d FAILURES\n", g_fail);
    return 1;
}
