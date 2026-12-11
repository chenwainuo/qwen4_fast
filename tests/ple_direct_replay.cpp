// ple_direct_replay.cpp — CPU-only replay of the direct-mode PLE row stream through
// the real PleDirect O_DIRECT reader (no GPU). Resolves rows exactly like the engine's
// prefill loop, then verifies reader-observed block reads, cache hits, and wall time.
//
// Build: g++ -std=c++17 -O2 -I. tests/ple_direct_replay.cpp -o ple_direct_replay -pthread
// Usage: ple_direct_replay --model qwen4_iq.q4iq --ple-gguf <table.gguf> --ids ids.txt
//    --ids required --chunk 4096 [--cache-rows N] [--line N] [--repeat N]
#include "csrc/ple_table_iq.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace q4iq;

static double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static bool read_q4iq_meta(const std::string& path, int64_t mult[3], int64_t offs[16], int64_t vsz[16]) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    Q4IQHeader hdr{};
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != Q4IQ_MAGIC) {
        fprintf(stderr, "bad q4iq header %s\n", path.c_str()); fclose(f); return false;
    }
    std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
    if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, f) != hdr.n_tensors) {
        fprintf(stderr, "short q4iq table\n"); fclose(f); return false;
    }
    bool got[3] = {false, false, false};
    for (const auto& e : ents) {
        std::string n(e.name, strnlen(e.name, sizeof(e.name)));
        int idx = n == "ple.multipliers" ? 0 : n == "ple.offsets" ? 1 : n == "ple.vocab_sizes" ? 2 : -1;
        if (idx < 0) continue;
        size_t want = idx == 0 ? 3 * 8 : 16 * 8;
        if (e.nbytes != want) { fprintf(stderr, "bad %s size\n", n.c_str()); fclose(f); return false; }
        void* dst = idx == 0 ? (void*)mult : idx == 1 ? (void*)offs : (void*)vsz;
        fseeko(f, (int64_t)e.offset, SEEK_SET);
        if (fread(dst, 1, want, f) != want) { fprintf(stderr, "short %s\n", n.c_str()); fclose(f); return false; }
        got[idx] = true;
    }
    fclose(f);
    return got[0] && got[1] && got[2];
}

static std::vector<int64_t> load_ids(const std::string& path, int line_no, int repeat) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "cannot open ids %s\n", path.c_str()); std::exit(2); }
    std::string all, line;
    char buf[1 << 16];
    while (fgets(buf, sizeof(buf), f)) { all += buf; }
    fclose(f);
    if (line_no > 0) {
        size_t pos = 0;
        int cur = 0;
        while (pos <= all.size()) {
            size_t nl = all.find('\n', pos);
            if (nl == std::string::npos) nl = all.size();
            if (!all.substr(pos, nl - pos).empty() && ++cur == line_no) { all = all.substr(pos, nl - pos); break; }
            pos = nl + 1;
        }
    }
    std::vector<int64_t> ids;
    const char* p = all.c_str();
    long long v;
    int adv;
    while (sscanf(p, "%lld%n", &v, &adv) == 1) { ids.push_back(v); p += adv; while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r') ++p; }
    if (repeat > 1) {
        std::vector<int64_t> rep;
        rep.reserve(ids.size() * (size_t)repeat);
        for (int i = 0; i < repeat; ++i) rep.insert(rep.end(), ids.begin(), ids.end());
        ids.swap(rep);
    }
    return ids;
}

int main(int argc, char** argv) {
    std::string model;
    std::string gguf, ids_path;
    int chunk = 4096, line_no = 0, repeat = 1;
    size_t cache_rows = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") model = next();
        else if (a == "--ple-gguf") gguf = next();
        else if (a == "--ids") ids_path = next();
        else if (a == "--chunk") chunk = std::stoi(next());
        else if (a == "--line") line_no = std::stoi(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--cache-rows") cache_rows = (size_t)std::stoull(next());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (gguf.empty() || model.empty() || ids_path.empty()) { fprintf(stderr, "--ple-gguf, --model and --ids are required\n"); return 2; }

    int64_t mult[3], offs[16], vsz[16];
    if (!read_q4iq_meta(model, mult, offs, vsz)) return 2;
    PleGgufInfo info;
    if (!ple_parse_gguf(gguf, info, true)) { fprintf(stderr, "%s\n", info.err.c_str()); return 2; }
    std::vector<int64_t> ids = load_ids(ids_path, line_no, repeat);
    if (ids.empty()) { fprintf(stderr, "empty ids\n"); return 2; }

    PleDirect pd;
    std::string err;
    if (!pd.open(gguf, info, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    if (cache_rows && !pd.set_row_cache(cache_rows, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }

    const uint32_t fmt = ple_fmt_of_type(info.ggml_type);
    printf("replay fmt=%s row_bytes=%u table=%.2f GiB alg=%u chunk=%d ids=%zu cache_rows=%zu cache_rows=%zu\n",
           ple_fmt_name(fmt), info.row_bytes, info.table_bytes / 1073741824.0, pd.alg, chunk,
           ids.size(), cache_rows);

    const size_t rows_per_chunk = (size_t)std::max(8, chunk) * 16;
    std::vector<int64_t> rows(rows_per_chunk);
    std::vector<uint8_t> stage(rows_per_chunk * info.row_bytes);
    int64_t prev2[2] = {PLE_EOS_ID, PLE_EOS_ID};

    double t_total = 0, t_stage = 0;
    uint64_t req_rows = 0, blocks_expected = 0, uniq_rows = 0;
    uint64_t prev_blocks = 0, prev_hits = 0;
    std::vector<uint32_t> blocks;
    printf("chunk tokens blocks rows_hit rows_miss stage_ms\n");
    for (int p = 0; p < (int)ids.size(); p += chunk) {
        int B = std::min(chunk, (int)ids.size() - p);
        size_t n = (size_t)B * 16;
        ple_resolve_rows(ids.data() + p, B, prev2, nullptr, mult, offs, vsz, rows.data());
        // independent denominator: union of both blocks for every requested row
        blocks.clear();
        for (size_t i = 0; i < n; ++i) {
            uint64_t off = info.data_off + (uint64_t)rows[i] * info.row_bytes;
            blocks.push_back((uint32_t)(off / pd.alg));
            if (off % pd.alg + info.row_bytes > pd.alg) blocks.push_back((uint32_t)(off / pd.alg + 1));
        }
        std::sort(blocks.begin(), blocks.end());
        blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
        blocks_expected += blocks.size();
        req_rows += n;

        uint64_t b0 = pd.stat_blocks_read, h0 = pd.stat_row_hits;
        double s0 = now_s();
        if (!pd.read_rows(rows.data(), n, stage.data(), err)) { fprintf(stderr, "%s\n", err.c_str()); return 3; }
        double stage_ms = (now_s() - s0) * 1e3;
        t_stage += stage_ms;
        uint64_t stage_blocks = pd.stat_blocks_read - b0;
        uint64_t stage_hits = pd.stat_row_hits - h0;

        if (B >= 2) { prev2[0] = ids[p + B - 2]; prev2[1] = ids[p + B - 1]; }
        else        { prev2[0] = prev2[1]; prev2[1] = ids[p]; }
        printf("%5d %6d %6zu %8llu %9llu %9.2f\n", p / chunk, B, blocks.size(),
               (unsigned long long)stage_hits, (unsigned long long)(n - stage_hits), stage_ms);
        fflush(stdout);
    }
    t_total = t_stage;
    printf("totals: rows=%llu expected_distinct_blocks=%llu reader_blocks=%llu row_hits=%llu "
           "stage_ms=%.1f total_io_ms=%.1f MiB_read=%.1f cache_data_MiB=%.1f\n",
           (unsigned long long)req_rows, (unsigned long long)blocks_expected,
           (unsigned long long)pd.stat_blocks_read, (unsigned long long)pd.stat_row_hits,
           t_stage, t_total, pd.stat_blocks_read * (double)pd.alg / (1024 * 1024),
           cache_rows * info.row_bytes / (1024.0 * 1024.0));
    pd.close();
    return 0;
}
