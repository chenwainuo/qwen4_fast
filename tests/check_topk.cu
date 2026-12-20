// Independent check for q4_sample::k_logits_topk64_stage1/2 (csrc/sampling.cuh).
// CPU reference: top64 by (value desc, id asc) after the kernel's clamp.
// Modes: no arg = full test, "cpu" = host sampling only, "race" = B=2 for racecheck.
#include "sampling.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace q4_sample;

static int failures = 0;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__);                  \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

static float clampv(float v) {
    if (!(v > -1e37f)) v = -1e37f;
    if (v == 0.0f) v = 0.0f; // normalize -0 so CPU (value,id) order matches sortable key
    return v;
}

struct Cand { double v; int id; };
static bool better(const Cand& x, const Cand& y) {
    return x.v != y.v ? x.v > y.v : x.id < y.id;
}

static std::vector<Cand> cpu_rank(const float* row) {
    std::vector<Cand> a;
    a.reserve(SAMPLE_VOCAB_SIZE);
    for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i) a.push_back({clampv(row[i]), i});
    std::sort(a.begin(), a.end(), better);
    return a;
}

static std::vector<float> make_row(int kind) {
    std::vector<float> r(SAMPLE_VOCAB_SIZE);
    if (kind == 0) { // fixed random + NaN/-inf sentinels (clamped to -1e37)
        std::mt19937 rng(20261213u);
        std::uniform_real_distribution<float> d(-10.0f, 10.0f);
        for (auto& v : r) v = d(rng);
        r[7] = NAN; r[9] = -INFINITY; r[11] = -1e38f;
    } else if (kind == 1) { // all equal: stage1 pass-B ties + stage2 rare tie-break
        std::fill(r.begin(), r.end(), 1.0f);
    } else if (kind == 2) { // threshold ties spread over every partition
        for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i) {
            int off = i % SAMPLE_PART_LEN;
            r[i] = (off < 32) ? 5.0f : (off < 64) ? 3.0f : 1.0f - 0.0001f * off;
        }
    } else if (kind == 3) { // 63 distinct above, ids 63..199 tied for 64th place
        for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i)
            r[i] = (i < 63) ? 10.0f - 0.01f * i : (i < 200) ? 1.0f : -0.001f * i;
    } else { // kind 4: 32 above max, then 468-way tie in first partition only
        for (int i = 0; i < SAMPLE_VOCAB_SIZE; ++i)
            r[i] = (i < 32) ? 5.0f : (i < 500) ? 3.0f : -0.001f * i;
    }
    return r;
}

static bool run_gpu(const std::vector<std::vector<float>>& rows,
                    std::vector<float>& out_v, std::vector<int>& out_i,
                    std::vector<int64_t>& argmax) {
    const int B = (int)rows.size();
    const int M = SAMPLE_TOPK_PARTS * SAMPLE_TOPK;
    float *d_logits = nullptr, *d_pv = nullptr, *d_ov = nullptr;
    int *d_pi = nullptr, *d_oi = nullptr;
    int64_t* d_am = nullptr;
    cudaMalloc(&d_logits, (size_t)B * SAMPLE_VOCAB_SIZE * sizeof(float));
    cudaMalloc(&d_pv, (size_t)B * M * sizeof(float));
    cudaMalloc(&d_pi, (size_t)B * M * sizeof(int));
    cudaMalloc(&d_ov, (size_t)B * SAMPLE_TOPK * sizeof(float));
    cudaMalloc(&d_oi, (size_t)B * SAMPLE_TOPK * sizeof(int));
    cudaMalloc(&d_am, (size_t)B * sizeof(int64_t));
    for (int b = 0; b < B; ++b)
        cudaMemcpy(d_logits + (size_t)b * SAMPLE_VOCAB_SIZE, rows[b].data(),
                   SAMPLE_VOCAB_SIZE * sizeof(float), cudaMemcpyHostToDevice);
    k_logits_topk64_stage1<<<dim3(SAMPLE_TOPK_PARTS, B), 256>>>(d_logits, d_pv, d_pi);
    k_logits_topk64_stage2<<<B, 256>>>(d_pv, d_pi, d_ov, d_oi, d_am);
    bool ok = (cudaDeviceSynchronize() == cudaSuccess);
    out_v.assign((size_t)B * SAMPLE_TOPK, 0.0f);
    out_i.assign((size_t)B * SAMPLE_TOPK, -1);
    argmax.assign(B, -1);
    cudaMemcpy(out_v.data(), d_ov, (size_t)B * SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_i.data(), d_oi, (size_t)B * SAMPLE_TOPK * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(argmax.data(), d_am, (size_t)B * sizeof(int64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_pv); cudaFree(d_pi);
    cudaFree(d_ov); cudaFree(d_oi); cudaFree(d_am);
    return ok;
}

static void check_rows(const std::vector<std::vector<float>>& rows, const char* tag) {
    std::vector<float> ov; std::vector<int> oi; std::vector<int64_t> am;
    CHECK(run_gpu(rows, ov, oi, am), "%s: kernel launch/sync failed", tag);
    for (size_t b = 0; b < rows.size(); ++b) {
        auto ref = cpu_rank(rows[b].data());
        for (int k = 0; k < SAMPLE_TOPK; ++k) {
            float gv = ov[b * SAMPLE_TOPK + k];
            int gi = oi[b * SAMPLE_TOPK + k];
            if (!(gv == ref[k].v && gi == ref[k].id)) {
                CHECK(false, "%s row%zu k=%d gpu(v=%g,id=%d) cpu(v=%g,id=%d)",
                      tag, b, k, gv, gi, ref[k].v, ref[k].id);
                break;
            }
        }
        CHECK(am[b] == ref[0].id, "%s row%zu argmax gpu=%lld cpu=%d",
              tag, b, (long long)am[b], ref[0].id);
    }
    std::printf("%s: %zu rows vs CPU top64 done\n", tag, rows.size());
}

// Apply penalties to every supplied logit. Only the caller decides whether to
// truncate the raw vocabulary first. Count history independently of TokenTracker.
static std::vector<Cand> reference_dist(std::vector<Cand> a, const SampleConfig& cfg,
                                       const std::vector<int64_t>& prompt,
                                       const std::vector<int64_t>& emitted) {
    for (auto& x : a) {
        const int count = (int)std::count(emitted.begin(), emitted.end(), x.id);
        if (count || std::find(prompt.begin(), prompt.end(), x.id) != prompt.end()) {
            x.v *= x.v < 0 ? cfg.repetition_penalty : 1.0 / cfg.repetition_penalty;
        }
        if (count) x.v -= cfg.presence_penalty + (double)cfg.frequency_penalty * count;
    }
    std::sort(a.begin(), a.end(), better);
    if (cfg.temp == 0) return {{1.0, a.front().id}};
    if (cfg.top_k > 0 && (size_t)cfg.top_k < a.size()) a.resize(cfg.top_k);
    const double peak = a.front().v;
    for (auto& x : a) x.v = std::exp((x.v - peak) / cfg.temp);
    if (cfg.min_p > 0 && cfg.min_p < 1)
        while (a.size() > 1 && a.back().v < cfg.min_p) a.pop_back();
    double mass = 0.0;
    for (const auto& x : a) mass += x.v;
    if (cfg.top_p > 0 && cfg.top_p < 1) {
        const double target = mass * cfg.top_p;
        while (a.size() > 1 && mass - a.back().v >= target) {
            mass -= a.back().v;
            a.pop_back();
        }
    }
    for (auto& x : a) x.v /= mass;
    return a;
}

static bool check_dist(const SampleDist& d, const std::vector<Cand>& ref,
                       const SampleConfig& cfg, const char* tag) {
    const int before = failures;
    CHECK(d.n == (int)ref.size(), "%s temp=%g k=%d n=%d want %zu", tag, cfg.temp, cfg.top_k, d.n, ref.size());
    if (d.n != (int)ref.size()) return false;
    double sum = 0.0;
    for (int i = 0; i < d.n; ++i) {
        sum += d.probs[i];
        CHECK(d.ids[i] == ref[i].id && std::fabs(d.probs[i] - ref[i].v) < 1e-7,
              "%s temp=%g k=%d i=%d got (%d,%g) want (%d,%g)", tag, cfg.temp, cfg.top_k,
              i, d.ids[i], d.probs[i], ref[i].id, ref[i].v);
    }
    CHECK(d.n == 1 ? sum == 1.0 : std::fabs(sum - 1.0) < 1e-6, "%s prob sum=%g", tag, sum);
    return failures == before;
}

// Both engines draw directly from the target. Check the separate deterministic
// draft helper against the same reference, including the conditional residual.
static void check_draws(const SampleDist& d, const std::vector<Cand>& ref, int outside,
                        const SampleConfig& cfg, const char* tag) {
    const int trials = d.n == 1 ? 1 : 200000;
    double max_z = 0.0;
    for (int draft : {-1, ref.front().id, ref[ref.size() / 2].id, ref.back().id, outside}) {
        std::mt19937_64 rng(1234 + draft);
        std::vector<int> counts(d.n);
        int accepts = 0;
        for (int t = 0; t < trials; ++t) {
            int64_t tok = -1;
            if (draft < 0) {
                tok = sample_from_dist(d, rng);
            } else if (spec_verify_sample(d, draft, rng, tok)) {
                ++accepts;
                tok = draft;
            } else if (tok == draft) {
                CHECK(false, "rejected draft %d was resampled", draft);
                return;
            }
            const auto it = std::find(d.ids, d.ids + d.n, tok);
            if (it == d.ids + d.n) {
                CHECK(false, "draft=%d out-of-support token %lld", draft, (long long)tok);
                return;
            }
            ++counts[it - d.ids];
        }
        double pd = 0;
        for (const auto& x : ref) if (x.id == draft) pd = x.v;
        auto check_count = [&](const char* kind, int id, int count, int n, double p) {
            const double sigma = std::sqrt(n * p * (1 - p));
            const double error = std::fabs(count - n * p);
            if (sigma > 0) max_z = std::max(max_z, error / sigma);
            CHECK(error <= 6 * sigma, "%s temp=%g %s draft=%d id=%d count=%d/%d want p=%g",
                  tag, cfg.temp, kind, draft, id, count, n, p);
        };
        if (draft >= 0) check_count("accept", draft, accepts, trials, pd);
        for (int i = 0; i < d.n; ++i) {
            const auto& x = ref[i];
            check_count("output", x.id, counts[i], trials, x.v);
            if (draft >= 0 && x.id != draft)
                check_count("residual", x.id, counts[i], trials - accepts, x.v / (1 - pd));
        }
    }
    if (d.n > 1) std::printf("%s temp=%g n=%d trials=%d max |z|=%.3f\n", tag, cfg.temp, d.n, trials, max_z);
}

static void check_sampling(bool cpu_only) {
    static_assert(SAMPLE_TOPK == 64);
    std::vector<float> row(SAMPLE_VOCAB_SIZE, -10.0f);
    for (int i = 0; i < 128; ++i) row[i] = 0.5f - i / 64.0f;
    const int outside = SAMPLE_VOCAB_SIZE - 1;
    std::swap(row[64], row[outside]); // rank 65 in the last partition
    const auto raw = cpu_rank(row.data());
    const std::vector<Cand> capped(raw.begin(), raw.begin() + 64);
    CHECK(raw[64].id == outside, "bad rank-65 fixture");
    std::vector<float> vals;
    std::vector<int> ids;
    if (cpu_only) {
        for (const auto& x : capped) { vals.push_back((float)x.v); ids.push_back(x.id); }
    } else {
        std::vector<int64_t> argmax;
        if (!run_gpu({row}, vals, ids, argmax)) {
            CHECK(false, "rank-65 kernel launch/sync failed");
            return;
        }
    }

    std::vector<int64_t> repeated;
    for (int i = 0; i < 64; ++i) repeated.push_back(i);
    repeated.push_back(0);
    auto exercise = [&](const char* tag, SampleConfig cfg, const std::vector<int64_t>& prompt,
                        const std::vector<int64_t>& emitted, int winner, int full_winner) {
        TokenTracker tracker;
        tracker.init(prompt, cfg);
        for (auto id : emitted) tracker.on_emit(id);
        const bool penalties = cfg.presence_penalty != 0 || cfg.frequency_penalty != 0 || cfg.repetition_penalty != 1;
        for (float temp : {0.0f, 0.5f, 1.3f}) for (int k : {0, 20, 64, 65, 128}) {
            cfg.temp = temp;
            cfg.top_k = k;
            CHECK(cfg.needs_topk() == (temp > 0 || penalties), "%s temp=%g path", tag, temp);
            const auto full = reference_dist(raw, cfg, prompt, emitted);
            const auto ref = reference_dist(capped, cfg, prompt, emitted);
            const auto d = build_sample_dist(vals.data(), ids.data(), cfg, &tracker);
            CHECK(full.front().id == full_winner && ref.front().id == winner,
                  "%s temp=%g k=%d full=%d capped=%d", tag, temp, k, full.front().id, ref.front().id);
            const int full_k = k == 0 ? SAMPLE_VOCAB_SIZE : k;
            CHECK((int)full.size() == (temp == 0 ? 1 : full_k), "%s full k=%d", tag, k);
            if (!check_dist(d, ref, cfg, tag)) continue;
            CHECK(std::find(d.ids, d.ids + d.n, outside) == d.ids + d.n, "%s rank 65 selected", tag);
            if (full.size() > 64) {
                CHECK(d.n == 64 && full[64].v > 0, "%s cap k=%d", tag, k);
            } else if (winner == full_winner) {
                check_dist(d, full, cfg, tag);
            }
            if (k == 20 || (k == 64 && temp > 0)) check_draws(d, ref, outside, cfg, tag);
        }
    };
    exercise("control", {}, {}, {}, 0, 0);
    SampleConfig presence;
    presence.presence_penalty = 0.25f; // token 0 ties token 16 after a single deduction
    exercise("presence", presence, {1}, {0, 0}, 1, 1);
    SampleConfig penalty;
    penalty.repetition_penalty = 2.0f;
    exercise("prompt", penalty, {0, 1}, {}, 2, 2);
    // Demote all 64 raw winners, then boost rank 65 in a separate history.
    penalty.presence_penalty = 1.25f;
    penalty.frequency_penalty = 0.25f;
    exercise("demote", penalty, {1, 62}, repeated, 1, outside);
    SampleConfig boost;
    boost.presence_penalty = -0.5f;
    boost.frequency_penalty = -0.375f;
    const std::vector<int64_t> history = {outside, outside, 51};
    exercise("boost", boost, {0}, history, 51, outside);

    boost.temp = 0.5f;
    boost.min_p = 0.45f;
    boost.top_p = 0.8f;
    TokenTracker tracker;
    tracker.init({0}, boost);
    for (auto id : history) tracker.on_emit(id);
    const auto ref = reference_dist(capped, boost, {0}, history);
    const auto d = build_sample_dist(vals.data(), ids.data(), boost, &tracker);
    if (check_dist(d, ref, boost, "filtered")) check_draws(d, ref, outside, boost, "filtered");
}

int main(int argc, char** argv) {
    bool race = (argc > 1 && std::strcmp(argv[1], "race") == 0);
    std::vector<std::vector<float>> rows;
    if (race) {
        rows = {make_row(0), make_row(1)}; // random (stage2 common+tied) & all-equal (rare)
        check_rows(rows, "race-batch");
        std::printf("%s\n", failures ? "RACE-BATCH FAIL" : "RACE-BATCH PASS");
        return failures ? 1 : 0;
    }

    const bool cpu_only = argc > 1 && std::strcmp(argv[1], "cpu") == 0;
    check_sampling(cpu_only);
    if (cpu_only) {
        std::printf("%s (failures=%d)\n", failures ? "CPU FAIL" : "CPU PASS", failures);
        return failures ? 1 : 0;
    }

    for (int k = 0; k < 5; ++k) rows.push_back(make_row(k));
    check_rows(rows, "full");

    // Spot-check hand-derived tie expectations (also implied by CPU ref above).
    {
        std::vector<float> ov; std::vector<int> oi; std::vector<int64_t> am;
        run_gpu(rows, ov, oi, am);
        CHECK(oi[1 * SAMPLE_TOPK + 63] == 63, "all-equal last id=%d want 63", oi[1 * SAMPLE_TOPK + 63]);
        CHECK(oi[2 * SAMPLE_TOPK + 32] == SAMPLE_PART_LEN,
              "spread-ties [32]=%d want %d", oi[2 * SAMPLE_TOPK + 32], SAMPLE_PART_LEN);
        CHECK(oi[3 * SAMPLE_TOPK + 63] == 63, "threshold-tie last id=%d want 63", oi[3 * SAMPLE_TOPK + 63]);
        CHECK(oi[4 * SAMPLE_TOPK + 63] == 63, "partition-tie last id=%d want 63", oi[4 * SAMPLE_TOPK + 63]);

        auto raw = cpu_rank(rows[0].data());
        const int outside = raw[SAMPLE_TOPK].id;
        raw.resize(SAMPLE_TOPK);
        for (SampleConfig cfg : {SampleConfig{}, SampleConfig{0.7f, 0.9f, 0, 42},
                                 SampleConfig{2.0f, 1.0f, 5, 42}, SampleConfig{1.0f, 0.5f, 0, 42}}) {
            const auto d = build_sample_dist(ov.data(), oi.data(), cfg);
            const auto ref = reference_dist(raw, cfg, {}, {});
            if (check_dist(d, ref, cfg, "random") && cfg.temp == 0.7f) check_draws(d, ref, outside, cfg, "random");
        }
    }

    std::printf("%s (failures=%d)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
