// CUDA-only test with no weights. Build with nvcc -std=c++17 -O3 -arch=sm_120a -Icsrc tests/test_elastic_resident.cu -o test_resident
#include "kernels_elastic_resident.cuh"
#include <random>

using namespace q4iq;

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "failed at line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CHECK(x) REQUIRE((x) == cudaSuccess)

template<class T> T* allocate(size_t n) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

int main() {
    // One partial stripe and a partial final 64-token page. More requests
    // than slots force fallback, then successive disjoint sets force eviction.
    constexpr int slots = 269, groups = 1024, batch = 8;
    const auto layout = get_kv_page_layout(1);
    const size_t page_bytes = layout.page_bytes;
    const size_t pool_bytes = ((slots + 15) / 16) * page_bytes;
    std::mt19937 random(46);
    std::vector<uint8_t> original(groups / 16 * page_bytes), cached(pool_bytes);
    for (auto& x : original) x = uint8_t(random());
    auto base = allocate<uint8_t>(original.size());
    CHECK(cudaMemcpy(base, original.data(), original.size(), cudaMemcpyHostToDevice));
    std::vector<uint8_t*> pages(groups / 16);
    for (size_t i = 0; i < pages.size(); ++i) pages[i] = base + i * page_bytes;
    auto table = allocate<uint8_t*>(pages.size());
    CHECK(cudaMemcpy(table, pages.data(), pages.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    auto mask = allocate<uint8_t>(pages.size());
    CHECK(cudaMemset(mask, 1, pages.size()));
    CHECK(cudaMemset(mask, 0, 1)); // first 16 groups in VRAM already
    int* ctrl = allocate<int>(16 + groups + 5 * slots);
    CHECK(cudaMemset(ctrl, 0, (16 + groups + 5 * slots) * sizeof(int)));
    int* map = ctrl + 16;
    CHECK(cudaMemset(map, 0xff, (groups + 2 * slots) * sizeof(int)));
    int* owner = map + groups;
    ResidentLayer host{map, owner, owner + slots, owner + 2 * slots, ctrl,
                       owner + 3 * slots, owner + 4 * slots, allocate<uint8_t>(pool_bytes),
                       mask, slots, slots, groups};
    auto layer = allocate<ResidentLayer>(1);
    CHECK(cudaMemcpy(layer, &host, sizeof(host), cudaMemcpyHostToDevice));
    auto pos = allocate<int>(1);
    const int step = 4 * (groups - 2) + 3;
    CHECK(cudaMemcpy(pos, &step, sizeof(step), cudaMemcpyHostToDevice));
    auto top = allocate<int>(batch * 512);
    std::vector<int> ids(batch * 512), mapping(groups), owners(slots);
    auto verify = [&](int limit) {
        CHECK(cudaMemcpy(mapping.data(), map, groups * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(owners.data(), owner, slots * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(cached.data(), host.pool, pool_bytes, cudaMemcpyDeviceToHost));
        int used = 0;
        for (int g = 0; g < groups; ++g) {
            int slot = mapping[g];
            if (slot == -1) continue;
            REQUIRE(g >= 16 && g < limit && slot >= 0 && slot < slots && owners[slot] == g);
            ++used;
            for (size_t off : {layout.k_off, layout.v_off, layout.ks_off, layout.vs_off}) {
                size_t n = off < layout.ks_off ? 2048 : 128;
                const auto* a = original.data() + (g / 16) * page_bytes + off + (g % 16) * n;
                const auto* b = cached.data() + (slot / 16) * page_bytes + off + (slot % 16) * n;
                REQUIRE(std::memcmp(a, b, n) == 0);
            }
        }
        for (int i = 0; i < slots; ++i)
            REQUIRE(owners[i] == -1 || (owners[i] >= 0 && owners[i] < groups && mapping[owners[i]] == i));
        return used;
    };
    for (int pass = 0; pass < 32; ++pass) {
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i] = (pass < 2) ? int(i % 128) : int(random() % groups);
        }
        CHECK(cudaMemcpy(top, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        k_resident_resolve<<<batch, 256>>>(layer, top, pos);
        k_resident_fill<<<32, 256>>>(layer, table);
        REQUIRE(verify(step / 4) == (pass < 2 ? 112 : slots));
        if (pass == 1) {
            unsigned long long copied = 0;
            CHECK(cudaMemcpy(&copied, ctrl + 6, sizeof(copied), cudaMemcpyDeviceToHost));
            REQUIRE(copied == 112);
        }
        if (pass == 15) {
            int remain = 0;
            for (int i = 0; i < 384; ++i) remain += mapping[i] >= 0;
            k_resident_truncate<<<2, 256>>>(layer, 384);
            REQUIRE(verify(384) == remain);
        }
    }
    unsigned long long overflow = 0;
    CHECK(cudaMemcpy(&overflow, ctrl + 8, sizeof(overflow), cudaMemcpyDeviceToHost));
    REQUIRE(overflow > 0);
    k_resident_truncate<<<2, 256>>>(layer, 0);
    REQUIRE(verify(0) == 0);
    CHECK(cudaFree(top));
    CHECK(cudaFree(pos));
    CHECK(cudaFree(layer));
    CHECK(cudaFree(host.pool));
    CHECK(cudaFree(ctrl));
    CHECK(cudaFree(mask));
    CHECK(cudaFree(table));
    CHECK(cudaFree(base));
    printf("PASS: exact INT8 groups, hit reuse, overflow, CLOCK eviction, prefix rewind, reset\n");
}
