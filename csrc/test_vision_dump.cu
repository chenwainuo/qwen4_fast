#include "kernels_vision.cuh"
#include <cstdio>
#include <vector>
int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);  // unbuffered: crash point visible in log
    // CPU-only resize_pos regression: channels 0/1 are y/x ramps, so outputs
    // 0/1 are interpolated source coords; expected = clamp((t+.5)*48/n-.5,0,47) in double.
    if (argc >= 2 && strcmp(argv[1], "--resize-pos-selftest") == 0) {
        using namespace qvision;
        VisionTower vt;
        const int SRC = VI / PATCH;  // 48
        vt.cpu_pos.assign((size_t)NP * EDIM, 0.f);
        for (int y = 0; y < SRC; ++y) for (int x = 0; x < SRC; ++x) {
            float* p = &vt.cpu_pos[((size_t)y * SRC + x) * EDIM];
            p[0] = (float)y;
            p[1] = (float)x;
        }
        const int sizes[][2] = {{48, 48}, {50, 64}, {64, 24}, {24, 50}};
        int fails = 0;
        for (auto& sz : sizes) {
            int npx = sz[0], npy = sz[1];
            std::vector<float> out = vt.resize_pos(npx, npy);
            for (int ty = 0; ty < npy; ++ty) for (int tx = 0; tx < npx; ++tx) {
                double er = std::min((double)SRC - 1, std::max(0., (ty + .5) * SRC / npy - .5));
                double ec = std::min((double)SRC - 1, std::max(0., (tx + .5) * SRC / npx - .5));
                const float* p = &out[((size_t)ty * npx + tx) * EDIM];
                if (!(std::fabs(p[0] - er) <= 1e-3 && std::fabs(p[1] - ec) <= 1e-3)) {
                    if (++fails <= 5) printf("FAIL %dx%d (%d,%d) got=(%.4f,%.4f) want=(%.3f,%.3f)\n",
                                             npx, npy, ty, tx, p[0], p[1], er, ec);
                }
            }
        }
        printf("resize_pos selftest: %s (%d fails)\n", fails ? "FAIL" : "PASS", fails);
        return fails ? 1 : 0;
    }
    if (argc < 2) return 2;
    qvision::VisionTower vt;
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    vt.dbg = true;
    int gnpx = 48, gnpy = 48;
    if (argc >= 7) { gnpx = atoi(argv[5]); gnpy = atoi(argv[6]); }
    if (!vt.load(argv[1], s)) { printf("load failed\n"); return 1; }
    using namespace qvision;
    // uniform gray 128, or raw RGB file as argv[2] (size = npx*16 x npy*16)
    std::vector<uint8_t> gray((size_t)gnpx * 16 * (size_t)gnpy * 16 * 3, 128);
    if (argc >= 3) {
        FILE* fi = fopen(argv[2], "rb");
        if (!fi) { printf("img open failed\n"); return 3; }
        size_t got = fread(gray.data(), 1, gray.size(), fi);
        fclose(fi);
        if (got != gray.size()) { printf("img size %zu\n", got); return 3; }
    }
    if (argc >= 5 && strcmp(argv[4], "cpu") == 0) {
        vt.forward_cpu(gray.data(), gnpx, gnpy);
    } else {
        vt.forward(gray.data(), s, gnpx, gnpy);
        cudaStreamSynchronize(s);
    }
    const size_t ncl = (gnpx > 0 && gnpy > 0) ? (size_t)(gnpx / MERGE) * (gnpy / MERGE) : 0;
    if (!ncl || gnpx % MERGE || gnpy % MERGE || !vt.d_vis || vt.cells_cap < (int)ncl) {
        printf("vis output not allocated for %dx%d grid (ncl=%zu cap=%d)\n", gnpx, gnpy, ncl, vt.cells_cap);
        return 4;
    }
    std::vector<__half> vis(ncl * (size_t)PDIM);
    if (cudaMemcpy(vis.data(), vt.d_vis, vis.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("vis D2H copy failed\n");
        return 4;
    }
    auto stats = [&](const char* tag) {
        float mn = 1e9, mx = -1e9, sum = 0, sum2 = 0;
        size_t n = vis.size();
        for (size_t i = 0; i < n; ++i) { float v = __half2float(vis[i]); mn = fminf(mn, v); mx = fmaxf(mx, v); sum += v; sum2 += v * v; }
        printf("%s: mean=%.4f std=%.4f min=%.3f max=%.3f\n", tag, sum / n, sqrtf(sum2 / n - (sum / n) * (sum / n)), mn, mx);
        printf("  row0[0:6]: ");
        for (int i = 0; i < 6; ++i) printf("%.3f ", __half2float(vis[i]));
        size_t row = ncl > 300 ? 300 : ncl - 1;
        printf("\n  row%zu[0:6]: ", row);
        for (size_t i = row * PDIM; i < row * PDIM + 6; ++i) printf("%.3f ", __half2float(vis[i]));
        printf("\n");
    };
    stats("gray");
    if (argc >= 4) {
        FILE* fo = fopen(argv[3], "wb");
        if (fo) { fwrite(vis.data(), 2, vis.size(), fo); fclose(fo); printf("dumped %s\n", argv[3]); }
    }
    return 0;
}
