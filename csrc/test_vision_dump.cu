#include "kernels_vision.cuh"
#include <cstdio>
#include <vector>
int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);  // unbuffered: crash point visible in log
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
    std::vector<__half> vis((size_t)CELLS * PDIM);
    cudaMemcpy(vis.data(), vt.d_vis, vis.size() * 2, cudaMemcpyDeviceToHost);
    auto stats = [&](const char* tag) {
        float mn = 1e9, mx = -1e9, sum = 0, sum2 = 0;
        size_t n = vis.size();
        for (size_t i = 0; i < n; ++i) { float v = __half2float(vis[i]); mn = fminf(mn, v); mx = fmaxf(mx, v); sum += v; sum2 += v * v; }
        printf("%s: mean=%.4f std=%.4f min=%.3f max=%.3f\n", tag, sum / n, sqrtf(sum2 / n - (sum / n) * (sum / n)), mn, mx);
        printf("  row0[0:6]: ");
        for (int i = 0; i < 6; ++i) printf("%.3f ", __half2float(vis[i]));
        printf("\n  row300[0:6]: ");
        for (int i = 300 * PDIM; i < 300 * PDIM + 6; ++i) printf("%.3f ", __half2float(vis[i]));
        printf("\n");
    };
    stats("gray");
    if (argc >= 4) {
        FILE* fo = fopen(argv[3], "wb");
        if (fo) { fwrite(vis.data(), 2, vis.size(), fo); fclose(fo); printf("dumped %s\n", argv[3]); }
    }
    return 0;
}
