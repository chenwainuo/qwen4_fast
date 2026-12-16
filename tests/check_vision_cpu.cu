// Linux CPU-only parity probe. Link with --wrap for the final CUDA handoff.
// Example (from repo root, Linux)
// nvcc -O3 -std=c++17 -Icsrc --use_fast_math -arch=sm_86 tests/check_vision_cpu.cu -lcublas -Xlinker=--wrap=cudaMemcpyAsync,--wrap=cudaStreamSynchronize -o probe
// ./probe mmproj-F16.gguf 32 24 auto.f16
// Repeat with -DQ4_VISION_FORCE_PORTABLE and compare the output files with cmp.
#include "kernels_vision.cuh"

extern "C" cudaError_t __wrap_cudaMemcpyAsync(void *dst, const void *src, size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    if (kind != cudaMemcpyHostToDevice || stream) abort();
    memcpy(dst, src, bytes);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (stream) abort();
    return cudaSuccess;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s mmproj.gguf width_patches height_patches out.f16\n", argv[0]);
        return 2;
    }
    const int w = atoi(argv[2]), h = atoi(argv[3]);
    if (w < 2 || h < 2 || w > 256 || h > 256 || w % 2 || h % 2) return 2;
    qvision::VisionTower vt;
    if (!vt.load(argv[1], nullptr, false)) return 1;
    std::vector<uint8_t> rgb(size_t(w) * h * 16 * 16 * 3);
    unsigned seed = 999;
    for (auto &v : rgb) {
        seed = seed * 1664525u + 1013904223u;
        v = uint8_t(seed >> 16);
    }
    vt.cells_cap = w * h / 4;
    std::vector<__half> result(size_t(vt.cells_cap) * qvision::PDIM);
    vt.d_vis = result.data();
    if (!vt.forward_cpu(rgb.data(), rgb.data(), w, h)) return 1;
    vt.d_vis = nullptr;
    FILE *out = fopen(argv[4], "wb");
    if (!out) return 1;
    const auto written = fwrite(result.data(), sizeof(__half), result.size(), out);
    return fclose(out) || written != result.size();
}
