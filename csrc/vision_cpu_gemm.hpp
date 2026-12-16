// vision_cpu_gemm.hpp - standalone CPU GEMM helpers for the vision tower.
//
// No CUDA, no build flags required: the AVX2 kernel carries its own
// target attribute (GCC/Clang x86), so this header compiles with a plain
// `g++ -std=c++17` / `clang++ -std=c++17` (no -mavx2, no -mfma).
// Packed weight layout: Wp[(n/16)*K*16 + k*16 + lane] = W[k*N + n],
// i.e. blocks of 16 output columns, K-major inside each block.
// Requires N % 16 == 0 for the packed path; callers keep the ordinary
// layout as the fallback. Define Q4_VISION_FORCE_PORTABLE to force the
// portable path at compile time (used by tests).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 0
#define QVISION_CPU_AVX2_TARGET 0
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#define QVISION_CPU_AVX2_TARGET 1
#else
#define QVISION_CPU_AVX2_TARGET 0
#endif

#if QVISION_CPU_AVX2_TARGET
#include <immintrin.h>
#endif

namespace qvision_cpu {

// Runtime AVX2 detection, selected once. __builtin_cpu_supports is
// GCC/Clang only; every other platform (and Q4_VISION_FORCE_PORTABLE)
// reports false and stays on the portable path.
inline bool has_avx2() {
#if defined(Q4_VISION_FORCE_PORTABLE)
    return false;
#elif QVISION_CPU_AVX2_TARGET
    static const bool v = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return v;
#else
    return false;
#endif
}

// Ordinary row-major W[K][N] -> packed [N/16][K][16]. N % 16 must be 0.
inline void pack_weights(const float* W, int K, int N, float* out) {
    for (int nb = 0; nb < N / 16; ++nb) {
        float* dst = out + (size_t)nb * K * 16;
        for (int k = 0; k < K; ++k)
            memcpy(dst + (size_t)k * 16, W + (size_t)k * N + nb * 16, 16 * sizeof(float));
    }
}

#if QVISION_CPU_AVX2_TARGET
// 6 rows x 16 cols register-blocked packed GEMM.
// Baseline builds do not enable FMA. Tail rows are clamped for loads
// and masked on stores.
__attribute__((target("avx2")))
inline void gemm_packed6x16_avx2(const float* x, int K, const float* Wp, int N,
                                 float* y, int beta, int r0, int m1) {
    for (; r0 < m1; r0 += 6) {
        for (int n = 0; n < N; n += 16) {
            __m256 a[6], b[6];
            for (int r = 0; r < 6; ++r) {
                const float* p = y + (size_t)std::min(r0 + r, m1 - 1) * N + n;
                a[r] = beta ? _mm256_loadu_ps(p) : _mm256_setzero_ps();
                b[r] = beta ? _mm256_loadu_ps(p + 8) : _mm256_setzero_ps();
            }
            int rows[6];
            for (int r = 0; r < 6; ++r) rows[r] = std::min(r0 + r, m1 - 1) * K;
            const float* w = Wp + (size_t)(n / 16) * K * 16;
            for (int k = 0; k < K; ++k, w += 16) {
                __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8);
#if defined(__clang__)
#pragma clang loop unroll_count(6)
#elif defined(__GNUC__) && !defined(__CUDACC__)
#pragma GCC unroll 6
#endif
                for (int r = 0; r < 6; ++r) {
                    __m256 v = _mm256_set1_ps(x[rows[r] + k]);
                    a[r] = _mm256_add_ps(a[r], _mm256_mul_ps(w0, v));
                    b[r] = _mm256_add_ps(b[r], _mm256_mul_ps(w1, v));
                }
            }
            for (int r = 0; r < 6 && r0 + r < m1; ++r) {
                float* p = y + (size_t)(r0 + r) * N + n;
                _mm256_storeu_ps(p, a[r]);
                _mm256_storeu_ps(p + 8, b[r]);
            }
        }
    }
}
#endif

}  // namespace qvision_cpu
