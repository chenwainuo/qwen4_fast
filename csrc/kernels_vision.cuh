// kernels_vision.cuh 鈥?Qwen4-35B-A3B vision tower (mmproj / clip arch) for engine_iq.
//
// Spec decoded from unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf:
//   v.patch_embd.weight  [16,16,3,1152] F16   patch conv (im2col GEMM)
//   v.patch_embd.bias    [1152]        F32
//   v.position_embd.weight [1152,2304] F32    added after patch embed
//   v.blk.N.{ln1,ln2}.{weight,bias}    [1152]
//   v.blk.N.attn_qkv.{weight,bias}     [1152,3456] / [3456]   (16 heads x 72)
//   v.blk.N.attn_out.{weight,bias}     [1152,1152] / [1152]
//   v.blk.N.ffn_up.{weight,bias}       [1152,4304] / [4304]   GELU
//   v.blk.N.ffn_down.{weight,bias}     [4304,1152] / [1152]
//   v.post_ln.{weight,bias}            [1152]
//   mm.0.{weight,bias} [4608,4608]/[4608]  merger layer 1 (GELU between)
//   mm.2.{weight,bias} [4608,2048]/[2048]  merger layer 2 -> projection_dim 2048
//   image 768x768, patch 16 -> 48x48=2304 patches; spatial_merge 2 -> 24x24=576 tokens
//
// Weights live in pinned host RAM (zero VRAM); each GEMM streams its weight slice
// H2D into a small scratch ring. All compute F16 storage / F32 accumulate.
#pragma once
#include <cuda_fp16.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <thread>
#include "vision_cpu_gemm.hpp"
#include <chrono>
#include <algorithm>

namespace qvision {

constexpr int VI = 768;          // image size
constexpr int PATCH = 16;
constexpr int NP = (VI / PATCH) * (VI / PATCH);   // 2304 patches
constexpr int EDIM = 1152;      // vision hidden
constexpr int FFN = 4304;
constexpr int NBLK = 27;
constexpr int HEADS = 16;
constexpr int HDIM = EDIM / HEADS;  // 72
constexpr int PADHD = 80;           // head slice padded to mult-of-16 for cublas
constexpr int MERGE = 2;
constexpr int CELLS = (VI / PATCH / MERGE) * (VI / PATCH / MERGE);  // 576
constexpr int PDIM = 2048;      // projection dim (LLM hidden)
constexpr float LN_EPS = 1e-6f;

// ---------------------------------------------------------------- base64
static inline int b64_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}
// decode base64 (no whitespace) into out; returns byte count
static inline size_t b64_decode(const char* s, uint8_t* out) {
    size_t n = 0;
    int acc = 0, bits = 0;
    for (; *s; ++s) {
        int v = b64_val(*s);
        if (v < 0) continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) { bits -= 8; out[n++] = (uint8_t)(acc >> bits); }
    }
    return n;
}

// ---------------------------------------------------------------- GGUF (v3) mmproj parse
struct GgufTensor { std::vector<int64_t> dims; uint32_t type; uint64_t off; };

struct Mmproj {
    std::map<std::string, GgufTensor> tensors;
    std::vector<std::string> order;
    uint64_t data_base = 0;  // tensor offsets are relative to the 32-aligned metadata end
    bool parse_header(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[vision] cannot open mmproj %s\n", path.c_str()); return false; }
        // read metadata region (KV + descriptors) in chunks
        std::vector<uint8_t> buf;
        std::vector<uint8_t> tmp(1 << 20);
        size_t got;
        while ((got = fread(tmp.data(), 1, tmp.size(), f)) > 0) buf.insert(buf.end(), tmp.begin(), tmp.begin() + (size_t)got);
        fclose(f);
        size_t off = 0;
        struct Reader {
            const std::vector<uint8_t>& buf; size_t off;
            Reader(const std::vector<uint8_t>& b) : buf(b), off(4) {}
            uint32_t u32() { uint32_t v; memcpy(&v, &buf[off], 4); off += 4; return v; }
            uint64_t u64() { uint64_t v; memcpy(&v, &buf[off], 8); off += 8; return v; }
            std::string gs() { uint64_t n = u64(); std::string s((char*)&buf[off], (size_t)n); off += (size_t)n; return s; }
            void read_val(uint32_t t) {
                if (t == 8) { gs(); return; }
                if (t == 9) { uint32_t et = u32(); uint64_t n = u64(); for (uint64_t i = 0; i < n; ++i) read_val(et); return; }
                switch (t) {
                    case 7: case 0: case 1: off += 1; break;
                    case 2: case 3: off += 2; break;
                    case 4: case 5: case 6: off += 4; break;
                    case 10: case 11: case 12: off += 8; break;
                    default: fprintf(stderr, "[vision] unknown gguf type %u\n", t); break;
                }
            }
        };
        if (buf.size() < 4 || memcmp(&buf[0], "GGUF", 4) != 0) { fprintf(stderr, "[vision] bad mmproj magic\n"); return false; }
        Reader R(buf);
        R.u32(); // version
        uint64_t nt = R.u64(), nkv = R.u64();
        for (uint64_t i = 0; i < nkv; ++i) { R.gs(); uint32_t t = R.u32(); R.read_val(t); }
        for (uint64_t i = 0; i < nt; ++i) {
            GgufTensor gt;
            std::string name = R.gs();
            uint32_t nd = R.u32();
            for (uint32_t d = 0; d < nd; ++d) gt.dims.push_back((int64_t)R.u64());
            gt.type = R.u32();
            gt.off = R.u64();
            tensors[name] = gt;
            order.push_back(name);
        }
        data_base = (R.off + 31) & ~ (uint64_t)31;  // 32-aligned metadata end = tensor data base
        return true;
    }
};

// ---------------------------------------------------------------- elementwise kernels
// x[src rows x cols] -> y[dst rows x cols] : LayerNorm (mean-centered, f32 math)
// cols <= 4608 assumed (1152 here); row staged in shared memory for the 2-pass stats.
__global__ void k_ln_f16(const float* x, __half* y, const float* w, const float* b, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = x + (size_t)r * cols;
    __half* orow = y + (size_t)r * cols;
    extern __shared__ float sh[];  // cols floats
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) { float v = row[i]; sh[i] = v; s += v; }
    __shared__ float red[256];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st]; __syncthreads(); }
    float mean = red[0] / cols;
    __syncthreads();
    float vs = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) { float d = sh[i] - mean; vs += d * d; }
    red[threadIdx.x] = vs;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st]; __syncthreads(); }
    float inv = rsqrtf(red[0] / cols + LN_EPS);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        orow[i] = __float2half((sh[i] - mean) * inv * w[i] + b[i]);
    }
}
__global__ void k_gelu_f16(__half* x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(x[i]);
    float c = 0.5f * v * (1.f + erff(v * 0.7071067811865475f));
    x[i] = __float2half(c);
}
__global__ void k_add_bias_f16(__half* x, const __half* b, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    x[i] = __hadd(x[i], b[i % cols]);
}
__global__ void k_add_pos_f16(__half* x, const __half* pos, int cols) {  // pos stored [EDIM, NP]: pos[d*NP + patch]
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int p = i / cols, d = i % cols;
    if (p >= NP) return;
    x[i] = __hadd(x[i], pos[(size_t)d * NP + p]);
}
__global__ void k_residual_f16(__half* x, const __half* y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __hadd(x[i], y[i]);
}
// residual stream in f32: x[f32] += y[f16]
__global__ void k_residual_f32h(float* x, const __half* y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += __half2float(y[i]);
}
// bias add / pos add with f32 main buffer
__global__ void k_add_bias_f32(float* x, const __half* b, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    x[i] += __half2float(b[i % cols]);
}
__global__ void k_add_pos_f32(float* x, const __half* pos, int cols, int npp) {
    // pos is raster [patch][EDIM] (resize_pos output), same layout as x
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)npp * cols) return;
    x[i] += __half2float(pos[i]);
}
__global__ void k_softmax_f32(float* s, int rows, int cols, float scale) {  // one block per row
    int r = blockIdx.x;
    if (r >= rows) return;
    float* row = s + (size_t)r * cols;
    float m = -1e30f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, row[i] * scale);
    __shared__ float sh[256];
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + st]); __syncthreads(); }
    m = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) { float v = expf(row[i] * scale - m); row[i] = v; sum += v; }
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st]; __syncthreads(); }
    float inv = 1.f / sh[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= inv;
}
__global__ void k_cvt_f32_f16(const float* s, __half* d, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    d[i] = __float2half(s[i]);
}
// merger gather: 48x48 patch grid -> 576 cells x 4608 (2x2 concat, row-major order tl,tr,bl,br)
__global__ void k_merger_gather(const __half* patches, __half* cells, int ncells) {
    // after the 2x2 reorder the four patches of a block are consecutive tokens;
    // one thread per cell copies the whole 4*EDIM block (src/dst carry the cell offset)
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    const __half* src = patches + (size_t)cell * (MERGE * MERGE * EDIM);
    __half* dst = cells + (size_t)cell * (MERGE * MERGE * EDIM);
    for (int i = 0; i < MERGE * MERGE * EDIM; ++i) dst[i] = src[i];
}
// splice vision embeddings into prefill hidden states at pad-token rows.
// hyper is BF16 [rows, stride] where stride = 4 streams x PDIM (embed widen
// replicates the token embedding across 4 streams); write the vision embedding
// into ALL 4 streams so downstream HC math sees it everywhere.
// vision emb is F16 -> convert on write.
// Each pad row takes the next vision row in chunk-row order; per-row prefix scan
// keeps ordering deterministic without atomics (B<=1024, scan cost negligible).
__global__ void k_vision_splice_map(__nv_bfloat16* hyper, const __half* vis, const int* vis_map,
                                    int base_row, int rows, int stride, int map_len) {
    int r = blockIdx.x;
    if (r >= rows || base_row + r >= map_len) return;
    int vi = vis_map[base_row + r];
    if (vi < 0) return;
    __nv_bfloat16* dst = hyper + (size_t)r * stride;
    const __half* src = vis + (size_t)vi * PDIM;
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* ds = dst + s * PDIM;
        for (int c = threadIdx.x; c < PDIM; c += blockDim.x) ds[c] = __float2bfloat16(__half2float(src[c]));
    }
}
// im2col: [npy*npx*PATCH*PATCH] normalized RGB -> [npp, 768] patch vectors
// patch vector order (llama.cpp / rustingstrata, verbatim): patch[kx + PS*ky + PS*PS*ch]
// -> kx fastest, ky next, channel slowest. The conv weight [16,16,3,1152] in
// memory order flattens exactly to row-major [768, 1152] = the GEMM B operand,
// so no reordering of the weight is needed.
__global__ void k_patchify_f16(const __half* img, __half* patches, int npx, int npy) {
    const int npp = npx * npy;
    const int imgw = npx * PATCH;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)npp * 768) return;
    int p = (int)(i / 768), v = (int)(i % 768);
    int kx = v % PATCH, ky = (v / PATCH) % PATCH, c = v / (PATCH * PATCH);
    int py = p / npx, px = p % npx;
    patches[i] = img[((size_t)(py * PATCH + ky) * imgw + (px * PATCH + kx)) * 3 + c];
}
// normalize uint8 RGB -> F16: (v/255 - 0.5)/0.5
__global__ void k_norm_f16(const uint8_t* rgb, __half* out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2half(((float)rgb[i] / 255.f - 0.5f) / 0.5f);
}

// axial 2D vision rope (llama.cpp ggml_rope_type_vision / rustingstrata ops::rope_vision):
// pairs (d, d+36) of the head dim; the first 18 pairs take the row (py) angle, the next 18 the column (px) angle
// pair layout over head dim 72: rotate_half pairs (d, d+36), d in 0..35;
// angle for pair d: (d < 18 ? h * invf[d] : w * invf[d-18]), invf[j] = 10000^(-2j/36)
// Vision-encoder M-RoPE (llama.cpp GGML_ROPE_TYPE_VISION / rustingstrata ops::rope_vision):
// head dim d=72 -> half=36 pairs (i, i+36); the first 18 pairs use the row angle (py),
// the next 18 the column angle (px); the frequency exponent restarts inside each section:
//   theta = pos * base^(-2*local/half), local = i (row) or i-18 (column)
// cs holds [row][36] cos then [row][36] sin for the row/column angles.
__global__ void k_rope_axial_vision(__half* qkv, const float* cs, int rows) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int j = blockIdx.y * blockDim.x + threadIdx.x;  // pair index 0..35
    if (j >= 36) return;
    float c = cs[(size_t)r * 72 + j];
    float s = cs[(size_t)r * 72 + 36 + j];
    __half* row = qkv + (size_t)r * (EDIM * 3);
    for (int hd = 0; hd < HEADS; ++hd) {
        __half* q = row + hd * HDIM;
        __half* k = row + EDIM + hd * HDIM;
        for (int part = 0; part < 2; ++part) {
            __half* x = part == 0 ? q : k;
            float x1 = __half2float(x[j]);
            float x2 = __half2float(x[j + 36]);
            x[j] = __float2half(x1 * c - x2 * s);
            x[j + 36] = __float2half(x2 * c + x1 * s);
        }
    }
}
// 2x2 spatial merge reorder (llama.cpp / rustingstrata): the four patches of a block become
// consecutive tokens in (x0,y0),(x1,y0),(x0,y1),(x1,y1) order; blocks row-major.
// src: [NP, EDIM] raster order; dst: same, reordered. (f32 variant)
__global__ void k_reorder_2x2_f32(const float* src, float* dst, int npx, int npp, int m) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= npp) return;
    int dx = q % m;
    int dy = (q / m) % m;
    int b = q / (m * m);
    int mx = npx / m;
    int w2 = b % mx, h2 = b / mx;
    int q2 = (h2 * m + dy) * npx + w2 * m + dx;
    for (int i = threadIdx.y; i < EDIM; i += blockDim.y) {
        dst[(size_t)q * EDIM + i] = src[(size_t)q2 * EDIM + i];
    }
}
// ---------------------------------------------------------------- cuBLAS row-major wrapper
// row-major C[M,N] = op(A)[M,K] @ op(B)[K,N]; A row-major stored [M,K] or [K,M]; B [K,N] or [N,K]
static inline void rm_gemm16(cublasHandle_t h, int M, int N, int K,
                             const __half* A, int lda, bool transA,
                             const __half* B, int ldb, bool transB,
                             __half* C, int ldc, bool c_f32 = false) {
    float alpha = 1.f, beta = 0.f;
    cublasOperation_t ta = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    // column-major identity: C^T = op(B)^T @ op(A)^T
    cublasStatus_t st = cublasGemmEx(h, tb, ta, N, M, K, &alpha, B, CUDA_R_16F, ldb, A, CUDA_R_16F, lda,
                 &beta, C, c_f32 ? CUDA_R_32F : CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[vision] cublasGemmEx failed st=%d M=%d N=%d K=%d ta=%d tb=%d lda=%d ldb=%d ldc=%d\n",
                (int)st, M, N, K, (int)ta, (int)tb, lda, ldb, ldc);
    }
}

// same as rm_gemm16 but accumulates into C (beta=1) for the dual-conv sum
static inline void rm_gemm16_sum(cublasHandle_t h, int M, int N, int K,
                             const __half* A, int lda, bool transA,
                             const __half* B, int ldb, bool transB,
                             __half* C, int ldc) {
    float alpha = 1.f, beta = 1.f;
    cublasOperation_t ta = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasGemmEx(h, tb, ta, N, M, K, &alpha, B, CUDA_R_16F, ldb, A, CUDA_R_16F, lda,
                 &beta, C, CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[vision] cublasGemmEx(sum) failed st=%d\n", (int)st);
    }
}

// custom tiled attention kernels (cublas F16 path on this backend rejects these
// shapes with NOT_SUPPORTED, so attention gemms run on hand-written kernels).
// k_scores: S[row,col] = sum_j Q[row,j]*K[col,j] per head; qkv strided [NP, EDIM*3]
__global__ void k_scores_vision(const __half* __restrict__ qkv, float* __restrict__ S, int qoff, int koff, int head, int npp) {
    __shared__ float qs[32][73];
    __shared__ float ks[32][73];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row = blockIdx.x * 32 + ty;
    int col = blockIdx.y * 32 + ty;  // ks tile row ty must carry column index ty (acc reads ks[tx])
    const int row_c = row < npp ? row : npp - 1;  // clamp for shared loads (no early return: syncthreads)
    const int col_c = col < npp ? col : npp - 1;
    const __half* qrow = qkv + (size_t)row_c * (EDIM * 3) + qoff;  // qoff already head-offset
    const __half* krow = qkv + (size_t)col_c * (EDIM * 3) + koff;
    for (int j = 0; j < HDIM; ++j) qs[ty][j] = __half2float(qrow[j]);
    for (int j = 0; j < HDIM; ++j) ks[ty][j] = __half2float(krow[j]);
    __syncthreads();
    float acc = 0.f;
    for (int j = 0; j < HDIM; ++j) acc += qs[ty][j] * ks[tx][j];
    if (row < npp && blockIdx.y * 32 + tx < npp) S[(size_t)row * npp + (blockIdx.y * 32 + tx)] = acc;
}
// k_pv: O[row,col] = sum_k P[row,k]*V[k,col] per head; V/attn strided
__global__ void k_pv_vision(const __half* __restrict__ P, const __half* __restrict__ qkv,
                            __half* __restrict__ attn, int voff, int head, int npp) {
    __shared__ float ps[32][33];
    __shared__ float vs[32][33];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row = blockIdx.x * 32 + ty;
    int col = blockIdx.y * 32 + tx;
    const int row_c = row < npp ? row : npp - 1;
    float acc = 0.f;
    for (int k0 = 0; k0 < npp; k0 += 32) {
        int kk = k0 + tx;
        ps[ty][tx] = (kk < npp) ? __half2float(P[(size_t)row_c * npp + kk]) : 0.f;
        int vr = k0 + ty;
        vs[ty][tx] = (col < HDIM && vr < npp) ? __half2float(qkv[(size_t)vr * (EDIM * 3) + voff + col]) : 0.f;  // voff already head-offset
        __syncthreads();
        for (int j = 0; j < 32; ++j) acc += ps[ty][j] * vs[j][tx];
        __syncthreads();
    }
    if (col < HDIM && row < npp) attn[(size_t)row * EDIM + (size_t)head * HDIM + col] = __float2half(acc);
}
// generic tiled F16 GEMM: C[M,N](ldc) = A[M,K](lda) @ B[K,N](ldb), f32 accum, f16 out
// (cublas F16 path on this backend is unreliable for these shapes -> hand kernel)
__global__ void k_gemm_vision(const __half* __restrict__ A, const __half* __restrict__ B, __half* __restrict__ C,
                              int M, int N, int K, int lda, int ldb, int ldc, int beta, int c_f32 = 0) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        int ak = k0 + threadIdx.x;
        int bk = k0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? __half2float(A[(size_t)row * lda + ak]) : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? __half2float(B[(size_t)bk * ldb + col]) : 0.f;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 32; ++j) acc += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) {
        float old = c_f32 ? ((float*)C)[(size_t)row * ldc + col] : __half2float(C[(size_t)row * ldc + col]);
        float v = beta ? acc + old : acc;
        if (c_f32) ((float*)C)[(size_t)row * ldc + col] = v;
        else C[(size_t)row * ldc + col] = __float2half(v);
    }
}
static inline void gemm_v(cudaStream_t s, const __half* A, const __half* B, __half* C, int M, int N, int K, int lda, int ldb, int ldc, int beta = 0, int c_f32 = 0) {
    k_gemm_vision<<<dim3((N + 31) / 32, (M + 31) / 32), dim3(32, 32), 0, s>>>(A, B, C, M, N, K, lda, ldb, ldc, beta, c_f32);
}
// ---------------------------------------------------------------- VisionTower
// Weights stay in host RAM; every GEMM streams its weight (<= 42.5 MB) into a
// single 48 MB device scratch first, so VRAM cost is scratch + activations,
// never the 0.9 GB tower. Tensor convention decoded from mmproj: [in, out].
// All biases/pos-emb/ln params are F32 in the file; F16-consuming kernels get
// F16 copies converted once at load; LN params stay F32 on device.
struct VisionTower {
    Mmproj mf;
    std::string path;
    std::map<std::string, std::vector<__half>> w16;
    std::map<std::string, std::vector<float>> w32;
    cublasHandle_t cb = nullptr;
    int pad_id = 248056;
    __half *d_img0 = nullptr, *d_img1 = nullptr, *d_patch0 = nullptr, *d_patch1 = nullptr, *d_h1 = nullptr, *d_h2 = nullptr;
    float* d_P = nullptr;  // residual stream in f32: 27 blocks of f16 residual
    float* d_P2 = nullptr; // reordered (2x2 merged) copy of d_P, fed to the ViT
                            // accumulation decorrelates from the f32 HF reference
    __half *d_qkv = nullptr, *d_attn = nullptr, *d_p16 = nullptr;
    __half *d_cells = nullptr, *d_mm1 = nullptr, *d_vis = nullptr, *d_pos = nullptr;
    __half *d_scratch = nullptr;
    uint8_t* d_rgb = nullptr;
    uint8_t* d_rgb1 = nullptr;
    float* d_rope_cs = nullptr;  // [NP, 72] cos|sin
    __half *d_hq = nullptr, *d_hk = nullptr, *d_hv = nullptr, *d_ho = nullptr;  // per-head contiguous scratch
    float *d_scores = nullptr;
    std::map<std::string, __half*> d_b16;
    std::map<std::string, float*> d_b32;

    ~VisionTower() {
        auto free_h = [](__half*& p)  { if (p) { cudaFree(p); p = nullptr; } };
        auto free_f = [](float*& p)   { if (p) { cudaFree(p); p = nullptr; } };
        auto free_u = [](uint8_t*& p) { if (p) { cudaFree(p); p = nullptr; } };
        free_h(d_img0); free_h(d_img1); free_h(d_patch0); free_h(d_patch1);
        free_h(d_h1); free_h(d_h2); free_h(d_qkv); free_h(d_attn); free_h(d_p16);
        free_h(d_cells); free_h(d_mm1); free_h(d_vis); free_h(d_pos); free_h(d_scratch);
        free_h(d_hq); free_h(d_hk); free_h(d_hv); free_h(d_ho);
        free_f(d_P); free_f(d_P2); free_f(d_rope_cs); free_f(d_scores);
        free_u(d_rgb); free_u(d_rgb1);
        for (auto& kv : d_b16) if (kv.second) cudaFree(kv.second);
        for (auto& kv : d_b32) if (kv.second) cudaFree(kv.second);
        d_b16.clear(); d_b32.clear();
        if (cb) { cublasDestroy(cb); cb = nullptr; }
    }

    static size_t tbytes(const GgufTensor& gt) { size_t n = 1; for (auto d : gt.dims) n *= (size_t)d; return n; }

    bool load(const std::string& p, cudaStream_t s, bool gpu_bufs = true) {
        path = p;
        fprintf(stderr, "[vstage] 1 enter load\n"); fflush(stderr);
        if (!mf.parse_header(p)) return false;
        fprintf(stderr, "[vstage] 2 parse_header done tensors=%zu\n", mf.tensors.size()); fflush(stderr);
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "[vision] cannot open %s\n", p.c_str()); return false; }
        auto rd = [&](const std::string& name) -> bool {
            auto it = mf.tensors.find(name);
            if (it == mf.tensors.end()) { fprintf(stderr, "[vision] missing tensor %s\n", name.c_str()); return false; }
            const GgufTensor& gt = it->second;
            size_t n = tbytes(gt);
            std::vector<uint8_t> raw(n * (gt.type == 0 ? 4 : 2));
            #ifdef _WIN32
            _fseeki64(f, (long long)(mf.data_base + gt.off), SEEK_SET);
#else
            fseeko(f, (off_t)(mf.data_base + gt.off), SEEK_SET);
#endif
            if (fread(raw.data(), 1, raw.size(), f) != raw.size()) { fprintf(stderr, "[vision] short read %s\n", name.c_str()); fclose(f); return false; }
            if (gt.type == 0) { std::vector<float> v(n); memcpy(v.data(), raw.data(), n * 4); w32[name] = std::move(v); }
            else { std::vector<__half> v(n); for (size_t i = 0; i < n; ++i) { uint16_t h; memcpy(&h, raw.data() + i * 2, 2); v[i] = *reinterpret_cast<__half*>(&h); } w16[name] = std::move(v); }
            return true;
        };
        bool ok = true;
        std::vector<std::string> n16;
        std::vector<std::string> n32;
        n16.push_back("v.patch_embd.weight"); n16.push_back("v.patch_embd.weight.1");
        n32.push_back("v.position_embd.weight");
        n32.push_back("v.post_ln.weight");
        n32.push_back("v.post_ln.bias");
        n32.push_back("v.patch_embd.bias");
        for (int i = 0; i < NBLK; ++i) {
            std::string b = "v.blk." + std::to_string(i) + ".";
            n16.push_back(b + "attn_qkv.weight"); n16.push_back(b + "attn_out.weight");
            n16.push_back(b + "ffn_up.weight"); n16.push_back(b + "ffn_down.weight");
            n32.push_back(b + "ln1.weight"); n32.push_back(b + "ln1.bias");
            n32.push_back(b + "ln2.weight"); n32.push_back(b + "ln2.bias");
            n32.push_back(b + "attn_qkv.bias"); n32.push_back(b + "attn_out.bias");
            n32.push_back(b + "ffn_up.bias"); n32.push_back(b + "ffn_down.bias");
        }
        n16.push_back("mm.0.weight"); n16.push_back("mm.2.weight");
        n32.push_back("mm.0.bias"); n32.push_back("mm.2.bias");
        for (auto& n : n16) ok &= rd(n);
        fprintf(stderr, "[vstage] 3 n16 read ok=%d\n", (int)ok); fflush(stderr);
        for (auto& n : n32) ok &= rd(n);
        fprintf(stderr, "[vstage] 4 n32 read ok=%d\n", (int)ok); fflush(stderr);
        // F32 biases (all of them in this mmproj) -> F16 copies for the F16 kernels
        auto to16 = [&](const std::string& src, const std::string& dst) {
            auto it = w32.find(src);
            if (it == w32.end()) { fprintf(stderr, "[vision] missing f32 tensor %s\n", src.c_str()); ok = false; return; }
            const std::vector<float>& sv = it->second;
            std::vector<__half> v(sv.size());
            for (size_t i = 0; i < sv.size(); ++i) v[i] = __float2half(sv[i]);
            w16[dst] = std::move(v);
        };
        to16("v.position_embd.weight", "pos.f16");
        to16("v.patch_embd.bias", "patch_bias.f16");
        fprintf(stderr, "[vstage] 5 to16 done\n"); fflush(stderr);
        for (int i = 0; i < NBLK; ++i) {
            std::string b = "v.blk." + std::to_string(i) + ".";
            to16(b + "attn_qkv.bias", b + "qkv_bias.f16");
            to16(b + "attn_out.bias", b + "out_bias.f16");
            to16(b + "ffn_up.bias", b + "up_bias.f16");
            to16(b + "ffn_down.bias", b + "down_bias.f16");
        }
        to16("mm.0.bias", "mm0_bias.f16");
        to16("mm.2.bias", "mm2_bias.f16");
        // storage convention is [out, in] (HF Linear); gemm kernels want [in, out]:
        // build transposed copies once at load.
        auto tr16 = [&](const std::string& src, const std::string& dst, int R, int C) {
            const std::vector<__half>& s = w16[src];
            std::vector<__half> d((size_t)R * C);
            for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) d[(size_t)c * R + r] = s[(size_t)r * C + c];
            w16[dst] = std::move(d);
        };
        for (int i = 0; i < NBLK; ++i) {
            std::string b = "v.blk." + std::to_string(i) + ".";
            tr16(b + "attn_qkv.weight", b + "Tqkv.w", EDIM * 3, EDIM);
            tr16(b + "attn_out.weight", b + "Tout.w", EDIM, EDIM);
            tr16(b + "ffn_up.weight", b + "Tup.w", FFN, EDIM);
            tr16(b + "ffn_down.weight", b + "Tdown.w", EDIM, FFN);
        }
        tr16("mm.0.weight", "Tmm0.w", EDIM * 4, EDIM * 4);
        tr16("mm.2.weight", "Tmm2.w", PDIM, EDIM * 4);
        // patch conv: storage [16,16,3,1152] with ne[0]=kx fastest ... ne[3]=out slowest,
        // i.e. memory index = j + 768*o (j = patch index kx+16*ky+256*c, o = out).
        // gemm_v wants B row-major [K=768, N=1152] (B[j*1152 + o]): TRANSPOSE at load.
        {
            const std::vector<__half>& s0 = w16["v.patch_embd.weight"];
            const std::vector<__half>& s1 = w16["v.patch_embd.weight.1"];
            std::vector<__half> d0((size_t)768 * EDIM), d1((size_t)768 * EDIM);
            for (int j = 0; j < 768; ++j) {
                for (int o = 0; o < EDIM; ++o) {
                    d0[(size_t)j * EDIM + o] = s0[(size_t)j + (size_t)768 * o];
                    d1[(size_t)j * EDIM + o] = s1[(size_t)j + (size_t)768 * o];
                }
            }
            w16["Tpatch.w0"] = std::move(d0);
            w16["Tpatch.w1"] = std::move(d1);
        }
        // position emb: storage [2304,1152] -> f16 [1152,2304]
        {
            const std::vector<float>& sp = w32["v.position_embd.weight"];
            std::vector<__half> dp((size_t)EDIM * NP);
            for (int p = 0; p < NP; ++p) for (int d = 0; d < EDIM; ++d) dp[(size_t)d * NP + p] = __float2half(sp[(size_t)p * EDIM + d]);
            w16["posT.f16"] = std::move(dp);
        }
        fclose(f);
        if (!ok) return false;
        fprintf(stderr, "[vision] stage: to16 done\n"); fflush(stderr);
        if (!gpu_bufs) {
            build_cpu_weights();
            w16.clear();
            w32.clear();
            fprintf(stderr, "[vision] mmproj loaded on CPU (%d blocks)\n", NBLK);
            return true;
        }
        if (gpu_bufs) {
            if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[vision] cublasCreate failed\n"); return false; }
            fprintf(stderr, "[vstage] 6 cublas ok\n"); fflush(stderr);
            cublasSetStream(cb, s);
        }
        auto cm = [&](void** pp, size_t bytes) { return cudaMalloc(pp, bytes) == cudaSuccess; };
        ok &= cm((void**)&d_vis, (size_t)CELLS * PDIM * 2);  // needed by both paths (splice input)
        if (gpu_bufs) {
            ok &= cm((void**)&d_img0, (size_t)VI * VI * 3 * 2);
        ok &= cm((void**)&d_img1, (size_t)VI * VI * 3 * 2);
            ok &= cm((void**)&d_patch0, (size_t)NP * 768 * 2);
        ok &= cm((void**)&d_patch1, (size_t)NP * 768 * 2);
            ok &= cm((void**)&d_P, (size_t)NP * EDIM * 4);
            ok &= cm((void**)&d_P2, (size_t)NP * EDIM * 4);
            ok &= cm((void**)&d_h1, (size_t)NP * FFN * 2);  // ffn up output is [NP, FFN]
            ok &= cm((void**)&d_h2, (size_t)NP * EDIM * 2);
            ok &= cm((void**)&d_qkv, (size_t)NP * EDIM * 3 * 2);
            ok &= cm((void**)&d_attn, (size_t)NP * EDIM * 2);
            ok &= cm((void**)&d_p16, (size_t)NP * NP * 2);
            ok &= cm((void**)&d_scores, (size_t)NP * NP * 4);
            ok &= cm((void**)&d_cells, (size_t)CELLS * MERGE * MERGE * EDIM * 2);
            ok &= cm((void**)&d_mm1, (size_t)CELLS * MERGE * MERGE * EDIM * 2);
            ok &= cm((void**)&d_pos, w16["posT.f16"].size() * 2);
            ok &= cm((void**)&d_scratch, 48ull << 20);
            ok &= cm((void**)&d_rgb, (size_t)VI * VI * 3);
        ok &= cm((void**)&d_rgb1, (size_t)VI * VI * 3);
            ok &= cm((void**)&d_hq, (size_t)NP * PADHD * 2);
            ok &= cm((void**)&d_hk, (size_t)NP * PADHD * 2);
            ok &= cm((void**)&d_hv, (size_t)NP * PADHD * 2);
            ok &= cm((void**)&d_ho, (size_t)NP * PADHD * 2);
            cudaMemsetAsync(d_hq, 0, (size_t)NP * PADHD * 2, s);
            cudaMemsetAsync(d_hk, 0, (size_t)NP * PADHD * 2, s);
            cudaMemsetAsync(d_hv, 0, (size_t)NP * PADHD * 2, s);
            if (!ok) { fprintf(stderr, "[vision] cudaMalloc failed\n"); return false; }
            fprintf(stderr, "[vision] stage: cudaMallocs done\n"); fflush(stderr);
            cudaMemcpyAsync(d_pos, w16["posT.f16"].data(), w16["posT.f16"].size() * 2, cudaMemcpyHostToDevice, s);
            grid_cap = NP;   // baseline: 48x48 patch grid
            cells_cap = CELLS;
        }
        auto put16 = [&](const std::string& name) {
            __half* dp = nullptr;
            if (!cm((void**)&dp, w16[name].size() * 2)) return false;
            cudaMemcpyAsync(dp, w16[name].data(), w16[name].size() * 2, cudaMemcpyHostToDevice, s);
            d_b16[name] = dp;
            return true;
        };
        auto put32 = [&](const std::string& name) {
            float* dp = nullptr;
            if (!cm((void**)&dp, w32[name].size() * 4)) return false;
            cudaMemcpyAsync(dp, w32[name].data(), w32[name].size() * 4, cudaMemcpyHostToDevice, s);
            d_b32[name] = dp;
            return true;
        };
        ok &= put16("patch_bias.f16");
        for (int i = 0; i < NBLK; ++i) {
            std::string b = "v.blk." + std::to_string(i) + ".";
            ok &= put32(b + "ln1.weight"); ok &= put32(b + "ln1.bias");
            ok &= put32(b + "ln2.weight"); ok &= put32(b + "ln2.bias");
            ok &= put16(b + "qkv_bias.f16"); ok &= put16(b + "out_bias.f16");
            ok &= put16(b + "up_bias.f16"); ok &= put16(b + "down_bias.f16");
        }
        ok &= put32("v.post_ln.weight"); ok &= put32("v.post_ln.bias");
        ok &= put16("mm0_bias.f16"); ok &= put16("mm2_bias.f16");
        {
            const int side = VI / PATCH;  // 48 patches per side
            const int mx = side / MERGE;  // 24 blocks per side
            // rope table indexed by the REORDERED token order (2x2 blocks): token t -> (px, py)
            // cs[t][0..17] = cos(row angle), cs[t][18..35] = cos(col angle); [36..71] = sin
            // theta = pos * base^(-2*local/half), half=36, local restarts per section (18 pairs each)
            std::vector<float> cs((size_t)NP * 72, 0.f);
            const float theta_scale = powf(10000.f, -2.f / 36.f);
            for (int q = 0; q < NP; ++q) {
                int dx = q % MERGE;
                int dy = (q / MERGE) % MERGE;
                int b = q / (MERGE * MERGE);
                int w2 = b % mx, h2 = b / mx;
                int px = w2 * MERGE + dx;  // column
                int py = h2 * MERGE + dy;  // row
                for (int j = 0; j < 18; ++j) {
                    float th_row = py * powf(theta_scale, (float)j);
                    float th_col = px * powf(theta_scale, (float)j);
                    cs[(size_t)q * 72 + j] = cosf(th_row);
                    cs[(size_t)q * 72 + 18 + j] = cosf(th_col);
                    cs[(size_t)q * 72 + 36 + j] = sinf(th_row);
                    cs[(size_t)q * 72 + 36 + 18 + j] = sinf(th_col);
                }
            }
            if (cudaMalloc((void**)&d_rope_cs, cs.size() * 4) != cudaSuccess) { fprintf(stderr, "[vision] rope malloc failed\n"); return false; }
            cudaMemcpyAsync(d_rope_cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, s);
            cudaStreamSynchronize(s);  // cs is a local vector: finish the copy before it dies
            {
                float rb[4];
                cudaMemcpyAsync(rb, d_rope_cs, 4 * 4, cudaMemcpyDeviceToHost, s);
                cudaStreamSynchronize(s);
                printf("[dbg] cs readback [0:4]: %.4f %.4f %.4f %.4f (host: %.4f %.4f %.4f %.4f)\n", rb[0], rb[1], rb[2], rb[3], cs[0], cs[1], cs[2], cs[3]);
                fflush(stdout);
            }
        }
        cudaStreamSynchronize(s);
        if (!ok) { fprintf(stderr, "[vision] device bias upload failed\n"); return false; }
        printf("[vision] mmproj loaded: %d blocks, %d patches -> %d vision tokens (48MB scratch)\n", NBLK, NP, CELLS);
        build_cpu_weights();
        return true;
    }

    // ================= CPU encode path (--vision-cpu) =====================
    // Identical semantics to the GPU tower (cross-validated against the numpy
    // reference), host-only: zero VRAM for the encoder. Weights are kept as f32
    // host copies built once at load.
    std::vector<float> cpu_pos;          // [NP*EDIM] raster order
    std::vector<float> cpu_rope_cs;      // [NP*72] cos|sin per reordered token
    std::vector<float> cpu_patch0, cpu_patch1, cpu_patch_bias;
    struct CpuBlk {
        std::vector<float> ln1w, ln1b, ln2w, ln2b;
        std::vector<float> qkv, qkvb;    // [EDIM][EDIM*3] in-major
        std::vector<float> out, outb;    // [EDIM][EDIM]
        std::vector<float> up, upb;      // [EDIM][FFN]
        std::vector<float> down, downb;  // [FFN][EDIM]
    };
    std::vector<CpuBlk> cpu_blks;
    std::vector<float> cpu_postln_w, cpu_postln_b, cpu_mm0, cpu_mm0b, cpu_mm2, cpu_mm2b;
    bool cpu_fast = false;  // Weight layout and kernel must agree for the tower lifetime.

    static void cpu_gelu_row(float* x, int n) {
        for (int i = 0; i < n; ++i) x[i] = 0.5f * x[i] * (1.f + erff(x[i] * 0.70710678118654752f));
    }
    static void cpu_bias_gelu(float* x, int rows, int cols, const float* bias, int nthreads) {
        auto work = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                float* xr = x + (size_t)r * cols;
                for (int o = 0; o < cols; ++o) xr[o] += bias[o];
                cpu_gelu_row(xr, cols);
            }
        };
        if (nthreads <= 1 || rows < 2 * nthreads) { work(0, rows); return; }
        std::vector<std::thread> ts;
        int chunk = (rows + nthreads - 1) / nthreads;
        for (int t = 0; t < nthreads; ++t) {
            int a = t * chunk, b = std::min(rows, a + chunk);
            if (a < b) ts.emplace_back(work, a, b);
        }
        for (auto& th : ts) th.join();
    }
#ifdef __AVX2__
    static inline float qv_hsum256(__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ps(lo, _mm_shuffle_ps(lo, lo, 1));
        return _mm_cvtss_f32(lo);
    }
#endif
    void cpu_matmul(const float* x, int M, int K, const float* W, int N, float* y, int beta, int nthreads) {
        auto work = [&](int m0, int m1) {
#if QVISION_CPU_AVX2_TARGET
            if (cpu_fast) {
                qvision_cpu::gemm_packed6x16_avx2(x, K, W, N, y, beta, m0, m1);
                return;
            }
#endif
            int r0 = m0;
            // tile 4 rows: reuse each W stream 4x, x held in regs; same k/fp32 order as scalar
            const int RT = 4;
            for (; r0 + RT <= m1; r0 += RT) {
                const float* __restrict x0 = x + (size_t)r0 * K;
                const float* __restrict x1 = x + (size_t)(r0 + 1) * K;
                const float* __restrict x2 = x + (size_t)(r0 + 2) * K;
                const float* __restrict x3 = x + (size_t)(r0 + 3) * K;
                float* __restrict y0 = y + (size_t)r0 * N;
                float* __restrict y1 = y + (size_t)(r0 + 1) * N;
                float* __restrict y2 = y + (size_t)(r0 + 2) * N;
                float* __restrict y3 = y + (size_t)(r0 + 3) * N;
                if (!beta) for (int n = 0; n < N; ++n) { y0[n] = 0.f; y1[n] = 0.f; y2[n] = 0.f; y3[n] = 0.f; }
                for (int k = 0; k < K; ++k) {
                    const float xv0 = x0[k], xv1 = x1[k], xv2 = x2[k], xv3 = x3[k];
                    const float* __restrict wr = W + (size_t)k * N;
                    for (int n = 0; n < N; ++n) {
                        const float wv = wr[n];
                        y0[n] += xv0 * wv;
                        y1[n] += xv1 * wv;
                        y2[n] += xv2 * wv;
                        y3[n] += xv3 * wv;
                    }
                }
            }
            // Remaining rows of the portable kernel.
            for (; r0 < m1; ++r0) {
                const float* __restrict xr = x + (size_t)r0 * K;
                float* __restrict yr = y + (size_t)r0 * N;
                if (!beta) for (int n = 0; n < N; ++n) yr[n] = 0.f;
                for (int k = 0; k < K; ++k) {
                    float xv = xr[k];
                    const float* __restrict wr = W + (size_t)k * N;
                    for (int n = 0; n < N; ++n) yr[n] += xv * wr[n];
                }
            }
        };
        if (nthreads <= 1) { work(0, M); return; }
        std::vector<std::thread> ts;
        int chunk = (M + nthreads - 1) / nthreads;
        for (int t = 0; t < nthreads; ++t) {
            int m0 = t * chunk, m1 = std::min(M, m0 + chunk);
            if (m0 >= m1) break;
            ts.emplace_back(work, m0, m1);
        }
        for (auto& th : ts) th.join();
    }

    void build_cpu_weights() {
        static_assert(EDIM % 16 == 0 && FFN % 16 == 0 && PDIM % 16 == 0);
        cpu_fast = qvision_cpu::has_avx2();
        cpu_pos = w32["v.position_embd.weight"];  // [48*48*EDIM] f32, raster; resized per grid
        auto to_f32 = [](const std::vector<__half>& v) {
            std::vector<float> o(v.size());
            for (size_t i = 0; i < v.size(); ++i) o[i] = __half2float(v[i]);
            return o;
        };
        // patch convs: w16 Tpatch.w0/w1 are already [768][EDIM] in-major
        cpu_patch0 = to_f32(w16["Tpatch.w0"]);
        cpu_patch1 = to_f32(w16["Tpatch.w1"]);
        if (cpu_fast) {
            for (auto* w : {&cpu_patch0, &cpu_patch1}) {
                std::vector<float> packed(w->size());
                qvision_cpu::pack_weights(w->data(), 768, EDIM, packed.data());
                w->swap(packed);
            }
        }
        cpu_patch_bias = w32["v.patch_embd.bias"];
        cpu_postln_w = w32["v.post_ln.weight"];
        cpu_postln_b = w32["v.post_ln.bias"];
        auto transp = [this](const std::vector<__half>& s, int R, int C) {
            // file row-major [R][C] -> [C][R] in-major
            std::vector<float> d((size_t)R * C);
            // Fuse [R][C] -> [R/16][C][16] into conversion. Keep only one layout.
            for (int r = 0; r < R; ++r) {
                const size_t offset = cpu_fast ? size_t(r / 16) * C * 16 + r % 16 : r;
                const int stride = cpu_fast ? 16 : R;
                for (int c = 0; c < C; ++c)
                    d[offset + c * stride] = __half2float(s[(size_t)r * C + c]);
            }
            return d;
        };
        cpu_blks.resize(NBLK);
        for (int i = 0; i < NBLK; ++i) {
            std::string b = "v.blk." + std::to_string(i) + ".";
            CpuBlk& cb = cpu_blks[i];
            cb.ln1w = w32[b + "ln1.weight"]; cb.ln1b = w32[b + "ln1.bias"];
            cb.ln2w = w32[b + "ln2.weight"]; cb.ln2b = w32[b + "ln2.bias"];
            cb.qkv = transp(w16[b + "attn_qkv.weight"], EDIM * 3, EDIM);
            cb.qkvb = w32[b + "attn_qkv.bias"];
            cb.out = transp(w16[b + "attn_out.weight"], EDIM, EDIM);
            cb.outb = w32[b + "attn_out.bias"];
            cb.up = transp(w16[b + "ffn_up.weight"], FFN, EDIM);
            cb.upb = w32[b + "ffn_up.bias"];
            cb.down = transp(w16[b + "ffn_down.weight"], EDIM, FFN);
            cb.downb = w32[b + "ffn_down.bias"];
        }
        cpu_mm0 = transp(w16["mm.0.weight"], EDIM * 4, EDIM * 4);
        cpu_mm0b = w32["mm.0.bias"];
        cpu_mm2 = transp(w16["mm.2.weight"], PDIM, EDIM * 4);
        cpu_mm2b = w32["mm.2.bias"];
        fprintf(stderr, "[vision] cpu weights built (%d threads available, %s)\n", std::thread::hardware_concurrency(),
                cpu_fast ? "packed avx2" : "portable");
    }

    // ================= runtime grid + per-grid tables =====================
    // The tower runs on an arbitrary patch grid (npx, npy) from smart_resize;
    // merged cells = (npx/MERGE)*(npy/MERGE). Buffers are lazily (re)allocated.
    int grid_npx = 0, grid_npy = 0, grid_cap = 0, cells_cap = 0;

    // rope cos/sin table for the current grid (reordered token order), host side
    std::vector<float> build_rope_cs(int npx, int npy) const {
        const int npp = npx * npy;
        const int mx = npx / MERGE;
        std::vector<float> cs((size_t)npp * 72, 0.f);
        const float theta_scale = powf(10000.f, -2.f / 36.f);
        for (int q = 0; q < npp; ++q) {
            int dx = q % MERGE, dy = (q / MERGE) % MERGE, b = q / (MERGE * MERGE);
            int w2 = b % mx, h2 = b / mx;
            int px = w2 * MERGE + dx, py = h2 * MERGE + dy;
            for (int j = 0; j < 18; ++j) {
                float th_row = py * powf(theta_scale, (float)j);
                float th_col = px * powf(theta_scale, (float)j);
                cs[(size_t)q * 72 + j] = cosf(th_row);
                cs[(size_t)q * 72 + 18 + j] = cosf(th_col);
                cs[(size_t)q * 72 + 36 + j] = sinf(th_row);
                cs[(size_t)q * 72 + 36 + 18 + j] = sinf(th_col);
            }
        }
        return cs;
    }
    // bilinear-resize the learned 48x48 position embedding to (npx, npy)
    std::vector<float> resize_pos(int npx, int npy) const {
        const int src = VI / PATCH;  // 48
        std::vector<float> out((size_t)npx * npy * EDIM);
        for (int ty = 0; ty < npy; ++ty) {
            for (int tx = 0; tx < npx; ++tx) {
                float sy = ((ty + 0.5f) * src / npy) - 0.5f;
                float sx = ((tx + 0.5f) * src / npx) - 0.5f;
                // Clamp before computing weights so upsampling replicates the top and left edges.
                sy = std::clamp(sy, 0.f, float(src - 1));
                sx = std::clamp(sx, 0.f, float(src - 1));
                int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
                float fy = sy - y0, fx = sx - x0;
                int y1 = std::min(src - 1, y0 + 1), x1 = std::min(src - 1, x0 + 1);
                for (int o = 0; o < EDIM; ++o) {
                    float a = cpu_pos[((size_t)y0 * src + x0) * EDIM + o];
                    float b = cpu_pos[((size_t)y0 * src + x1) * EDIM + o];
                    float c = cpu_pos[((size_t)y1 * src + x0) * EDIM + o];
                    float d = cpu_pos[((size_t)y1 * src + x1) * EDIM + o];
                    out[((size_t)ty * npx + tx) * EDIM + o] =
                        a * (1 - fy) * (1 - fx) + b * (1 - fy) * fx + c * fy * (1 - fx) + d * fy * fx;
                }
            }
        }
        return out;
    }
    // (re)allocate grid-dependent device buffers for npx x npy
    bool ensure_gpu_bufs(int npx, int npy, cudaStream_t s) {
        const int npp = npx * npy;
        const int ncl = (npx / MERGE) * (npy / MERGE);
        if (npp <= grid_cap) return true;
        const int old = grid_cap;
        grid_cap = npp;
        auto re = [&](void** pp, size_t bytes) {
            if (*pp) cudaFree(*pp);
            *pp = nullptr;
            return cudaMalloc(pp, bytes) == cudaSuccess;
        };
        bool ok = true;
        ok &= re((void**)&d_img0, (size_t)npp * PATCH * PATCH * 3 * 2);
        ok &= re((void**)&d_img1, (size_t)npp * PATCH * PATCH * 3 * 2);
        ok &= re((void**)&d_patch0, (size_t)npp * 768 * 2);
        ok &= re((void**)&d_patch1, (size_t)npp * 768 * 2);
        ok &= re((void**)&d_P, (size_t)npp * EDIM * 4);
        ok &= re((void**)&d_P2, (size_t)npp * EDIM * 4);
        ok &= re((void**)&d_h1, (size_t)npp * FFN * 2);
        ok &= re((void**)&d_h2, (size_t)npp * EDIM * 2);
        ok &= re((void**)&d_qkv, (size_t)npp * EDIM * 3 * 2);
        ok &= re((void**)&d_attn, (size_t)npp * EDIM * 2);
        ok &= re((void**)&d_p16, (size_t)npp * npp * 2);
        ok &= re((void**)&d_scores, (size_t)npp * npp * 4);
        ok &= re((void**)&d_cells, (size_t)ncl * MERGE * MERGE * EDIM * 2);
        ok &= re((void**)&d_mm1, (size_t)ncl * MERGE * MERGE * EDIM * 2);
        ok &= re((void**)&d_pos, (size_t)npp * EDIM * 2);
        ok &= re((void**)&d_rgb, (size_t)npp * PATCH * PATCH * 3);
        ok &= re((void**)&d_rgb1, (size_t)npp * PATCH * PATCH * 3);
        ok &= re((void**)&d_rope_cs, (size_t)npp * 72 * 4);
        if (ncl > cells_cap) {
            cells_cap = ncl;
            if (d_vis) cudaFree(d_vis);
            d_vis = nullptr;
            ok &= cudaMalloc((void**)&d_vis, (size_t)ncl * PDIM * 2) == cudaSuccess;
        }
        if (!ok) { fprintf(stderr, "[vision] ensure_gpu_bufs failed for %dx%d\n", npx, npy); return false; }
        (void)old; (void)s;
        return true;
    }

    bool forward_cpu(const uint8_t* rgb, int npx, int npy) {
        return forward_cpu(rgb, rgb, npx, npy);
    }
    bool forward_cpu(const uint8_t* rgb0, const uint8_t* rgb1, int npx, int npy) {
        auto t0 = std::chrono::steady_clock::now();
        int NT = std::max(1u, std::thread::hardware_concurrency());
        if (const char* e = getenv("Q4_CPU_THREADS")) NT = std::max(1, atoi(e));
        const int npp = npx * npy;
        const int ncl = (npx / MERGE) * (npy / MERGE);
        const int imgw = npx * PATCH;
        std::vector<float> img((size_t)imgw * (npy * PATCH) * 3);
        for (size_t i = 0; i < img.size(); ++i) img[i] = ((float)rgb0[i] / 255.f - 0.5f) / 0.5f;
        std::vector<float> img1((size_t)imgw * (npy * PATCH) * 3);
        for (size_t i = 0; i < img1.size(); ++i) img1[i] = ((float)rgb1[i] / 255.f - 0.5f) / 0.5f;
        std::vector<float> patch((size_t)npp * 768), patch1((size_t)npp * 768);
        for (int p = 0; p < npp; ++p) {
            int py = p / npx, px = p % npx;
            for (int ky = 0; ky < PATCH; ++ky) for (int kx = 0; kx < PATCH; ++kx) for (int c = 0; c < 3; ++c) {
                size_t base = (size_t)((py * PATCH + ky) * imgw + (px * PATCH + kx)) * 3 + c;
                size_t pj = (size_t)p * 768 + kx + PATCH * ky + PATCH * PATCH * c;
                patch[pj] = img[base];
                patch1[pj] = img1[base];
            }
        }
        std::vector<float> x((size_t)npp * EDIM);
        cpu_matmul(patch.data(), npp, 768, cpu_patch0.data(), EDIM, x.data(), 0, NT);
        cpu_matmul(patch1.data(), npp, 768, cpu_patch1.data(), EDIM, x.data(), 1, NT);
        for (int p = 0; p < npp; ++p) for (int o = 0; o < EDIM; ++o) x[(size_t)p * EDIM + o] += cpu_patch_bias[o];
        {
            std::vector<float> pos = resize_pos(npx, npy);
            for (int p = 0; p < npp; ++p) for (int o = 0; o < EDIM; ++o) x[(size_t)p * EDIM + o] += pos[(size_t)p * EDIM + o];
        }
        // 2x2 reorder into block order
        {
            const int mx = npx / MERGE;
            std::vector<float> y((size_t)npp * EDIM);
            for (int q = 0; q < npp; ++q) {
                int dx = q % MERGE, dy = (q / MERGE) % MERGE, b = q / (MERGE * MERGE);
                int w2 = b % mx, h2 = b / mx;
                int q2 = (h2 * MERGE + dy) * npx + w2 * MERGE + dx;
                memcpy(&y[(size_t)q * EDIM], &x[(size_t)q2 * EDIM], EDIM * 4);
            }
            x.swap(y);
        }
        std::vector<float> q((size_t)npp * EDIM), k((size_t)npp * EDIM), v((size_t)npp * EDIM);
        std::vector<float> h((size_t)npp * EDIM), qkv((size_t)npp * EDIM * 3);
        std::vector<float> attn((size_t)npp * EDIM);
        const std::vector<float> rope_cs = build_rope_cs(npx, npy);
        for (int il = 0; il < NBLK; ++il) {
            const CpuBlk& cb = cpu_blks[il];
            // ln1
            auto ln = [&](const float* w, const float* bs) {
                auto work = [&](int m0, int m1) {
                    for (int m = m0; m < m1; ++m) {
                        const float* xr = x.data() + (size_t)m * EDIM;
                        float* hr = h.data() + (size_t)m * EDIM;
#ifdef __AVX2__
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        for (int d = 0; d < EDIM; d += 32) {
                            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(xr + d));
                            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(xr + d + 8));
                            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(xr + d + 16));
                            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(xr + d + 24));
                        }
                        float mu = qv_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) / EDIM;
                        __m256 bmu = _mm256_broadcast_ss(&mu);
                        a0 = a1 = a2 = a3 = _mm256_setzero_ps();
                        for (int d = 0; d < EDIM; d += 32) {
                            __m256 t0 = _mm256_sub_ps(_mm256_loadu_ps(xr + d), bmu);
                            __m256 t1 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 8), bmu);
                            __m256 t2 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 16), bmu);
                            __m256 t3 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 24), bmu);
                            a0 = _mm256_fmadd_ps(t0, t0, a0); a1 = _mm256_fmadd_ps(t1, t1, a1);
                            a2 = _mm256_fmadd_ps(t2, t2, a2); a3 = _mm256_fmadd_ps(t3, t3, a3);
                        }
                        float var = qv_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) / EDIM;
                        float inv = 1.f / sqrtf(var + 1e-6f);
                        __m256 binv = _mm256_broadcast_ss(&inv);
                        for (int d = 0; d < EDIM; d += 8) {
                            __m256 xv = _mm256_sub_ps(_mm256_loadu_ps(xr + d), bmu);
                            _mm256_storeu_ps(hr + d, _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(xv, binv), _mm256_loadu_ps(w + d)), _mm256_loadu_ps(bs + d)));
                        }
#else
                        float mu = 0, var = 0;
                        for (int d = 0; d < EDIM; ++d) mu += xr[d];
                        mu /= EDIM;
                        for (int d = 0; d < EDIM; ++d) { float t = xr[d] - mu; var += t * t; }
                        var /= EDIM;
                        float inv = 1.f / sqrtf(var + 1e-6f);
                        for (int d = 0; d < EDIM; ++d) hr[d] = (xr[d] - mu) * inv * w[d] + bs[d];
#endif
                    }
                };
                std::vector<std::thread> ts;
                int chunk = (npp + NT - 1) / NT;
                for (int t = 0; t < NT; ++t) { int a = t * chunk, b = std::min(npp, a + chunk); if (a < b) ts.emplace_back(work, a, b); }
                for (auto& th : ts) th.join();
            };
            ln(cb.ln1w.data(), cb.ln1b.data());
            cpu_matmul(h.data(), npp, EDIM, cb.qkv.data(), EDIM * 3, qkv.data(), 0, NT);
            for (int p = 0; p < npp; ++p) for (int o = 0; o < EDIM * 3; ++o) qkv[(size_t)p * EDIM * 3 + o] += cb.qkvb[o];
            for (int p = 0; p < npp; ++p) {
                memcpy(&q[(size_t)p * EDIM], &qkv[(size_t)p * EDIM * 3], EDIM * 4);
                memcpy(&k[(size_t)p * EDIM], &qkv[(size_t)p * EDIM * 3 + EDIM], EDIM * 4);
                memcpy(&v[(size_t)p * EDIM], &qkv[(size_t)p * EDIM * 3 + EDIM * 2], EDIM * 4);
            }
            // vision rope on q,k
            auto rope = [&](float* arr) {
                auto work = [&](int m0, int m1) {
                    for (int t = m0; t < m1; ++t) {
                        const float* cs = rope_cs.data() + (size_t)t * 72;
                        for (int hd = 0; hd < HEADS; ++hd) {
                            float* xh = arr + (size_t)t * EDIM + hd * HDIM;
                            for (int j = 0; j < 36; ++j) {
                                float c = cs[j], s = cs[36 + j];
                                float x1 = xh[j], x2 = xh[j + 36];
                                xh[j] = x1 * c - x2 * s;
                                xh[j + 36] = x2 * c + x1 * s;
                            }
                        }
                    }
                };
                std::vector<std::thread> ts;
                int chunk = (npp + NT - 1) / NT;
                for (int t = 0; t < NT; ++t) { int a = t * chunk, b = std::min(npp, a + chunk); if (a < b) ts.emplace_back(work, a, b); }
                for (auto& th : ts) th.join();
            };
            rope(q.data()); rope(k.data());
            // QKV is dead after splitting. Reuse it for contiguous per-head scans.
            float* kh = qkv.data();
            float* vh = kh + (size_t)npp * EDIM;
            for (int hd = 0; hd < HEADS; ++hd) {
                for (int row = 0; row < npp; ++row) {
                    size_t dst = ((size_t)hd * npp + row) * HDIM;
                    size_t src = (size_t)row * EDIM + hd * HDIM;
                    memcpy(kh + dst, k.data() + src, HDIM * sizeof(float));
                    memcpy(vh + dst, v.data() + src, HDIM * sizeof(float));
                }
            }
            // attention per head, parallel over query rows
            {
                auto work = [&](int m0, int m1) {
                    std::vector<float> sc((size_t)npp);  // per-thread: no race
                    for (int hd = 0; hd < HEADS; ++hd) {
                        for (int t = m0; t < m1; ++t) {
                            const float* __restrict qr = q.data() + (size_t)t * EDIM + hd * HDIM;
                            float mxv = -1e30f, sum = 0;
                            for (int s2 = 0; s2 < npp; ++s2) {
                                const float* __restrict kr = kh + ((size_t)hd * npp + s2) * HDIM;
#ifdef __AVX2__
                                __m256 v = _mm256_setzero_ps();
                                for (int j = 0; j < HDIM; j += 8)
                                    v = _mm256_fmadd_ps(_mm256_loadu_ps(qr + j), _mm256_loadu_ps(kr + j), v);
                                float d = qv_hsum256(v);
#else
                                float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                                int j = 0;
                                for (; j + 4 <= HDIM; j += 4) {
                                    d0 += qr[j] * kr[j]; d1 += qr[j + 1] * kr[j + 1];
                                    d2 += qr[j + 2] * kr[j + 2]; d3 += qr[j + 3] * kr[j + 3];
                                }
                                for (; j < HDIM; ++j) d0 += qr[j] * kr[j];
                                float d = (d0 + d1) + (d2 + d3);
#endif
                                d *= 1.f / sqrtf((float)HDIM);
                                sc[s2] = d;
                                if (d > mxv) mxv = d;
                            }
                            for (int s2 = 0; s2 < npp; ++s2) { sc[s2] = expf(sc[s2] - mxv); sum += sc[s2]; }
                            float inv = 1.f / sum;
                            float* __restrict orow = attn.data() + (size_t)t * EDIM + hd * HDIM;
                            for (int j = 0; j < HDIM; ++j) orow[j] = 0.f;
                            for (int s2 = 0; s2 < npp; ++s2) {
                                float pv = sc[s2] * inv;
                                const float* __restrict vr = vh + ((size_t)hd * npp + s2) * HDIM;
#ifdef __AVX2__
                                __m256 b = _mm256_broadcast_ss(&pv);
                                for (int j = 0; j < HDIM; j += 8)
                                    _mm256_storeu_ps(orow + j, _mm256_fmadd_ps(b, _mm256_loadu_ps(vr + j), _mm256_loadu_ps(orow + j)));
#else
                                for (int j = 0; j < HDIM; ++j) orow[j] += pv * vr[j];
#endif
                            }
                        }
                    }
                };
                std::vector<std::thread> ts;
                int chunk = (npp + NT - 1) / NT;
                for (int t = 0; t < NT; ++t) { int a = t * chunk, b = std::min(npp, a + chunk); if (a < b) ts.emplace_back(work, a, b); }
                for (auto& th : ts) th.join();
            }
            std::vector<float> ao((size_t)npp * EDIM);
            cpu_matmul(attn.data(), npp, EDIM, cb.out.data(), EDIM, ao.data(), 0, NT);
            for (int p = 0; p < npp; ++p) for (int o = 0; o < EDIM; ++o) x[(size_t)p * EDIM + o] += ao[(size_t)p * EDIM + o] + cb.outb[o];
            ln(cb.ln2w.data(), cb.ln2b.data());
            std::vector<float> up((size_t)npp * FFN);
            cpu_matmul(h.data(), npp, EDIM, cb.up.data(), FFN, up.data(), 0, NT);
            cpu_bias_gelu(up.data(), npp, FFN, cb.upb.data(), NT);
            std::vector<float> dn((size_t)npp * EDIM);
            cpu_matmul(up.data(), npp, FFN, cb.down.data(), EDIM, dn.data(), 0, NT);
            for (int p = 0; p < npp; ++p) for (int o = 0; o < EDIM; ++o) x[(size_t)p * EDIM + o] += dn[(size_t)p * EDIM + o] + cb.downb[o];
        }
        // post ln
        {
            auto work = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const float* xr = x.data() + (size_t)m * EDIM;
                    float* hr = h.data() + (size_t)m * EDIM;
#ifdef __AVX2__
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    for (int d = 0; d < EDIM; d += 32) {
                        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(xr + d));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(xr + d + 8));
                        a2 = _mm256_add_ps(a2, _mm256_loadu_ps(xr + d + 16));
                        a3 = _mm256_add_ps(a3, _mm256_loadu_ps(xr + d + 24));
                    }
                    float mu = qv_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) / EDIM;
                    __m256 bmu = _mm256_broadcast_ss(&mu);
                    a0 = _mm256_setzero_ps(); a1 = _mm256_setzero_ps(); a2 = _mm256_setzero_ps(); a3 = _mm256_setzero_ps();
                    for (int d = 0; d < EDIM; d += 32) {
                        __m256 t0 = _mm256_sub_ps(_mm256_loadu_ps(xr + d), bmu);
                        __m256 t1 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 8), bmu);
                        __m256 t2 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 16), bmu);
                        __m256 t3 = _mm256_sub_ps(_mm256_loadu_ps(xr + d + 24), bmu);
                        a0 = _mm256_fmadd_ps(t0, t0, a0); a1 = _mm256_fmadd_ps(t1, t1, a1);
                        a2 = _mm256_fmadd_ps(t2, t2, a2); a3 = _mm256_fmadd_ps(t3, t3, a3);
                    }
                    float var = qv_hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) / EDIM;
                    float inv = 1.f / sqrtf(var + 1e-6f);
                    __m256 binv = _mm256_broadcast_ss(&inv);
                    for (int d = 0; d < EDIM; d += 8) {
                        __m256 xv = _mm256_sub_ps(_mm256_loadu_ps(xr + d), bmu);
                        _mm256_storeu_ps(hr + d, _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(xv, binv), _mm256_loadu_ps(cpu_postln_w.data() + d)), _mm256_loadu_ps(cpu_postln_b.data() + d)));
                    }
#else
                    float mu = 0, var = 0;
                    for (int d = 0; d < EDIM; ++d) mu += xr[d];
                    mu /= EDIM;
                    for (int d = 0; d < EDIM; ++d) { float t = xr[d] - mu; var += t * t; }
                    var /= EDIM;
                    float inv = 1.f / sqrtf(var + 1e-6f);
                    for (int d = 0; d < EDIM; ++d) hr[d] = (xr[d] - mu) * inv * cpu_postln_w[d] + cpu_postln_b[d];
#endif
                }
            };
            std::vector<std::thread> ts;
            int chunk = (npp + NT - 1) / NT;
            for (int t = 0; t < NT; ++t) { int a = t * chunk, b = std::min(npp, a + chunk); if (a < b) ts.emplace_back(work, a, b); }
            for (auto& th : ts) th.join();
        }
        // merger: cells are consecutive 4-token blocks; mm0+gelu, mm2+bias
        std::vector<float> cells((size_t)ncl * EDIM * 4);
        memcpy(cells.data(), h.data(), (size_t)ncl * EDIM * 4 * 4);
        std::vector<float> mm1((size_t)ncl * EDIM * 4);
        cpu_matmul(cells.data(), ncl, EDIM * 4, cpu_mm0.data(), EDIM * 4, mm1.data(), 0, NT);
        cpu_bias_gelu(mm1.data(), ncl, EDIM * 4, cpu_mm0b.data(), NT);
        std::vector<float> vis((size_t)ncl * PDIM);
        cpu_matmul(mm1.data(), ncl, EDIM * 4, cpu_mm2.data(), PDIM, vis.data(), 0, NT);
        for (int c = 0; c < ncl; ++c) for (int o = 0; o < PDIM; ++o) vis[(size_t)c * PDIM + o] += cpu_mm2b[o];
        // hand to the GPU splice path as F16 in d_vis
        if (ncl > cells_cap) {
            if (d_vis) cudaFree(d_vis);
            d_vis = nullptr;
            if (cudaMalloc((void**)&d_vis, (size_t)ncl * PDIM * 2) != cudaSuccess) return false;
            cells_cap = ncl;
        }
        std::vector<__half> vh((size_t)ncl * PDIM);
        for (size_t i = 0; i < vh.size(); ++i) vh[i] = __float2half(vis[i]);
        cudaMemcpyAsync(d_vis, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice, nullptr);
        cudaStreamSynchronize(nullptr);
        auto t1 = std::chrono::steady_clock::now();
        printf("[vision] cpu encode %dx%d patches: %.2f s (%d threads)\n", npx, npy,
               std::chrono::duration<double>(t1 - t0).count(), NT);
        fflush(stdout);
        return true;
    }

    bool dbg = false;
    void dbg_dump_f32(const char* tag, const float* buf, size_t n, cudaStream_t s) {
        std::vector<float> h(n);
        cudaMemcpyAsync(h.data(), buf, n * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        std::string path = std::string("D:/WorkSpace/q4_vision/dbg_") + tag + ".bin";
        FILE* fo = fopen(path.c_str(), "wb");
        if (fo) { fwrite(h.data(), 1, n * 4, fo); fclose(fo); }
        printf("[dbgdump] %s -> %s\n", tag, path.c_str());
        fflush(stdout);
    }
    void dbg_dump(const char* tag, const void* buf, size_t bytes, cudaStream_t s) {
        std::vector<uint8_t> h(bytes);
        cudaMemcpyAsync(h.data(), buf, bytes, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        std::string path = std::string("D:/WorkSpace/q4_vision/dbg_") + tag + ".bin";
        FILE* fo = fopen(path.c_str(), "wb");
        if (fo) { fwrite(h.data(), 1, bytes, fo); fclose(fo); }
        printf("[dbgdump] %s -> %s (%zu bytes)\n", tag, path.c_str(), bytes);
        fflush(stdout);
    }    void dbg_stats(const char* tag, const __half* buf, size_t n, cudaStream_t s) {
        std::vector<__half> h(n);
        cudaMemcpyAsync(h.data(), buf, n * 2, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        double sum = 0, sum2 = 0; size_t nan = 0;
        for (size_t i = 0; i < n; ++i) { float v = __half2float(h[i]); if (std::isnan(v)) { nan++; continue; } sum += v; sum2 += (double)v * v; }
        size_t m = n - nan;
        printf("[dbg] %s: mean=%.4f std=%.4f nan=%zu/%zu\n", tag, m ? (float)(sum / m) : 0.f, m ? (float)sqrt(sum2 / m - (sum / m) * (sum / m)) : 0.f, nan, n);
        fflush(stdout);
    }
    void dbg_stats_f32(const char* tag, const float* buf, size_t n, cudaStream_t s) {
        std::vector<float> h(n);
        cudaMemcpyAsync(h.data(), buf, n * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        double sum = 0, sum2 = 0; size_t nan = 0;
        for (size_t i = 0; i < n; ++i) { float v = h[i]; if (std::isnan(v)) { nan++; continue; } sum += v; sum2 += (double)v * v; }
        size_t m = n - nan;
        printf("[dbg] %s: mean=%.4f std=%.4f nan=%zu/%zu\n", tag, m ? (float)(sum / m) : 0.f, m ? (float)sqrt(sum2 / m - (sum / m) * (sum / m)) : 0.f, nan, n);
        fflush(stdout);
    }
    void w2dev(const std::string& name, cudaStream_t s) {
        cudaMemcpyAsync(d_scratch, w16[name].data(), w16[name].size() * 2, cudaMemcpyHostToDevice, s);
    }

    // rgb uint8 [768*768*3] -> d_vis [576, 2048] F16
    bool forward(const uint8_t* rgb, cudaStream_t s, int npx, int npy) {
        return forward_pair(rgb, rgb, s, npx, npy);
    }
    bool forward_pair(const uint8_t* rgb0, const uint8_t* rgb1, cudaStream_t s, int npx, int npy) {
        const int npp = npx * npy;
        const int ncl = (npx / MERGE) * (npy / MERGE);
        const size_t n_img = (size_t)npx * PATCH * (size_t)npy * PATCH * 3;
        const size_t n_pe = (size_t)npp * EDIM;
        if (!ensure_gpu_bufs(npx, npy, s)) return false;
        cudaMemcpyAsync(d_rgb, rgb0, n_img, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_rgb1, rgb1, n_img, cudaMemcpyHostToDevice, s);
        k_norm_f16<<<(int)((n_img + 255) / 256), 256, 0, s>>>(d_rgb, d_img0, n_img);
        k_norm_f16<<<(int)((n_img + 255) / 256), 256, 0, s>>>(d_rgb1, d_img1, n_img);
        k_patchify_f16<<<(int)((npp * 768ull + 255) / 256), 256, 0, s>>>(d_img0, d_patch0, npx, npy);
        k_patchify_f16<<<(int)((npp * 768ull + 255) / 256), 256, 0, s>>>(d_img1, d_patch1, npx, npy);
        w2dev("Tpatch.w0", s);
        gemm_v(s, d_patch0, (__half*)d_scratch, (__half*)d_P, npp, EDIM, 768, 768, EDIM, EDIM, 0, 1);
        w2dev("Tpatch.w1", s);
        gemm_v(s, d_patch1, (__half*)d_scratch, (__half*)d_P, npp, EDIM, 768, 768, EDIM, EDIM, 1, 1);
        k_add_bias_f32<<<(int)((n_pe + 255) / 256), 256, 0, s>>>(d_P, d_b16["patch_bias.f16"], npp, EDIM);
        // per-grid position embedding: bilinear resize of the learned 48x48 table
        {
            std::vector<float> pos = resize_pos(npx, npy);
            std::vector<__half> posh(pos.size());
            for (size_t i = 0; i < pos.size(); ++i) posh[i] = __float2half(pos[i]);
            cudaMemcpyAsync(d_pos, posh.data(), posh.size() * 2, cudaMemcpyHostToDevice, s);
        }
        k_add_pos_f32<<<(int)((n_pe + 255) / 256), 256, 0, s>>>(d_P, d_pos, EDIM, npp);
        // 2x2 spatial merge reorder BEFORE the transformer (llama.cpp / rustingstrata)
        k_reorder_2x2_f32<<<(int)((npp + 63) / 64), dim3(64, 8), 0, s>>>(d_P, d_P2, npx, npp, MERGE);
        cudaMemcpyAsync(d_P, d_P2, n_pe * 4, cudaMemcpyDeviceToDevice, s);
        if (dbg) dbg_stats_f32("after conv+pos", d_P, n_pe, s);
        // per-grid rope table
        {
            std::vector<float> cs = build_rope_cs(npx, npy);
            cudaMemcpyAsync(d_rope_cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, s);
        }
        const float qk_scale = 1.f / sqrtf((float)HDIM);
        for (int i = 0; i < NBLK; ++i) {
            const std::string b = "v.blk." + std::to_string(i) + ".";
            k_ln_f16<<<npp, 256, EDIM * 4, s>>>(d_P, d_h1, d_b32[b + "ln1.weight"], d_b32[b + "ln1.bias"], npp, EDIM);
            w2dev(b + "Tqkv.w", s);
            gemm_v(s, d_h1, (__half*)d_scratch, d_qkv, npp, EDIM * 3, EDIM, EDIM, EDIM * 3, EDIM * 3);
            k_add_bias_f16<<<(int)((npp * EDIM * 3ull + 255) / 256), 256, 0, s>>>(d_qkv, d_b16[b + "qkv_bias.f16"], npp, EDIM * 3);
            k_rope_axial_vision<<<dim3(npp, 1), 256, 0, s>>>(d_qkv, d_rope_cs, npp);
            for (int hd = 0; hd < HEADS; ++hd) {
                k_scores_vision<<<dim3((npp + 31) / 32, (npp + 31) / 32), dim3(32, 32), 0, s>>>(d_qkv, d_scores, hd * HDIM, EDIM + hd * HDIM, hd, npp);
                k_softmax_f32<<<npp, 256, 0, s>>>(d_scores, npp, npp, qk_scale);
                k_cvt_f32_f16<<<(int)(((size_t)npp * npp + 255) / 256), 256, 0, s>>>(d_scores, d_p16, (size_t)npp * npp);
                k_pv_vision<<<dim3((npp + 31) / 32, (HDIM + 31) / 32), dim3(32, 32), 0, s>>>(d_p16, d_qkv, d_attn, 2 * EDIM + hd * HDIM, hd, npp);
            }
            if (dbg && i == 0) dbg_stats("b0 after PV", d_attn, n_pe, s);
            w2dev(b + "Tout.w", s);
            gemm_v(s, d_attn, (__half*)d_scratch, d_h1, npp, EDIM, EDIM, EDIM, EDIM, EDIM);
            k_add_bias_f16<<<(int)((n_pe + 255) / 256), 256, 0, s>>>(d_h1, d_b16[b + "out_bias.f16"], npp, EDIM);
            k_residual_f32h<<<(int)((n_pe + 255) / 256), 256, 0, s>>>(d_P, d_h1, n_pe);
            k_ln_f16<<<npp, 256, EDIM * 4, s>>>(d_P, d_h2, d_b32[b + "ln2.weight"], d_b32[b + "ln2.bias"], npp, EDIM);
            w2dev(b + "Tup.w", s);
            gemm_v(s, d_h2, (__half*)d_scratch, d_h1, npp, FFN, EDIM, EDIM, FFN, FFN);
            k_add_bias_f16<<<(int)(((size_t)npp * FFN + 255) / 256), 256, 0, s>>>(d_h1, d_b16[b + "up_bias.f16"], npp, FFN);
            k_gelu_f16<<<(int)(((size_t)npp * FFN + 255) / 256), 256, 0, s>>>(d_h1, (size_t)npp * FFN);
            w2dev(b + "Tdown.w", s);
            gemm_v(s, d_h1, (__half*)d_scratch, d_h2, npp, EDIM, FFN, FFN, EDIM, EDIM);
            k_add_bias_f16<<<(int)((n_pe + 255) / 256), 256, 0, s>>>(d_h2, d_b16[b + "down_bias.f16"], npp, EDIM);
            k_residual_f32h<<<(int)((n_pe + 255) / 256), 256, 0, s>>>(d_P, d_h2, n_pe);
            if (dbg && i == 0) { dbg_stats_f32("after blk0", d_P, n_pe, s); }
        }
        k_ln_f16<<<npp, 256, EDIM * 4, s>>>(d_P, d_h1, d_b32["v.post_ln.weight"], d_b32["v.post_ln.bias"], npp, EDIM);
        if (dbg) dbg_stats("after post_ln", d_h1, n_pe, s);
        k_merger_gather<<<(ncl + 255) / 256, 256, 0, s>>>(d_h1, d_cells, ncl);
        if (dbg) dbg_stats("after gather", d_cells, (size_t)ncl * MERGE * MERGE * EDIM, s);
        w2dev("Tmm0.w", s);
        gemm_v(s, d_cells, (__half*)d_scratch, d_mm1, ncl, EDIM * 4, EDIM * 4, EDIM * 4, EDIM * 4, EDIM * 4);
        k_add_bias_f16<<<(int)(((size_t)ncl * EDIM * MERGE * MERGE + 255) / 256), 256, 0, s>>>(d_mm1, d_b16["mm0_bias.f16"], ncl, EDIM * MERGE * MERGE);
        k_gelu_f16<<<(int)(((size_t)ncl * EDIM * MERGE * MERGE + 255) / 256), 256, 0, s>>>(d_mm1, (size_t)ncl * EDIM * MERGE * MERGE);
        if (dbg) dbg_stats("after mm0+gelu", d_mm1, (size_t)ncl * MERGE * MERGE * EDIM, s);
        w2dev("Tmm2.w", s);
        gemm_v(s, d_mm1, (__half*)d_scratch, d_vis, ncl, PDIM, EDIM * 4, EDIM * 4, PDIM, PDIM);
        k_add_bias_f16<<<(int)(((size_t)ncl * PDIM + 255) / 256), 256, 0, s>>>(d_vis, d_b16["mm2_bias.f16"], ncl, PDIM);
        if (dbg) dbg_stats("after vis", d_vis, (size_t)ncl * PDIM, s);
        return true;
    }
};

}  // namespace qvision
