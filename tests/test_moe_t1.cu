// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_86 -Icsrc tests/test_moe_t1.cu -o /tmp/test_moe
#include "kernels_iq_sm86.cuh"
#include <cstdio>
#include <random>
using namespace q4iq;

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(error));
        exit(2);
    }
}

template<class T> T* alloc(size_t count) {
    T* p;
    check(cudaMallocManaged(&p, count * sizeof(T)));
    return p;
}

template<int Type, class Block, int Blocks> bool compare() {
    constexpr size_t row = Blocks * sizeof(Block);
    constexpr int trials = 512;
    std::mt19937 rng(42);
    auto weights = alloc<Block>(1024 * Blocks);
    auto ptrs = alloc<const uint8_t*>(1);
    ptrs[0] = reinterpret_cast<uint8_t*>(weights);
    for (int i = 0; i < 1024 * Blocks; ++i) {
        auto bytes = reinterpret_cast<uint8_t*>(&weights[i]);
        for (size_t j = 0; j < sizeof(Block); ++j) bytes[j] = rng();
        weights[i].d = __float2half(Type == GGML_TYPE_Q8_0 ? 0.005f : 0.00025f);
    }
    auto meta = alloc<int>(6);
    // One expert with two tokens, both slots reading the same input.
    int values[] = {0, 1, 0, 2, 0, 0};
    memcpy(meta, values, sizeof(values));
    auto x = alloc<block_q8_1>(trials * 64);
    for (int i = 0; i < trials * 64; ++i) {
        int sum = 0;
        for (auto& q : x[i].qs) sum += (q = int(rng() % 255) - 127);
        x[i].ds = __floats2half2_rn(0.005f, 0.005f * sum);
    }
    auto single = alloc<block_q8_1>(trials * 16);
    auto batch = alloc<block_q8_1>(trials * 32);
    for (int i = 0; i < trials; ++i) {
        k_moe_gu_silu_q8_t1<Type><<<dim3(1,16),256>>>(
            ptrs, meta, x+i*64, single+i*16, row, 512*row);
        k_moe_gu_silu_q8_pf<Type><<<dim3(1,16),256>>>(
            ptrs, meta, meta+1, meta+2, meta+4, x+i*64, batch+i*32, row, 512*row);
    }
    check(cudaDeviceSynchronize());
    int mismatch = 0;
    for (int i = 0; i < trials*32; ++i)
        mismatch += memcmp(&single[i/32*16+i%16], &batch[i], sizeof(*batch)) != 0;
    printf("GGML type %d, differing Q8_1 blocks %d/%d\n", Type, mismatch, trials*32);
    cudaFree(batch); cudaFree(single); cudaFree(x); cudaFree(meta); cudaFree(ptrs); cudaFree(weights);
    return mismatch == 0;
}

// With zero logits, the tie break must return token 0 followed by special
// tokens, never the 15 padded rows of the first tile.
static bool check_vocab_tail() {
    constexpr size_t size = 5 * 64 * s8tc_tile_bytes<GGML_TYPE_Q4_0>();
    auto weights = alloc<uint8_t>(size);
    auto x = alloc<block_q8_1>(7 * 64);
    auto ids = alloc<int>(7 * DF_TOPK_BLOCKS_IQ * 16);
    auto vals = alloc<float>(7 * DF_TOPK_BLOCKS_IQ * 16);
    check(cudaMemset(weights, 0, size));
    check(cudaMemset(x, 0, 7 * 64 * sizeof(*x)));
    k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<1,256>>>(weights, x, vals, ids, 1, true);
    check(cudaDeviceSynchronize());
    int mismatch = 0;
    for (int s = 0; s < 7; ++s)
        for (int k = 0; k < 16; ++k)
            mismatch += ids[s * DF_TOPK_BLOCKS_IQ * 16 + k] != (k ? 248031 + k : 0);
    printf("DFlash shortlist, differing IDs %d/112\n", mismatch);
    cudaFree(vals); cudaFree(ids); cudaFree(x); cudaFree(weights);
    return mismatch == 0;
}

int main() {
    bool q8 = compare<GGML_TYPE_Q8_0, block_q8_0, 64>();
    bool q6 = compare<GGML_TYPE_Q6_K, block_q6_K, 8>();
    return check_vocab_tail() && q8 && q6 ? 0 : 1;
}
