#pragma once
#include <cstdint>
#include <cstddef>

namespace q4iq {

static constexpr uint64_t Q4IQ_MAGIC   = 0x31514934514E434EULL; // "NCNQ4IQ1"
static constexpr uint32_t Q4IQ_VERSION = 1;

// Exact GGML tensor type IDs matching GGUF v3 specification
enum GgmlType : uint32_t {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
};

inline size_t ggml_blck_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I64:     return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:  return 32;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   return 256;
        default: return 0;
    }
}

inline size_t ggml_type_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_I64:     return 8;
        case GGML_TYPE_Q4_0:    return 18;
        case GGML_TYPE_Q8_0:    return 34;
        case GGML_TYPE_Q8_1:    return 36;
        case GGML_TYPE_IQ4_NL:  return 18;
        case GGML_TYPE_Q4_K:    return 144;
        case GGML_TYPE_Q5_K:    return 176;
        case GGML_TYPE_Q6_K:    return 210;
        case GGML_TYPE_IQ2_XXS: return 66;
        case GGML_TYPE_IQ2_XS:  return 74;
        case GGML_TYPE_IQ2_S:   return 82;
        case GGML_TYPE_IQ3_XXS: return 98;
        case GGML_TYPE_IQ3_S:   return 110;
        case GGML_TYPE_IQ4_XS:  return 136;
        case GGML_TYPE_IQ1_S:   return 50;
        case GGML_TYPE_IQ1_M:   return 56;
        default: return 0;
    }
}

#pragma pack(push, 1)
struct Q4IQHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint64_t data_offset;
    uint64_t total_size;
};

struct Q4IQTensorEntry {
    char     name[128];
    uint64_t offset;      // absolute byte offset in file (64-byte aligned)
    uint64_t nbytes;
    uint32_t ggml_type;   // GgmlType enum
    uint32_t ndim;
    int64_t  shape[4];
};
#pragma pack(pop)

static_assert(sizeof(Q4IQHeader) == 32, "Q4IQHeader size mismatch");
static_assert(sizeof(Q4IQTensorEntry) == 184, "Q4IQTensorEntry size mismatch");

// Qwen4-35B-A3B exact architectural constants
static constexpr int NUM_LAYERS      = 40;
static constexpr int HIDDEN_SIZE     = 2048;
static constexpr int HC_COUNT        = 4;
static constexpr int HC_DIM          = 8192;
static constexpr int HC_LOW_RANK     = 256;
static constexpr int VOCAB_SIZE      = 248320;
// DFlash2 special-token tail appended by the df lm-head kernels: they scan
// [0, df_vocab) and, when df_vocab < 248096, additionally scan [248032, 248096).
// A df_vocab inside (248032, 248096) would scan those rows twice, so it is
// normalized up to 248096 at CLI parse (see validate_df_vocab in the engines).
static constexpr int DF_SPECIAL_LO   = 248032;
static constexpr int DF_SPECIAL_HI   = 248096;
// Returns the normalized df_vocab, or -1 if invalid (<= 0 or > VOCAB_SIZE;
// 0 is NOT a sentinel -- no caller treats it as "full vocab": the packed
// kernel would scan 0 rows and the compact-repack guard requires > 0).
static inline int normalize_df_vocab(int v) {
    if (v <= 0 || v > VOCAB_SIZE) return -1;
    if (v > DF_SPECIAL_LO && v < DF_SPECIAL_HI) return DF_SPECIAL_HI;
    return v;
}
static constexpr int NUM_EXPERTS     = 256;
static constexpr int TOP_K           = 8;
static constexpr int MOE_INTER       = 512;

// GDN (30 layers: l % 4 != 3)
static constexpr int GDN_NUM_K_HEADS = 16;
static constexpr int GDN_NUM_V_HEADS = 32;
static constexpr int GDN_HEAD_DIM    = 128;
static constexpr int GDN_QK_DIM      = 2048;
static constexpr int GDN_V_DIM       = 4096;
static constexpr int GDN_QKV_DIM     = 8192;
static constexpr int GDN_CONV_K      = 4;

// QSA (10 layers: l % 4 == 3)
static constexpr int NUM_QSA_LAYERS  = 10;
static constexpr int ATTN_Q_HEADS    = 16;
static constexpr int ATTN_KV_HEADS   = 2;
static constexpr int ATTN_HEAD_DIM   = 256;
static constexpr int ATTN_ROPE_DIM   = 64;
static constexpr int ATTN_Q_OUT_DIM  = 8192;  // 16 * 256 * 2 (Q + gate)
static constexpr int ATTN_KV_DIM     = 512;   // 2 * 256
static constexpr int IDX_Q_HEADS     = 4;
static constexpr int IDX_HEAD_DIM    = 128;
static constexpr int QSA_TOP_K       = 2048;

// PLE (layer 1)
static constexpr int PLE_HEAD_DIM    = 128;
static constexpr int PLE_NUM_HEADS   = 16;
static constexpr int PLE_IN_DIM      = 2048;  // 16 * 128
static constexpr int PLE_CONV_K      = 4;
static constexpr int64_t PLE_EOS_ID  = 248044;
static constexpr int64_t PLE_IMG_ID  = 248056;
static constexpr int64_t PLE_N_ROWS  = 160003584LL;

// PLE table storage formats (also used by ple_table_iq.hpp / k_ple_lookup_iq)
static constexpr uint32_t PLE_FMT_IQ4_NL = 0;
static constexpr uint32_t PLE_FMT_Q8_0   = 1;
static constexpr uint32_t PLE_FMT_BF16   = 2;

// DFlash2 drafter (5 layers; taps = attn_hyper_connection mixed_out of layers 20,24,28,32,36!)
static constexpr int DF_NUM_LAYERS     = 5;
static constexpr int DF_NUM_TAPS       = 5;
static constexpr int DF_TAP_LAYERS[5]  = {20, 24, 28, 32, 36};
static constexpr int DF_BLOCK_SIZE     = 8;
static constexpr int64_t DF_MASK_TOKEN_ID = 248077;
static constexpr int DF_SLIDING_WIN    = 2048;
static constexpr int DF_Q_HEADS        = 16;
static constexpr int DF_KV_HEADS       = 2;
static constexpr int DF_HEAD_DIM       = 128;
static constexpr int DF_INTER_SIZE     = 6144;
static constexpr int DF_SEL_RANK       = 256;
static constexpr int DF_SEL_TOPK       = 16;

static constexpr float RMS_NORM_EPS  = 1e-6f;
static constexpr float ROPE_THETA    = 10000000.0f;

// Wave 24D: Compact 192-byte GPU-resident B=8 Lattice-DDTree specification (pre-order DFS!)
struct alignas(16) TreeSpecIQ {
    int8_t   parent[8];       // parent DFS index (-1 for root 0)
    int8_t   depth[8];        // depth from root 0 (0..7)
    int8_t   branch_slot[8];  // >=0 (0..2) iff node has >=2 children (SMEM GDN snapshot slot)
    int8_t   is_linear;       // 1 iff linear chain 0->1->...->7 (enables zero-overhead fast path)
    int8_t   n_leaves;        // number of leaves (1..7)
    int8_t   _pad[6];
    uint16_t mask[8];         // ancestor bitmask (bit a set iff a is ancestor of b or a == b)
    int8_t   anc[8][8];       // anc[b][d] = DFS node at depth d on path root..b (0 <= d <= depth[b])
    int8_t   ple_prev[8][2];  // [0]=t-2, [1]=t-1 (<0: prev_toks[2+idx]; >=0: token_ids[idx])
    int8_t   gdn_anc[8][3];   // lags 3,2,1 (<0: conv_state[3+idx]; >=0: preconv[idx]) -> index 3+idx in [0..10]
    int8_t   ple_anc[8][3];   // lags 9,6,3 (<0: conv_state[9+idx]; >=0: gv_normed[idx]) -> index 9+idx in [0..16]
    int8_t   leaf_id[8];      // leaf_id[0..n_leaves-1] = DFS index of each leaf
    int8_t   node_leaf[8];    // node_leaf[b] = owning leaf index in [0..n_leaves-1]
};
static_assert(sizeof(TreeSpecIQ) == 192, "TreeSpecIQ size mismatch");

// Wave 24D: Full-context suffix match hint for Suffix-Grafted Lattice-DDTree
struct alignas(16) SuffixHintIQ {
    int64_t tok[7];           // up to 7 continuation tokens after longest suffix match
    int32_t match_len;        // matched suffix length (0 = none)
    int32_t _pad;
};
static_assert(sizeof(SuffixHintIQ) == 64, "SuffixHintIQ size mismatch");

} // namespace q4iq
