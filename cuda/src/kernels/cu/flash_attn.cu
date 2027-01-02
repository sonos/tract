#include "common.cuh"
#include <math_constants.h>

#define EXPF __expf

// NOTE: stride in bytes
template <int STRIDE> static __device__ __forceinline__ uint32_t swizzle(uint32_t index) {
    // no need swizzling
    if constexpr (STRIDE == 16)
        return index;

    uint32_t row_idx = (index / STRIDE) % 8;
    uint32_t bits_to_xor = row_idx / max(64 / STRIDE, 1);
    return index ^ (bits_to_xor << 4);
}

// Asynchronous copies, the m16n8k16 product and bf16 products came with sm_80. Before it a load is
// done when `load_16B` returns, and a product takes two m16n8k8.
#define HAS_SM80 (__CUDA_ARCH__ >= 800)

// Load 16 bytes, or zeros, to shared memory. The block sees them after a wait and a barrier.
static __device__ inline void load_16B(uint32_t dst, const void *src, bool pred) {
#if HAS_SM80
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 ".reg .b32 z;\n\t"
                 "mov.b32 z, 0;\n\t"
                 "setp.ne.b32 p, %2, 0;\n\t"                          // p = (pred != 0)
                 "@p   cp.async.cg.shared.global [%0], [%1], 16;\n\t" // valid: async
                                                                      // copy 16B
                 "@!p  st.shared.v4.b32 [%0], {z, z, z, z};\n\t"      // invalid: zero-fill
                                                                      // 16B
                 "}\n" ::"r"(dst),
                 "l"(src), "r"((int)pred));
#else
    const uint4 v = pred ? *reinterpret_cast<const uint4 *>(src) : make_uint4(0, 0, 0, 0);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(dst), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w));
#endif
}

// End a group with the loads issued so far.
static __device__ __forceinline__ void end_load_group() {
#if HAS_SM80
    asm volatile("cp.async.commit_group;");
#endif
}

static __device__ __forceinline__ void wait_loads_but_last_group() {
#if HAS_SM80
    asm volatile("cp.async.wait_group 1;");
#endif
}

static __device__ __forceinline__ void wait_loads() {
#if HAS_SM80
    asm volatile("cp.async.wait_all;");
#endif
}

// Batch, head and sequence strides of Q, K and V, in elements. The head dim is
// contiguous; every stride is a multiple of 8 elements (whole 16B segments).
struct QkvStrides {
    int64_t q[3];
    int64_t k[3];
    int64_t v[3];
};

// ============================================================================
// Global->shared loaders
// ============================================================================

template <int HEIGHT, int DIM, int PADDED_DIM, int TB_SIZE, typename T>
static __device__ __forceinline__ void
global_to_shared_swizzle_pad(uint32_t dst, const T *__restrict__ src, int64_t row_stride, int tid,
                             int valid_rows) {
    static_assert(DIM % 8 == 0, "DIM must be multiple of 8 (16B segments)");
    static_assert(PADDED_DIM % 8 == 0, "PADDED_DIM must be multiple of 8");
    static_assert(PADDED_DIM >= DIM, "PADDED_DIM must be >= DIM");

    constexpr int segs_dst = PADDED_DIM / 8; // 16B segments per padded row
    constexpr int segs_src = DIM / 8;

    constexpr int total_segs = HEIGHT * segs_dst;
    static_assert(total_segs % TB_SIZE == 0, "total_segs must divide TB_SIZE");
    constexpr int iters = total_segs / TB_SIZE;

    _Pragma("unroll") for (int it = 0; it < iters; ++it) {
        const int seg_idx = it * TB_SIZE + tid; // 0..total_segs-1
        const int row = seg_idx / segs_dst;
        const int seg = seg_idx % segs_dst;
        const int col = seg * 8; // in half elements

        const uint32_t dst_addr =
            swizzle<PADDED_DIM * sizeof(T)>(dst + (row * PADDED_DIM + col) * sizeof(T));
        const bool pred = (row < valid_rows) && (seg < segs_src);
        // apparently, "forming" an invalid pointer in c++ UB, even not dereferrencing it.
        const T *__restrict__ src_addr = pred ? (src + (row * row_stride + col)) : src;

        load_16B(dst_addr, src_addr, pred);
    }
}

// ============================================================================
// Tensor Core helpers
// ============================================================================
static __device__ __forceinline__ void ldmatrix_x4(uint32_t regs[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                 : "r"(addr));
}
static __device__ __forceinline__ void ldmatrix_x4_trans(uint32_t regs[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                 : "r"(addr));
}
static __device__ __forceinline__ void ldmatrix_x2(uint32_t regs[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(regs[0]), "=r"(regs[1])
                 : "r"(addr));
}
static __device__ __forceinline__ void ldmatrix_x2_trans(uint32_t regs[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(regs[0]), "=r"(regs[1])
                 : "r"(addr));
}
template <typename T>
static __device__ __forceinline__ void mma_m16n8k16(uint32_t A[4], uint32_t B[2], float D[4]) {
#if HAS_SM80
    if constexpr (cuda::std::is_same_v<T, half>) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0, %1, %2, %3}, "
                     "{%4, %5, %6, %7}, "
                     "{%8, %9}, "
                     "{%10, %11, %12, %13};"
                     : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])
                     : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]),
                       "f"(D[0]), "f"(D[1]), "f"(D[2]), "f"(D[3]));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, "
                     "{%4, %5, %6, %7}, "
                     "{%8, %9}, "
                     "{%10, %11, %12, %13};"
                     : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])
                     : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]),
                       "f"(D[0]), "f"(D[1]), "f"(D[2]), "f"(D[3]));
    }
#else
    static_assert(cuda::std::is_same_v<T, half>, "bf16 products need sm_80");
    _Pragma("unroll") for (int k = 0; k < 2; k++) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0, %1, %2, %3}, "
                     "{%4, %5}, "
                     "{%6}, "
                     "{%7, %8, %9, %10};"
                     : "=f"(D[0]), "=f"(D[1]), "=f"(D[2]), "=f"(D[3])
                     : "r"(A[2 * k]), "r"(A[2 * k + 1]), "r"(B[k]), "f"(D[0]), "f"(D[1]),
                       "f"(D[2]), "f"(D[3]));
    }
#endif
}

// ============================================================================
// Select and predicated global store
// ============================================================================
static __device__ __forceinline__ float fsel_neg_inf(bool keep, float x) {
    float out;
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %2, 0;\n\t"
                 "selp.f32 %0, %1, %3, p;\n\t"
                 "}\n"
                 : "=f"(out)
                 : "f"(x), "r"((int)keep), "f"(-CUDART_INF_F));
    return out;
}

template <typename T2>
static __device__ __forceinline__ void st_global_pair_pred(T2 *addr, T2 val, bool pred) {
#if __CUDA_ARCH__ >= 700
    uint32_t v;
    memcpy(&v, &val, sizeof(v));
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %2, 0;\n\t"
                 "@p st.global.b32 [%0], %1;\n\t"
                 "}\n" ::"l"(addr),
                 "r"(v), "r"((int)pred));
#else
    if (pred) {
        *addr = val;
    }
#endif
}

template <typename T> struct AttnType;
template <> struct AttnType<half> {
    using T2 = half2;
    static __device__ __forceinline__ T2 pack(float a, float b) { return __float22half2_rn({a, b}); }
};
template <> struct AttnType<__nv_bfloat16> {
    using T2 = __nv_bfloat162;
    static __device__ __forceinline__ T2 pack(float a, float b) {
        return __float22bfloat162_rn({a, b});
    }
};

enum MaskMode { nomask = 0, mask = 1, causal = 2 };
enum QTileMode { fullq = 0, tailq = 1 };

// ======= kv_iter_body (invariants hoisted, tight scopes) =====================
template <int BLOCK_Q, int BLOCK_KV, int DIM, int PADDED_DIM, int NUM_WARPS, MaskMode MASK_MODE,
          QTileMode Q_TILE_MODE, bool kv_tail, typename T>
static __device__ __forceinline__ void
kv_iter_body(const int kv_tile_base, const int len_q, const int len_kv, const int past,
             const int q_block_base, const int warp_id, const int lane_id, float scale,
             const T *__restrict__ MaskBase, const int mask_q_stride,
             float S_rmem[(BLOCK_Q / NUM_WARPS) / 16][BLOCK_KV / 8][4],
             uint32_t (&P_rmem)[(BLOCK_Q / NUM_WARPS) / 16][BLOCK_KV / 16][4],
             float (&O_rmem)[(BLOCK_Q / NUM_WARPS) / 16][PADDED_DIM / 8][4],
             float (&rowmax)[(BLOCK_Q / NUM_WARPS) / 16][2],
             float (&rowsumexp)[(BLOCK_Q / NUM_WARPS) / 16][2]) {
    static_assert(BLOCK_Q <= 2 * BLOCK_KV);
    constexpr int WARP_Q = BLOCK_Q / NUM_WARPS;
    constexpr int MMA_M = 16, MMA_N = 8;

    // hoisted per-lane constants
    const int lane_row0 = (lane_id >> 2); // 0..7
    const int lane_row1 = lane_row0 + 8;
    const int j_pair0 = (lane_id & 3) << 1;

    // per-qi
    _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi) {
        // hoisted per-qi invariants
        const int base_i_block = warp_id * (BLOCK_Q / NUM_WARPS) + qi * MMA_M;
        const int i0 = base_i_block + lane_row0;
        const int i1 = base_i_block + lane_row1;
        const int i0g = q_block_base + i0;
        const int i1g = q_block_base + i1;
        int jlim0 = 0, jlim1 = 0;
        if constexpr (MASK_MODE == causal) {
            jlim0 = past + i0g;
            jlim1 = past + i1g;
        }

        // ---- scale, (mask/causal), rowmax (tight scope for S_rmem live range)
        // ---
        float this_rowmax0 = -CUDART_INF_F;
        float this_rowmax1 = -CUDART_INF_F;

        _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_N; ++kvt) {
            float *r = S_rmem[qi][kvt];
            // scale
            r[0] *= scale;
            r[1] *= scale;
            r[2] *= scale;
            r[3] *= scale;

            const int col_base_tile = kv_tile_base + kvt * MMA_N;
            const int j0 = col_base_tile + j_pair0 + 0;
            const int j1 = col_base_tile + j_pair0 + 1;

            if constexpr (kv_tail) {
                // tail validity
                const bool i0_valid = Q_TILE_MODE == fullq ? true : (i0g < len_q);
                const bool i1_valid = Q_TILE_MODE == fullq ? true : (i1g < len_q);
                const bool j0_valid = (j0 < len_kv);
                const bool j1_valid = (j1 < len_kv);
                bool c00 = j0_valid & i0_valid;
                bool c01 = j1_valid & i0_valid;
                bool c10 = j0_valid & i1_valid;
                bool c11 = j1_valid & i1_valid;

                if constexpr (MASK_MODE == causal) {
                    c00 &= (j0 <= jlim0);
                    c01 &= (j1 <= jlim0);
                    c10 &= (j0 <= jlim1);
                    c11 &= (j1 <= jlim1);
                } else if constexpr (MASK_MODE == mask) {
                    if (i0_valid && j0_valid)
                        r[0] += (float)MaskBase[(size_t)i0 * mask_q_stride + j0];
                    if (i0_valid && j1_valid)
                        r[1] += (float)MaskBase[(size_t)i0 * mask_q_stride + j1];
                    if (i1_valid && j0_valid)
                        r[2] += (float)MaskBase[(size_t)i1 * mask_q_stride + j0];
                    if (i1_valid && j1_valid)
                        r[3] += (float)MaskBase[(size_t)i1 * mask_q_stride + j1];
                }

                r[0] = fsel_neg_inf(c00, r[0]);
                r[1] = fsel_neg_inf(c01, r[1]);
                r[2] = fsel_neg_inf(c10, r[2]);
                r[3] = fsel_neg_inf(c11, r[3]);
            } else {
                // full tiles: no row/col bounds
                if constexpr (MASK_MODE == causal) {
                    if (j0 > jlim0)
                        r[0] = -CUDART_INF_F;
                    if (j1 > jlim0)
                        r[1] = -CUDART_INF_F;
                    if (j0 > jlim1)
                        r[2] = -CUDART_INF_F;
                    if (j1 > jlim1)
                        r[3] = -CUDART_INF_F;
                } else if constexpr (MASK_MODE == mask) {
                    // A tail Q tile's rows past len_q have no mask row to read.
                    const bool i0_valid = Q_TILE_MODE == fullq ? true : (i0g < len_q);
                    const bool i1_valid = Q_TILE_MODE == fullq ? true : (i1g < len_q);
                    if (i0_valid) {
                        r[0] += (float)MaskBase[(size_t)i0 * mask_q_stride + j0];
                        r[1] += (float)MaskBase[(size_t)i0 * mask_q_stride + j1];
                    }
                    if (i1_valid) {
                        r[2] += (float)MaskBase[(size_t)i1 * mask_q_stride + j0];
                        r[3] += (float)MaskBase[(size_t)i1 * mask_q_stride + j1];
                    }
                }
            }

            // rowmax accumulate
            this_rowmax0 = fmaxf(this_rowmax0, fmaxf(r[0], r[1]));
            this_rowmax1 = fmaxf(this_rowmax1, fmaxf(r[2], r[3]));
        }

        // small warp reduce (xor tree 1,2)
        this_rowmax0 = fmaxf(this_rowmax0, __shfl_xor_sync(0xFFFFFFFF, this_rowmax0, 1));
        this_rowmax0 = fmaxf(this_rowmax0, __shfl_xor_sync(0xFFFFFFFF, this_rowmax0, 2));
        this_rowmax1 = fmaxf(this_rowmax1, __shfl_xor_sync(0xFFFFFFFF, this_rowmax1, 1));
        this_rowmax1 = fmaxf(this_rowmax1, __shfl_xor_sync(0xFFFFFFFF, this_rowmax1, 2));

        this_rowmax0 = fmaxf(this_rowmax0, rowmax[qi][0]);
        this_rowmax1 = fmaxf(this_rowmax1, rowmax[qi][1]);
        // rescale accumulators with EXACT same factor you'll use for
        // denominators
        const float rescale0 = EXPF(rowmax[qi][0] - this_rowmax0);
        const float rescale1 = EXPF(rowmax[qi][1] - this_rowmax1);

        _Pragma("unroll") for (int d = 0; d < PADDED_DIM / MMA_N; ++d) {
            O_rmem[qi][d][0] *= rescale0;
            O_rmem[qi][d][1] *= rescale0;
            O_rmem[qi][d][2] *= rescale1;
            O_rmem[qi][d][3] *= rescale1;
        }
        rowmax[qi][0] = this_rowmax0;
        rowmax[qi][1] = this_rowmax1;
        float this_rowsumexp0 = 0.f, this_rowsumexp1 = 0.f;

        // exponentiate, pack directly into P_rmem (keep S_rmem live only here)
        _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_N; ++kvt) {
            float *r = S_rmem[qi][kvt];
            r[0] = EXPF(r[0] - this_rowmax0);
            r[1] = EXPF(r[1] - this_rowmax0);
            r[2] = EXPF(r[2] - this_rowmax1);
            r[3] = EXPF(r[3] - this_rowmax1);

            this_rowsumexp0 += (r[0] + r[1]);
            this_rowsumexp1 += (r[2] + r[3]);

            using T2 = typename AttnType<T>::T2;
            T2 *Ppack = reinterpret_cast<T2 *>(P_rmem[qi][kvt / 2]);
            Ppack[(kvt & 1) * 2] = AttnType<T>::pack(r[0], r[1]);
            Ppack[(kvt & 1) * 2 + 1] = AttnType<T>::pack(r[2], r[3]);
        }

        // reduce sums (xor 1,2)
        this_rowsumexp0 += __shfl_xor_sync(0xFFFFFFFF, this_rowsumexp0, 1);
        this_rowsumexp0 += __shfl_xor_sync(0xFFFFFFFF, this_rowsumexp0, 2);
        this_rowsumexp1 += __shfl_xor_sync(0xFFFFFFFF, this_rowsumexp1, 1);
        this_rowsumexp1 += __shfl_xor_sync(0xFFFFFFFF, this_rowsumexp1, 2);

        rowsumexp[qi][0] = rowsumexp[qi][0] * rescale0 + this_rowsumexp0;
        rowsumexp[qi][1] = rowsumexp[qi][1] * rescale1 + this_rowsumexp1;
    }
}

// ============================================================================
// Kernel. Adapted from:
// https://github.com/gau-nernst/learn-cuda/blob/main/07_attention/attention_v5.cu
// ============================================================================
template <typename T, int BLOCK_Q, int BLOCK_KV, int DIM, int PADDED_DIM, int NUM_WARPS,
          MaskMode MASK_MODE, QTileMode Q_TILE_MODE>
static __device__ void attention_kernel(const T *__restrict__ Q, // [bs, qh, len_q, DIM]
                                        const T *__restrict__ K, // [bs, kvh, len_kv, DIM]
                                        const T *__restrict__ V, // [bs, kvh, len_kv, DIM]
                                        const T *__restrict__ M, // [bs, len_q, len_kv]
                                        T *__restrict__ O,       // [bs, qh, len_q, DIM], packed
                                        int32_t bs, int32_t qh, int32_t head_ratio, int32_t len_q,
                                        int32_t len_kv, const QkvStrides strides,
                                        int32_t mask_b_stride, int32_t mask_h_stride,
                                        int32_t mask_q_stride, float scale) {
    constexpr int TB_SIZE = NUM_WARPS * WARP_SIZE;
    constexpr int WARP_Q = BLOCK_Q / NUM_WARPS;
    constexpr int MMA_M = 16, MMA_N = 8, MMA_K = 16;

    const int bid = blockIdx.z;
    const int hid = blockIdx.y;
    const int q_block_id = blockIdx.x;

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    int q_block_id_offset = 0;
    if constexpr (Q_TILE_MODE == tailq) {
        q_block_id_offset = (len_q / BLOCK_Q);
    }
    const int q_block_base = (q_block_id + q_block_id_offset) * BLOCK_Q;
    const int q_valid = max(0, min(BLOCK_Q, (int)len_q - q_block_base));
    const int past = len_kv - len_q; // causal base

    const int q_heads = qh;
    const int kv_head_id = hid / head_ratio;

    const T *Qptr =
        Q + bid * strides.q[0] + hid * strides.q[1] + (int64_t)q_block_base * strides.q[2];
    const T *Kptr = K + bid * strides.k[0] + kv_head_id * strides.k[1];
    const T *Vptr = V + bid * strides.v[0] + kv_head_id * strides.v[1];
    T *Optr = O + (((size_t)bid * q_heads + hid) * (size_t)len_q + q_block_base) * DIM;

    const T *__restrict__ MaskBase = nullptr;
    if constexpr (MASK_MODE == mask) {
        if (M) {
            MaskBase =
                M + (size_t)(q_block_base * mask_q_stride + mask_b_stride * bid +
                              mask_h_stride * hid);
        }
    }

    // Shared memory layout:
    // Q_smem (BLOCK_Q x DIM) overlaps K_smem (2 * BLOCK_KV x DIM), plus V_smem
    // (BLOCK_KV x DIM)
    extern __shared__ half smem[];
    const uint32_t Q_smem = __cvta_generic_to_shared(smem);
    const uint32_t K_smem = Q_smem; // double buffer for K
    const uint32_t V_smem = K_smem + 2 * BLOCK_KV * PADDED_DIM * sizeof(T);

    // Per-thread swizzled bases
    uint32_t Q_smem_thread, K_smem_thread, V_smem_thread;
    {
        const int row_off = warp_id * WARP_Q + (lane_id % 16);
        const int col_off = (lane_id / 16) * 8;
        Q_smem_thread = swizzle<PADDED_DIM * sizeof(T)>(
            Q_smem + (row_off * PADDED_DIM + col_off) * sizeof(T));
    }
    {
        const int row_off = lane_id % 8;
        const int col_off = (lane_id / 8) * 8;
        K_smem_thread = swizzle<PADDED_DIM * sizeof(T)>(
            K_smem + (row_off * PADDED_DIM + col_off) * sizeof(T));
    }
    {
        const int row_off = lane_id % 16;
        const int col_off = (lane_id / 16) * 8;
        V_smem_thread = swizzle<PADDED_DIM * sizeof(T)>(
            V_smem + (row_off * PADDED_DIM + col_off) * sizeof(T));
    }

    // Registers
    uint32_t Q_rmem[WARP_Q / MMA_M][PADDED_DIM / MMA_K][4];
    uint32_t K_rmem[BLOCK_KV / MMA_N][PADDED_DIM / MMA_K][2];
    uint32_t V_rmem[BLOCK_KV / MMA_K][PADDED_DIM / MMA_N][2];
    uint32_t P_rmem[WARP_Q / MMA_M][BLOCK_KV / MMA_K][4];
    // Softmax accumulators
    float O_rmem[WARP_Q / MMA_M][PADDED_DIM / MMA_N][4] = {};
    float rowmax[WARP_Q / MMA_M][2];
    float rowsumexp[WARP_Q / MMA_M][2] = {};
    _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi) {
        rowmax[qi][0] = -FLT_MAX;
        rowmax[qi][1] = -FLT_MAX;
    }

    // ------------------ Load Q (tail-safe for last block only)
    // -----------------
    global_to_shared_swizzle_pad<BLOCK_Q, DIM, PADDED_DIM, TB_SIZE>(
        Q_smem, Qptr, strides.q[2], tid, (Q_TILE_MODE == fullq ? BLOCK_Q : q_valid));
    end_load_group();
    wait_loads();
    __syncthreads();

    // Q: shared -> regs
    _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi)
        _Pragma("unroll") for (int dk = 0; dk < PADDED_DIM / MMA_K; ++dk) {
        uint32_t addr = Q_smem_thread + qi * MMA_M * PADDED_DIM * sizeof(T);
        addr ^= dk * MMA_K * sizeof(T);
        ldmatrix_x4(Q_rmem[qi][dk], addr);
    }
    __syncthreads();

    // ------------------ KV split: full tiles then optional tail
    // ----------------
    const int kv_full_iters = len_kv / BLOCK_KV; // exact full tiles

    // ---- Prefetch K0 for FULL loop (unguarded) ----
    const T *Kcur = Kptr;
    const T *Vcur = Vptr;

    if (kv_full_iters > 0) {
        global_to_shared_swizzle_pad<BLOCK_KV, DIM, PADDED_DIM, TB_SIZE>(K_smem + 0, Kcur, strides.k[2], tid,
                                                                         BLOCK_KV);
        Kcur += BLOCK_KV * strides.k[2];
        end_load_group();
    }

    // ----------------------------- FULL KV LOOP
    // -------------------------------
    for (int kv_id = 0; kv_id < kv_full_iters; ++kv_id) {
        const int kv_tile_base = kv_id * BLOCK_KV; // columns start for this tile

        // Prefetch V (unguarded)
        __syncthreads();
        global_to_shared_swizzle_pad<BLOCK_KV, DIM, PADDED_DIM, TB_SIZE>(V_smem, Vcur, strides.v[2], tid,
                                                                         BLOCK_KV);
        Vcur += BLOCK_KV * strides.v[2];
        end_load_group();

        // Wait K, load K into regs
        wait_loads_but_last_group();
        __syncthreads();
        _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_N; ++kvt)
            _Pragma("unroll") for (int dk = 0; dk < PADDED_DIM / MMA_K; dk++) {
            uint32_t addr = K_smem_thread + (kv_id % 2) * (BLOCK_KV * PADDED_DIM * sizeof(T));
            addr += kvt * MMA_N * PADDED_DIM * sizeof(T);
            addr ^= dk * MMA_K * sizeof(T);
            ldmatrix_x2(K_rmem[kvt][dk], addr);
        }

        {
            // S = Q @ K^T
            float S_rmem[WARP_Q / MMA_M][BLOCK_KV / MMA_N][4] = {};
            _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi)
                _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_N; ++kvt)
                    _Pragma("unroll") for (int dk = 0; dk < PADDED_DIM / MMA_K; ++dk)
                        mma_m16n8k16<T>(Q_rmem[qi][dk], K_rmem[kvt][dk], S_rmem[qi][kvt]);

            // Prefetch next FULL K (unguarded)
            if (kv_id + 1 < kv_full_iters) {
                const uint32_t Kdst =
                    K_smem + ((kv_id + 1) % 2) * (BLOCK_KV * PADDED_DIM * sizeof(T));
                global_to_shared_swizzle_pad<BLOCK_KV, DIM, PADDED_DIM, TB_SIZE>(Kdst, Kcur, strides.k[2], tid,
                                                                                 BLOCK_KV);
                Kcur += BLOCK_KV * strides.k[2];
                end_load_group();
            }

            kv_iter_body<BLOCK_Q, BLOCK_KV, DIM, PADDED_DIM, NUM_WARPS, MASK_MODE, Q_TILE_MODE,
                         false>(kv_tile_base, len_q, len_kv, past, q_block_base, warp_id, lane_id,
                                scale, MaskBase, mask_q_stride, S_rmem, P_rmem, O_rmem, rowmax,
                                rowsumexp);
        }

        // Wait V, load V and do O += P@V
        if (kv_id + 1 < kv_full_iters) {
            wait_loads_but_last_group();
        } else {
            wait_loads();
        }
        __syncthreads();

        _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_K; ++kvt)
            _Pragma("unroll") for (int d = 0; d < PADDED_DIM / MMA_N; d++) {
            uint32_t addr = V_smem_thread + kvt * MMA_K * PADDED_DIM * sizeof(T);
            addr ^= d * MMA_N * sizeof(T);
            ldmatrix_x2_trans(V_rmem[kvt][d], addr);
        }

        _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi)
            _Pragma("unroll") for (int d = 0; d < PADDED_DIM / MMA_N; ++d)
                _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_K; ++kvt) {
            mma_m16n8k16<T>(P_rmem[qi][kvt], V_rmem[kvt][d], O_rmem[qi][d]);
        }
    }

    // ----------------------------- KV TAIL (optional)
    // --------------------------
    const int kv_rem = len_kv % BLOCK_KV;
    if (kv_rem > 0) {
        const int kv_tile_base = kv_full_iters * BLOCK_KV;

        // Prefetch tail K (predicated)
        const uint32_t Kdst = K_smem + (kv_full_iters % 2) * (BLOCK_KV * PADDED_DIM * sizeof(T));
        global_to_shared_swizzle_pad<BLOCK_KV, DIM, PADDED_DIM, TB_SIZE>(Kdst, Kcur, strides.k[2], tid, kv_rem);
        Kcur += BLOCK_KV * strides.k[2];
        end_load_group();

        __syncthreads();
        // Prefetch tail V (predicated)
        global_to_shared_swizzle_pad<BLOCK_KV, DIM, PADDED_DIM, TB_SIZE>(V_smem, Vcur, strides.v[2], tid, kv_rem);
        Vcur += BLOCK_KV * strides.v[2];
        end_load_group();

        // Wait K, load K regs
        wait_loads_but_last_group();
        __syncthreads();
        _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_N; ++kvt)
            _Pragma("unroll") for (int dk = 0; dk < PADDED_DIM / MMA_K; dk++) {
            uint32_t addr =
                K_smem_thread + (kv_full_iters % 2) * (BLOCK_KV * PADDED_DIM * sizeof(T));
            addr += kvt * MMA_N * PADDED_DIM * sizeof(T);
            addr ^= dk * MMA_K * sizeof(T);
            ldmatrix_x2(K_rmem[kvt][dk], addr);
        }

        {
            // S = Q @ K^T
            float S_rmem[WARP_Q / MMA_M][BLOCK_KV / MMA_N][4] = {};
            _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi)
                _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_N; ++kvt)
                    _Pragma("unroll") for (int dk = 0; dk < PADDED_DIM / MMA_K; ++dk)
                        mma_m16n8k16<T>(Q_rmem[qi][dk], K_rmem[kvt][dk], S_rmem[qi][kvt]);

            kv_iter_body<BLOCK_Q, BLOCK_KV, DIM, PADDED_DIM, NUM_WARPS, MASK_MODE, Q_TILE_MODE,
                         true>(kv_tile_base, len_q, len_kv, past, q_block_base, warp_id, lane_id,
                               scale, MaskBase, mask_q_stride, S_rmem, P_rmem, O_rmem, rowmax,
                               rowsumexp);
        }
        // Wait V and finish O += P@V (tail)
        wait_loads();
        __syncthreads();
        _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_K; ++kvt)
            _Pragma("unroll") for (int d = 0; d < PADDED_DIM / MMA_N; d++) {
            uint32_t addr = V_smem_thread + kvt * MMA_K * PADDED_DIM * sizeof(T);
            addr ^= d * MMA_N * sizeof(T);
            ldmatrix_x2_trans(V_rmem[kvt][d], addr);
        }

        // O += P @ V
        _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi)
            _Pragma("unroll") for (int d = 0; d < PADDED_DIM / MMA_N; ++d)
                _Pragma("unroll") for (int kvt = 0; kvt < BLOCK_KV / MMA_K; ++kvt)
                    mma_m16n8k16<T>(P_rmem[qi][kvt], V_rmem[kvt][d], O_rmem[qi][d]);
    }

    // ----------------------------- Writeback (Q tail-safe)
    // ---------------------
    _Pragma("unroll") for (int qi = 0; qi < WARP_Q / MMA_M; ++qi)
        _Pragma("unroll") for (int d = 0; d < DIM / MMA_N; ++d) {
        const int row0 = warp_id * WARP_Q + qi * MMA_M + (lane_id / 4);
        const int col = d * MMA_N + (lane_id % 4) * 2;

        float *regs = O_rmem[qi][d];
        regs[0] /= rowsumexp[qi][0];
        regs[1] /= rowsumexp[qi][0];
        regs[2] /= rowsumexp[qi][1];
        regs[3] /= rowsumexp[qi][1];

        using T2 = typename AttnType<T>::T2;
        T2 v0 = AttnType<T>::pack(regs[0], regs[1]);
        T2 v1 = AttnType<T>::pack(regs[2], regs[3]);

        T2 *p0 = reinterpret_cast<T2 *>(Optr + (row0 + 0) * DIM + col);
        T2 *p1 = reinterpret_cast<T2 *>(Optr + (row0 + 8) * DIM + col);

        if constexpr (Q_TILE_MODE == fullq) {
            // No predicates in full Q tiles
            *p0 = v0;
            *p1 = v1;
        } else {
            const bool valid0 = (q_block_base + row0) < len_q;
            const bool valid1 = (q_block_base + row0 + 8) < len_q;
            st_global_pair_pred(p0, v0, valid0);
            st_global_pair_pred(p1, v1, valid1);
        }
    }
}

#define DEFINE_ATTN_KERNEL(name, T, BLOCK_Q, BLOCK_KV, D, PADDED_D, mask_mode, q_tile_mode)        \
    extern "C" {                                                                                   \
    __launch_bounds__(4 * WARP_SIZE) __global__                                                    \
        void name(const T *__restrict__ Q, const T *__restrict__ K, const T *__restrict__ V,       \
                  const T *__restrict__ M, T *__restrict__ O,                                      \
                  int32_t bs, int32_t qh, int32_t head_ratio, int32_t len_q, int32_t len_kv,       \
                  int64_t q_b, int64_t q_h, int64_t q_s, int64_t k_b, int64_t k_h, int64_t k_s,    \
                  int64_t v_b, int64_t v_h, int64_t v_s, int32_t mask_b_stride,                    \
                  int32_t mask_h_stride, int32_t mask_q_stride, float scale) {                     \
        const QkvStrides strides = {{q_b, q_h, q_s}, {k_b, k_h, k_s}, {v_b, v_h, v_s}};             \
        attention_kernel<T, BLOCK_Q, BLOCK_KV, D, PADDED_D, 4, mask_mode, q_tile_mode>(            \
            Q, K, V, M, O, bs, qh, head_ratio, len_q, len_kv, strides, mask_b_stride,              \
            mask_h_stride, mask_q_stride, scale);                                                  \
    }                                                                                              \
    }

#define INSTANTIATE_FLASH_ATTN_FOR_MASK_STRATEGY(T, tname, BQ, BKV, D, PADDED_D, mask_mode)      \
    DEFINE_ATTN_KERNEL(attention_##tname##_fullq_##BQ##_##BKV##_##D##_##mask_mode, T, BQ, BKV, D,  \
                       PADDED_D, mask_mode, fullq)                                                 \
    DEFINE_ATTN_KERNEL(attention_##tname##_tailq_##BQ##_##BKV##_##D##_##mask_mode, T, BQ, BKV, D,  \
                       PADDED_D, mask_mode, tailq)

#define INSTANTIATE_FLASH_ATTN_FOR_D(T, tname, block_q, block_kv, D, PADDED_D)                     \
    INSTANTIATE_FLASH_ATTN_FOR_MASK_STRATEGY(T, tname, block_q, block_kv, D, PADDED_D, nomask)     \
    INSTANTIATE_FLASH_ATTN_FOR_MASK_STRATEGY(T, tname, block_q, block_kv, D, PADDED_D, mask)       \
    INSTANTIATE_FLASH_ATTN_FOR_MASK_STRATEGY(T, tname, block_q, block_kv, D, PADDED_D, causal)

// Head dim 80 pads to 128.
#define INSTANTIATE_FLASH_ATTN_FOR_T(T, tname)                                                     \
    INSTANTIATE_FLASH_ATTN_FOR_D(T, tname, 64, 32, 32, 32)                                         \
    INSTANTIATE_FLASH_ATTN_FOR_D(T, tname, 64, 32, 64, 64)                                         \
    INSTANTIATE_FLASH_ATTN_FOR_D(T, tname, 64, 32, 128, 128)                                       \
    INSTANTIATE_FLASH_ATTN_FOR_D(T, tname, 64, 32, 80, 128)                                        \
    INSTANTIATE_FLASH_ATTN_FOR_D(T, tname, 64, 32, 256, 256)                                       \
    INSTANTIATE_FLASH_ATTN_FOR_MASK_STRATEGY(T, tname, 64, 32, 40, 64, nomask)                     \
    INSTANTIATE_FLASH_ATTN_FOR_MASK_STRATEGY(T, tname, 64, 32, 160, 256, nomask)

INSTANTIATE_FLASH_ATTN_FOR_T(half, f16)
#if HAS_SM80
INSTANTIATE_FLASH_ATTN_FOR_T(__nv_bfloat16, bf16)
#endif
