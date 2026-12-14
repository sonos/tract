#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

#define N_SIMDWIDTH 32 // assuming SIMD group size is 32

#define QK4_0 32
typedef struct {
    half d;           // delta
    uint8_t qs[QK4_0 / 2]; // nibbles / quants
} block_q4_0;

#define QK2_0_T 32
// Ternary weights: code c in bits 2*(i%4) of qs[i/4] is weight i, worth (c - 1) * d.
typedef struct {
    half d;
    uint8_t qs[QK2_0_T / 4];
} block_q2_0_t;

#define QK8_0 32
typedef struct {
    half d;
    int8_t qs[QK8_0];
} block_q8_0;

#define QK_K 256
#define K_SCALE_SIZE 12
// Eight 32-weight groups, each with a 6-bit scale and min packed in scales.
typedef struct {
    half d;
    half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
} block_q4_k;

// Sixteen 16-weight groups with i8 scales; 6-bit levels are ql (low 4 bits) and qh (high 2).
typedef struct {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    half d;
} block_q6_k;

// Q4_K's groups and scales, plus the fifth bit of every level in qh.
typedef struct {
    half d;
    half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
} block_q5_k;

typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mm;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
    int16_t  out_f16; // q4_0 path: when set, src1 and dst are f16 rather than f32
} ggml_metal_kargs_mul_mv;

typedef struct {
    int32_t  k;
    int32_t  n;
    int32_t  route_count;
    int32_t  input_mode; // 0: route_token_ids indexes input rows, 1: route row == input row
    uint64_t weight_expert_stride;
    uint64_t weight_row_stride;
    uint64_t input_row_stride;
    uint64_t output_route_stride;
} routed_f32_args;

// Activation epilogue of the fused routed w1/w3 pair (see
// kernel_routed_swiglu): mode 0 is plain swiglu silu(g)*u, mode 1
// is the clamped variant (same math as clamped_swiglu_f32 in moe.metal).
typedef struct {
    int32_t act_mode;
    int32_t has_bias;
    float   alpha;
    float   limit;
} routed_swiglu_args;

inline float routed_swiglu_apply(routed_swiglu_args sargs, float g, float u) {
    if (sargs.act_mode == 1) {
        const float gate = min(g, sargs.limit);
        const float up = clamp(u, -sargs.limit, sargs.limit);
        const float glu = gate / (1.0f + exp(-sargs.alpha * gate));
        return (up + 1.0f) * glu;
    }
    return (g / (1.0f + exp(-g))) * u;
}

#define N_MV_T_T 4

template<typename T0, typename T04, typename T1, typename T14, typename args_t, typename TO = T1>
void kernel_mul_mv_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int r0 = tgpig.x;
    const int rb = tgpig.y*N_MV_T_T;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    // Output dtype defaults to the activation dtype (T1): f32 activations
    // keep f32 outputs, f16 activations produce f16 outputs directly,
    // removing the f32->activation cast tract would otherwise insert after
    // the matmul. TO overrides it for mixed cases (f16 activations with
    // full-precision f32 outputs, e.g. MoE router scores).
    device TO * dst_o = (device TO *) dst + (uint64_t)im*args.ne0*args.ne1;

    if (args.ne00 < 128) {
        for (int row = 0; row < N_MV_T_T; ++row) {
            int r1 = rb + row;
            if (r1 >= args.ne11) {
                break;
            }

            const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

            device const T1 * y = (device const T1 *) (src1 + offset1);

            float sumf = 0;
            for (int i = tiisg; i < args.ne00; i += 32) {
                sumf += (float) x[i] * (float) y[i];
            }

            float all_sum = simd_sum(sumf);
            if (tiisg == 0) {
                dst_o[(uint64_t)r1*args.ne0 + r0] = (TO) all_sum;
            }
        }
    } else {
        device const T04 * x4 = (device const T04 *) x;
        for (int row = 0; row < N_MV_T_T; ++row) {
            int r1 = rb + row;
            if (r1 >= args.ne11) {
                break;
            }

            const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

            device const T1  * y  = (device const T1  *) (src1 + offset1);
            device const T14 * y4 = (device const T14 *) y;

            float sumf = 0;
            for (int i = tiisg; i < args.ne00/4; i += 32) {
                sumf += dot((float4) x4[i], (float4) y4[i]);
            }

            float all_sum = simd_sum(sumf);
            if (tiisg == 0) {
                for (int i = 4*(args.ne00/4); i < args.ne00; ++i) all_sum += (float) x[i] * (float) y[i];
                dst_o[(uint64_t)r1*args.ne0 + r0] = (TO) all_sum;
            }
        }
    }
}

template<typename T0, typename T04, typename T1, typename T14, typename TO = T1>
kernel void kernel_mul_mv(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_impl<T0, T04, T1, T14, constant ggml_metal_kargs_mul_mv &, TO>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv<half, half4, half, half4>) mul_mv_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t kernel_mul_mv<float,  float4,  float,  float4>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t kernel_mul_mv<half,   half4,   float,  float4>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t kernel_mul_mv<half,   half4,   half,   half4>;
// Mixed variant: f32 weights, f16 activations, full-precision f32 output
// (bit-identical to upcasting the activations then running f32_f32: the
// half->float element conversion is exact and the accumulation order is the
// same). Used by the MoE router so the expert scores stay exact f32 while
// the block input skips its f16->f32 cast dispatch.
template [[host_name("kernel_mul_mv_f32_f16_of32")]] kernel mul_mv_t kernel_mul_mv<float, float4, half, half4, float>;

template<typename T, typename T4>
kernel void kernel_mul_mv_1row(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T     * x = (device const T     *) (src0 + offset0);
    device const float * y = (device const float *) (src1 + offset1);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    float sumf = 0;
    if (args.ne00 < 128) {
        for (int i = tiisg; i < args.ne00; i += 32) {
            sumf += (float) x[i] * (float) y[i];
        }
        float all_sum = simd_sum(sumf);
        if (tiisg == 0) {
            dst_f32[r0] = all_sum;
        }
    } else {
        device const T4     * x4 = (device const T4     *) x;
        device const float4 * y4 = (device const float4 *) y;

        for (int i = tiisg; i < args.ne00/4; i += 32) {
            sumf += dot((float4) x4[i], y4[i]);
        }

        float all_sum = simd_sum(sumf);

        if (tiisg == 0) {
            for (int i = 4*(args.ne00/4); i < args.ne00; ++i) all_sum += (float) x[i] * (float) y[i];
            dst_f32[r0] = all_sum;
        }
    }
}

typedef decltype(kernel_mul_mv_1row<half, half4>) mul_mv_1row_t;

template [[host_name("kernel_mul_mv_f16_f32_1row")]]  kernel mul_mv_1row_t kernel_mul_mv_1row<half,   half4>;

// Assumes row size (ne00) is a multiple of 4
template<typename T, typename T4>
kernel void kernel_mul_mv_l4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {

    const int nrows = args.ne11;
    const int r0 = tgpig.x;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    device const T4 * x4 = (device const T4 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    for (int r1 = 0; r1 < nrows; ++r1) {
        const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

        device const float4 * y4 = (device const float4 *) (src1 + offset1);

        float sumf = 0;
        for (int i = tiisg; i < args.ne00/4; i += 32) {
            sumf += dot((float4) x4[i], y4[i]);
        }

        float all_sum = simd_sum(sumf);
        if (tiisg == 0) {
            dst_f32[(uint64_t)r1*args.ne0 + r0] = all_sum;
        }
    }
}

typedef decltype(kernel_mul_mv_l4<half, half4>) mul_mv_l4_t;

template [[host_name("kernel_mul_mv_f16_f32_l4")]]  kernel mul_mv_l4_t kernel_mul_mv_l4<half, half4>;

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// putting them in the kernel cause a significant performance penalty
#define N_DST 4        // each SIMD group works on 4 rows
#define N_SIMDGROUP 2  // number of SIMD groups in a thread group
//Note: This is a template, but strictly speaking it only applies to
//      quantizations where the block size is 32. It also does not
//      guard against the number of rows not being divisible by
//      N_DST, so this is another explicit assumption of the implementation.
// Accumulate the q4_0 GEMV partials for one activation type. Templated on the
// activation type so each instantiation issues a direct typed load -- the f32
// instantiation matches the original f32-only kernel byte for byte. The caller
// selects the instantiation once via a uniform runtime branch, so this hot
// inner loop carries no per-element dtype test.
template<int nr, int nw, typename T_y>
inline void mul_vec_q_n_accumulate(
        thread device const block_q4_0 * const * ax,
        device const T_y * yb,
        int nb,
        short ix,
        short il,
        thread float * sumf) {
    float yl[16]; // src1 vector cache

    // each thread in a SIMD group deals with half a block.
    for (int ib = ix; ib < nb; ib += nw/2) {
        float sumy[2] = { 0.f, 0.f };

#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            // Accumulate activations in f32 (yl is f32) so f16 activations match
            // the f32 path's precision for the q4_0 zero-point (sumy) correction.
            sumy[0]  += (float) yb[i +  0] + (float) yb[i +  1];
            yl[i + 0] = (float) yb[i +  0];
            yl[i + 1] = (float) yb[i +  1]/256.f;

            sumy[1]  += (float) yb[i + 16] + (float) yb[i + 17];
            yl[i + 8] = (float) yb[i + 16]/16.f;
            yl[i + 9] = (float) yb[i + 17]/4096.f;
        }

#pragma unroll
        for (int row = 0; row < nr; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
    }
}

// Inner product of the 16 weights of a q2_0_t block a thread owns, at il..il+7 and
// 16+il..16+il+7, with yl, the matching activations. sumy is SUM(yl[i]).
inline float block_q2_0_t_dot_y(device const block_q2_0_t * qb, float sumy, thread float * yl, int il) {
    device const uint8_t * lo = qb->qs + il/4;
    device const uint8_t * hi = qb->qs + 4 + il/4;

    float acc = 0.f;
    for (int b = 0; b < 2; b++) {
        for (int j = 0; j < 4; j++) {
            acc += yl[4*b + j]     * ((lo[b] >> (2*j)) & 3);
            acc += yl[8 + 4*b + j] * ((hi[b] >> (2*j)) & 3);
        }
    }

    return qb->d * (acc - sumy);
}

template<int nr, int nw, typename T_y>
inline void mul_vec_q_n_accumulate(
        thread device const block_q2_0_t * const * ax,
        device const T_y * yb,
        int nb,
        short ix,
        short il,
        thread float * sumf) {
    float yl[16];

    for (int ib = ix; ib < nb; ib += nw/2) {
        float sumy = 0.f;

#pragma unroll
        for (int i = 0; i < 8; i++) {
            yl[i]     = (float) yb[i];
            yl[i + 8] = (float) yb[i + 16];
            sumy += yl[i] + yl[i + 8];
        }

#pragma unroll
        for (int row = 0; row < nr; row++) {
            sumf[row] += block_q2_0_t_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0_T * 16;
    }
}

template<typename block_q_type, int nr, int nsg, int nw, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const int nb = args.ne00/QK4_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * nsg + sgitg) * nr;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

  //const uint64_t offset0 = first_row*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    const bool out_f16 = args.out_f16 != 0;

    // pointers to src0 rows
    device const block_q_type * ax[nr];
    for (int row = 0; row < nr; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[nr] = {0.f};

    const short ix = (tiisg/2);
    const short il = (tiisg%2)*8;

    // Branch once on the uniform activation dtype, then run a fully typed inner
    // loop (no per-element dtype test on the hot path).
    if (out_f16) {
        device const half  * yb = (device const half  *) (src1 + offset1) + ix*QK4_0 + il;
        mul_vec_q_n_accumulate<nr, nw>(ax, yb, nb, ix, il, sumf);
    } else {
        device const float * yb = (device const float *) (src1 + offset1) + ix*QK4_0 + il;
        mul_vec_q_n_accumulate<nr, nw>(ax, yb, nb, ix, il, sumf);
    }

    device char * dst_o = dst
        + (im*args.ne0*args.ne1 + r1*args.ne0) * (out_f16 ? sizeof(half) : sizeof(float));

    for (int row = 0; row < nr; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            if (out_f16) ((device half  *) dst_o)[first_row + row] = (half) tot;
            else         ((device float *) dst_o)[first_row + row] = tot;
        }
    }
}

kernel void kernel_mul_mv_q4_0(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_DST, N_SIMDGROUP, N_SIMDWIDTH, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q2_0_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q2_0_t, N_DST, N_SIMDGROUP, N_SIMDWIDTH, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

#define N_R0_Q8_0 2
#define N_SG_Q8_0 4

template<typename T_y>
inline void mul_mv_q8_0_accumulate(
        thread device const block_q8_0 * const * ax,
        device const T_y * y,
        int nb,
        short ib0,
        short il,
        thread float * sumf) {
    constexpr short NQ = 8;

    float yl[NQ];

    device const T_y * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += N_SG_Q8_0*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = (float) yb[i];
        }

        for (short row = 0; row < N_R0_Q8_0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
#pragma unroll
            for (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += N_SG_Q8_0*NQ*QK8_0;
    }
}

// Each threadgroup computes N_R0_Q8_0 rows; its N_SG_Q8_0 simdgroups split K and
// reduce through threadgroup memory.
kernel void kernel_mul_mv_q8_0(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NQ = 8;

    threadgroup float partials[N_R0_Q8_0][N_SIMDWIDTH];

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*N_R0_Q8_0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const block_q8_0 * ax[N_R0_Q8_0];
    for (short row = 0; row < N_R0_Q8_0; ++row) {
        const uint64_t r = min(r0 + row, args.ne01 - 1);
        const uint64_t offset0 = r*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) (src0 + offset0);
    }

    float sumf[N_R0_Q8_0] = { 0.f };

    const short ix = tiisg/(N_SIMDWIDTH/NQ);
    const short il = tiisg%(N_SIMDWIDTH/NQ);
    const short ib0 = sgitg*NQ + ix;

    const bool out_f16 = args.out_f16 != 0;

    if (out_f16) {
        mul_mv_q8_0_accumulate(ax, (device const half  *) (src1 + offset1), nb, ib0, il, sumf);
    } else {
        mul_mv_q8_0_accumulate(ax, (device const float *) (src1 + offset1), nb, ib0, il, sumf);
    }

    for (short row = 0; row < N_R0_Q8_0; ++row) {
        if (sgitg == 0) {
            partials[row][tiisg] = 0.f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < N_R0_Q8_0; ++row) {
        if (tiisg == 0) {
            partials[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device char * dst_o = dst
        + ((uint64_t) im*args.ne0*args.ne1 + (uint64_t) r1*args.ne0) * (out_f16 ? sizeof(half) : sizeof(float));

    for (short row = 0; row < N_R0_Q8_0 && r0 + row < args.ne01; ++row) {
        const float tot = simd_sum(partials[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            if (out_f16) ((device half  *) dst_o)[r0 + row] = (half) tot;
            else         ((device float *) dst_o)[r0 + row] = tot;
        }
    }
}

#define N_R0_Q4_K 2
#define N_SG_Q4_K 2

template<typename T_y>
inline void mul_mv_q4_k_accumulate(
        thread device const block_q4_k * const * ax,
        device const T_y * y,
        int nb,
        ushort tiisg,
        thread float * sumf) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;
    const short it = tiisg%8;
    const short iq = it/4;
    const short ir = it%4;

    float yl[16];
    float yh[16];

    device const T_y * y4 = y + ix*QK_K + 64*iq + 8*ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = (float) y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = (float) y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = (float) y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = (float) y4[i+160]; sumy[3] += yh[i+8];
        }

        for (short row = 0; row < N_R0_Q4_K; row++) {
            device const block_q4_k * xb = ax[row] + ib;
            device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
            device const uint16_t * q1 = (device const uint16_t *) xb->qs + 16*iq + 4*ir;
            device const uint16_t * q2 = q1 + 32;

            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += (float) xb->d * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                          (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                          (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                          (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         (float) xb->dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }

        y4 += 4*QK_K;
    }
}

kernel void kernel_mul_mv_q4_k(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0*N_SG_Q4_K + sgitg)*N_R0_Q4_K;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const block_q4_k * ax[N_R0_Q4_K];
    for (short row = 0; row < N_R0_Q4_K; ++row) {
        const uint64_t r = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = r*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q4_k *) (src0 + offset0);
    }

    float sumf[N_R0_Q4_K] = { 0.f };

    const bool out_f16 = args.out_f16 != 0;

    if (out_f16) {
        mul_mv_q4_k_accumulate(ax, (device const half  *) (src1 + offset1), nb, tiisg, sumf);
    } else {
        mul_mv_q4_k_accumulate(ax, (device const float *) (src1 + offset1), nb, tiisg, sumf);
    }

    device char * dst_o = dst
        + ((uint64_t) im*args.ne0*args.ne1 + (uint64_t) r1*args.ne0) * (out_f16 ? sizeof(half) : sizeof(float));

    for (short row = 0; row < N_R0_Q4_K && first_row + row < args.ne01; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0) {
            if (out_f16) ((device half  *) dst_o)[first_row + row] = (half) tot;
            else         ((device float *) dst_o)[first_row + row] = tot;
        }
    }
}

#define N_R0_Q6_K 2
#define N_SG_Q6_K 2

template<typename T_y>
inline void mul_mv_q6_k_accumulate(
        thread device const block_q6_k * const * ax,
        device const T_y * yy,
        int nb,
        ushort tiisg,
        thread float * sumf) {
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    float yl[16];

    for (int i = ix; i < nb; i += 2) {
        device const T_y * y = yy + i*QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = (float) y[l +  0];
            yl[4*l + 1] = (float) y[l + 32];
            yl[4*l + 2] = (float) y[l + 64];
            yl[4*l + 3] = (float) y[l + 96];
        }

        for (short row = 0; row < N_R0_Q6_K; ++row) {
            device const block_q6_k * xb = ax[row] + i;
            device const uint8_t * q1 = xb->ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = xb->qh + q_offset_h;
            device const int8_t  * sc = xb->scales + is;

            float4 sums = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
            for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += (float) xb->d * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
        }
    }
}

kernel void kernel_mul_mv_q6_k(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0*N_SG_Q6_K + sgitg)*N_R0_Q6_K;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const block_q6_k * ax[N_R0_Q6_K];
    for (short row = 0; row < N_R0_Q6_K; ++row) {
        const uint64_t r = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = r*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q6_k *) (src0 + offset0);
    }

    float sumf[N_R0_Q6_K] = { 0.f };

    const bool out_f16 = args.out_f16 != 0;

    if (out_f16) {
        mul_mv_q6_k_accumulate(ax, (device const half  *) (src1 + offset1), nb, tiisg, sumf);
    } else {
        mul_mv_q6_k_accumulate(ax, (device const float *) (src1 + offset1), nb, tiisg, sumf);
    }

    device char * dst_o = dst
        + ((uint64_t) im*args.ne0*args.ne1 + (uint64_t) r1*args.ne0) * (out_f16 ? sizeof(half) : sizeof(float));

    for (short row = 0; row < N_R0_Q6_K && first_row + row < args.ne01; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0) {
            if (out_f16) ((device half  *) dst_o)[first_row + row] = (half) tot;
            else         ((device float *) dst_o)[first_row + row] = tot;
        }
    }
}

#define N_R0_Q5_K 1
#define N_SG_Q5_K 2

template<typename T_y>
inline void mul_mv_q5_k_accumulate(
        thread device const block_q5_k * const * ax,
        device const T_y * yy,
        int nb,
        ushort tiisg,
        thread float * sumf) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    float yl[16], yh[16];

    device const T_y * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const T_y * y2 = y1 + 128;

        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = (float) y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = (float) y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = (float) y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = (float) y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < N_R0_Q5_K; ++row) {
            device const block_q5_k * xb = ax[row] + i;
            device const uint8_t * q1 = xb->qs + q_offset;
            device const uint8_t * q2 = q1 + 64;
            device const uint8_t * qh = xb->qh + l0;
            device const uint16_t * a = (device const uint16_t *) xb->scales + iq;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
            for (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                acc2[3] += h & hm4 ? yh[l+8] : 0.f;
            }

            sumf[row] += (float) xb->d * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                          sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                          sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                          sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         (float) xb->dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }

        y1 += 4*QK_K;
    }
}

kernel void kernel_mul_mv_q5_k(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0*N_SG_Q5_K + sgitg)*N_R0_Q5_K;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const block_q5_k * ax[N_R0_Q5_K];
    for (short row = 0; row < N_R0_Q5_K; ++row) {
        const uint64_t r = min(first_row + row, args.ne01 - 1);
        const uint64_t offset0 = r*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q5_k *) (src0 + offset0);
    }

    float sumf[N_R0_Q5_K] = { 0.f };

    const bool out_f16 = args.out_f16 != 0;

    if (out_f16) {
        mul_mv_q5_k_accumulate(ax, (device const half  *) (src1 + offset1), nb, tiisg, sumf);
    } else {
        mul_mv_q5_k_accumulate(ax, (device const float *) (src1 + offset1), nb, tiisg, sumf);
    }

    device char * dst_o = dst
        + ((uint64_t) im*args.ne0*args.ne1 + (uint64_t) r1*args.ne0) * (out_f16 ? sizeof(half) : sizeof(float));

    for (short row = 0; row < N_R0_Q5_K && first_row + row < args.ne01; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0) {
            if (out_f16) ((device half  *) dst_o)[first_row + row] = (half) tot;
            else         ((device float *) dst_o)[first_row + row] = tot;
        }
    }
}

#define BLOCK_SIZE_M 64 // 8 simdgroup matrices from matrix A
#define BLOCK_SIZE_N 32 // 4 simdgroup matrices from matrix B
#define BLOCK_SIZE_K 32
#define THREAD_MAT_M 4 // each thread take 4 simdgroup matrices from matrix A
#define THREAD_MAT_N 2 // each thread take 2 simdgroup matrices from matrix B
#define THREAD_PER_BLOCK 128
#define THREAD_PER_ROW 2 // 2 thread for each row in matrix A to load numbers
#define THREAD_PER_COL 4 // 4 thread for each row in matrix B to load numbers
#define SG_MAT_SIZE 64 // simdgroup matrix is of shape 8x8
#define SG_MAT_ROW 8

// each block_q contains 16*nl weights
template<typename T, typename T4x4, typename simdgroup_T8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread T4x4 &), typename T_y>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup T     * sa = (threadgroup T     *)(shmem);
    threadgroup float * sb = (threadgroup float *)(shmem + BLOCK_SIZE_M*BLOCK_SIZE_K*sizeof(T));

    const int r0 = tgpig.y;
    const int r1 = tgpig.x;
    const int im = tgpig.z;

    // if this block is of 64x32 shape or smaller
    const short n_rows = (args.ne0 - r0*BLOCK_SIZE_M < BLOCK_SIZE_M) ? (args.ne0 - r0*BLOCK_SIZE_M) : BLOCK_SIZE_M;
    const short n_cols = (args.ne1 - r1*BLOCK_SIZE_N < BLOCK_SIZE_N) ? (args.ne1 - r1*BLOCK_SIZE_N) : BLOCK_SIZE_N;

    // a thread shouldn't load data outside of the matrix
    const short thread_row = ((short)tiitg/THREAD_PER_ROW) < n_rows ? ((short)tiitg/THREAD_PER_ROW) : n_rows - 1;
    const short thread_col = ((short)tiitg/THREAD_PER_COL) < n_cols ? ((short)tiitg/THREAD_PER_COL) : n_cols - 1;

    simdgroup_T8x8     ma[4];
    simdgroup_float8x8 mb[2];
    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    short il = (tiitg % THREAD_PER_ROW);

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il/nl;

    device const block_q * x = (device const block_q *)(src0
        + args.nb01*(r0*BLOCK_SIZE_M + thread_row) + offset0) + offset1;

    device const T_y     * y = (device const T_y     *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1*BLOCK_SIZE_N + thread_col)
        + args.nb10*(BLOCK_SIZE_K / THREAD_PER_COL * (tiitg % THREAD_PER_COL)));

    for (int loop_k = 0; loop_k < args.ne00; loop_k += BLOCK_SIZE_K) {
        // load data and store to threadgroup memory
        T4x4 temp_a;
        dequantize_func(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll(16)
        for (short i = 0; i < 16; i++) {
            *(sa + SG_MAT_SIZE * ((tiitg/THREAD_PER_ROW/8) \
            +                     (tiitg%THREAD_PER_ROW)*16 + (i/8)*8) \
            +                     (tiitg/THREAD_PER_ROW)%8  + (i&7)*8) = temp_a[i/4][i%4];
        }

        // Activations are kept in f32 shared memory for the simdgroup matmul;
        // convert on load so f16 activations need no separate upcast pass.
        *(threadgroup float2x4 *)(sb + 32*8*(tiitg%THREAD_PER_COL) + 8*(tiitg/THREAD_PER_COL)) = float2x4(*((device matrix<T_y, 2, 4> *) y));

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
        y += BLOCK_SIZE_K;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const T     * lsma = (sa + THREAD_MAT_M*SG_MAT_SIZE*(sgitg%2));
        threadgroup const float * lsmb = (sb + THREAD_MAT_N*SG_MAT_SIZE*(sgitg/2));

        #pragma unroll(4)
        for (short ik = 0; ik < BLOCK_SIZE_K/8; ik++) {
            #pragma unroll(4)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + SG_MAT_SIZE * i);
            }

            simdgroup_barrier(mem_flags::mem_none);

            #pragma unroll(2)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + SG_MAT_SIZE * i);
            }

            #pragma unroll(8)
            for (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += (BLOCK_SIZE_M/SG_MAT_ROW)*SG_MAT_SIZE;
            lsmb += (BLOCK_SIZE_N/SG_MAT_ROW)*SG_MAT_SIZE;
        }
    }

    // `simdgroup_store` can only target a buffer of the accumulator's element
    // type (float). For f16 output we route the tile through f32 threadgroup
    // memory and convert on the device write, so the matmul output lands as f16
    // directly (no f32->f16 cast pass after the matmul).
    if (sizeof(T_y) != sizeof(float)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * temp_all = (threadgroup float *) shmem;
        threadgroup float * temp_str = temp_all + 32*(sgitg&1) + (16*(sgitg >> 1))*BLOCK_SIZE_M;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*BLOCK_SIZE_M*(i/4), BLOCK_SIZE_M);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // All threads cooperatively convert+write the n_rows x n_cols tile.
        device T_y * D = (device T_y *) dst
            + (r0*BLOCK_SIZE_M) + (r1*BLOCK_SIZE_N)*args.ne0 + im*args.ne1*args.ne0;
        for (int idx = tiitg; idx < n_rows * n_cols; idx += THREAD_PER_BLOCK) {
            const int col = idx / n_rows;
            const int row = idx % n_rows;
            D[col*args.ne0 + row] = (T_y) temp_all[col*BLOCK_SIZE_M + row];
        }
    } else if ((r0 + 1) * BLOCK_SIZE_M <= args.ne0 && (r1 + 1) * BLOCK_SIZE_N <= args.ne1) {
        device float * C = (device float *) dst +
            (BLOCK_SIZE_M * r0 + 32*(sgitg &  1)) + \
            (BLOCK_SIZE_N * r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8 * (i%4) + 8 * args.ne0 * (i/4), args.ne0);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * temp_str = ((threadgroup float *) shmem) \
                                     + 32*(sgitg&1) + (16*(sgitg >> 1))*BLOCK_SIZE_M;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*BLOCK_SIZE_M*(i/4), BLOCK_SIZE_M);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < n_cols; j += BLOCK_SIZE_N) {
                device float  * D  = (device float  *) dst + (r0*BLOCK_SIZE_M) + (r1*BLOCK_SIZE_N + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*BLOCK_SIZE_M);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < n_rows/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < n_rows; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

#if __METAL_VERSION__ >= 310
typedef matrix<bfloat, 4, 4> bfloat4x4;

template <typename type4x4>
void dequantize_bf16(device const bfloat4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}
#endif

// NOTE: this is not dequantizing - we are simply fitting the template
template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_q4_0(device const block_q4_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 1);
    const float d1 = il ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        reg_f[i/2][2*(i%2) + 0] = d1 * (qs[i] & mask0) + md;
        reg_f[i/2][2*(i%2) + 1] = d2 * (qs[i] & mask1) + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q2_0_t(device const block_q2_0_t * xb, short il, thread type4x4 & reg) {
    device const uint8_t * qs = xb->qs + 4*il;
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            reg_f[i][j] = d * (float((qs[i] >> (2*j)) & 3) - 1.f);
        }
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 * xb, short il, thread type4x4 & reg) {
    device const packed_char4 * qs = (device const packed_char4 *) xb->qs;
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        reg_f[i] = float4(qs[4*il + i]) * d;
    }

    reg = (type4x4) reg_f;
}

static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_q4_k(device const block_q4_k * xb, short il, thread type4x4 & reg) {
    device const uchar * q = xb->qs;

    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d   = il < 2 ? (float) xb->d : (float) xb->d / 16.f;
    const float dl = d * sc[0];
    const float ml = (float) xb->dmin * sc[1];

    const ushort mask = il < 2 ? 0x0F : 0xF0;

    float4x4 reg_f;

    for (int i = 0; i < 16; ++i) {
        reg_f[i/4][i%4] = dl * (q[i] & mask) - ml;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q6_k(device const block_q6_k * xb, short il, thread type4x4 & reg) {
    const float d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *) xb->ql;
    device const uint16_t * qh = (device const uint16_t *) xb->qh;
    device const int8_t * scales = (device const int8_t *) xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg_f[i][0] = dl0 * ((float)(q & 0xFF))       - ml;
        reg_f[i][1] = dl1 * ((float)(q & 0xFF00))     - ml;
        reg_f[i][2] = dl2 * ((float)(q & 0xFF0000))   - ml;
        reg_f[i][3] = dl3 * ((float)(q & 0xFF000000)) - ml;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q5_k(device const block_q5_k * xb, short il, thread type4x4 & reg) {
    device const uint8_t * q  = xb->qs;
    device const uint8_t * qh = xb->qh;

    short is = (il/4) * 2;
    q  = q + 32 * (il/4) + 16 * (il&1);
    qh = qh + 16 * (il&1);
    uint8_t ul = 1 << (il/2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d = il < 2 ? (float) xb->d : (float) xb->d / 16.f;
    const float dl = d * sc[0];
    const float ml = (float) xb->dmin * sc[1];

    const ushort mask  = il<2 ? 0x0F : 0xF0;
    const float qh_val = il<2 ? 16.f : 256.f;

    float4x4 reg_f;

    for (int i = 0; i < 16; ++i) {
        reg_f[i/4][i%4] = dl * ((q[i] & mask) + (qh[i] & ul ? qh_val : 0)) - ml;
    }

    reg = (type4x4) reg_f;
}

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float>) mat_mm_t;

template [[host_name("kernel_mul_mm_f32_f32")]]     kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,  float>;
template [[host_name("kernel_mul_mm_f16_f32")]]     kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,  float>;
template [[host_name("kernel_mul_mm_q4_0_f32")]]    kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0, float>;
template [[host_name("kernel_mul_mm_f16_f16")]]     kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,  half>;
template [[host_name("kernel_mul_mm_q4_0_f16")]]    kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0, half>;
template [[host_name("kernel_mul_mm_q2_0_t_f32")]]  kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q2_0_t,  2,     dequantize_q2_0_t, float>;
template [[host_name("kernel_mul_mm_q2_0_t_f16")]]  kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q2_0_t,  2,     dequantize_q2_0_t, half>;
template [[host_name("kernel_mul_mm_q8_0_f32")]]    kernel mat_mm_t kernel_mul_mm<float,  float4x4,  simdgroup_float8x8,  block_q8_0,    2,     dequantize_q8_0, float>;
template [[host_name("kernel_mul_mm_q8_0_f16")]]    kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0, half>;
template [[host_name("kernel_mul_mm_q4_k_f32")]]    kernel mat_mm_t kernel_mul_mm<float,  float4x4,  simdgroup_float8x8,  block_q4_k,    16,    dequantize_q4_k, float>;
template [[host_name("kernel_mul_mm_q4_k_f16")]]    kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q4_k,    16,    dequantize_q4_k, half>;
template [[host_name("kernel_mul_mm_q6_k_f32")]]    kernel mat_mm_t kernel_mul_mm<float,  float4x4,  simdgroup_float8x8,  block_q6_k,    16,    dequantize_q6_k, float>;
template [[host_name("kernel_mul_mm_q6_k_f16")]]    kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q6_k,    16,    dequantize_q6_k, half>;
template [[host_name("kernel_mul_mm_q5_k_f32")]]    kernel mat_mm_t kernel_mul_mm<float,  float4x4,  simdgroup_float8x8,  block_q5_k,    16,    dequantize_q5_k, float>;
template [[host_name("kernel_mul_mm_q5_k_f16")]]    kernel mat_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   block_q5_k,    16,    dequantize_q5_k, half>;

// ---- Expert-grouped routed Q4_0 matmul (prefill path) ----
//
// The per-route kernel above re-reads an expert's full weight slice for
// every route hitting it (a 512-token prefill chunk with top-4 routing reads
// each expert ~64x: ~9.5 GB of weight traffic per matmul). The grouped pair
// below first bins routes by expert (single-threadgroup counting sort), then
// processes GROUPED_ROUTES routes per threadgroup so each weight block is
// read once per 32 routes, with the x tile staged in threadgroup memory.

#define GROUPED_ROUTES 32
#define GROUPED_COLS 256
#define GROUPED_MAX_EXPERTS 256

// Also emits a compact work-chunk list (chunks of GROUPED_ROUTES routes,
// one expert each) so the grouped matmul launches exactly the threadgroups
// that have work: `chunks` rows of [expert, base, len], sentinel-terminated.
kernel void route_sort_by_expert(
        device const long * route_expert_ids,
        device uint * expert_offsets,   // [num_experts + 1]
        device uint * sorted_routes,    // [route_count], expert-grouped
        device uint * chunks,           // [3 * max_chunks]
        constant uint & route_count,
        constant uint & num_experts,
        constant uint & max_chunks,
        uint lane [[thread_position_in_threadgroup]],
        uint tptg [[threads_per_threadgroup]])
{
    threadgroup atomic_uint hist[GROUPED_MAX_EXPERTS];
    for (uint e = lane; e < num_experts; e += tptg) {
        atomic_store_explicit(&hist[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = lane; r < route_count; r += tptg) {
        atomic_fetch_add_explicit(&hist[(uint)route_expert_ids[r]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint run = 0;
        uint chunk = 0;
        for (uint e = 0; e < num_experts; e++) {
            const uint c = atomic_load_explicit(&hist[e], memory_order_relaxed);
            expert_offsets[e] = run;
            atomic_store_explicit(&hist[e], run, memory_order_relaxed);
            for (uint b = 0; b < c && chunk < max_chunks; b += GROUPED_ROUTES, chunk++) {
                chunks[3 * chunk + 0] = e;
                chunks[3 * chunk + 1] = run + b;
                chunks[3 * chunk + 2] = min((uint)GROUPED_ROUTES, c - b);
            }
            run += c;
        }
        expert_offsets[num_experts] = run;
        for (; chunk < max_chunks; chunk++) {
            chunks[3 * chunk + 0] = 0xffffffffu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = lane; r < route_count; r += tptg) {
        const uint slot =
            atomic_fetch_add_explicit(&hist[(uint)route_expert_ids[r]], 1u, memory_order_relaxed);
        sorted_routes[slot] = r;
    }
}

// Per-format pieces of the routed GEMVs. A thread pair covers one 32-weight block:
// `load_y` stages the 16 activations this thread multiplies, in the layout `dot`
// expects, and returns their sum; `dot` is the format's product over them.
template <typename block_q> struct routed_block;

template <> struct routed_block<block_q4_0> {
    template <typename TX>
    static inline float load_y(device const TX * yb, thread float * yl) {
        float sumy[2] = { 0.f, 0.f };
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const float y00 = (float) yb[i +  0];
            const float y01 = (float) yb[i +  1];
            sumy[0]  += y00 + y01;
            yl[i + 0] = y00;
            yl[i + 1] = y01/256.f;

            const float y16 = (float) yb[i + 16];
            const float y17 = (float) yb[i + 17];
            sumy[1]  += y16 + y17;
            yl[i + 8] = y16/16.f;
            yl[i + 9] = y17/4096.f;
        }
        return sumy[0] + sumy[1];
    }

    static inline float dot(device const block_q4_0 * qb, float sumy, thread float * yl, int il) {
        return block_q_n_dot_y(qb, sumy, yl, il);
    }
};

template <> struct routed_block<block_q2_0_t> {
    template <typename TX>
    static inline float load_y(device const TX * yb, thread float * yl) {
        float sumy = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            yl[i]     = (float) yb[i];
            yl[i + 8] = (float) yb[i + 16];
            sumy += yl[i] + yl[i + 8];
        }
        return sumy;
    }

    static inline float dot(device const block_q2_0_t * qb, float sumy, thread float * yl, int il) {
        return block_q2_0_t_dot_y(qb, sumy, yl, il);
    }
};

template <typename block_q>
kernel void kernel_routed_mv(
        constant routed_f32_args & args,
        device const char * weights,
        device const float * input,
        device const long * route_token_ids,
        device const long * route_expert_ids,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int nb = args.k/32;

    const int r0 = tgpig.x;
    const int route = tgpig.y;
    if (route >= args.route_count) {
        return;
    }

    const int first_row = (r0 * N_SIMDGROUP + sgitg) * N_DST;
    const long expert = route_expert_ids[route];
    const long input_row = args.input_mode == 0 ? route_token_ids[route] : route;
    if (expert < 0 || input_row < 0) {
        return;
    }

    const uint64_t expert_offset = (uint64_t) expert * args.weight_expert_stride;
    device const float * y = (device const float *) ((device const char *) input + (uint64_t) input_row * args.input_row_stride);

    device const block_q * ax[N_DST];
    for (int row = 0; row < N_DST; ++row) {
        // Clamp so the last (partial) row group never builds pointers past
        // the expert's weight slice when n is not a multiple of N_DST: the
        // dot loop dereferences every ax[row], only the store is guarded.
        const int weight_row = min(first_row + row, args.n - 1);
        const uint64_t offset = expert_offset + (uint64_t) weight_row * args.weight_row_stride;
        ax[row] = (device const block_q *) (weights + offset);
    }

    float yl[16];
    float sumf[N_DST] = {0.f};

    const short ix = tiisg/2;
    const short il = (tiisg%2)*8;

    device const float * yb = y + ix*32 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/2) {
        const float sumy = routed_block<block_q>::load_y(yb, yl);

#pragma unroll
        for (int row = 0; row < N_DST; ++row) {
            sumf[row] += routed_block<block_q>::dot(ax[row] + ib, sumy, yl, il);
        }

        yb += 32 * 16;
    }

    device float * dst_route = (device float *) ((device char *) dst + (uint64_t) route * args.output_route_stride);
    for (int row = 0; row < N_DST; ++row) {
        const int weight_row = first_row + row;
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && weight_row < args.n) {
            dst_route[weight_row] = tot;
        }
    }
}

template [[host_name("kernel_routed_mv_q4_0")]]   kernel decltype(kernel_routed_mv<block_q4_0>)   kernel_routed_mv<block_q4_0>;
template [[host_name("kernel_routed_mv_q2_0_t")]] kernel decltype(kernel_routed_mv<block_q2_0_t>) kernel_routed_mv<block_q2_0_t>;

// Routed GEMV over plain f32 or f16 weights: same geometry as kernel_routed_mv,
// each lane reading four weights a step. K is a multiple of 4.
template <typename T, typename T4>
kernel void kernel_routed_mv_plain(
        constant routed_f32_args & args,
        device const char * weights,
        device const float * input,
        device const long * route_token_ids,
        device const long * route_expert_ids,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int r0 = tgpig.x;
    const int route = tgpig.y;
    if (route >= args.route_count) {
        return;
    }

    const int first_row = (r0 * N_SIMDGROUP + sgitg) * N_DST;
    const long expert = route_expert_ids[route];
    const long input_row = args.input_mode == 0 ? route_token_ids[route] : route;
    if (expert < 0 || input_row < 0) {
        return;
    }

    const uint64_t expert_offset = (uint64_t) expert * args.weight_expert_stride;
    device const float * y = (device const float *) ((device const char *) input + (uint64_t) input_row * args.input_row_stride);

    device const T * ax[N_DST];
    for (int row = 0; row < N_DST; ++row) {
        const int weight_row = min(first_row + row, args.n - 1);
        const uint64_t offset = expert_offset + (uint64_t) weight_row * args.weight_row_stride;
        ax[row] = (device const T *) (weights + offset);
    }

    float sumf[N_DST] = {0.f};
    for (int k = 4 * tiisg; k < args.k; k += 4 * N_SIMDWIDTH) {
        const float4 yv = *(device const float4 *) (y + k);
#pragma unroll
        for (int row = 0; row < N_DST; ++row) {
            sumf[row] += dot((float4) *(device const T4 *) (ax[row] + k), yv);
        }
    }

    device float * dst_route = (device float *) ((device char *) dst + (uint64_t) route * args.output_route_stride);
    for (int row = 0; row < N_DST; ++row) {
        const int weight_row = first_row + row;
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && weight_row < args.n) {
            dst_route[weight_row] = tot;
        }
    }
}

template [[host_name("kernel_routed_mv_f32")]] kernel decltype(kernel_routed_mv_plain<float, float4>) kernel_routed_mv_plain<float, float4>;
template [[host_name("kernel_routed_mv_f16")]] kernel decltype(kernel_routed_mv_plain<half, half4>)   kernel_routed_mv_plain<half, half4>;
#if __METAL_VERSION__ >= 310
template [[host_name("kernel_routed_mv_bf16")]] kernel decltype(kernel_routed_mv_plain<bfloat, bfloat4>) kernel_routed_mv_plain<bfloat, bfloat4>;
#endif

// Fused routed w1/w3 gemv pair + swiglu epilogue: one dispatch computes
// g = w1 x (+bias1), u = w3 x (+bias3) and writes act(g, u). Same shape
// contract and route indexing as kernel_routed_mv; both weight
// tensors share expert/row strides (same [experts, n, k] layout).
// Reading both weight rows in the same k-block loop reuses the activation
// registers, so the extra cost over the single-weight kernel is only the
// second weight stream.
// TX is the activation dtype: every element converts to float before any
// arithmetic (exact for f16), so the f16-input instantiation is bit-identical
// to upcasting the activations and running the f32 one.
template<typename block_q, typename TX>
kernel void kernel_routed_swiglu(
        constant routed_f32_args & args,
        constant routed_swiglu_args & sargs,
        device const char * w1,
        device const char * w3,
        device const char * input,
        device const long * route_token_ids,
        device const long * route_expert_ids,
        device const float * bias1,
        device const float * bias3,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int nb = args.k/32;

    const int r0 = tgpig.x;
    const int route = tgpig.y;
    if (route >= args.route_count) {
        return;
    }

    const int first_row = (r0 * N_SIMDGROUP + sgitg) * N_DST;
    const long expert = route_expert_ids[route];
    const long input_row = args.input_mode == 0 ? route_token_ids[route] : route;
    if (expert < 0 || input_row < 0) {
        return;
    }

    const uint64_t expert_offset = (uint64_t) expert * args.weight_expert_stride;
    device const TX * y = (device const TX *) (input + (uint64_t) input_row * args.input_row_stride);

    device const block_q * ax1[N_DST];
    device const block_q * ax3[N_DST];
    for (int row = 0; row < N_DST; ++row) {
        // Same OOB clamp as kernel_routed_mv: dot loop dereferences
        // every pointer, only the store checks weight_row < n.
        const int weight_row = min(first_row + row, args.n - 1);
        const uint64_t offset = expert_offset + (uint64_t) weight_row * args.weight_row_stride;
        ax1[row] = (device const block_q *) (w1 + offset);
        ax3[row] = (device const block_q *) (w3 + offset);
    }

    float yl[16];
    float sumf1[N_DST] = {0.f};
    float sumf3[N_DST] = {0.f};

    const short ix = tiisg/2;
    const short il = (tiisg%2)*8;

    device const TX * yb = y + ix*32 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/2) {
        const float sumy = routed_block<block_q>::load_y(yb, yl);

#pragma unroll
        for (int row = 0; row < N_DST; ++row) {
            sumf1[row] += routed_block<block_q>::dot(ax1[row] + ib, sumy, yl, il);
            sumf3[row] += routed_block<block_q>::dot(ax3[row] + ib, sumy, yl, il);
        }

        yb += 32 * 16;
    }

    device float * dst_route = (device float *) ((device char *) dst + (uint64_t) route * args.output_route_stride);
    for (int row = 0; row < N_DST; ++row) {
        const int weight_row = first_row + row;
        float g = simd_sum(sumf1[row]);
        float u = simd_sum(sumf3[row]);
        if (tiisg == 0 && weight_row < args.n) {
            if (sargs.has_bias != 0) {
                g += bias1[(uint64_t) expert * (uint)args.n + weight_row];
                u += bias3[(uint64_t) expert * (uint)args.n + weight_row];
            }
            dst_route[weight_row] = routed_swiglu_apply(sargs, g, u);
        }
    }
}

typedef decltype(kernel_routed_swiglu<block_q4_0, float>) routed_q4_0_swiglu_t;
typedef decltype(kernel_routed_swiglu<block_q2_0_t, float>) routed_q2_0_t_swiglu_t;

template [[host_name("kernel_routed_swiglu_q4_0_f32")]]        kernel routed_q4_0_swiglu_t   kernel_routed_swiglu<block_q4_0, float>;
template [[host_name("kernel_routed_swiglu_q4_0_f16x_f32")]]   kernel routed_q4_0_swiglu_t   kernel_routed_swiglu<block_q4_0, half>;
template [[host_name("kernel_routed_swiglu_q2_0_t_f32")]]      kernel routed_q2_0_t_swiglu_t kernel_routed_swiglu<block_q2_0_t, float>;
template [[host_name("kernel_routed_swiglu_q2_0_t_f16x_f32")]] kernel routed_q2_0_t_swiglu_t kernel_routed_swiglu<block_q2_0_t, half>;

// Grouped-path epilogue of the fused routed swiglu: reads the two
// expert-sorted mm results, applies bias + activation, scatters back to
// original route order (one dispatch replacing bias adds, activation and
// two scatters).
kernel void routed_swiglu_scatter_f32(
        constant routed_f32_args & args,
        constant routed_swiglu_args & sargs,
        device const float * c1_sorted,
        device const float * c3_sorted,
        device const uint * sorted_routes,
        device const long * route_expert_ids,
        device const float * bias1,
        device const float * bias3,
        device float * dst,
        uint gid [[thread_position_in_grid]])
{
    const uint n4 = ((uint)args.n + 3) / 4;
    const uint total = (uint)args.route_count * n4;
    if (gid >= total) {
        return;
    }
    const uint i = gid / n4;
    const uint col = (gid - i * n4) * 4;
    const uint orig = sorted_routes[i];
    const uint end = min(col + 4, (uint)args.n);
    device const float * c1 = c1_sorted + (uint64_t)i * (uint)args.n;
    device const float * c3 = c3_sorted + (uint64_t)i * (uint)args.n;
    const long e = sargs.has_bias != 0 ? route_expert_ids[orig] : 0;
    device float * out = (device float *)(
        (device char *)dst + (uint64_t)orig * args.output_route_stride);
    for (uint c = col; c < end; c++) {
        float g = c1[c];
        float u = c3[c];
        if (sargs.has_bias != 0) {
            g += bias1[(uint64_t) e * (uint)args.n + c];
            u += bias3[(uint64_t) e * (uint)args.n + c];
        }
        out[c] = routed_swiglu_apply(sargs, g, u);
    }
}

// Gather activation rows into expert-sorted order, always staging as f32.
// One thread moves 4 consecutive elements (vectorized load/store, 4x fewer
// index divisions than the old per-element scheme, which ran ~6x off memory
// roofline). TX is the source dtype: the f16 instantiation converts each
// element exactly, so downstream mm consumers see the same f32 rows as if
// the activations had been upcast beforehand.
template<typename TX, typename TX4>
kernel void routed_gather_rows(
        constant routed_f32_args & args,
        device const char * src,
        device float * dst,
        device const uint * sorted_routes,
        device const long * route_token_ids,
        uint gid [[thread_position_in_grid]])
{
    const uint k4 = ((uint)args.k + 3) / 4;
    const uint total = (uint)args.route_count * k4;
    if (gid >= total) {
        return;
    }
    const uint i = gid / k4;
    const uint kk = (gid - i * k4) * 4;
    const uint orig = sorted_routes[i];
    const long xrow = args.input_mode == 0 ? route_token_ids[orig] : (long)orig;
    device const TX * y = (device const TX *)(
        src + (uint64_t)xrow * args.input_row_stride);
    device float * d = dst + (uint64_t)i * (uint)args.k;
    if (kk + 4 <= (uint)args.k) {
        *(device packed_float4 *)(d + kk) = (packed_float4)(*(device const TX4 *)(y + kk));
    } else {
        for (uint c = kk; c < (uint)args.k; c++) {
            d[c] = (float) y[c];
        }
    }
}

typedef decltype(routed_gather_rows<float, packed_float4>) routed_gather_rows_t;

template [[host_name("routed_gather_rows_f32")]]  kernel routed_gather_rows_t routed_gather_rows<float, packed_float4>;
template [[host_name("routed_gather_rows_f16x")]] kernel routed_gather_rows_t routed_gather_rows<half, packed_half4>;

// Scatter expert-sorted result rows back to original route order (f32).
// Vectorized like the gather.
kernel void routed_scatter_rows_f32(
        constant routed_f32_args & args,
        device const float * src,
        device float * dst,
        device const uint * sorted_routes,
        uint gid [[thread_position_in_grid]])
{
    const uint n4 = ((uint)args.n + 3) / 4;
    const uint total = (uint)args.route_count * n4;
    if (gid >= total) {
        return;
    }
    const uint i = gid / n4;
    const uint col = (gid - i * n4) * 4;
    const uint orig = sorted_routes[i];
    device const float * s = src + (uint64_t)i * (uint)args.n;
    device float * out = (device float *)(
        (device char *)dst + (uint64_t)orig * args.output_route_stride);
    if (col + 4 <= (uint)args.n) {
        *(device packed_float4 *)(out + col) = *(device const packed_float4 *)(s + col);
    } else {
        for (uint c = col; c < (uint)args.n; c++) {
            out[c] = s[c];
        }
    }
}

// Expert-sorted tiled matmul over the routed experts: the simdgroup-matrix
// mm (kernel_mul_mm) with the activation-row tile driven by the sort
// kernel's chunk list ([expert, base, len] per 32-route chunk). A is the
// gathered f32 activations [route_count, k]; C is written expert-sorted
// [route_count, n] and scattered afterwards. This is what fixes prefill:
// the scalar per-route gemv runs at ~1.7 TFLOPS while this path uses the
// same simdgroup-matrix pipeline as the dense Q4_0 matmuls.
template<typename TA, typename TA4x4, typename simdgroup_TA8x8, typename block_q, short nl,
         void (*dequantize_func)(device const block_q *, short, thread TA4x4 &)>
kernel void kernel_routed_mm(
        constant routed_f32_args & args,
        device const char * weights,
        device const float * a_sorted,
        device const uint * chunks,
        device float * c_sorted,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],   // (chunk, n_tile, 1)
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]])
{
    const uint expert = chunks[3 * tgpig.x + 0];
    if (expert == 0xffffffffu) {
        return;
    }
    const uint base = chunks[3 * tgpig.x + 1];
    const uint len = chunks[3 * tgpig.x + 2];

    threadgroup TA    * sa = (threadgroup TA    *)(shmem);
    threadgroup float * sb = (threadgroup float *)(shmem + sizeof(TA) * BLOCK_SIZE_M * BLOCK_SIZE_K);

    const int r0 = tgpig.y;

    const short n_rows = ((uint)args.n - r0*BLOCK_SIZE_M < BLOCK_SIZE_M)
        ? (args.n - r0*BLOCK_SIZE_M) : BLOCK_SIZE_M;
    const short n_cols = (short)min((uint)BLOCK_SIZE_N, len);

    const short thread_row = ((short)tiitg/THREAD_PER_ROW) < n_rows ? ((short)tiitg/THREAD_PER_ROW) : n_rows - 1;
    const short thread_col = ((short)tiitg/THREAD_PER_COL) < n_cols ? ((short)tiitg/THREAD_PER_COL) : n_cols - 1;

    // Each simdgroup owns a 16-wide slice of the N (route) axis. Ragged
    // expert chunks (len <= 16, the common case: ~tokens*top_k/n_experts
    // routes per expert per prompt chunk) leave the upper slice entirely
    // garbage: its columns are never stored. Skip its matmul work.
    const bool n_slice_active = (short)(16*(sgitg >> 1)) < n_cols;

    simdgroup_TA8x8    ma[4];
    simdgroup_float8x8 mb[2];
    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    short il = (tiitg % THREAD_PER_ROW);

    device const block_q * x = (device const block_q *)(weights
        + (uint64_t)expert * args.weight_expert_stride
        + args.weight_row_stride*(r0*BLOCK_SIZE_M + thread_row)) + (il/nl);

    device const float * y = a_sorted
        + (uint64_t)(base + thread_col) * (uint)args.k
        + (BLOCK_SIZE_K / THREAD_PER_COL * (tiitg % THREAD_PER_COL));

    for (int loop_k = 0; loop_k < args.k; loop_k += BLOCK_SIZE_K) {
        TA4x4 temp_a;
        dequantize_func(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll(16)
        for (short i = 0; i < 16; i++) {
            *(sa + SG_MAT_SIZE * ((tiitg/THREAD_PER_ROW/8) \
            +                     (tiitg%THREAD_PER_ROW)*16 + (i/8)*8) \
            +                     (tiitg/THREAD_PER_ROW)%8  + (i&7)*8) = temp_a[i/4][i%4];
        }

        *(threadgroup float2x4 *)(sb + 32*8*(tiitg%THREAD_PER_COL) + 8*(tiitg/THREAD_PER_COL)) = *((device const float2x4 *) y);

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
        y += BLOCK_SIZE_K;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_slice_active) {
            threadgroup const TA    * lsma = (sa + THREAD_MAT_M*SG_MAT_SIZE*(sgitg%2));
            threadgroup const float * lsmb = (sb + THREAD_MAT_N*SG_MAT_SIZE*(sgitg/2));

            #pragma unroll(4)
            for (short ik = 0; ik < BLOCK_SIZE_K/8; ik++) {
                #pragma unroll(4)
                for (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + SG_MAT_SIZE * i);
                }

                simdgroup_barrier(mem_flags::mem_none);

                #pragma unroll(2)
                for (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + SG_MAT_SIZE * i);
                }

                #pragma unroll(8)
                for (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }

                lsma += (BLOCK_SIZE_M/SG_MAT_ROW)*SG_MAT_SIZE;
                lsmb += (BLOCK_SIZE_N/SG_MAT_ROW)*SG_MAT_SIZE;
            }
        }
    }

    // C rows are the expert-sorted routes: row (activation) index = base+j,
    // col = weight row. Always go through threadgroup memory (the ragged
    // len < 32 case is common: every expert's tail chunk).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * temp_all = (threadgroup float *) shmem;
    threadgroup float * temp_str = temp_all \
                                 + 32*(sgitg&1) + (16*(sgitg >> 1))*BLOCK_SIZE_M;
    if (n_slice_active) {
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*BLOCK_SIZE_M*(i/4), BLOCK_SIZE_M);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All threads cooperatively write the n_rows x n_cols tile (the old
    // single-simdgroup scalar loop serialized the store and idled 3/4 of
    // the threadgroup on every tile).
    for (int idx = tiitg; idx < n_rows * n_cols; idx += THREAD_PER_BLOCK) {
        const int j = idx / n_rows;
        const int i = idx % n_rows;
        c_sorted[(uint64_t)(base + j) * (uint)args.n + r0*BLOCK_SIZE_M + i]
            = temp_all[j*BLOCK_SIZE_M + i];
    }
}

// Weight tiles hold the dequantized weights exactly in f16 for f16 and Q2_0_T
// (whose values are -d, 0 and d); f32 weights keep f32 tiles. Q4_0 tiles are f16.
template [[host_name("kernel_routed_mm_q4_0")]]   kernel decltype(kernel_routed_mm<half,  half4x4,  simdgroup_half8x8,  block_q4_0,   2, dequantize_q4_0>)   kernel_routed_mm<half,  half4x4,  simdgroup_half8x8,  block_q4_0,   2, dequantize_q4_0>;
template [[host_name("kernel_routed_mm_q2_0_t")]] kernel decltype(kernel_routed_mm<half,  half4x4,  simdgroup_half8x8,  block_q2_0_t, 2, dequantize_q2_0_t>) kernel_routed_mm<half,  half4x4,  simdgroup_half8x8,  block_q2_0_t, 2, dequantize_q2_0_t>;
template [[host_name("kernel_routed_mm_f16")]]    kernel decltype(kernel_routed_mm<half,  half4x4,  simdgroup_half8x8,  half4x4,      1, dequantize_f16>)    kernel_routed_mm<half,  half4x4,  simdgroup_half8x8,  half4x4,      1, dequantize_f16>;
template [[host_name("kernel_routed_mm_f32")]]    kernel decltype(kernel_routed_mm<float, float4x4, simdgroup_float8x8, float4x4,     1, dequantize_f32>)    kernel_routed_mm<float, float4x4, simdgroup_float8x8, float4x4,     1, dequantize_f32>;
#if __METAL_VERSION__ >= 310
template [[host_name("kernel_routed_mm_bf16")]]   kernel decltype(kernel_routed_mm<float, float4x4, simdgroup_float8x8, bfloat4x4,    1, dequantize_bf16>)   kernel_routed_mm<float, float4x4, simdgroup_float8x8, bfloat4x4,    1, dequantize_bf16>;
#endif
