// SVE f32 GEMV kernel for tract's MMM framework (the mmv_f32 slot, dispatched
// when N == 1: matrix x f32 column vector).
//
// Tile MR=64 x NR=1. The hot AddMatMul is the vector-length-agnostic update
// vectorized over M: per K-step it loads MR f32 of the A-panel column and folds
// a single svmla_n_f32 with the scalar B[k]. The MR rows are walked in svcntw()
// chunks with whilelt predication, so the SAME code is correct and full-width at
// any SVE vector length (128..2048-bit).
//
// Sibling of sve_mmm_f32.c (the 8x8 GEMM); shares the same FusedKerSpec<f32> ABI
// and fuse-op surface. At NR=1, per_col / scalar fuse ops degenerate to a single
// broadcast value and per_row is element-wise over the MR outputs. As with the
// f32 GEMM kernel, LeakyRelu and the i32 quantization ops are excluded by
// CAN_FUSE. Returns 0 on success, 1 on an unsupported fused op.

#include <arm_sve.h>
#include <stdint.h>
#include <string.h>

#define MR 64
#define NR 1

enum {
    DONE = 0, CLEAR, LOAD_TILE,
    SCALAR_MIN, SCALAR_MAX, SCALAR_ADD, SCALAR_MUL, SCALAR_SUB, SCALAR_SUBF,
    LEAKY_RELU,
    PER_ROW_MIN, PER_ROW_MAX, PER_ROW_ADD, PER_ROW_MUL, PER_ROW_SUB, PER_ROW_SUBF,
    PER_COL_MIN, PER_COL_MAX, PER_COL_ADD, PER_COL_MUL, PER_COL_SUB, PER_COL_SUBF,
    Q_SCALE, Q_SHR, Q_SHL,
    ADD_UNICAST, ADD_ROW_COL_PRODUCTS, STORE, ADD_MAT_MUL
};

typedef struct {
    uint64_t disc;
    uint64_t f0, f1, f2, f3;
} spec_t;

#ifdef TRACT_SVE_BF16
#define BF16_ITEM_SIZE 0x102

// Round to nearest even, NaN kept quiet: the bits of tract's bf16 cast.
static inline uint16_t bf16_of_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

static inline float f32_of_bf16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
#endif

static inline float f32_of(uint64_t bits) {
    float f;
    uint32_t lo = (uint32_t)bits;
    memcpy(&f, &lo, 4);
    return f;
}

// AddMatMul: ab[m] += sum_k pa[k*MR+m] * pb[k]. VLA over MR.
static void add_mat_mul(float ab[MR], const float *pa, const float *pb, long k) {
    for (long m0 = 0; m0 < MR; m0 += svcntw()) {
        svbool_t pg = svwhilelt_b32((uint64_t)m0, (uint64_t)MR);
        svfloat32_t acc = svld1_f32(pg, &ab[m0]);
        for (long kk = 0; kk < k; kk++) {
            svfloat32_t a = svld1_f32(pg, &pa[kk * MR + m0]);
            acc = svmla_n_f32_x(pg, acc, a, pb[kk]);
        }
        svst1_f32(pg, &ab[m0], acc);
    }
}

#ifdef TRACT_SVE_BF16
// Built a second time with +bf16 and TRACT_SVE_BF16 as sve_mmv_f32_bf16_64x1_kernel, whose
// packing 1 is bf16 x bf16 by K pairs: pa[(k/2)*MR*2 + m*2 + k%2], pb[k]. Per pair, svbfdot
// adds both products of each row's pair against the column's pair, broadcast.
#define KERNEL sve_mmv_f32_bf16_64x1_kernel
static void add_mat_mul_bf16(float ab[MR], const uint16_t *pa, const uint16_t *pb, long k) {
    long pairs = (k + 1) / 2;
    const uint32_t *bpairs = (const uint32_t *)pb;
    for (long m0 = 0; m0 < MR; m0 += svcntw()) {
        svbool_t pg = svwhilelt_b32((uint64_t)m0, (uint64_t)MR);
        svbool_t ph = svwhilelt_b16((uint64_t)(2 * m0), (uint64_t)(2 * MR));
        svfloat32_t acc = svld1_f32(pg, &ab[m0]);
        for (long p = 0; p < pairs; p++) {
            svbfloat16_t a = svld1_bf16(ph, (const bfloat16_t *)&pa[p * MR * 2 + 2 * m0]);
            acc = svbfdot_f32(acc, a, svreinterpret_bf16_u32(svdup_n_u32(bpairs[p])));
        }
        svst1_f32(pg, &ab[m0], acc);
    }
}
#else
#define KERNEL sve_mmv_f32_64x1_kernel
#endif

intptr_t KERNEL(const spec_t *ops) {
    float ab[MR];
    memset(ab, 0, sizeof(ab));
    for (const spec_t *s = ops;; s++) {
        switch (s->disc) {
            case DONE:
                return 0;
            case CLEAR:
                memset(ab, 0, sizeof(ab));
                break;
            case ADD_MAT_MUL: {
                long k = (long)s->f0;
#ifdef TRACT_SVE_BF16
                if ((s->f3 & 0xff) == 1) {
                    add_mat_mul_bf16(ab, (const uint16_t *)s->f1, (const uint16_t *)s->f2, k);
                    break;
                }
#endif
                add_mat_mul(ab, (const float *)s->f1, (const float *)s->f2, k);
                break;
            }
            case STORE: {
                uint8_t *ptr = (uint8_t *)s->f0;
                long rstride = (long)s->f1, isz = (long)s->f3;
                for (long m = 0; m < MR; m++) {
                    uint8_t *p = ptr + m * rstride;
#ifdef TRACT_SVE_BF16
                    if (isz == BF16_ITEM_SIZE) {
                        uint16_t h = bf16_of_f32(ab[m]);
                        memcpy(p, &h, 2);
                        continue;
                    }
#endif
                    if (isz == 4)
                        *(float *)p = ab[m];
                    else
                        memcpy(p, &ab[m], isz);
                }
                break;
            }
            case LOAD_TILE: {
                const float *src = (const float *)s->f1; // row-major MR values
                for (long m = 0; m < MR; m++) ab[m] = src[m];
                break;
            }
            case ADD_UNICAST: {
                uint8_t *ptr = (uint8_t *)s->f0;
                long rstride = (long)s->f1;
#ifdef TRACT_SVE_BF16
                if ((long)s->f3 == BF16_ITEM_SIZE) {
                    for (long m = 0; m < MR; m++) ab[m] += f32_of_bf16(ptr + m * rstride);
                    break;
                }
#endif
                for (long m = 0; m < MR; m++) ab[m] += *(const float *)(ptr + m * rstride);
                break;
            }
            case ADD_ROW_COL_PRODUCTS: {
                const float *rows = (const float *)s->f0;
                const float *cols = (const float *)s->f1;
                for (long m = 0; m < MR; m++) ab[m] += rows[m] * cols[0];
                break;
            }
            // scalar fuse ops (f32 bits in low 32 bits of f0)
            case SCALAR_MIN: { float v=f32_of(s->f0); for(long m=0;m<MR;m++) ab[m]=ab[m]<v?ab[m]:v; break; }
            case SCALAR_MAX: { float v=f32_of(s->f0); for(long m=0;m<MR;m++) ab[m]=ab[m]>v?ab[m]:v; break; }
            case SCALAR_ADD: { float v=f32_of(s->f0); for(long m=0;m<MR;m++) ab[m]+=v; break; }
            case SCALAR_MUL: { float v=f32_of(s->f0); for(long m=0;m<MR;m++) ab[m]*=v; break; }
            case SCALAR_SUB: { float v=f32_of(s->f0); for(long m=0;m<MR;m++) ab[m]=v-ab[m]; break; }
            case SCALAR_SUBF:{ float v=f32_of(s->f0); for(long m=0;m<MR;m++) ab[m]=ab[m]-v; break; }
            // per-row fuse ops (one f32 per m-row)
            case PER_ROW_MIN: { const float*m_=(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=ab[m]<m_[m]?ab[m]:m_[m]; break; }
            case PER_ROW_MAX: { const float*m_=(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=ab[m]>m_[m]?ab[m]:m_[m]; break; }
            case PER_ROW_ADD: { const float*m_=(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]+=m_[m]; break; }
            case PER_ROW_MUL: { const float*m_=(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]*=m_[m]; break; }
            case PER_ROW_SUB: { const float*m_=(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=m_[m]-ab[m]; break; }
            case PER_ROW_SUBF:{ const float*m_=(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=ab[m]-m_[m]; break; }
            // per-col fuse ops degenerate to a single broadcast value at NR=1
            case PER_COL_MIN: { float v=*(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=ab[m]<v?ab[m]:v; break; }
            case PER_COL_MAX: { float v=*(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=ab[m]>v?ab[m]:v; break; }
            case PER_COL_ADD: { float v=*(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]+=v; break; }
            case PER_COL_MUL: { float v=*(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]*=v; break; }
            case PER_COL_SUB: { float v=*(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=v-ab[m]; break; }
            case PER_COL_SUBF:{ float v=*(const float*)s->f0; for(long m=0;m<MR;m++) ab[m]=ab[m]-v; break; }
            default:
                // LeakyRelu / QScale / RoundingShiftRight / ShiftLeft excluded by CAN_FUSE.
                return 1;
        }
    }
}
