#include "common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

static __device__ __forceinline__ float op_neg(float x) { return -x; }
static __device__ __forceinline__ __half op_neg(__half x) { return -x; }

static __device__ __forceinline__ float op_abs(float x) { return fabsf(x); }
static __device__ __forceinline__ __half op_abs(__half x) { return __habs(x); }

static __device__ __forceinline__ float op_sqr(float x) { return x * x; }
static __device__ __forceinline__ __half op_sqr(__half x) { return __hmul(x, x); }

static __device__ __forceinline__ float op_sqrt(float x) { return sqrtf(x); }
static __device__ __forceinline__ __half op_sqrt(__half x) { return hsqrt(x); }

static __device__ __forceinline__ float op_rsqrt(float x) { return 1.0f / sqrtf(x); }
static __device__ __forceinline__ __half op_rsqrt(__half x) { return hrsqrt(x); }

static __device__ __forceinline__ float op_recip(float x) { return 1.0f / x; }
static __device__ __forceinline__ __half op_recip(__half x) { return hrcp(x); }

static __device__ __forceinline__ float op_ceil(float x) { return ceilf(x); }
static __device__ __forceinline__ __half op_ceil(__half x) { return hceil(x); }

static __device__ __forceinline__ float op_floor(float x) { return floorf(x); }
static __device__ __forceinline__ __half op_floor(__half x) { return hfloor(x); }

static __device__ __forceinline__ float op_round(float x) { return round(x); }
static __device__ __forceinline__ __half op_round(__half x) {
    return (x < (__half)0.0f) ? hceil(x - (__half)0.5f) : hfloor(x + (__half)0.5f);
}

static __device__ __forceinline__ float op_rint(float x) { return rint(x); }
static __device__ __forceinline__ __half op_rint(__half x) { return hrint(x); }

static __device__ __forceinline__ float op_exp(float x) { return expf(x); }
static __device__ __forceinline__ __half op_exp(__half x) { return hexp(x); }

static __device__ __forceinline__ float op_sin(float x) { return sinf(x); }
static __device__ __forceinline__ __half op_sin(__half x) { return hsin(x); }

static __device__ __forceinline__ float op_sinh(float x) { return sinhf(x); }
static __device__ __forceinline__ __half op_sinh(__half x) {
    return (hexp(x) - hexp(-x)) / (__half)2.0f;
}

static __device__ __forceinline__ float op_asin(float x) { return asinf(x); }
static __device__ __forceinline__ __half op_asin(__half x) { return (__half)asinf((float)x); }

static __device__ __forceinline__ float op_asinh(float x) { return asinhf(x); }
static __device__ __forceinline__ __half op_asinh(__half x) { return (__half)asinhf((float)x); }

static __device__ __forceinline__ float op_cos(float x) { return cosf(x); }
static __device__ __forceinline__ __half op_cos(__half x) { return hcos(x); }

static __device__ __forceinline__ float op_cosh(float x) { return coshf(x); }
static __device__ __forceinline__ __half op_cosh(__half x) {
    return (hexp(x) + hexp(-x)) / (__half)2.0f;
}

static __device__ __forceinline__ float op_acos(float x) { return acosf(x); }
static __device__ __forceinline__ __half op_acos(__half x) { return (__half)acosf((float)x); }

static __device__ __forceinline__ float op_acosh(float x) { return acoshf(x); }
static __device__ __forceinline__ __half op_acosh(__half x) { return (__half)acoshf((float)x); }

static __device__ __forceinline__ float op_tan(float x) { return tanf(x); }
static __device__ __forceinline__ __half op_tan(__half x) { return hsin(x) / hcos(x); }

static __device__ __forceinline__ float op_tanh(float x) { return tanhf(x); }
static __device__ __forceinline__ __half op_tanh(__half x) { return (__half)tanhf((float)x); }

static __device__ __forceinline__ float op_atan(float x) { return atanf(x); }
static __device__ __forceinline__ __half op_atan(__half x) { return (__half)atanf((float)x); }

static __device__ __forceinline__ float op_atanh(float x) { return atanhf(x); }
static __device__ __forceinline__ __half op_atanh(__half x) { return (__half)atanhf((float)x); }

static __device__ __forceinline__ float op_sigmoid(float x) {
    float y = 1.0f / (1.0f + expf(-fabsf(x)));
    return (x < 0.0f) ? 1.0f - y : y;
}

static __device__ __forceinline__ __half op_sigmoid(__half x) {
    __half y = (__half)1.0f / ((__half)1.0f + hexp(-__habs(x)));
    return (x < (__half)0.0f) ? (__half)1.0f - y : y;
    ;
}

static __device__ __forceinline__ float op_ln(float x) { return logf(x); }
static __device__ __forceinline__ __half op_ln(__half x) { return hlog(x); }

static __device__ __forceinline__ float op_erf(float x) { return erff(x); }
static __device__ __forceinline__ __half op_erf(__half x) { return (__half)erff((float)x); }

static __device__ __forceinline__ float op_silu(float x) { return (x / (1.0f + expf(-x))); }
static __device__ __forceinline__ __half op_silu(__half x) {
    return (x / ((__half)1.0f + hexp(-x)));
}
static __device__ __forceinline__ float op_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}
static __device__ __forceinline__ __half op_gelu_exact(__half x) {
    return (__half)op_gelu_exact((float)x);
}
static __device__ __forceinline__ float op_sign(float x) {
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}
static __device__ __forceinline__ __half op_sign(__half x) {
    return (x > (__half)0.0f) ? (__half)1.0f : ((x < (__half)0.0f) ? (__half)-1.0f : (__half)0.0f);
}

static __device__ __forceinline__ float op_hard_swish(float x) {
    return x * fmaxf(0.0f, fminf(1.0f, x / 6.0f + 0.5f));
}
static __device__ __forceinline__ __half op_hard_swish(__half x) {
    __half zero = (__half)0.0f;
    __half one = (__half)1.0f;
    __half six = (__half)6.0f;
    __half half_val = (__half)0.5f;
    __half t = __hmax(zero, __hmin(one, __hdiv(x, six) + half_val));
    return __hmul(x, t);
}

static __device__ __forceinline__ int64_t op_neg_i64(int64_t x) { return -x; }
static __device__ __forceinline__ int64_t op_abs_i64(int64_t x) { return x < 0 ? -x : x; }
static __device__ __forceinline__ int64_t op_sign_i64(int64_t x) { return (x > 0) - (x < 0); }

template <typename T> static __device__ __forceinline__ T op_bitnot(T x) { return ~x; }

/* dst = op(x) over packed tensors of k elements. With `vectorized`, x and dst are 16-byte
   aligned and each thread takes one 16-byte segment; otherwise one element. */
template <typename T, typename Op>
static __device__ __forceinline__ void unary(const T *x, T *dst, int32_t k, int32_t vectorized,
                                             Op op) {
    constexpr int VEC = 16 / sizeof(T);
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t base = vectorized ? tid * VEC : tid;
    if (vectorized && base + VEC <= k) {
        alignas(16) T v[VEC];
        *reinterpret_cast<uint4 *>(v) = *reinterpret_cast<const uint4 *>(x + base);
#pragma unroll
        for (int j = 0; j < VEC; j++) {
            v[j] = op(v[j]);
        }
        *reinterpret_cast<uint4 *>(dst + base) = *reinterpret_cast<const uint4 *>(v);
    } else {
        const int64_t end = vectorized ? k : base + 1;
        for (int64_t i = base; i < end && i < k; i++) {
            dst[i] = op(x[i]);
        }
    }
}

#define DEFINE_UNARY_KERNEL(name, tname, T, OP)                                                    \
    extern "C" __global__ void name##_##tname(const T *x, T *dst, int32_t k, int32_t vectorized) { \
        unary(x, dst, k, vectorized, [](T v) -> T { return OP(v); });                              \
    }

#define DEFINE_OP_FOR_ALL_TYPES(name, OP)                                                          \
    DEFINE_UNARY_KERNEL(name, f32, float, OP)                                                      \
    DEFINE_UNARY_KERNEL(name, f16, __half, OP)                                                     \
    DEFINE_UNARY_KERNEL(name, bf16, __nv_bfloat16, OP)

DEFINE_OP_FOR_ALL_TYPES(element_wise_neg, op_neg)
DEFINE_OP_FOR_ALL_TYPES(element_wise_abs, op_abs)
DEFINE_OP_FOR_ALL_TYPES(element_wise_square, op_sqr)
DEFINE_OP_FOR_ALL_TYPES(element_wise_sqrt, op_sqrt)
DEFINE_OP_FOR_ALL_TYPES(element_wise_rsqrt, op_rsqrt)
DEFINE_OP_FOR_ALL_TYPES(element_wise_recip, op_recip)
DEFINE_OP_FOR_ALL_TYPES(element_wise_ceil, op_ceil)
DEFINE_OP_FOR_ALL_TYPES(element_wise_floor, op_floor)
DEFINE_OP_FOR_ALL_TYPES(element_wise_round, op_round)
DEFINE_OP_FOR_ALL_TYPES(element_wise_roundhalftoeven, op_rint)
DEFINE_OP_FOR_ALL_TYPES(element_wise_sin, op_sin)
DEFINE_OP_FOR_ALL_TYPES(element_wise_sinh, op_sinh)
DEFINE_OP_FOR_ALL_TYPES(element_wise_asin, op_asin)
DEFINE_OP_FOR_ALL_TYPES(element_wise_asinh, op_asinh)
DEFINE_OP_FOR_ALL_TYPES(element_wise_cos, op_cos)
DEFINE_OP_FOR_ALL_TYPES(element_wise_cosh, op_cosh)
DEFINE_OP_FOR_ALL_TYPES(element_wise_acos, op_acos)
DEFINE_OP_FOR_ALL_TYPES(element_wise_acosh, op_acosh)
DEFINE_OP_FOR_ALL_TYPES(element_wise_tan, op_tan)
DEFINE_OP_FOR_ALL_TYPES(element_wise_tanh, op_tanh)
DEFINE_OP_FOR_ALL_TYPES(element_wise_atan, op_atan)
DEFINE_OP_FOR_ALL_TYPES(element_wise_atanh, op_atanh)
DEFINE_OP_FOR_ALL_TYPES(element_wise_exp, op_exp)
DEFINE_OP_FOR_ALL_TYPES(element_wise_sigmoid, op_sigmoid)
DEFINE_OP_FOR_ALL_TYPES(element_wise_ln, op_ln)
DEFINE_OP_FOR_ALL_TYPES(element_wise_erf, op_erf)
DEFINE_OP_FOR_ALL_TYPES(element_wise_silu, op_silu)
DEFINE_OP_FOR_ALL_TYPES(element_wise_geluexact, op_gelu_exact)
DEFINE_OP_FOR_ALL_TYPES(element_wise_sign, op_sign)
DEFINE_OP_FOR_ALL_TYPES(element_wise_hardswish, op_hard_swish)

DEFINE_UNARY_KERNEL(element_wise_neg, i64, int64_t, op_neg_i64)
DEFINE_UNARY_KERNEL(element_wise_abs, i64, int64_t, op_abs_i64)
DEFINE_UNARY_KERNEL(element_wise_sign, i64, int64_t, op_sign_i64)

DEFINE_UNARY_KERNEL(element_wise_bitnot, u8, uint8_t, op_bitnot);
DEFINE_UNARY_KERNEL(element_wise_bitnot, u16, uint16_t, op_bitnot);
DEFINE_UNARY_KERNEL(element_wise_bitnot, u32, uint32_t, op_bitnot);
DEFINE_UNARY_KERNEL(element_wise_bitnot, u64, uint64_t, op_bitnot);
DEFINE_UNARY_KERNEL(element_wise_bitnot, i8, int8_t, op_bitnot);
DEFINE_UNARY_KERNEL(element_wise_bitnot, i16, int16_t, op_bitnot);
DEFINE_UNARY_KERNEL(element_wise_bitnot, i32, int32_t, op_bitnot);
DEFINE_UNARY_KERNEL(element_wise_bitnot, i64, int64_t, op_bitnot);

/* Core keeps Not and BitNot apart because BitNot also takes the integers, but
   on bool they are the one operation. */
static __device__ __forceinline__ bool op_not_bool(bool x) { return !x; }
DEFINE_UNARY_KERNEL(element_wise_bitnot, bool, bool, op_not_bool);
DEFINE_UNARY_KERNEL(element_wise_not, bool, bool, op_not_bool);

/* out = silu(a) * b over packed tensors of n elements, in f32 and rounded once.
   With `vectorized`, a, b and out are 16-byte aligned and each thread takes one
   16-byte segment; otherwise one element. */
template <typename T>
static __device__ __forceinline__ void silu_mul(const T *__restrict__ a, const T *__restrict__ b,
                                                T *__restrict__ out, int64_t n, int32_t vectorized) {
    constexpr int VEC = 16 / sizeof(T);
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vectorized) {
        const int64_t base = tid * VEC;
        if (base + VEC <= n) {
            uint4 va = *reinterpret_cast<const uint4 *>(a + base);
            uint4 vb = *reinterpret_cast<const uint4 *>(b + base);
            uint4 vo;
            const T *pa = reinterpret_cast<const T *>(&va);
            const T *pb = reinterpret_cast<const T *>(&vb);
            T *po = reinterpret_cast<T *>(&vo);
#pragma unroll
            for (int k = 0; k < VEC; k++) {
                const float x = (float)pa[k];
                po[k] = (T)(x / (1.0f + expf(-x)) * (float)pb[k]);
            }
            *reinterpret_cast<uint4 *>(out + base) = vo;
        } else {
            for (int64_t i = base; i < n; i++) {
                const float x = (float)a[i];
                out[i] = (T)(x / (1.0f + expf(-x)) * (float)b[i]);
            }
        }
    } else if (tid < n) {
        const float x = (float)a[tid];
        out[tid] = (T)(x / (1.0f + expf(-x)) * (float)b[tid]);
    }
}

#define DEFINE_SILU_MUL(tname, T)                                                                  \
    extern "C" __global__ void silu_mul_##tname(const T *a, const T *b, T *out, int64_t n,         \
                                                int32_t vectorized) {                              \
        silu_mul<T>(a, b, out, n, vectorized);                                                     \
    }

DEFINE_SILU_MUL(f32, float)
DEFINE_SILU_MUL(f16, __half)
DEFINE_SILU_MUL(bf16, __nv_bfloat16)
