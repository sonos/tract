// Channels-last 2D depthwise convolution. A thread computes VEC consecutive channels of
// TW consecutive output pixels of one row, channels innermost so a warp reads and writes
// contiguous memory; each filter tap is loaded once for the TW pixels. Wider threads
// leave small maps too few threads to fill the GPU. Input and output
// are contiguous [n, h, w, c]; the filter is addressed through its strides, so OIHW and
// OHWI both work. Accumulates in float. With VEC > 1, c is a multiple of VEC and the
// input and output are aligned on VEC elements.
template <typename T, int VEC> struct DwVec;

template <> struct DwVec<float, 1> {
    __device__ static void load(const float *p, float *v) { v[0] = *p; }
    __device__ static void store(float *p, const float *v) { *p = v[0]; }
};

template <> struct DwVec<float, 2> {
    __device__ static void load(const float *p, float *v) {
        float2 f = *(const float2 *)p;
        v[0] = f.x;
        v[1] = f.y;
    }
    __device__ static void store(float *p, const float *v) {
        *(float2 *)p = make_float2(v[0], v[1]);
    }
};

template <> struct DwVec<__half, 2> {
    __device__ static void load(const __half *p, float *v) {
        float2 a = __half22float2(*(const __half2 *)p);
        v[0] = a.x;
        v[1] = a.y;
    }
    __device__ static void store(__half *p, const float *v) {
        *(__half2 *)p = __floats2half2_rn(v[0], v[1]);
    }
};

template <> struct DwVec<__half, 1> {
    __device__ static void load(const __half *p, float *v) {
        v[0] = __half2float(*p);
    }
    __device__ static void store(__half *p, const float *v) {
        *p = __float2half(v[0]);
    }
};

template <> struct DwVec<__nv_bfloat16, 2> {
    __device__ static void load(const __nv_bfloat16 *p, float *v) {
        float2 a = __bfloat1622float2(*(const __nv_bfloat162 *)p);
        v[0] = a.x;
        v[1] = a.y;
    }
    __device__ static void store(__nv_bfloat16 *p, const float *v) {
        *(__nv_bfloat162 *)p = __floats2bfloat162_rn(v[0], v[1]);
    }
};

template <> struct DwVec<__nv_bfloat16, 1> {
    __device__ static void load(const __nv_bfloat16 *p, float *v) {
        v[0] = __bfloat162float(*p);
    }
    __device__ static void store(__nv_bfloat16 *p, const float *v) {
        *p = __float2bfloat16(v[0]);
    }
};

template <typename T, int VEC, int TW>
__device__ void depthwise2d_nhwc(const T *__restrict__ input,
                                 const T *__restrict__ weights,
                                 const T *__restrict__ bias, int32_t bias_stride,
                                 T *__restrict__ output, int32_t n, int32_t c,
                                 int32_t ih, int32_t iw, int32_t oh, int32_t ow,
                                 int32_t kh, int32_t kw, int32_t pad_h,
                                 int32_t pad_w, int32_t stride_h,
                                 int32_t stride_w, int32_t dil_h, int32_t dil_w,
                                 int32_t w_sc, int32_t w_sh, int32_t w_sw) {
    int32_t cv = c / VEC;
    int32_t owt = (ow + TW - 1) / TW;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * oh * owt * cv) {
        return;
    }
    int64_t r = i;
    int32_t ch = (int32_t)(r % cv) * VEC;
    r /= cv;
    int32_t x0 = (int32_t)(r % owt) * TW;
    r /= owt;
    int32_t y = (int32_t)(r % oh);
    int32_t b = (int32_t)(r / oh);

    float acc[TW][VEC];
#pragma unroll
    for (int v = 0; v < VEC; v++) {
        float init = bias ? (float)bias[(int64_t)(ch + v) * bias_stride] : 0.0f;
#pragma unroll
        for (int t = 0; t < TW; t++) {
            acc[t][v] = init;
        }
    }
    const T *in = input + (int64_t)b * ih * iw * c + ch;
    for (int32_t ky = 0; ky < kh; ky++) {
        int32_t iy = y * stride_h + ky * dil_h - pad_h;
        if (iy < 0 || iy >= ih) {
            continue;
        }
        const T *row = in + (int64_t)iy * iw * c;
        for (int32_t kx = 0; kx < kw; kx++) {
            float w[VEC];
#pragma unroll
            for (int v = 0; v < VEC; v++) {
                w[v] = (float)weights[(int64_t)(ch + v) * w_sc + (int64_t)ky * w_sh +
                                      (int64_t)kx * w_sw];
            }
#pragma unroll
            for (int t = 0; t < TW; t++) {
                int32_t ix = (x0 + t) * stride_w + kx * dil_w - pad_w;
                if (x0 + t >= ow || ix < 0 || ix >= iw) {
                    continue;
                }
                float x[VEC];
                DwVec<T, VEC>::load(row + (int64_t)ix * c, x);
#pragma unroll
                for (int v = 0; v < VEC; v++) {
                    acc[t][v] += x[v] * w[v];
                }
            }
        }
    }
    T *out = output + ((int64_t)b * oh + y) * ow * c + ch;
#pragma unroll
    for (int t = 0; t < TW; t++) {
        if (x0 + t < ow) {
            DwVec<T, VEC>::store(out + (int64_t)(x0 + t) * c, acc[t]);
        }
    }
}

#define INSTANTIATE_DEPTHWISE_NHWC(name, T, VEC, TW)                            \
    extern "C" __global__ void depthwise2d_nhwc_##name##_v##VEC##_t##TW(        \
        const T *input, const T *weights, const T *bias, int32_t bias_stride,  \
        T *output, int32_t n, int32_t c, int32_t ih, int32_t iw, int32_t oh,   \
        int32_t ow, int32_t kh, int32_t kw, int32_t pad_h, int32_t pad_w,      \
        int32_t stride_h, int32_t stride_w, int32_t dil_h, int32_t dil_w,      \
        int32_t w_sc, int32_t w_sh, int32_t w_sw) {                            \
        depthwise2d_nhwc<T, VEC, TW>(input, weights, bias, bias_stride,        \
                                     output, n, c, ih, iw, oh, ow, kh, kw,     \
                                     pad_h, pad_w, stride_h, stride_w, dil_h,  \
                                     dil_w, w_sc, w_sh, w_sw);                 \
    }

INSTANTIATE_DEPTHWISE_NHWC(f32, float, 1, 2)
INSTANTIATE_DEPTHWISE_NHWC(f32, float, 2, 2)
INSTANTIATE_DEPTHWISE_NHWC(f16, __half, 1, 2)
INSTANTIATE_DEPTHWISE_NHWC(bf16, __nv_bfloat16, 1, 2)
INSTANTIATE_DEPTHWISE_NHWC(f16, __half, 2, 2)
INSTANTIATE_DEPTHWISE_NHWC(bf16, __nv_bfloat16, 2, 2)
