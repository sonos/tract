// Channels-last 2D depthwise convolution: one thread per output element, channels
// innermost so a warp reads and writes consecutive channels of one pixel. Input and
// output are contiguous [n, h, w, c]; the filter is addressed through its strides, so
// OIHW and OHWI both work. Accumulates in float.
template <typename T>
__device__ void depthwise2d_nhwc(const T *__restrict__ input,
                                 const T *__restrict__ weights,
                                 const T *__restrict__ bias, int32_t bias_stride,
                                 T *__restrict__ output, int32_t n, int32_t c,
                                 int32_t ih, int32_t iw, int32_t oh, int32_t ow,
                                 int32_t kh, int32_t kw, int32_t pad_h,
                                 int32_t pad_w, int32_t stride_h,
                                 int32_t stride_w, int32_t dil_h, int32_t dil_w,
                                 int32_t w_sc, int32_t w_sh, int32_t w_sw) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t nout = (int64_t)n * oh * ow * c;
    if (i >= nout) {
        return;
    }
    int64_t r = i;
    int32_t ch = (int32_t)(r % c);
    r /= c;
    int32_t x = (int32_t)(r % ow);
    r /= ow;
    int32_t y = (int32_t)(r % oh);
    int32_t b = (int32_t)(r / oh);

    float acc = bias ? (float)bias[(int64_t)ch * bias_stride] : 0.0f;
    const T *in = input + (int64_t)b * ih * iw * c + ch;
    const T *w = weights + (int64_t)ch * w_sc;
    for (int32_t ky = 0; ky < kh; ky++) {
        int32_t iy = y * stride_h + ky * dil_h - pad_h;
        if (iy < 0 || iy >= ih) {
            continue;
        }
        for (int32_t kx = 0; kx < kw; kx++) {
            int32_t ix = x * stride_w + kx * dil_w - pad_w;
            if (ix < 0 || ix >= iw) {
                continue;
            }
            acc += (float)in[((int64_t)iy * iw + ix) * c] *
                   (float)w[(int64_t)ky * w_sh + (int64_t)kx * w_sw];
        }
    }
    output[i] = (T)acc;
}

#define INSTANTIATE_DEPTHWISE_NHWC(name, T)                                     \
    extern "C" __global__ void depthwise2d_nhwc_##name(                         \
        const T *input, const T *weights, const T *bias, int32_t bias_stride,  \
        T *output, int32_t n, int32_t c, int32_t ih, int32_t iw, int32_t oh,   \
        int32_t ow, int32_t kh, int32_t kw, int32_t pad_h, int32_t pad_w,      \
        int32_t stride_h, int32_t stride_w, int32_t dil_h, int32_t dil_w,      \
        int32_t w_sc, int32_t w_sh, int32_t w_sw) {                            \
        depthwise2d_nhwc<T>(input, weights, bias, bias_stride, output, n, c,  \
                            ih, iw, oh, ow, kh, kw, pad_h, pad_w, stride_h,    \
                            stride_w, dil_h, dil_w, w_sc, w_sh, w_sw);         \
    }

INSTANTIATE_DEPTHWISE_NHWC(f32, float)
INSTANTIATE_DEPTHWISE_NHWC(f16, __half)
