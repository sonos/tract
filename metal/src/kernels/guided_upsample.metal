#include <metal_stdlib>
using namespace metal;

// One bilinear upsample of the two 4-channel coefficient maps, the residual
// add of the image onto the first three channels, and the clip. Sampling
// tables are the resize plans: window 2, rows packed ahead of columns.
// Accumulation is f32. Batch is one.
//
// params: h_out, w_out, row_elems,
//         ss_c, ss_h, ss_w, sa_c, sa_h, sa_w, sb_c, sb_h, sb_w,
//         sf_c, sf_h, sf_w, sp_h, sp_w, lo_bits, hi_bits

template <typename T>
inline float guided_sample(device const T *base, int sc, int sh, int sw, int c, int iy0, int iy1,
                           int ix0, int ix1, float wy0, float wy1, float wx0, float wx1) {
    float v00 = (float)base[c * sc + iy0 * sh + ix0 * sw];
    float v01 = (float)base[c * sc + iy0 * sh + ix1 * sw];
    float v10 = (float)base[c * sc + iy1 * sh + ix0 * sw];
    float v11 = (float)base[c * sc + iy1 * sh + ix1 * sw];
    return v00 * wy0 * wx0 + v01 * wy0 * wx1 + v10 * wy1 * wx0 + v11 * wy1 * wx1;
}

#define GUIDED_UPSAMPLE(tname, T)                                                                \
    kernel void guided_upsample_##tname(                                                         \
        device const T *src [[buffer(0)]], device const T *coeff_a [[buffer(1)]],                \
        device const T *coeff_b [[buffer(2)]], device const int *idx [[buffer(3)]],              \
        device const float *wt [[buffer(4)]], device T *fgr [[buffer(5)]],                       \
        device T *pha [[buffer(6)]], constant int *params [[buffer(7)]],                         \
        uint3 gid [[thread_position_in_grid]]) {                                                 \
        const int h_out = params[0];                                                             \
        const int w_out = params[1];                                                             \
        const int x = (int)gid.x;                                                                \
        const int y = (int)gid.y;                                                                \
        if (x >= w_out || y >= h_out)                                                            \
            return;                                                                              \
        const int row_elems = params[2];                                                         \
        const int ss_c = params[3];                                                              \
        const int ss_h = params[4];                                                              \
        const int ss_w = params[5];                                                              \
        const int sa_c = params[6];                                                              \
        const int sa_h = params[7];                                                              \
        const int sa_w = params[8];                                                              \
        const int sb_c = params[9];                                                              \
        const int sb_h = params[10];                                                             \
        const int sb_w = params[11];                                                             \
        const int sf_c = params[12];                                                             \
        const int sf_h = params[13];                                                             \
        const int sf_w = params[14];                                                             \
        const int sp_h = params[15];                                                             \
        const int sp_w = params[16];                                                             \
        const float lo = as_type<float>(params[17]);                                             \
        const float hi = as_type<float>(params[18]);                                             \
        const int iy0 = idx[y * 2];                                                              \
        const int iy1 = idx[y * 2 + 1];                                                          \
        const float wy0 = wt[y * 2];                                                             \
        const float wy1 = wt[y * 2 + 1];                                                         \
        const int ix0 = idx[row_elems + x * 2];                                                  \
        const int ix1 = idx[row_elems + x * 2 + 1];                                              \
        const float wx0 = wt[row_elems + x * 2];                                                 \
        const float wx1 = wt[row_elems + x * 2 + 1];                                             \
        const int sp = y * ss_h + x * ss_w;                                                      \
        const float r = (float)src[sp];                                                          \
        const float g = (float)src[ss_c + sp];                                                   \
        const float b = (float)src[2 * ss_c + sp];                                               \
        const float mean = (r + g + b) / 3.0f;                                                   \
        const float pix[4] = {r, g, b, mean};                                                    \
        const int at = y * sf_h + x * sf_w;                                                      \
        for (int c = 0; c < 3; ++c) {                                                            \
            float av = guided_sample<T>(coeff_a, sa_c, sa_h, sa_w, c, iy0, iy1, ix0, ix1, wy0,   \
                                        wy1, wx0, wx1);                                          \
            float bv = guided_sample<T>(coeff_b, sb_c, sb_h, sb_w, c, iy0, iy1, ix0, ix1, wy0,   \
                                        wy1, wx0, wx1);                                          \
            fgr[c * sf_c + at] = (T)clamp(av * pix[c] + bv + pix[c], lo, hi);                    \
        }                                                                                        \
        float av =                                                                               \
            guided_sample<T>(coeff_a, sa_c, sa_h, sa_w, 3, iy0, iy1, ix0, ix1, wy0, wy1, wx0, wx1); \
        float bv =                                                                               \
            guided_sample<T>(coeff_b, sb_c, sb_h, sb_w, 3, iy0, iy1, ix0, ix1, wy0, wy1, wx0, wx1); \
        pha[y * sp_h + x * sp_w] = (T)clamp(av * mean + bv, lo, hi);                             \
    }

GUIDED_UPSAMPLE(f32, float)
GUIDED_UPSAMPLE(f16, half)
