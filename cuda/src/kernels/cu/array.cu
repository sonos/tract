#include "common.cuh"
#include <math_constants.h>

template <typename T>
static __device__ void pad_constant(
    const T* __restrict__ in_ptr,
    T* __restrict__ out_ptr,
    int32_t in_shape0,  int32_t in_shape1,  int32_t in_shape2,  int32_t in_shape3,  int32_t in_shape4,
    int32_t out_shape0, int32_t out_shape1, int32_t out_shape2, int32_t out_shape3, int32_t out_shape4,
    int32_t in_stride0, int32_t in_stride1, int32_t in_stride2, int32_t in_stride3, int32_t in_stride4,
    int32_t pad_before0, int32_t pad_before1, int32_t pad_before2, int32_t pad_before3, int32_t pad_before4,
    T fill,
    int32_t total_out_elems
) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= total_out_elems) return;

    int idx = o;

    int c4 = idx % out_shape4; idx /= out_shape4;
    int c3 = idx % out_shape3; idx /= out_shape3;
    int c2 = idx % out_shape2; idx /= out_shape2;
    int c1 = idx % out_shape1; idx /= out_shape1;
    int c0 = idx % out_shape0;

    int i4 = c4 - pad_before4;
    int i3 = c3 - pad_before3;
    int i2 = c2 - pad_before2;
    int i1 = c1 - pad_before1;
    int i0 = c0 - pad_before0;

    bool in_bounds =
        (i4 >= 0 && i4 < in_shape4) &&
        (i3 >= 0 && i3 < in_shape3) &&
        (i2 >= 0 && i2 < in_shape2) &&
        (i1 >= 0 && i1 < in_shape1) &&
        (i0 >= 0 && i0 < in_shape0);

    int in_off = 0;
    if (in_bounds) {
        in_off += i4 * in_stride4;
        in_off += i3 * in_stride3;
        in_off += i2 * in_stride2;
        in_off += i1 * in_stride1;
        in_off += i0 * in_stride0;
        out_ptr[o] = in_ptr[in_off];
    } else {
        out_ptr[o] = fill;
    }
}

#define INSTANTIATE_PAD_CONSTANT(name, T)                                              \
   extern "C" __global__ void pad_constant_##name(                                     \
        const T* __restrict__ in_ptr, \
        T* __restrict__ out_ptr, \
        int32_t in_shape0, int32_t in_shape1, int32_t in_shape2, int32_t in_shape3, int32_t in_shape4, \
        int32_t out_shape0, int32_t out_shape1, int32_t out_shape2, int32_t out_shape3, int32_t out_shape4, \
        int32_t in_stride0, int32_t in_stride1, int32_t in_stride2, int32_t in_stride3, int32_t in_stride4, \
        int32_t pad_before0, int32_t pad_before1, int32_t pad_before2, int32_t pad_before3, int32_t pad_before4, \
        T fill,                                                                              \
        int32_t total_out_elems) {                                    \
      pad_constant<T>(in_ptr, out_ptr, in_shape0, in_shape1, in_shape2, in_shape3, in_shape4, \
        out_shape0, out_shape1, out_shape2, out_shape3, out_shape4, \
        in_stride0, in_stride1, in_stride2, in_stride3, in_stride4, \
        pad_before0, pad_before1, pad_before2, pad_before3, pad_before4, \
        fill, total_out_elems);                        \
    }

#define INSTANTIATE_ROTATE_HALF(name, T)                                       \
  extern "C" __global__ void rotate_half_nd2_##name(                           \
      const T *input, T *output, int32_t shape_0, int32_t shape_1, int32_t strides_0,      \
      int32_t strides_1) {                                                         \
    int half = shape_1 / 2;                                                    \
    int flat = blockIdx.x * blockDim.x + threadIdx.x;                          \
    if (flat >= shape_0 * half) {                                              \
      return;                                                                  \
    }                                                                          \
    int row = flat / half;                                                     \
    int col = flat % half;                                                     \
                                                                               \
    int rotated_idx = (col + half) * strides_1 + row * strides_0;              \
    int idx = col * strides_1 + row * strides_0;                               \
                                                                               \
    output[idx] = -input[rotated_idx];                                         \
    output[rotated_idx] = input[idx];                                          \
  }

#define INSTANTIATE_CAST_OP(name, T_in, T_out)                                 \
  extern "C" __global__ void cast_##name(const T_in *input, T_out *output,     \
                                         int32_t len) {                            \
    int idx = blockIdx.x * blockDim.x + threadIdx.x;                           \
    if (idx < len) {                                                           \
      output[idx] = (T_out)input[idx];                                         \
    }                                                                          \
  }

/// Casts an additive mask to a narrower type. A finite number too low for that type becomes its
/// lowest one: as minus infinity, it would give NaN to a row it fills.
template <typename T>
static __device__ void cast_mask(const float *mask, T *output, int len, float lowest) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < len) {
    const float value = mask[idx];
    output[idx] = (T)(value < lowest && value > -CUDART_INF_F ? lowest : value);
  }
}

extern "C" __global__ void cast_mask_f32_f16(const float *mask, half *output, int32_t len) {
  cast_mask(mask, output, len, -65504.f);
}

extern "C" __global__ void cast_mask_f32_bf16(const float *mask, __nv_bfloat16 *output,
                                              int32_t len) {
  cast_mask(mask, output, len, -0x1.fep+127f);
}

/// The two innermost axes of a copy, as one block: `blockDim.x` covers
/// `blockDim.x / inner` whole rows of `inner` elements, and `blockIdx.x` the
/// rows beyond the first block's. A short innermost axis would otherwise leave
/// most of a block's warps idle, and the copy costs one tiny block per row.
///
/// The rows take `x` because a tensor has far more of them than it has of the
/// axes beyond them, and `y` and `z` hold 65535 where `x` holds 2^31.
/// The caller sets `blockDim.x` to a whole multiple of `inner`, or to
/// `MAX_THREADS` when a row does not fit in a block.
template <typename T>
static __device__ void
copy_last2(const T *input, int in_offset, int in_stride_prev, int in_stride_inner,
           T *output, int out_offset, int out_stride_prev, int out_stride_inner,
           int prev, int inner) {
  const int rows = blockDim.x / inner;
  if (rows == 0) {
    const int p = blockIdx.x;
    in_offset += p * in_stride_prev;
    out_offset += p * out_stride_prev;
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
      output[out_offset + i * out_stride_inner] =
          input[in_offset + i * in_stride_inner];
    }
    return;
  }
  const int p = blockIdx.x * rows + threadIdx.x / inner;
  if (p >= prev) {
    return;
  }
  const int i = threadIdx.x % inner;
  output[out_offset + p * out_stride_prev + i * out_stride_inner] =
      input[in_offset + p * in_stride_prev + i * in_stride_inner];
}

/// A batch of 2D transposes, see tract_gpu::utils::TransposeLaunch. A block
/// stages a TILE square through shared memory so that both the read, along the
/// input's unit-stride rows, and the write, along the output's unit-stride
/// columns, are coalesced. The extra column keeps the transposed shared-memory
/// read off a single bank.
#define TRANSPOSE_TILE 32
template <typename T>
static __device__ void copy_transpose(const T *input, T *output,
                                      int in_batch_stride, int in_col_stride,
                                      int out_batch_stride, int out_row_stride,
                                      int rows, int cols) {
  __shared__ T tile[TRANSPOSE_TILE][TRANSPOSE_TILE + 1];
  input += (int)blockIdx.z * in_batch_stride;
  output += (int)blockIdx.z * out_batch_stride;
  const int r0 = blockIdx.y * TRANSPOSE_TILE;
  const int c0 = blockIdx.x * TRANSPOSE_TILE;
  for (int j = threadIdx.y; j < TRANSPOSE_TILE; j += blockDim.y) {
    const int r = r0 + threadIdx.x;
    const int c = c0 + j;
    if (r < rows && c < cols) {
      tile[j][threadIdx.x] = input[r + c * in_col_stride];
    }
  }
  __syncthreads();
  for (int j = threadIdx.y; j < TRANSPOSE_TILE; j += blockDim.y) {
    const int r = r0 + j;
    const int c = c0 + threadIdx.x;
    if (r < rows && c < cols) {
      output[r * out_row_stride + c] = tile[threadIdx.x][j];
    }
  }
}

/* The axes beyond the innermost two are packed into blockIdx.y and blockIdx.z,
   neither of which holds more than 65535 blocks. The last of z's blocks can run
   past them, so every rank checks the outermost index it decodes. */
#define INSTANTIATE_COPY(name, T)                                              \
  extern "C" __global__ void copy_nd1_##name(                                  \
      const T *input, T *output, int32_t in_strides_0, int32_t out_shape_0,    \
      int32_t out_strides_0) {                                                 \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < out_shape_0;       \
         i += blockDim.x * gridDim.x) {                                        \
      output[i * out_strides_0] = input[i * in_strides_0];                     \
    }                                                                          \
  }                                                                            \
                                                                               \
  extern "C" __global__ void copy_transpose_##name(                            \
      const T *input, T *output, int32_t in_batch_stride,                      \
      int32_t in_col_stride, int32_t out_batch_stride, int32_t out_row_stride, \
      int32_t rows, int32_t cols) {                                            \
    copy_transpose<T>(input, output, in_batch_stride, in_col_stride,           \
                      out_batch_stride, out_row_stride, rows, cols);           \
  }                                                                            \
                                                                               \
  extern "C" __global__ void copy_nd2_##name(                                  \
      const T *input, T *output, int32_t in_strides_0, int32_t in_strides_1,   \
      int32_t out_shape_0, int32_t out_shape_1, int32_t out_strides_0,         \
      int32_t out_strides_1) {                                                 \
    copy_last2<T>(input, 0, in_strides_0, in_strides_1, output, 0,             \
                  out_strides_0, out_strides_1, out_shape_0, out_shape_1);     \
  }                                                                            \
                                                                               \
  extern "C" __global__ void copy_nd3_##name(                                  \
      const T *input, T *output, int32_t in_strides_0, int32_t in_strides_1,   \
      int32_t in_strides_2, int32_t out_shape_0, int32_t out_shape_1,          \
      int32_t out_shape_2, int32_t out_strides_0, int32_t out_strides_1,       \
      int32_t out_strides_2) {                                                 \
    const int i0 = blockIdx.y + blockIdx.z * gridDim.y;                        \
    if (i0 >= out_shape_0) {                                                   \
      return;                                                                  \
    }                                                                          \
    copy_last2<T>(input, i0 * in_strides_0, in_strides_1, in_strides_2,        \
                  output, i0 * out_strides_0, out_strides_1, out_strides_2,    \
                  out_shape_1, out_shape_2);                                   \
  }                                                                            \
                                                                               \
  extern "C" __global__ void copy_nd4_##name(                                  \
      const T *input, T *output, int32_t in_strides_0, int32_t in_strides_1,   \
      int32_t in_strides_2, int32_t in_strides_3, int32_t out_shape_0,         \
      int32_t out_shape_1, int32_t out_shape_2, int32_t out_shape_3,           \
      int32_t out_strides_0, int32_t out_strides_1, int32_t out_strides_2,     \
      int32_t out_strides_3) {                                                 \
    int b = blockIdx.y + blockIdx.z * gridDim.y;                               \
    const int i1 = b % out_shape_1;                                            \
    b /= out_shape_1;                                                          \
    const int i0 = b;                                                          \
    if (i0 >= out_shape_0) {                                                   \
      return;                                                                  \
    }                                                                          \
    copy_last2<T>(input, i0 * in_strides_0 + i1 * in_strides_1, in_strides_2,  \
                  in_strides_3, output,                                        \
                  i0 * out_strides_0 + i1 * out_strides_1, out_strides_2,      \
                  out_strides_3, out_shape_2, out_shape_3);                    \
  }                                                                            \
                                                                               \
  extern "C" __global__ void copy_nd5_##name(                                  \
      const T *input, T *output, int32_t in_strides_0, int32_t in_strides_1,   \
      int32_t in_strides_2, int32_t in_strides_3, int32_t in_strides_4,        \
      int32_t out_shape_0, int32_t out_shape_1, int32_t out_shape_2,           \
      int32_t out_shape_3, int32_t out_shape_4, int32_t out_strides_0,         \
      int32_t out_strides_1, int32_t out_strides_2, int32_t out_strides_3,     \
      int32_t out_strides_4) {                                                 \
    int b = blockIdx.y + blockIdx.z * gridDim.y;                               \
    const int i2 = b % out_shape_2;                                            \
    b /= out_shape_2;                                                          \
    const int i1 = b % out_shape_1;                                            \
    b /= out_shape_1;                                                          \
    const int i0 = b;                                                          \
    if (i0 >= out_shape_0) {                                                   \
      return;                                                                  \
    }                                                                          \
    copy_last2<T>(                                                             \
        input, i0 * in_strides_0 + i1 * in_strides_1 + i2 * in_strides_2,      \
        in_strides_3, in_strides_4, output,                                    \
        i0 * out_strides_0 + i1 * out_strides_1 + i2 * out_strides_2,          \
        out_strides_3, out_strides_4, out_shape_3, out_shape_4);               \
  }                                                                            \
                                                                               \
  extern "C" __global__ void copy_nd6_##name(                                  \
      const T *input, T *output, int32_t in_strides_0, int32_t in_strides_1,   \
      int32_t in_strides_2, int32_t in_strides_3, int32_t in_strides_4,        \
      int32_t in_strides_5, int32_t out_shape_0, int32_t out_shape_1,          \
      int32_t out_shape_2, int32_t out_shape_3, int32_t out_shape_4,           \
      int32_t out_shape_5, int32_t out_strides_0, int32_t out_strides_1,       \
      int32_t out_strides_2, int32_t out_strides_3, int32_t out_strides_4,     \
      int32_t out_strides_5) {                                                 \
    int b = blockIdx.y + blockIdx.z * gridDim.y;                               \
    const int i3 = b % out_shape_3;                                            \
    b /= out_shape_3;                                                          \
    const int i2 = b % out_shape_2;                                            \
    b /= out_shape_2;                                                          \
    const int i1 = b % out_shape_1;                                            \
    b /= out_shape_1;                                                          \
    const int i0 = b;                                                          \
    if (i0 >= out_shape_0) {                                                   \
      return;                                                                  \
    }                                                                          \
    copy_last2<T>(input,                                                       \
                  i0 * in_strides_0 + i1 * in_strides_1 + i2 * in_strides_2 +  \
                      i3 * in_strides_3,                                       \
                  in_strides_4, in_strides_5, output,                          \
                  i0 * out_strides_0 + i1 * out_strides_1 +                    \
                      i2 * out_strides_2 + i3 * out_strides_3,                 \
                  out_strides_4, out_strides_5, out_shape_4, out_shape_5);     \
  }

#define INSTANTIATE_CAST_FROM(tname, type)                                     \
  INSTANTIATE_CAST_OP(tname##_bool, type, bool)                                \
  INSTANTIATE_CAST_OP(tname##_f32, type, float)                                \
  INSTANTIATE_CAST_OP(tname##_f16, type, __half)                               \
  INSTANTIATE_CAST_OP(tname##_bf16, type, __nv_bfloat16)                       \
  INSTANTIATE_CAST_OP(tname##_u8, type, uint8_t)                               \
  INSTANTIATE_CAST_OP(tname##_u16, type, uint16_t)                             \
  INSTANTIATE_CAST_OP(tname##_u32, type, uint32_t)                             \
  INSTANTIATE_CAST_OP(tname##_u64, type, uint64_t)                             \
  INSTANTIATE_CAST_OP(tname##_i8, type, int8_t)                                \
  INSTANTIATE_CAST_OP(tname##_i16, type, int16_t)                              \
  INSTANTIATE_CAST_OP(tname##_i32, type, int32_t)                              \
  INSTANTIATE_CAST_OP(tname##_i64, type, int64_t)

// Copy kernels: only u8/u16/u32/u64 (copy is type-size based)
INSTANTIATE_COPY(u8, uint8_t)
INSTANTIATE_COPY(u16, uint16_t)
INSTANTIATE_COPY(u32, uint32_t)
INSTANTIATE_COPY(u64, uint64_t)

// Cast kernels: all types
INSTANTIATE_CAST_FROM(bool, bool)
INSTANTIATE_CAST_FROM(f32, float)
INSTANTIATE_CAST_FROM(f16, __half)
INSTANTIATE_CAST_FROM(bf16, __nv_bfloat16)
INSTANTIATE_CAST_FROM(i8, int8_t)
INSTANTIATE_CAST_FROM(i16, int16_t)
INSTANTIATE_CAST_FROM(i32, int32_t)
INSTANTIATE_CAST_FROM(i64, int64_t)
INSTANTIATE_CAST_FROM(u8, uint8_t)
INSTANTIATE_CAST_FROM(u16, uint16_t)
INSTANTIATE_CAST_FROM(u32, uint32_t)
INSTANTIATE_CAST_FROM(u64, uint64_t)

// Rotate half: only float types
INSTANTIATE_ROTATE_HALF(f32, float)
INSTANTIATE_ROTATE_HALF(f16, __half)
INSTANTIATE_ROTATE_HALF(bf16, __nv_bfloat16)

// Diagonal gather (Transformer-XL rel-pos skew, folded):
//   out[..., i, k] = in[..., i, offset + k - i], 0 on out-of-bounds.
// Leading axes are flattened by the host into one batch axis.  Each thread
// owns one (b, i, k) output element — bandwidth-bound, no shared memory.
#define INSTANTIATE_DIAG_GATHER(name, T)                                       \
    extern "C" __global__ void diag_gather_##name(                             \
        const T *input, T *output, const int32_t offset,                       \
        const int32_t batch, const int32_t t_q, const int32_t r_in,            \
        const int32_t out_len, const int32_t in_stride_b,                      \
        const int32_t in_stride_i, const int32_t in_stride_r,                  \
        const int32_t out_stride_b, const int32_t out_stride_i,                \
        const int32_t out_stride_k) {                                          \
        const int32_t k = blockIdx.x * blockDim.x + threadIdx.x;               \
        if (k >= out_len)                                                      \
            return;                                                            \
        const int32_t i = blockIdx.y;                                          \
        const int32_t b = blockIdx.z;                                          \
        const int32_t r = offset + k - i;                                      \
        T *out_ptr = output + b * out_stride_b + i * out_stride_i +            \
                     k * out_stride_k;                                         \
        if (r >= 0 && r < r_in) {                                              \
            const T *in_ptr =                                                  \
                input + b * in_stride_b + i * in_stride_i + r * in_stride_r;   \
            *out_ptr = *in_ptr;                                                \
        } else {                                                               \
            *out_ptr = (T)0;                                                   \
        }                                                                      \
    }

INSTANTIATE_DIAG_GATHER(f32, float)
INSTANTIATE_DIAG_GATHER(f16, __half)
INSTANTIATE_DIAG_GATHER(bf16, __nv_bfloat16)

// Gather along one axis:
//   out[i_pre, i_n, i_post] = data[i_pre, indices[i_n], i_post]
// where the host flattens to (pre × a_size × post) for data and
// (pre × n_indices × post) for output.  `n_indices` here is the *flat*
// indices count (product of the indices tensor's shape).  Negative indices
// wrap with `a_size`, matching the CPU contract; an index still outside
// [0, a_size) yields 0. The rows of `post` elements are spread over the blocks
// as in copy_last2.
#define INSTANTIATE_GATHER(name, T)                                            \
    extern "C" __global__ void gather_##name(                                  \
        const T *data, const int64_t *indices, T *output, const int32_t pre,   \
        const int32_t a_size, const int32_t post, const int32_t n_indices) {   \
        const int32_t rows = blockDim.x / post;                                \
        const int32_t row =                                                    \
            rows ? blockIdx.x * rows + threadIdx.x / post : blockIdx.x;        \
        const int32_t i_pre = row / n_indices;                                 \
        if (i_pre >= pre)                                                      \
            return;                                                            \
        int64_t k = indices[row % n_indices];                                  \
        if (k < 0)                                                             \
            k += a_size;                                                       \
        const bool in_range = k >= 0 && k < a_size;                            \
        const T *in = data + ((int64_t)i_pre * a_size + k) * post;             \
        T *out = output + (int64_t)row * post;                                 \
        for (int32_t i = threadIdx.x % post; i < post; i += blockDim.x)        \
            out[i] = in_range ? in[i] : (T)0;                                  \
    }

INSTANTIATE_GATHER(f32, float)
INSTANTIATE_GATHER(f16, __half)
INSTANTIATE_GATHER(bf16, __nv_bfloat16)
INSTANTIATE_GATHER(i64, int64_t)

// Row gather from a Q4_0 matrix of `rows` rows of `row_blocks` blocks each,
// dequantized: output row n is the first `k` values of row indices[n]. Rows
// may carry trailing padding blocks past `k`. Indices wrap and default to 0 as
// in gather above.
#define INSTANTIATE_GATHER_Q4_0(name, T)                                        \
    extern "C" __global__ void gather_q4_0_##name(                              \
        const block_q4_0 *data, const int64_t *indices, T *output,             \
        const int32_t rows, const int32_t row_blocks, const int32_t k) {       \
        const int32_t i = blockIdx.y * blockDim.x + threadIdx.x;               \
        if (i >= k)                                                            \
            return;                                                            \
        const int64_t n = blockIdx.x;                                          \
        int64_t row = indices[n];                                              \
        if (row < 0)                                                           \
            row += rows;                                                       \
        if (row < 0 || row >= rows) {                                          \
            output[n * k + i] = (T)0.0f;                                       \
            return;                                                            \
        }                                                                      \
        const block_q4_0 *block = data + row * row_blocks + i / QK4_0;         \
        const int32_t j = i % QK4_0;                                           \
        const int32_t q = j < QK4_0 / 2 ? block->qs[j] & 0xF                   \
                                        : block->qs[j - QK4_0 / 2] >> 4;       \
        output[n * k + i] = (T)((float)(q - 8) * __half2float(block->d));      \
    }

INSTANTIATE_GATHER_Q4_0(f32, float)
INSTANTIATE_GATHER_Q4_0(f16, __half)
INSTANTIATE_GATHER_Q4_0(bf16, __nv_bfloat16)

// GatherElements: the output element at some coordinates copies the element of data
// at the same ones, but for the gathered axis, which has a stride of 0 in
// data_stride, where it is at the index found there. Indices wrap and default to 0
// as in gather above. `dims` is the shape of the output, padded with ones in front.
// A block takes a tile of its last two axes.
#define GATHER_ELEMENTS_OUTER_AXIS(ax)                                         \
    if (dim##ax > 1) {                                                         \
        const uint32_t rest = outer / (uint32_t)dim##ax;                       \
        const int64_t coord = outer - rest * (uint32_t)dim##ax;                \
        src += coord * data_stride##ax;                                        \
        idx += coord * index_stride##ax;                                       \
        outer = rest;                                                          \
    }

#define INSTANTIATE_GATHER_ELEMENTS(name, T)                                   \
    extern "C" __global__ void gather_elements_##name(                         \
        const T *data, const int64_t *indices, T *output,                      \
        const int64_t axis_len, const int64_t axis_stride, const int64_t dim0, \
        const int64_t dim1, const int64_t dim2, const int64_t dim3,            \
        const int64_t dim4, const int64_t dim5, const int64_t data_stride0,    \
        const int64_t data_stride1, const int64_t data_stride2,                \
        const int64_t data_stride3, const int64_t data_stride4,                \
        const int64_t data_stride5, const int64_t index_stride0,               \
        const int64_t index_stride1, const int64_t index_stride2,              \
        const int64_t index_stride3, const int64_t index_stride4,              \
        const int64_t index_stride5) {                                         \
        const uint32_t cols = (dim5 + blockDim.x - 1) / blockDim.x;            \
        const uint32_t rows = (dim4 + blockDim.y - 1) / blockDim.y;            \
        const uint32_t tile = blockIdx.x / cols;                               \
        uint32_t outer = tile / rows;                                          \
        const int64_t col = (int64_t)(blockIdx.x % cols) * blockDim.x + threadIdx.x;\
        const int64_t row = (int64_t)(tile % rows) * blockDim.y + threadIdx.y; \
        if (col >= dim5 || row >= dim4)                                        \
            return;                                                            \
        T *dst = output + ((int64_t)outer * dim4 + row) * dim5 + col;          \
        int64_t src = row * data_stride4 + col * data_stride5;                 \
        int64_t idx = row * index_stride4 + col * index_stride5;               \
        GATHER_ELEMENTS_OUTER_AXIS(3)                                          \
        GATHER_ELEMENTS_OUTER_AXIS(2)                                          \
        GATHER_ELEMENTS_OUTER_AXIS(1)                                          \
        src += outer * data_stride0;                                           \
        idx += outer * index_stride0;                                          \
        int64_t k = indices[idx];                                              \
        if (k < 0)                                                             \
            k += axis_len;                                                     \
        *dst = (k < 0 || k >= axis_len) ? (T)0 : data[src + k * axis_stride];  \
    }

INSTANTIATE_GATHER_ELEMENTS(f32, float)
INSTANTIATE_GATHER_ELEMENTS(f16, __half)
INSTANTIATE_GATHER_ELEMENTS(bf16, __nv_bfloat16)
INSTANTIATE_GATHER_ELEMENTS(i64, int64_t)

// GatherNd with coordinate rows in f32 or i64: output element i copies the element of
// slice `row = i / inner` at `i % inner`, the slice being picked in batch
// `row / rows` by the n coordinates of that row. Negative coordinates wrap; a
// coordinate still outside its axis, NaN included, yields 0.
static __device__ __forceinline__ float whole(float c) { return truncf(c); }
static __device__ __forceinline__ int64_t whole(int64_t c) { return c; }

#define INSTANTIATE_GATHER_ND(name, T, C)                                      \
    extern "C" __global__ void gather_nd_##name(                               \
        const T *data, const C *indices, T *output, const int64_t len,         \
        const int64_t inner, const int64_t rows, const int32_t n,              \
        const int64_t batch_stride, const int32_t dim0, const int32_t dim1,    \
        const int32_t dim2, const int32_t dim3, const int64_t stride0,         \
        const int64_t stride1, const int64_t stride2,                          \
        const int64_t stride3) {                                               \
        const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;      \
        if (i >= len)                                                          \
            return;                                                            \
        const int32_t dims[4] = {dim0, dim1, dim2, dim3};                      \
        const int64_t strides[4] = {stride0, stride1, stride2, stride3};       \
        const int64_t row = i / inner;                                         \
        int64_t src = (row / rows) * batch_stride + i % inner;                 \
        for (int32_t k = 0; k < n; k++) {                                      \
            C c = whole(indices[row * n + k]);                                 \
            if (c < 0)                                                         \
                c += (C)dims[k];                                               \
            if (!(c >= 0 && c < (C)dims[k])) {                                 \
                output[i] = (T)0;                                              \
                return;                                                        \
            }                                                                  \
            src += (int64_t)c * strides[k];                                    \
        }                                                                      \
        output[i] = data[src];                                                 \
    }

INSTANTIATE_GATHER_ND(f32_by_f32, float, float)
INSTANTIATE_GATHER_ND(f16_by_f32, __half, float)
INSTANTIATE_GATHER_ND(bf16_by_f32, __nv_bfloat16, float)
INSTANTIATE_GATHER_ND(i64_by_f32, int64_t, float)
INSTANTIATE_GATHER_ND(f32_by_i64, float, int64_t)
INSTANTIATE_GATHER_ND(f16_by_i64, __half, int64_t)
INSTANTIATE_GATHER_ND(bf16_by_i64, __nv_bfloat16, int64_t)
INSTANTIATE_GATHER_ND(i64_by_i64, int64_t, int64_t)

// Resamples one axis of a [outer, len_in, inner] view into [outer, len_out, inner]:
// each output element is the weighted sum, accumulated in float, of the `window`
// input taps the host-built plan lists for its position along the axis.
#define INSTANTIATE_RESIZE_AXIS(name, T)                                        \
    extern "C" __global__ void resize_axis_##name(                              \
        const T *input, T *output, const int32_t *indices,                      \
        const float *weights, const int32_t outer, const int32_t len_in,        \
        const int32_t len_out, const int32_t inner, const int32_t window) {     \
        int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;           \
        if (idx >= (int64_t)outer * len_out * inner)                            \
            return;                                                             \
        const int32_t i = (int32_t)(idx % inner);                               \
        idx /= inner;                                                           \
        const int32_t x = (int32_t)(idx % len_out);                             \
        const int64_t o = idx / len_out;                                        \
        const int64_t in_base = o * len_in * inner + i;                         \
        float acc = 0.0f;                                                       \
        for (int32_t k = 0; k < window; ++k) {                                  \
            const float w = weights[x * window + k];                            \
            if (w != 0.0f)                                                      \
                acc += w * (float)input[in_base +                               \
                                        (int64_t)indices[x * window + k] *      \
                                            inner];                             \
        }                                                                       \
        output[(o * len_out + x) * inner + i] = (T)acc;                         \
    }

INSTANTIATE_RESIZE_AXIS(f32, float)
INSTANTIATE_RESIZE_AXIS(f16, __half)
INSTANTIATE_RESIZE_AXIS(bf16, __nv_bfloat16)

// Cumulative sum along one axis of a contiguous tensor viewed as (outer, len, inner):
// one thread per (outer, inner) lane walks the axis, accumulating in Acc. `exclusive`
// writes the sum of the previous elements, `reverse` walks from the end.
#define INSTANTIATE_CUMSUM(name, T, Acc)                                       \
    extern "C" __global__ void cumsum_##name(                                  \
        const T *input, T *output, const int32_t outer, const int32_t len,     \
        const int32_t inner, const int32_t exclusive, const int32_t reverse) { \
        const int32_t lane = blockIdx.x * blockDim.x + threadIdx.x;            \
        if (lane >= outer * inner)                                             \
            return;                                                            \
        const int64_t base = (int64_t)(lane / inner) * len * inner + lane % inner; \
        Acc acc = (Acc)0;                                                      \
        for (int32_t s = 0; s < len; ++s) {                                    \
            const int64_t ix = base + (int64_t)(reverse ? len - 1 - s : s) * inner; \
            const Acc v = (Acc)input[ix];                                      \
            if (exclusive) {                                                   \
                output[ix] = (T)acc;                                           \
                acc += v;                                                      \
            } else {                                                           \
                acc += v;                                                      \
                output[ix] = (T)acc;                                           \
            }                                                                  \
        }                                                                      \
    }

INSTANTIATE_CUMSUM(f32, float, float)
INSTANTIATE_CUMSUM(f16, __half, float)
INSTANTIATE_CUMSUM(i32, int32_t, int32_t)
INSTANTIATE_CUMSUM(i64, int64_t, int64_t)

#define TOPK_CHUNK 2048
#define TOPK_THREADS 1024

static __device__ __forceinline__ uint32_t topk_order(float v, int32_t largest) {
    uint32_t u = __float_as_uint(v);
    const uint32_t magnitude = u & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u)
        return 1;
    u = magnitude == 0 ? 0x80000000u : (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return largest ? u : ~u;
}

static __device__ void topk_sort_chunk(unsigned long long *s) {
    const int32_t t = threadIdx.x;
    for (int32_t size = 2; size <= TOPK_CHUNK; size <<= 1) {
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int32_t lo = 2 * t - (t & (stride - 1));
            const int32_t hi = lo + stride;
            const bool desc = (lo & size) == 0;
            const unsigned long long a = s[lo];
            const unsigned long long b = s[hi];
            if ((a < b) == desc) {
                s[lo] = b;
                s[hi] = a;
            }
        }
    }
    __syncthreads();
}

static __device__ void topk_store_chunk(const unsigned long long *s,
                                        unsigned long long *out,
                                        const int64_t row, const int32_t chunk,
                                        const int32_t k, const int32_t out_len) {
    for (int32_t j = threadIdx.x; j < k; j += TOPK_THREADS)
        out[row * out_len + (int64_t)chunk * k + j] = s[j];
}

#define INSTANTIATE_TOPK(name, T)                                              \
    extern "C" __global__ void topk_chunk_values_##name(                       \
        const T *values, unsigned long long *keys, const int32_t n,            \
        const int32_t k, const int32_t largest, const int32_t chunks,          \
        const int32_t out_len) {                                               \
        __shared__ unsigned long long s[TOPK_CHUNK];                           \
        const int64_t row = blockIdx.x / chunks;                               \
        const int32_t chunk = blockIdx.x % chunks;                             \
        for (int32_t i = threadIdx.x; i < TOPK_CHUNK; i += TOPK_THREADS) {     \
            const int32_t ix = chunk * TOPK_CHUNK + i;                         \
            unsigned long long key = 0;                                        \
            if (ix < n) {                                                      \
                const uint32_t ord =                                           \
                    topk_order((float)values[row * n + ix], largest);          \
                key = ((unsigned long long)ord << 32) |                        \
                      (unsigned long long)(0xFFFFFFFFu - (uint32_t)ix);        \
            }                                                                  \
            s[i] = key;                                                        \
        }                                                                      \
        topk_sort_chunk(s);                                                    \
        topk_store_chunk(s, keys, row, chunk, k, out_len);                     \
    }                                                                          \
                                                                               \
    extern "C" __global__ void topk_finish_##name(                             \
        const unsigned long long *keys, const T *values, T *out_values,        \
        int64_t *out_indices, const int32_t n, const int32_t k) {              \
        const int64_t row = blockIdx.y;                                        \
        const int32_t j = blockIdx.x * blockDim.x + threadIdx.x;               \
        if (j >= k)                                                            \
            return;                                                            \
        const uint32_t ix = 0xFFFFFFFFu - (uint32_t)keys[row * k + j];         \
        out_values[row * k + j] = values[row * n + ix];                        \
        out_indices[row * k + j] = (int64_t)ix;                                \
    }

INSTANTIATE_TOPK(f32, float)
INSTANTIATE_TOPK(f16, __half)

extern "C" __global__ void topk_chunk_keys(const unsigned long long *keys,
                                           unsigned long long *out,
                                           const int32_t len, const int32_t k,
                                           const int32_t chunks,
                                           const int32_t out_len) {
    __shared__ unsigned long long s[TOPK_CHUNK];
    const int64_t row = blockIdx.x / chunks;
    const int32_t chunk = blockIdx.x % chunks;
    for (int32_t i = threadIdx.x; i < TOPK_CHUNK; i += TOPK_THREADS) {
        const int32_t ix = chunk * TOPK_CHUNK + i;
        s[i] = ix < len ? keys[row * len + ix] : 0;
    }
    topk_sort_chunk(s);
    topk_store_chunk(s, out, row, chunk, k, out_len);
}
