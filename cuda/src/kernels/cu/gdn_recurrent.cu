#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define GDN_MAX_ROWS 32
#define GDN_BLOCK 128

static __device__ float gdn_block_sum(float v, float* partials) {
  for (int offset = 16; offset; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (lane == 0) partials[warp] = v;
  __syncthreads();
  float total = lane < blockDim.x / 32 ? partials[lane] : 0.0f;
  for (int offset = 16; offset; offset >>= 1) total += __shfl_xor_sync(0xffffffff, total, offset);
  __syncthreads();
  return total;
}

static __device__ float gdn_lanes_sum(float v, int lanes) {
  for (int offset = 1; offset < lanes; offset <<= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
  return v;
}

// Grid (column blocks, value heads, batch). A state column is split over
// `lanes` adjacent threads (a power of two up to 32), each keeping rows
// lane, lane + lanes, ... in registers for all the steps: the state is read
// once and written once. Every thread joins the block reductions and the
// lane shuffles, active or not.
template <typename T, typename LD, typename ST>
static __device__ void gdn_recurrent(
    const T* query, const T* key, const T* value, const LD* log_decay,
    const T* beta, const ST* initial_state, T* output, ST* final_state,
    int steps, int k_heads, int heads, int width, int lanes,
    int sigmoid_beta) {
  const int head = blockIdx.y;
  const int batch = blockIdx.z;
  const int lane = threadIdx.x % lanes;
  const int column = blockIdx.x * (GDN_BLOCK / lanes) + threadIdx.x / lanes;
  const bool active = column < width;
  const int groups = heads / k_heads;

  extern __shared__ float shared[];
  float* q_normed = shared;
  float* k_normed = shared + width;
  float* partials = shared + 2 * width;

  const long long state_base = ((long long)batch * heads + head) * width * width;
  float state[GDN_MAX_ROWS];
#pragma unroll
  for (int i = 0; i < GDN_MAX_ROWS; ++i) {
    const int row = lane + i * lanes;
    state[i] = active && row < width
                   ? static_cast<float>(initial_state[state_base + (long long)row * width + column])
                   : 0.0f;
  }
  const float scale = rsqrtf(static_cast<float>(width));
  for (int step = 0; step < steps; ++step) {
    const long long token = (long long)batch * steps + step;
    const long long qk_base = (token * k_heads + head / groups) * width;
    const long long v_base = (token * heads + head) * width;
    const long long gate_ix = token * heads + head;
    float q_square = 0.0f;
    float k_square = 0.0f;
    for (int j = threadIdx.x; j < width; j += GDN_BLOCK) {
      const float q = static_cast<float>(query[qk_base + j]);
      const float k = static_cast<float>(key[qk_base + j]);
      q_normed[j] = q;
      k_normed[j] = k;
      q_square = fmaf(q, q, q_square);
      k_square = fmaf(k, k, k_square);
    }
    const float q_inv = rsqrtf(gdn_block_sum(q_square, partials) + 1.0e-6f);
    const float k_inv = rsqrtf(gdn_block_sum(k_square, partials) + 1.0e-6f);
    for (int j = threadIdx.x; j < width; j += GDN_BLOCK) {
      q_normed[j] *= q_inv;
      k_normed[j] *= k_inv;
    }
    __syncthreads();

    const float decay = expf(static_cast<float>(log_decay[gate_ix]));
    float gate = static_cast<float>(beta[gate_ix]);
    if (sigmoid_beta) gate = 1.0f / (1.0f + expf(-gate));
    float predicted = 0.0f;
#pragma unroll
    for (int i = 0; i < GDN_MAX_ROWS; ++i) {
      const int row = lane + i * lanes;
      if (row < width) {
        state[i] *= decay;
        predicted = fmaf(k_normed[row], state[i], predicted);
      }
    }
    predicted = gdn_lanes_sum(predicted, lanes);
    const float v = active ? static_cast<float>(value[v_base + column]) : 0.0f;
    const float residual = (v - predicted) * gate;
    float result = 0.0f;
#pragma unroll
    for (int i = 0; i < GDN_MAX_ROWS; ++i) {
      const int row = lane + i * lanes;
      if (row < width) {
        state[i] = fmaf(k_normed[row], residual, state[i]);
        result = fmaf(q_normed[row], state[i], result);
      }
    }
    result = gdn_lanes_sum(result, lanes);
    if (active && lane == 0) output[v_base + column] = static_cast<T>(result * scale);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < GDN_MAX_ROWS; ++i) {
    const int row = lane + i * lanes;
    if (active && row < width) {
      final_state[state_base + (long long)row * width + column] = static_cast<ST>(state[i]);
    }
  }
}

#define INSTANTIATE_GDN(tn, T, ln, LD, sn, ST)                                 \
  extern "C" __global__ __launch_bounds__(GDN_BLOCK) void                          \
      tract_gdn_recurrent_##tn##_##ln##_##sn(                                 \
      const T* query, const T* key, const T* value, const LD* log_decay,      \
      const T* beta, const ST* initial_state, T* output, ST* final_state,     \
      int steps, int k_heads, int heads, int width, int lanes,                \
      int sigmoid_beta) {                                                     \
    gdn_recurrent<T, LD, ST>(query, key, value, log_decay, beta,              \
                             initial_state, output, final_state, steps,       \
                             k_heads, heads, width, lanes, sigmoid_beta);     \
  }

#define INSTANTIATE_GDN_TYPE(tn, T)                                            \
  INSTANTIATE_GDN(tn, T, f32, float, f32, float)                               \
  INSTANTIATE_GDN(tn, T, f32, float, tn, T)                                    \
  INSTANTIATE_GDN(tn, T, tn, T, f32, float)                                    \
  INSTANTIATE_GDN(tn, T, tn, T, tn, T)

INSTANTIATE_GDN(f32, float, f32, float, f32, float)
INSTANTIATE_GDN_TYPE(f16, __half)
INSTANTIATE_GDN_TYPE(bf16, __nv_bfloat16)

// One thread owns one depthwise channel. Qwen3.5 decoding always appends one
// sample to a four-element causal-convolution cache.
// Sliding-window causal conv update with fused silu, any S and batch
// (direct port of the Metal kernel of the same name). Layout: input/output
// [b, C, S], state [b, C, K], weight [C, K].
template <typename T>
static __device__ void causal_conv1d_update(
    const T* input,
    const T* weight,
    const T* initial_state,
    const T* bias,
    T* output,
    T* final_state,
    int channels,
    int kernel_width,
    int s_len,
    int batch) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int channel = gid % channels;
  const int b = gid / channels;
  if (b >= batch) return;
  const int state_base = (b * channels + channel) * kernel_width;
  const int input_base = (b * channels + channel) * s_len;
  const int weight_base = channel * kernel_width;
  // kernel_width is small (4 for Qwen3.5), keep the window in registers.
  const int MAX_K = 8;
  float window[MAX_K];
  if (kernel_width > MAX_K) return;
  for (int tap = 0; tap < kernel_width; ++tap) {
    window[tap] = static_cast<float>(initial_state[state_base + tap]);
  }
  for (int t = 0; t < s_len; ++t) {
    // shift left, append the new sample: window becomes full[t+1 .. t+k]
    for (int tap = 0; tap < kernel_width - 1; ++tap) {
      window[tap] = window[tap + 1];
    }
    window[kernel_width - 1] = static_cast<float>(input[input_base + t]);
    float sum = bias ? static_cast<float>(bias[channel]) : 0.0f;
    for (int tap = 0; tap < kernel_width; ++tap) {
      sum = fmaf(window[tap], static_cast<float>(weight[weight_base + tap]), sum);
    }
    output[input_base + t] = static_cast<T>(sum / (1.0f + expf(-sum)));
  }
  for (int tap = 0; tap < kernel_width; ++tap) {
    final_state[state_base + tap] = static_cast<T>(window[tap]);
  }
}

#define INSTANTIATE_CAUSAL_CONV1D_UPDATE(tn, T)                                \
  extern "C" __global__ void tract_causal_conv1d_update_##tn(                 \
      const T* input, const T* weight, const T* initial_state, const T* bias, \
      T* output, T* final_state, int channels, int kernel_width, int s_len,   \
      int batch) {                                                            \
    causal_conv1d_update<T>(input, weight, initial_state, bias, output,       \
                            final_state, channels, kernel_width, s_len,       \
                            batch);                                           \
  }

INSTANTIATE_CAUSAL_CONV1D_UPDATE(f32, float)
INSTANTIATE_CAUSAL_CONV1D_UPDATE(f16, __half)
INSTANTIATE_CAUSAL_CONV1D_UPDATE(bf16, __nv_bfloat16)
