#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// One block handles one 128x128 recurrent matrix. Threads own output/value
// columns, which makes every state write coalesced and race-free.
template <typename T, typename LD, typename ST>
static __device__ void gdn_recurrent(
    const T* query,
    const T* key,
    const T* value,
    const LD* log_decay,
    const T* beta,
    const ST* initial_state,
    T* output,
    ST* final_state,
    int heads,
    int width) {
  const int head = blockIdx.x;
  const int column = threadIdx.x;
  if (head >= heads || column >= width) return;

  extern __shared__ float shared[];
  float* q_normed = shared;
  float* k_normed = shared + width;
  float* reductions = shared + 2 * width;

  const int vector_base = head * width;
  const float q = static_cast<float>(query[vector_base + column]);
  const float k = static_cast<float>(key[vector_base + column]);
  reductions[column] = q * q;
  __syncthreads();
  for (int stride = width / 2; stride; stride >>= 1) {
    if (column < stride) reductions[column] += reductions[column + stride];
    __syncthreads();
  }
  const float q_inv = rsqrtf(reductions[0] + 1.0e-6f);
  __syncthreads();
  reductions[column] = k * k;
  __syncthreads();
  for (int stride = width / 2; stride; stride >>= 1) {
    if (column < stride) reductions[column] += reductions[column + stride];
    __syncthreads();
  }
  const float k_inv = rsqrtf(reductions[0] + 1.0e-6f);
  q_normed[column] = q * q_inv;
  k_normed[column] = k * k_inv;
  __syncthreads();

  const float decay = expf(static_cast<float>(log_decay[head]));
  float predicted = 0.0f;
  const int matrix_base = head * width * width;
  for (int row = 0; row < width; ++row) {
    const int offset = matrix_base + row * width + column;
    const float state = static_cast<float>(initial_state[offset]) * decay;
    predicted = fmaf(k_normed[row], state, predicted);
  }
  const float residual =
      (static_cast<float>(value[vector_base + column]) - predicted) *
      static_cast<float>(beta[head]);

  float result = 0.0f;
  for (int row = 0; row < width; ++row) {
    const int offset = matrix_base + row * width + column;
    const float state =
        fmaf(k_normed[row], residual,
             static_cast<float>(initial_state[offset]) * decay);
    final_state[offset] = static_cast<ST>(state);
    result = fmaf(q_normed[row], state, result);
  }
  output[vector_base + column] =
      static_cast<T>(result * rsqrtf(static_cast<float>(width)));
}

#define INSTANTIATE_GDN(tn, T, ln, LD, sn, ST)                                 \
  extern "C" __global__ void tract_gdn_recurrent_##tn##_##ln##_##sn(          \
      const T* query, const T* key, const T* value, const LD* log_decay,      \
      const T* beta, const ST* initial_state, T* output, ST* final_state,     \
      int heads, int width) {                                                 \
    gdn_recurrent<T, LD, ST>(query, key, value, log_decay, beta,              \
                             initial_state, output, final_state, heads,       \
                             width);                                          \
  }

#define INSTANTIATE_GDN_TYPE(tn, T)                                            \
  INSTANTIATE_GDN(tn, T, f32, float, f32, float)                               \
  INSTANTIATE_GDN(tn, T, f32, float, tn, T)                                    \
  INSTANTIATE_GDN(tn, T, tn, T, f32, float)                                    \
  INSTANTIATE_GDN(tn, T, tn, T, tn, T)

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

INSTANTIATE_CAUSAL_CONV1D_UPDATE(f16, __half)
INSTANTIATE_CAUSAL_CONV1D_UPDATE(bf16, __nv_bfloat16)
