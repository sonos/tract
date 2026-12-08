#include <metal_math>
#include <metal_stdlib>

using namespace metal;

#define NUM_SIMDGROUP 32

METAL_FUNC uint indices_to_idx_2(uint2 indices,
                                 constant const size_t strides[2]) {
    return indices.x * strides[1] + indices.y * strides[0];
}

METAL_FUNC uint indices_to_idx_3(uint3 indices,
                                 constant const size_t strides[3]) {
    return indices.x * strides[2] + indices.y * strides[1] +
           indices.z * strides[0];
}

METAL_FUNC uint indices_to_idx_4(uint3 indices, constant const size_t shape[4],
                                 constant const size_t strides[4]) {
    auto idx = indices.x * strides[3] + indices.y * strides[2];
    idx += (indices.z % shape[1]) * strides[1];
    indices.z /= shape[1];
    idx += indices.z * strides[0];
    return idx;
}

// simd_reduce applies any normalization and must run exactly once, on the final accumulator.
// A multi-simdgroup reduction folds its per-simdgroup accumulators with simd_accumulate and
// combine, which merge already-accumulated values and never normalize.
// Accumulates in float whatever U is, so an f16 mean does not overflow where
// the f16 sum would.
template <typename U> struct Mean {
    typedef float acc_t;

    float simd_reduce(float val, size_t reduce_dim) {
        return simd_sum(val) / static_cast<float>(reduce_dim);
    }

    float simd_accumulate(float val) { return simd_sum(val); }

    float combine(float a, float b) { return a + b; }

    static constexpr constant float init = 0.0;

    float operator()(float acc, U a) { return acc + static_cast<float>(a); }
};

template <typename U> struct MeanOfSquares {
    typedef float acc_t;

    float simd_reduce(float val, size_t reduce_dim) {
        return simd_sum(val) / static_cast<float>(reduce_dim);
    }

    float simd_accumulate(float val) { return simd_sum(val); }

    float combine(float a, float b) { return a + b; }

    static constexpr constant float init = 0.0;

    // Operator
    float operator()(float acc, U a) {
        float a_f = static_cast<float>(a);
        return acc + a_f * a_f;
    }
};

template <typename U> struct Sum {
    typedef U acc_t;

    U simd_reduce(U val, size_t reduce_dim) { return simd_sum(val); }

    U simd_accumulate(U val) { return simd_sum(val); }

    U combine(U a, U b) { return a + b; }

    static constexpr constant U init = U(0);

    // Operator
    U operator()(U acc, U a) { return acc + a; }
};

template <typename U> struct Min {
    typedef U acc_t;

    template <typename T> T simd_reduce(T val, size_t reduce_dim) {
        return simd_min(val);
    }

    U simd_accumulate(U val) { return simd_min(val); }

    U combine(U a, U b) { return a < b ? a : b; }

    static constexpr constant U init = metal::numeric_limits<U>::infinity();

    // Operator
    U operator()(U a, U b) { return a < b ? a : b; }
};

template <typename U> struct Max {
    typedef U acc_t;

    template <typename T> T simd_reduce(T val, size_t reduce_dim) {
        return simd_max(val);
    }

    U simd_accumulate(U val) { return simd_max(val); }

    U combine(U a, U b) { return a > b ? a : b; }

    static constexpr constant U init = -metal::numeric_limits<U>::infinity();

    // Operator
    U operator()(U a, U b) { return a > b ? a : b; }
};

template <typename U> struct Prod {
    typedef U acc_t;

    U simd_reduce(U val, size_t reduce_dim) { return simd_product(val); }

    U simd_accumulate(U val) { return simd_product(val); }

    U combine(U a, U b) { return a * b; }

    static constexpr constant U init = U(1);

    // Operator
    U operator()(U acc, U a) { return acc * a; }
};

template <typename U> struct All {
    typedef U acc_t;

    U simd_reduce(U val, size_t reduce_dim) { return simd_all(val); }

    U simd_accumulate(U val) { return simd_all(val); }

    U combine(U a, U b) { return a && b; }

    static constexpr constant U init = U(1);

    // Operator
    U operator()(U acc, U a) { return acc && a; }
};

template <typename U> struct Any {
    typedef U acc_t;

    U simd_reduce(U val, size_t reduce_dim) { return simd_any(val); }

    U simd_accumulate(U val) { return simd_any(val); }

    U combine(U a, U b) { return a || b; }

    static constexpr constant U init = U(0);

    // Operator
    U operator()(U acc, U a) { return acc || a; }
};

// IdxT is uint unless the tensor holds more than u32::MAX elements; the host picks the matching
// instantiation. Apple GPUs emulate 64-bit integer arithmetic, so the narrow form matters for
// reductions short enough that address computation dominates.
template <typename F, typename Op, typename IdxT>
[[kernel]] void reduce_nd3(device const void *input_b, device void *output_b,
                           constant const size_t input_shape[3],
                           constant const size_t input_strides[3],
                           constant const size_t output_strides[3],
                           uint3 tgpig [[threadgroup_position_in_grid]],
                           uint tiisg [[thread_index_in_simdgroup]],
                           uint tpsg [[threads_per_simdgroup]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint3 ntg [[threads_per_threadgroup]]) {

    device const F *input = (device const F *)input_b;
    device F *output = (device F *)output_b;

    Op op = Op();

    IdxT reduce_dim = input_shape[1];
    IdxT stride = input_strides[1];

    IdxT out_idx = IdxT(tgpig.x) * IdxT(output_strides[2]) +
                   IdxT(tgpig.y) * IdxT(output_strides[1]) +
                   IdxT(tgpig.z) * IdxT(output_strides[0]);

    device const F *row = input + IdxT(tgpig.x) * IdxT(input_strides[2]) +
                          IdxT(tgpig.z) * IdxT(input_strides[0]);

    IdxT nthreads = ntg.x;
    IdxT tid = sgitg * tpsg + tiisg;

    auto partial_acc = Op::init;
    if (stride == 1 && reduce_dim >= 256) {
        IdxT blocks = reduce_dim / 4;
        for (IdxT b = tid; b < blocks; b += nthreads) {
            IdxT o = b * 4;
            partial_acc = op(partial_acc, row[o]);
            partial_acc = op(partial_acc, row[o + 1]);
            partial_acc = op(partial_acc, row[o + 2]);
            partial_acc = op(partial_acc, row[o + 3]);
        }
        for (IdxT i = blocks * 4 + tid; i < reduce_dim; i += nthreads) {
            partial_acc = op(partial_acc, row[i]);
        }
    } else {
        for (IdxT i = tid; i < reduce_dim; i += nthreads) {
            partial_acc = op(partial_acc, row[i * stride]);
        }
    }

    if (nthreads <= tpsg) {
        auto acc = op.simd_reduce(partial_acc, reduce_dim);
        if (tiisg == 0) {
            output[out_idx] = F(acc);
        }
        return;
    }

    // A threadgroup holds at most 1024 threads, so at most 32 simdgroups.
    threadgroup typename Op::acc_t partials[32];
    auto sg_acc = op.simd_accumulate(partial_acc);
    if (tiisg == 0) {
        partials[sgitg] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        uint nsg = (ntg.x + tpsg - 1) / tpsg;
        auto acc = Op::init;
        for (uint i = tiisg; i < nsg; i += tpsg) {
            acc = op.combine(acc, partials[i]);
        }
        auto total = op.simd_reduce(acc, reduce_dim);
        if (tiisg == 0) {
            output[out_idx] = F(total);
        }
    }
}

typedef decltype(reduce_nd3<float, Prod<float>, uint>) reduce_nd3_t;

#define INSTANTIATE_REDUCE(name, op, tname, type)                              \
    template [[host_name("nn_ops::reduce_" #name "_nd3_" #tname)]] [[kernel]]   \
    reduce_nd3_t reduce_nd3<type, op<type>, uint>;                             \
    template [[host_name("nn_ops::reduce_" #name "_nd3_" #tname                 \
                         "_large")]] [[kernel]] reduce_nd3_t                   \
    reduce_nd3<type, op<type>, size_t>;

INSTANTIATE_REDUCE(mean, Mean, f32, float)
INSTANTIATE_REDUCE(mean, Mean, f16, half)
INSTANTIATE_REDUCE(mean_of_squares, MeanOfSquares, f32, float)
INSTANTIATE_REDUCE(mean_of_squares, MeanOfSquares, f16, half)
INSTANTIATE_REDUCE(sum, Sum, f32, float)
INSTANTIATE_REDUCE(sum, Sum, f16, half)
INSTANTIATE_REDUCE(min, Min, f32, float)
INSTANTIATE_REDUCE(min, Min, f16, half)
INSTANTIATE_REDUCE(max, Max, f32, float)
INSTANTIATE_REDUCE(max, Max, f16, half)
INSTANTIATE_REDUCE(prod, Prod, f32, float)
INSTANTIATE_REDUCE(prod, Prod, f16, half)
INSTANTIATE_REDUCE(all, All, bool, char)
INSTANTIATE_REDUCE(any, Any, bool, char)

#if __METAL_VERSION__ >= 310
// simd reductions take no `bfloat`: bf16 reduces with the f32 op, widening each element.
template <typename Op> struct BF16In {
    typedef typename Op::acc_t acc_t;

    acc_t simd_reduce(acc_t val, size_t reduce_dim) { return Op().simd_reduce(val, reduce_dim); }

    acc_t simd_accumulate(acc_t val) { return Op().simd_accumulate(val); }

    acc_t combine(acc_t a, acc_t b) { return Op().combine(a, b); }

    static constexpr constant acc_t init = Op::init;

    acc_t operator()(acc_t acc, bfloat a) { return Op()(acc, static_cast<float>(a)); }
};

#define INSTANTIATE_REDUCE_BF16(name, op)                                      \
    template [[host_name("nn_ops::reduce_" #name "_nd3_bf16")]] [[kernel]]      \
    reduce_nd3_t reduce_nd3<bfloat, BF16In<op<float>>, uint>;                  \
    template [[host_name("nn_ops::reduce_" #name "_nd3_bf16_large")]] [[kernel]] \
    reduce_nd3_t reduce_nd3<bfloat, BF16In<op<float>>, size_t>;

INSTANTIATE_REDUCE_BF16(mean, Mean)
INSTANTIATE_REDUCE_BF16(mean_of_squares, MeanOfSquares)
INSTANTIATE_REDUCE_BF16(sum, Sum)
INSTANTIATE_REDUCE_BF16(min, Min)
INSTANTIATE_REDUCE_BF16(max, Max)
INSTANTIATE_REDUCE_BF16(prod, Prod)
#endif

// The best (value, index) pair over a simdgroup's active lanes: the extreme
// value first, then the lowest (or, with LAST, highest) index holding it.
template <bool IS_MAX, bool LAST>
METAL_FUNC void arg_simd_reduce(thread float &v, thread uint &i) {
    float best = IS_MAX ? simd_max(v) : simd_min(v);
    uint candidate = v == best ? i : (LAST ? 0u : UINT_MAX);
    i = LAST ? simd_max(candidate) : simd_min(candidate);
    v = best;
}

// Index of the extreme value along the middle axis of a rank-3 view, written as
// int64. The scan starts from (0, +-max of F) and skips NaN, like core's
// ArgMax/ArgMin, and ties resolve on the index, so the result does not depend
// on how threads split the axis.
template <typename F, bool IS_MAX, bool LAST, typename IdxT>
[[kernel]] void arg_reduce_nd3(device const void *input_b,
                               device void *output_b,
                               constant const size_t input_shape[3],
                               constant const size_t input_strides[3],
                               constant const size_t output_strides[3],
                               uint3 tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint tpsg [[threads_per_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]],
                               uint3 ntg [[threads_per_threadgroup]]) {
    device const F *input = (device const F *)input_b;
    device long *output = (device long *)output_b;

    IdxT reduce_dim = input_shape[1];
    IdxT stride = input_strides[1];

    IdxT out_idx = IdxT(tgpig.x) * IdxT(output_strides[2]) +
                   IdxT(tgpig.y) * IdxT(output_strides[1]) +
                   IdxT(tgpig.z) * IdxT(output_strides[0]);

    device const F *row = input + IdxT(tgpig.x) * IdxT(input_strides[2]) +
                          IdxT(tgpig.z) * IdxT(input_strides[0]);

    IdxT nthreads = ntg.x;
    IdxT tid = sgitg * tpsg + tiisg;

    const float start = IS_MAX ? -float(metal::numeric_limits<F>::max())
                               : float(metal::numeric_limits<F>::max());
    float best = start;
    uint best_i = 0;
    for (IdxT i = tid; i < reduce_dim; i += nthreads) {
        float v = float(row[i * stride]);
        bool better = IS_MAX ? v > best : v < best;
        bool tie = v == best && (LAST ? uint(i) > best_i : uint(i) < best_i);
        if (!isnan(v) && (better || tie)) {
            best = v;
            best_i = uint(i);
        }
    }

    arg_simd_reduce<IS_MAX, LAST>(best, best_i);
    if (nthreads <= tpsg) {
        if (tiisg == 0) {
            output[out_idx] = long(best_i);
        }
        return;
    }

    threadgroup float partial_v[32];
    threadgroup uint partial_i[32];
    if (tiisg == 0) {
        partial_v[sgitg] = best;
        partial_i[sgitg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        uint nsg = (ntg.x + tpsg - 1) / tpsg;
        best = tiisg < nsg ? partial_v[tiisg] : start;
        best_i = tiisg < nsg ? partial_i[tiisg] : 0u;
        arg_simd_reduce<IS_MAX, LAST>(best, best_i);
        if (tiisg == 0) {
            output[out_idx] = long(best_i);
        }
    }
}

typedef decltype(arg_reduce_nd3<float, true, false, uint>) arg_reduce_nd3_t;

#define INSTANTIATE_ARG_REDUCE_1(name, is_max, last, tname, type)              \
    template [[host_name("nn_ops::reduce_" #name "_nd3_" #tname)]] [[kernel]]   \
    arg_reduce_nd3_t arg_reduce_nd3<type, is_max, last, uint>;                 \
    template [[host_name("nn_ops::reduce_" #name "_nd3_" #tname                 \
                         "_large")]] [[kernel]] arg_reduce_nd3_t               \
    arg_reduce_nd3<type, is_max, last, size_t>;

#define INSTANTIATE_ARG_REDUCE(tname, type)                                    \
    INSTANTIATE_ARG_REDUCE_1(argmax, true, false, tname, type)                 \
    INSTANTIATE_ARG_REDUCE_1(argmax_last, true, true, tname, type)             \
    INSTANTIATE_ARG_REDUCE_1(argmin, false, false, tname, type)                \
    INSTANTIATE_ARG_REDUCE_1(argmin_last, false, true, tname, type)

INSTANTIATE_ARG_REDUCE(f32, float)
INSTANTIATE_ARG_REDUCE(f16, half)
#if __METAL_VERSION__ >= 310
INSTANTIATE_ARG_REDUCE(bf16, bfloat)
#endif

template <typename FI, typename FO>
[[kernel]] void rms_norm_nd3(device const void *input_b, constant void *eps_b,
                             device void *output_b,
                             constant const size_t shape[3],
                             constant const size_t strides[3],
                             threadgroup float *shmem_f32 [[threadgroup(0)]],
                             uint tgpig [[threadgroup_position_in_grid]],
                             ushort tpitg [[thread_position_in_threadgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]],
                             ushort tiisg [[thread_index_in_simdgroup]],
                             ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    device const FI *input = (device const FI *)input_b;
    float eps = ((constant float *)eps_b)[0];
    device FO *output = (device FO *)output_b;

    size_t dim = shape[1];

    size_t base_idx =
        (tgpig % shape[2]) * strides[2] + (tgpig / shape[2]) * strides[0];

    float partial_acc = 0.0;
    for (size_t i = tpitg; i < dim; i += ntg) {
        float el = static_cast<float>(input[base_idx + i * strides[1]]);
        partial_acc += el * el;
    }

    partial_acc = simd_sum(partial_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = partial_acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    partial_acc = shmem_f32[tiisg];
    partial_acc = simd_sum(partial_acc);

    float mean_of_squares = partial_acc / dim;

    float norm = metal::rsqrt(mean_of_squares + eps);

    for (size_t i = tpitg; i < dim; i += ntg) {
        auto idx = base_idx + i * strides[1];
        output[idx] = static_cast<FO>(static_cast<float>(input[idx]) * norm);
    }
}

template <typename I4, typename O4>
[[kernel]] void rms_norm_nd2_l4(device const char *input_b,
                                constant char *eps_b, device char *output_b,
                                constant const size_t &n,
                                constant const size_t &n_div_4,
                                constant const size_t &outer_stride,
                                threadgroup float *shmem_f32 [[threadgroup(0)]],
                                uint tgpig [[threadgroup_position_in_grid]],
                                ushort tpitg [[thread_position_in_threadgroup]],
                                ushort sgitg [[simdgroup_index_in_threadgroup]],
                                ushort tiisg [[thread_index_in_simdgroup]],
                                ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const I4 *x = (device const I4 *)(input_b + tgpig * outer_stride);
    float eps = ((constant float *)eps_b)[0];
    float sumf = 0.0f;

    // parallel sum
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        float4 el = static_cast<float4>(x[i]);
        sumf += dot(el, el);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf / n;
    const float scale = 1.0f / sqrt(mean + eps);

    device O4 *y = (device O4 *)output_b + tgpig * n_div_4;
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        y[i] = static_cast<O4>(static_cast<float4>(x[i]) * scale);
    }
}

// Rounds the normalized value to the norm's own precision before the gamma multiply:
// 0 keeps f32, 1 rounds through half, 2 through bfloat.
template <int ROUND>
float round_rms_normed(float normed) {
    if (ROUND == 1) {
        return float(half(normed));
    }
#if __METAL_VERSION__ >= 310
    if (ROUND == 2) {
        return float(bfloat(normed));
    }
#endif
    return normed;
}

template <int ROUND>
float4 round_rms_normed(float4 normed) {
    if (ROUND == 1) {
        return float4(half4(normed));
    }
#if __METAL_VERSION__ >= 310
    if (ROUND == 2) {
        return float4(bfloat4(normed));
    }
#endif
    return normed;
}

template <typename FI, typename FO, int ROUND>
[[kernel]] void rms_norm_scaled_nd3(device const void *input_b,
                             constant void *eps_b,
                             device const float *scale,
                             device void *output_b,
                             constant const size_t shape[3],
                             constant const size_t strides[3],
                             threadgroup float *shmem_f32 [[threadgroup(0)]],
                             uint tgpig [[threadgroup_position_in_grid]],
                             ushort tpitg [[thread_position_in_threadgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]],
                             ushort tiisg [[thread_index_in_simdgroup]],
                             ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    device const FI *input = (device const FI *)input_b;
    float eps = ((constant float *)eps_b)[0];
    device FO *output = (device FO *)output_b;

    size_t dim = shape[1];

    size_t base_idx =
        (tgpig % shape[2]) * strides[2] + (tgpig / shape[2]) * strides[0];

    float partial_acc = 0.0;
    for (size_t i = tpitg; i < dim; i += ntg) {
        float el = static_cast<float>(input[base_idx + i * strides[1]]);
        partial_acc += el * el;
    }

    partial_acc = simd_sum(partial_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = partial_acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    partial_acc = shmem_f32[tiisg];
    partial_acc = simd_sum(partial_acc);

    float mean_of_squares = partial_acc / dim;

    float norm = metal::rsqrt(mean_of_squares + eps);

    for (size_t i = tpitg; i < dim; i += ntg) {
        auto idx = base_idx + i * strides[1];
        // The graph this fusion replaces materializes the norm output at its
        // own precision before the gamma multiply; keeping the f32
        // accumulator here would make the op more precise than that graph.
        float normed = static_cast<float>(input[idx]) * norm;
        normed = round_rms_normed<ROUND>(normed);
        output[idx] = static_cast<FO>(normed * scale[i]);
    }
}

template <typename I4, typename O4, int ROUND>
[[kernel]] void rms_norm_scaled_nd2_l4(device const char *input_b,
                                constant char *eps_b,
                                device const float4 *scale4,
                                device char *output_b,
                                constant const size_t &n,
                                constant const size_t &n_div_4,
                                constant const size_t &outer_stride,
                                threadgroup float *shmem_f32 [[threadgroup(0)]],
                                uint tgpig [[threadgroup_position_in_grid]],
                                ushort tpitg [[thread_position_in_threadgroup]],
                                ushort sgitg [[simdgroup_index_in_threadgroup]],
                                ushort tiisg [[thread_index_in_simdgroup]],
                                ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const I4 *x = (device const I4 *)(input_b + tgpig * outer_stride);
    float eps = ((constant float *)eps_b)[0];
    float sumf = 0.0f;

    // parallel sum
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        float4 el = static_cast<float4>(x[i]);
        sumf += dot(el, el);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf / n;
    const float scale = 1.0f / sqrt(mean + eps);

    device O4 *y = (device O4 *)output_b + tgpig * n_div_4;
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        float4 normed = static_cast<float4>(x[i]) * scale;
        normed = round_rms_normed<ROUND>(normed);
        y[i] = static_cast<O4>(normed * scale4[i]);
    }
}

// Residual-add fused variants: the input is the elementwise sum of two
// same-shape tensors, computed in the INPUT precision (identical to the
// standalone Add dispatch, so the fusion is bit-exact) and also written out
// (the residual stream needs the sum too). Everything else matches the
// non-add kernels above.
template <typename FI, typename FO>
[[kernel]] void rms_norm_add_nd3(device const void *input_b,
                             device const void *res_b,
                             constant void *eps_b,
                             device void *output_b,
                             device void *sum_b,
                             constant const size_t shape[3],
                             constant const size_t strides[3],
                             threadgroup float *shmem_f32 [[threadgroup(0)]],
                             uint tgpig [[threadgroup_position_in_grid]],
                             ushort tpitg [[thread_position_in_threadgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]],
                             ushort tiisg [[thread_index_in_simdgroup]],
                             ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    device const FI *input = (device const FI *)input_b;
    device const FI *res = (device const FI *)res_b;
    float eps = ((constant float *)eps_b)[0];
    device FO *output = (device FO *)output_b;
    device FI *sum_out = (device FI *)sum_b;

    size_t dim = shape[1];

    size_t base_idx =
        (tgpig % shape[2]) * strides[2] + (tgpig / shape[2]) * strides[0];

    float partial_acc = 0.0;
    for (size_t i = tpitg; i < dim; i += ntg) {
        auto idx = base_idx + i * strides[1];
        const FI v = input[idx] + res[idx];
        sum_out[idx] = v;
        float el = static_cast<float>(v);
        partial_acc += el * el;
    }

    partial_acc = simd_sum(partial_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = partial_acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    partial_acc = shmem_f32[tiisg];
    partial_acc = simd_sum(partial_acc);

    float mean_of_squares = partial_acc / dim;

    float norm = metal::rsqrt(mean_of_squares + eps);

    for (size_t i = tpitg; i < dim; i += ntg) {
        auto idx = base_idx + i * strides[1];
        const FI v = input[idx] + res[idx];
        output[idx] = static_cast<FO>(static_cast<float>(v) * norm);
    }
}

template <typename I4, typename O4>
[[kernel]] void rms_norm_add_nd2_l4(device const char *input_b,
                                device const char *res_b,
                                constant char *eps_b,
                                device char *output_b,
                                device char *sum_b,
                                constant const size_t &n,
                                constant const size_t &n_div_4,
                                constant const size_t &outer_stride,
                                threadgroup float *shmem_f32 [[threadgroup(0)]],
                                ushort tpitg [[thread_position_in_threadgroup]],
                                uint tgpig [[threadgroup_position_in_grid]],
                                ushort sgitg [[simdgroup_index_in_threadgroup]],
                                ushort tiisg [[thread_index_in_simdgroup]],
                                ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const I4 *x = (device const I4 *)(input_b + tgpig * outer_stride);
    device const I4 *r = (device const I4 *)(res_b + tgpig * outer_stride);
    device I4 *s = (device I4 *)(sum_b + tgpig * outer_stride);
    float eps = ((constant float *)eps_b)[0];
    float sumf = 0.0f;

    // parallel sum
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        const I4 v = x[i] + r[i];
        s[i] = v;
        float4 el = static_cast<float4>(v);
        sumf += dot(el, el);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf / n;
    const float scale = 1.0f / sqrt(mean + eps);

    device O4 *y = (device O4 *)output_b + tgpig * n_div_4;
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        y[i] = static_cast<O4>(static_cast<float4>(x[i] + r[i]) * scale);
    }
}

template <typename FI, typename FO, int ROUND>
[[kernel]] void rms_norm_scaled_add_nd3(device const void *input_b,
                             device const void *res_b,
                             constant void *eps_b,
                             device const float *scale,
                             device void *output_b,
                             device void *sum_b,
                             constant const size_t shape[3],
                             constant const size_t strides[3],
                             threadgroup float *shmem_f32 [[threadgroup(0)]],
                             uint tgpig [[threadgroup_position_in_grid]],
                             ushort tpitg [[thread_position_in_threadgroup]],
                             ushort sgitg [[simdgroup_index_in_threadgroup]],
                             ushort tiisg [[thread_index_in_simdgroup]],
                             ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    device const FI *input = (device const FI *)input_b;
    device const FI *res = (device const FI *)res_b;
    float eps = ((constant float *)eps_b)[0];
    device FO *output = (device FO *)output_b;
    device FI *sum_out = (device FI *)sum_b;

    size_t dim = shape[1];

    size_t base_idx =
        (tgpig % shape[2]) * strides[2] + (tgpig / shape[2]) * strides[0];

    float partial_acc = 0.0;
    for (size_t i = tpitg; i < dim; i += ntg) {
        auto idx = base_idx + i * strides[1];
        const FI v = input[idx] + res[idx];
        sum_out[idx] = v;
        float el = static_cast<float>(v);
        partial_acc += el * el;
    }

    partial_acc = simd_sum(partial_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = partial_acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    partial_acc = shmem_f32[tiisg];
    partial_acc = simd_sum(partial_acc);

    float mean_of_squares = partial_acc / dim;

    float norm = metal::rsqrt(mean_of_squares + eps);

    for (size_t i = tpitg; i < dim; i += ntg) {
        auto idx = base_idx + i * strides[1];
        const FI v = input[idx] + res[idx];
        float normed = static_cast<float>(v) * norm;
        normed = round_rms_normed<ROUND>(normed);
        output[idx] = static_cast<FO>(normed * scale[i]);
    }
}

template <typename I4, typename O4, int ROUND>
[[kernel]] void rms_norm_scaled_add_nd2_l4(device const char *input_b,
                                device const char *res_b,
                                constant char *eps_b,
                                device const float4 *scale4,
                                device char *output_b,
                                device char *sum_b,
                                constant const size_t &n,
                                constant const size_t &n_div_4,
                                constant const size_t &outer_stride,
                                threadgroup float *shmem_f32 [[threadgroup(0)]],
                                uint tgpig [[threadgroup_position_in_grid]],
                                ushort tpitg [[thread_position_in_threadgroup]],
                                ushort sgitg [[simdgroup_index_in_threadgroup]],
                                ushort tiisg [[thread_index_in_simdgroup]],
                                ushort ntg [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const I4 *x = (device const I4 *)(input_b + tgpig * outer_stride);
    device const I4 *r = (device const I4 *)(res_b + tgpig * outer_stride);
    device I4 *s = (device I4 *)(sum_b + tgpig * outer_stride);
    float eps = ((constant float *)eps_b)[0];
    float sumf = 0.0f;

    // parallel sum
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        const I4 v = x[i] + r[i];
        s[i] = v;
        float4 el = static_cast<float4>(v);
        sumf += dot(el, el);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf / n;
    const float scale = 1.0f / sqrt(mean + eps);

    device O4 *y = (device O4 *)output_b + tgpig * n_div_4;
    for (size_t i = tpitg; i < n_div_4; i += ntg) {
        float4 normed = static_cast<float4>(x[i] + r[i]) * scale;
        normed = round_rms_normed<ROUND>(normed);
        y[i] = static_cast<O4>(normed * scale4[i]);
    }
}

typedef decltype(rms_norm_nd3<float, float>) rms_norm_nd3_t;
typedef decltype(rms_norm_nd2_l4<float4, float4>) rms_norm_nd2_l4_t;
typedef decltype(rms_norm_scaled_nd3<float, float, 0>) rms_norm_scaled_nd3_t;
typedef decltype(rms_norm_scaled_nd2_l4<float4, float4, 0>) rms_norm_scaled_nd2_l4_t;
typedef decltype(rms_norm_add_nd3<float, float>) rms_norm_add_nd3_t;
typedef decltype(rms_norm_add_nd2_l4<float4, float4>) rms_norm_add_nd2_l4_t;
typedef decltype(rms_norm_scaled_add_nd3<float, float, 0>) rms_norm_scaled_add_nd3_t;
typedef decltype(rms_norm_scaled_add_nd2_l4<float4, float4, 0>)
    rms_norm_scaled_add_nd2_l4_t;

template [[host_name("nn_ops::rms_norm_nd3_f32_f32")]] [[kernel]]
    rms_norm_nd3_t rms_norm_nd3<float, float>;
template [[host_name("nn_ops::rms_norm_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_nd2_l4_t rms_norm_nd2_l4<float4, float4>;
template [[host_name("nn_ops::rms_norm_scaled_nd3_f32_f32")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<float, float, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd3_f32_f32")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<float, float, 1>;
template [[host_name("nn_ops::rms_norm_scaled_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<float4, float4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<float4, float4, 1>;
template [[host_name("nn_ops::rms_norm_nd3_f32_f16")]] [[kernel]]
    rms_norm_nd3_t rms_norm_nd3<float, half>;
template [[host_name("nn_ops::rms_norm_nd2_l4_f32_f16")]] [[kernel]]
    rms_norm_nd2_l4_t rms_norm_nd2_l4<float4, half4>;
template [[host_name("nn_ops::rms_norm_scaled_nd3_f32_f16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<float, half, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd3_f32_f16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<float, half, 1>;
template [[host_name("nn_ops::rms_norm_scaled_nd2_l4_f32_f16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<float4, half4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd2_l4_f32_f16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<float4, half4, 1>;
template [[host_name("nn_ops::rms_norm_nd3_f16_f32")]] [[kernel]]
    rms_norm_nd3_t rms_norm_nd3<half, float>;
template [[host_name("nn_ops::rms_norm_nd2_l4_f16_f32")]] [[kernel]]
    rms_norm_nd2_l4_t rms_norm_nd2_l4<half4, float4>;
template [[host_name("nn_ops::rms_norm_scaled_nd3_f16_f32")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<half, float, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd3_f16_f32")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<half, float, 1>;
template [[host_name("nn_ops::rms_norm_scaled_nd2_l4_f16_f32")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<half4, float4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd2_l4_f16_f32")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<half4, float4, 1>;
template [[host_name("nn_ops::rms_norm_nd3_f16_f16")]] [[kernel]]
    rms_norm_nd3_t rms_norm_nd3<half, half>;
template [[host_name("nn_ops::rms_norm_nd2_l4_f16_f16")]] [[kernel]]
    rms_norm_nd2_l4_t rms_norm_nd2_l4<half4, half4>;
template [[host_name("nn_ops::rms_norm_scaled_nd3_f16_f16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<half, half, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd3_f16_f16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<half, half, 1>;
template [[host_name("nn_ops::rms_norm_scaled_nd2_l4_f16_f16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<half4, half4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_nd2_l4_f16_f16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<half4, half4, 1>;

template [[host_name("nn_ops::rms_norm_add_nd3_f32_f32")]] [[kernel]]
    rms_norm_add_nd3_t rms_norm_add_nd3<float, float>;
template [[host_name("nn_ops::rms_norm_add_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_add_nd2_l4_t rms_norm_add_nd2_l4<float4, float4>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd3_f32_f32")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<float, float, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd3_f32_f32")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<float, float, 1>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<float4, float4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<float4, float4, 1>;
template [[host_name("nn_ops::rms_norm_add_nd3_f32_f16")]] [[kernel]]
    rms_norm_add_nd3_t rms_norm_add_nd3<float, half>;
template [[host_name("nn_ops::rms_norm_add_nd2_l4_f32_f16")]] [[kernel]]
    rms_norm_add_nd2_l4_t rms_norm_add_nd2_l4<float4, half4>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd3_f32_f16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<float, half, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd3_f32_f16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<float, half, 1>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd2_l4_f32_f16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<float4, half4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd2_l4_f32_f16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<float4, half4, 1>;
template [[host_name("nn_ops::rms_norm_add_nd3_f16_f32")]] [[kernel]]
    rms_norm_add_nd3_t rms_norm_add_nd3<half, float>;
template [[host_name("nn_ops::rms_norm_add_nd2_l4_f16_f32")]] [[kernel]]
    rms_norm_add_nd2_l4_t rms_norm_add_nd2_l4<half4, float4>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd3_f16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<half, float, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd3_f16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<half, float, 1>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd2_l4_f16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<half4, float4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd2_l4_f16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<half4, float4, 1>;
template [[host_name("nn_ops::rms_norm_add_nd3_f16_f16")]] [[kernel]]
    rms_norm_add_nd3_t rms_norm_add_nd3<half, half>;
template [[host_name("nn_ops::rms_norm_add_nd2_l4_f16_f16")]] [[kernel]]
    rms_norm_add_nd2_l4_t rms_norm_add_nd2_l4<half4, half4>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd3_f16_f16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<half, half, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd3_f16_f16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<half, half, 1>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd2_l4_f16_f16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<half4, half4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_r16_add_nd2_l4_f16_f16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<half4, half4, 1>;
#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::rms_norm_nd3_bf16_bf16")]] [[kernel]]
    rms_norm_nd3_t rms_norm_nd3<bfloat, bfloat>;
template [[host_name("nn_ops::rms_norm_nd2_l4_bf16_bf16")]] [[kernel]]
    rms_norm_nd2_l4_t rms_norm_nd2_l4<bfloat4, bfloat4>;
template [[host_name("nn_ops::rms_norm_scaled_nd3_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<bfloat, bfloat, 0>;
template [[host_name("nn_ops::rms_norm_scaled_nd2_l4_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<bfloat4, bfloat4, 0>;
template [[host_name("nn_ops::rms_norm_add_nd3_bf16_bf16")]] [[kernel]]
    rms_norm_add_nd3_t rms_norm_add_nd3<bfloat, bfloat>;
template [[host_name("nn_ops::rms_norm_add_nd2_l4_bf16_bf16")]] [[kernel]]
    rms_norm_add_nd2_l4_t rms_norm_add_nd2_l4<bfloat4, bfloat4>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd3_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<bfloat, bfloat, 0>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd2_l4_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<bfloat4, bfloat4, 0>;
template [[host_name("nn_ops::rms_norm_nd3_bf16_f32")]] [[kernel]]
    rms_norm_nd3_t rms_norm_nd3<bfloat, float>;
template [[host_name("nn_ops::rms_norm_nd2_l4_bf16_f32")]] [[kernel]]
    rms_norm_nd2_l4_t rms_norm_nd2_l4<bfloat4, float4>;
template [[host_name("nn_ops::rms_norm_scaled_nd3_bf16_f32")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<bfloat, float, 0>;
template [[host_name("nn_ops::rms_norm_scaled_nd2_l4_bf16_f32")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<bfloat4, float4, 0>;
template [[host_name("nn_ops::rms_norm_add_nd3_bf16_f32")]] [[kernel]]
    rms_norm_add_nd3_t rms_norm_add_nd3<bfloat, float>;
template [[host_name("nn_ops::rms_norm_add_nd2_l4_bf16_f32")]] [[kernel]]
    rms_norm_add_nd2_l4_t rms_norm_add_nd2_l4<bfloat4, float4>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd3_bf16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<bfloat, float, 0>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd2_l4_bf16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<bfloat4, float4, 0>;
template [[host_name("nn_ops::rms_norm_nd3_f32_bf16")]] [[kernel]]
    rms_norm_nd3_t rms_norm_nd3<float, bfloat>;
template [[host_name("nn_ops::rms_norm_nd2_l4_f32_bf16")]] [[kernel]]
    rms_norm_nd2_l4_t rms_norm_nd2_l4<float4, bfloat4>;
template [[host_name("nn_ops::rms_norm_scaled_nd3_f32_bf16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<float, bfloat, 0>;
template [[host_name("nn_ops::rms_norm_scaled_nd2_l4_f32_bf16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<float4, bfloat4, 0>;
template [[host_name("nn_ops::rms_norm_add_nd3_f32_bf16")]] [[kernel]]
    rms_norm_add_nd3_t rms_norm_add_nd3<float, bfloat>;
template [[host_name("nn_ops::rms_norm_add_nd2_l4_f32_bf16")]] [[kernel]]
    rms_norm_add_nd2_l4_t rms_norm_add_nd2_l4<float4, bfloat4>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd3_f32_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<float, bfloat, 0>;
template [[host_name("nn_ops::rms_norm_scaled_add_nd2_l4_f32_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<float4, bfloat4, 0>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd3_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<bfloat, bfloat, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd2_l4_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<bfloat4, bfloat4, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd3_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<bfloat, bfloat, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd2_l4_bf16_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<bfloat4, bfloat4, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd3_bf16_f32")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<bfloat, float, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd2_l4_bf16_f32")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<bfloat4, float4, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd3_bf16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<bfloat, float, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd2_l4_bf16_f32")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<bfloat4, float4, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd3_f32_bf16")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<float, bfloat, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd2_l4_f32_bf16")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<float4, bfloat4, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd3_f32_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<float, bfloat, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd2_l4_f32_bf16")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<float4, bfloat4, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd3_f32_f32")]] [[kernel]]
    rms_norm_scaled_nd3_t rms_norm_scaled_nd3<float, float, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_scaled_nd2_l4_t rms_norm_scaled_nd2_l4<float4, float4, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd3_f32_f32")]] [[kernel]]
    rms_norm_scaled_add_nd3_t rms_norm_scaled_add_nd3<float, float, 2>;
template [[host_name("nn_ops::rms_norm_scaled_rb16_add_nd2_l4_f32_f32")]] [[kernel]]
    rms_norm_scaled_add_nd2_l4_t rms_norm_scaled_add_nd2_l4<float4, float4, 2>;
#endif

struct Sigmoid {
    template <typename T> T operator()(T x) {
        auto y = 1 / (1 + metal::exp(-metal::abs(x)));
        return (x < 0) ? 1 - y : y;
    }
};

template <typename T>
[[kernel]] void silu(device const void *input_b [[buffer(0)]],
                     device void *output_b [[buffer(1)]],
                     uint tpig [[thread_position_in_grid]]) {
    device const T *input = (device const T *)input_b;
    device T *output = (device T *)output_b;

    float x = static_cast<float>(input[tpig]);
    output[tpig] = static_cast<T>(Sigmoid()(x) * x);
}

typedef decltype(silu<float>) silu_t;

template <typename T4>
[[kernel]] void silu_4(device const void *input_b, device void *output_b,
                       uint tpig [[thread_position_in_grid]]) {
    device const T4 *input = (device const T4 *)input_b;
    device T4 *output = (device T4 *)output_b;
    auto x = input[tpig];
    output[tpig] = x / (1.0f + exp(-x));
}

typedef decltype(silu_4<float4>) silu_4_t;

template [[host_name("nn_ops::silu_f32")]] [[kernel]] silu_t silu<float>;
template [[host_name("nn_ops::silu_f16")]] [[kernel]] silu_t silu<half>;

template [[host_name("nn_ops::silu_4_f32")]] [[kernel]] silu_4_t silu_4<float4>;
template [[host_name("nn_ops::silu_4_f16")]] [[kernel]] silu_4_t silu_4<half4>;

#if __METAL_VERSION__ >= 310
[[host_name("nn_ops::silu_4_bf16")]] [[kernel]] void silu_4_bf16(device const void *input_b, device void *output_b,
                            uint tpig [[thread_position_in_grid]]) {
    float4 x = float4(((device const bfloat4 *)input_b)[tpig]);
    ((device bfloat4 *)output_b)[tpig] = bfloat4(x / (1.0f + exp(-x)));
}

template [[host_name("nn_ops::silu_bf16")]] [[kernel]] silu_t silu<bfloat>;
#endif

template <typename T>
[[kernel]] void leaky_relu(device const void *input_b [[buffer(0)]],
                           device void *output_b [[buffer(1)]],
                           constant float &alpha [[buffer(2)]],
                           uint tpig [[thread_position_in_grid]]) {
    device const T *input = (device const T *)input_b;
    device T *output = (device T *)output_b;
    T x = input[tpig];
    output[tpig] = x >= T(0) ? x : T(alpha) * x;
}

typedef decltype(leaky_relu<float>) leaky_relu_t;

template [[host_name("nn_ops::leaky_relu_f32")]] [[kernel]] leaky_relu_t leaky_relu<float>;
template [[host_name("nn_ops::leaky_relu_f16")]] [[kernel]] leaky_relu_t leaky_relu<half>;

#if __METAL_VERSION__ >= 310
[[host_name("nn_ops::leaky_relu_bf16")]] [[kernel]] void leaky_relu_bf16(device const void *input_b [[buffer(0)]],
                                device void *output_b [[buffer(1)]],
                                constant float &alpha [[buffer(2)]],
                                uint tpig [[thread_position_in_grid]]) {
    float x = float(((device const bfloat *)input_b)[tpig]);
    ((device bfloat *)output_b)[tpig] = bfloat(x >= 0.0f ? x : alpha * x);
}
#endif

// Bit test, so fast math cannot fold it away.
METAL_FUNC bool is_neg_inf(float v) { return as_type<uint>(v) == 0xff800000u; }

// A running exp-sum, taken from its max `from` to `to`. A sum that has only
// seen -inf so far holds nothing: exp(-inf - -inf) would be NaN.
METAL_FUNC float rescaled_sum(float psum, float from, float to) {
    return is_neg_inf(from) ? 0.0f : psum * fast::exp(from - to);
}

METAL_FUNC void softmax_accumulate(thread float &pmax, thread float &psum, float x) {
    if (x > pmax) { psum = rescaled_sum(psum, pmax, x); pmax = x; }
    if (!is_neg_inf(pmax)) psum += fast::exp(x - pmax);
}

// Merges every thread's running max and exp-sum into the row's, in every
// thread. `nsg` is uniform over the threadgroup.
METAL_FUNC void softmax_reduce(thread float &pmax, thread float &psum,
                               threadgroup float *tg_max, threadgroup float *tg_sum,
                               uint sgitg, uint tiisg, uint nsg) {
    float m = simd_max(pmax);
    float s = simd_sum(rescaled_sum(psum, pmax, m));
    if (nsg > 1) {
        if (tiisg == 0) { tg_max[sgitg] = m; tg_sum[sgitg] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float pm = tiisg < nsg ? tg_max[tiisg] : -INFINITY;
        float ps = tiisg < nsg ? tg_sum[tiisg] : 0.0f;
        m = simd_max(pm);
        s = simd_sum(rescaled_sum(ps, pm, m));
    }
    pmax = m;
    psum = s;
}

template <typename F, bool LOG>
[[kernel]] void softmax_nd3(device const void *input_b, device void *output_b,
                            constant const size_t shape[3],
                            constant const size_t strides[3],
                            uint3 tgpig [[threadgroup_position_in_grid]],
                            uint3 tid3  [[thread_position_in_threadgroup]],
                            uint3 tptg3 [[threads_per_threadgroup]],
                            uint sgitg  [[simdgroup_index_in_threadgroup]],
                            uint tiisg  [[thread_index_in_simdgroup]],
                            uint nsg    [[simdgroups_per_threadgroup]]) {
    const uint tid = tid3.x;
    const uint tptg = tptg3.x;
    threadgroup float tg_max[32];
    threadgroup float tg_sum[32];
    device const F *input = (device const F *)input_b;
    device F *output = (device F *)output_b;
    size_t dim = shape[1];
    size_t base = tgpig.x * strides[2] + tgpig.z * strides[0];

    float pmax = -INFINITY;
    float psum = 0.0f;
    for (size_t i = tid; i < dim; i += tptg) {
        softmax_accumulate(pmax, psum, static_cast<float>(input[base + i * strides[1]]));
    }
    softmax_reduce(pmax, psum, tg_max, tg_sum, sgitg, tiisg, nsg);

    if (LOG) {
        float shift = pmax + precise::log(psum);
        for (size_t i = tid; i < dim; i += tptg) {
            auto idx = base + i * strides[1];
            output[idx] = static_cast<F>(static_cast<float>(input[idx]) - shift);
        }
    } else {
        float inv = 1.0f / psum;
        for (size_t i = tid; i < dim; i += tptg) {
            auto idx = base + i * strides[1];
            output[idx] = static_cast<F>(fast::exp(static_cast<float>(input[idx]) - pmax) * inv);
        }
    }
}

typedef decltype(softmax_nd3<float, false>) softmax_nd3_t;

template [[host_name(
    "nn_ops::softmax_nd3_f32")]] [[kernel]] softmax_nd3_t softmax_nd3<float, false>;
template [[host_name(
    "nn_ops::softmax_nd3_f16")]] [[kernel]] softmax_nd3_t softmax_nd3<half, false>;
template [[host_name(
    "nn_ops::log_softmax_nd3_f32")]] [[kernel]] softmax_nd3_t softmax_nd3<float, true>;
template [[host_name(
    "nn_ops::log_softmax_nd3_f16")]] [[kernel]] softmax_nd3_t softmax_nd3<half, true>;

// Fast path for softmax_nd3 restricted to a contiguous softmax axis
// (strides[1]==1) whose length is a multiple of 4; the caller guarantees both
// so the F4 loads stay in bounds and 16-byte aligned. F4 is F's 4-wide vector.
template <typename F, typename F4, bool LOG>
[[kernel]] void softmax_nd3_contig(device const void *input_b, device void *output_b,
                                   constant const size_t shape[3],
                                   constant const size_t strides[3],
                                   uint3 tgpig [[threadgroup_position_in_grid]],
                                   uint3 tid3  [[thread_position_in_threadgroup]],
                                   uint3 tptg3 [[threads_per_threadgroup]],
                                   uint sgitg  [[simdgroup_index_in_threadgroup]],
                                   uint tiisg  [[thread_index_in_simdgroup]],
                                   uint nsg    [[simdgroups_per_threadgroup]]) {
    const uint tid = tid3.x;
    const uint tptg = tptg3.x;
    threadgroup float tg_max[32];
    threadgroup float tg_sum[32];
    device const F *input = (device const F *)input_b;
    device F *output = (device F *)output_b;
    size_t dim = shape[1];
    size_t base = tgpig.x * strides[2] + tgpig.z * strides[0];
    device const F4 *in4 = (device const F4 *)(input + base);
    device F4 *out4 = (device F4 *)(output + base);
    uint vec_dim = (uint)dim >> 2;

    float pmax = -INFINITY;
    float psum = 0.0f;
    for (uint v = tid; v < vec_dim; v += tptg) {
        float4 x = float4(in4[v]);
        float vmax = max(max(x[0], x[1]), max(x[2], x[3]));
        if (vmax > pmax) { psum = rescaled_sum(psum, pmax, vmax); pmax = vmax; }
        if (!is_neg_inf(pmax)) psum += dot(fast::exp(x - pmax), float4(1.0f));
    }
    softmax_reduce(pmax, psum, tg_max, tg_sum, sgitg, tiisg, nsg);

    if (LOG) {
        float shift = pmax + precise::log(psum);
        for (uint v = tid; v < vec_dim; v += tptg) {
            out4[v] = F4(float4(in4[v]) - shift);
        }
    } else {
        float inv = 1.0f / psum;
        for (uint v = tid; v < vec_dim; v += tptg) {
            out4[v] = F4(fast::exp(float4(in4[v]) - pmax) * inv);
        }
    }
}

typedef decltype(softmax_nd3_contig<float, float4, false>) softmax_nd3_contig_f32_t;
template [[host_name("nn_ops::softmax_nd3_contig_f32")]] [[kernel]]
softmax_nd3_contig_f32_t softmax_nd3_contig<float, float4, false>;
template [[host_name("nn_ops::log_softmax_nd3_contig_f32")]] [[kernel]]
softmax_nd3_contig_f32_t softmax_nd3_contig<float, float4, true>;
typedef decltype(softmax_nd3_contig<half, half4, false>) softmax_nd3_contig_f16_t;
template [[host_name("nn_ops::softmax_nd3_contig_f16")]] [[kernel]]
softmax_nd3_contig_f16_t softmax_nd3_contig<half, half4, false>;
template [[host_name("nn_ops::log_softmax_nd3_contig_f16")]] [[kernel]]
softmax_nd3_contig_f16_t softmax_nd3_contig<half, half4, true>;

#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::softmax_nd3_bf16")]] [[kernel]] softmax_nd3_t
    softmax_nd3<bfloat, false>;
template [[host_name("nn_ops::log_softmax_nd3_bf16")]] [[kernel]] softmax_nd3_t
    softmax_nd3<bfloat, true>;
template [[host_name("nn_ops::softmax_nd3_contig_bf16")]] [[kernel]]
softmax_nd3_contig_f32_t softmax_nd3_contig<bfloat, bfloat4, false>;
template [[host_name("nn_ops::log_softmax_nd3_contig_bf16")]] [[kernel]]
softmax_nd3_contig_f32_t softmax_nd3_contig<bfloat, bfloat4, true>;
#endif

template <typename F>
[[kernel]] void scaled_masked_softmax_nd5(
    device const void *input_b, device const void *mask_b,
    constant float *scale_b, device void *output_b,
    constant const size_t shape[5], constant const size_t strides[5],
    constant const size_t mask_strides[5], constant const size_t out_strides[5],

    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint tpsg [[threads_per_simdgroup]],
    uint3 tptg [[thread_position_in_threadgroup]],
    uint3 tptgN [[threads_per_threadgroup]],

    threadgroup float *tgmem [[threadgroup(0)]]) {

    const uint tid = tptg.x;
    const uint tg_sz = tptgN.x;
    const uint sg_id = tid / tpsg;
    const uint lane = tiisg;

    // Grid is (rows, g, b * kh) == (shape[3], shape[2], shape[0] * shape[1])
    const size_t row = (size_t)tgpig.x;
    const size_t h = (size_t)tgpig.y;
    const size_t z = (size_t)tgpig.z;
    const size_t z0 = z / shape[1];
    const size_t z1 = z % shape[1];

    device const F *x = (device const F *)input_b;
    device const F *mask = (device const F *)mask_b;
    device F *out = (device F *)output_b;

    const float scale = *scale_b;

    x += row * strides[3] + h * strides[2] + z1 * strides[1] + z0 * strides[0];
    out += row * out_strides[3] + h * out_strides[2] + z1 * out_strides[1] +
           z0 * out_strides[0];

    const bool has_mask = (mask_b != nullptr);
    if (has_mask) {
        mask += row * mask_strides[3] + h * mask_strides[2] +
                z1 * mask_strides[1] + z0 * mask_strides[0];
    }

    // Threadgroup scratch layout:
    // tgmem[0..31]                -> buf_iw (one float per simdgroup, up to 32
    // simdgroups) tgmem[32..32+cols-1]        -> vals   (float[cols]) If you
    // allocate nextPow2(cols) for vals, that's fine too.
    threadgroup float *buf_iw = tgmem;
    threadgroup float *vals = tgmem + 32;

    const uint simd_size = tpsg; // usually 32 on Apple GPUs
    const uint num_sg = (tg_sz + simd_size - 1u) / simd_size;

    const size_t cols = shape[4];

    // 1) Load (x*scale + mask) and compute max in float
    float max_val = -INFINITY;

    for (size_t col = (size_t)tid; col < cols; col += (size_t)tg_sz) {
        const float xv = (float)x[col * strides[4]] * scale;
        const float mv = has_mask ? (float)mask[col * mask_strides[4]] : 0.0f;
        const float v = xv + mv;

        vals[col] = v;
        max_val = metal::max(max_val, v);
    }

    // reduce max across simdgroup
    float sg_max = simd_max(max_val);

    // write per-simdgroup max
    if (lane == 0) {
        buf_iw[sg_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // reduce across simdgroups using first simdgroup
    if (sg_id == 0) {
        float x0 = (lane < num_sg) ? buf_iw[lane] : -INFINITY;
        float block_max = simd_max(x0);
        if (lane == 0)
            buf_iw[0] = block_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_val = buf_iw[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) exp(vals - max) and sum
    float sum = 0.0f;
    for (size_t col = (size_t)tid; col < cols; col += (size_t)tg_sz) {
        float e = fast::exp(vals[col] - max_val);
        vals[col] = e;
        sum += e;
    }

    float sg_sum = simd_sum(sum);

    if (lane == 0) {
        buf_iw[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float x0 = (lane < num_sg) ? buf_iw[lane] : 0.0f;
        float block_sum = simd_sum(x0);
        if (lane == 0)
            buf_iw[0] = block_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = buf_iw[0];

    const float inv_sum = 1.0f / sum;

    // 3) write output
    for (size_t col = (size_t)tid; col < cols; col += (size_t)tg_sz) {
        float y = vals[col] * inv_sum;
        out[col * out_strides[4]] = (F)y;
    }
}

typedef decltype(scaled_masked_softmax_nd5<float>) scaled_masked_softmax_nd5_t;

template [[host_name("nn_ops::scaled_masked_softmax_nd5_"
                     "f32")]] [[kernel]] scaled_masked_softmax_nd5_t
    scaled_masked_softmax_nd5<float>;
template [[host_name("nn_ops::scaled_masked_softmax_nd5_"
                     "f16")]] [[kernel]] scaled_masked_softmax_nd5_t
    scaled_masked_softmax_nd5<half>;
#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::scaled_masked_softmax_nd5_bf16")]] [[kernel]]
    scaled_masked_softmax_nd5_t scaled_masked_softmax_nd5<bfloat>;
#endif

// Bool-mask variant: mask is uchar (0/1).  Masked positions are substituted
// with -inf before softmax (so exp(-inf)=0 naturally zeroes them in the
// output).  When post_mask is non-zero, fully-masked rows — whose softmax
// would otherwise be NaN — are written as 0 instead.
template <typename F>
[[kernel]] void scaled_bool_masked_softmax_nd5(
    device const void *input_b, device const void *mask_b,
    constant float *scale_b, device void *output_b,
    constant uint *post_mask_b, constant const size_t shape[5],
    constant const size_t strides[5],
    constant const size_t mask_strides[5],
    constant const size_t out_strides[5],

    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint tpsg [[threads_per_simdgroup]],
    uint3 tptg [[thread_position_in_threadgroup]],
    uint3 tptgN [[threads_per_threadgroup]],

    threadgroup float *tgmem [[threadgroup(0)]]) {

    const uint tid = tptg.x;
    const uint tg_sz = tptgN.x;
    const uint sg_id = tid / tpsg;
    const uint lane = tiisg;

    const size_t row = (size_t)tgpig.x;
    const size_t h = (size_t)tgpig.y;
    const size_t z = (size_t)tgpig.z;
    const size_t z0 = z / shape[1];
    const size_t z1 = z % shape[1];

    device const F *x = (device const F *)input_b;
    device const uchar *mask = (device const uchar *)mask_b;
    device F *out = (device F *)output_b;

    const float scale = *scale_b;
    const bool post_mask = *post_mask_b != 0;

    x += row * strides[3] + h * strides[2] + z1 * strides[1] + z0 * strides[0];
    mask += row * mask_strides[3] + h * mask_strides[2] +
            z1 * mask_strides[1] + z0 * mask_strides[0];
    out += row * out_strides[3] + h * out_strides[2] + z1 * out_strides[1] +
           z0 * out_strides[0];

    threadgroup float *buf_iw = tgmem;
    threadgroup float *vals = tgmem + 32;

    const uint simd_size = tpsg;
    const uint num_sg = (tg_sz + simd_size - 1u) / simd_size;
    const size_t cols = shape[4];

    // 1) Substitute -inf at masked positions, then take row max
    float max_val = -INFINITY;
    for (size_t col = (size_t)tid; col < cols; col += (size_t)tg_sz) {
        const bool m = mask[col * mask_strides[4]] != 0;
        const float xv = (float)x[col * strides[4]] * scale;
        const float v = m ? xv : -INFINITY;
        vals[col] = v;
        max_val = metal::max(max_val, v);
    }

    float sg_max = simd_max(max_val);
    if (lane == 0) {
        buf_iw[sg_id] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float x0 = (lane < num_sg) ? buf_iw[lane] : -INFINITY;
        float block_max = simd_max(x0);
        if (lane == 0)
            buf_iw[0] = block_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_val = buf_iw[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) exp(vals - max) and row sum
    float sum = 0.0f;
    for (size_t col = (size_t)tid; col < cols; col += (size_t)tg_sz) {
        float e = fast::exp(vals[col] - max_val);
        vals[col] = e;
        sum += e;
    }

    float sg_sum = simd_sum(sum);
    if (lane == 0) {
        buf_iw[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float x0 = (lane < num_sg) ? buf_iw[lane] : 0.0f;
        float block_sum = simd_sum(x0);
        if (lane == 0)
            buf_iw[0] = block_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = buf_iw[0];

    // Row-uniform: sum <= 0 (or NaN) iff every position was masked.  With
    // post_mask we write 0 in that case to scrub the NaN; otherwise we let
    // 1/sum propagate.
    const bool zero_row = post_mask && !(sum > 0.0f);
    const float inv_sum = 1.0f / sum;

    for (size_t col = (size_t)tid; col < cols; col += (size_t)tg_sz) {
        float y = zero_row ? 0.0f : vals[col] * inv_sum;
        out[col * out_strides[4]] = (F)y;
    }
}

typedef decltype(scaled_bool_masked_softmax_nd5<float>)
    scaled_bool_masked_softmax_nd5_t;

template [[host_name("nn_ops::scaled_bool_masked_softmax_nd5_"
                     "f32")]] [[kernel]] scaled_bool_masked_softmax_nd5_t
    scaled_bool_masked_softmax_nd5<float>;
template [[host_name("nn_ops::scaled_bool_masked_softmax_nd5_"
                     "f16")]] [[kernel]] scaled_bool_masked_softmax_nd5_t
    scaled_bool_masked_softmax_nd5<half>;
#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::scaled_bool_masked_softmax_nd5_bf16")]] [[kernel]]
    scaled_bool_masked_softmax_nd5_t scaled_bool_masked_softmax_nd5<bfloat>;
#endif

constant float GELU_COEF_A = 0.044715f;
constant float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;

template <typename F>
[[kernel]] void gelu_approx(device const void *input_b, device void *output_b,
                            uint tpig [[thread_position_in_grid]]) {

    device const F *input = (device const F *)input_b;
    device F *output = (device F *)output_b;

    float x = static_cast<float>(input[tpig]);
    float output_f32 =
        0.5 * x *
        (1.0 +
         precise::tanh(SQRT_2_OVER_PI * (x + GELU_COEF_A * metal::powr(x, 3))));
    output[tpig] = static_cast<F>(output_f32);
}

typedef decltype(gelu_approx<float>) gelu_approx_t;

template [[host_name(
    "nn_ops::gelu_approx_f32")]] [[kernel]] gelu_approx_t gelu_approx<float>;
template [[host_name(
    "nn_ops::gelu_approx_f16")]] [[kernel]] gelu_approx_t gelu_approx<half>;

template <typename F>
[[kernel]] void gelu_approx_fast(device const void *input_b,
                                 device void *output_b,
                                 uint tpig [[thread_position_in_grid]]) {

    device const F *input = (device const F *)input_b;
    device F *output = (device F *)output_b;

    float x = static_cast<float>(input[tpig]);
    float output_f32 =
        0.5 * x *
        (1.0 +
         precise::tanh(SQRT_2_OVER_PI * (x + GELU_COEF_A * metal::powr(x, 2))));
    output[tpig] = static_cast<F>(output_f32);
}

typedef decltype(gelu_approx_fast<float>) gelu_approx_fast_t;

template
    [[host_name("nn_ops::gelu_approx_fast_f32")]] [[kernel]] gelu_approx_fast_t
        gelu_approx_fast<float>;
template
    [[host_name("nn_ops::gelu_approx_fast_f16")]] [[kernel]] gelu_approx_fast_t
        gelu_approx_fast<half>;
#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::gelu_approx_bf16")]] [[kernel]] gelu_approx_t
    gelu_approx<bfloat>;
template [[host_name("nn_ops::gelu_approx_fast_bf16")]] [[kernel]] gelu_approx_fast_t
    gelu_approx_fast<bfloat>;
#endif

// Acc is the arithmetic type: T itself, or float for bf16.
template <typename T, typename Acc = T>
[[kernel]] void apply_rope_nd2(device const void *input_b [[buffer(0)]],
                               device const void *cos_b [[buffer(1)]],
                               device const void *sin_b [[buffer(2)]],
                               device void *output_b [[buffer(3)]],
                               constant const size_t *shape [[buffer(4)]],
                               constant const size_t *strides [[buffer(5)]],
                               constant const size_t *cos_sin_strides
                               [[buffer(6)]],
                               constant const size_t *out_strides [[buffer(7)]],
                               uint2 tpig [[thread_position_in_grid]]) {
    device const T *input = (device const T *)input_b;
    device const T *cos = (device const T *)cos_b;
    device const T *sin = (device const T *)sin_b;

    device T *output = (device T *)output_b;

    uint2 rotated_tpig = tpig;
    rotated_tpig.x += shape[1] / 2;

    auto idx = indices_to_idx_2(tpig, strides);
    auto rot_idx = indices_to_idx_2(rotated_tpig, strides);
    auto out_idx = indices_to_idx_2(tpig, out_strides);
    auto out_rot_idx = indices_to_idx_2(rotated_tpig, out_strides);

    auto cos_sin_idx = indices_to_idx_2(tpig, cos_sin_strides);
    auto rot_cos_sin_idx = indices_to_idx_2(rotated_tpig, cos_sin_strides);

    Acc x = Acc(input[idx]);
    Acc x_rot = Acc(input[rot_idx]);
    output[out_idx] = T(x * Acc(cos[cos_sin_idx]) - x_rot * Acc(sin[cos_sin_idx]));
    output[out_rot_idx] = T(x_rot * Acc(cos[rot_cos_sin_idx]) + x * Acc(sin[rot_cos_sin_idx]));
}

// Acc is the arithmetic type: T itself, or float for bf16.
template <typename T, typename Acc = T>
[[kernel]] void apply_rope_nd3(device const void *input_b [[buffer(0)]],
                               device const void *cos_b [[buffer(1)]],
                               device const void *sin_b [[buffer(2)]],
                               device void *output_b [[buffer(3)]],
                               constant const size_t *shape [[buffer(4)]],
                               constant const size_t *strides [[buffer(5)]],
                               constant const size_t *cos_sin_strides
                               [[buffer(6)]],
                               constant const size_t *out_strides [[buffer(7)]],
                               uint3 tpig [[thread_position_in_grid]]) {
    device const T *input = (device const T *)input_b;
    device const T *cos = (device const T *)cos_b;
    device const T *sin = (device const T *)sin_b;

    device T *output = (device T *)output_b;

    uint3 rotated_tpig = tpig;
    rotated_tpig.x += shape[2] / 2;

    auto idx = indices_to_idx_3(tpig, strides);
    auto rot_idx = indices_to_idx_3(rotated_tpig, strides);
    auto out_idx = indices_to_idx_3(tpig, out_strides);
    auto out_rot_idx = indices_to_idx_3(rotated_tpig, out_strides);

    auto cos_sin_idx = indices_to_idx_3(tpig, cos_sin_strides);
    auto rot_cos_sin_idx = indices_to_idx_3(rotated_tpig, cos_sin_strides);

    Acc x = Acc(input[idx]);
    Acc x_rot = Acc(input[rot_idx]);
    output[out_idx] = T(x * Acc(cos[cos_sin_idx]) - x_rot * Acc(sin[cos_sin_idx]));
    output[out_rot_idx] = T(x_rot * Acc(cos[rot_cos_sin_idx]) + x * Acc(sin[rot_cos_sin_idx]));
}

// Acc is the arithmetic type: T itself, or float for bf16.
template <typename T, typename Acc = T>
[[kernel]] void apply_rope_nd4(device const void *input_b [[buffer(0)]],
                               device const void *cos_b [[buffer(1)]],
                               device const void *sin_b [[buffer(2)]],
                               device void *output_b [[buffer(3)]],
                               constant const size_t *shape [[buffer(4)]],
                               constant const size_t *strides [[buffer(5)]],
                               constant const size_t *cos_sin_strides
                               [[buffer(6)]],
                               constant const size_t *out_strides [[buffer(7)]],
                               uint3 tpig [[thread_position_in_grid]]) {
    device const T *input = (device const T *)input_b;
    device const T *cos = (device const T *)cos_b;
    device const T *sin = (device const T *)sin_b;

    device T *output = (device T *)output_b;

    uint3 rotated_tpig = tpig;
    rotated_tpig.x += shape[3] / 2;

    auto idx = indices_to_idx_4(tpig, shape, strides);
    auto rot_idx = indices_to_idx_4(rotated_tpig, shape, strides);
    auto out_idx = indices_to_idx_4(tpig, shape, out_strides);
    auto out_rot_idx = indices_to_idx_4(rotated_tpig, shape, out_strides);

    auto cos_sin_idx = indices_to_idx_4(tpig, shape, cos_sin_strides);
    auto rot_cos_sin_idx =
        indices_to_idx_4(rotated_tpig, shape, cos_sin_strides);

    Acc x = Acc(input[idx]);
    Acc x_rot = Acc(input[rot_idx]);
    output[out_idx] = T(x * Acc(cos[cos_sin_idx]) - x_rot * Acc(sin[cos_sin_idx]));
    output[out_rot_idx] = T(x_rot * Acc(cos[rot_cos_sin_idx]) + x * Acc(sin[rot_cos_sin_idx]));
}

typedef decltype(apply_rope_nd2<float>) apply_rope_nd2_t;
typedef decltype(apply_rope_nd3<float>) apply_rope_nd3_t;
typedef decltype(apply_rope_nd4<float>) apply_rope_nd4_t;

template [[host_name("nn_ops::apply_rope_nd2_f32")]] [[kernel]] apply_rope_nd2_t
    apply_rope_nd2<float>;
template [[host_name("nn_ops::apply_rope_nd3_f32")]] [[kernel]] apply_rope_nd3_t
    apply_rope_nd3<float>;
template [[host_name("nn_ops::apply_rope_nd4_f32")]] [[kernel]] apply_rope_nd4_t
    apply_rope_nd4<float>;

template [[host_name("nn_ops::apply_rope_nd2_f16")]] [[kernel]] apply_rope_nd2_t
    apply_rope_nd2<half>;
template [[host_name("nn_ops::apply_rope_nd3_f16")]] [[kernel]] apply_rope_nd3_t
    apply_rope_nd3<half>;
template [[host_name("nn_ops::apply_rope_nd4_f16")]] [[kernel]] apply_rope_nd4_t
    apply_rope_nd4<half>;
#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::apply_rope_nd2_bf16")]] [[kernel]] apply_rope_nd2_t
    apply_rope_nd2<bfloat, float>;
template [[host_name("nn_ops::apply_rope_nd3_bf16")]] [[kernel]] apply_rope_nd3_t
    apply_rope_nd3<bfloat, float>;
template [[host_name("nn_ops::apply_rope_nd4_bf16")]] [[kernel]] apply_rope_nd4_t
    apply_rope_nd4<bfloat, float>;
#endif

// Group norm over an (outer, pre, channels, post) view, in three passes.
// Stats writes `entries` (count, mean, m2) Welford triples per group: channel
// first, a threadgroup per group chunk of the flattened (p, c, q) range;
// channel last, a thread per channel over a chunk of `pre`, so a simdgroup
// reads contiguous channels. Finalize merges a group's triples with Chan's
// formula and stores (mean, inv_std) over its first triple. Apply is
// element-wise.
struct Moments {
    float n;
    float mean;
    float m2;
};

METAL_FUNC Moments merge_moments(Moments a, Moments b) {
    float n = a.n + b.n;
    if (n == 0.0f) {
        return a;
    }
    float d = b.mean - a.mean;
    float f = b.n / n;
    return Moments{n, a.mean + d * f, a.m2 + b.m2 + d * d * a.n * f};
}

METAL_FUNC Moments simd_merge_moments(Moments m) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        Moments o = Moments{simd_shuffle_xor(m.n, offset), simd_shuffle_xor(m.mean, offset),
                            simd_shuffle_xor(m.m2, offset)};
        m = merge_moments(m, o);
    }
    return m;
}

// Valid in thread 0 only.
METAL_FUNC Moments threadgroup_merge_moments(Moments m, threadgroup Moments *shmem,
                                             ushort sgitg, ushort tiisg, uint ntg) {
    m = simd_merge_moments(m);
    if (tiisg == 0) {
        shmem[sgitg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        m = tiisg < (ntg + 31) / 32 ? shmem[tiisg] : Moments{0.0f, 0.0f, 0.0f};
        m = simd_merge_moments(m);
    }
    return m;
}

METAL_FUNC Moments shifted_moments(float n, float shift, float s1, float s2) {
    return Moments{n, n > 0.0f ? shift + s1 / n : 0.0f, n > 0.0f ? s2 - s1 * s1 / n : 0.0f};
}

METAL_FUNC void store_moments(device float *out, Moments m) {
    out[0] = m.n;
    out[1] = m.mean;
    out[2] = m.m2;
}

// dims: pre, channels, post, groups, splits
template <typename T>
[[kernel]] void group_norm_stats(device const void *x_b, device float *partials,
                                 constant const int dims[5],
                                 threadgroup Moments *shmem [[threadgroup(0)]],
                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                 uint2 tpitg2 [[thread_position_in_threadgroup]],
                                 ushort sgitg [[simdgroup_index_in_threadgroup]],
                                 ushort tiisg [[thread_index_in_simdgroup]],
                                 uint2 ntg2 [[threads_per_threadgroup]]) {
    device const T *x = (device const T *)x_b;
    int tpitg = tpitg2.x;
    int ntg = ntg2.x;
    int pre = dims[0], channels = dims[1], post = dims[2], groups = dims[3], splits = dims[4];
    int o = tgpig.x / groups;
    int g = tgpig.x % groups;
    int cg = channels / groups;
    int len = pre * cg * post;
    int chunk = (len + splits - 1) / splits;
    int start = tgpig.y * chunk;
    int end = min(len, start + chunk);

    float shift = 0.0f, s1 = 0.0f, s2 = 0.0f, n = 0.0f;
    for (int j = start + tpitg; j < end; j += ntg) {
        int q = j % post;
        int t = j / post;
        float v = float(x[((o * pre + t / cg) * channels + g * cg + t % cg) * post + q]);
        if (n == 0.0f) {
            shift = v;
        }
        s1 += v - shift;
        s2 += (v - shift) * (v - shift);
        n += 1.0f;
    }
    Moments m = threadgroup_merge_moments(shifted_moments(n, shift, s1, s2), shmem, sgitg,
                                          tiisg, ntg);
    if (tpitg == 0) {
        store_moments(partials + (tgpig.x * splits + tgpig.y) * 3, m);
    }
}

// dims: pre, channels, splits
template <typename T>
[[kernel]] void group_norm_stats_channel_last(device const void *x_b, device float *partials,
                                              constant const int dims[3],
                                              uint2 tgpig [[threadgroup_position_in_grid]],
                                              uint2 tpitg [[thread_position_in_threadgroup]],
                                              uint2 ntg [[threads_per_threadgroup]]) {
    device const T *x = (device const T *)x_b;
    int pre = dims[0], channels = dims[1], splits = dims[2];
    int channel_blocks = (channels + ntg.x - 1) / ntg.x;
    int o = tgpig.x / channel_blocks;
    int c = (tgpig.x % channel_blocks) * ntg.x + tpitg.x;
    if (c >= channels) {
        return;
    }
    int chunk = (pre + splits - 1) / splits;
    int start = tgpig.y * chunk;
    int end = min(pre, start + chunk);

    float shift = 0.0f, s1 = 0.0f, s2 = 0.0f, n = 0.0f;
    for (int p = start; p < end; p++) {
        float v = float(x[(o * pre + p) * channels + c]);
        if (n == 0.0f) {
            shift = v;
        }
        s1 += v - shift;
        s2 += (v - shift) * (v - shift);
        n += 1.0f;
    }
    store_moments(partials + ((o * channels + c) * splits + tgpig.y) * 3,
                  shifted_moments(n, shift, s1, s2));
}

[[kernel]] void group_norm_finalize(device float *partials, constant const int &entries,
                                    constant const float &eps,
                                    threadgroup Moments *shmem [[threadgroup(0)]],
                                    uint tgpig [[threadgroup_position_in_grid]],
                                    uint tpitg [[thread_position_in_threadgroup]],
                                    ushort sgitg [[simdgroup_index_in_threadgroup]],
                                    ushort tiisg [[thread_index_in_simdgroup]],
                                    uint ntg [[threads_per_threadgroup]]) {
    device float *group = partials + tgpig * entries * 3;
    Moments m = Moments{0.0f, 0.0f, 0.0f};
    for (int e = tpitg; e < entries; e += ntg) {
        m = merge_moments(m, Moments{group[3 * e], group[3 * e + 1], group[3 * e + 2]});
    }
    m = threadgroup_merge_moments(m, shmem, sgitg, tiisg, ntg);
    if (tpitg == 0) {
        group[0] = m.mean;
        group[1] = rsqrt(m.m2 / m.n + eps);
    }
}

// dims: len, pre, channels, post, groups, entries
template <typename T>
[[kernel]] void group_norm_apply(device const void *x_b, device const float *partials,
                                 device void *y_b, constant const int dims[6],
                                 uint tpig [[thread_position_in_grid]]) {
    device const T *x = (device const T *)x_b;
    device T *y = (device T *)y_b;
    int len = dims[0], pre = dims[1], channels = dims[2], post = dims[3], groups = dims[4],
        entries = dims[5];
    int idx = tpig;
    if (idx >= len) {
        return;
    }
    int c = (idx / post) % channels;
    int o = idx / (pre * channels * post);
    device const float *stats = partials + (o * groups + c / (channels / groups)) * entries * 3;
    y[idx] = T((float(x[idx]) - stats[0]) * stats[1]);
}

typedef decltype(group_norm_stats<float>) group_norm_stats_t;
typedef decltype(group_norm_stats_channel_last<float>) group_norm_stats_channel_last_t;
typedef decltype(group_norm_apply<float>) group_norm_apply_t;

template [[host_name("nn_ops::group_norm_stats_f32")]] [[kernel]]
    group_norm_stats_t group_norm_stats<float>;
template [[host_name("nn_ops::group_norm_stats_f16")]] [[kernel]]
    group_norm_stats_t group_norm_stats<half>;
template [[host_name("nn_ops::group_norm_stats_channel_last_f32")]] [[kernel]]
    group_norm_stats_channel_last_t group_norm_stats_channel_last<float>;
template [[host_name("nn_ops::group_norm_stats_channel_last_f16")]] [[kernel]]
    group_norm_stats_channel_last_t group_norm_stats_channel_last<half>;
template [[host_name("nn_ops::group_norm_apply_f32")]] [[kernel]]
    group_norm_apply_t group_norm_apply<float>;
template [[host_name("nn_ops::group_norm_apply_f16")]] [[kernel]]
    group_norm_apply_t group_norm_apply<half>;
#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::group_norm_stats_bf16")]] [[kernel]]
    group_norm_stats_t group_norm_stats<bfloat>;
template [[host_name("nn_ops::group_norm_stats_channel_last_bf16")]] [[kernel]]
    group_norm_stats_channel_last_t group_norm_stats_channel_last<bfloat>;
template [[host_name("nn_ops::group_norm_apply_bf16")]] [[kernel]]
    group_norm_apply_t group_norm_apply<bfloat>;
#endif

static inline float layer_norm_threadgroup_sum(float v, threadgroup float *shared, uint nsg,
                                               uint sgitg, uint tiisg) {
    v = simd_sum(v);
    if (tiisg == 0) {
        shared[sgitg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = simd_sum(tiisg < nsg ? shared[tiisg] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

// Layer norm over the middle axis of a contiguous (outer, dim, inner) view, one threadgroup
// per normalized row. dims: outer, dim, inner, affine (scale and bias read when non-zero).
template <typename T>
[[kernel]] void layer_norm(device const void *x_b, device const float *scale,
                           device const float *bias, device void *y_b,
                           constant const int dims[4], constant const float &eps,
                           threadgroup float *shared [[threadgroup(0)]],
                           uint tgpig [[threadgroup_position_in_grid]],
                           uint tpitg [[thread_position_in_threadgroup]],
                           uint ntg [[threads_per_threadgroup]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint tiisg [[thread_index_in_simdgroup]]) {
    device const T *x = (device const T *)x_b;
    device T *y = (device T *)y_b;
    int dim = dims[1], inner = dims[2];
    bool affine = dims[3] != 0;
    uint nsg = (ntg + 31) / 32;
    int base = (int(tgpig) / inner) * dim * inner + int(tgpig) % inner;
    float sum = 0.0f;
    for (int i = tpitg; i < dim; i += ntg) {
        sum += float(x[base + i * inner]);
    }
    float mean = layer_norm_threadgroup_sum(sum, shared, nsg, sgitg, tiisg) / dim;
    float sq = 0.0f;
    for (int i = tpitg; i < dim; i += ntg) {
        float d = float(x[base + i * inner]) - mean;
        sq += d * d;
    }
    float inv = rsqrt(layer_norm_threadgroup_sum(sq, shared, nsg, sgitg, tiisg) / dim + eps);
    for (int i = tpitg; i < dim; i += ntg) {
        int idx = base + i * inner;
        float v = (float(x[idx]) - mean) * inv;
        if (affine) {
            v = v * scale[i] + bias[i];
        }
        y[idx] = T(v);
    }
}

typedef decltype(layer_norm<float>) layer_norm_t;

template [[host_name("nn_ops::layer_norm_f32")]] [[kernel]] layer_norm_t layer_norm<float>;
template [[host_name("nn_ops::layer_norm_f16")]] [[kernel]] layer_norm_t layer_norm<half>;
#if __METAL_VERSION__ >= 310
template [[host_name("nn_ops::layer_norm_bf16")]] [[kernel]] layer_norm_t layer_norm<bfloat>;
#endif

// Mamba-2 recurrence: one simdgroup per state row (batch, head, p), the row's
// N values spread over the lanes and kept in registers across the S steps.
// params: [batch, steps, heads, head_dim, groups, d_state]
#define MAMBA2_MAX_PER_LANE 8

template <typename T, typename D, typename St>
[[kernel]] void mamba2_recurrent(
    device const T *x [[buffer(0)]], device const T *b [[buffer(1)]],
    device const T *c [[buffer(2)]], device const D *log_decay [[buffer(3)]],
    device const St *initial_state [[buffer(4)]], device T *output [[buffer(5)]],
    device St *final_state [[buffer(6)]],
    constant const int32_t *params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int32_t batch = params[0], steps = params[1], heads = params[2];
    const int32_t head_dim = params[3], groups = params[4], d_state = params[5];
    const int32_t row = int32_t(group * simds + simd);
    if (row >= batch * heads * head_dim)
        return;
    const int32_t p = row % head_dim;
    const int32_t h = (row / head_dim) % heads;
    const int32_t bi = row / (head_dim * heads);
    const int32_t g = h / (heads / groups);
    const long state_base = long(row) * d_state;

    float s[MAMBA2_MAX_PER_LANE];
    for (int k = 0; k < MAMBA2_MAX_PER_LANE; k++) {
        const int32_t n = int32_t(lane) + k * 32;
        s[k] = n < d_state ? float(initial_state[state_base + n]) : 0.0f;
    }
    for (int32_t t = 0; t < steps; t++) {
        const long step = long(bi) * steps + t;
        const long xi = (step * heads + h) * head_dim + p;
        const long bc = (step * groups + g) * d_state;
        const float decay = exp(float(log_decay[step * heads + h]));
        const float xv = float(x[xi]);
        float acc = 0.0f;
        for (int k = 0; k < MAMBA2_MAX_PER_LANE; k++) {
            const int32_t n = int32_t(lane) + k * 32;
            if (n < d_state) {
                s[k] = s[k] * decay + xv * float(b[bc + n]);
                acc += s[k] * float(c[bc + n]);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0)
            output[xi] = T(acc);
    }
    for (int k = 0; k < MAMBA2_MAX_PER_LANE; k++) {
        const int32_t n = int32_t(lane) + k * 32;
        if (n < d_state)
            final_state[state_base + n] = St(s[k]);
    }
}

#define INSTANTIATE_MAMBA2(tn, T, dn, D, sn, St)                               \
    template [[host_name("nn_ops::mamba2_recurrent_" #tn "_" #dn "_" #sn)]]    \
    [[kernel]] decltype(mamba2_recurrent<T, D, St>) mamba2_recurrent<T, D, St>;

#define INSTANTIATE_MAMBA2_STATES(tn, T, dn, D)                                \
    INSTANTIATE_MAMBA2(tn, T, dn, D, f32, float)                               \
    INSTANTIATE_MAMBA2(tn, T, dn, D, f16, half)

INSTANTIATE_MAMBA2_STATES(f32, float, f32, float)
INSTANTIATE_MAMBA2_STATES(f32, float, f16, half)
INSTANTIATE_MAMBA2_STATES(f16, half, f32, float)
INSTANTIATE_MAMBA2_STATES(f16, half, f16, half)
#if __METAL_VERSION__ >= 310
INSTANTIATE_MAMBA2(f32, float, f32, float, bf16, bfloat)
INSTANTIATE_MAMBA2(f32, float, bf16, bfloat, f32, float)
INSTANTIATE_MAMBA2(f32, float, bf16, bfloat, bf16, bfloat)
INSTANTIATE_MAMBA2(bf16, bfloat, f32, float, f32, float)
INSTANTIATE_MAMBA2(bf16, bfloat, f32, float, bf16, bfloat)
INSTANTIATE_MAMBA2(bf16, bfloat, bf16, bfloat, f32, float)
INSTANTIATE_MAMBA2(bf16, bfloat, bf16, bfloat, bf16, bfloat)
#endif
