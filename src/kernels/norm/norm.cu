#include "kernels/norm/norm.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/numerics.cuh"
#include "kernels/common/q8_quant.cuh"

#include <cstdint>
#include <limits>
#include <type_traits>

namespace seppia::kernels::norm {
namespace {

constexpr int k_warp_size = 32;
constexpr int k_block_threads = 256;

template <class T>
__device__ __forceinline__ T from_f32(float v) {
    if constexpr (std::is_same_v<T, float>) return v;
    else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(v);
    else return f32_to_f16_clamped(v);
}

template <class InT, class OutT, class WeightT, bool CenterMean>
__global__ void __launch_bounds__(k_block_threads)
row_norm_kernel(const InT* x, const WeightT* __restrict__ weight, const WeightT* __restrict__ bias,
                int rows, int cols, float eps, OutT* out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const InT* xr = x + static_cast<std::size_t>(row) * cols;
    OutT* yr = out + static_cast<std::size_t>(row) * cols;
    __shared__ float shared[k_block_threads / k_warp_size];

    float mean = 0.0f;
    if constexpr (CenterMean) {
        float sum = 0.0f;
        for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_block_threads) {
            sum += to_f32(xr[c]);
        }
        mean = block_reduce_sum_256(sum, shared) / static_cast<float>(cols);
    }

    float ss = 0.0f;
    float local_max = 0.0f;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_block_threads) {
        const float xv = to_f32(xr[c]);
        local_max = fmaxf(local_max, fabsf(xv));
        const float d = xv - mean;
        ss = fmaf(d, d, ss);
    }
    const float total_ss = block_reduce_sum_256(ss, shared);
    float inv_m = 1.0f;
    float mean_scaled = mean;
    float inv = 0.0f;
    if (isfinite(total_ss) && (!CenterMean || isfinite(mean))) {
        inv = safe_inv_rms(total_ss / static_cast<float>(cols), eps);
    } else {
        const float amax = block_reduce_max_256(local_max, shared, 0.0f);
        if (amax > 0.0f && isfinite(amax)) {
            inv_m = 1.0f / amax;
            if constexpr (CenterMean) {
                float ssum = 0.0f;
                for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_block_threads) {
                    ssum += to_f32(xr[c]) * inv_m;
                }
                mean_scaled = block_reduce_sum_256(ssum, shared) / static_cast<float>(cols);
            } else {
                mean_scaled = 0.0f;
            }
            float sss = 0.0f;
            for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_block_threads) {
                const float ds = to_f32(xr[c]) * inv_m - mean_scaled;
                sss = fmaf(ds, ds, sss);
            }
            const float total_sss = block_reduce_sum_256(sss, shared);
            inv = safe_inv_rms(total_sss / static_cast<float>(cols), (eps * inv_m) * inv_m);
        }
    }

    for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_block_threads) {
        const float w = weight ? to_f32(weight[c]) : 1.0f;
        if constexpr (CenterMean) {
            const float b = bias ? to_f32(bias[c]) : 0.0f;
            yr[c] = from_f32<OutT>(fmaf((to_f32(xr[c]) * inv_m - mean_scaled) * inv, w, b));
        } else {
            yr[c] = from_f32<OutT>((to_f32(xr[c]) * inv_m) * inv * w);
        }
    }
}

__global__ void __launch_bounds__(k_block_threads)
add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                        std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i < count) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void __launch_bounds__(k_block_threads)
add_inplace_bf16_vec2_kernel(__nv_bfloat162* __restrict__ dst,
                             const __nv_bfloat162* __restrict__ src, std::size_t pairs) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i >= pairs) return;
    const float2 a = __bfloat1622float2(dst[i]);
    const float2 b = __bfloat1622float2(src[i]);
    dst[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}

__global__ void __launch_bounds__(k_block_threads)
add_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src,
                       std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i < count) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + src[i]);
}

__global__ void __launch_bounds__(k_block_threads)
f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                   std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i < count) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void __launch_bounds__(k_block_threads)
bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                   std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i < count) dst[i] = __bfloat162float(src[i]);
}

__global__ void __launch_bounds__(k_block_threads)
add_bias_bf16_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                     int rows, int cols) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    __nv_bfloat16* yr = y + static_cast<std::size_t>(row) * cols;
    for (int c = static_cast<int>(blockIdx.y) * k_block_threads + static_cast<int>(threadIdx.x);
         c < cols; c += static_cast<int>(gridDim.y) * k_block_threads) {
        yr[c] = __float2bfloat16_rn(__bfloat162float(yr[c]) + __bfloat162float(bias[c]));
    }
}

enum class ActKind : int { gelu_tanh, gelu_exact, silu };

template <ActKind Kind>
__device__ __forceinline__ float eval_act(float x) {
    if constexpr (Kind == ActKind::gelu_tanh) {
        return gelu_tanh_f32(x);
    } else if constexpr (Kind == ActKind::gelu_exact) {
        return gelu_exact_f32(x);
    } else {
        return silu_f32(x);
    }
}

template <class T, ActKind Kind>
__global__ void __launch_bounds__(k_block_threads)
act_inplace_kernel(T* __restrict__ x, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i < count) x[i] = from_f32<T>(eval_act<Kind>(to_f32(x[i])));
}

template <class T>
__global__ void __launch_bounds__(k_block_threads)
swiglu_kernel(const T* __restrict__ x, T* __restrict__ out, int rows, int cols) {
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i >= total) return;
    const std::size_t r = i / static_cast<std::size_t>(cols);
    const std::size_t c = i % static_cast<std::size_t>(cols);
    const T* row_ptr = x + r * (static_cast<std::size_t>(cols) * 2);
    const float gate = to_f32(row_ptr[c]);
    const float up = to_f32(row_ptr[static_cast<std::size_t>(cols) + c]);
    out[i] = from_f32<T>(silu_f32(gate) * up);
}

template <class T>
__global__ void __launch_bounds__(k_block_threads)
swiglu_split_kernel(const T* gate, const T* __restrict__ up, T* out, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i >= count) return;
    out[i] = from_f32<T>(silu_f32(to_f32(gate[i])) * to_f32(up[i]));
}

template <class T>
__global__ void __launch_bounds__(k_block_threads)
squared_relu_tanh_kernel(T* __restrict__ x, std::size_t count, float clamp) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
    if (i >= count) return;
    const float v = to_f32(x[i]);
    if (v <= 0.0f) {
        x[i] = from_f32<T>(0.0f);
        return;
    }
    const float t = clamp > 0.0f ? (clamp * tanhf(v / clamp)) : v;
    const float r = t > 0.0f ? t : 0.0f;
    x[i] = from_f32<T>(isnan(v) ? v : (r * r));
}

template <bool NeedsSum>
__global__ void __launch_bounds__(128)
squared_relu_tanh_to_q8_1_kernel(__nv_bfloat16* __restrict__ x, int total_blocks, float clamp,
                                 int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int blk = static_cast<int>(blockIdx.x) * 4 + warp;
    if (blk >= total_blocks) return;

    const std::size_t off = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
    const float v = to_f32(x[off]);
    float out_v = 0.0f;
    if (!(v <= 0.0f)) {
        const float t = clamp > 0.0f ? (clamp * tanhf(v / clamp)) : v;
        const float r = t > 0.0f ? t : 0.0f;
        out_v = isnan(v) ? v : (r * r);
    }
    const __nv_bfloat16 bf = __float2bfloat16_rn(out_v);
    x[off] = bf;
    const float qv = __bfloat162float(bf);
    float d = 0.0f;
    float s = 0.0f;
    q8::quantize_f32_warp32<NeedsSum>(qv, q8_qs + static_cast<std::size_t>(blk) * 8u, d, &s, lane);
    if (lane == 0) q8_ds[blk] = make_float2(d, s);
}

template <bool CenterMean, class InT, class OutT, class WeightT>
void launch_row_norm(const InT* x, const WeightT* weight, const WeightT* bias, int rows, int cols,
                     float eps, OutT* out, cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0, "norm: negative rows or cols");
    if (rows == 0 || cols == 0) return;
    SEPPIA_CHECK(x != nullptr && out != nullptr, "norm: null x or out");
    row_norm_kernel<InT, OutT, WeightT, CenterMean><<<static_cast<unsigned>(rows), k_block_threads,
                                                      0, stream>>>(x, weight, bias, rows, cols, eps,
                                                                   out);
    CUDA_CHECK(cudaGetLastError());
}

template <class T, ActKind Kind>
void launch_act(T* x, std::size_t count, cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(x != nullptr, "norm: null activation pointer");
    act_inplace_kernel<T, Kind><<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(
        x, count);
    CUDA_CHECK(cudaGetLastError());
}

template <class T>
void launch_swiglu(const T* x, T* out, int rows, int cols, cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0, "norm::swiglu: negative rows or cols");
    if (rows == 0 || cols == 0) return;
    SEPPIA_CHECK(x != nullptr && out != nullptr, "norm::swiglu: null pointer");
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    swiglu_kernel<T><<<blocks_for(total, k_block_threads), k_block_threads, 0, stream>>>(
        x, out, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

template <class T>
void launch_swiglu_split(const T* gate, const T* up, T* out, std::size_t count,
                         cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(gate != nullptr && up != nullptr && out != nullptr,
                 "norm::swiglu_split: null pointer");
    swiglu_split_kernel<T><<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(
        gate, up, out, count);
    CUDA_CHECK(cudaGetLastError());
}



__device__ __forceinline__ float block_reduce_sum_512(float v, float* smem) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 16) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            total += __shfl_down_sync(0xffffffffu, total, off);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* p, float (&f)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 q = __bfloat1622float2(b[i]);
        f[2 * i] = q.x;
        f[2 * i + 1] = q.y;
    }
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&f)[8]) {
    const float4* q = reinterpret_cast<const float4*>(p);
    const float4 a = q[0];
    const float4 b = q[1];
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
    f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* p, const float (&f)[8]) {
    uint4 raw;
    __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        b[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    *reinterpret_cast<uint4*>(p) = raw;
}

__global__ void __launch_bounds__(k_block_threads)
add_rms_norm_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ mix,
                         const float* __restrict__ weight, int rows, int cols, float eps,
                         __nv_bfloat16* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    __nv_bfloat16* dr = dst + static_cast<std::size_t>(row) * cols;
    const __nv_bfloat16* mr = mix + static_cast<std::size_t>(row) * cols;
    __nv_bfloat16* yr = out + static_cast<std::size_t>(row) * cols;
    __shared__ float shared[k_block_threads / k_warp_size];
    float ss = 0.0f;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_block_threads) {
        const float v = __bfloat162float(dr[c]) + __bfloat162float(mr[c]);
        const __nv_bfloat16 h = __float2bfloat16_rn(v);
        dr[c] = h;
        const float hv = __bfloat162float(h);
        ss = fmaf(hv, hv, ss);
    }
    const float inv = rsqrtf(block_reduce_sum_256(ss, shared) / static_cast<float>(cols) + eps);
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += k_block_threads) {
        yr[c] = __float2bfloat16_rn(__bfloat162float(dr[c]) * inv * weight[c]);
    }
}

__global__ void __launch_bounds__(512)
add_rms_norm_bf16_f32w_vec8_kernel(__nv_bfloat16* __restrict__ dst,
                                   const __nv_bfloat16* __restrict__ mix,
                                   const float* __restrict__ weight, int cols, float eps,
                                   __nv_bfloat16* __restrict__ out) {
    __shared__ float smem[16];
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec = cols >> 3;
    float h0[8], h1[8], w0[8], w1[8];
    float ss = 0.0f;
    const bool has0 = tid < nvec;
    const bool has1 = tid + 512 < nvec;
    if (has0) {
        float a[8], b[8];
        load_bf16x8(dst + tid * 8, a);
        load_bf16x8(mix + tid * 8, b);
        load_f32x8(weight + tid * 8, w0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h0[j] = __bfloat162float(__float2bfloat16_rn(a[j] + b[j]));
            ss = fmaf(h0[j], h0[j], ss);
        }
        store_bf16x8(dst + tid * 8, h0);
    }
    if (has1) {
        float a[8], b[8];
        load_bf16x8(dst + (tid + 512) * 8, a);
        load_bf16x8(mix + (tid + 512) * 8, b);
        load_f32x8(weight + (tid + 512) * 8, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h1[j] = __bfloat162float(__float2bfloat16_rn(a[j] + b[j]));
            ss = fmaf(h1[j], h1[j], ss);
        }
        store_bf16x8(dst + (tid + 512) * 8, h1);
    }
    const float inv =
        rsqrtf(block_reduce_sum_512(ss, smem) / static_cast<float>(cols) + eps);
    if (has0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) h0[j] = h0[j] * inv * w0[j];
        store_bf16x8(out + tid * 8, h0);
    }
    if (has1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) h1[j] = h1[j] * inv * w1[j];
        store_bf16x8(out + (tid + 512) * 8, h1);
    }
}
// --- Qwen3.8 dense fork: MTP embedding+hidden dual RMSNorm concatenation (cols % 8 == 0, <= 8192).


__global__ void __launch_bounds__(512)
mtp_embed_norms_cat_kernel(const __nv_bfloat16* __restrict__ e,
                           const __nv_bfloat16* __restrict__ h,
                           const float* __restrict__ we, const float* __restrict__ wh, int cols,
                           float eps, __nv_bfloat16* __restrict__ cat) {
    __shared__ float smem[16];
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec = cols >> 3;
    float e0[8], e1[8], h0[8], h1[8], we0[8], we1[8], wh0[8], wh1[8];
    float sse = 0.0f, ssh = 0.0f;
    const bool has0 = tid < nvec;
    const bool has1 = tid + 512 < nvec;
    if (has0) {
        load_bf16x8(e + tid * 8, e0);
        load_bf16x8(h + tid * 8, h0);
        load_f32x8(we + tid * 8, we0);
        load_f32x8(wh + tid * 8, wh0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sse = fmaf(e0[j], e0[j], sse);
            ssh = fmaf(h0[j], h0[j], ssh);
        }
    }
    if (has1) {
        load_bf16x8(e + (tid + 512) * 8, e1);
        load_bf16x8(h + (tid + 512) * 8, h1);
        load_f32x8(we + (tid + 512) * 8, we1);
        load_f32x8(wh + (tid + 512) * 8, wh1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sse = fmaf(e1[j], e1[j], sse);
            ssh = fmaf(h1[j], h1[j], ssh);
        }
    }
    const float inv_e = rsqrtf(block_reduce_sum_512(sse, smem) / static_cast<float>(cols) + eps);
    const float inv_h = rsqrtf(block_reduce_sum_512(ssh, smem) / static_cast<float>(cols) + eps);
    __nv_bfloat16* ce = cat;
    __nv_bfloat16* ch = cat + cols;
    if (has0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            e0[j] = e0[j] * inv_e * we0[j];
            h0[j] = h0[j] * inv_h * wh0[j];
        }
        store_bf16x8(ce + tid * 8, e0);
        store_bf16x8(ch + tid * 8, h0);
    }
    if (has1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            e1[j] = e1[j] * inv_e * we1[j];
            h1[j] = h1[j] * inv_h * wh1[j];
        }
        store_bf16x8(ce + (tid + 512) * 8, e1);
        store_bf16x8(ch + (tid + 512) * 8, h1);
    }
}
}  // namespace

#define SEPPIA_DEFINE_RMS_NORM(ActT, WeightT)                                                   \
    void rms_norm(const ActT* x, const WeightT* weight, int rows, int cols, float eps,          \
                  ActT* out, cudaStream_t stream) {                                             \
        launch_row_norm<false>(x, weight, static_cast<const WeightT*>(nullptr), rows, cols,     \
                               eps, out, stream);                                               \
    }
SEPPIA_DEFINE_RMS_NORM(__nv_bfloat16, __nv_bfloat16)
SEPPIA_DEFINE_RMS_NORM(__half, __half)
SEPPIA_DEFINE_RMS_NORM(__nv_bfloat16, float)
SEPPIA_DEFINE_RMS_NORM(__half, float)
#undef SEPPIA_DEFINE_RMS_NORM

void rms_norm(const float* x, const float* weight, int rows, int cols, float eps, __nv_bfloat16* out,
              cudaStream_t stream) {
    launch_row_norm<false>(x, weight, static_cast<const float*>(nullptr), rows, cols, eps, out,
                           stream);
}

#define SEPPIA_DEFINE_LAYER_NORM(ActT, WeightT)                                                 \
    void layer_norm(const ActT* x, const WeightT* weight, const WeightT* bias, int rows,        \
                    int cols, float eps, ActT* out, cudaStream_t stream) {                      \
        launch_row_norm<true>(x, weight, bias, rows, cols, eps, out, stream);                   \
    }
SEPPIA_DEFINE_LAYER_NORM(__nv_bfloat16, __nv_bfloat16)
SEPPIA_DEFINE_LAYER_NORM(__nv_bfloat16, __half)
SEPPIA_DEFINE_LAYER_NORM(__nv_bfloat16, float)
SEPPIA_DEFINE_LAYER_NORM(__half, __nv_bfloat16)
SEPPIA_DEFINE_LAYER_NORM(__half, __half)
SEPPIA_DEFINE_LAYER_NORM(__half, float)
SEPPIA_DEFINE_LAYER_NORM(float, __nv_bfloat16)
SEPPIA_DEFINE_LAYER_NORM(float, __half)
SEPPIA_DEFINE_LAYER_NORM(float, float)
#undef SEPPIA_DEFINE_LAYER_NORM

void add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count,
                 cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(dst != nullptr && src != nullptr, "norm::add_inplace: null pointer");
    const bool aligned4 = (reinterpret_cast<std::uintptr_t>(dst) % 4 == 0) &&
                          (reinterpret_cast<std::uintptr_t>(src) % 4 == 0) && ((count & 1u) == 0);
    if (aligned4) {
        const std::size_t pairs = count >> 1;
        add_inplace_bf16_vec2_kernel<<<blocks_for(pairs, k_block_threads), k_block_threads, 0,
                                       stream>>>(reinterpret_cast<__nv_bfloat162*>(dst),
                                                 reinterpret_cast<const __nv_bfloat162*>(src),
                                                 pairs);
    } else {
        add_inplace_bf16_kernel<<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(
            dst, src, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void add_f32_to_bf16(__nv_bfloat16* dst, const float* src, std::size_t count, cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(dst != nullptr && src != nullptr, "norm::add_f32_to_bf16: null pointer");
    add_f32_to_bf16_kernel<<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(
        dst, src, count);
    CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr, "norm::f32_to_bf16: null pointer");
    f32_to_bf16_kernel<<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(
        src, dst, count);
    CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t count, cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr, "norm::bf16_to_f32: null pointer");
    bf16_to_f32_kernel<<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(
        src, dst, count);
    CUDA_CHECK(cudaGetLastError());
}

void add_bias(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols,
              cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0, "norm::add_bias: negative rows or cols");
    if (rows == 0 || cols == 0 || bias == nullptr) return;
    SEPPIA_CHECK(y != nullptr, "norm::add_bias: null y");
    const unsigned grid_y = blocks_for(static_cast<std::size_t>(cols), k_block_threads);
    SEPPIA_CHECK(grid_y <= 65535u, "norm::add_bias: grid.y exceeds 65535");
    const dim3 grid(static_cast<unsigned>(rows), grid_y);
    add_bias_bf16_kernel<<<grid, k_block_threads, 0, stream>>>(y, bias, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

#define SEPPIA_DEFINE_ACT(Name)                                                                 \
    void Name(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {                       \
        launch_act<__nv_bfloat16, ActKind::Name>(x, count, stream);                             \
    }                                                                                           \
    void Name(float* x, std::size_t count, cudaStream_t stream) {                               \
        launch_act<float, ActKind::Name>(x, count, stream);                                     \
    }
SEPPIA_DEFINE_ACT(gelu_tanh)
SEPPIA_DEFINE_ACT(gelu_exact)
SEPPIA_DEFINE_ACT(silu)
#undef SEPPIA_DEFINE_ACT

void squared_relu_tanh(__nv_bfloat16* x, std::size_t count, float clamp, cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(x != nullptr, "norm::squared_relu_tanh: null pointer");
    squared_relu_tanh_kernel<__nv_bfloat16>
        <<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(x, count, clamp);
    CUDA_CHECK(cudaGetLastError());
}

void squared_relu_tanh(float* x, std::size_t count, float clamp, cudaStream_t stream) {
    if (count == 0) return;
    SEPPIA_CHECK(x != nullptr, "norm::squared_relu_tanh: null pointer");
    squared_relu_tanh_kernel<float>
        <<<blocks_for(count, k_block_threads), k_block_threads, 0, stream>>>(x, count, clamp);
    CUDA_CHECK(cudaGetLastError());
}

void squared_relu_tanh_to_q8_1(__nv_bfloat16* x, int rows, int cols, float clamp, int32_t* q8_qs,
                               float* q8_ds, bool needs_sum, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(x != nullptr && q8_qs != nullptr && q8_ds != nullptr && (cols & 31) == 0,
                 "norm::squared_relu_tanh_to_q8_1: invalid arguments");
    const int total_blocks = rows * (cols >> 5);
    const unsigned grid = static_cast<unsigned>((total_blocks + 3) / 4);
    auto* const ds2 = reinterpret_cast<float2*>(q8_ds);
    if (needs_sum) {
        squared_relu_tanh_to_q8_1_kernel<true><<<grid, 128, 0, stream>>>(x, total_blocks, clamp,
                                                                         q8_qs, ds2);
    } else {
        squared_relu_tanh_to_q8_1_kernel<false><<<grid, 128, 0, stream>>>(x, total_blocks, clamp,
                                                                          q8_qs, ds2);
    }
    CUDA_CHECK(cudaGetLastError());
}

void swiglu(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols, cudaStream_t stream) {
    launch_swiglu(x, out, rows, cols, stream);
}

void swiglu(const float* x, float* out, int rows, int cols, cudaStream_t stream) {
    launch_swiglu(x, out, rows, cols, stream);
}

void swiglu_split(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                  std::size_t count, cudaStream_t stream) {
    launch_swiglu_split(gate, up, out, count, stream);
}

void swiglu_split(const float* gate, const float* up, float* out, std::size_t count,
                  cudaStream_t stream) {
    launch_swiglu_split(gate, up, out, count, stream);
}


void add_rms_norm(__nv_bfloat16* dst, const __nv_bfloat16* mix, const float* weight, int rows,
                  int cols, float eps, __nv_bfloat16* out, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(dst != nullptr && mix != nullptr && weight != nullptr && out != nullptr,
                 "norm::add_rms_norm: null pointer");
    if (rows == 1 && cols <= 8192 && (cols & 7) == 0) {
        add_rms_norm_bf16_f32w_vec8_kernel<<<1, 512, 0, stream>>>(dst, mix, weight, cols, eps,
                                                                  out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    add_rms_norm_bf16_kernel<<<static_cast<unsigned>(rows), k_block_threads, 0, stream>>>(
        dst, mix, weight, rows, cols, eps, out);
    CUDA_CHECK(cudaGetLastError());
}
void mtp_embed_norms_cat(const __nv_bfloat16* e, const __nv_bfloat16* h, const float* w_e,
                         const float* w_h, int cols, float eps, __nv_bfloat16* cat,
                         cudaStream_t stream) {
    SEPPIA_CHECK(e != nullptr && h != nullptr && w_e != nullptr && w_h != nullptr && cat != nullptr,
                 "norm::mtp_embed_norms_cat: null pointer");
    SEPPIA_CHECK(cols > 0 && cols <= 8192 && (cols & 7) == 0,
                 "norm::mtp_embed_norms_cat: unsupported cols");
    mtp_embed_norms_cat_kernel<<<1, 512, 0, stream>>>(e, h, w_e, w_h, cols, eps, cat);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace seppia::kernels::norm
