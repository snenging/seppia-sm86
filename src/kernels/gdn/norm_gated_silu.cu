#include "kernels/gdn/gdn.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/gdn/gdn_device.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_silu_small_warps = 1;
constexpr int k_silu_large_warps = 8;
constexpr int k_silu_small_max_rows = 512;

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
rms_norm_gated_silu_128_kernel(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ z,
                               const float* __restrict__ weight, int rows, float eps,
                               __nv_bfloat16* __restrict__ out) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * kWarps + wid;
    if (row >= rows) return;

    const std::size_t base = static_cast<std::size_t>(row) * 128;
    const __nv_bfloat16* const xr = x + base;
    const __nv_bfloat16* const zr = z + base;
    __nv_bfloat16* const orow = out + base;

    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(xr[lane + i * 32]);
        ss = fmaf(v[i], v[i], ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        const float zv = __bfloat162float(zr[d]);
        const float sig = 1.0f / (1.0f + __expf(-zv));
        orow[d] = __float2bfloat16_rn(v[i] * inv * weight[d] * (zv * sig));
    }
}

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
rms_norm_gated_silu_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const float* __restrict__ weight, int rows, int head_dim,
                                   float eps, __nv_bfloat16* __restrict__ out) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * kWarps + wid;
    if (row >= rows) return;

    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(head_dim);
    const __nv_bfloat16* const xr = x + base;
    const __nv_bfloat16* const zr = z + base;
    __nv_bfloat16* const orow = out + base;

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = __bfloat162float(xr[d]);
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        const float zv = __bfloat162float(zr[d]);
        const float sig = 1.0f / (1.0f + __expf(-zv));
        orow[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv * weight[d] * (zv * sig));
    }
}

__global__ void __launch_bounds__(32)
rms_norm_gated_silu_128_q8_kernel(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ z,
                                  const float* __restrict__ weight, int rows, float eps,
                                  __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs,
                                  float2* __restrict__ q8_ds) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows) return;
    const std::size_t col = static_cast<std::size_t>(lane) * 4;
    const std::size_t base = static_cast<std::size_t>(row) * 128 + col;
    const float4 xv = load_bf16x4(x + base);
    const float ss = warp_reduce_sum(dot4(xv, xv));
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const float4 zv = load_bf16x4(z + base);
    const float4 wv = *reinterpret_cast<const float4*>(weight + col);
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    const float4 yv = make_float4(xv.x * inv * wv.x * silu(zv.x),
                                  xv.y * inv * wv.y * silu(zv.y),
                                  xv.z * inv * wv.z * silu(zv.z),
                                  xv.w * inv * wv.w * silu(zv.w));
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(yv.x, yv.y);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(yv.z, yv.w);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(out + base) = make_uint2(u0, u1);
    const float f0 = __low2float(p0);
    const float f1 = __high2float(p0);
    const float f2 = __low2float(p1);
    const float f3 = __high2float(p1);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    const bool valid = (amax > 1e-30f) && isfinite(amax);
    const float d = valid ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = valid ? (127.0f / amax) : 0.0f;
    const int32_t q0 = max(-127, min(127, __float2int_rn(f0 * inv_d)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(f1 * inv_d)));
    const int32_t q2 = max(-127, min(127, __float2int_rn(f2 * inv_d)));
    const int32_t q3 = max(-127, min(127, __float2int_rn(f3 * inv_d)));
    const int32_t packed = static_cast<int32_t>(
        (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
        ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
        ((static_cast<uint32_t>(q3) & 0xFFu) << 24));
    const std::size_t blk = static_cast<std::size_t>(row) * 4 + static_cast<std::size_t>(lane >> 3);
    const int sub8 = lane & 7;
    q8_qs[blk * 8 + sub8] = packed;
    int32_t qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
    if (sub8 == 0) q8_ds[blk] = make_float2(d, d * static_cast<float>(qsum));
}

}  // namespace

void rms_norm_gated_silu_q8(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            int32_t* q8_qs, float* q8_ds, cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && head_dim > 0, "gdn::rms_norm_gated_silu_q8: invalid rows/head_dim");
    if (rows == 0) return;
    SEPPIA_CHECK(x && z && weight && out && q8_qs && q8_ds,
                 "gdn::rms_norm_gated_silu_q8: null pointer");
    SEPPIA_CHECK(head_dim == 128, "gdn::rms_norm_gated_silu_q8: head_dim must be 128");
    rms_norm_gated_silu_128_q8_kernel<<<static_cast<unsigned>(rows), 32, 0, stream>>>(
        x, z, weight, rows, eps, out, q8_qs, reinterpret_cast<float2*>(q8_ds));
    CUDA_CHECK(cudaGetLastError());
}

void rms_norm_gated_silu(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                         int rows, int head_dim, float eps, __nv_bfloat16* out,
                         cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && head_dim > 0, "gdn::rms_norm_gated_silu: invalid rows or head_dim");
    if (rows == 0) return;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_silu: null pointer");
    if (head_dim == 128 && ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u)) {
        if (rows <= k_silu_small_max_rows) {
            const int blocks = math::ceil_div(rows, k_silu_small_warps);
            rms_norm_gated_silu_128_kernel<k_silu_small_warps>
                <<<blocks, k_silu_small_warps * 32, 0, stream>>>(x, z, weight, rows, eps, out);
        } else {
            const int blocks = math::ceil_div(rows, k_silu_large_warps);
            rms_norm_gated_silu_128_kernel<k_silu_large_warps>
                <<<blocks, k_silu_large_warps * 32, 0, stream>>>(x, z, weight, rows, eps, out);
        }
    } else {
        if (rows <= k_silu_small_max_rows) {
            const int blocks = math::ceil_div(rows, k_silu_small_warps);
            rms_norm_gated_silu_generic_kernel<k_silu_small_warps>
                <<<blocks, k_silu_small_warps * 32, 0, stream>>>(x, z, weight, rows, head_dim, eps,
                                                                 out);
        } else {
            const int blocks = math::ceil_div(rows, k_silu_large_warps);
            rms_norm_gated_silu_generic_kernel<k_silu_large_warps>
                <<<blocks, k_silu_large_warps * 32, 0, stream>>>(x, z, weight, rows, head_dim, eps,
                                                                 out);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::gdn