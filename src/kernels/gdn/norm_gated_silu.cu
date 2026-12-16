#include "kernels/gdn/gdn.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"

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

}  // namespace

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
