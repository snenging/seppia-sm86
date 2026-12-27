#include "models/qwen38/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"

#include <cuda_runtime.h>

namespace seppia::models::qwen38::ops {
namespace {

constexpr int k_extract_warps = 4;

__global__ void __launch_bounds__(k_extract_warps * 32)
q_extract_rmsnorm_kernel(const __nv_bfloat16* __restrict__ qg, const float* __restrict__ q_norm_w,
                         __nv_bfloat16* __restrict__ q_out, int rows, int q_heads, int head_dim,
                         float eps) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_extract_warps + wid;
    if (row >= rows) return;

    const int tok = row / q_heads;
    const int head = row - tok * q_heads;
    const std::size_t src_base =
        (static_cast<std::size_t>(tok) * static_cast<std::size_t>(q_heads) +
         static_cast<std::size_t>(head)) *
        static_cast<std::size_t>(2 * head_dim);
    const std::size_t dst_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(head_dim);

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = __bfloat162float(qg[src_base + static_cast<std::size_t>(d)]);
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        const float v = __bfloat162float(qg[src_base + static_cast<std::size_t>(d)]) * inv *
                        q_norm_w[d];
        q_out[dst_base + static_cast<std::size_t>(d)] = __float2bfloat16_rn(v);
    }
}

}  // namespace

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream) {
    SEPPIA_CHECK(tokens >= 0 && q_heads > 0 && head_dim > 0,
                 "qwen38::q_extract_rmsnorm: invalid shape");
    if (tokens == 0) return;
    SEPPIA_CHECK(qg && q_norm_w && q_out, "qwen38::q_extract_rmsnorm: null pointer");
    const int rows = tokens * q_heads;
    const int blocks = math::ceil_div(rows, k_extract_warps);
    q_extract_rmsnorm_kernel<<<blocks, k_extract_warps * 32, 0, stream>>>(
        qg, q_norm_w, q_out, rows, q_heads, head_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen38::ops
