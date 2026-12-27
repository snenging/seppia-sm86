#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace seppia::models::qwen38::ops {

// Extracts Q (first head_dim of each 2*head_dim head block) from an interleaved
// [tokens, q_heads, 2*head_dim] Q+gate projection and applies per-head RMSNorm.
void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream);

}  // namespace seppia::models::qwen38::ops
