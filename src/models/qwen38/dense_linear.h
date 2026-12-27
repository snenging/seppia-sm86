#pragma once

#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

namespace seppia::models::qwen38 {

// Qwen3.8-private adapter over nn::Linear. Prefill activation sharing uses the upstream
// nn::QuantAct interface directly; this adapter only carries the dense-branch decode-time
// prepared-q8 GEMV entry points so shared nn stays identical to upstream.
struct DenseLinear {
    weights::Dense w{};
    const __nv_bfloat16* bias = nullptr;
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    int chunk_rows = 4096;

    constexpr int out_features() const noexcept { return w.rows; }
    constexpr int in_features() const noexcept { return w.cols; }
    constexpr bool has_bias() const noexcept { return bias != nullptr; }

    nn::Linear as_linear() const noexcept;

    bool can_use_preq_gemv(int rows) const noexcept;

    void forward(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> y,
                 const nn::QuantAct* prefill_act = nullptr) const;
    void add_to(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> h,
                const nn::QuantAct* prefill_act = nullptr) const;

    void forward_preq_gemv(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                           nn::Tensor<__nv_bfloat16> y, int q8_slot) const;
    void add_to_preq_gemv(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                          nn::Tensor<__nv_bfloat16> h, int q8_slot) const;
};

// Decode-time fused gate+up+SwiGLU GEMV with a prepared Q8_1 input slot. Uses upstream nn::Mlp
// fields/fallback; only Qwen3.8 uses this dense-branch entry point.
void mlp_add_to_preq(nn::Ctx& c, const nn::Mlp& mlp, nn::Tensor<const __nv_bfloat16> x,
                     nn::Tensor<__nv_bfloat16> h, int q8_slot);

}  // namespace seppia::models::qwen38