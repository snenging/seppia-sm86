#include "models/qwen38/dense_linear.h"

#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"

#include <stdexcept>

namespace seppia::models::qwen38 {
namespace {

const gpu::Facts& resolve_facts(const gpu::Facts* facts) noexcept {
    static const gpu::Facts k_default{};
    return facts ? *facts : k_default;
}

const gpu::Paths& resolve_paths(const gpu::Paths* paths) noexcept {
    static const gpu::Paths k_default{};
    return paths ? *paths : k_default;
}

}  // namespace

nn::Linear DenseLinear::as_linear() const noexcept {
    nn::Linear lin{};
    lin.w = w;
    lin.bias = bias;
    lin.facts = facts;
    lin.paths = paths;
    lin.chunk_rows = chunk_rows;
    return lin;
}

bool DenseLinear::can_use_preq_gemv(int rows) const noexcept {
    if (rows < 1 || rows > 8 || has_bias()) return false;
    if (w.layout != weights::DenseLayout::row_major &&
        w.layout != weights::DenseLayout::s8tc_16x32) {
        return false;
    }
    if (w.format == weights::DenseFormat::exl3 || w.row_map != nullptr) return false;
    return kernels::dense::supports_gemv(w, rows) && kernels::dense::can_prepare_q8_1(w, rows);
}

void DenseLinear::forward(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                          nn::Tensor<__nv_bfloat16> y, const nn::QuantAct* prefill_act) const {
    as_linear().forward(c, x, y, prefill_act);
}

void DenseLinear::add_to(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                         nn::Tensor<__nv_bfloat16> h, const nn::QuantAct* prefill_act) const {
    as_linear().add_to(c, x, h, prefill_act);
}

void DenseLinear::forward_preq_gemv(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                                    nn::Tensor<__nv_bfloat16> y, int q8_slot) const {
    const int in_cols = in_features();
    const int out_cols = out_features();
    if (x.cols != in_cols) throw std::invalid_argument("DenseLinear: input cols mismatch");
    if (y.rows != x.rows || y.cols != out_cols) {
        throw std::invalid_argument("DenseLinear::forward_preq_gemv: output shape mismatch");
    }
    if (x.rows <= 0 || in_cols <= 0 || out_cols <= 0) return;
    if (!can_use_preq_gemv(x.rows) || c.is_measuring()) {
        forward(c, x, y);
        return;
    }
    const gpu::Facts& f = resolve_facts(facts);
    const gpu::Paths& p = resolve_paths(paths);
    kernels::dense::gemv_bf16_prepared(x.data, x.rows, in_cols, w, y.data, f, p, c.stream,
                                       q8_slot);
}

void DenseLinear::add_to_preq_gemv(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> h, int q8_slot) const {
    const int in_cols = in_features();
    const int out_cols = out_features();
    if (x.cols != in_cols || h.rows != x.rows || h.cols != out_cols) {
        throw std::invalid_argument("DenseLinear::add_to_preq_gemv: shape mismatch");
    }
    if (x.rows <= 0 || in_cols <= 0 || out_cols <= 0) return;
    if (!can_use_preq_gemv(x.rows) || c.is_measuring()) {
        add_to(c, x, h);
        return;
    }
    const gpu::Facts& f = resolve_facts(facts);
    const gpu::Paths& p = resolve_paths(paths);
    if (!kernels::dense::gemv_bf16_add_prepared(x.data, x.rows, in_cols, w, h.data, h.data, f, p,
                                                c.stream, q8_slot)) {
        add_to(c, x, h);
    }
}

void mlp_add_to_preq(nn::Ctx& c, const nn::Mlp& mlp, nn::Tensor<const __nv_bfloat16> x,
                     nn::Tensor<__nv_bfloat16> h, int q8_slot) {
    const int rows = x.rows;
    const int hidden = mlp.hidden_features();
    const bool split = mlp.is_split_gate();
    if (split && mlp.act == nn::Activation::swiglu && rows >= 1 && rows <= 8 &&
        !mlp.fc1.has_bias() && !mlp.up.has_bias() && !c.is_measuring() &&
        kernels::dense::can_prepare_q8_1(mlp.fc1.w, rows) &&
        kernels::dense::supports_gemv_swiglu(mlp.fc1.w, mlp.up.w, rows)) {
        auto sc = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(rows, hidden);
        const int slot = (q8_slot >= 0) ? q8_slot : 0;
        if (q8_slot < 0) {
            kernels::dense::prepare_q8_1(x.data, rows, mlp.in_features(),
                                         kernels::dense::q8_1_needs_sum(mlp.fc1.w.format), c.stream,
                                         slot);
        }
        const gpu::Facts& f = resolve_facts(mlp.fc1.facts);
        const gpu::Paths& p = resolve_paths(mlp.fc1.paths);
        // NOTE: the bool result reports whether the fused kernel also emitted a Q8_1 copy of
        // act_buf (q8_out_slot >= 0); with q8_out_slot = -1 it is false even on success.
        (void)kernels::dense::gemv_swiglu_bf16_prepared(x.data, rows, mlp.in_features(), mlp.fc1.w,
                                                       mlp.up.w, act_buf.data, f, p, c.stream,
                                                       slot, -1);
        mlp.fc2.add_to(c, act_buf, h);
        return;
    }
    if (split && mlp.act == nn::Activation::swiglu && rows > kernels::dense::k_max_decode_m &&
        rows <= mlp.chunk_rows && !mlp.fc1.has_bias() && !mlp.up.has_bias()) {
        const gpu::Facts& f = resolve_facts(mlp.fc1.facts);
        const gpu::Paths& p = resolve_paths(mlp.fc1.paths);
        const auto qk_gate = nn::preferred_quant_act_kind(mlp.fc1.w, rows, f, p);
        const auto qk_up = nn::preferred_quant_act_kind(mlp.up.w, rows, f, p);
        bool share = qk_gate == qk_up && qk_gate != nn::QuantActKind::none &&
                     qk_gate != nn::QuantActKind::nvfp4;
        if (share && qk_gate == nn::QuantActKind::int8) share = (x.cols % 32) == 0;
        if (share && qk_gate == nn::QuantActKind::q8_small) {
            share = f.cc_major >= 8 && rows <= kernels::dense::k_small_gemm_max_m &&
                    (x.cols & 255) == 0;
        }
        if (share) {
            auto tmp = c.scope();
            auto gate_buf = c.alloc<__nv_bfloat16>(rows, hidden);
            bool handled = false;
            {
                auto act_scope = c.scope();
                const auto qa = nn::prepare_quant_act(c, x, {&mlp.fc1.w, &mlp.up.w}, f, p);
                if (qa.valid()) {
                    auto up_buf = c.alloc<__nv_bfloat16>(rows, hidden);
                    mlp.fc1.forward(c, x, gate_buf, &qa);
                    mlp.up.forward(c, x, up_buf, &qa);
                    if (!c.is_measuring()) {
                        kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                                    gate_buf.numel(), c.stream);
                    }
                    handled = true;
                }
            }
            if (handled) {
                mlp.fc2.add_to(c, gate_buf, h);
                return;
            }
        }
    }
    mlp.add_to(c, x, h);
}

}  // namespace seppia::models::qwen38