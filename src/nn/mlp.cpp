#include "nn/mlp.h"

#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/qwen38/prof.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace seppia::nn {
namespace {

void run_activation_inplace(Activation act, Tensor<__nv_bfloat16> buf, cudaStream_t stream) {
    if (act == Activation::gelu_tanh) kernels::norm::gelu_tanh(buf.data, buf.numel(), stream);
    else if (act == Activation::gelu_exact) kernels::norm::gelu_exact(buf.data, buf.numel(), stream);
    else if (act == Activation::silu) kernels::norm::silu(buf.data, buf.numel(), stream);
}

void run_mlp(const Mlp& mlp, Ctx& c, detail::NormSpec norm, Tensor<const __nv_bfloat16> x,
             detail::OutKind out_kind, Tensor<__nv_bfloat16> dst_buf, int q8_in_slot = -1) {
    const int rows = x.rows;
    const int in_cols = mlp.in_features();
    const int hidden = mlp.hidden_features();
    const int out_cols = mlp.out_features();
    const bool split = mlp.is_split_gate();

    if (x.cols != in_cols) throw std::invalid_argument("Mlp: input cols mismatch");
    if (split) {
        if (mlp.act != Activation::swiglu) {
            throw std::invalid_argument("Mlp: split gate/up requires Activation::swiglu");
        }
        if (mlp.fc1.out_features() != hidden || mlp.up.out_features() != hidden ||
            mlp.up.in_features() != in_cols) {
            throw std::invalid_argument("Mlp: split gate/up shape mismatch");
        }
    } else {
        const int want_fc1_out = (mlp.act == Activation::swiglu) ? (2 * hidden) : hidden;
        if (mlp.fc1.out_features() != want_fc1_out) {
            throw std::invalid_argument("Mlp: fc1/fc2 hidden width mismatch");
        }
    }
    if (dst_buf.rows != rows || dst_buf.cols != out_cols) {
        throw std::invalid_argument(out_kind == detail::OutKind::write_y
                                        ? "Mlp::forward: output shape mismatch"
                                        : "Mlp::add_to: hidden shape mismatch");
    }
    if (rows <= 0 || in_cols <= 0 || hidden <= 0 || out_cols <= 0) return;

    const int step = detail::effective_chunk(rows, mlp.chunk_rows);

    // Decode fast path: one fused gate+up+SwiGLU gemv (reads x once, quantized once).
    if (split && mlp.act == Activation::swiglu && rows >= 1 && rows <= 8 && !norm.active() &&
        !mlp.fc1.has_bias() && !mlp.up.has_bias() &&
        kernels::dense::can_prepare_q8_1(mlp.fc1.w, rows) &&
        kernels::dense::supports_gemv_swiglu(mlp.fc1.w, mlp.up.w, rows)) {
        auto sc = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(rows, hidden);
        if (!c.is_measuring()) {
            const int slot = (q8_in_slot >= 0) ? q8_in_slot : 0;
            if (q8_in_slot < 0) {
                kernels::dense::prepare_q8_1(
                    x.data, rows, in_cols, kernels::dense::q8_1_needs_sum(mlp.fc1.w.format),
                    c.stream, slot);
            }
            models::qwen38::prof_begin(c.stream);
            (void)kernels::dense::gemv_swiglu_bf16_prepared(
                x.data, rows, in_cols, mlp.fc1.w, mlp.up.w, act_buf.data,
                detail::resolve_facts(mlp.fc1.facts), detail::resolve_paths(mlp.fc1.paths), c.stream,
                slot, -1);
            models::qwen38::prof_end(models::qwen38::kProfMlpGateUp, c.stream);
        }
        models::qwen38::prof_begin(c.stream);
        if (out_kind == detail::OutKind::write_y) {
            mlp.fc2.forward(c, act_buf, dst_buf);
        } else {
            mlp.fc2.add_to(c, act_buf, dst_buf);
        }
        models::qwen38::prof_end(models::qwen38::kProfMlpDown, c.stream);
        return;
    }

    for (int r0 = 0; r0 < rows; r0 += step) {
        auto tmp = c.scope();
        const int n = std::min(step, rows - r0);

        Tensor<const __nv_bfloat16> in = x.slice(r0, n);
        if (norm.active()) {
            auto norm_tmp = c.alloc<__nv_bfloat16>(n, in_cols);
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }

        Tensor<__nv_bfloat16> act_in{};
        if (split) {
            const gpu::Facts& facts = detail::resolve_facts(mlp.fc1.facts);
            const gpu::Paths& paths = detail::resolve_paths(mlp.fc1.paths);
            if (!mlp.fc1.has_bias() && !mlp.up.has_bias() &&
                kernels::dense::supports_mx_mma_pair(mlp.fc1.w, mlp.up.w, n, facts, paths)) {
                auto act_buf = c.alloc<__nv_bfloat16>(n, hidden);
                if (!c.is_measuring()) {
                    kernels::dense::mx_mma_gate_up_bf16(in.data, n, mlp.fc1.w, mlp.up.w,
                                                        act_buf.data, facts, paths, c.stream);
                }
                act_in = act_buf;
            } else {
                auto gate_buf = c.alloc<__nv_bfloat16>(n, hidden);
                int pair_max_m = 0;
                if (const char* env = std::getenv("QWEN38_FUSED_GATE_UP_MAX_M")) {
                    pair_max_m = std::atoi(env);
                }
                const bool use_pair =
                    !mlp.fc1.has_bias() && !mlp.up.has_bias() && n <= pair_max_m &&
                    std::getenv("QWEN38_NO_W8A8_PAIR") == nullptr &&
                    mlp.fc1.can_share_act8(n) && mlp.up.can_share_act8(n) &&
                    kernels::dense::supports_w8a8_gemm_gate_up(mlp.fc1.w, mlp.up.w, n, hidden,
                                                               facts);
                if (use_pair) {
                    auto shared = quantize_shared_act8(c, in);
                    if (!c.is_measuring()) {
                        kernels::dense::w8a8_gemm_gate_up(
                            kernels::dense::W8A8GemmGateUp{
                                .x_i8 = shared.view.x_i8,
                                .ldx = in_cols,
                                .gate = &mlp.fc1.w,
                                .up = &mlp.up.w,
                                .x_scales = shared.view.scales,
                                .y_bf16 = gate_buf.data,
                                .ldy = hidden,
                                .m = n,
                            },
                            facts, c.stream);
                    }
                } else {
                    auto up_scope = c.scope();
                    auto up_buf = c.alloc<__nv_bfloat16>(n, hidden);
                    if (mlp.fc1.can_share_act8(n) && mlp.up.can_share_act8(n)) {
                        auto shared = quantize_shared_act8(c, in);
                        mlp.fc1.forward_preq(c, in, shared.view, gate_buf);
                        mlp.up.forward_preq(c, in, shared.view, up_buf);
                    } else {
                        mlp.fc1.forward(c, in, gate_buf);
                        mlp.up.forward(c, in, up_buf);
                    }
                    if (!c.is_measuring()) {
                        kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                                    gate_buf.numel(), c.stream);
                    }
                }
                act_in = gate_buf;
            }
        } else if (mlp.act == Activation::swiglu) {
            auto act_buf = c.alloc<__nv_bfloat16>(n, hidden);
            {
                auto fc1_scope = c.scope();
                auto fc1_out = c.alloc<__nv_bfloat16>(n, mlp.fc1.out_features());
                mlp.fc1.forward(c, in, fc1_out);
                if (!c.is_measuring()) {
                    kernels::norm::swiglu(fc1_out.data, act_buf.data, n, hidden, c.stream);
                }
            }
            act_in = act_buf;
        } else {
            auto fc1_out = c.alloc<__nv_bfloat16>(n, hidden);
            mlp.fc1.forward(c, in, fc1_out);
            if (!c.is_measuring()) run_activation_inplace(mlp.act, fc1_out, c.stream);
            act_in = fc1_out;
        }

        if (out_kind == detail::OutKind::write_y) mlp.fc2.forward(c, act_in, dst_buf.slice(r0, n));
        else mlp.fc2.add_to(c, act_in, dst_buf.slice(r0, n));
    }
}

}

void Mlp::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
    run_mlp(*this, c, {}, x, detail::OutKind::write_y, y);
}

void Mlp::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                  Tensor<__nv_bfloat16> y) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Mlp::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<const __nv_bfloat16> x,
                  Tensor<__nv_bfloat16> y) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Mlp::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
    run_mlp(*this, c, {}, x, detail::OutKind::add_h, h, -1);
}

void Mlp::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h,
                 int q8_in_slot) const {
    run_mlp(*this, c, {}, x, detail::OutKind::add_h, h, q8_in_slot);
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), Tensor<const __nv_bfloat16>(h),
            detail::OutKind::add_h, h);
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<__nv_bfloat16> h) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), Tensor<const __nv_bfloat16>(h),
            detail::OutKind::add_h, h);
}

}
