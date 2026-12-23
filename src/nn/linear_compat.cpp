// Qwen3.8 dense fork compatibility layer for nn::Linear: pre-quantized int8 activations and
// decode-time prepared-q8 GEMV entry points. Implemented as an additive shim on top of the
// v0.8.1 Linear so upstream code paths stay untouched.
#include "nn/linear.h"

#include "core/cuda_check.h"
#include "kernels/dense/dense.h"
#include "nn/nn_internal.h"

#include <stdexcept>

namespace seppia::nn {
namespace {

bool format_supports_w8a8(const weights::Dense& w) noexcept {
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q4_1:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q5_1:
        case weights::DenseFormat::q2_0:
        case weights::DenseFormat::q3_k:
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
        case weights::DenseFormat::iq3_s:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::int8:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::int4:
            return w.layout == weights::DenseLayout::row_major && w.group_elems == 128;
        default:
            return false;
    }
}

bool can_w8a8_compat(const weights::Dense& w) noexcept {
    if (w.row_map != nullptr || w.rows < 512 || (w.cols % 32) != 0) return false;
    if (w.format == weights::DenseFormat::int8) {
        return w.cols >= 512 && w.layout == weights::DenseLayout::row_major &&
               w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0;
    }
    return w.cols >= 1024 && format_supports_w8a8(w);
}

}  // namespace

bool Linear::can_share_act8(int rows) const noexcept {
    const int step = detail::effective_chunk(rows, chunk_rows);
    if (rows <= 0 || step < 128) return false;
    const gpu::Facts& facts = detail::resolve_facts(this->facts);
    return facts.cc_major >= 8 && can_w8a8_compat(w);
}

bool Linear::can_use_preq_gemv(int rows) const noexcept {
    if (rows < 1 || rows > 8 || has_bias()) return false;
    if (w.layout != weights::DenseLayout::row_major &&
        w.layout != weights::DenseLayout::s8tc_16x32) {
        return false;
    }
    if (w.format == weights::DenseFormat::exl3 || w.row_map != nullptr) return false;
    return kernels::dense::supports_gemv(w, rows) && kernels::dense::can_prepare_q8_1(w, rows);
}

void Linear::forward_preq_gemv(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
                               int q8_slot) const {
    const int in_cols = in_features();
    const int out_cols = out_features();
    if (x.cols != in_cols) throw std::invalid_argument("Linear: input cols mismatch");
    if (y.rows != x.rows || y.cols != out_cols) {
        throw std::invalid_argument("Linear::forward_preq_gemv: output shape mismatch");
    }
    if (x.rows <= 0 || in_cols <= 0 || out_cols <= 0) return;
    if (!can_use_preq_gemv(x.rows) || c.is_measuring()) {
        forward(c, x, y);
        return;
    }
    const gpu::Facts& facts = detail::resolve_facts(this->facts);
    const gpu::Paths& paths = detail::resolve_paths(this->paths);
    kernels::dense::gemv_bf16_prepared(x.data, x.rows, in_cols, w, y.data, facts, paths, c.stream,
                                       q8_slot);
}

void Linear::forward_preq(Ctx& c, Tensor<const __nv_bfloat16> x, const QuantizedAct8& act,
                          Tensor<__nv_bfloat16> y) const {
    // The shared int8 activation is not consumed by the v0.8.1 run_linear path; fall back to a
    // regular forward (which re-quantizes internally when it selects W8A8).
    (void)act;
    forward(c, x, y);
}

void Linear::add_to_preq_gemv(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h,
                              int q8_slot) const {
    const int in_cols = in_features();
    const int out_cols = out_features();
    if (x.cols != in_cols || h.rows != x.rows || h.cols != out_cols) {
        throw std::invalid_argument("Linear::add_to_preq_gemv: shape mismatch");
    }
    if (x.rows <= 0 || in_cols <= 0 || out_cols <= 0) return;
    if (!can_use_preq_gemv(x.rows) || c.is_measuring()) {
        add_to(c, x, h);
        return;
    }
    const gpu::Facts& facts = detail::resolve_facts(this->facts);
    const gpu::Paths& paths = detail::resolve_paths(this->paths);
    if (!kernels::dense::gemv_bf16_add_prepared(x.data, x.rows, in_cols, w, h.data, h.data, facts,
                                                paths, c.stream, q8_slot)) {
        add_to(c, x, h);
    }
}

SharedAct8 quantize_shared_act8(Ctx& c, Tensor<const __nv_bfloat16> x) {
    SharedAct8 out;
    if (x.rows <= 0 || x.cols <= 0) return out;
    out.x_i8 = c.alloc<int8_t>(x.rows, x.cols);
    out.scales = c.alloc<float>(x.rows, 1);
    if (!c.is_measuring()) {
        kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, x.cols, out.x_i8.data,
                                          out.scales.data, c.stream);
    }
    out.view = QuantizedAct8{out.x_i8.data, out.scales.data, x.rows, x.cols};
    return out;
}

}  // namespace seppia::nn