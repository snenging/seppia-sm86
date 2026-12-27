#include "models/qwen38/internal.h"
#include "models/qwen38/vision_scatter.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/log.h"
#include "kernels/dense/dense.h"
#include "models/common/hybrid.h"
#include "models/qwen38/kernels.h"
#include "models/qwen38/prof.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace seppia::models::qwen38 {
namespace {

bool dense_preq_ok(const weights::Dense& w, int tokens) noexcept {
    return tokens >= 1 && tokens <= 8 && kernels::dense::supports_gemv(w, tokens) &&
           kernels::dense::can_prepare_q8_1(w, tokens);
}

bool gdn_preq_ok(const LayerWeights& lw, int tokens) noexcept {
    // qkv uses the q8_1 produced by the pre-norm kernel; z keeps its own path when it does
    // not support prepared q8 (e.g. IQ1_M), instead of disabling the shared fast path for all
    // GDN projections of the layer.
    return dense_preq_ok(lw.gdn.qkv, tokens);
}

bool attn_preq_ok(const LayerWeights& lw, int tokens) noexcept {
    return dense_preq_ok(lw.attn.q, tokens) && dense_preq_ok(lw.attn.k, tokens) &&
           dense_preq_ok(lw.attn.v, tokens);
}

bool mlp_preq_ok(const LayerWeights& lw, int tokens) noexcept {
    return tokens >= 1 && tokens <= 8 &&
           kernels::dense::can_prepare_q8_1(lw.mlp.gate, tokens) &&
           kernels::dense::supports_gemv_swiglu(lw.mlp.gate, lw.mlp.up, tokens);
}

}  // namespace

void Qwen38Engine::gdn_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_i, int tokens,
                             nn::Tensor<const __nv_bfloat16> x,
                             nn::Tensor<__nv_bfloat16> out, bool verify, int x_q8_slot) {
    const int hidden = model_.hidden;
    const int v_heads = model_.gdn_v_heads;
    const int head_dim = model_.gdn_head_dim;
    const int conv_k = model_.gdn_conv_k;
    const int k_heads = model_.gdn_k_heads;
    const kernels::gdn::Shape shape{
        .k_heads = k_heads,
        .v_heads = v_heads,
        .head_dim = head_dim,
        .conv_k = conv_k,
        .rms_eps = model_.rms_norm_eps,
        .head_map = lw.gdn.head_map,
        .persist_state_l2 = false,
        .gate_act = kernels::gdn::GateAct::silu,
    };
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();
    (void)hidden;

    auto qkv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    auto z = c.alloc<__nv_bfloat16>(tokens, val_dim);
    auto a = c.alloc<__nv_bfloat16>(tokens, v_heads);
    auto b = c.alloc<__nv_bfloat16>(tokens, v_heads);

    DenseLinear lin{};
    lin.facts = &facts_;
    lin.paths = &paths_;
    lin.w = lw.gdn.qkv;
    DenseLinear lin_z{};
    lin_z.facts = &facts_;
    lin_z.paths = &paths_;
    lin_z.w = lw.gdn.z;
    nn::Tensor<const __nv_bfloat16> xf = x;
    if (weights_->hadamard) {
        const bool preq8 = (tokens == 1);
        const bool fused_q8 = preq8 && kernels::dense::can_prepare_q8_1(lw.gdn.qkv, 1) &&
                              kernels::dense::can_prepare_q8_1(lw.gdn.z, 1);
        prof_begin(c.stream);
        auto xrot = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (!c.is_measuring()) {
            if (fused_q8) {
                kernels::dense::hadamard_transform_q8(x.data, hidden, weights_->had_signs5120,
                                                      false, nullptr, 2, c.stream);
            } else {
                kernels::dense::hadamard_transform(x.data, tokens, hidden,
                                                   weights_->had_signs5120, false, false,
                                                   xrot.data, c.stream);
            }
        }
        prof_end(kProfGdnH, c.stream);
        xf = nn::Tensor<const __nv_bfloat16>{xrot.data, tokens, hidden};
        prof_begin(c.stream);
        if (!c.is_measuring()) {
            if (preq8 && !fused_q8) {
                kernels::dense::prepare_q8_1(xrot.data, 1, hidden, false, c.stream, 2);
            }
        }
        prof_end(kProfGdnPrep, c.stream);
        prof_begin(c.stream);
        lin.w = lw.gdn.qkv;
        lin_z.w = lw.gdn.z;
        if (!c.is_measuring() && preq8 && lin.can_use_preq_gemv(1) &&
            lin_z.can_use_preq_gemv(1) &&
            kernels::dense::iq_ext_gemv_pair_eligible(lw.gdn.qkv, lw.gdn.z)) {
            const auto q8 = kernels::dense::q8_1_scratch(2);
            kernels::dense::launch_iq_ext_gemv_pair_prepared(
                lw.gdn.qkv, lw.gdn.z, q8.qs, q8.ds,
                reinterpret_cast<uint16_t*>(qkv.data), reinterpret_cast<uint16_t*>(z.data),
                c.stream);
        } else {
            if (preq8) lin.forward_preq_gemv(c, xf, qkv, 2);
            else lin.forward(c, xf, qkv);
            if (preq8) lin_z.forward_preq_gemv(c, xf, z, 2);
            else lin_z.forward(c, xf, z);
        }
        prof_end(kProfGdnQkv, c.stream);
        prof_begin(c.stream);
        if (!c.is_measuring() && (tokens == 1) &&
            kernels::dense::gemv_bf16_dual_ab(x.data, hidden, lw.gdn.a, lw.gdn.b, a.data,
                                             b.data, c.stream)) {
            // Fused single-launch dual projection.
        } else {
            lin.w = lw.gdn.a;
            if (preq8 && kernels::dense::can_prepare_q8_1(lin.w, 1)) {
                if (!c.is_measuring()) {
                    kernels::dense::prepare_q8_1(x.data, 1, hidden, false, c.stream, 2);
                }
                lin.forward_preq_gemv(c, x, a, 2);
            } else {
                lin.forward(c, x, a);
            }
            lin.w = lw.gdn.b;
            if (preq8 && kernels::dense::can_prepare_q8_1(lin.w, 1)) {
                if (!kernels::dense::can_prepare_q8_1(lw.gdn.a, 1)) {
                    if (!c.is_measuring()) {
                        kernels::dense::prepare_q8_1(x.data, 1, hidden, false, c.stream, 2);
                    }
                }
                lin.forward_preq_gemv(c, x, b, 2);
            } else {
                lin.forward(c, x, b);
            }
        }
        prof_end(kProfGdnAb, c.stream);
    } else if (x_q8_slot >= 0) {
        prof_begin(c.stream);
        lin_z.w = lw.gdn.z;
        lin.forward_preq_gemv(c, x, qkv, x_q8_slot);
        if (lin_z.can_use_preq_gemv(tokens)) lin_z.forward_preq_gemv(c, x, z, x_q8_slot);
        else lin_z.forward(c, x, z);
        prof_end(kProfGdnQkv, c.stream);
        prof_begin(c.stream);
        if (!c.is_measuring() && (tokens == 1) &&
            kernels::dense::gemv_bf16_dual_ab(x.data, hidden, lw.gdn.a, lw.gdn.b, a.data,
                                             b.data, c.stream)) {
            // Fused single-launch dual projection.
        } else {
            lin.w = lw.gdn.a;
            if (lin.can_use_preq_gemv(tokens)) lin.forward_preq_gemv(c, x, a, x_q8_slot);
            else lin.forward(c, x, a);
            lin.w = lw.gdn.b;
            if (lin.can_use_preq_gemv(tokens)) lin.forward_preq_gemv(c, x, b, x_q8_slot);
            else lin.forward(c, x, b);
        }
        prof_end(kProfGdnAb, c.stream);
    } else {
        const nn::QuantAct qa =
            nn::prepare_quant_act(c, x, {&lw.gdn.qkv, &lw.gdn.z}, facts_, paths_);
        const nn::QuantAct* prefill_act = qa.valid() ? &qa : nullptr;
        lin.forward(c, x, qkv, prefill_act);
        lin_z.forward(c, x, z, prefill_act);
        lin.w = lw.gdn.a;
        lin.forward(c, x, a);
        lin.w = lw.gdn.b;
        lin.forward(c, x, b);
    }

    if (verify && !c.is_measuring()) {
        // Stash raw projections so the accepted prefix can be replayed into the GDN state
        // after verification without touching the live state during the batched pass.
        const int gi = gdn_i;
        if (tokens <= 8) {
            const std::size_t qkv_stride = static_cast<std::size_t>(8) * qkv_dim;
            const std::size_t ba_stride = static_cast<std::size_t>(8) * v_heads;
            auto* stash_q =
                static_cast<__nv_bfloat16*>(gdn_stash_qkv_.data()) + gi * qkv_stride;
            auto* stash_a = static_cast<__nv_bfloat16*>(gdn_stash_a_.data()) + gi * ba_stride;
            auto* stash_b = static_cast<__nv_bfloat16*>(gdn_stash_b_.data()) + gi * ba_stride;
            CUDA_CHECK(cudaMemcpyAsync(stash_q, qkv.data,
                                       static_cast<std::size_t>(tokens) * qkv_dim * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(stash_a, a.data,
                                       static_cast<std::size_t>(tokens) * v_heads * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(stash_b, b.data,
                                       static_cast<std::size_t>(tokens) * v_heads * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        } else {
            SEPPIA_CHECK(wide_suffix_enabled_ && wide_gdn_stash_qkv_.data() != nullptr,
                         "qwen38: wide verify requires host GDN stash");
            const std::size_t qkv_stride =
                static_cast<std::size_t>(k_wide_verify_rows) * qkv_dim;
            const std::size_t ba_stride =
                static_cast<std::size_t>(k_wide_verify_rows) * v_heads;
            auto* stash_q =
                reinterpret_cast<__nv_bfloat16*>(wide_gdn_stash_qkv_.data()) + gi * qkv_stride;
            auto* stash_a =
                reinterpret_cast<__nv_bfloat16*>(wide_gdn_stash_a_.data()) + gi * ba_stride;
            auto* stash_b =
                reinterpret_cast<__nv_bfloat16*>(wide_gdn_stash_b_.data()) + gi * ba_stride;
            CUDA_CHECK(cudaMemcpyAsync(stash_q, qkv.data,
                                       static_cast<std::size_t>(tokens) * qkv_dim * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(stash_a, a.data,
                                       static_cast<std::size_t>(tokens) * v_heads * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(stash_b, b.data,
                                       static_cast<std::size_t>(tokens) * v_heads * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, c.stream));
        }
    }

    auto core = c.alloc<__nv_bfloat16>(tokens, val_dim);
    float* const conv_state = gdn_conv_[static_cast<std::size_t>(gdn_i)];
    float* const rec_state = gdn_rec_[static_cast<std::size_t>(gdn_i)];
    float* const conv_out_state = verify ? nullptr : conv_state;
    float* const rec_out_state = verify ? nullptr : rec_state;
    bool verify_norm_fused = false;
    bool conv_norm_fused = false;
    if (!c.is_measuring() && tokens == 1 && !verify && head_dim == 128 && conv_k == 4) {
        const int q8_slot = (weights_->hadamard || x_q8_slot < 0) ? 2 : x_q8_slot;
        const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch(q8_slot);
        prof_begin(c.stream);
        conv_norm_fused = kernels::gdn::recurrent_step_conv_norm_gated_q8(
            shape, qkv.data, lw.gdn.conv_w, conv_state, a.data, b.data, lw.gdn.a_log,
            lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_state, rec_out_state, z.data, lw.gdn.norm_w,
            core.data, q8.qs, q8.ds, reinterpret_cast<int32_t*>(gdn_head_counters_.data()),
            c.stream);
        prof_end(kProfGdnScan, c.stream);
    }
    if (!conv_norm_fused) {
        auto conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
        prof_begin(c.stream);
        if (!c.is_measuring()) {
            kernels::gdn::conv1d_silu_strided(qkv.data, qkv_dim, lw.gdn.conv_w, conv_state,
                                              conv_out_state, conv.data, tokens, qkv_dim, conv_k,
                                              c.stream, nullptr, -1, 0);
        }
        prof_end(kProfGdnConv, c.stream);

        auto g = c.alloc<float>(tokens, v_heads);
        auto beta = c.alloc<float>(tokens, v_heads);
        const bool decode_step = (tokens == 1 || (verify && tokens <= 8));
        const bool fuse_gates = decode_step && !verify;
        const bool verify_fused_norm_candidate =
            !c.is_measuring() && verify && tokens >= 1 && tokens <= 8 && head_dim == 128;
        if (!fuse_gates && !verify_fused_norm_candidate && !c.is_measuring()) {
            kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias, tokens,
                                        v_heads, g.data, beta.data, c.stream,
                                        lw.gdn.a_is_neg_exp);
        }

        const __nv_bfloat16* const q_ptr = conv.data;
        const __nv_bfloat16* const k_ptr = conv.data ? (conv.data + key_dim) : nullptr;
        const __nv_bfloat16* const v_ptr = conv.data ? (conv.data + 2 * key_dim) : nullptr;
        if (decode_step) {
            prof_begin(c.stream);
            if (!c.is_measuring()) {
                if (fuse_gates) {
                    kernels::gdn::recurrent_step_fused(
                        shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a.data, b.data,
                        lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_state, rec_out_state,
                        core.data, tokens, c.stream);
                } else if (verify_fused_norm_candidate) {
                    const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch(2);
                    verify_norm_fused = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                        shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a.data, b.data,
                        lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_state, rec_out_state,
                        z.data, val_dim, lw.gdn.norm_w, core.data, q8.qs, q8.ds,
                        reinterpret_cast<int32_t*>(gdn_head_counters_.data()), tokens, c.stream);
                    if (!verify_norm_fused) {
                        kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias,
                                                    tokens, v_heads, g.data, beta.data, c.stream,
                                                    lw.gdn.a_is_neg_exp);
                        kernels::gdn::recurrent_step(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim,
                                                     qkv_dim, g.data, beta.data, rec_state,
                                                     rec_out_state, core.data, tokens, c.stream,
                                                     nullptr, -1, 0);
                    }
                } else {
                    kernels::gdn::recurrent_step(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim,
                                                 qkv_dim, g.data, beta.data, rec_state,
                                                 rec_out_state, core.data, tokens, c.stream, nullptr,
                                                 -1, 0);
                }
            }
            prof_end(kProfGdnScan, c.stream);
        } else {
            prof_begin(c.stream);
            const std::size_t ws_bytes = kernels::gdn::prefill_workspace_bytes(shape, tokens);
            auto ws = ws_bytes > 0 ? c.alloc_ws(ws_bytes) : nn::Workspace{};
            if (!c.is_measuring()) {
                kernels::gdn::prefill(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, g.data,
                                      beta.data, rec_state, verify ? nullptr : rec_state, core.data,
                                      tokens, c.stream, ws.data, ws.bytes);
            }
            prof_end(kProfGdnScan, c.stream);
        }
    }

    lin.w = lw.gdn.out;
    if (weights_->hadamard) {
        prof_begin(c.stream);
        auto rot = c.alloc<__nv_bfloat16>(tokens, val_dim);
        const bool fused_q8 = (tokens == 1) && kernels::dense::can_prepare_q8_1(lw.gdn.out, 1);
        if (!c.is_measuring()) {
            if (!conv_norm_fused && !verify_norm_fused) {
                kernels::gdn::rms_norm_gated_silu(core.data, z.data, lw.gdn.norm_w,
                                                  tokens * v_heads, head_dim, model_.rms_norm_eps,
                                                  core.data, c.stream);
            }
            if (fused_q8) {
                kernels::dense::hadamard_transform_q8(core.data, val_dim, weights_->had_signs6144,
                                                      weights_->had_gdn_perm, nullptr, 2, c.stream);
            } else {
                kernels::dense::hadamard_transform(core.data, tokens, val_dim,
                                                   weights_->had_signs6144, weights_->had_gdn_perm,
                                                   false, rot.data, c.stream);
            }
        }
        prof_end(kProfGdnPost, c.stream);
        prof_begin(c.stream);
        if (!c.is_measuring() && tokens == 1 && !fused_q8) {
            kernels::dense::prepare_q8_1(rot.data, 1, val_dim, false, c.stream, 2);
        }
        prof_end(kProfGdnPrep, c.stream);
        prof_begin(c.stream);
        if (tokens == 1) {
            lin.forward_preq_gemv(c, rot, out, 2);
        } else {
            lin.forward(c, rot, out);
        }
        prof_end(kProfGdnOut, c.stream);
    } else if (x_q8_slot >= 0 && head_dim == 128 && !verify) {
        prof_begin(c.stream);
        const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch(x_q8_slot);
        if (!c.is_measuring() && !conv_norm_fused) {
            kernels::gdn::rms_norm_gated_silu_q8(core.data, z.data, lw.gdn.norm_w, tokens * v_heads,
                                                 head_dim, model_.rms_norm_eps, core.data, q8.qs,
                                                 q8.ds, c.stream);
        }
        prof_end(kProfGdnPost, c.stream);
        prof_begin(c.stream);
        lin.forward_preq_gemv(c, core, out, x_q8_slot);
        prof_end(kProfGdnOut, c.stream);
    } else {
        prof_begin(c.stream);
        if (!c.is_measuring() && !conv_norm_fused && !verify_norm_fused) {
            kernels::gdn::rms_norm_gated_silu(core.data, z.data, lw.gdn.norm_w, tokens * v_heads,
                                              head_dim, model_.rms_norm_eps, core.data, c.stream);
        }
        prof_end(kProfGdnPost, c.stream);
        prof_begin(c.stream);
        lin.forward(c, core, out);
        prof_end(kProfGdnOut, c.stream);
    }
}

void Qwen38Engine::full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_i, int tokens,
                                   int pos0, bool pos_dev_mode,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out, bool spec_verify,
                                   int x_q8_slot, const int32_t* mrope_thw_dev) {
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int qg_dim = 2 * q_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const kernels::attn::GqaShape shape{q_heads, kv_heads, head_dim};

    auto qg = c.alloc<__nv_bfloat16>(tokens, qg_dim);
    auto k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
    auto v = c.alloc<__nv_bfloat16>(tokens, kv_dim);

    DenseLinear lin{};
    lin.facts = &facts_;
    lin.paths = &paths_;
    lin.w = lw.attn.q;
    DenseLinear lin_k{};
    lin_k.facts = &facts_;
    lin_k.paths = &paths_;
    lin_k.w = lw.attn.k;
    DenseLinear lin_v{};
    lin_v.facts = &facts_;
    lin_v.paths = &paths_;
    lin_v.w = lw.attn.v;
    nn::Tensor<const __nv_bfloat16> xf = x;
    prof_begin(c.stream);
    if (weights_->hadamard) {
        const bool preq8 = (tokens == 1);
        const bool fused_q8 = preq8 && kernels::dense::can_prepare_q8_1(lw.attn.q, 1) &&
                              kernels::dense::can_prepare_q8_1(lw.attn.k, 1) &&
                              kernels::dense::can_prepare_q8_1(lw.attn.v, 1);
        auto xrot = c.alloc<__nv_bfloat16>(tokens, x.cols);
        if (!c.is_measuring()) {
            if (fused_q8) {
                kernels::dense::hadamard_transform_q8(x.data, x.cols, weights_->had_signs5120, false,
                                                      nullptr, 2, c.stream);
            } else {
                kernels::dense::hadamard_transform(x.data, tokens, x.cols, weights_->had_signs5120,
                                                   false, false, xrot.data, c.stream);
            }
        }
        xf = nn::Tensor<const __nv_bfloat16>{xrot.data, tokens, x.cols};
        if (!c.is_measuring() && preq8 && !fused_q8) {
            kernels::dense::prepare_q8_1(xrot.data, 1, x.cols, false, c.stream, 2);
        }
        lin.w = lw.attn.q;
        if (!c.is_measuring() && preq8 && lin.can_use_preq_gemv(1) &&
            lin_k.can_use_preq_gemv(1) && lin_v.can_use_preq_gemv(1) &&
            kernels::dense::iq_ext_gemv_triple_eligible(lw.attn.q, lw.attn.k, lw.attn.v)) {
            const auto q8 = kernels::dense::q8_1_scratch(2);
            kernels::dense::launch_iq_ext_gemv_triple_prepared(
                lw.attn.q, lw.attn.k, lw.attn.v, q8.qs, q8.ds,
                reinterpret_cast<uint16_t*>(qg.data), reinterpret_cast<uint16_t*>(k.data),
                reinterpret_cast<uint16_t*>(v.data), c.stream);
        } else {
            if (preq8) lin.forward_preq_gemv(c, xf, qg, 2);
            else lin.forward(c, xf, qg);
            lin.w = lw.attn.k;
            if (preq8) lin.forward_preq_gemv(c, xf, k, 2);
            else lin.forward(c, xf, k);
            lin.w = lw.attn.v;
            if (preq8) lin.forward_preq_gemv(c, xf, v, 2);
            else lin.forward(c, xf, v);
        }
    } else if (x_q8_slot >= 0) {
        lin.forward_preq_gemv(c, x, qg, x_q8_slot);
        lin_k.forward_preq_gemv(c, x, k, x_q8_slot);
        lin_v.forward_preq_gemv(c, x, v, x_q8_slot);
    } else {
        const nn::QuantAct qa =
            nn::prepare_quant_act(c, x, {&lw.attn.q, &lw.attn.k, &lw.attn.v}, facts_, paths_);
        const nn::QuantAct* prefill_act = qa.valid() ? &qa : nullptr;
        lin.forward(c, x, qg, prefill_act);
        lin_k.forward(c, x, k, prefill_act);
        lin_v.forward(c, x, v, prefill_act);
    }
    prof_end(kProfAttnProj, c.stream);

    auto q = c.alloc<__nv_bfloat16>(tokens, q_dim);
    prof_begin(c.stream);
    if (!c.is_measuring()) {
        ops::q_extract_rmsnorm(qg.data, lw.attn.q_norm, q.data, tokens, q_heads, head_dim,
                               model_.rms_norm_eps, c.stream);
        kernels::norm::rms_norm(k.data, lw.attn.k_norm, tokens * kv_heads, head_dim,
                                model_.rms_norm_eps, k.data, c.stream);
    }
    prof_end(kProfAttnNorm, c.stream);

    prof_begin(c.stream);
    const int64_t* const pos_dev_ptr =
        pos_dev_mode ? static_cast<const int64_t*>(dev_pos_.data()) : nullptr;
    const int64_t* const rope_pos_dev_ptr =
        pos_dev_mode ? static_cast<const int64_t*>(dev_rope_pos_.data()) : nullptr;
    if (mrope_thw_dev != nullptr) {
        if (!c.is_measuring()) {
            hybrid_ops::apply_imrope_neox_bf16(q.data, k.data, mrope_thw_dev, tokens, q_heads,
                                               kv_heads, head_dim, rotary_dim, model_.rope_theta,
                                               c.stream);
        }
    } else {
        kernels::rope::Args ra{};
        ra.q = q.data;
        ra.k = k.data;
        ra.tokens = tokens;
        ra.q_heads = q_heads;
        ra.kv_heads = kv_heads;
        ra.q_row_stride = q_dim;
        ra.k_row_stride = kv_dim;
        // CUDA-graph capture cannot bake the per-request image M-RoPE delta. In device-position
        // mode the token index stays in dev_pos_ (KV-cache indexing), while dev_rope_pos_ holds
        // the first logical RoPE position and the kernel advances it per row (pos_stride = 0).
        ra.pos_offset = pos_dev_mode ? int64_t{0} : static_cast<int64_t>(pos0) + rope_pos_delta_;
        ra.positions = rope_pos_dev_ptr;
        ra.pos_stride = 0;
        ra.params.theta = model_.rope_theta;
        ra.params.head_dim = head_dim;
        ra.params.rotary_dim = rotary_dim;
        if (!c.is_measuring()) kernels::rope::apply_neox(ra, c.stream);
    }
    prof_end(kProfAttnPos, c.stream);

    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    if (!c.is_measuring()) {
        const auto fi = static_cast<std::size_t>(full_i);
        k_cache = kv_k_[fi];
        v_cache = kv_v_[fi];
        aux_cache = kv_aux_[fi];
        k_sink = kv_k_sink_[fi];
        v_sink = kv_v_sink_[fi];
        k_win = kv_k_win_[fi];
        v_win = kv_v_win_[fi];
    }

    kernels::attn::GqaPackKv pk{};
    pk.format = kv_fmt_;
    pk.k = k.data;
    pk.v = v.data;
    pk.tokens = tokens;
    pk.pos0 = pos0;
    pk.pos_dev = pos_dev_ptr;
    pk.k_cache = k_cache;
    pk.v_cache = v_cache;
    pk.aux_cache = aux_cache;
    pk.k_sink = k_sink;
    pk.v_sink = v_sink;
    pk.k_win = k_win;
    pk.v_win = v_win;
    pk.shape = shape;
    prof_begin(c.stream);
    if (!c.is_measuring()) kernels::attn::gqa_pack_kv(pk, c.stream);
    prof_end(kProfAttnPack, c.stream);

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_dim);
    const __nv_bfloat16* const gate = qg.data ? (qg.data + head_dim) : nullptr;
    const int gate_head_stride = 2 * head_dim;
    const int gate_row_stride = qg_dim;

    if (tokens == 1 || (spec_verify && tokens <= kernels::attn::k_gqa_max_m)) {
        const std::size_t ws_bytes = kernels::attn::gqa_decode_scratch_bytes(tokens, shape);
        auto ws = c.alloc_ws(ws_bytes);
        kernels::attn::GqaDecode dec{};
        dec.q = q.data;
        dec.gate = gate;
        dec.gate_head_stride = gate_head_stride;
        dec.gate_row_stride = gate_row_stride;
        dec.m = tokens;
        dec.format = kv_fmt_;
        dec.k_cache = k_cache;
        dec.v_cache = v_cache;
        dec.aux_cache = aux_cache;
        dec.k_sink = k_sink;
        dec.v_sink = v_sink;
        dec.k_win = k_win;
        dec.v_win = v_win;
        dec.pos0 = pos0;
        dec.pos_dev = pos_dev_ptr;
        dec.max_ctx_tokens = max_ctx_;
        dec.selected_blocks = nullptr;
        dec.top_blocks = 0;
        dec.compress_ratio = 4;
        dec.budget_tokens = max_ctx_;
        dec.scale = 0.0f;
        dec.scratch = ws.data;
        dec.scratch_bytes = ws.bytes;
        dec.out = attn_out.data;
        dec.shape = shape;
        dec.sms = facts_.sms;
        prof_begin(c.stream);
        if (!c.is_measuring()) kernels::attn::gqa_decode(dec, c.stream);
        prof_end(kProfAttnCore, c.stream);
    } else {
        const int kv_len = pos0 + tokens;
        const bool cache_ok = kv::is_sealed(kv_fmt_) && prefill_unpack_tokens_ >= kv_len &&
                              prefill_unpack_cache_.data() != nullptr;
        const std::size_t ws_bytes =
            cache_ok ? 0 : kernels::attn::gqa_prefill_scratch_bytes(kv_fmt_, kv_len, shape);
        auto ws = c.alloc_ws(ws_bytes);
        kernels::attn::GqaPrefill pre{};
        if (cache_ok) {
            const std::size_t layer_elems = static_cast<std::size_t>(prefill_unpack_tokens_) *
                                            static_cast<std::size_t>(kv_heads) *
                                            static_cast<std::size_t>(head_dim);
            auto* const base = static_cast<uint16_t*>(prefill_unpack_cache_.data());
            pre.unpack_k_bf16 = base + static_cast<std::size_t>(full_i) * 2 * layer_elems;
            pre.unpack_v_bf16 = pre.unpack_k_bf16 + layer_elems;
            pre.unpack_cap_tokens = prefill_unpack_tokens_;
        }
        pre.q = q.data;
        pre.gate = gate;
        pre.gate_head_stride = gate_head_stride;
        pre.gate_row_stride = gate_row_stride;
        pre.format = kv_fmt_;
        pre.k_cache = k_cache;
        pre.v_cache = v_cache;
        pre.aux_cache = aux_cache;
        pre.k_sink = k_sink;
        pre.v_sink = v_sink;
        pre.k_win = k_win;
        pre.v_win = v_win;
        pre.tokens = tokens;
        pre.pos0 = pos0;
        pre.pos_dev = pos_dev_mode ? pos_dev_ptr : nullptr;
        pre.kv_len = kv_len;
        pre.selected_blocks = nullptr;
        pre.top_blocks = 0;
        pre.compress_ratio = 4;
        pre.budget_tokens = max_ctx_;
        pre.scale = 0.0f;
        pre.out = attn_out.data;
        pre.shape = shape;
        pre.scratch = ws.data;
        pre.scratch_bytes = ws.bytes;
        prof_begin(c.stream);
        if (!c.is_measuring()) kernels::attn::gqa_prefill(pre, c.stream);
        prof_end(kProfAttnCore, c.stream);
    }

    lin.w = lw.attn.o;
    prof_begin(c.stream);
    if (weights_->hadamard) {
        const bool fused_q8 = (tokens == 1) && kernels::dense::can_prepare_q8_1(lw.attn.o, 1);
        auto rot = c.alloc<__nv_bfloat16>(tokens, q_dim);
        if (!c.is_measuring()) {
            if (fused_q8) {
                kernels::dense::hadamard_transform_q8(attn_out.data, q_dim, weights_->had_signs6144,
                                                      false, nullptr, 2, c.stream);
            } else {
                kernels::dense::hadamard_transform(attn_out.data, tokens, q_dim,
                                                   weights_->had_signs6144, false, false, rot.data,
                                                   c.stream);
            }
        }
        if (tokens == 1) {
            if (!fused_q8) {
                if (!c.is_measuring()) {
                    kernels::dense::prepare_q8_1(rot.data, 1, q_dim, false, c.stream, 2);
                }
            }
            lin.forward_preq_gemv(c, rot, out, 2);
        } else {
            lin.forward(c, rot, out);
        }
    } else {
        lin.forward(c, attn_out, out);
    }
    prof_end(kProfAttnOut, c.stream);
}

void Qwen38Engine::mlp_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                             nn::Tensor<__nv_bfloat16> h, int x_q8_slot) {
    if (weights_->hadamard) {
        const int rows = x.rows;
        const int in_cols = x.cols;
        const int inter = lw.mlp.gate.rows;
        const bool preq8 = (rows == 1);
        const bool fused_swiglu =
            preq8 && kernels::dense::iq_ext_swiglu_eligible(lw.mlp.gate, lw.mlp.up);
        const bool fused_q8 = preq8 && kernels::dense::can_prepare_q8_1(lw.mlp.gate, 1) &&
                              kernels::dense::can_prepare_q8_1(lw.mlp.up, 1);
        prof_begin(c.stream);
        auto xrot = c.alloc<__nv_bfloat16>(rows, in_cols);
        if (!c.is_measuring()) {
            if (fused_q8) {
                kernels::dense::hadamard_transform_q8(x.data, in_cols, weights_->had_signs5120,
                                                      false, nullptr, 2, c.stream);
            } else {
                kernels::dense::hadamard_transform(x.data, rows, in_cols, weights_->had_signs5120,
                                                   false, false, xrot.data, c.stream);
            }
        }
        prof_end(kProfMlpH, c.stream);
        auto gate_buf = c.alloc<__nv_bfloat16>(rows, inter);
        DenseLinear fc1{};
        fc1.facts = &facts_;
        fc1.paths = &paths_;
        const auto xrot_t = nn::Tensor<const __nv_bfloat16>{xrot.data, rows, in_cols};
        const nn::QuantAct mlp_qa =
            nn::prepare_quant_act(c, xrot_t, {&lw.mlp.gate, &lw.mlp.up}, facts_, paths_);
        const nn::QuantAct* prefill_act = mlp_qa.valid() ? &mlp_qa : nullptr;
        prof_begin(c.stream);
        if (!c.is_measuring() && preq8 && !fused_q8) {
            kernels::dense::prepare_q8_1(xrot.data, 1, in_cols, false, c.stream, 2);
        }
        prof_end(kProfMlpPrep, c.stream);
        prof_begin(c.stream);
        if (!c.is_measuring() && fused_swiglu) {
            const auto q8 = kernels::dense::q8_1_scratch(2);
            kernels::dense::launch_iq_ext_swiglu_prepared(
                lw.mlp.gate, lw.mlp.up, q8.qs, q8.ds,
                reinterpret_cast<uint16_t*>(gate_buf.data), c.stream);
        } else {
            auto up_buf = c.alloc<__nv_bfloat16>(rows, inter);
            fc1.w = lw.mlp.gate;
            if (preq8) fc1.forward_preq_gemv(c, xrot_t, gate_buf, 2);
            else fc1.forward(c, xrot_t, gate_buf, prefill_act);
            DenseLinear up{};
            up.facts = &facts_;
            up.paths = &paths_;
            up.w = lw.mlp.up;
            if (preq8) up.forward_preq_gemv(c, xrot_t, up_buf, 2);
            else up.forward(c, xrot_t, up_buf, prefill_act);
            if (!c.is_measuring()) {
                kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                            gate_buf.numel(), c.stream);
            }
        }
        prof_end(kProfMlpGateUp, c.stream);
        prof_begin(c.stream);
        auto act_rot = c.alloc<__nv_bfloat16>(rows, inter);
        const bool fused_down_q8 =
            preq8 && kernels::dense::can_prepare_q8_1(lw.mlp.down, 1);
        if (!c.is_measuring()) {
            if (fused_down_q8) {
                kernels::dense::hadamard_transform_q8(gate_buf.data, inter,
                                                      weights_->had_signs17408, false, nullptr, 2,
                                                      c.stream);
            } else {
                kernels::dense::hadamard_transform(gate_buf.data, rows, inter,
                                                   weights_->had_signs17408, false, false,
                                                   act_rot.data, c.stream);
            }
        }
        prof_end(kProfMlpActH, c.stream);
        DenseLinear fc2{};
        fc2.facts = &facts_;
        fc2.paths = &paths_;
        fc2.w = lw.mlp.down;
        prof_begin(c.stream);
        if (fused_down_q8) {
            fc2.add_to_preq_gemv(c, nn::Tensor<const __nv_bfloat16>{act_rot.data, rows, inter}, h,
                                 2);
        } else {
            fc2.add_to(c, nn::Tensor<const __nv_bfloat16>{act_rot.data, rows, inter}, h);
        }
        prof_end(kProfMlpDown, c.stream);
        return;
    }
    nn::Mlp mlp{};
    mlp.fc1.w = lw.mlp.gate;
    mlp.fc1.facts = &facts_;
    mlp.fc1.paths = &paths_;
    mlp.up.w = lw.mlp.up;
    mlp.up.facts = &facts_;
    mlp.up.paths = &paths_;
    mlp.fc2.w = lw.mlp.down;
    mlp.fc2.facts = &facts_;
    mlp.fc2.paths = &paths_;
    mlp.act = nn::Activation::swiglu;
    mlp_add_to_preq(c, mlp, x, h, x_q8_slot);
}

void Qwen38Engine::forward(const int32_t* token_ids_dev, int tokens, int pos0, bool want_logits,
                           int logits_row, bool pos_dev_mode, uint16_t* taps, float* all_logits,
                           bool spec_verify, const int32_t* mrope_thw_dev,
                           const __nv_bfloat16* vis_embeds_dev, const int32_t* vis_rows,
                           int vis_count, uint16_t* final_hidden_dev) {
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    nn::Ctx c = nn::Ctx::over(tokens == 1 ? decode_arena_.data() : prefill_arena_.data(),
                              tokens == 1 ? decode_arena_.bytes() : prefill_arena_.bytes(),
                              stream_.get());
    forward_ctx(c, token_ids_dev, tokens, pos0, want_logits, logits_row, pos_dev_mode, taps,
                all_logits, spec_verify, mrope_thw_dev, vis_embeds_dev, vis_rows, vis_count,
                final_hidden_dev);
}

void Qwen38Engine::forward_ctx(nn::Ctx& c, const int32_t* token_ids_dev, int tokens, int pos0,
                               bool want_logits, int logits_row, bool pos_dev_mode, uint16_t* taps,
                               float* all_logits, bool spec_verify, const int32_t* mrope_thw_dev,
                               const __nv_bfloat16* vis_embeds_dev, const int32_t* vis_rows,
                               int vis_count, uint16_t* final_hidden_dev) {
    const int hidden = model_.hidden;
    const int layers = model_.num_layers;
    auto s0 = c.scope();
    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);

    nn::Embedding emb{};
    emb.table = weights_->embed;
    emb.paths = &paths_;
    prof_begin(c.stream);
    emb.forward(c, token_ids_dev, tokens, h);
    if (weights_->hadamard && weights_->had_inv_embed) {
        auto emb_inv = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (!c.is_measuring()) {
            kernels::dense::hadamard_transform(h.data, tokens, hidden, weights_->had_signs5120,
                                               false, true, emb_inv.data, c.stream);
            CUDA_CHECK(cudaMemcpyAsync(h.data, emb_inv.data,
                                       static_cast<std::size_t>(tokens) * hidden * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    }
    prof_end(kProfEmbed, c.stream);

    if (vis_embeds_dev != nullptr && vis_rows != nullptr && vis_count > 0 && !c.is_measuring()) {
        scatter_vision_embeddings(reinterpret_cast<uint16_t*>(h.data), hidden,
                                  reinterpret_cast<const uint16_t*>(vis_embeds_dev), vis_rows,
                                  vis_count, tokens, c.stream);
    }

    const bool hidden_q8_ok = tokens >= 1 && tokens <= 8 && (hidden & 255) == 0;
    const bool use_share_q8 =
        hidden_q8_ok && !weights_->hadamard && std::getenv("QWEN38_NO_FNORM") == nullptr;
    for (int il = 0; il < layers; ++il) {
        auto ls = c.scope();
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        auto x = c.alloc<__nv_bfloat16>(tokens, hidden);
        const bool layer_preq =
            use_share_q8 && (lw.full ? attn_preq_ok(lw, tokens) : gdn_preq_ok(lw, tokens));
        int x_q8_slot = -1;
        prof_begin(c.stream);
        if (layer_preq) x_q8_slot = 0;
        if (!c.is_measuring()) {
            if (layer_preq) {
                kernels::dense::norm_q8_1(h.data, lw.attn_norm, tokens, hidden,
                                          model_.rms_norm_eps, x.data, true, c.stream, 0);
            } else {
                kernels::norm::rms_norm(h.data, lw.attn_norm, tokens, hidden,
                                        model_.rms_norm_eps, x.data, c.stream);
            }
        }
        prof_end(kProfNorm, c.stream);

        auto mix = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (lw.full) {
            full_attn_layer(c, lw, full_idx(il), tokens, pos0, pos_dev_mode,
                            nn::Tensor<const __nv_bfloat16>{x.data, tokens, hidden}, mix,
                            spec_verify, x_q8_slot, mrope_thw_dev);
        } else {
            const int gi = gdn_idx(il);
            gdn_layer(c, lw, gi, tokens, nn::Tensor<const __nv_bfloat16>{x.data, tokens, hidden},
                      mix, spec_verify, x_q8_slot);
        }
        prof_begin(c.stream);
        auto x2 = c.alloc<__nv_bfloat16>(tokens, hidden);
        int mlp_q8_slot = -1;
        if (use_share_q8 && mlp_preq_ok(lw, tokens)) mlp_q8_slot = 0;
        if (!c.is_measuring()) {
            if (mlp_q8_slot >= 0) {
                kernels::dense::add_norm_q8_1(
                    h.data, mix.data, lw.post_norm, tokens, hidden, model_.rms_norm_eps, x2.data,
                    kernels::dense::q8_1_needs_sum(lw.mlp.gate.format), c.stream, 0);
            } else {
                kernels::norm::add_rms_norm(h.data, mix.data, lw.post_norm, tokens, hidden,
                                            model_.rms_norm_eps, x2.data, c.stream);
            }
        }
        prof_end(kProfNorm, c.stream);
        mlp_layer(c, lw, nn::Tensor<const __nv_bfloat16>{x2.data, tokens, hidden}, h,
                  mlp_q8_slot);
        if (taps != nullptr && !c.is_measuring()) {
            const int slot = tap_slot_[static_cast<std::size_t>(il)];
            if (slot >= 0) {
                const int tap_row = num_taps_ * hidden;
                CUDA_CHECK(cudaMemcpy2DAsync(
                    taps + static_cast<std::size_t>(slot) * hidden,
                    static_cast<std::size_t>(tap_row) * sizeof(uint16_t), h.data,
                    static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16),
                    static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16), tokens,
                    cudaMemcpyDeviceToDevice, c.stream));
            }
        }
    }

    if (pos_dev_mode && kv::is_sealed(kv_fmt_) && !c.is_measuring() && tokens <= 8) {
        // Device-position decode (CUDA graph replay): pack only refreshed the tail ring; seal the
        // newly matured block rows here using the device-side position buffer.
        seal_step_all_layers(tokens, c.stream);
    }

    auto hn = c.alloc<__nv_bfloat16>(tokens, hidden);
    prof_begin(c.stream);
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(h.data, weights_->final_norm, tokens, hidden,
                                model_.rms_norm_eps, hn.data, c.stream);
        if (taps != nullptr && native_mtp_) {
            CUDA_CHECK(cudaMemcpyAsync(taps, hn.data,
                                       static_cast<std::size_t>(tokens) * hidden * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    }
    if (weights_->hadamard) {
        auto hn_rot = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (!c.is_measuring()) {
            kernels::dense::hadamard_transform(hn.data, tokens, hidden, weights_->had_signs5120,
                                               false, false, hn_rot.data, c.stream);
        }
        hn.data = hn_rot.data;
    }

    if (final_hidden_dev != nullptr && !c.is_measuring()) {
        CUDA_CHECK(cudaMemcpyAsync(final_hidden_dev, hn.data,
                                   static_cast<std::size_t>(tokens) * hidden * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, c.stream));
    }
    if (all_logits != nullptr) {
        nn::Tensor<const __nv_bfloat16> xa{hn.data, tokens, hidden};
        nn::Tensor<float> logits{all_logits, tokens, model_.vocab_size};
        nn::LmHead head{};
        head.w = weights_->lm_head;
        head.facts = &facts_;
        head.paths = &paths_;
        head.forward(c, xa, logits);
    } else if (want_logits) {
        const int row = logits_row >= 0 && logits_row < tokens ? logits_row : tokens - 1;
        nn::Tensor<const __nv_bfloat16> xr{hn.data + static_cast<std::size_t>(row) * hidden, 1,
                                           hidden};
        nn::Tensor<float> logits{static_cast<float*>(dev_logits_.data()), 1, model_.vocab_size};
        nn::LmHead head{};
        head.w = weights_->lm_head;
        head.facts = &facts_;
        head.paths = &paths_;
        head.forward(c, xr, logits);
    }
    prof_end(kProfHead, c.stream);
    if (!c.is_measuring()) {
        if (const char* e = std::getenv("QWEN38_PEAK"); e != nullptr && e[0] == '1') {
            log::info("qwen38: arena peak " + std::to_string(c.total_bytes()) + " B, tokens=" +
                      std::to_string(tokens));
        }
    }
}

std::size_t Qwen38Engine::measure_prefill_arena_bytes(int chunk_tokens, int kv_limit) {
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    SEPPIA_CHECK(chunk_tokens >= 2, "qwen38: invalid prefill chunk for arena measurement");
    std::vector<int> sizes = {
        2,     8,     9,     16,    32,    64,    127,   128,    129,
        255,   256,   257,   512,   1023,  1024,  1280,  1281,   2048,
        4096,  chunk_tokens / 4, chunk_tokens / 2, chunk_tokens - 64,
        chunk_tokens - 32, chunk_tokens - 1, chunk_tokens};
    sizes.erase(std::remove_if(sizes.begin(), sizes.end(),
                               [&](int n) { return n < 2 || n > chunk_tokens; }),
                sizes.end());
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());

    int sealed_kv = 0;
    if (kv::is_sealed(kv_fmt_) && kv_limit > 0) {
        sealed_kv = std::min(kv_limit, kernels::attn::k_gqa_prefill_unpack_max_kv);
    }
    std::size_t peak = 0;
    for (int n : sizes) {
        nn::Ctx c = nn::Ctx::measure();
        const int pos0 = sealed_kv > n ? sealed_kv - n : 0;
        forward_ctx(c, nullptr, n, pos0, true, 0, false, nullptr, nullptr, false);
        peak = std::max(peak, c.total_bytes());
    }
    if (native_mtp_) {
        for (int n : {1, 8, 9, 64}) {
            nn::Ctx c = nn::Ctx::measure();
            mtp_forward_batch_ctx(c, nullptr, n, 0, nullptr, true, nullptr);
            peak = std::max(peak, c.total_bytes());
        }
    }
    return peak;
}

void Qwen38Engine::seal_step_all_layers(int m, cudaStream_t stream) const {
    if (!kv::is_sealed(kv_fmt_) || model_.full_visits <= 0) return;
    kernels::attn::GqaSealStep st{};
    st.format = kv_fmt_;
    st.pos = static_cast<const int64_t*>(dev_pos_.data());
    st.m = m;
    st.layers = model_.full_visits;
    for (int f = 0; f < model_.full_visits; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        st.k_cache[f] = kv_k_[fi];
        st.v_cache[f] = kv_v_[fi];
        st.aux_cache[f] = kv_aux_[fi];
        st.k_win[f] = kv_k_win_[fi];
        st.v_win[f] = kv_v_win_[fi];
    }
    st.shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim};
    kernels::attn::gqa_seal_step(st, stream);
}

void Qwen38Engine::commit_gdn_state(int keep_rows, bool from_wide_verify) {
    if (keep_rows <= 0) return;
    SEPPIA_CHECK(keep_rows <= k_wide_verify_rows, "qwen38: invalid GDN commit row count");
    const int v_heads = model_.gdn_v_heads;
    const int head_dim = model_.gdn_head_dim;
    const int conv_k = model_.gdn_conv_k;
    const int k_heads = model_.gdn_k_heads;
    const int key_dim = k_heads * head_dim;
    const int val_dim = v_heads * head_dim;
    const int qkv_dim = 2 * key_dim + val_dim;
    auto* tmp = static_cast<std::uint8_t*>(gdn_commit_tmp_.data());
    auto* conv_tmp = reinterpret_cast<__nv_bfloat16*>(tmp);
    auto* core_tmp =
        conv_tmp + static_cast<std::size_t>(k_wide_verify_rows) * static_cast<std::size_t>(qkv_dim);
    auto* g_tmp = reinterpret_cast<float*>(
        core_tmp +
        static_cast<std::size_t>(k_wide_verify_rows) * static_cast<std::size_t>(val_dim));
    auto* beta_tmp =
        g_tmp + static_cast<std::size_t>(k_wide_verify_rows) * static_cast<std::size_t>(v_heads);
    const auto* stash_qkv = static_cast<const __nv_bfloat16*>(gdn_stash_qkv_.data());
    const auto* stash_a = static_cast<const __nv_bfloat16*>(gdn_stash_a_.data());
    const auto* stash_b = static_cast<const __nv_bfloat16*>(gdn_stash_b_.data());
    const auto* host_qkv =
        reinterpret_cast<const __nv_bfloat16*>(wide_gdn_stash_qkv_.data());
    const auto* host_a = reinterpret_cast<const __nv_bfloat16*>(wide_gdn_stash_a_.data());
    const auto* host_b = reinterpret_cast<const __nv_bfloat16*>(wide_gdn_stash_b_.data());
    __nv_bfloat16* dev_wide_qkv = nullptr;
    __nv_bfloat16* dev_wide_a = nullptr;
    __nv_bfloat16* dev_wide_b = nullptr;
    if (!from_wide_verify && keep_rows > 8) {
        SEPPIA_CHECK(false, "qwen38: narrow GDN commit exceeds 8 rows");
    }
    if (from_wide_verify) {
        SEPPIA_CHECK(wide_gdn_commit_stash_.data() != nullptr,
                     "qwen38: wide GDN commit scratch missing");
        dev_wide_qkv = static_cast<__nv_bfloat16*>(wide_gdn_commit_stash_.data());
        dev_wide_a = dev_wide_qkv + static_cast<std::size_t>(k_wide_verify_rows) * qkv_dim;
        dev_wide_b = dev_wide_a + static_cast<std::size_t>(k_wide_verify_rows) * v_heads;
    }
    const kernels::gdn::Shape shape{
        .k_heads = k_heads,
        .v_heads = v_heads,
        .head_dim = head_dim,
        .conv_k = conv_k,
        .rms_eps = model_.rms_norm_eps,
        .head_map = kernels::gdn::HeadMap::grouped,
        .persist_state_l2 = false,
        .gate_act = kernels::gdn::GateAct::silu,
    };
    for (int il = 0; il < k_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        if (lw.full) continue;
        const int gi = gdn_idx(il);
        kernels::gdn::Shape sh = shape;
        sh.head_map = lw.gdn.head_map;
        const __nv_bfloat16* raw_qkv = nullptr;
        const __nv_bfloat16* raw_a = nullptr;
        const __nv_bfloat16* raw_b = nullptr;
        if (!from_wide_verify) {
            raw_qkv = stash_qkv + static_cast<std::size_t>(gi) * 8u * qkv_dim;
            raw_a = stash_a + static_cast<std::size_t>(gi) * 8u * v_heads;
            raw_b = stash_b + static_cast<std::size_t>(gi) * 8u * v_heads;
        } else {
            const std::size_t qkv_stride = static_cast<std::size_t>(k_wide_verify_rows) * qkv_dim;
            const std::size_t ba_stride = static_cast<std::size_t>(k_wide_verify_rows) * v_heads;
            CUDA_CHECK(cudaMemcpyAsync(dev_wide_qkv, host_qkv + gi * qkv_stride,
                                       static_cast<std::size_t>(keep_rows) * qkv_dim *
                                           sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(dev_wide_a, host_a + gi * ba_stride,
                                       static_cast<std::size_t>(keep_rows) * v_heads *
                                           sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(dev_wide_b, host_b + gi * ba_stride,
                                       static_cast<std::size_t>(keep_rows) * v_heads *
                                           sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            raw_qkv = dev_wide_qkv;
            raw_a = dev_wide_a;
            raw_b = dev_wide_b;
        }
        float* const conv_state = gdn_conv_[static_cast<std::size_t>(gi)];
        float* const rec_state = gdn_rec_[static_cast<std::size_t>(gi)];
        kernels::gdn::conv1d_silu_strided(raw_qkv, qkv_dim, lw.gdn.conv_w, conv_state, conv_state,
                                          conv_tmp, keep_rows, qkv_dim, conv_k, stream_.get(),
                                          nullptr, -1, 0);
        kernels::gdn::compute_gates(raw_a, raw_b, lw.gdn.a_log, lw.gdn.dt_bias, keep_rows, v_heads,
                                    g_tmp, beta_tmp, stream_.get(), lw.gdn.a_is_neg_exp);
        kernels::gdn::recurrent_step(sh, conv_tmp, conv_tmp + key_dim,
                                     conv_tmp + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, g_tmp,
                                     beta_tmp, rec_state, rec_state, core_tmp, keep_rows,
                                     stream_.get(), nullptr, -1, 0);
    }
}

}  // namespace seppia::models::qwen38
