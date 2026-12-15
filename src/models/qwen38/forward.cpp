#include "models/qwen38/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/log.h"
#include "models/qwen38/kernels.h"
#include "models/qwen38/prof.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace seppia::models::qwen38 {

void Qwen38Engine::gdn_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_i, int tokens,
                             nn::Tensor<const __nv_bfloat16> x,
                             nn::Tensor<__nv_bfloat16> out) {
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
    };
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();
    (void)hidden;

    auto qkv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    auto z = c.alloc<__nv_bfloat16>(tokens, val_dim);
    auto a = c.alloc<__nv_bfloat16>(tokens, v_heads);
    auto b = c.alloc<__nv_bfloat16>(tokens, v_heads);

    nn::Linear lin{};
    lin.facts = &facts_;
    lin.paths = &paths_;
    lin.w = lw.gdn.qkv;
    lin.forward(c, x, qkv);
    lin.w = lw.gdn.z;
    lin.forward(c, x, z);
    lin.w = lw.gdn.a;
    lin.forward(c, x, a);
    lin.w = lw.gdn.b;
    lin.forward(c, x, b);

    auto conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    float* const conv_state = gdn_conv_[static_cast<std::size_t>(gdn_i)];
    float* const rec_state = gdn_rec_[static_cast<std::size_t>(gdn_i)];
    kernels::gdn::conv1d_silu_strided(qkv.data, qkv_dim, lw.gdn.conv_w, conv_state, conv_state,
                                      conv.data, tokens, qkv_dim, conv_k, c.stream, nullptr, -1,
                                      0);

    auto g = c.alloc<float>(tokens, v_heads);
    auto beta = c.alloc<float>(tokens, v_heads);
    kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias, tokens, v_heads,
                                g.data, beta.data, c.stream, lw.gdn.a_is_neg_exp);

    auto core = c.alloc<__nv_bfloat16>(tokens, val_dim);
    const __nv_bfloat16* const q_ptr = conv.data;
    const __nv_bfloat16* const k_ptr = conv.data ? (conv.data + key_dim) : nullptr;
    const __nv_bfloat16* const v_ptr = conv.data ? (conv.data + 2 * key_dim) : nullptr;
    if (tokens == 1) {
        kernels::gdn::recurrent_step(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim,
                                     g.data, beta.data, rec_state, rec_state, core.data, tokens,
                                     c.stream, nullptr, -1, 0);
    } else {
        const std::size_t ws_bytes = kernels::gdn::prefill_workspace_bytes(shape, tokens);
        auto ws = ws_bytes > 0 ? c.alloc_ws(ws_bytes) : nn::Workspace{};
        kernels::gdn::prefill(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, g.data,
                              beta.data, rec_state, rec_state, core.data, tokens, c.stream,
                              ws.data, ws.bytes);
    }

    kernels::gdn::rms_norm_gated_silu(core.data, z.data, lw.gdn.norm_w, tokens * v_heads, head_dim,
                                      model_.rms_norm_eps, core.data, c.stream);

    lin.w = lw.gdn.out;
    lin.forward(c, core, out);
}

void Qwen38Engine::full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_i, int tokens,
                                   int pos0, bool pos_dev_mode,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out) {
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

    nn::Linear lin{};
    lin.facts = &facts_;
    lin.paths = &paths_;
    lin.w = lw.attn.q;
    lin.forward(c, x, qg);
    lin.w = lw.attn.k;
    lin.forward(c, x, k);
    lin.w = lw.attn.v;
    lin.forward(c, x, v);

    auto q = c.alloc<__nv_bfloat16>(tokens, q_dim);
    ops::q_extract_rmsnorm(qg.data, lw.attn.q_norm, q.data, tokens, q_heads, head_dim,
                           model_.rms_norm_eps, c.stream);
    kernels::norm::rms_norm(k.data, lw.attn.k_norm, tokens * kv_heads, head_dim,
                            model_.rms_norm_eps, k.data, c.stream);

    kernels::rope::Args ra{};
    ra.q = q.data;
    ra.k = k.data;
    ra.tokens = tokens;
    ra.q_heads = q_heads;
    ra.kv_heads = kv_heads;
    ra.q_row_stride = q_dim;
    ra.k_row_stride = kv_dim;
    const int64_t* const pos_dev_ptr =
        pos_dev_mode ? static_cast<const int64_t*>(dev_pos_.data()) : nullptr;
    ra.pos_offset = pos_dev_mode ? 0 : pos0;
    ra.positions = pos_dev_ptr;
    ra.pos_stride = 1;
    ra.params.theta = model_.rope_theta;
    ra.params.head_dim = head_dim;
    ra.params.rotary_dim = rotary_dim;
    kernels::rope::apply_neox(ra, c.stream);

    void* const k_cache = kv_k_[static_cast<std::size_t>(full_i)];
    void* const v_cache = kv_v_[static_cast<std::size_t>(full_i)];

    kernels::attn::GqaPackKv pk{};
    pk.format = kv_fmt_;
    pk.k = k.data;
    pk.v = v.data;
    pk.tokens = tokens;
    pk.pos0 = pos0;
    pk.pos_dev = pos_dev_ptr;
    pk.k_cache = k_cache;
    pk.v_cache = v_cache;
    pk.shape = shape;
    kernels::attn::gqa_pack_kv(pk, c.stream);

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_dim);
    const __nv_bfloat16* const gate = qg.data ? (qg.data + head_dim) : nullptr;
    const int gate_head_stride = 2 * head_dim;
    const int gate_row_stride = qg_dim;

    if (tokens == 1) {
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
        kernels::attn::gqa_decode(dec, c.stream);
    } else {
        const int kv_len = pos0 + tokens;
        const std::size_t ws_bytes =
            kernels::attn::gqa_prefill_scratch_bytes(kv_fmt_, kv_len, shape);
        auto ws = c.alloc_ws(ws_bytes);
        kernels::attn::GqaPrefill pre{};
        pre.q = q.data;
        pre.gate = gate;
        pre.gate_head_stride = gate_head_stride;
        pre.gate_row_stride = gate_row_stride;
        pre.format = kv_fmt_;
        pre.k_cache = k_cache;
        pre.v_cache = v_cache;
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
        kernels::attn::gqa_prefill(pre, c.stream);
    }

    lin.w = lw.attn.o;
    lin.forward(c, attn_out, out);
}

void Qwen38Engine::mlp_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                             nn::Tensor<__nv_bfloat16> h) {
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
    mlp.add_to(c, x, h);
}

void Qwen38Engine::forward(const int32_t* token_ids_dev, int tokens, int pos0, bool want_logits,
                           int logits_row, bool pos_dev_mode) {
    const int hidden = model_.hidden;
    const int layers = model_.num_layers;
    nn::Ctx c = nn::Ctx::over(tokens == 1 ? decode_arena_.data() : prefill_arena_.data(),
                              tokens == 1 ? decode_arena_.bytes() : prefill_arena_.bytes(),
                              stream_.get());
    auto s0 = c.scope();
    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);

    nn::Embedding emb{};
    emb.table = weights_->embed;
    emb.paths = &paths_;
    prof_begin(c.stream);
    emb.forward(c, token_ids_dev, tokens, h);
    prof_end(kProfEmbed, c.stream);

    for (int il = 0; il < layers; ++il) {
        auto ls = c.scope();
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        auto x = c.alloc<__nv_bfloat16>(tokens, hidden);
        prof_begin(c.stream);
        kernels::norm::rms_norm(h.data, lw.attn_norm, tokens, hidden, model_.rms_norm_eps,
                                x.data, c.stream);
        prof_end(kProfNorm, c.stream);

        auto mix = c.alloc<__nv_bfloat16>(tokens, hidden);
        prof_begin(c.stream);
        if (lw.full) {
            full_attn_layer(c, lw, full_idx(il), tokens, pos0, pos_dev_mode,
                            nn::Tensor<const __nv_bfloat16>{x.data, tokens, hidden}, mix);
            prof_end(kProfAttn, c.stream);
        } else {
            const int gi = gdn_idx(il);
            gdn_layer(c, lw, gi, tokens, nn::Tensor<const __nv_bfloat16>{x.data, tokens, hidden},
                      mix);
            prof_end(kProfGdn, c.stream);
        }
        prof_begin(c.stream);
        kernels::norm::add_inplace(h.data, mix.data,
                                   static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden),
                                   c.stream);

        auto x2 = c.alloc<__nv_bfloat16>(tokens, hidden);
        kernels::norm::rms_norm(h.data, lw.post_norm, tokens, hidden, model_.rms_norm_eps,
                                x2.data, c.stream);
        prof_end(kProfNorm, c.stream);
        prof_begin(c.stream);
        mlp_layer(c, lw, nn::Tensor<const __nv_bfloat16>{x2.data, tokens, hidden}, h);
        prof_end(kProfMlp, c.stream);
    }

    auto hn = c.alloc<__nv_bfloat16>(tokens, hidden);
    prof_begin(c.stream);
    kernels::norm::rms_norm(h.data, weights_->final_norm, tokens, hidden, model_.rms_norm_eps,
                            hn.data, c.stream);

    if (want_logits) {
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
    if (const char* e = std::getenv("QWEN38_PEAK"); e != nullptr && e[0] == '1') {
        log::info("qwen38: arena peak " + std::to_string(c.total_bytes()) + " B, tokens=" +
                  std::to_string(tokens));
    }
}

}  // namespace seppia::models::qwen38
