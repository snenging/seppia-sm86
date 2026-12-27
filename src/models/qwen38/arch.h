#pragma once

#include "seppia/kv.h"
#include "seppia/model_config.h"

#include <cstddef>

namespace seppia::models::qwen38 {

inline constexpr int k_hidden = 5120;
inline constexpr int k_layers = 64;
inline constexpr int k_full_interval = 4;
inline constexpr int k_full_layers = k_layers / k_full_interval;
inline constexpr int k_gdn_layers = k_layers - k_full_layers;

inline constexpr int k_q_heads = 24;
inline constexpr int k_kv_heads = 4;
inline constexpr int k_head_dim = 256;
inline constexpr int k_rotary_dim = 64;
inline constexpr int k_q_head_dim = k_q_heads * k_head_dim;
inline constexpr int k_kv_dim = k_kv_heads * k_head_dim;

inline constexpr int k_inter = 17408;
inline constexpr int k_vocab = 248320;

inline constexpr int k_gdn_k_heads = 16;
inline constexpr int k_gdn_v_heads = 48;
inline constexpr int k_gdn_head_dim = 128;
inline constexpr int k_gdn_conv_k = 4;
inline constexpr int k_gdn_key_dim = k_gdn_k_heads * k_gdn_head_dim;
inline constexpr int k_gdn_val_dim = k_gdn_v_heads * k_gdn_head_dim;
inline constexpr int k_gdn_qkv_dim = 2 * k_gdn_key_dim + k_gdn_val_dim;

inline constexpr float k_eps = 1e-6f;
inline constexpr float k_rope_theta = 10000000.0f;
inline constexpr int k_native_ctx = 262144;

constexpr bool is_full_attn(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 && ((layer + 1) % interval) == 0;
}

constexpr int full_idx(int layer) noexcept {
    return k_full_interval > 0 ? layer / k_full_interval : layer;
}

constexpr int gdn_idx(int layer) noexcept {
    return k_full_interval > 0 ? layer - (layer + 1) / k_full_interval : layer;
}

constexpr ModelConfig default_config() noexcept {
    return ModelConfig{
        .hidden = k_hidden,
        .num_layers = k_layers,
        .num_visits = k_layers,
        .full_visits = k_full_layers,
        .sliding_visits = 0,
        .q_heads = k_q_heads,
        .kv_heads = k_kv_heads,
        .head_dim = k_head_dim,
        .inter_size = k_inter,
        .experts = 0,
        .top_k = 0,
        .vocab_size = k_vocab,
        .vocab_padded = k_vocab,
        .rotary_dim = k_rotary_dim,
        .full_attn_interval = k_full_interval,
        .gdn_k_heads = k_gdn_k_heads,
        .gdn_v_heads = k_gdn_v_heads,
        .gdn_head_dim = k_gdn_head_dim,
        .gdn_conv_k = k_gdn_conv_k,
        .max_position_embeddings = k_native_ctx,
        .rope_theta = k_rope_theta,
        .rms_norm_eps = k_eps,
        .rope_kind = RopeKind::neox,
        .has_vision = true,
        .has_mtp = false,
    };
}

// All-VRAM KV formats supported by the generic GQA attention kernels (incl. SealKV).
constexpr kv::Format resolve_kv_format(kv::Format requested) noexcept {
    switch (requested) {
        case kv::Format::bf16:
        case kv::Format::fp8:
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            return requested;
        case kv::Format::int8:
        case kv::Format::k8v4:
            return kv::Format::fp8;
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
            return kv::Format::seal4;
        case kv::Format::tq3:
            return kv::Format::seal3;
    }
    return kv::Format::fp8;
}

constexpr std::size_t kv_per_token_bytes(kv::Format fmt, const ModelConfig& cfg) noexcept {
    const kv::Spec sp = kv::spec(fmt, cfg.head_dim);
    return static_cast<std::size_t>(cfg.full_visits) *
           static_cast<std::size_t>(cfg.kv_heads) *
           static_cast<std::size_t>(sp.k_block_bytes + sp.v_block_bytes + sp.aux_block_bytes) /
           static_cast<std::size_t>(sp.block_tokens);
}

constexpr std::size_t gdn_state_bytes(const ModelConfig& cfg) noexcept {
    const auto layers = static_cast<std::size_t>(cfg.num_layers - cfg.full_visits);
    const auto kh = static_cast<std::size_t>(cfg.gdn_k_heads);
    const auto vh = static_cast<std::size_t>(cfg.gdn_v_heads);
    const auto hd = static_cast<std::size_t>(cfg.gdn_head_dim);
    const auto ck = static_cast<std::size_t>(cfg.gdn_conv_k);
    const std::size_t qkv_dim = 2 * kh * hd + vh * hd;
    return layers * ((ck - 1) * qkv_dim + vh * hd * hd) * sizeof(float);
}

// Qwen3.8 显存预留账本的单一来源：构造器、校验逻辑和 probe footprint 共用以下计算。
// 注意：与上游 Qwen3.5 不同，这里故意不提供 resolve_finalize_prefill_chunk() 自动压小
// prefill chunk 的实现；Qwen3.8 把用户设置（默认 2048）当作上限，超出时直接报错。
inline constexpr std::size_t k_decode_arena_bytes = std::size_t{32} << 20;
inline constexpr std::size_t k_runtime_slack_bytes = std::size_t{32} << 20;
inline constexpr int k_max_prefill_chunk_tokens = 8192;
inline constexpr int k_min_prefill_chunk_tokens = 32;
inline constexpr int k_wide_verify_rows_reserve = 128;
inline constexpr int k_wide_head_rows_reserve = 8;

struct FinalizeReserveInput {
    ModelConfig model{};
    kv::Format kv_fmt = kv::Format::fp8;
    int max_ctx_tokens = 0;
    int prefill_chunk_tokens = 2048;
    int num_taps = 0;
    bool enable_spec = false;
    bool native_mtp = false;
    bool wide_suffix = false;
    bool use_cuda_graphs = true;
    std::size_t measured_prefill_scratch_bytes = 0;
};

std::size_t estimate_main_kv_bytes(const ModelConfig& model, kv::Format kv_fmt,
                                   int max_ctx_tokens) noexcept;
std::size_t estimate_mtp_kv_bytes(const ModelConfig& model, int max_ctx_tokens) noexcept;
std::size_t estimate_taps_prompt_bytes(const FinalizeReserveInput& in) noexcept;
std::size_t estimate_prefill_scratch_bytes(int chunk_tokens,
                                          const ModelConfig& model) noexcept;
std::size_t estimate_fixed_post_load_bytes(const FinalizeReserveInput& in) noexcept;
std::size_t estimate_non_prefill_reserve_bytes(const FinalizeReserveInput& in) noexcept;
std::size_t estimate_finalize_reserve_bytes(const FinalizeReserveInput& in) noexcept;

}  // namespace seppia::models::qwen38
