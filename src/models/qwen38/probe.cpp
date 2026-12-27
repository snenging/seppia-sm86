#include "models/qwen38/probe.h"

#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "models/common/dflash2_config.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/vision/probe.h"
#include "models/qwen38/arch.h"
#include "models/qwen38/prompt.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>

namespace seppia::models::qwen38 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    if (lower_arch.find("moe") != std::string_view::npos) return false;
    return lower_arch.find("qwen35") != std::string_view::npos ||
           lower_arch.find("qwen3_5") != std::string_view::npos ||
           lower_arch.find("qwen38") != std::string_view::npos;
}

ModelConfig default_cfg() noexcept { return default_config(); }

draft::Kind drafter_for_path(const std::filesystem::path& path) {
    return dflash2::is_dflash2_checkpoint(path) ? draft::Kind::dflash2 : draft::Kind::none;
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& text = view.text;
    cfg.experts = 0;
    cfg.top_k = 0;
    cfg.shared_inter_size = 0;
    cfg.hc_count = 1;
    cfg.hc_lowrank = 0;
    cfg.ple_layer_idx = -1;
    cfg.ple_embed_dim = 0;
    cfg.has_vision = true;
    cfg.has_mtp = false;
    cfg.inter_size = json_int(text, "intermediate_size", cfg.inter_size);
    cfg.full_attn_interval = json_int(text, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = json_int(text, "linear_num_key_heads", cfg.gdn_k_heads);
    cfg.gdn_v_heads = json_int(text, "linear_num_value_heads", cfg.gdn_v_heads);
    cfg.gdn_head_dim = json_int(text, "linear_key_head_dim", cfg.gdn_head_dim);
    cfg.gdn_conv_k = json_int(text, "linear_conv_kernel_dim", cfg.gdn_conv_k);
    if (const auto it = text.find("layer_types");
        it != text.end() && it->is_array() && !it->empty()) {
        int full = 0;
        for (const auto& lt : *it) {
            if (lt.is_string() && lt.get<std::string>() == "full_attention") ++full;
        }
        if (full > 0) {
            cfg.full_attn_interval = cfg.num_layers > 0 && (cfg.num_layers % full) == 0
                                         ? cfg.num_layers / full
                                         : 0;
        }
    }
    finalize_standard_transformer(&view, cfg);
    cfg.sliding_visits = 0;
    cfg.sliding_window = 0;
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", 0);
    if (nextn > 0 && cfg.num_layers > nextn) cfg.num_layers -= nextn;
    cfg.experts = 0;
    cfg.top_k = 0;
    cfg.shared_inter_size = 0;
    cfg.hc_count = 1;
    cfg.hc_lowrank = 0;
    cfg.ple_layer_idx = -1;
    cfg.ple_embed_dim = 0;
    cfg.has_vision = true;
    cfg.has_mtp = false;
    cfg.inter_size = gguf_int(file, pfx, "feed_forward_length", cfg.inter_size);
    cfg.full_attn_interval = gguf_int(file, pfx, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = gguf_int(file, pfx, "ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_v_heads = gguf_int(file, pfx, "ssm.time_step_rank", cfg.gdn_v_heads);
    cfg.gdn_head_dim = gguf_int(file, pfx, "ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_conv_k = gguf_int(file, pfx, "ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.rotary_dim = gguf_int(file, pfx, "rope.dimension_count", cfg.rotary_dim);
    // Native context limit; keep the config value but cap text context at 262K for now.
    finalize_standard_transformer(nullptr, cfg);
    cfg.sliding_visits = 0;
    cfg.sliding_window = 0;
}

}  // namespace

std::size_t estimate_main_kv_bytes(const ModelConfig& model, kv::Format kv_fmt,
                                   int max_ctx_tokens) noexcept {
    const kv::Format fmt = resolve_kv_format(kv_fmt);
    const std::size_t visits = static_cast<std::size_t>(std::max(0, model.full_visits));
    std::size_t total = kv::fixed_bytes(fmt, model);
    if (max_ctx_tokens <= 0 || visits == 0) return total;
    const std::size_t kb = kernels::attn::gqa_k_bytes(fmt, max_ctx_tokens, model.kv_heads,
                                                      model.head_dim);
    const std::size_t vb = kernels::attn::gqa_v_bytes(fmt, max_ctx_tokens, model.kv_heads,
                                                      model.head_dim);
    const std::size_t ab = kernels::attn::gqa_aux_bytes(fmt, max_ctx_tokens, model.kv_heads,
                                                        model.head_dim);
    return total + visits * (std::max<std::size_t>(kb, 256) +
                             std::max<std::size_t>(vb + ab, 256));
}

std::size_t estimate_mtp_kv_bytes(const ModelConfig& model, int max_ctx_tokens) noexcept {
    const int tokens = std::max(0, max_ctx_tokens) + 16;
    const std::size_t kb =
        kernels::attn::gqa_k_bytes(kv::Format::bf16, tokens, model.kv_heads, model.head_dim);
    const std::size_t vb =
        kernels::attn::gqa_v_bytes(kv::Format::bf16, tokens, model.kv_heads, model.head_dim);
    return std::max<std::size_t>(kb, 256) + std::max<std::size_t>(vb, 256);
}

std::size_t estimate_taps_prompt_bytes(const FinalizeReserveInput& in) noexcept {
    if (!in.enable_spec || in.num_taps <= 0) return 0;
    const int chunk = std::clamp(in.prefill_chunk_tokens, k_min_prefill_chunk_tokens,
                                 k_max_prefill_chunk_tokens);
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, in.model.hidden));
    return static_cast<std::size_t>(chunk) * static_cast<std::size_t>(in.num_taps) * hidden *
           sizeof(uint16_t);
}

std::size_t estimate_prefill_scratch_bytes(int chunk_tokens,
                                          const ModelConfig& model) noexcept {
    const int chunk = std::clamp(chunk_tokens, k_min_prefill_chunk_tokens,
                                 k_max_prefill_chunk_tokens);
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, model.hidden));
    // Empirical Qwen3.8 high-water mark (nn::Ctx::measure): 288 MiB @1024, 480 MiB @2048.
    const std::size_t estimate =
        (std::size_t{96} << 20) + static_cast<std::size_t>(chunk) * hidden * 38u;
    return math::align_up(estimate, std::size_t{16} << 20);
}

std::size_t estimate_fixed_post_load_bytes(const FinalizeReserveInput& in) noexcept {
    const ModelConfig& m = in.model;
    const std::size_t hidden = static_cast<std::size_t>(std::max(1, m.hidden));
    const std::size_t vocab = static_cast<std::size_t>(std::max(0, m.vocab_size));
    const int chunk = std::clamp(in.prefill_chunk_tokens, k_min_prefill_chunk_tokens,
                                 k_max_prefill_chunk_tokens);
    std::size_t total = 0;
    const auto add = [&](std::size_t bytes) noexcept { total += bytes; };

    add(static_cast<std::size_t>(chunk) * sizeof(int32_t));          // dev_tokens_
    add(2 * vocab * sizeof(float));                                  // dev_logits_ + prefix_logits_
    add(3 * 64);                                                     // out/pos/rope 小缓冲
    const auto hw = kernels::head::workspace_bytes(kernels::head::k_fast_max_rows);
    add(hw.scratch_bytes + hw.counter_bytes);                        // spec_head_scratch/counters
    add(kernels::dense::q8_workspace_bytes());                       // q8_workspace_ (caller-owned)
    // 与 models/common/sampler.h 的 penalty_dev_bytes() 同口径；probe.cpp 是 host-only 编译单元，
    // 不能直接 include 含 CUDA 头文件的 sampler.h。
    constexpr int k_penalty_chunk_tokens = 1024;
    constexpr std::size_t k_penalty_align = 256;
    constexpr int k_penalty_max_logit_bias = 1024;
    add(math::align_up(vocab * sizeof(uint32_t), k_penalty_align) +
        math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                       k_penalty_align) +
        math::align_up(static_cast<std::size_t>(k_penalty_max_logit_bias) * sizeof(int32_t),
                       k_penalty_align) +
        math::align_up(static_cast<std::size_t>(k_penalty_max_logit_bias) * sizeof(float),
                       k_penalty_align));
    add(static_cast<std::size_t>(kernels::head::bitmask_stride_words(static_cast<int>(vocab))) *
        sizeof(uint32_t));

    if (in.enable_spec) {
        const int verify_rows = in.wide_suffix ? k_wide_verify_rows_reserve : 8;
        const int taps = std::max(1, in.num_taps);
        add(static_cast<std::size_t>(verify_rows) * static_cast<std::size_t>(taps) * hidden *
            sizeof(uint16_t));                                       // taps_verify_dev_
        add(static_cast<std::size_t>(k_wide_head_rows_reserve) * vocab * sizeof(float));
        if (in.wide_suffix) add(static_cast<std::size_t>(k_wide_verify_rows_reserve) * hidden *
                                sizeof(uint16_t));                   // verify_hidden_dev_

        const std::size_t kh = static_cast<std::size_t>(std::max(0, m.gdn_k_heads));
        const std::size_t vh = static_cast<std::size_t>(std::max(0, m.gdn_v_heads));
        const std::size_t hd = static_cast<std::size_t>(std::max(0, m.gdn_head_dim));
        const std::size_t qkv_dim = 2 * kh * hd + vh * hd;
        const std::size_t gdn_layers = static_cast<std::size_t>(
            std::max(0, m.num_layers - m.full_visits));
        add(static_cast<std::size_t>(8) * gdn_layers *
            (qkv_dim + 2 * vh) * sizeof(uint16_t));                  // gdn_stash_*
        add(static_cast<std::size_t>(k_wide_verify_rows_reserve) * qkv_dim * sizeof(uint16_t) +
            static_cast<std::size_t>(k_wide_verify_rows_reserve) * vh * hd * sizeof(uint16_t) +
            static_cast<std::size_t>(k_wide_verify_rows_reserve) * vh * sizeof(float) * 2 + 4096);
        if (in.wide_suffix) {
            add(static_cast<std::size_t>(k_wide_verify_rows_reserve) * qkv_dim * sizeof(uint16_t) +
                2 * static_cast<std::size_t>(k_wide_verify_rows_reserve) * vh * sizeof(uint16_t));
        }
    }
    if (in.native_mtp) {
        add(static_cast<std::size_t>(chunk) * hidden * sizeof(uint16_t));
        add(3 * hidden * sizeof(uint16_t));
        add(static_cast<std::size_t>(std::max({chunk, 64, k_wide_verify_rows_reserve})) *
            sizeof(int32_t));
        add(64);
        add(static_cast<std::size_t>(std::min<int>(16384, static_cast<int>(vocab))) *
            sizeof(int32_t));                                       // MTP shortlist 上界
    }
    return total;
}

std::size_t estimate_non_prefill_reserve_bytes(const FinalizeReserveInput& in) noexcept {
    return estimate_fixed_post_load_bytes(in) + k_runtime_slack_bytes;
}

std::size_t estimate_finalize_reserve_bytes(const FinalizeReserveInput& in) noexcept {
    const std::size_t prefill =
        in.measured_prefill_scratch_bytes > 0
            ? in.measured_prefill_scratch_bytes
            : estimate_prefill_scratch_bytes(in.prefill_chunk_tokens, in.model);
    return estimate_non_prefill_reserve_bytes(in) + estimate_taps_prompt_bytes(in) + prefill;
}

namespace {

gpu::ModelFootprint probe_footprint(const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    if (eff.config.hidden == 0) eff.config = default_config();
    const ModelConfig& cfg = eff.config;
    std::size_t lora_bytes = 0;
    for (const auto& [path, strength] : eff.loras) {
        (void)strength;
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(path, ec);
        if (!ec) lora_bytes += static_cast<std::size_t>(bytes);
    }
    eff.loras.clear();
    // Qwen38 旧实现只按通用稠密权重估算，不展开 LoRA 折叠形状。
    gpu::ModelFootprint fp = probe_standard_footprint(eff);
    fp.lora_stage_bytes = lora_bytes;

    const int chunk = std::clamp(in.profile.prefill_chunk_tokens > 0
                                     ? in.profile.prefill_chunk_tokens
                                     : 2048,
                                 k_min_prefill_chunk_tokens, k_max_prefill_chunk_tokens);
    const bool native_mtp =
        in.has_drafter && in.profile.drafter == draft::Kind::mtp;
    const bool external_draft =
        in.has_drafter && in.profile.drafter != draft::Kind::none &&
        in.profile.drafter != draft::Kind::suffix && !native_mtp;
    const bool has_spec = native_mtp || external_draft;
    const int num_taps = native_mtp ? 1 : (external_draft ? 2 : 0);
    const bool wide_suffix = has_spec;

    FinalizeReserveInput ri{};
    ri.model = cfg;
    ri.kv_fmt = resolve_kv_format(in.profile.precision.kv);
    ri.max_ctx_tokens = in.profile.ctx.tokens > 0 ? in.profile.ctx.tokens : 8192;
    ri.prefill_chunk_tokens = chunk;
    ri.num_taps = num_taps;
    ri.enable_spec = has_spec;
    ri.native_mtp = native_mtp;
    ri.wide_suffix = wide_suffix;
    ri.use_cuda_graphs = true;

    // decode_scratch 覆盖已分配的 decode arena、GDN 状态和 KV 之后的固定缓冲。
    const std::size_t ctx_est = static_cast<std::size_t>(std::clamp(
        ri.max_ctx_tokens, 64, k_native_ctx));
    fp.decode_scratch_bytes =
        k_decode_arena_bytes + gdn_state_bytes(cfg) +
        static_cast<std::size_t>(cfg.gdn_v_heads) * sizeof(int32_t) +
        estimate_fixed_post_load_bytes(ri) + k_runtime_slack_bytes +
        (native_mtp ? estimate_mtp_kv_bytes(cfg, static_cast<int>(ctx_est)) : 0);
    const std::size_t prefill_bytes =
        estimate_prefill_scratch_bytes(chunk, cfg) + estimate_taps_prompt_bytes(ri);
    fp.prefill = {prefill_bytes, prefill_bytes};
    fp.bytes_per_slot_state = 0;
    fp.has_slot_checkpoints = false;
    fp.bytes_per_checkpoint = 0;

    const kv::Format default_kv = resolve_kv_format(in.profile.precision.kv);
    const std::size_t full_layers = static_cast<std::size_t>(std::max(0, cfg.full_visits));
    const int page_tokens = kernels::attn::k_kv_page_tokens;
    fp.default_kv_format = default_kv;
    fp.prefer_default_kv_format = true;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        const kv::Format mapped = resolve_kv_format(fmt);
        fp.kv_fallback[i] = mapped;
        fp.kv_by_format[i] = gpu::KvFormatFootprint::layered(
            page_tokens, full_layers,
            kernels::attn::gqa_k_bytes(mapped, page_tokens, cfg.kv_heads, cfg.head_dim),
            kernels::attn::gqa_v_bytes(mapped, page_tokens, cfg.kv_heads, cfg.head_dim),
            kernels::attn::gqa_aux_bytes(mapped, page_tokens, cfg.kv_heads, cfg.head_dim));
    }
    return fp;
}

}  // namespace

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen38,
        .name = "qwen38",
        .matches_arch = &matches_arch,
        .default_config = &default_cfg,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_footprint,
        .caps =
            FamilyCaps{
                .default_drafter = draft::Kind::mtp,
                .default_drafter_requires_mtp = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .max_verify_nodes = 16,
                // 由 engine/live.cpp 特判分派，不注册通用 registry factory，但 CLI plan 需放行。
                .has_specialized_runtime = true,
            },
        .drafter_for_path = &drafter_for_path,
        .probe_vision = &vision::probe_merger,
    };
    return k_family;
}

}  // namespace seppia::models::qwen38
