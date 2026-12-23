#include "models/qwen38/probe.h"

#include "models/common/probe.h"
#include "models/qwen38/arch.h"
#include "models/qwen38/prompt.h"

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

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::qwen38,
        .name = "qwen38",
        .matches_arch = &matches_arch,
        .default_config = &default_cfg,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .caps =
            FamilyCaps{
                .default_drafter = draft::Kind::mtp,
                .default_drafter_requires_mtp = true,
                .supports_peer_vram_experts = false,
                .supports_ablation = false,
                .supports_vision_resident = true,
                .max_verify_nodes = 16,
            },
    };
    return k_family;
}

}  // namespace seppia::models::qwen38
