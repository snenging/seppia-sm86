#include "models/inkling2/probe.h"

#include "models/common/probe_helpers.h"
#include "models/inkling2/prompt_format.h"

namespace seppia::models::inkling2 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("inkling") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::inkling2_mini(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    cfg.loop_start = json_int(view.text, "loop_start", cfg.loop_start);
    cfg.loop_end = json_int(view.text, "loop_end", cfg.loop_end);
    cfg.loop_passes = json_int(view.text, "loop_passes", cfg.loop_passes);
}

}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::inkling2,
        .name = "inkling2",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = nullptr,
        .chat_dialect = &chat_dialect,
    };
    return k_family;
}

}
