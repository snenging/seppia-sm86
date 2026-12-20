#include "models/qwen38/prompt.h"

#include "models/qwen4/prompt.h"

namespace seppia::models::qwen38 {

const text::ChatDialect& chat_dialect() noexcept {
    static const text::ChatDialect k_dialect = [] {
        text::ChatDialect d = qwen4::chat_dialect();
        d.effort_policy = text::EffortPolicy::three_tier_xhigh_medium_low;
        return d;
    }();
    return k_dialect;
}

}