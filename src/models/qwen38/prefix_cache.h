#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace seppia::models::qwen38 {

struct PrefixReusePlan {
    int reuse_tokens = 0;
    bool exact = false;

    bool hit() const noexcept { return reuse_tokens > 0; }
};

// Qwen3.8 keeps one live GDN/KV state, so reuse is only valid when the whole cached
// token prefix still matches the head of the incoming prompt. Reusing a shorter prefix
// would require rewinding recurrent state and is intentionally rejected.
inline PrefixReusePlan plan_prefix_reuse(std::span<const int32_t> cached_prefix,
                                         std::span<const int32_t> prompt, bool enabled) noexcept {
    if (!enabled || cached_prefix.empty() || prompt.size() < cached_prefix.size()) {
        return {};
    }
    if (!std::equal(cached_prefix.begin(), cached_prefix.end(), prompt.begin())) {
        return {};
    }
    return PrefixReusePlan{static_cast<int>(cached_prefix.size()),
                           prompt.size() == cached_prefix.size()};
}

}  // namespace seppia::models::qwen38