#pragma once

#include "text/chat.h"

#include <cstdint>
#include <string_view>

namespace seppia::models::qwen38 {

inline constexpr std::string_view k_im_start = "<|im_start|>";
inline constexpr std::string_view k_im_end = "<|im_end|>";
inline constexpr std::string_view k_endoftext = "<|endoftext|>";
inline constexpr std::string_view k_think_open = "<think>";
inline constexpr std::string_view k_think_close = "</think>";
inline constexpr std::string_view k_tool_open = "<tool_call>";
inline constexpr std::string_view k_tool_close = "</tool_call>";
inline constexpr std::string_view k_vision_start = "<|vision_start|>";
inline constexpr std::string_view k_image_pad = "<|image_pad|>";
inline constexpr std::string_view k_vision_end = "<|vision_end|>";
inline constexpr int32_t k_image_placeholder_token_id = 248056;

// Qwen3.8 ships with its own GGUF chat template (xhigh / medium / low, default
// xhigh). The dialect reuses Qwen4's ChatML framing/grammar layout but maps
// effort levels onto Qwen3.8's three tiers so serve defaults never emit the
// unsupported "high" value.
const text::ChatDialect& chat_dialect() noexcept;

}