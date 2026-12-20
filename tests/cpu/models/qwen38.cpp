#include "models/qwen38/prompt.h"
#include "test_chat_format.h"
#include "test_support.h"

#include <array>
#include <string>
#include <string_view>

namespace {

using namespace seppia;
using Json = nlohmann::json;

constexpr std::array<std::string_view, 10> k_qwen38_specials = {
    models::qwen38::k_endoftext,
    models::qwen38::k_im_start,
    models::qwen38::k_im_end,
    models::qwen38::k_think_open,
    models::qwen38::k_think_close,
    models::qwen38::k_tool_open,
    models::qwen38::k_tool_close,
    models::qwen38::k_vision_start,
    models::qwen38::k_image_pad,
    models::qwen38::k_vision_end,
};

// Mirrors the validation block embedded in the Qwen3.8-27B GGUF template.
inline constexpr std::string_view k_strict_qwen38_template = R"jinja(
{%- if enable_thinking is undefined or enable_thinking is true -%}
{%- set e = reasoning_effort | default('xhigh') -%}
{%- if e not in ('xhigh', 'medium', 'low') -%}
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') -}}
{%- endif -%}
{{- 'Reasoning effort is set to ' + e + '.\n' -}}
{%- else -%}
{{- 'Thinking disabled.\n' -}}
{%- endif -%}
{{- '<|im_start|>user\n' + messages[0].content + '<|im_end|>\n<|im_start|>assistant\n' -}}
)jinja";

std::string render_with_template(const text::ChatFormat& fmt, const text::ChatOptions& opts) {
    const Json messages = Json::array({{{"role", "user"}, {"content", "hi"}}});
    return fmt.render(messages, Json(), opts).text;
}

void test_effort_policy_and_strict_template() {
    const text::ChatFormat fmt = test::make_chat_format(
        k_qwen38_specials, k_strict_qwen38_template, models::qwen38::chat_dialect());

    // Default (omitted reasoning_effort, thinking on) must not emit the
    // unsupported "high" value that Qwen3.8's embedded template rejects.
    {
        text::ChatOptions opts;
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(text.find("Reasoning effort is set to xhigh.") != std::string::npos);
    }
    {
        text::ChatOptions opts;
        opts.reasoning_effort = "low";
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(text.find("Reasoning effort is set to low.") != std::string::npos);
    }
    {
        text::ChatOptions opts;
        opts.reasoning_effort = "medium";
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(text.find("Reasoning effort is set to medium.") != std::string::npos);
    }
    {
        text::ChatOptions opts;
        opts.reasoning_effort = "high";
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(text.find("Reasoning effort is set to xhigh.") != std::string::npos);
    }
    {
        text::ChatOptions opts;
        opts.reasoning_effort = 0.9;
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(text.find("Reasoning effort is set to xhigh.") != std::string::npos);
    }
    {
        text::ChatOptions opts;
        opts.reasoning_effort = "off";
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(text.find("Thinking disabled.") != std::string::npos);
    }
    {
        text::ChatOptions opts;
        opts.enable_thinking = false;
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(text.find("Thinking disabled.") != std::string::npos);
    }
}

void test_fallback_template_accepts_policy_outputs() {
    const text::ChatFormat fmt = test::make_chat_format(
        k_qwen38_specials, models::qwen38::chat_dialect().fallback_template,
        models::qwen38::chat_dialect());
    for (const char* effort : {"xhigh", "medium", "low", "high", "off"}) {
        text::ChatOptions opts;
        opts.reasoning_effort = effort;
        if (std::string_view(effort) == "off") opts.enable_thinking = false;
        const std::string text = render_with_template(fmt, opts);
        SEPPIA_TEST_CHECK(!text.empty());
    }
    text::ChatOptions def;
    const std::string text = render_with_template(fmt, def);
    SEPPIA_TEST_CHECK(text.find("Reasoning effort is set to xhigh.") != std::string::npos);
}

}  // namespace

int main() {
    test_effort_policy_and_strict_template();
    test_fallback_template_accepts_policy_outputs();
    return 0;
}