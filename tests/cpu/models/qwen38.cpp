#include "models/qwen38/prefix_cache.h"
#include "models/qwen38/prompt.h"
#include "models/qwen38/vision_prompt.h"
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

void test_vision_prompt_mrope_single_and_two_images() {
    // Single 64x64 image (2x2 merged grid = 4 tokens) at token 3 of a 10-token prompt.
    {
        const auto plan = models::qwen38::plan_vision_prompt(
            10, {{3, 64, 64}});
        SEPPIA_TEST_CHECK(plan.images.size() == 1);
        SEPPIA_TEST_CHECK(plan.images[0].nx == 2 && plan.images[0].ny == 2);
        SEPPIA_TEST_CHECK(plan.images[0].n_tokens == 4);
        SEPPIA_TEST_CHECK(plan.image_tokens == 4);
        SEPPIA_TEST_CHECK(plan.rope_pos_delta == -2);
        const std::vector<int32_t> expected = {
            // text tokens 0..2
            0, 0, 0, 1, 1, 1, 2, 2, 2,
            // image tokens 3..6: [p, p + j/nx, p + j%nx] with p=3
            3, 3, 3, 3, 3, 4, 3, 4, 3, 3, 4, 4,
            // text tokens 7..9 continue from p=5
            5, 5, 5, 6, 6, 6, 7, 7, 7,
        };
        SEPPIA_TEST_CHECK(plan.mrope_thw == expected);

        // Chunk boundaries split the image and the trailing text.
        const auto c0 = models::qwen38::vision_chunk_rows(plan, 0, 4);  // tokens 0..3
        const auto c1 = models::qwen38::vision_chunk_rows(plan, 4, 3);  // tokens 4..6
        const auto c2 = models::qwen38::vision_chunk_rows(plan, 7, 3);  // tokens 7..9
        SEPPIA_TEST_CHECK(c0 == std::vector<int32_t>({3}));
        SEPPIA_TEST_CHECK(c1 == std::vector<int32_t>({0, 1, 2}));
        SEPPIA_TEST_CHECK(c2.empty());
    }

    // Two images: 64x64 at token 2 (4 tokens) and 32x64 at token 8 (nx=1, ny=2 -> 2 tokens).
    {
        const auto plan = models::qwen38::plan_vision_prompt(
            14, {{2, 64, 64}, {8, 32, 64}});
        SEPPIA_TEST_CHECK(plan.images.size() == 2);
        SEPPIA_TEST_CHECK(plan.images[0].token_pos == 2 && plan.images[0].token_end == 6);
        SEPPIA_TEST_CHECK(plan.images[1].token_pos == 8 && plan.images[1].token_end == 10);
        SEPPIA_TEST_CHECK(plan.images[1].nx == 1 && plan.images[1].ny == 2);
        SEPPIA_TEST_CHECK(plan.image_tokens == 6);
        const std::vector<int32_t> expected = {
            0, 0, 0, 1, 1, 1,
            // image 1 at p=2, nx=2
            2, 2, 2, 2, 2, 3, 2, 3, 2, 2, 3, 3,
            // text tokens 6..7 after cursor += max(2,2) -> p=4,5
            4, 4, 4, 5, 5, 5,
            // image 2 at p=6, nx=1, ny=2; cursor += 2 -> 8
            6, 6, 6, 6, 7, 6,
            // text tokens 10..13
            8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11,
        };
        SEPPIA_TEST_CHECK(plan.mrope_thw == expected);
        SEPPIA_TEST_CHECK(plan.rope_pos_delta == -2);
        SEPPIA_TEST_CHECK(models::qwen38::vision_chunk_rows(plan, 0, 5) ==
                           std::vector<int32_t>({2, 3, 4}));
        SEPPIA_TEST_CHECK(models::qwen38::vision_chunk_rows(plan, 5, 7) ==
                           std::vector<int32_t>({0, 3, 4}));
        SEPPIA_TEST_CHECK(models::qwen38::vision_chunk_rows(plan, 12, 2).empty());
    }

    bool threw = false;
    try {
        (void)models::qwen38::plan_vision_prompt(10, {{3, 64, 64}, {5, 64, 64}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
    threw = false;
    try {
        (void)models::qwen38::plan_vision_prompt(10, {{8, 64, 64}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

void test_prefix_reuse_plan() {
    using models::qwen38::plan_prefix_reuse;
    const std::vector<int32_t> cached = {1, 2, 3, 4};
    // Disabled / empty cache never reuses.
    SEPPIA_TEST_CHECK(!plan_prefix_reuse(cached, cached, false).hit());
    SEPPIA_TEST_CHECK(!plan_prefix_reuse({}, cached, true).hit());
    // Shorter prompt cannot rewind recurrent state to a shorter prefix.
    const std::vector<int32_t> shorter = {1, 2, 3};
    SEPPIA_TEST_CHECK(!plan_prefix_reuse(cached, shorter, true).hit());
    // A mismatch anywhere in the cached prefix invalidates the whole reuse.
    const std::vector<int32_t> mismatch = {1, 2, 9, 4, 5};
    SEPPIA_TEST_CHECK(!plan_prefix_reuse(cached, mismatch, true).hit());
    // Extension of the cached prefix reuses exactly the cached length.
    const std::vector<int32_t> extension = {1, 2, 3, 4, 5, 6};
    const auto ext = plan_prefix_reuse(cached, extension, true);
    SEPPIA_TEST_CHECK(ext.hit() && ext.reuse_tokens == 4 && !ext.exact);
    // Identical prompt is an exact hit (uses cached end-of-prefix logits).
    const auto exact = plan_prefix_reuse(cached, cached, true);
    SEPPIA_TEST_CHECK(exact.hit() && exact.reuse_tokens == 4 && exact.exact);
}

}  // namespace

int main() {
    test_effort_policy_and_strict_template();
    test_fallback_template_accepts_policy_outputs();
    test_vision_prompt_mrope_single_and_two_images();
    test_prefix_reuse_plan();
    return 0;
}