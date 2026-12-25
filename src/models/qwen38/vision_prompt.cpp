#include "models/qwen38/vision_prompt.h"

#include "models/common/vision/kernels.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace seppia::models::qwen38 {

VisionPromptPlan plan_vision_prompt(int prompt_tokens,
                                    const std::vector<VisionPromptImageInput>& images) {
    if (prompt_tokens <= 0) {
        throw std::invalid_argument("qwen38::plan_vision_prompt: invalid prompt token count");
    }
    VisionPromptPlan plan;
    plan.mrope_thw.assign(static_cast<std::size_t>(prompt_tokens) * 3u, 0);
    std::size_t img_idx = 0;
    int p = 0;
    for (int c_pos = 0; c_pos < prompt_tokens;) {
        if (img_idx < images.size() && c_pos == images[img_idx].token_pos) {
            const VisionPromptImageInput& im = images[img_idx];
            const int ny = (im.height_px + vision_kernels::k_tile_px - 1) / vision_kernels::k_tile_px;
            const int nx = (im.width_px + vision_kernels::k_tile_px - 1) / vision_kernels::k_tile_px;
            const int n_im = ny * nx;
            if (im.height_px <= 0 || im.width_px <= 0 || n_im <= 0 ||
                c_pos + n_im > prompt_tokens) {
                throw std::invalid_argument(
                    "qwen38::plan_vision_prompt: invalid image span or image data");
            }
            for (int j = 0; j < n_im; ++j) {
                const std::size_t o = static_cast<std::size_t>(c_pos + j) * 3u;
                plan.mrope_thw[o + 0] = p;
                plan.mrope_thw[o + 1] = p + j / nx;
                plan.mrope_thw[o + 2] = p + j % nx;
            }
            plan.images.push_back(VisionPromptImageSpan{c_pos, c_pos + n_im, nx, ny, n_im});
            plan.image_tokens += n_im;
            ++img_idx;
            c_pos += n_im;
            p += std::max(nx, ny);
        } else {
            const std::size_t o = static_cast<std::size_t>(c_pos) * 3u;
            plan.mrope_thw[o + 0] = p;
            plan.mrope_thw[o + 1] = p;
            plan.mrope_thw[o + 2] = p;
            ++p;
            ++c_pos;
        }
    }
    if (img_idx != images.size()) {
        throw std::invalid_argument(
            "qwen38::plan_vision_prompt: image token positions are overlapping or out of range");
    }
    plan.rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(prompt_tokens);
    return plan;
}

std::vector<int32_t> vision_chunk_rows(const VisionPromptPlan& plan, int chunk_start,
                                       int chunk_len) {
    if (chunk_start < 0 || chunk_len <= 0) {
        throw std::invalid_argument("qwen38::vision_chunk_rows: invalid chunk range");
    }
    const int chunk_end = chunk_start + chunk_len;
    std::vector<int32_t> rows;
    for (const VisionPromptImageSpan& span : plan.images) {
        const int lo = std::max(span.token_pos, chunk_start);
        const int hi = std::min(span.token_end, chunk_end);
        if (lo >= hi) continue;
        rows.reserve(rows.size() + static_cast<std::size_t>(hi - lo));
        for (int t = lo; t < hi; ++t) rows.push_back(t - chunk_start);
    }
    return rows;
}

}  // namespace seppia::models::qwen38