#pragma once

#include <cstdint>
#include <vector>

namespace seppia::models::qwen38 {

struct VisionPromptImageInput {
    int token_pos = 0;
    int width_px = 0;
    int height_px = 0;
};

struct VisionPromptImageSpan {
    int token_pos = 0;  // first placeholder token index
    int token_end = 0;  // one past last placeholder token index
    int nx = 0;         // merged grid columns (width / 32)
    int ny = 0;         // merged grid rows (height / 32)
    int n_tokens = 0;   // nx * ny

    int token_count() const noexcept { return n_tokens; }
};

struct VisionPromptPlan {
    std::vector<int32_t> mrope_thw;  // 3 entries (T, H, W) per prompt token
    std::vector<VisionPromptImageSpan> images;
    int image_tokens = 0;
    int64_t rope_pos_delta = 0;  // final m-RoPE position cursor - prompt token count
};

// Build deterministic Qwen3-VL style M-RoPE positions for static images:
//   - text tokens advance [p, p, p] one step at a time;
//   - an image of merged grid ny x nx occupies nx*ny tokens with
//     [p, p + j/nx, p + j%nx], then the cursor jumps by max(nx, ny).
// Images must be sorted by token_pos and must not overlap each other or the prompt.
// Throws std::invalid_argument when a span is invalid/overlapping/out of range.
VisionPromptPlan plan_vision_prompt(int prompt_tokens,
                                    const std::vector<VisionPromptImageInput>& images);

// Rows (relative to the start of [chunk_start, chunk_start + chunk_len)) that
// belong to image placeholders, in ascending order. Used to stage the matching
// slice of concatenated image embeddings into each prefill chunk.
std::vector<int32_t> vision_chunk_rows(const VisionPromptPlan& plan, int chunk_start,
                                       int chunk_len);

}  // namespace seppia::models::qwen38