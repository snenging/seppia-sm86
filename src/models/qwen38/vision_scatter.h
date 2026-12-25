#pragma once

#include "core/cuda_check.h"
#include "core/stream.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen38 {

// Copy staged image embeddings into their placeholder rows of the prefill hidden
// buffer. Consecutive rows are grouped into a single async D2D memcpy.
inline void scatter_vision_embeddings(uint16_t* hidden, int hidden_dim,
                                      const uint16_t* vis_embeds,
                                      const int32_t* vis_rows, int vis_count, int tokens,
                                      Stream stream) {
    if (hidden == nullptr || vis_embeds == nullptr || vis_rows == nullptr || vis_count <= 0 ||
        hidden_dim <= 0) {
        return;
    }
    const std::size_t row_b = static_cast<std::size_t>(hidden_dim) * sizeof(uint16_t);
    int i = 0;
    while (i < vis_count) {
        const int dst_start = vis_rows[i];
        int run = 1;
        while (i + run < vis_count && vis_rows[i + run] == dst_start + run) ++run;
        if (dst_start >= 0 && dst_start + run <= tokens) {
            CUDA_CHECK(cudaMemcpyAsync(
                hidden + static_cast<std::size_t>(dst_start) * static_cast<std::size_t>(hidden_dim),
                vis_embeds + static_cast<std::size_t>(i) * static_cast<std::size_t>(hidden_dim),
                static_cast<std::size_t>(run) * row_b, cudaMemcpyDeviceToDevice, stream));
        }
        i += run;
    }
}

}  // namespace seppia::models::qwen38