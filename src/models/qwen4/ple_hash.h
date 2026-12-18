#pragma once

#include "kernels/common/tree_spec.h"
#include "models/qwen4/ple.h"

#include <cstdint>
#include <span>

namespace seppia::models::qwen4 {

// Shared n-gram mixing for host/direct PLE lookup. `parent == nullptr` reproduces the
// linear (decode/prefill) walk; a tree parent array walks ancestors for tree verification.
inline uint64_t ple_mix(const PleParams& params, const int32_t* tokens, int node,
                        const int8_t* parent, const int32_t* prev, int n_prev) noexcept {
    const int n_gram = params.ngram_size;
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    int64_t ctx[k_max_ple_ngram] = {};
    const int32_t first = tokens[node];
    ctx[0] = first >= 0 ? static_cast<int64_t>(first) : static_cast<int64_t>(fallback_tok);
    bool cut = false;
    int cur = node;
    int prev_left = n_prev;
    for (int s = 1; s < n_gram; ++s) {
        int32_t t = -1;
        if (!cut) {
            if (cur >= 0) cur = parent != nullptr ? static_cast<int>(parent[cur]) : cur - 1;
            if (cur >= 0) {
                t = tokens[cur];
            } else if (prev != nullptr && prev_left > 0) {
                t = prev[--prev_left];
            }
        }
        if (cut || t < 0 || t == eos) {
            cut = true;
            ctx[s] = eos;
        } else {
            ctx[s] = t;
        }
    }
    uint64_t mixed = static_cast<uint64_t>(ctx[0]) * params.multipliers[0];
    for (int n = 2; n <= n_gram; ++n) {
        mixed ^= static_cast<uint64_t>(ctx[n - 1]) * params.multipliers[n - 1];
    }
    return mixed;
}

inline void hash_node_rows(const PleParams& params, const int32_t* tokens, int node,
                           const int8_t* parent, const int32_t* prev, int n_prev,
                           int32_t* out_rows) noexcept {
    const uint64_t mixed = ple_mix(params, tokens, node, parent, prev, n_prev);
    const int n_gram = params.ngram_size;
    const int per_gram = params.heads_per_ngram;
    for (int n = 2; n <= n_gram; ++n) {
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h = base + g;
            const uint64_t row =
                (mixed % params.head_vocab_sizes[static_cast<std::size_t>(h)]) +
                params.head_offsets[static_cast<std::size_t>(h)];
            out_rows[h] = static_cast<int32_t>(row);
        }
    }
}

inline void hash_tokens_tree(const PleParams& params, const int32_t* tokens, int n_nodes,
                             const int8_t* parent, std::span<const int32_t> prev_tokens,
                             std::span<int32_t> out_rows) noexcept {
    const int n_heads = params.n_heads;
    const int n_prev = static_cast<int>(prev_tokens.size());
    const int32_t* const prev = n_prev > 0 ? prev_tokens.data() : nullptr;
    for (int i = 0; i < n_nodes; ++i) {
        hash_node_rows(params, tokens, i, parent, prev, n_prev,
                       out_rows.data() + static_cast<std::size_t>(i) * n_heads);
    }
}

inline bool valid_ple_tree(const kernels::TreeSpec& tree, int32_t vocab_size) noexcept {
    if (tree.num_nodes <= 0 || tree.num_nodes > kernels::k_max_tree_nodes) return false;
    const int n = tree.num_nodes;
    if (tree.tokens[0] < 0 || tree.tokens[0] >= vocab_size) return false;
    if (tree.parent[0] >= 0) return false;
    for (int i = 1; i < n; ++i) {
        if (tree.tokens[i] < 0 || tree.tokens[i] >= vocab_size) return false;
        const int p = static_cast<int>(tree.parent[i]);
        if (p < 0 || p >= i) return false;
    }
    return true;
}

}  // namespace seppia::models::qwen4