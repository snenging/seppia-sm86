#pragma once

#include "core/os.h"

#include <algorithm>

namespace seppia::models {

// RTX 3080 (sm86) branch switches. All default to upstream/v0.7.0 behavior unless noted.

// 0 = legacy head selection; 1 = prefer s8tc q6k for m>1; 2 = also use s8tc argmax for
// greedy/top_k=1 and skip the pruned unembed table (saves ~311 MiB VRAM).
inline int sm86_head_s8tc_mode() noexcept {
    static const int mode = std::clamp(env::integer_or("SEPPIA_SM86_HEAD_S8TC", 0), 0, 2);
    return mode;
}

// Keep the DFlash2 tree wide window across non-wide rounds and decouple the wide-draft
// threshold from explicit --draft-tokens values below k_wide_min_draft_tokens.
inline bool sm86_dflash2_wide_keep_enabled() noexcept {
    static const bool enabled = env::flag("SEPPIA_SM86_DFLASH2_WIDE_KEEP").value_or(false);
    return enabled;
}

// Balanced chunk splitting for Qwen4 chunked prefill (avoids tiny tail chunks).
inline bool sm86_balanced_prefill_chunks_enabled() noexcept {
    static const bool enabled =
        env::flag("SEPPIA_SM86_BALANCED_PREFILL_CHUNKS").value_or(false);
    return enabled;
}

// Direct-PLE dflash2 tree verification (needs tree-spec D2H + per-node PLE staging).
// Default off; enable with SEPPIA_SM86_DIRECT_PLE_TREE=1 to A/B against chain verify.
inline bool sm86_direct_ple_tree_enabled() noexcept {
    static const bool enabled = env::flag("SEPPIA_SM86_DIRECT_PLE_TREE").value_or(false);
    return enabled;
}

// Persistent per-full-layer BF16 K/V unpack cache for chunked SealKV prompt prefill.
inline bool sm86_prefill_unpack_cache_enabled() noexcept {
    static const bool enabled = env::flag("SEPPIA_SM86_PREFILL_UNPACK_CACHE").value_or(false);
    return enabled;
}

inline int sm86_prefill_unpack_headroom_mb() noexcept {
    static const int mb = std::clamp(env::integer_or("SEPPIA_SM86_PREFILL_UNPACK_HEADROOM_MB", 256), 0, 8192);
    return mb;
}

}  // namespace seppia::models