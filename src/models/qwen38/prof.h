#pragma once

#include <cuda_runtime_api.h>

namespace seppia::models::qwen38 {

enum ProfKind {
    kProfEmbed = 0,
    kProfNorm,
    kProfGdn,
    kProfAttn,
    kProfMlp,
    kProfHead,
    kProfGdnH,
    kProfGdnPrep,
    kProfGdnQkv,
    kProfGdnAb,
    kProfGdnConv,
    kProfGdnScan,
    kProfGdnPost,
    kProfGdnOut,
    kProfMlpH,
    kProfMlpPrep,
    kProfMlpGateUp,
    kProfMlpSwi,
    kProfMlpActH,
    kProfMlpDown,
    kProfAttnProj,
    kProfAttnNorm,
    kProfAttnPos,
    kProfAttnPack,
    kProfAttnCore,
    kProfAttnOut,
    kProfKinds
};

// Debug-only per-stage timing (enabled with QWEN38_PROFILE=1). No-ops otherwise.
void prof_begin(cudaStream_t stream);
void prof_end(int kind, cudaStream_t stream);
void prof_flush(const char* label, cudaStream_t stream);

}  // namespace seppia::models::qwen38
