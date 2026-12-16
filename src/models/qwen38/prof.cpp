#include "models/qwen38/prof.h"

#include "core/cuda_check.h"
#include "core/log.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace seppia::models::qwen38 {
namespace {

const char* const kNames[kProfKinds] = {"embed", "norm", "gdn", "attn", "mlp", "head"};

struct State {
    bool inited = false;
    bool enabled = false;
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    double acc[kProfKinds] = {};
    std::size_t counts[kProfKinds] = {};
};

State& st() {
    static State s;
    if (!s.inited) {
        const char* e = std::getenv("QWEN38_PROFILE");
        s.enabled = (e != nullptr && e[0] == '1');
        if (s.enabled) {
            (void)cudaEventCreate(&s.a);
            (void)cudaEventCreate(&s.b);
        }
        s.inited = true;
    }
    return s;
}

}  // namespace

void prof_begin(cudaStream_t stream) {
    State& s = st();
    if (!s.enabled) return;
    CUDA_CHECK(cudaEventRecord(s.a, stream));
}

void prof_end(int kind, cudaStream_t stream) {
    State& s = st();
    if (!s.enabled) return;
    CUDA_CHECK(cudaEventRecord(s.b, stream));
    CUDA_CHECK(cudaEventSynchronize(s.b));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s.a, s.b));
    s.acc[kind] += ms;
    s.counts[kind] += 1;
}

void prof_flush(const char* label, cudaStream_t stream) {
    State& s = st();
    if (!s.enabled) return;
    std::string line = std::string("qwen38 prof ") + label + ":";
    char buf[128];
    for (int k = 0; k < kProfKinds; ++k) {
        std::snprintf(buf, sizeof(buf), " %s=%.2fms/%zu", kNames[k], s.acc[k], s.counts[k]);
        line += buf;
        s.acc[k] = 0.0;
        s.counts[k] = 0;
    }
    log::info(line);
}

}  // namespace seppia::models::qwen38
