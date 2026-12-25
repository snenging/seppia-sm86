#include "models/qwen38/prof.h"

#include "core/cuda_check.h"
#include "core/log.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace seppia::models::qwen38 {
namespace {

const char* const kNames[kProfKinds] = {"embed", "norm", "gdn", "attn", "mlp", "head",
                                        "gdnH", "gdnPrep", "gdnQkv", "gdnAb", "gdnConv",
                                        "gdnScan", "gdnPost", "gdnOut",
                                        "mlpH", "mlpPrep", "mlpGateUp", "mlpSwi",
                                        "mlpActH", "mlpDown",
                                        "attnProj", "attnNorm", "attnPos", "attnPack",
                                        "attnCore", "attnOut"};
constexpr int kProfMaxEvents = 16384;

struct State {
    bool inited = false;
    bool enabled = false;
    bool async = false;
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    cudaEvent_t ev[kProfMaxEvents] = {};
    int ev_kind[kProfMaxEvents / 2] = {};
    int ev_n = 0;
    double acc[kProfKinds] = {};
    std::size_t counts[kProfKinds] = {};
};

State& st() {
    static State s;
    if (!s.inited) {
        const char* e = std::getenv("QWEN38_PROFILE");
        s.enabled = (e != nullptr && e[0] == '1');
        const char* ae = std::getenv("QWEN38_PROFILE_ASYNC");
        s.async = s.enabled && ae != nullptr && ae[0] == '1';
        if (s.enabled) {
            if (s.async) {
                for (int i = 0; i < kProfMaxEvents; ++i) (void)cudaEventCreate(&s.ev[i]);
            } else {
                (void)cudaEventCreate(&s.a);
                (void)cudaEventCreate(&s.b);
            }
        }
        s.inited = true;
    }
    return s;
}

}  // namespace

void prof_begin(cudaStream_t stream) {
    if (stream == nullptr) return;
    State& s = st();
    if (!s.enabled) return;
    if (s.async) {
        if (s.ev_n + 1 < kProfMaxEvents) {
            CUDA_CHECK(cudaEventRecord(s.ev[s.ev_n], stream));
        }
        return;
    }
    CUDA_CHECK(cudaEventRecord(s.a, stream));
}

void prof_end(int kind, cudaStream_t stream) {
    if (stream == nullptr) return;
    State& s = st();
    if (!s.enabled) return;
    if (s.async) {
        if (s.ev_n + 1 < kProfMaxEvents) {
            CUDA_CHECK(cudaEventRecord(s.ev[s.ev_n + 1], stream));
            s.ev_kind[s.ev_n / 2] = kind;
            s.ev_n += 2;
        }
        return;
    }
    CUDA_CHECK(cudaEventRecord(s.b, stream));
    CUDA_CHECK(cudaEventSynchronize(s.b));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s.a, s.b));
    s.acc[kind] += ms;
    s.counts[kind] += 1;
}

void prof_flush(const char* label, cudaStream_t stream) {
    if (stream == nullptr) return;
    State& s = st();
    if (!s.enabled) return;
    if (s.async) {
        if (s.ev_n > 0) {
            CUDA_CHECK(cudaEventSynchronize(s.ev[s.ev_n - 1]));
            for (int i = 0; i < s.ev_n; i += 2) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, s.ev[i], s.ev[i + 1]));
                const int kind = s.ev_kind[i / 2];
                s.acc[kind] += ms;
                s.counts[kind] += 1;
            }
            s.ev_n = 0;
        }
    }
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