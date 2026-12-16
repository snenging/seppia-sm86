#pragma once

#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/model.h"
#include "models/common/spec_helpers.h"
#include "models/qwen38/arch.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace seppia::models::qwen38 {

struct GdnWeights {
    weights::Dense qkv{};
    weights::Dense z{};
    weights::Dense a{};
    weights::Dense b{};
    weights::Dense out{};
    const float* conv_w = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* norm_w = nullptr;
    kernels::gdn::HeadMap head_map = kernels::gdn::HeadMap::grouped;
    bool a_is_neg_exp = false;
};

struct AttnWeights {
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
};

struct MlpWeights {
    weights::Dense gate{};
    weights::Dense up{};
    weights::Dense down{};
};

struct LayerWeights {
    bool full = false;
    const float* attn_norm = nullptr;
    const float* post_norm = nullptr;
    GdnWeights gdn{};
    AttnWeights attn{};
    MlpWeights mlp{};
};

struct Weights {
    std::vector<cuda::DeviceBuffer> bufs;
    weights::Dense embed{};
    weights::Dense lm_head{};
    const float* final_norm = nullptr;
    std::vector<LayerWeights> layers;
    std::size_t total_bytes = 0;
};

std::unique_ptr<Weights> load_weights(const std::filesystem::path& model_path, const ModelConfig& cfg,
                                      Stream stream);

class Qwen38Engine final : public Engine {
  public:
    explicit Qwen38Engine(const Options& options);
    ~Qwen38Engine() noexcept override;

    Qwen38Engine(const Qwen38Engine&) = delete;
    Qwen38Engine& operator=(const Qwen38Engine&) = delete;

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    bool has_vision() const noexcept override { return false; }
    bool supports_logprobs() const noexcept override { return false; }
    int vision_tile_px() const noexcept override { return 40; }
    LiveStats live_stats() const override;

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel = {},
                           const std::function<void(int, int)>& on_prefill = {},
                           const std::function<void(std::span<const TokenLogprob>)>&
                               on_token_logprobs = {}) override;

  private:
    void forward(const int32_t* token_ids_dev, int tokens, int pos0, bool want_logits,
                 int logits_row, bool pos_dev_mode = false);
    void gdn_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_i, int tokens,
                   nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> out);
    void full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_i, int tokens, int pos0,
                         bool pos_dev_mode, nn::Tensor<const __nv_bfloat16> x,
                         nn::Tensor<__nv_bfloat16> out);
    void mlp_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                   nn::Tensor<__nv_bfloat16> h);
    int device_index_ = 0;
    gpu::Facts facts_{};
    gpu::Profile profile_{};
    gpu::Paths paths_{};
    ModelConfig model_{};
    int max_ctx_ = 0;
    kv::Format kv_fmt_ = kv::Format::fp8;
    int prefill_chunk_ = 256;
    std::string model_id_ = "qwen3.8-27b";

    std::unique_ptr<Weights> weights_;
    cuda::OwnedStream stream_;

    std::vector<void*> kv_k_;
    std::vector<void*> kv_v_;
    std::vector<cuda::DeviceBuffer> kv_bufs_;
    std::size_t kv_bytes_total_ = 0;

    std::vector<float*> gdn_conv_;
    std::vector<float*> gdn_rec_;
    std::vector<cuda::DeviceBuffer> state_bufs_;

    cuda::DeviceBuffer decode_arena_;
    cuda::DeviceBuffer prefill_arena_;
    cuda::DeviceBuffer dev_tokens_;
    cuda::DeviceBuffer dev_logits_;
    cuda::DeviceBuffer dev_out_token_;
    cuda::DeviceBuffer dev_pos_;
    cuda::PinnedHost pos_host_;
    cuda::PinnedHost tok_feed_host_;
    cudaGraphExec_t graph_exec_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    bool graph_ready_ = false;
    bool graph_enabled_ = true;
    cuda::DeviceBuffer penalty_dev_;
    cuda::PinnedHost penalty_host_;
    cuda::PinnedHost token_host_;
    models::PenaltyBuf penalty_buf_{};
    int32_t* host_token_ = nullptr;
    double ready_s_ = 0.0;
};

std::unique_ptr<Engine> open_engine(const Options& options);

}  // namespace seppia::models::qwen38
