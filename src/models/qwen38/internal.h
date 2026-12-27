#pragma once

#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/model.h"
#include "models/common/sampler.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/suffix.h"
#include "models/common/vision/vit_merger.h"
#include "models/qwen38/arch.h"
#include "models/qwen38/dense_linear.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/tier.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace seppia::models::qwen38 {

inline constexpr int k_wide_verify_rows = 128;
inline constexpr int k_wide_head_rows = 8;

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

struct MtpWeights {
    bool present = false;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const float* shared_head_norm = nullptr;
    const float* attn_norm = nullptr;
    const float* post_norm = nullptr;
    weights::Dense eh_proj{};
    AttnWeights attn{};
    MlpWeights mlp{};
};

struct Weights {
    std::vector<cuda::DeviceBuffer> bufs;
    cuda::MappedHost embed_mapped;
    weights::Dense embed{};
    bool embed_on_host = false;
    weights::Dense lm_head{};
    const float* final_norm = nullptr;
    std::vector<LayerWeights> layers;
    MtpWeights mtp{};
    std::size_t total_bytes = 0;
    bool hadamard = false;
    bool had_gdn_perm = false;
    bool had_inv_embed = false;
    const float* had_signs5120 = nullptr;
    const float* had_signs6144 = nullptr;
    const float* had_signs17408 = nullptr;
};

std::unique_ptr<Weights> load_weights(const std::filesystem::path& model_path, const ModelConfig& cfg,
                                      Stream stream, std::span<const LoraAdapterSpec> loras = {},
                                      bool embed_host = false, bool load_mtp = true);

class Qwen38Engine final : public Engine {
  public:
    explicit Qwen38Engine(const Options& options);
    ~Qwen38Engine() noexcept override;

    Qwen38Engine(const Qwen38Engine&) = delete;
    Qwen38Engine& operator=(const Qwen38Engine&) = delete;

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool supports_logprobs() const noexcept override { return true; }
    image::GridSpec vision_grid() const noexcept override {
        return image::GridSpec{.tile_px = vision_kernels::k_tile_px};
    }
    LiveStats live_stats() const override;
    void clear_caches(tier::TierMask mask = tier::TierMask::all) override;
    std::size_t flush_kv_to_disk() override;
    WarmStats warm_prefix(std::span<const int32_t> prefix) override;

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel = {},
                           const std::function<void(int, int)>& on_prefill = {},
                           const std::function<void(std::span<const TokenLogprob>)>&
                               on_token_logprobs = {},
                           const std::function<void(int, int)>& on_prefill_progress = {}) override;

  private:
    void forward(const int32_t* token_ids_dev, int tokens, int pos0, bool want_logits,
                 int logits_row, bool pos_dev_mode = false, uint16_t* taps = nullptr,
                 float* all_logits = nullptr, bool spec_verify = false,
                 const int32_t* mrope_thw_dev = nullptr,
                 const __nv_bfloat16* vis_embeds_dev = nullptr,
                 const int32_t* vis_rows = nullptr, int vis_count = 0,
                 uint16_t* final_hidden_dev = nullptr);
    void forward_ctx(nn::Ctx& c, const int32_t* token_ids_dev, int tokens, int pos0,
                     bool want_logits, int logits_row, bool pos_dev_mode, uint16_t* taps,
                     float* all_logits, bool spec_verify, const int32_t* mrope_thw_dev = nullptr,
                     const __nv_bfloat16* vis_embeds_dev = nullptr, const int32_t* vis_rows = nullptr,
                     int vis_count = 0, uint16_t* final_hidden_dev = nullptr);
    std::size_t measure_prefill_arena_bytes(int chunk_tokens, int kv_limit);
    void gdn_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_i, int tokens,
                   nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> out,
                   bool verify = false, int x_q8_slot = -1);
    void full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_i, int tokens, int pos0,
                         bool pos_dev_mode, nn::Tensor<const __nv_bfloat16> x,
                         nn::Tensor<__nv_bfloat16> out, bool spec_verify = false,
                         int x_q8_slot = -1, const int32_t* mrope_thw_dev = nullptr);
    void commit_gdn_state(int keep_rows, bool from_wide_verify = false);
    void seal_step_all_layers(int m, cudaStream_t stream) const;
    void mlp_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                   nn::Tensor<__nv_bfloat16> h, int x_q8_slot = -1);

    // Native Qwen3.5/3.8 embedded MTP (blk.<layers>.nextn.*) draft path.
    void mtp_forward_batch(const int32_t* token_ids_dev, int tokens, int pos0,
                           const __nv_bfloat16* hidden_in_dev, bool pack_only,
                           __nv_bfloat16* out_last_hidden);
    void mtp_forward_batch_ctx(nn::Ctx& c, const int32_t* token_ids_dev, int tokens, int pos0,
                               const __nv_bfloat16* hidden_in_dev, bool pack_only,
                               __nv_bfloat16* out_last_hidden);
    int32_t mtp_argmax_row(const __nv_bfloat16* hidden_row, float* peak_prob = nullptr);
    void mtp_shortlist_init();
    void mtp_shortlist_add(int32_t tok);
    void mtp_note_prompt(const int32_t* tokens, int n, const uint16_t* taps, int start_pos);
    void mtp_propose(int32_t anchor_token, int token_pos);
    void mtp_advance(const int32_t* committed_tokens, int keep_rows,
                     const uint16_t* verified_taps, bool adapt);
    void mtp_draft_recursive(int32_t first_draft, int start_hidden_slot,
                             float first_conf = 1.0f);
    void mtp_ensure_drafts();
    void mtp_reset();

    // Prefix snapshots (KV + GDN state + GDN counters + logits + tokens) in host RAM / NVMe.
    void init_prefix_ram_store(const Options& options);
    std::size_t prefix_snapshot_bytes(int tokens) const noexcept;
    void append_prefix_snapshot_spans(int tokens, std::vector<ConstDeviceSpan>* out) const;
    void append_prefix_snapshot_spans(int tokens, std::vector<DeviceSpan>* out) const;
    bool store_prefix_snapshot(std::span<const int32_t> tokens,
                               std::span<const tier::ImageDigest> image_digests,
                               uint64_t tenant_ns, bool warmed_prefix = false,
                               bool checkpoint = false);
    void remember_live_prefix(std::vector<int32_t>&& tokens,
                              std::span<const tier::ImageDigest> image_digests,
                              uint64_t tenant_ns, bool allow_host_snapshot,
                              bool warmed_prefix = false);
    int device_index_ = 0;
    gpu::Facts facts_{};
    gpu::Profile profile_{};
    gpu::Paths paths_{};
    ModelConfig model_{};
    int max_ctx_ = 0;
    std::size_t vram_reserve_bytes_ = std::size_t{512} << 20;
    kv::Format kv_fmt_ = kv::Format::fp8;
    int prefill_chunk_ = 256;
    std::string model_id_ = "qwen3.8-27b";
    int64_t rope_pos_delta_ = 0;

    std::unique_ptr<vision::VitMergerEncoder> vision_;

    std::unique_ptr<Weights> weights_;
    cuda::OwnedStream stream_;

    std::vector<void*> kv_k_;
    std::vector<void*> kv_v_;
    std::vector<void*> kv_aux_;
    std::vector<void*> kv_k_sink_;
    std::vector<void*> kv_v_sink_;
    std::vector<void*> kv_k_win_;
    std::vector<void*> kv_v_win_;
    std::vector<cuda::DeviceBuffer> kv_bufs_;
    std::size_t kv_bytes_total_ = 0;

    std::vector<float*> gdn_conv_;
    std::vector<float*> gdn_rec_;
    std::vector<cuda::DeviceBuffer> state_bufs_;
    cuda::DeviceBuffer gdn_head_counters_;

    cuda::DeviceBuffer decode_arena_;
    cuda::DeviceBuffer q8_workspace_;
    cuda::DeviceBuffer prefill_arena_;
    cuda::DeviceBuffer prefill_unpack_cache_;
    int prefill_unpack_tokens_ = 0;
    cuda::DeviceBuffer dev_tokens_;
    cuda::DeviceBuffer dev_logits_;
    cuda::DeviceBuffer prefix_logits_;
    cuda::DeviceBuffer dev_out_token_;
    cuda::DeviceBuffer dev_pos_;
    cuda::DeviceBuffer dev_rope_pos_;
    cuda::PinnedHost pos_host_;
    cuda::PinnedHost rope_pos_host_;
    cuda::PinnedHost tok_feed_host_;
    cudaGraphExec_t graph_exec_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    bool graph_ready_ = false;
    bool graph_enabled_ = true;
    std::array<cudaGraphExec_t, 9> spec_verify_graph_{};
    cuda::DeviceBuffer penalty_dev_;
    cuda::PinnedHost penalty_host_;
    cuda::PinnedHost token_host_;
    models::PenaltyBuf penalty_buf_{};
    std::vector<uint32_t> bitmask_host_;
    cuda::DeviceBuffer bitmask_dev_;
    models::BitmaskBuf bitmask_buf_{};
    int32_t* host_token_ = nullptr;
    double ready_s_ = 0.0;

    // Request-level prefix reuse: one live GDN/KV state and the tokens/logits at its end.
    std::vector<int32_t> prefix_cache_tokens_;
    std::vector<tier::ImageDigest> prefix_cache_image_digests_;
    uint64_t prefix_cache_tenant_ns_ = 0;
    bool prefix_cache_valid_ = false;
    bool mtp_cache_valid_ = false;
    bool drafter_cache_valid_ = false;
    // Host-RAM / disk snapshots of the same state, keyed by longest matching prefix.
    std::unique_ptr<tier::Store> prefix_ram_store_;
    tier::Fingerprint prefix_fingerprint_{};
    tier::CacheIsolation cache_isolation_ = tier::CacheIsolation::global;
    int prefix_ram_min_tokens_ = 256;
    bool warming_prefix_ = false;
    bool last_snapshot_stored_ = false;

    // Optional DFlash2 speculative decoding state (draft block verification).
    std::unique_ptr<draft::Drafter> drafter_;
    bool wide_suffix_enabled_ = false;
    int num_taps_ = 0;
    std::array<int, k_layers> tap_slot_{};
    cuda::DeviceBuffer taps_prompt_dev_;
    cuda::DeviceBuffer taps_verify_dev_;
    cuda::DeviceBuffer verify_logits_;
    cuda::DeviceBuffer verify_hidden_dev_;
    cuda::DeviceBuffer gdn_stash_qkv_;
    cuda::DeviceBuffer gdn_stash_a_;
    cuda::DeviceBuffer gdn_stash_b_;
    cuda::PinnedHost wide_gdn_stash_qkv_;
    cuda::PinnedHost wide_gdn_stash_a_;
    cuda::PinnedHost wide_gdn_stash_b_;
    cuda::DeviceBuffer wide_gdn_commit_stash_;
    cuda::DeviceBuffer gdn_commit_tmp_;
    cuda::PinnedHost spec_count_host_;
    cuda::PinnedHost spec_tokens_host_;
    cuda::PinnedHost spec_argmax_host_;
    cuda::PinnedHost spec_batch_host_;
    cuda::DeviceBuffer spec_head_scratch_;
    cuda::DeviceBuffer spec_head_counters_;

    // Optional native embedded MTP speculative decoding state.
    bool native_mtp_ = false;
    int mtp_draft_max_ = 7;
    int mtp_draft_limit_ = 7;
    int mtp_low_streak_ = 0;
    int mtp_full_streak_ = 0;
    int mtp_rounds_ = 0;
    float mtp_acc_ema_ = 0.0f;
    int mtp_committed_pos_ = 0;
    int mtp_draft_count_ = 0;
    std::array<int32_t, 8> mtp_draft_host_{};
    cuda::DeviceBuffer mtp_k_buf_;
    cuda::DeviceBuffer mtp_v_buf_;
    cuda::DeviceBuffer mtp_hidden_stage_;
    cuda::DeviceBuffer mtp_pending_h_;
    cuda::DeviceBuffer mtp_h_buf_a_;
    cuda::DeviceBuffer mtp_h_buf_b_;
    cuda::DeviceBuffer mtp_tokens_stage_;
    cuda::DeviceBuffer mtp_argmax_dev_;
    cuda::PinnedHost mtp_argmax_host_;
    bool mtp_shortlist_ok_ = false;
    bool mtp_shortlist_active_ = false;
    bool mtp_shortlist_slow_verify_ = false;
    int mtp_shortlist_prefix_ = 0;
    int mtp_shortlist_hot_ = 0;
    int mtp_shortlist_size_ = 0;
    int mtp_shortlist_cursor_ = 0;
    std::vector<int32_t> mtp_shortlist_host_;
    cuda::DeviceBuffer mtp_shortlist_dev_;
    cuda::PinnedHost mtp_logits_host_;
    // Upstream-style per-token confidence cutoff for neural MTP drafts (tau<=0 disables).
    float mtp_conf_tau_base_ = 0.65f;
    float mtp_conf_tau_ = 0.65f;
    bool mtp_conf_adapt_ = false;
    float mtp_conf_ewma_ = 0.55f;
    float mtp_conf_target_ = 0.55f;
    float mtp_conf_gain_ = 0.6f;
    bool mtp_suffix_enabled_ = false;
    int mtp_suffix_max_tokens_ = 7;
    int mtp_suffix_wide_max_tokens_ = 0;
    bool mtp_drafts_ready_ = false;
    std::unique_ptr<draft::SuffixIndex> mtp_suffix_;
    draft::SuffixAimd mtp_suffix_aimd_{};
};

std::unique_ptr<Engine> open_engine(const Options& options);

}  // namespace seppia::models::qwen38
