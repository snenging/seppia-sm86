#include "models/qwen38/internal.h"
#include "models/qwen38/prefix_cache.h"
#include "models/qwen38/vision_prompt.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "engine/kv_pool.h"
#include "engine/options.h"
#include "kernels/blas/blas.h"
#include "kernels/head/head.h"
#include "models/common/dflash2.h"
#include "models/common/logprob_math.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/common/vision/probe.h"
#include "models/qwen38/kernels.h"
#include "models/qwen38/prof.h"
#include "tier/prefix.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::qwen38 {
namespace {
constexpr uint32_t kPrefixSnapshotVersion = 1;
constexpr std::size_t kDefaultPrefixRamBudgetBytes = std::size_t{1} << 30;
constexpr int kDefaultPrefixRamMinTokens = 256;

std::size_t env_size_t(const char* name, std::size_t fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw) return fallback;
    return static_cast<std::size_t>(v);
}

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<tier::ImageDigest> prefix_image_digests(
    std::span<const tier::ImageDigest> images, int tokens) {
    std::vector<tier::ImageDigest> out;
    if (tokens <= 0) return out;
    out.reserve(images.size());
    for (const tier::ImageDigest& img : images) {
        if (img.token_count > 0 && img.start_token >= 0 && img.start_token < tokens) {
            out.push_back(img);
        }
    }
    return out;
}

uint64_t qwen38_model_hash(const std::filesystem::path& model_path) {
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(model_path, ec);
    const std::string key = os::path_utf8(ec ? model_path : canon);
    uint64_t h = math::fnv1a64(key);
    std::uintmax_t size = 0;
    if (ec) ec.clear();
    size = std::filesystem::file_size(model_path, ec);
    if (!ec) h = math::fnv1a64(&size, sizeof(size), h);
    return h;
}

// Port of the dense fork's gpu::fit_ctx (not present in v0.8.1): maximum context tokens that
// fit into free VRAM after reserving margin bytes and sealed-KV fixed bytes.
// v0.8.1 GQA layouts (fp8 carries its per-token float2 scale in a separate aux buffer) size the KV
// through kernels::attn::gqa_{k,v,aux}_bytes rather than the older kv::{k,v,aux}_bytes helpers.
std::size_t gqa_visit_bytes(kv::Format fmt, int tokens, const ModelConfig& model, int which) noexcept {
    const int kvh = model.kv_heads;
    const int hd = model.head_dim;
    return which == 0 ? kernels::attn::gqa_k_bytes(fmt, tokens, kvh, hd)
                      : (which == 1 ? kernels::attn::gqa_v_bytes(fmt, tokens, kvh, hd)
                                    : kernels::attn::gqa_aux_bytes(fmt, tokens, kvh, hd));
}

int fit_ctx_v081(std::size_t free_vram_bytes, std::size_t margin_bytes, kv::Format kv_fmt,
                 int cap_tokens, const ModelConfig& model) noexcept {
    const std::size_t fixed = kv::fixed_bytes(kv_fmt, model);
    if (cap_tokens <= 0 || free_vram_bytes <= margin_bytes + fixed) return 0;
    const std::size_t avail_bytes = free_vram_bytes - margin_bytes - fixed;
    const kv::Spec s = kv::spec(kv_fmt, model.head_dim);
    const std::size_t block_bytes =
        (static_cast<std::size_t>(model.effective_full_visits()) *
         (kernels::attn::gqa_k_bytes(kv_fmt, s.block_tokens, model.kv_heads, model.head_dim) +
          kernels::attn::gqa_v_bytes(kv_fmt, s.block_tokens, model.kv_heads, model.head_dim) +
          kernels::attn::gqa_aux_bytes(kv_fmt, s.block_tokens, model.kv_heads, model.head_dim)) /
         static_cast<std::size_t>(s.block_tokens > 0 ? s.block_tokens : 1));
    if (block_bytes == 0 || s.block_tokens <= 0) return 0;
    const std::size_t max_blocks = avail_bytes / block_bytes;
    if (kv::blocks(kv_fmt, cap_tokens) <= max_blocks) return cap_tokens;
    const auto bt = static_cast<std::size_t>(s.block_tokens);
    const std::size_t cap_u = static_cast<std::size_t>(cap_tokens);
    const std::size_t max_tokens = max_blocks > cap_u / bt ? cap_u : max_blocks * bt;
    return static_cast<int>(std::min<std::size_t>(
        max_tokens, static_cast<std::size_t>(std::numeric_limits<int>::max())));
}

}  // namespace

Qwen38Engine::Qwen38Engine(const Options& options) : device_index_(options.device_index) {
    const auto t_start = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaSetDevice(device_index_));
    facts_ = gpu::read(device_index_);

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    const DetectedModel detected = detect_model(options.model_path);
    const ResolvedOptions resolved =
        resolve_options(options, facts_, detected.config, detected.family);
    profile_ = resolved.profile;
    paths_ = profile_.precision.paths;

    model_ = detected.config;
    SEPPIA_CHECK(model_.hidden > 0 && model_.num_layers > 0 && model_.vocab_size > 0 &&
                     model_.q_heads > 0 && model_.kv_heads > 0 && model_.head_dim > 0,
                 "qwen38: invalid detected model config");
    SEPPIA_CHECK(model_.num_layers == k_layers && model_.hidden == k_hidden &&
                     model_.gdn_v_heads == k_gdn_v_heads && model_.q_heads == k_q_heads &&
                     model_.num_layers - model_.full_visits == k_gdn_layers,
                 "qwen38: only Qwen3.8-27B (64 layers, hidden 5120) is supported in this build");

    stream_ = cuda::OwnedStream::create();
    kv_fmt_ = resolve_kv_format(profile_.precision.kv);
    vram_reserve_bytes_ = options.vram_reserve_bytes.value_or(std::size_t{512} << 20);

    for (const LoraAdapterSpec& lora : options.loras) {
        SEPPIA_CHECK(lora.mode == LoraMode::folded,
                     "qwen38: only folded LoRA is supported (dynamic LoRA is not implemented)");
    }
    if (!options.loras.empty()) {
        log::info("qwen38: loading " + std::to_string(options.loras.size()) +
                  " folded LoRA adapter(s)");
    }
    bool want_drafter = true;
    if (options.overrides.drafter.has_value() &&
        *options.overrides.drafter == draft::Kind::none) {
        want_drafter = false;
    }
    std::filesystem::path drafter_path;
    if (want_drafter && options.drafter.weights_path.has_value()) {
        if (!dflash2::is_dflash2_checkpoint(*options.drafter.weights_path)) {
            throw std::runtime_error("qwen38: --drafter-path is not a DFlash2 checkpoint: " +
                                     os::path_utf8(*options.drafter.weights_path));
        }
        drafter_path = *options.drafter.weights_path;
    } else if (want_drafter &&
               !(options.overrides.drafter.has_value() &&
                 *options.overrides.drafter == draft::Kind::mtp)) {
        if (auto discovered = dflash2::discover_checkpoint(options.model_path)) {
            drafter_path = *discovered;
        }
    }
    bool allow_native_mtp = true;
    if (options.overrides.drafter.has_value()) {
        const draft::Kind req = *options.overrides.drafter;
        if (req == draft::Kind::none || req == draft::Kind::dflash2 ||
            req == draft::Kind::suffix || req == draft::Kind::dspark) {
            allow_native_mtp = false;
        }
    }
    const bool load_native_mtp = drafter_path.empty() && allow_native_mtp;
    weights_ = load_weights(options.model_path, model_, stream_.get(), options.loras,
                            profile_.is_embed_host, load_native_mtp);

    // Optional DFlash2 speculative drafter. Load it before allocating the KV cache, GDN states
    // and arenas so its staging/final VRAM is accounted for by cudaMemGetInfo below.
    if (!drafter_path.empty()) {
        draft::Settings ds = options.drafter;
        ds.weights_path = drafter_path;
        ds.has_dflash2_suffix = options.drafter.has_dflash2_suffix;
        // Offer the full draft block (block_size - 1) every round instead of pruning by the
        // generic step-cost heuristic: verification is a single batched weight pass here.
        ds.min_confidence = 0.0f;
        ds.min_confidence_explicit = true;
        if (ds.has_dflash2_suffix && ds.max_tokens == 7) ds.max_tokens_explicit = false;
        if (options.overrides.draft.has_value()) {
            ds.weight_format = *options.overrides.draft;
        } else {
            // int4 keeps the 1.9B drafter under ~1 GiB of VRAM alongside the 16 GiB target.
            ds.weight_format = weights::DenseFormat::int4;
        }
        // Tell the drafter to expect the KV cache, GDN states and arena on top of it: with
        // tight headroom the selector codebooks are then pinned in host RAM instead of VRAM.
        ds.vram_reserve_bytes = std::max(vram_reserve_bytes_, std::size_t{1100} << 20);
        // Long-context setups need the 62.5 MiB int4 selector codebooks for KV/arena more than
        // the drafter needs them on-device; pinned host UVA keeps 64K on a 20 GiB card viable.
        // Short/medium contexts keep the default on-device placement for best draft speed.
        if (!ds.host_codebooks.has_value() && profile_.ctx.tokens >= 49152) {
            ds.host_codebooks = true;
        }
        draft::SharedWeights shared{};
        shared.embed = weights_->embed;
        shared.unembed = weights_->lm_head;
        shared.valid_vocab_size = model_.vocab_size;
        shared.embed_on_host = weights_->embed_on_host;
        int draft_ctx = profile_.ctx.tokens > 0
                            ? std::min(profile_.ctx.tokens, k_native_ctx)
                            : 4096;
        draft_ctx = std::max(draft_ctx, 4096);
        const bool draft_graphs =
            options.use_cuda_graphs && std::getenv("QWEN38_NO_DRAFT_GRAPH") == nullptr;
        drafter_ = ds.has_dflash2_suffix
                       ? dflash2::make_hybrid_dflash2(ds, facts_, draft_graphs, options.model_path,
                                                      shared, draft_ctx, stream_.get())
                       : dflash2::make_dflash2(ds, facts_, draft_graphs, options.model_path,
                                               shared, draft_ctx, stream_.get());
        wide_suffix_enabled_ = ds.has_dflash2_suffix;
        const std::span<const int> req_layers = drafter_->requested_tap_layers();
        SEPPIA_CHECK(!req_layers.empty() && req_layers.size() <= 16,
                     "qwen38: unsupported DFlash2 tap layer list");
        tap_slot_.fill(-1);
        num_taps_ = static_cast<int>(req_layers.size());
        int tap_delta = 0;
        if (const char* e = std::getenv("QWEN38_TAP_DELTA")) tap_delta = std::atoi(e);
        for (int i = 0; i < num_taps_; ++i) {
            const int layer = req_layers[static_cast<std::size_t>(i)] + tap_delta;
            SEPPIA_CHECK(layer >= 0 && layer < k_layers,
                         "qwen38: DFlash2 tap layer out of range");
            tap_slot_[static_cast<std::size_t>(layer)] = i;
        }
        {
            std::string tl;
            for (int i = 0; i < num_taps_; ++i)
                tl += std::to_string(req_layers[static_cast<std::size_t>(i)]) + " ";
            log::info("qwen38: DFlash2 drafter loaded (" + std::to_string(num_taps_) +
                      " tap layers [" + tl + "], block=" +
                      std::to_string(drafter_->max_tokens() + 1) +
                      (wide_suffix_enabled_ ? ", suffix=hybrid" : ", suffix=off") + ")");
        }
    }

    // Native embedded MTP (blk.64.nextn.*) is used when no external DFlash2 drafter was
    // supplied and the model carries a PrismML/Qwen3.5-style MTP block.
    if (!drafter_ && weights_->mtp.present) {
        bool allow_mtp = true;
        if (options.overrides.drafter.has_value()) {
            const draft::Kind req = *options.overrides.drafter;
            if (req == draft::Kind::none || req == draft::Kind::dflash2 ||
                req == draft::Kind::suffix || req == draft::Kind::dspark) {
                allow_mtp = false;
            }
        }
        if (allow_mtp) {
            native_mtp_ = true;
            const int requested_drafts = std::clamp(options.drafter.max_tokens, 1, 7);
            const bool ptq1_0_model =
                weights_->lm_head.format == weights::DenseFormat::ptq1_0;
            mtp_draft_max_ = requested_drafts;
            if (ptq1_0_model && mtp_draft_max_ > 5) {
                mtp_draft_max_ = 5;
                log::info("qwen38: PTQ1_0 caps MTP drafts " + std::to_string(requested_drafts) +
                          " -> 5");
            }
            mtp_draft_limit_ = mtp_draft_max_;
            num_taps_ = 1;
            tap_slot_.fill(-1);
            bool mtp_suffix = true;
            if (const char* e = std::getenv("SEPPIA_MTP_SUFFIX");
                e != nullptr && e[0] != '\0') {
                mtp_suffix = !(e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' ||
                               e[0] == 'F');
            }
            mtp_suffix_enabled_ = mtp_suffix;
            if (mtp_suffix_enabled_) {
                mtp_suffix_max_tokens_ = mtp_draft_max_;
                // PTQ1_0 defaults to narrow suffix only: wide hybrid proposals lose acceptance on
                // expensive multi-row verify, so cap suffix proposals at the draft limit.
                const bool narrow_only =
                    ptq1_0_model ||
                    (options.drafter.max_tokens_explicit && mtp_draft_max_ < 7);
                mtp_suffix_wide_max_tokens_ =
                    narrow_only ? mtp_draft_max_ : draft::k_suffix_wide_max_tokens;
                if (mtp_suffix_wide_max_tokens_ >= 15) wide_suffix_enabled_ = true;
            }
            log::info("qwen38: native MTP drafter loaded (block=1, drafts=" +
                      std::to_string(mtp_draft_max_) +
                      (mtp_suffix_enabled_
                           ? (wide_suffix_enabled_ ? ", suffix=hybrid" : ", suffix=narrow")
                           : ", suffix=off") +
                      ")");
        }
    }

    if (profile_.vision_mode != gpu::VisionMode::off) {
        std::optional<std::filesystem::path> vpath = options.vision_path;
        if (!vpath.has_value()) vpath = vision::find_compatible_mmproj(options.model_path, model_);
        if (vpath.has_value()) {
            const bool allow_resident = (profile_.vision_mode == gpu::VisionMode::resident);
            vision_ = std::make_unique<vision::VitMergerEncoder>(
                *vpath, facts_, profile_.precision.paths, profile_.precision.vision,
                stream_.get(), allow_resident,
                vision::VitMergerConfig::for_llm_hidden(k_hidden));
            log::info("qwen38: vision encoder loaded (" + os::path_utf8(*vpath) +
                      ", format=" + std::string(gpu::name_of(vision_->format())) +
                      (vision_->is_resident() ? ", resident)" : ", streaming)"));
        }
    }

    // Single-token decode measures ~3.3 MiB on Qwen3.8 (Q4_K_M). Keep 32 MiB for sampler and
    // speculative scratch instead of the old 64 MiB, freeing 32 MiB for long-context KV/arena.
    decode_arena_ = cuda::DeviceBuffer(std::size_t{32} << 20);
    q8_workspace_ = cuda::DeviceBuffer(kernels::dense::q8_workspace_bytes());
    kernels::dense::init_q8_workspace(q8_workspace_.data(), q8_workspace_.bytes(),
                                      stream_.get());

    // GDN recurrent/conv states, allocated once and zeroed.
    const std::size_t state_total = gdn_state_bytes(model_);
    SEPPIA_CHECK(state_total > 0, "qwen38: invalid GDN state size");
    state_bufs_.emplace_back(state_total);
    CUDA_CHECK(cudaMemsetAsync(state_bufs_.back().data(), 0, state_total, stream_.get()));

    gdn_head_counters_ = cuda::DeviceBuffer(static_cast<std::size_t>(model_.gdn_v_heads) *
                                            sizeof(int32_t));
    CUDA_CHECK(cudaMemsetAsync(gdn_head_counters_.data(), 0,
                               static_cast<std::size_t>(model_.gdn_v_heads) * sizeof(int32_t),
                               stream_.get()));

    gdn_conv_.assign(static_cast<std::size_t>(k_gdn_layers), nullptr);
    gdn_rec_.assign(static_cast<std::size_t>(k_gdn_layers), nullptr);
    const std::size_t conv_bytes =
        math::align_up(static_cast<std::size_t>(model_.gdn_conv_k - 1) *
                           static_cast<std::size_t>(k_gdn_qkv_dim) * sizeof(float),
                       std::size_t{256});
    const std::size_t rec_bytes =
        math::align_up(static_cast<std::size_t>(model_.gdn_v_heads) *
                           static_cast<std::size_t>(model_.gdn_head_dim) *
                           static_cast<std::size_t>(model_.gdn_head_dim) * sizeof(float),
                       std::size_t{256});
    auto* state_base = static_cast<std::uint8_t*>(state_bufs_.back().data());
    for (int g = 0; g < k_gdn_layers; ++g) {
        const std::size_t off = static_cast<std::size_t>(g) * (conv_bytes + rec_bytes);
        gdn_conv_[static_cast<std::size_t>(g)] = reinterpret_cast<float*>(state_base + off);
        gdn_rec_[static_cast<std::size_t>(g)] = reinterpret_cast<float*>(state_base + off + conv_bytes);
    }

    // Prefill arena sizing: walk the real prefill (and native-MTP pack) allocation layout under
    // nn::Ctx::measure() and size to the measured high-water mark instead of a quant-path heuristic.
    constexpr int k_max_prefill_chunk = 8192;
    constexpr int k_default_prefill_chunk = 2048;
    const int desired_chunk = std::clamp(
        profile_.prefill_chunk_tokens > 0 ? profile_.prefill_chunk_tokens : k_default_prefill_chunk,
        32, k_max_prefill_chunk);
    auto arena_need = [&](int chunk, int kv_limit) -> std::size_t {
        return math::align_up(measure_prefill_arena_bytes(chunk, kv_limit), std::size_t{16} << 20);
    };
    auto make_reserve_input = [&](int ctx_tokens, int chunk,
                                  std::size_t measured_arena) -> FinalizeReserveInput {
        FinalizeReserveInput in{};
        in.model = model_;
        in.kv_fmt = kv_fmt_;
        in.max_ctx_tokens = ctx_tokens;
        in.prefill_chunk_tokens = chunk;
        in.num_taps = (drafter_ || native_mtp_) ? std::max(1, num_taps_) : 0;
        in.enable_spec = (drafter_ || native_mtp_);
        in.native_mtp = native_mtp_;
        in.wide_suffix = wide_suffix_enabled_;
        in.use_cuda_graphs = true;
        in.measured_prefill_scratch_bytes = measured_arena;
        return in;
    };

    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t free_before_budget = free_bytes;
    log::info("qwen38: vram free=" + std::to_string(free_bytes >> 20) + " MiB total=" +
              std::to_string(total_bytes >> 20) + " MiB");
    const int cap = profile_.ctx.tokens > 0 ? std::min(profile_.ctx.tokens, k_native_ctx) : k_native_ctx;
    const std::size_t arena_at_cap = arena_need(desired_chunk, cap);
    const FinalizeReserveInput fit_in = make_reserve_input(cap, desired_chunk, arena_at_cap);
    const std::size_t non_kv_reserve = estimate_finalize_reserve_bytes(fit_in);
    std::size_t mtp_kv_reserve = native_mtp_ ? estimate_mtp_kv_bytes(model_, cap) : 0;
    int fitted = 0;
    for (int iter = 0; iter < 8; ++iter) {
        fitted = fit_ctx_v081(free_bytes, non_kv_reserve + mtp_kv_reserve, kv_fmt_, cap, model_);
        if (!native_mtp_ || fitted <= 0) break;
        const std::size_t next = estimate_mtp_kv_bytes(model_, fitted);
        if (next == mtp_kv_reserve) break;
        mtp_kv_reserve = next;
    }
    if (native_mtp_) {
        for (int iter = 0; iter < 8 && fitted > 0; ++iter) {
            const std::size_t need = estimate_mtp_kv_bytes(model_, fitted);
            const int check =
                fit_ctx_v081(free_bytes, non_kv_reserve + need, kv_fmt_, cap, model_);
            if (check >= fitted) break;
            fitted = check;
        }
    }
    if (profile_.ctx.mode == gpu::CtxMode::fixed) {
        const int want = profile_.ctx.tokens;
        SEPPIA_CHECK(fitted >= want,
                     "qwen38: requested context " + std::to_string(want) +
                         " tokens does not fit free VRAM (max " + std::to_string(fitted) + ")");
        max_ctx_ = want;
    } else {
        max_ctx_ = fitted;
    }
    SEPPIA_CHECK(max_ctx_ >= 64, "qwen38: insufficient free VRAM for KV cache (fit " +
                                     std::to_string(max_ctx_) + " tokens)");
    if (mtp_suffix_enabled_) {
        const int suffix_cap = std::max(max_ctx_, draft::k_suffix_hist_cap);
        mtp_suffix_ = std::make_unique<draft::SuffixIndex>(suffix_cap);
        if (options.drafter.suffix_corpus_path.has_value()) {
            mtp_suffix_->load_corpus(*options.drafter.suffix_corpus_path);
        }
        mtp_suffix_aimd_.reset();
    }

    const std::size_t k_bytes = gqa_visit_bytes(kv_fmt_, max_ctx_, model_, 0);
    const std::size_t v_bytes = gqa_visit_bytes(kv_fmt_, max_ctx_, model_, 1);
    const std::size_t aux_bytes = gqa_visit_bytes(kv_fmt_, max_ctx_, model_, 2);
    const int full_visits = model_.full_visits;
    kv_k_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_v_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_aux_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_k_sink_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_v_sink_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_k_win_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_v_win_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_bufs_.reserve(static_cast<std::size_t>(full_visits) * 3);
    const bool sealed_kv = kv::is_sealed(kv_fmt_);
    const std::size_t sink_bytes =
        sealed_kv ? kv::seal_sink_visit_bytes(model_) : std::size_t{0};
    const std::size_t win_bytes = sealed_kv ? kv::seal_win_visit_bytes(model_) : std::size_t{0};
    for (int f = 0; f < full_visits; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        kv_bufs_.emplace_back(std::max<std::size_t>(k_bytes, 256));
        auto* kp = static_cast<std::uint8_t*>(kv_bufs_.back().data());
        CUDA_CHECK(cudaMemsetAsync(kp, 0, k_bytes, stream_.get()));
        kv_k_[fi] = kp;
        kv_bufs_.emplace_back(std::max<std::size_t>(v_bytes + aux_bytes, 256));
        auto* vp = static_cast<std::uint8_t*>(kv_bufs_.back().data());
        CUDA_CHECK(cudaMemsetAsync(vp, 0, v_bytes + aux_bytes, stream_.get()));
        kv_v_[fi] = vp;
        kv_aux_[fi] = aux_bytes > 0 ? static_cast<void*>(vp + v_bytes) : nullptr;
        if (sealed_kv) {
            kv_bufs_.emplace_back(2 * (sink_bytes + win_bytes));
            auto* fp = static_cast<std::uint8_t*>(kv_bufs_.back().data());
            CUDA_CHECK(cudaMemsetAsync(fp, 0, 2 * (sink_bytes + win_bytes), stream_.get()));
            kv_k_sink_[fi] = fp;
            kv_v_sink_[fi] = fp + sink_bytes;
            kv_k_win_[fi] = fp + 2 * sink_bytes;
            kv_v_win_[fi] = fp + 2 * sink_bytes + win_bytes;
        }
    }
    kv_bytes_total_ =
        static_cast<std::size_t>(full_visits) * (k_bytes + v_bytes + aux_bytes) +
        kv::fixed_bytes(kv_fmt_, model_);
    if (native_mtp_) {
        const auto mkb = gqa_visit_bytes(kv::Format::bf16, max_ctx_ + 16, model_, 0);
        const auto mvb = gqa_visit_bytes(kv::Format::bf16, max_ctx_ + 16, model_, 1);
        mtp_k_buf_ = cuda::DeviceBuffer(std::max<std::size_t>(mkb, 256));
        mtp_v_buf_ = cuda::DeviceBuffer(std::max<std::size_t>(mvb, 256));
        CUDA_CHECK(cudaMemsetAsync(mtp_k_buf_.data(), 0, mtp_k_buf_.bytes(), stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(mtp_v_buf_.data(), 0, mtp_v_buf_.bytes(), stream_.get()));
    }

    // Prefill chunk is a manual setting; validate its arena + tap buffers fit, but do not
    // auto-probe or silently step down to another chunk size. 预算口径与 probe/finalize 共用
    // estimate_finalize_reserve_bytes()，避免构造器、探测器和文档各自算一套。
    const int chosen_chunk = desired_chunk;
    const std::size_t arena_bytes = arena_need(chosen_chunk, max_ctx_);
    const FinalizeReserveInput final_in = make_reserve_input(max_ctx_, chosen_chunk, arena_bytes);
    const std::size_t planned_fixed_bytes = estimate_fixed_post_load_bytes(final_in);
    const std::size_t planned_taps_bytes = estimate_taps_prompt_bytes(final_in);
    const std::size_t planned_post_kv_reserve = estimate_finalize_reserve_bytes(final_in);
    const std::size_t planned_mtp_kv_bytes =
        native_mtp_ ? estimate_mtp_kv_bytes(model_, max_ctx_) : 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t needed_with_reserve = planned_post_kv_reserve + vram_reserve_bytes_;
    SEPPIA_CHECK(free_bytes >= needed_with_reserve,
                 "qwen38: prefill chunk=" + std::to_string(chosen_chunk) + " needs fixed " +
                     std::to_string(planned_fixed_bytes >> 20) + " + arena " +
                     std::to_string(arena_bytes >> 20) + " + taps " +
                     std::to_string(planned_taps_bytes >> 20) + " + slack " +
                     std::to_string(k_runtime_slack_bytes >> 20) + " = " +
                     std::to_string(planned_post_kv_reserve >> 20) + " MiB after KV, plus " +
                     std::to_string(vram_reserve_bytes_ >> 20) + " MiB reserve, but only " +
                     std::to_string(free_bytes >> 20) +
                     " MiB free; lower prefill chunk or --vram-reserve");
    prefill_chunk_ = chosen_chunk;
    prefill_arena_ = cuda::DeviceBuffer(arena_bytes);
    if (drafter_ || native_mtp_) {
        const std::size_t tap_row_bytes = static_cast<std::size_t>(num_taps_) *
                                          static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        taps_prompt_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(prefill_chunk_) * tap_row_bytes);
        const int verify_rows = wide_suffix_enabled_ ? k_wide_verify_rows : 8;
        taps_verify_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(verify_rows) * tap_row_bytes);
        const int logits_rows = wide_suffix_enabled_ ? k_wide_head_rows : 8;
        verify_logits_ =
            cuda::DeviceBuffer(static_cast<std::size_t>(logits_rows) * model_.vocab_size *
                               sizeof(float));
        if (wide_suffix_enabled_) {
            verify_hidden_dev_ = cuda::DeviceBuffer(
                static_cast<std::size_t>(k_wide_verify_rows) * model_.hidden * sizeof(uint16_t));
        }
        const std::size_t gdn_qkv_dim = static_cast<std::size_t>(2 * model_.gdn_k_heads +
                                                                 model_.gdn_v_heads) *
                                         static_cast<std::size_t>(model_.gdn_head_dim);
        gdn_stash_qkv_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_gdn_layers) * 8 * gdn_qkv_dim *
                                            sizeof(uint16_t));
        gdn_stash_a_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_gdn_layers) * 8 *
                                          model_.gdn_v_heads * sizeof(uint16_t));
        gdn_stash_b_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_gdn_layers) * 8 *
                                          model_.gdn_v_heads * sizeof(uint16_t));
        gdn_commit_tmp_ = cuda::DeviceBuffer(
            static_cast<std::size_t>(k_wide_verify_rows) * gdn_qkv_dim * sizeof(uint16_t) +
            static_cast<std::size_t>(k_wide_verify_rows) * model_.gdn_v_heads *
                model_.gdn_head_dim * sizeof(uint16_t) +
            static_cast<std::size_t>(k_wide_verify_rows) * model_.gdn_v_heads * sizeof(float) * 2 +
            4096);
        if (wide_suffix_enabled_) {
            const std::size_t qkv_layer_bytes =
                static_cast<std::size_t>(k_wide_verify_rows) * gdn_qkv_dim * sizeof(uint16_t);
            const std::size_t ba_layer_bytes =
                static_cast<std::size_t>(k_wide_verify_rows) * model_.gdn_v_heads * sizeof(uint16_t);
            wide_gdn_stash_qkv_ =
                cuda::PinnedHost(static_cast<std::size_t>(k_gdn_layers) * qkv_layer_bytes);
            wide_gdn_stash_a_ =
                cuda::PinnedHost(static_cast<std::size_t>(k_gdn_layers) * ba_layer_bytes);
            wide_gdn_stash_b_ =
                cuda::PinnedHost(static_cast<std::size_t>(k_gdn_layers) * ba_layer_bytes);
            wide_gdn_commit_stash_ =
                cuda::DeviceBuffer(qkv_layer_bytes + 2 * ba_layer_bytes);
        }
        spec_count_host_ = cuda::PinnedHost(1024);
        spec_tokens_host_ = cuda::PinnedHost(1024);
        spec_argmax_host_ = cuda::PinnedHost(1024);
        spec_batch_host_ = cuda::PinnedHost(1024);
    }
    if (native_mtp_) {
        const std::size_t hbytes = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        mtp_hidden_stage_ = cuda::DeviceBuffer(
            static_cast<std::size_t>(prefill_chunk_) * hbytes);
        mtp_pending_h_ = cuda::DeviceBuffer(hbytes);
        mtp_h_buf_a_ = cuda::DeviceBuffer(hbytes);
        mtp_h_buf_b_ = cuda::DeviceBuffer(hbytes);
        mtp_tokens_stage_ = cuda::DeviceBuffer(
            static_cast<std::size_t>(std::max({prefill_chunk_, 64, k_wide_verify_rows})) *
            sizeof(int32_t));
        mtp_argmax_dev_ = cuda::DeviceBuffer(64);
        mtp_argmax_host_ = cuda::PinnedHost(64);
        if (const char* e = std::getenv("QWEN38_MTP_CONF")) {
            mtp_conf_tau_base_ = std::clamp(static_cast<float>(std::atof(e)), 0.0f, 1.0f);
        }
        if (const char* e = std::getenv("QWEN38_MTP_CONF_ADAPT")) {
            mtp_conf_adapt_ = std::atoi(e) != 0;
        }
        if (const char* e = std::getenv("QWEN38_MTP_CONF_TARGET")) {
            mtp_conf_target_ = std::clamp(static_cast<float>(std::atof(e)), 0.0f, 1.0f);
        }
        if (const char* e = std::getenv("QWEN38_MTP_CONF_GAIN")) {
            mtp_conf_gain_ = static_cast<float>(std::atof(e));
        }
        mtp_conf_tau_ = mtp_conf_tau_base_;
        mtp_conf_ewma_ = mtp_conf_target_;
        mtp_shortlist_init();
    }
    log::info("qwen38: prefill chunk=" + std::to_string(prefill_chunk_) + " arena=" +
              std::to_string(arena_bytes >> 20) + " MiB");

    const int vocab = model_.vocab_size;
    dev_tokens_ = cuda::DeviceBuffer(static_cast<std::size_t>(prefill_chunk_) * sizeof(int32_t));
    dev_logits_ = cuda::DeviceBuffer(static_cast<std::size_t>(vocab) * sizeof(float));
    prefix_logits_ = cuda::DeviceBuffer(static_cast<std::size_t>(vocab) * sizeof(float));
    dev_out_token_ = cuda::DeviceBuffer(64);
    dev_pos_ = cuda::DeviceBuffer(64);
    dev_rope_pos_ = cuda::DeviceBuffer(64);
    {
        const auto hb = kernels::head::workspace_bytes(kernels::head::k_fast_max_rows);
        spec_head_scratch_ = cuda::DeviceBuffer(hb.scratch_bytes);
        spec_head_counters_ = cuda::DeviceBuffer(hb.counter_bytes);
        CUDA_CHECK(cudaMemsetAsync(spec_head_counters_.data(), 0, hb.counter_bytes,
                                   stream_.get()));
    }
    pos_host_ = cuda::PinnedHost(64);
    rope_pos_host_ = cuda::PinnedHost(64);
    tok_feed_host_ = cuda::PinnedHost(64);
    graph_enabled_ = std::getenv("QWEN38_NO_GRAPH") == nullptr &&
                     std::getenv("QWEN38_PROFILE") == nullptr;
    penalty_dev_ = cuda::DeviceBuffer(models::penalty_dev_bytes(vocab));
    penalty_host_ = cuda::PinnedHost(models::penalty_host_bytes());
    token_host_ = cuda::PinnedHost(64);
    models::bind_penalty_dev(penalty_dev_.data(), vocab, penalty_buf_);
    models::bind_penalty_host(penalty_host_.data(), penalty_buf_);
    {
        const int words = kernels::head::bitmask_words(vocab);
        const int stride_words = kernels::head::bitmask_stride_words(vocab);
        bitmask_host_.assign(static_cast<std::size_t>(stride_words), 0);
        bitmask_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(stride_words) *
                                          sizeof(uint32_t));
        bitmask_buf_ = models::BitmaskBuf{
            .host_words = bitmask_host_.data(),
            .dev_words = static_cast<uint32_t*>(bitmask_dev_.data()),
            .words = words,
            .stride_words = stride_words,
        };
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));

    init_prefix_ram_store(options);

    if (const char* mb = std::getenv("QWEN38_GEMVBENCH"); mb != nullptr && mb[0] == '1') {
        auto run_case = [&](const weights::Dense& w, const char* tag) {
            const int M = 1;
            const int N = w.rows;
            const int K = w.cols;
            cuda::DeviceBuffer x_bf(static_cast<std::size_t>(M) * K * sizeof(__nv_bfloat16));
            cuda::DeviceBuffer y_f32(static_cast<std::size_t>(M) * N * sizeof(float));
            cuda::DeviceBuffer y_bf(static_cast<std::size_t>(M) * N * sizeof(__nv_bfloat16));
            CUDA_CHECK(cudaMemsetAsync(x_bf.data(), 0x3e, x_bf.bytes(), stream_.get()));
            auto bench = [&](const std::string& name, auto&& fn) {
                for (int i = 0; i < 3000; ++i) fn();
                CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
                cudaEvent_t a = nullptr;
                cudaEvent_t b = nullptr;
                CUDA_CHECK(cudaEventCreate(&a));
                CUDA_CHECK(cudaEventCreate(&b));
                const int reps = 500;
                CUDA_CHECK(cudaEventRecord(a, stream_.get()));
                for (int i = 0; i < reps; ++i) fn();
                CUDA_CHECK(cudaEventRecord(b, stream_.get()));
                CUDA_CHECK(cudaEventSynchronize(b));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
                char buf[192];
                std::snprintf(buf, sizeof(buf), "gemvbench %s %s: %.4f ms (M=%d N=%d K=%d)", tag,
                              name.c_str(), ms / reps, M, N, K);
                log::info(buf);
                CUDA_CHECK(cudaEventDestroy(a));
                CUDA_CHECK(cudaEventDestroy(b));
            };
            bench("gemv_bf16", [&] {
                kernels::dense::gemv_bf16(x_bf.data(), M, K, w, y_bf.data(), facts_, paths_,
                                          stream_.get());
            });
            bench("gemv_f32", [&] {
                kernels::dense::gemv(x_bf.data(), M, K, w, static_cast<float*>(y_f32.data()),
                                     facts_, paths_, stream_.get());
            });
            bench("gemv_bf16_prepared", [&] {
                kernels::dense::gemv_bf16_prepared(x_bf.data(), M, K, w, y_bf.data(), facts_, paths_,
                                                   stream_.get(), 0);
            });
        };
        run_case(weights_->layers[0].mlp.gate, "mlp_gate");
        run_case(weights_->layers[0].mlp.down, "mlp_down");
        run_case(weights_->layers[0].gdn.qkv, "gdn_qkv");
        run_case(weights_->layers[0].gdn.z, "gdn_z");
        run_case(weights_->layers[0].mlp.gate, "mlp_gate_end");
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    }

    if (const char* pb = std::getenv("QWEN38_PBENCH"); pb != nullptr && pb[0] == '1') {
        struct Case {
            const weights::Dense* w;
            const char* tag;
            int layers;
        };
        const LayerWeights& gdn_lw = weights_->layers[0];
        const LayerWeights& full_lw = weights_->layers[k_full_interval - 1];
        const Case cases[] = {
            {&gdn_lw.gdn.qkv, "gdn_qkv", k_gdn_layers},
            {&gdn_lw.gdn.z, "gdn_z", k_gdn_layers},
            {&gdn_lw.gdn.out, "gdn_out", k_gdn_layers},
            {&full_lw.attn.q, "attn_qg", k_full_layers},
            {&full_lw.attn.k, "attn_k", k_full_layers},
            {&full_lw.attn.v, "attn_v", k_full_layers},
            {&full_lw.attn.o, "attn_out", k_full_layers},
            {&gdn_lw.mlp.gate, "mlp_gate", k_layers},
            {&gdn_lw.mlp.up, "mlp_up", k_layers},
            {&gdn_lw.mlp.down, "mlp_down", k_layers},
        };
        struct Stats {
            double deq, quant, gemm, fused;
        };
        auto run_case = [&](const Case& cs, int M, int reps, bool measure, Stats* out) {
            const weights::Dense& w = *cs.w;
            const int N = w.rows;
            const int K = w.cols;
            cuda::DeviceBuffer w_i8(static_cast<std::size_t>(N) * K);
            cuda::DeviceBuffer w_sc(static_cast<std::size_t>(N) * sizeof(float));
            cuda::DeviceBuffer x_bf(static_cast<std::size_t>(M) * K * sizeof(__nv_bfloat16));
            cuda::DeviceBuffer x_i8(static_cast<std::size_t>(M) * K);
            cuda::DeviceBuffer x_sc(static_cast<std::size_t>(M) * sizeof(float));
            cuda::DeviceBuffer y_bf(static_cast<std::size_t>(M) * N * sizeof(__nv_bfloat16));
            CUDA_CHECK(cudaMemsetAsync(x_bf.data(), 0x3e, x_bf.bytes(), stream_.get()));
            auto measure_fn = [&](auto&& fn) {
                cudaEvent_t a = nullptr, b = nullptr;
                CUDA_CHECK(cudaEventCreate(&a));
                CUDA_CHECK(cudaEventCreate(&b));
                CUDA_CHECK(cudaEventRecord(a, stream_.get()));
                for (int i = 0; i < reps; ++i) fn();
                CUDA_CHECK(cudaEventRecord(b, stream_.get()));
                CUDA_CHECK(cudaEventSynchronize(b));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
                CUDA_CHECK(cudaEventDestroy(a));
                CUDA_CHECK(cudaEventDestroy(b));
                return static_cast<double>(ms) / reps;
            };
            auto deq_fn = [&] {
                kernels::dense::dequant_int8_rows(w, static_cast<int8_t*>(w_i8.data()),
                                                  static_cast<float*>(w_sc.data()), stream_.get());
            };
            auto quant_fn = [&] {
                kernels::dense::quantize_act_int8(x_bf.data(), 1, M, M, K,
                                                  static_cast<int8_t*>(x_i8.data()),
                                                  static_cast<float*>(x_sc.data()), stream_.get());
            };
            auto gemm_fn = [&] {
                kernels::dense::w8a8_gemm(
                    kernels::dense::W8A8Gemm{
                        .x_i8 = x_i8.data(), .ldx = K, .w_i8 = w_i8.data(), .ldw = K,
                        .x_scales = static_cast<const float*>(x_sc.data()),
                        .w_scales = static_cast<const float*>(w_sc.data()),
                        .y_bf16 = y_bf.data(), .ldy = N, .m = M, .n = N, .k = K,
                        .w_sign_mag = false,
                    },
                    facts_, stream_.get());
            };
            const bool has_fused = kernels::dense::supports_w8a8_gemm_s8tc(w, M, N, facts_);
            auto fused_fn = [&] {
                kernels::dense::w8a8_gemm_s8tc(
                    kernels::dense::W8A8GemmS8tc{
                        .x_i8 = x_i8.data(), .ldx = K, .w = &w,
                        .x_scales = static_cast<const float*>(x_sc.data()),
                        .y_bf16 = y_bf.data(), .ldy = N, .m = M,
                    },
                    facts_, stream_.get());
            };
            deq_fn();
            quant_fn();
            CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
            constexpr int kBlocks = 5;
            double deq[kBlocks], q[kBlocks], gemm[kBlocks], fused[kBlocks];
            for (int blk = 0; blk < kBlocks; ++blk) {
                deq[blk] = measure_fn(deq_fn);
                q[blk] = measure_fn(quant_fn);
                gemm[blk] = measure_fn(gemm_fn);
                fused[blk] = has_fused ? measure_fn(fused_fn) : 0.0;
            }
            auto median = [](double* v, int n) {
                std::sort(v, v + n);
                return v[n / 2];
            };
            const double md = median(deq, kBlocks);
            const double mq = median(q, kBlocks);
            const double mg = median(gemm, kBlocks);
            const double mf = median(fused, kBlocks);
            if (measure) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "pbench M=%d %-9s N=%5d K=%5d dequant=%.3fms quant=%.3fms gemm=%.3fms "
                              "fused=%.3fms",
                              M, cs.tag, N, K, md, mq, mg, mf);
                log::info(buf);
            }
            if (out) {
                out->deq = md;
                out->quant = mq;
                out->gemm = mg;
                out->fused = mf;
            }
        };
        // Burn-in to lift the GPU out of idle clocks before timing (several seconds of steady work).
        for (int pass = 0; pass < 8; ++pass) {
            for (const Case& cs : cases) run_case(cs, 1024, 25, false, nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        const int m_values[] = {1024, 2048};
        for (const int M : m_values) {
            double tot_deq = 0.0, tot_q = 0.0, tot_gemm = 0.0, tot_fused = 0.0;
            for (const Case& cs : cases) run_case(cs, M, 10, false, nullptr);
            for (const Case& cs : cases) {
                Stats st{};
                run_case(cs, M, 20, true, &st);
                tot_deq += cs.layers * st.deq;
                tot_q += cs.layers * st.quant;
                tot_gemm += cs.layers * st.gemm;
                tot_fused += cs.layers * st.fused;
            }
            const double old_total = tot_deq + tot_q + tot_gemm;
            const double fused_total = tot_q + tot_fused;
            char buf[320];
            std::snprintf(buf, sizeof(buf),
                          "pbench summary M=%d: dequant=%.1fms quant=%.1fms gemm=%.1fms "
                          "fused=%.1fms old_total=%.1fms fused_total=%.1fms gain=%.1f%%",
                          M, tot_deq, tot_q, tot_gemm, tot_fused, old_total, fused_total,
                          100.0 * (old_total - fused_total) / old_total);
            log::info(buf);
            CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    std::size_t free_after = 0;
    std::size_t total_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_after));
    SEPPIA_CHECK(free_after >= vram_reserve_bytes_,
                 "qwen38: post-allocation free VRAM " +
                     std::to_string(free_after >> 20) + " MiB is below --vram-reserve " +
                     std::to_string(vram_reserve_bytes_ >> 20) + " MiB (fixed=" +
                     std::to_string(planned_fixed_bytes >> 20) + " MiB, arena=" +
                     std::to_string(arena_bytes >> 20) + " MiB, taps=" +
                     std::to_string(planned_taps_bytes >> 20) + " MiB, kv=" +
                     std::to_string(kv_bytes_total_ >> 20) + " MiB, mtp_kv=" +
                     std::to_string(planned_mtp_kv_bytes >> 20) + " MiB)");
    log::info("qwen38: memory budget: fixed=" + std::to_string(planned_fixed_bytes >> 20) +
              " MiB arena=" + std::to_string(arena_bytes >> 20) + " MiB taps=" +
              std::to_string(planned_taps_bytes >> 20) + " MiB kv=" +
              std::to_string(kv_bytes_total_ >> 20) + " MiB mtp_kv=" +
              std::to_string(planned_mtp_kv_bytes >> 20) + " MiB reserve=" +
              std::to_string(vram_reserve_bytes_ >> 20) + " MiB free_after=" +
              std::to_string(free_after >> 20) + " MiB (free_before_budget=" +
              std::to_string(free_before_budget >> 20) + " MiB)");
    ready_s_ = seconds_since(t_start);
    log::info("qwen38: ready (" + std::string(facts_.name.data()) + ", " +
              std::to_string(max_ctx_) + " ctx, kv=" + std::string(kv::name_of(kv_fmt_)) + ")");
}

Qwen38Engine::~Qwen38Engine() noexcept {
    if (stream_) {
        (void)cudaStreamSynchronize(stream_.get());
    }
    prefix_ram_store_.reset();
    if (graph_exec_ != nullptr) (void)cudaGraphExecDestroy(graph_exec_);
    if (graph_ != nullptr) (void)cudaGraphDestroy(graph_);
    for (cudaGraphExec_t g : spec_verify_graph_) {
        if (g != nullptr) (void)cudaGraphExecDestroy(g);
    }
}

void Qwen38Engine::mtp_forward_batch(const int32_t* token_ids_dev, int tokens, int pos0,
                                     const __nv_bfloat16* hidden_in_dev, bool pack_only,
                                     __nv_bfloat16* out_last_hidden) {
    SEPPIA_CHECK(weights_->mtp.present, "qwen38: MTP weights missing");
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());
    void* const arena = pack_only ? prefill_arena_.data() : decode_arena_.data();
    const std::size_t arena_bytes = pack_only ? prefill_arena_.bytes() : decode_arena_.bytes();
    nn::Ctx c = nn::Ctx::over(arena, arena_bytes, stream_.get());
    mtp_forward_batch_ctx(c, token_ids_dev, tokens, pos0, hidden_in_dev, pack_only,
                          out_last_hidden);
}

void Qwen38Engine::mtp_forward_batch_ctx(nn::Ctx& c, const int32_t* token_ids_dev, int tokens,
                                         int pos0, const __nv_bfloat16* hidden_in_dev,
                                         bool pack_only, __nv_bfloat16* out_last_hidden) {
    SEPPIA_CHECK(weights_->mtp.present, "qwen38: MTP weights missing");
    const int hidden = model_.hidden;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int qg_dim = 2 * q_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const kernels::attn::GqaShape shape{q_heads, kv_heads, head_dim};
    constexpr std::size_t kElementBytes = sizeof(__nv_bfloat16);
    auto s0 = c.scope();

    auto e = c.alloc<__nv_bfloat16>(tokens, hidden);
    nn::Embedding emb{};
    emb.table = weights_->embed;
    emb.paths = &paths_;
    emb.forward(c, token_ids_dev, tokens, e);
    if (weights_->hadamard && weights_->had_inv_embed) {
        auto inv = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (!c.is_measuring()) {
            kernels::dense::hadamard_transform(e.data, tokens, hidden, weights_->had_signs5120,
                                               false, true, inv.data, c.stream);
        }
        e.data = inv.data;
    }

    auto cat = c.alloc<__nv_bfloat16>(tokens, 2 * hidden);
    const bool mtp_fuse_init =
        tokens == 1 && hidden > 0 && hidden <= 8192 && (hidden & 7) == 0;
    if (mtp_fuse_init) {
        if (!c.is_measuring()) {
            kernels::norm::mtp_embed_norms_cat(e.data, hidden_in_dev, weights_->mtp.enorm,
                                               weights_->mtp.hnorm, hidden, model_.rms_norm_eps,
                                               cat.data, c.stream);
        }
    } else {
        auto en = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (!c.is_measuring()) {
            kernels::norm::rms_norm(e.data, weights_->mtp.enorm, tokens, hidden,
                                    model_.rms_norm_eps, en.data, c.stream);
        }
        auto hn = c.alloc<__nv_bfloat16>(tokens, hidden);
        if (!c.is_measuring()) {
            kernels::norm::rms_norm(hidden_in_dev, weights_->mtp.hnorm, tokens, hidden,
                                    model_.rms_norm_eps, hn.data, c.stream);
        }
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                cat.data, static_cast<std::size_t>(2 * hidden) * kElementBytes, en.data,
                static_cast<std::size_t>(hidden) * kElementBytes,
                static_cast<std::size_t>(hidden) * kElementBytes, static_cast<std::size_t>(tokens),
                cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemcpy2DAsync(
                cat.data + hidden, static_cast<std::size_t>(2 * hidden) * kElementBytes, hn.data,
                static_cast<std::size_t>(hidden) * kElementBytes,
                static_cast<std::size_t>(hidden) * kElementBytes, static_cast<std::size_t>(tokens),
                cudaMemcpyDeviceToDevice, c.stream));
        }
    }

    auto u = c.alloc<__nv_bfloat16>(tokens, hidden);
    DenseLinear lin{};
    lin.facts = &facts_;
    lin.paths = &paths_;
    lin.w = weights_->mtp.eh_proj;
    lin.forward(c, nn::Tensor<const __nv_bfloat16>{cat.data, tokens, 2 * hidden}, u);

    auto xa = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
    auto v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
    DenseLinear lin_k{};
    lin_k.facts = &facts_;
    lin_k.paths = &paths_;
    lin_k.w = weights_->mtp.attn.k;
    DenseLinear lin_v{};
    lin_v.facts = &facts_;
    lin_v.paths = &paths_;
    lin_v.w = weights_->mtp.attn.v;
    DenseLinear lin_q{};
    lin_q.facts = &facts_;
    lin_q.paths = &paths_;
    lin_q.w = weights_->mtp.attn.q;
    const bool mtp_share_q8 =
        tokens >= 1 && tokens <= 8 && lin_k.can_use_preq_gemv(tokens) &&
        lin_v.can_use_preq_gemv(tokens) &&
        (pack_only || lin_q.can_use_preq_gemv(tokens));
    if (!c.is_measuring()) {
        if (mtp_share_q8) {
            kernels::dense::norm_q8_1(u.data, weights_->mtp.attn_norm, tokens, hidden,
                                      model_.rms_norm_eps, xa.data, true, c.stream, 0);
        } else {
            kernels::norm::rms_norm(u.data, weights_->mtp.attn_norm, tokens, hidden,
                                    model_.rms_norm_eps, xa.data, c.stream);
        }
    }
    const nn::Tensor<const __nv_bfloat16> xa_t{xa.data, tokens, hidden};
    if (mtp_share_q8) {
        lin_k.forward_preq_gemv(c, xa_t, k, 0);
        lin_v.forward_preq_gemv(c, xa_t, v, 0);
    } else {
        lin_k.forward(c, xa_t, k);
        lin_v.forward(c, xa_t, v);
    }

    auto qg = c.alloc<__nv_bfloat16>(tokens, pack_only ? q_dim : qg_dim);
    __nv_bfloat16* q_ptr = nullptr;
    if (pack_only) {
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemsetAsync(qg.data, 0,
                                       static_cast<std::size_t>(tokens) * q_dim * kElementBytes,
                                       c.stream));
        }
        q_ptr = qg.data;
    } else {
        if (mtp_share_q8) {
            lin_q.forward_preq_gemv(c, xa_t, qg, 0);
        } else {
            lin_q.forward(c, xa_t, qg);
        }
        auto q = c.alloc<__nv_bfloat16>(tokens, q_dim);
        q_ptr = q.data;
        if (!c.is_measuring()) {
            ops::q_extract_rmsnorm(qg.data, weights_->mtp.attn.q_norm, q_ptr, tokens, q_heads,
                                   head_dim, model_.rms_norm_eps, c.stream);
        }
    }
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(k.data, weights_->mtp.attn.k_norm, tokens * kv_heads, head_dim,
                                model_.rms_norm_eps, k.data, c.stream);
    }

    kernels::rope::Args ra{};
    ra.q = q_ptr;
    ra.k = k.data;
    ra.tokens = tokens;
    ra.q_heads = q_heads;
    ra.kv_heads = kv_heads;
    ra.q_row_stride = q_dim;
    ra.k_row_stride = kv_dim;
    ra.pos_offset = static_cast<int64_t>(pos0) + rope_pos_delta_;
    ra.positions = nullptr;
    ra.pos_stride = 1;
    ra.params.theta = model_.rope_theta;
    ra.params.head_dim = head_dim;
    ra.params.rotary_dim = rotary_dim;
    if (!c.is_measuring()) kernels::rope::apply_neox(ra, c.stream);

    kernels::attn::GqaPackKv pk{};
    pk.format = kv::Format::bf16;
    pk.k = k.data;
    pk.v = v.data;
    pk.tokens = tokens;
    pk.pos0 = pos0;
    pk.pos_dev = nullptr;
    pk.k_cache = mtp_k_buf_.data();
    pk.v_cache = mtp_v_buf_.data();
    pk.aux_cache = nullptr;
    pk.k_sink = nullptr;
    pk.v_sink = nullptr;
    pk.k_win = nullptr;
    pk.v_win = nullptr;
    pk.shape = shape;
    if (!c.is_measuring()) kernels::attn::gqa_pack_kv(pk, c.stream);
    if (pack_only) return;

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_dim);
    const std::size_t ws_bytes = kernels::attn::gqa_decode_scratch_bytes(tokens, shape);
    auto ws = c.alloc_ws(ws_bytes);
    kernels::attn::GqaDecode dec{};
    dec.q = q_ptr;
    dec.gate = qg.data + head_dim;
    dec.gate_head_stride = 2 * head_dim;
    dec.gate_row_stride = qg_dim;
    dec.m = tokens;
    dec.format = kv::Format::bf16;
    dec.k_cache = mtp_k_buf_.data();
    dec.v_cache = mtp_v_buf_.data();
    dec.aux_cache = nullptr;
    dec.k_sink = nullptr;
    dec.v_sink = nullptr;
    dec.k_win = nullptr;
    dec.v_win = nullptr;
    dec.pos0 = pos0;
    dec.pos_dev = nullptr;
    dec.max_ctx_tokens = max_ctx_ + 16;
    dec.selected_blocks = nullptr;
    dec.top_blocks = 0;
    dec.compress_ratio = 4;
    dec.budget_tokens = max_ctx_ + 16;
    dec.scale = 0.0f;
    dec.scratch = ws.data;
    dec.scratch_bytes = ws.bytes;
    dec.out = attn_out.data;
    dec.shape = shape;
    dec.sms = facts_.sms;
    if (!c.is_measuring()) kernels::attn::gqa_decode(dec, c.stream);

    DenseLinear lin_o{};
    lin_o.facts = &facts_;
    lin_o.paths = &paths_;
    lin_o.w = weights_->mtp.attn.o;
    auto x2 = c.alloc<__nv_bfloat16>(tokens, hidden);
    nn::Mlp mlp{};
    mlp.fc1.w = weights_->mtp.mlp.gate;
    mlp.fc1.facts = &facts_;
    mlp.fc1.paths = &paths_;
    mlp.up.w = weights_->mtp.mlp.up;
    mlp.up.facts = &facts_;
    mlp.up.paths = &paths_;
    mlp.fc2.w = weights_->mtp.mlp.down;
    mlp.fc2.facts = &facts_;
    mlp.fc2.paths = &paths_;
    mlp.act = nn::Activation::swiglu;
    const bool mtp_post_share = tokens >= 1 && tokens <= 8;
    if (mtp_post_share) {
        auto mix = c.alloc<__nv_bfloat16>(tokens, hidden);
        lin_o.forward(c, nn::Tensor<const __nv_bfloat16>{attn_out.data, tokens, q_dim}, mix);
        if (!c.is_measuring()) {
            kernels::dense::add_norm_q8_1(u.data, mix.data, weights_->mtp.post_norm, tokens,
                                          hidden, model_.rms_norm_eps, x2.data, true, c.stream, 0);
        }
        mlp_add_to_preq(c, mlp, nn::Tensor<const __nv_bfloat16>{x2.data, tokens, hidden}, u, 0);
    } else {
        lin_o.add_to(c, nn::Tensor<const __nv_bfloat16>{attn_out.data, tokens, q_dim}, u);
        if (!c.is_measuring()) {
            kernels::norm::rms_norm(u.data, weights_->mtp.post_norm, tokens, hidden,
                                    model_.rms_norm_eps, x2.data, c.stream);
        }
        mlp.add_to(c, nn::Tensor<const __nv_bfloat16>{x2.data, tokens, hidden}, u);
    }

    SEPPIA_CHECK(out_last_hidden != nullptr, "qwen38: MTP output hidden missing");
    if (!c.is_measuring()) {
        kernels::norm::rms_norm(u.data + static_cast<std::size_t>(tokens - 1) * hidden,
                                weights_->mtp.shared_head_norm, 1, hidden, model_.rms_norm_eps,
                                out_last_hidden, c.stream);
    }
}

void Qwen38Engine::mtp_shortlist_init() {
    if (!native_mtp_) return;
    int requested = 16384;
    if (const char* e = std::getenv("QWEN38_MTP_SHORTLIST"); e != nullptr) {
        requested = std::atoi(e);
    }
    if (requested <= 0) return;
    const weights::Dense& hw = weights_->lm_head;
    const auto fmt = hw.format;
    const bool fmt_ok =
        hw.layout == weights::DenseLayout::row_major && hw.row_map == nullptr &&
        (fmt == weights::DenseFormat::q6_k || fmt == weights::DenseFormat::q8_0 ||
         fmt == weights::DenseFormat::q4_k || fmt == weights::DenseFormat::q5_k ||
         fmt == weights::DenseFormat::q3_k || fmt == weights::DenseFormat::q4_0 ||
         fmt == weights::DenseFormat::q5_0 || fmt == weights::DenseFormat::iq4_xs ||
         fmt == weights::DenseFormat::q2_0 || fmt == weights::DenseFormat::pq2_0 ||
         fmt == weights::DenseFormat::ptq1_0);
    const int total = std::min(requested, hw.rows);
    if (!fmt_ok || total < 1024 || total >= hw.rows) {
        log::info("qwen38: MTP draft shortlist disabled (lm_head fmt/layout unsupported or size)");
        return;
    }
    const int hot = std::min(512, total / 8);
    const int prefix = total - hot;
    mtp_shortlist_prefix_ = prefix;
    mtp_shortlist_hot_ = hot;
    mtp_shortlist_size_ = total;
    mtp_shortlist_cursor_ = 0;
    mtp_shortlist_host_.resize(static_cast<std::size_t>(total));
    for (int i = 0; i < prefix; ++i) mtp_shortlist_host_[static_cast<std::size_t>(i)] = i;
    for (int i = 0; i < hot; ++i) {
        mtp_shortlist_host_[static_cast<std::size_t>(prefix + i)] = prefix + i;
    }
    mtp_shortlist_dev_ = cuda::DeviceBuffer(static_cast<std::size_t>(total) * sizeof(int32_t));
    mtp_logits_host_ = cuda::PinnedHost(static_cast<std::size_t>(total) * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(mtp_shortlist_dev_.data(), mtp_shortlist_host_.data(),
                               static_cast<std::size_t>(total) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    mtp_shortlist_ok_ = true;
    mtp_shortlist_active_ = true;
    mtp_shortlist_slow_verify_ =
        (fmt == weights::DenseFormat::iq1_s || fmt == weights::DenseFormat::iq1_m);
    if (const char* sa = std::getenv("QWEN38_MTP_SL_ADAPT"); sa != nullptr && sa[0] == '1') {
        mtp_shortlist_slow_verify_ = true;
    }
    log::info("qwen38: MTP draft shortlist enabled (prefix=" + std::to_string(prefix) +
              ", hot=" + std::to_string(hot) + ", total=" + std::to_string(total) + ")");
    if (mtp_conf_tau_base_ > 0.0f) {
        log::info("qwen38: MTP draft confidence cutoff enabled (tau=" +
                  std::to_string(mtp_conf_tau_base_) +
                  (mtp_conf_adapt_ ? ", adaptive, target=" + std::to_string(mtp_conf_target_) +
                                         ", gain=" + std::to_string(mtp_conf_gain_)
                                   : ", fixed") +
                  ")");
    }
}

void Qwen38Engine::mtp_shortlist_add(int32_t tok) {
    if (!mtp_shortlist_ok_ || tok < 0 || tok >= weights_->lm_head.rows) return;
    const int slot = mtp_shortlist_prefix_ + mtp_shortlist_cursor_;
    mtp_shortlist_host_[static_cast<std::size_t>(slot)] = tok;
    auto* dev = static_cast<int32_t*>(mtp_shortlist_dev_.data());
    CUDA_CHECK(cudaMemcpyAsync(dev + slot, &tok, sizeof(int32_t), cudaMemcpyHostToDevice,
                               stream_.get()));
    mtp_shortlist_cursor_ = (mtp_shortlist_cursor_ + 1) % mtp_shortlist_hot_;
}

int32_t Qwen38Engine::mtp_argmax_row(const __nv_bfloat16* hidden_row, float* peak_prob) {
    const int hidden = model_.hidden;
    const int vocab = model_.vocab_size;
    if (peak_prob != nullptr) *peak_prob = 1.0f;
    nn::Ctx c = nn::Ctx::over(decode_arena_.data(), decode_arena_.bytes(), stream_.get());
    auto sc = c.scope();
    const __nv_bfloat16* head_in = hidden_row;
    if (weights_->hadamard) {
        auto rot = c.alloc<__nv_bfloat16>(1, hidden);
        kernels::dense::hadamard_transform(hidden_row, 1, hidden, weights_->had_signs5120, false,
                                           false, rot.data, c.stream);
        head_in = rot.data;
    }
    weights::Dense head_w = weights_->lm_head;
    int out_vocab = vocab;
    const bool use_shortlist = mtp_shortlist_ok_ && mtp_shortlist_active_;
    if (use_shortlist) {
        head_w.rows = mtp_shortlist_size_;
        head_w.row_map = static_cast<const int32_t*>(mtp_shortlist_dev_.data());
        out_vocab = mtp_shortlist_size_;
    }
    auto logits = c.alloc<float>(1, out_vocab);
    nn::LmHead head{};
    head.w = head_w;
    head.facts = &facts_;
    head.paths = &paths_;
    head.forward(c, nn::Tensor<const __nv_bfloat16>{head_in, 1, hidden},
                 nn::Tensor<float>{logits.data, 1, out_vocab});
    if (peak_prob != nullptr && use_shortlist && mtp_logits_host_.data() != nullptr) {
        // Confidence cutoff only needs the shortlist distribution. Downloading the 16K-float
        // row and reducing on the host avoids adding a new CUDA reduction kernel.
        const auto count = static_cast<std::size_t>(out_vocab);
        auto* const host = reinterpret_cast<float*>(mtp_logits_host_.data());
        CUDA_CHECK(cudaMemcpyAsync(host, logits.data, count * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_.get()));
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        int best = 0;
        float z0 = host[0];
        for (int i = 1; i < out_vocab; ++i) {
            if (host[static_cast<std::size_t>(i)] > z0) {
                z0 = host[static_cast<std::size_t>(i)];
                best = i;
            }
        }
        // Match upstream Qwen4's top-k peak probability: normalize over the top-8 distinct
        // token logits only, not over the whole vocabulary distribution (which is far flatter
        // and miscalibrated for tau in the 0.6-0.9 range). The rolling shortlist can contain
        // the same token id in its prefix and hot regions, so dedupe by token id.
        constexpr int kConfTopK = 8;
        std::array<float, kConfTopK> top{};
        std::array<int32_t, kConfTopK> top_ids{};
        top.fill(-1e30f);
        top_ids.fill(-1);
        for (int i = 0; i < out_vocab; ++i) {
            const float v = host[static_cast<std::size_t>(i)];
            if (v <= top[kConfTopK - 1]) continue;
            const int32_t orig =
                use_shortlist ? mtp_shortlist_host_[static_cast<std::size_t>(i)] : i;
            bool duplicate = false;
            for (int k = 0; k < kConfTopK; ++k) {
                if (top_ids[static_cast<std::size_t>(k)] == orig) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;
            int pos = kConfTopK - 1;
            while (pos > 0 && v > top[static_cast<std::size_t>(pos - 1)]) {
                top[static_cast<std::size_t>(pos)] = top[static_cast<std::size_t>(pos - 1)];
                top_ids[static_cast<std::size_t>(pos)] =
                    top_ids[static_cast<std::size_t>(pos - 1)];
                --pos;
            }
            top[static_cast<std::size_t>(pos)] = v;
            top_ids[static_cast<std::size_t>(pos)] = orig;
        }
        float sum = 1.0f;
        for (int i = 1; i < kConfTopK; ++i) {
            const float v = top[static_cast<std::size_t>(i)];
            if (v > -1e30f) sum += std::exp(v - top[0]);
        }
        *peak_prob = 1.0f / sum;
        return use_shortlist ? mtp_shortlist_host_[static_cast<std::size_t>(best)] : best;
    }
    nn::Sampler sampler{};
    sampler.params.temperature = 0.0f;
    sampler.params.top_k = 0;
    sampler.params.top_p = 1.0f;
    sampler.params.min_p = 0.0f;
    sampler.params.softcap = 0.0f;
    auto* const argmax_dev = reinterpret_cast<int32_t*>(mtp_argmax_dev_.data());
    sampler.argmax(c, nn::Tensor<const float>{logits.data, 1, out_vocab}, argmax_dev, out_vocab,
                   {});
    CUDA_CHECK(cudaMemcpyAsync(mtp_argmax_host_.data(), argmax_dev, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    const int32_t idx = *reinterpret_cast<const int32_t*>(mtp_argmax_host_.data());
    return use_shortlist ? mtp_shortlist_host_[static_cast<std::size_t>(idx)] : idx;
}

void Qwen38Engine::mtp_reset() {
    mtp_committed_pos_ = 0;
    mtp_draft_count_ = 0;
    mtp_drafts_ready_ = false;
    mtp_draft_limit_ =
        (mtp_shortlist_ok_ && mtp_shortlist_slow_verify_)
            ? std::min(2, mtp_draft_max_)
            : mtp_draft_max_;
    mtp_low_streak_ = 0;
    mtp_full_streak_ = 0;
    mtp_rounds_ = 0;
    mtp_acc_ema_ = 0.0f;
    mtp_conf_tau_ = mtp_conf_tau_base_;
    mtp_conf_ewma_ = mtp_conf_target_;
    mtp_shortlist_active_ = mtp_shortlist_ok_;
    if (mtp_suffix_) {
        mtp_suffix_->reset();
        mtp_suffix_aimd_.reset();
    }
}

void Qwen38Engine::mtp_note_prompt(const int32_t* tokens, int n, const uint16_t* taps,
                                   int start_pos) {
    const int hidden = model_.hidden;
    if (mtp_suffix_ && n > 0) {
        mtp_suffix_->append(start_pos, std::span<const int32_t>(tokens, static_cast<std::size_t>(n)));
    }
    auto run_pack = [&](const __nv_bfloat16* hidden_base, const int32_t* token_host, int count,
                        int pos0) {
        constexpr int kMtpChunk = 64;
        for (int off = 0; off < count; off += kMtpChunk) {
            const int len = std::min(kMtpChunk, count - off);
            CUDA_CHECK(cudaMemcpyAsync(mtp_tokens_stage_.data(), token_host + off,
                                       static_cast<std::size_t>(len) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            mtp_forward_batch(reinterpret_cast<const int32_t*>(mtp_tokens_stage_.data()), len,
                              pos0 + off, hidden_base + static_cast<std::size_t>(off) * hidden,
                              true, nullptr);
        }
    };
    const auto* hbase = reinterpret_cast<const __nv_bfloat16*>(taps);
    for (int i = std::max(0, n - 64); i < n; ++i) mtp_shortlist_add(tokens[i]);
    if (start_pos == 0) {
        if (n >= 2) run_pack(hbase, tokens + 1, n - 1, 0);
        mtp_committed_pos_ = std::max(0, n - 1);
    } else {
        auto* stage = reinterpret_cast<__nv_bfloat16*>(mtp_hidden_stage_.data());
        CUDA_CHECK(cudaMemcpyAsync(stage, mtp_pending_h_.data(),
                                   static_cast<std::size_t>(hidden) * sizeof(uint16_t),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
        if (n > 1) {
            CUDA_CHECK(cudaMemcpyAsync(stage + hidden, taps,
                                       static_cast<std::size_t>(n - 1) * hidden * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, stream_.get()));
        }
        run_pack(stage, tokens, n, start_pos - 1);
        mtp_committed_pos_ = start_pos + n - 1;
    }
    CUDA_CHECK(cudaMemcpyAsync(mtp_pending_h_.data(),
                               taps + static_cast<std::size_t>(n - 1) * hidden,
                               static_cast<std::size_t>(hidden) * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, stream_.get()));
}

void Qwen38Engine::mtp_draft_recursive(int32_t first_draft, int start_hidden_slot,
                                       float first_conf) {
    SEPPIA_CHECK(mtp_draft_max_ >= 1 && mtp_draft_max_ <= 7, "qwen38: invalid MTP draft count");
    mtp_draft_count_ = 1;
    mtp_draft_host_[0] = first_draft;
    auto slot_ptr = [&](int slot) {
        return slot == 0 ? reinterpret_cast<__nv_bfloat16*>(mtp_h_buf_a_.data())
                         : reinterpret_cast<__nv_bfloat16*>(mtp_h_buf_b_.data());
    };
    int cur_slot = start_hidden_slot;
    const int limit = std::clamp(mtp_draft_limit_, 1, mtp_draft_max_);
    const bool conf_on = mtp_conf_tau_ > 0.0f && mtp_shortlist_ok_;
    float cum_prob = first_conf;
    for (int j = 1; j < limit; ++j) {
        // Match upstream Qwen4 MTP: keep the just-generated token, then stop extending the
        // chain once cumulative draft confidence falls below tau.
        if (conf_on && cum_prob < mtp_conf_tau_) break;
        const int32_t prev_tok = mtp_draft_host_[j - 1];
        CUDA_CHECK(cudaMemcpyAsync(mtp_tokens_stage_.data(), &prev_tok, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        const int next_slot = 1 - cur_slot;
        mtp_forward_batch(reinterpret_cast<const int32_t*>(mtp_tokens_stage_.data()), 1,
                          mtp_committed_pos_ + (j - 1), slot_ptr(cur_slot), false,
                          slot_ptr(next_slot));
        float tok_conf = 1.0f;
        mtp_draft_host_[j] = mtp_argmax_row(slot_ptr(next_slot), conf_on ? &tok_conf : nullptr);
        mtp_shortlist_add(mtp_draft_host_[j]);
        mtp_draft_count_ = j + 1;
        if (conf_on) cum_prob *= tok_conf;
        cur_slot = next_slot;
    }
}

void Qwen38Engine::mtp_propose(int32_t anchor_token, int token_pos) {
    SEPPIA_CHECK(mtp_committed_pos_ == token_pos - 1,
                 "qwen38: MTP prefill alignment mismatch at propose");
    mtp_shortlist_add(anchor_token);
    CUDA_CHECK(cudaMemcpyAsync(mtp_tokens_stage_.data(), &anchor_token, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    auto* h0 = reinterpret_cast<__nv_bfloat16*>(mtp_h_buf_a_.data());
    mtp_forward_batch(reinterpret_cast<const int32_t*>(mtp_tokens_stage_.data()), 1,
                      mtp_committed_pos_,
                      reinterpret_cast<const __nv_bfloat16*>(mtp_pending_h_.data()), false, h0);
    ++mtp_committed_pos_;
    if (mtp_suffix_) {
        // Suffix mode can cover the round; delay neural draft scoring until a suffix miss.
        mtp_drafts_ready_ = false;
    } else {
        const bool want_conf = mtp_conf_tau_ > 0.0f && mtp_shortlist_ok_;
        float first_conf = 1.0f;
        const int32_t first = mtp_argmax_row(h0, want_conf ? &first_conf : nullptr);
        mtp_draft_recursive(first, 0, first_conf);
        mtp_drafts_ready_ = true;
    }
}

void Qwen38Engine::mtp_ensure_drafts() {
    if (mtp_drafts_ready_) return;
    auto* h0 = reinterpret_cast<__nv_bfloat16*>(mtp_h_buf_a_.data());
    const bool want_conf = mtp_conf_tau_ > 0.0f && mtp_shortlist_ok_;
    float first_conf = 1.0f;
    const int32_t first = mtp_argmax_row(h0, want_conf ? &first_conf : nullptr);
    mtp_draft_recursive(first, 0, first_conf);
    mtp_drafts_ready_ = true;
}

void Qwen38Engine::mtp_advance(const int32_t* committed_tokens, int keep_rows,
                               const uint16_t* verified_taps, bool adapt) {
    SEPPIA_CHECK(keep_rows >= 1 && keep_rows <= k_wide_verify_rows,
                 "qwen38: invalid MTP advance rows");
    const int k_used = mtp_draft_count_;
    const int accepted = keep_rows - 1;
    if (adapt && mtp_conf_adapt_ && mtp_conf_tau_base_ > 0.0f && k_used > 0) {
        const float ratio =
            std::clamp(static_cast<float>(accepted) / static_cast<float>(k_used), 0.0f, 1.0f);
        mtp_conf_ewma_ += 0.15f * (ratio - mtp_conf_ewma_);
        const float want =
            mtp_conf_tau_base_ + mtp_conf_gain_ * std::max(0.0f, mtp_conf_target_ - mtp_conf_ewma_);
        mtp_conf_tau_ = std::clamp(want, mtp_conf_tau_base_, 0.90f);
    }
    if (adapt && std::getenv("QWEN38_MTP_ADAPT") == nullptr) {
        const int k_probe = std::max(k_used, 1);
        if (mtp_rounds_ == 0) {
            mtp_acc_ema_ = static_cast<float>(accepted);
        } else {
            mtp_acc_ema_ = 0.85f * mtp_acc_ema_ + 0.15f * static_cast<float>(accepted);
        }
        ++mtp_rounds_;
        auto adapt_limit = [&]() {
            int limit = mtp_draft_limit_;
            if (limit > 1) {
                if (accepted == 0) {
                    limit = std::max(1, limit / 2);
                    mtp_low_streak_ = 0;
                    mtp_full_streak_ = 0;
                } else if (accepted * 2 < k_probe) {
                    if (++mtp_low_streak_ >= 2) {
                        limit = std::max(1, limit - 1);
                        mtp_low_streak_ = 0;
                    }
                    mtp_full_streak_ = 0;
                } else if (accepted >= k_probe) {
                    mtp_low_streak_ = 0;
                    if (++mtp_full_streak_ >= 2) {
                        limit = std::min(mtp_draft_max_, limit + 1);
                        mtp_full_streak_ = 0;
                    }
                } else {
                    mtp_low_streak_ = 0;
                    mtp_full_streak_ = 0;
                }
            } else {
                if (accepted >= 1) {
                    mtp_low_streak_ = 0;
                    if (++mtp_full_streak_ >= 4) {
                        limit = std::min(mtp_draft_max_, 2);
                        mtp_full_streak_ = 0;
                    }
                } else {
                    mtp_full_streak_ = 0;
                }
            }
            mtp_draft_limit_ = std::clamp(limit, 1, mtp_draft_max_);
        };
        if (mtp_rounds_ < 8) {
            if (!(mtp_shortlist_active_ && mtp_shortlist_slow_verify_)) {
                mtp_draft_limit_ = mtp_draft_max_;
            }
        } else if (mtp_shortlist_active_) {
            if (mtp_shortlist_slow_verify_) {
                adapt_limit();
            } else {
                mtp_draft_limit_ = mtp_draft_max_;
            }
            if (mtp_acc_ema_ < 1.05f) {
                mtp_shortlist_active_ = false;
                mtp_draft_limit_ = mtp_draft_max_;
                mtp_low_streak_ = 0;
                mtp_full_streak_ = 0;
            }
        } else {
            adapt_limit();
            if (mtp_shortlist_ok_ && mtp_acc_ema_ > 1.8f) {
                mtp_shortlist_active_ = true;
                mtp_draft_limit_ = mtp_shortlist_slow_verify_
                                       ? std::min(2, mtp_draft_max_)
                                       : mtp_draft_max_;
                mtp_low_streak_ = 0;
                mtp_full_streak_ = 0;
            }
        }
    }
    for (int i = 0; i < keep_rows; ++i) mtp_shortlist_add(committed_tokens[i]);
    CUDA_CHECK(cudaMemcpyAsync(mtp_tokens_stage_.data(), committed_tokens,
                               static_cast<std::size_t>(keep_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    const int hidden = model_.hidden;
    auto* h0 = reinterpret_cast<__nv_bfloat16*>(mtp_h_buf_a_.data());
    auto* htmp = reinterpret_cast<__nv_bfloat16*>(mtp_h_buf_b_.data());
    const auto* stage = static_cast<const int32_t*>(mtp_tokens_stage_.data());
    const auto* taps = reinterpret_cast<const __nv_bfloat16*>(verified_taps);
    // MTP attention decode supports at most 8 rows per call; wide suffix rounds can commit up
    // to 128 rows, so replay them in sequential chunks of 8 against the MTP KV ring.
    for (int off = 0; off < keep_rows; off += 8) {
        const int len = std::min(8, keep_rows - off);
        __nv_bfloat16* const out =
            (off + len >= keep_rows) ? h0 : htmp;
        mtp_forward_batch(stage + off, len, mtp_committed_pos_ + off,
                          taps + static_cast<std::size_t>(off) * hidden, false, out);
    }
    mtp_committed_pos_ += keep_rows;
    // Keep the hidden of the last target-processed token for prefix-cache resumes.
    CUDA_CHECK(cudaMemcpyAsync(
        mtp_pending_h_.data(),
        reinterpret_cast<const uint16_t*>(verified_taps) +
            static_cast<std::size_t>(keep_rows - 1) * static_cast<std::size_t>(model_.hidden),
        static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
        stream_.get()));
    if (mtp_suffix_) {
        mtp_drafts_ready_ = false;
    } else {
        const bool want_conf = mtp_conf_tau_ > 0.0f && mtp_shortlist_ok_;
        float first_conf = 1.0f;
        const int32_t first = mtp_argmax_row(h0, want_conf ? &first_conf : nullptr);
        mtp_draft_recursive(first, 0, first_conf);
        mtp_drafts_ready_ = true;
    }
}

void Qwen38Engine::init_prefix_ram_store(const Options& options) {
    cache_isolation_ = options.cache_isolation;
    if (cache_isolation_ == tier::CacheIsolation::off) {
        log::info("qwen38: prefix caches disabled (cache_isolation=off)");
        return;
    }
    const char* env_mb = std::getenv("QWEN38_PREFIX_RAM_MB");
    std::size_t host_budget = 0;
    bool use_host = options.tier.host_mode != tier::HostMode::disabled;
    if (use_host) {
        if (env_mb != nullptr) {
            const std::size_t mb = env_size_t("QWEN38_PREFIX_RAM_MB", 0);
            host_budget = mb > (std::numeric_limits<std::size_t>::max() >> 20)
                              ? std::numeric_limits<std::size_t>::max()
                              : (mb << 20);
        } else if (options.tier.host_mode == tier::HostMode::fixed_bytes) {
            host_budget = options.tier.host_budget_bytes;
        } else {
            host_budget = kDefaultPrefixRamBudgetBytes;
        }
        if (host_budget < (std::size_t{1} << 20)) use_host = false;
    }
    const bool has_disk = options.tier.disk_dir.has_value() && !options.tier.disk_dir->empty() &&
                          options.tier.disk_budget_bytes.value_or(
                              tier::k_default_disk_budget_bytes) > 0;
    int min_tokens =
        options.tier.min_park_tokens > 0 ? options.tier.min_park_tokens : kDefaultPrefixRamMinTokens;
    if (std::getenv("QWEN38_PREFIX_RAM_MIN_TOKENS") != nullptr) {
        min_tokens = static_cast<int>(std::min<std::size_t>(
            std::max<std::size_t>(1, env_size_t("QWEN38_PREFIX_RAM_MIN_TOKENS",
                                                 static_cast<std::size_t>(min_tokens))),
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
    }
    prefix_ram_min_tokens_ = std::max(1, min_tokens);
    if (!use_host && !has_disk) {
        log::info("qwen38: prefix cache disabled");
        return;
    }

    tier::Settings hs = options.tier;
    if (use_host) {
        // Host pinned slab; auto_size + planned budget keeps the retry-on-pin-failure path.
        hs.host_mode = tier::HostMode::auto_size;
        hs.host_budget_bytes = 0;
        hs.planned_host_budget_bytes = host_budget;
    } else {
        hs.host_mode = tier::HostMode::disabled;
        hs.host_budget_bytes = 0;
        hs.planned_host_budget_bytes.reset();
    }
    hs.min_park_tokens = prefix_ram_min_tokens_;

    tier::Fingerprint fp{};
    fp.model_hash = qwen38_model_hash(options.model_path);
    fp.kv_format = kv_fmt_;
    fp.layout_version = kPrefixSnapshotVersion;
    fp.kv_page_tokens = static_cast<uint32_t>(kv::spec(kv_fmt_, model_.head_dim).block_tokens);
    fp.recurrent_state_dtype = tier::RecurrentStateDtype::fp32;
    prefix_fingerprint_ = fp;
    const std::size_t full_snapshot = prefix_snapshot_bytes(std::min(max_ctx_, 4096));
    const std::size_t host_plan = use_host ? std::min(full_snapshot, host_budget) : 0;
    prefix_ram_store_ = tier::make(hs, fp, host_plan);
    if (!prefix_ram_store_) {
        log::info("qwen38: prefix cache disabled (host pin unavailable and no disk)");
        return;
    }
    const tier::Stats st = prefix_ram_store_->stats();
    std::string mode = use_host ? "host" : "";
    if (has_disk) mode += mode.empty() ? "disk" : "+disk";
    const std::size_t actual_host = st.host ? st.host->budget_bytes : 0;
    const std::size_t actual_disk = st.disk ? st.disk->budget_bytes : 0;
    log::info("qwen38: prefix cache enabled: tier=" + mode +
              " host=" + std::to_string(actual_host >> 20) +
              " MiB disk=" + std::to_string(actual_disk >> 20) +
              " MiB min_tokens=" + std::to_string(prefix_ram_min_tokens_) +
              " snapshot(4k)=" + std::to_string(full_snapshot >> 20) + " MiB");
}

std::size_t Qwen38Engine::prefix_snapshot_bytes(int tokens) const noexcept {
    if (tokens <= 0) return 0;
    const std::size_t visits =
        kv_k_.empty() ? static_cast<std::size_t>(model_.full_visits) : kv_k_.size();
    const std::size_t kb = kernels::attn::gqa_k_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                      model_.head_dim);
    const std::size_t vb = kernels::attn::gqa_v_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                      model_.head_dim);
    const std::size_t ab = kernels::attn::gqa_aux_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                        model_.head_dim);
    std::size_t total = visits * (kb + vb + ab);
    if (kv::is_sealed(kv_fmt_)) {
        total += visits * 2 * (kv::seal_sink_visit_bytes(model_) +
                               kv::seal_win_visit_bytes(model_));
    }
    if (!state_bufs_.empty()) total += state_bufs_.back().bytes();
    total += static_cast<std::size_t>(model_.gdn_v_heads) * sizeof(int32_t);
    total += static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    return total;
}

void Qwen38Engine::append_prefix_snapshot_spans(int tokens,
                                                std::vector<ConstDeviceSpan>* out) const {
    if (tokens <= 0 || out == nullptr) return;
    const std::size_t visits = kv_k_.size();
    const std::size_t kb = kernels::attn::gqa_k_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                      model_.head_dim);
    const std::size_t vb = kernels::attn::gqa_v_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                      model_.head_dim);
    const std::size_t ab = kernels::attn::gqa_aux_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                        model_.head_dim);
    const bool sealed_kv = kv::is_sealed(kv_fmt_);
    const std::size_t fixed =
        sealed_kv ? 2 * (kv::seal_sink_visit_bytes(model_) + kv::seal_win_visit_bytes(model_))
                  : 0;
    for (std::size_t fi = 0; fi < visits; ++fi) {
        if (kb > 0 && kv_k_[fi] != nullptr) out->emplace_back(kv_k_[fi], kb);
        if (vb > 0 && kv_v_[fi] != nullptr) out->emplace_back(kv_v_[fi], vb);
        if (ab > 0 && kv_aux_[fi] != nullptr) out->emplace_back(kv_aux_[fi], ab);
        if (fixed > 0 && kv_k_sink_[fi] != nullptr) out->emplace_back(kv_k_sink_[fi], fixed);
    }
    if (!state_bufs_.empty() && state_bufs_.back().data() != nullptr) {
        out->emplace_back(state_bufs_.back().data(), state_bufs_.back().bytes());
    }
    if (gdn_head_counters_.data() != nullptr) {
        out->emplace_back(gdn_head_counters_.data(), gdn_head_counters_.bytes());
    }
    if (prefix_logits_.data() != nullptr) {
        out->emplace_back(prefix_logits_.data(), prefix_logits_.bytes());
    }
}

void Qwen38Engine::append_prefix_snapshot_spans(int tokens,
                                                std::vector<DeviceSpan>* out) const {
    if (tokens <= 0 || out == nullptr) return;
    const std::size_t visits = kv_k_.size();
    const std::size_t kb = kernels::attn::gqa_k_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                      model_.head_dim);
    const std::size_t vb = kernels::attn::gqa_v_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                      model_.head_dim);
    const std::size_t ab = kernels::attn::gqa_aux_bytes(kv_fmt_, tokens, model_.kv_heads,
                                                        model_.head_dim);
    const bool sealed_kv = kv::is_sealed(kv_fmt_);
    const std::size_t fixed =
        sealed_kv ? 2 * (kv::seal_sink_visit_bytes(model_) + kv::seal_win_visit_bytes(model_))
                  : 0;
    for (std::size_t fi = 0; fi < visits; ++fi) {
        if (kb > 0 && kv_k_[fi] != nullptr) out->emplace_back(kv_k_[fi], kb);
        if (vb > 0 && kv_v_[fi] != nullptr) out->emplace_back(kv_v_[fi], vb);
        if (ab > 0 && kv_aux_[fi] != nullptr) out->emplace_back(kv_aux_[fi], ab);
        if (fixed > 0 && kv_k_sink_[fi] != nullptr) out->emplace_back(kv_k_sink_[fi], fixed);
    }
    if (!state_bufs_.empty() && state_bufs_.back().data() != nullptr) {
        out->emplace_back(state_bufs_.back().data(), state_bufs_.back().bytes());
    }
    if (gdn_head_counters_.data() != nullptr) {
        out->emplace_back(gdn_head_counters_.data(), gdn_head_counters_.bytes());
    }
    if (prefix_logits_.data() != nullptr) {
        out->emplace_back(prefix_logits_.data(), prefix_logits_.bytes());
    }
}

bool Qwen38Engine::store_prefix_snapshot(std::span<const int32_t> tokens,
                                         std::span<const tier::ImageDigest> image_digests,
                                         uint64_t tenant_ns, bool warmed_prefix, bool checkpoint) {
    last_snapshot_stored_ = false;
    if (!prefix_ram_store_ || tokens.empty() ||
        tokens.size() < static_cast<std::size_t>(prefix_ram_min_tokens_) ||
        tokens.size() > static_cast<std::size_t>(max_ctx_)) {
        return false;
    }
    const int n = static_cast<int>(tokens.size());
    const std::size_t expect = prefix_snapshot_bytes(n);
    std::vector<ConstDeviceSpan> spans;
    spans.reserve(kv_k_.size() * 4 + 3);
    append_prefix_snapshot_spans(n, &spans);
    tier::Entry entry;
    entry.tokens.assign(tokens.begin(), tokens.end());
    entry.tenant_ns = tenant_ns;
    entry.warmed_prefix = warmed_prefix;
    entry.checkpoint = checkpoint;
    entry.image_digests = prefix_image_digests(image_digests, n);
    entry.runtime_metadata = {static_cast<int32_t>(kPrefixSnapshotVersion),
                              static_cast<int32_t>(kv_fmt_), max_ctx_, n};
    const auto stats_before = prefix_ram_store_->stats();
    const std::size_t before = stats_before.host ? stats_before.host->used_bytes : 0;
    const auto id = prefix_ram_store_->park(std::move(entry), spans, stream_.get(), 0);
    last_snapshot_stored_ = id.has_value();
    if (std::getenv("QWEN38_PREFIX_DEBUG") != nullptr) {
        log::info("qwen38 prefix cache debug: park tokens=" + std::to_string(n) +
                  " payload=" + std::to_string(expect >> 20) + " MiB id=" +
                  std::to_string(id.value_or(0)) + " warm=" +
                  std::to_string(warmed_prefix ? 1 : 0) + " host_used_before=" +
                  std::to_string(before >> 20) + " MiB");
    }
    return last_snapshot_stored_;
}

void Qwen38Engine::remember_live_prefix(std::vector<int32_t>&& tokens,
                                        std::span<const tier::ImageDigest> image_digests,
                                        uint64_t tenant_ns, bool allow_host_snapshot,
                                        bool warmed_prefix) {
    if (cache_isolation_ == tier::CacheIsolation::off) {
        prefix_cache_valid_ = false;
        prefix_cache_tokens_.clear();
        prefix_cache_image_digests_.clear();
        prefix_cache_tenant_ns_ = 0;
        return;
    }
    prefix_cache_tokens_ = std::move(tokens);
    prefix_cache_image_digests_ =
        prefix_image_digests(image_digests, static_cast<int>(prefix_cache_tokens_.size()));
    prefix_cache_tenant_ns_ = tenant_ns;
    prefix_cache_valid_ = true;
    if (allow_host_snapshot) {
        store_prefix_snapshot(prefix_cache_tokens_, prefix_cache_image_digests_, tenant_ns,
                              warmed_prefix);
    }
}

std::size_t Qwen38Engine::flush_kv_to_disk() {
    if (!prefix_ram_store_) return 0;
    return prefix_ram_store_->flush_to_disk();
}

WarmStats Qwen38Engine::warm_prefix(std::span<const int32_t> prefix) {
    if (prefix.empty()) {
        throw std::invalid_argument("Qwen38Engine::warm_prefix: prefix is empty");
    }
    if (static_cast<int>(prefix.size()) >= max_ctx_) {
        throw std::invalid_argument("Qwen38Engine::warm_prefix: prefix exceeds max_ctx_tokens");
    }
    warming_prefix_ = true;
    last_snapshot_stored_ = false;
    GenerateStats g;
    try {
        Prompt p{};
        p.ids = prefix;
        g = generate(p, 0, Sampling{}, {}, {});
    } catch (...) {
        warming_prefix_ = false;
        throw;
    }
    warming_prefix_ = false;
    const bool stored = last_snapshot_stored_;
    if (stored && prefix_ram_store_) (void)prefix_ram_store_->flush_to_disk();
    const tier::Kind kind = prefix_ram_store_ ? prefix_ram_store_->kind() : tier::Kind::host_ram;
    WarmStats out{};
    out.prefix_tokens = g.prompt_tokens;
    out.reused_tokens = g.reused_tokens;
    out.reuse = g.reuse;
    out.prefill_s = g.prefill_s;
    out.fingerprint = prefix_fingerprint_;
    if (prefix_ram_store_) out.parking = prefix_ram_store_->stats();
    out.parked = stored && (kind == tier::Kind::disk || kind == tier::Kind::host_and_disk);
    return out;
}

void Qwen38Engine::clear_caches(tier::TierMask mask) {
    CUDA_CHECK(cudaSetDevice(device_index_));
    if (stream_) {
        const cudaError_t err = cudaStreamSynchronize(stream_.get());
        if (err != cudaSuccess) {
            log::warn(std::string("qwen38: clear_caches sync failed: ") +
                      cudaGetErrorString(err));
            (void)cudaGetLastError();
        }
    }
    if (tier::has_tier(mask, tier::TierMask::l1_vram)) {
        prefix_cache_valid_ = false;
        mtp_cache_valid_ = false;
        drafter_cache_valid_ = false;
        prefix_cache_tokens_.clear();
        prefix_cache_image_digests_.clear();
        prefix_cache_tenant_ns_ = 0;
    }
    if (prefix_ram_store_ &&
        (tier::has_tier(mask, tier::TierMask::l2_ram) ||
         tier::has_tier(mask, tier::TierMask::l3_disk))) {
        prefix_ram_store_->clear(mask);
    }
}

LiveStats Qwen38Engine::live_stats() const {
    LiveStats st{};
    st.model_id = model_id_;
    st.gpu_name = std::string(facts_.name.data());
    st.gpu_cc = facts_.cc();
    st.gpu_sms = facts_.sms;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        st.vram_used_bytes = total_bytes - free_bytes;
        st.vram_total_bytes = total_bytes;
    }
    st.ready_s = ready_s_;
    st.precision_name = "qwen38 gguf dense (all-VRAM)";
    st.dense_summary = "Qwen3.8-27B dense hybrid";
    st.kv_format = kv_fmt_;
    st.kv_bytes = kv_bytes_total_;
    st.max_ctx_tokens = max_ctx_;
    st.used_ctx_tokens =
        prefix_cache_valid_ ? static_cast<int>(prefix_cache_tokens_.size()) : 0;
    st.prefill_chunk_tokens = prefill_chunk_;
    st.drafter = native_mtp_ ? draft::Kind::mtp
                             : (drafter_ ? drafter_->kind() : draft::Kind::none);
    st.has_vision = vision_ != nullptr;
    if (prefix_ram_store_) st.parking = prefix_ram_store_->stats();
    return st;
}

GenerateStats Qwen38Engine::generate(
    const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    const std::function<void(int, int)>& on_prefill,
    const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs,
    const std::function<void(int, int)>& on_prefill_progress) {
    (void)on_prefill_progress;
    if (prompt.ids.empty()) {
        throw std::invalid_argument("Qwen38Engine::generate: prompt is empty");
    }
    const bool has_images = !prompt.images.empty();
    if (has_images && vision_ == nullptr) {
        throw std::invalid_argument(
            "Qwen38Engine::generate: prompt contains images but vision is disabled or mmproj "
            "was not found");
    }
    std::vector<tier::ImageDigest> image_digests;
    if (has_images) image_digests = compute_image_digests(prompt.images, vision_grid());
    if (max_new_tokens < 0) {
        throw std::invalid_argument("Qwen38Engine::generate: max_new_tokens must be non-negative");
    }
    const bool want_logprobs = sampling.logprobs || static_cast<bool>(on_token_logprobs);
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt_tokens >= max_ctx_) {
        throw std::invalid_argument("Qwen38Engine::generate: prompt of " +
                                    std::to_string(prompt_tokens) + " tokens does not fit max_ctx " +
                                    std::to_string(max_ctx_));
    }
    CUDA_CHECK(cudaSetDevice(device_index_));
    kernels::dense::Q8WorkspaceScope q8_scope(q8_workspace_.data(), q8_workspace_.bytes());

    bool want_spec = (drafter_ != nullptr || native_mtp_) &&
                           sampling.temperature <= 0.0f && sampling.forced.empty() &&
                           sampling.constraint == nullptr && !sampling.has_logit_modifiers() &&
                           !want_logprobs && std::getenv("QWEN38_NO_SPEC") == nullptr;
    const char* no_cache_env = std::getenv("QWEN38_NO_PREFIX_CACHE");
    const bool prefix_cache_enabled =
        cache_isolation_ != tier::CacheIsolation::off &&
        std::getenv("QWEN38_SPEC_SELFTEST") == nullptr &&
        (no_cache_env == nullptr || no_cache_env[0] != '1');
    const uint64_t tenant_ns =
        tier::effective_tenant_ns(cache_isolation_, prompt.tenant_ns);
    const bool live_images_ok = tier::image_digests_match_prefix(
        prefix_cache_image_digests_, image_digests,
        static_cast<int64_t>(prefix_cache_tokens_.size()));
    const PrefixReusePlan reuse_plan =
        prefix_cache_enabled && prefix_cache_valid_ && prefix_cache_tenant_ns_ == tenant_ns &&
                live_images_ok
            ? plan_prefix_reuse(prefix_cache_tokens_, prompt.ids, true)
            : PrefixReusePlan{};
    bool reuse_hit = reuse_plan.hit();
    if (std::getenv("QWEN38_PREFIX_DEBUG") != nullptr) {
        log::info("qwen38 prefix debug: valid=" + std::to_string(prefix_cache_valid_ ? 1 : 0) +
                  " cached=" + std::to_string(prefix_cache_tokens_.size()) +
                  " prompt=" + std::to_string(prompt_tokens) +
                  " hit=" + std::to_string(reuse_hit ? 1 : 0));
    }
    const bool spec_state_ready =
        !(drafter_ || native_mtp_)
            ? true
            : (native_mtp_ ? mtp_cache_valid_ : drafter_cache_valid_);
    bool live_skipped_for_spec = false;
    if (reuse_hit && want_spec && !spec_state_ready) {
        log::info("qwen38: prefix cache skipped to rebuild speculative state");
        reuse_hit = false;
        live_skipped_for_spec = true;
    }
    int reuse_tokens = reuse_hit ? reuse_plan.reuse_tokens : 0;
    bool exact_reuse = reuse_hit && reuse_plan.exact;
    bool from_ram = false;
    bool spec_disabled_for_ram = false;
    std::vector<int32_t> state_tokens;
    if (reuse_hit) state_tokens = prefix_cache_tokens_;

    // No live prefix match (or the live state is ineligible): look for a host-RAM snapshot.
    // When a live hit was skipped to rebuild speculative state, run the full prefill instead so
    // MTP/DFlash2 state is actually rebuilt for this prompt.
    if (prefix_cache_enabled && !live_skipped_for_spec && prefix_ram_store_ &&
        prompt_tokens >= prefix_ram_min_tokens_) {
        const auto ram = prefix_ram_store_->find_prefix(prompt.ids, prefix_ram_min_tokens_,
                                                        tenant_ns, image_digests);
        if (ram && ram->matched_tokens > reuse_tokens) {
            const int n = ram->matched_tokens;
            const auto meta = prefix_ram_store_->meta(ram->id);
            bool meta_ok = meta && meta->entry.tokens.size() == static_cast<std::size_t>(n) &&
                           meta->entry.tenant_ns == tenant_ns &&
                           meta->entry.image_digests ==
                               prefix_image_digests(image_digests, n) &&
                           meta->payload_bytes == prefix_snapshot_bytes(n) &&
                           meta->entry.runtime_metadata.size() >= 4 &&
                           meta->entry.runtime_metadata[0] ==
                               static_cast<int32_t>(kPrefixSnapshotVersion) &&
                           meta->entry.runtime_metadata[1] == static_cast<int32_t>(kv_fmt_) &&
                           meta->entry.runtime_metadata[2] == max_ctx_ &&
                           meta->entry.runtime_metadata[3] == n &&
                           std::equal(meta->entry.tokens.begin(), meta->entry.tokens.end(),
                                      prompt.ids.begin());
            if (!meta_ok) {
                log::warn("qwen38: prefix RAM snapshot metadata mismatch; dropping id=" +
                          std::to_string(ram->id));
                prefix_ram_store_->remove(ram->id);
            } else {
                std::vector<DeviceSpan> dst;
                dst.reserve(kv_k_.size() * 4 + 3);
                append_prefix_snapshot_spans(n, &dst);
                std::size_t dst_bytes = 0;
                for (const auto& s : dst) dst_bytes += s.packed_bytes();
                const bool restored =
                    dst_bytes == meta->payload_bytes &&
                    prefix_ram_store_->restore(ram->id, dst, stream_.get());
                if (!restored) {
                    log::warn("qwen38: prefix RAM restore failed id=" + std::to_string(ram->id));
                } else {
                    reuse_hit = true;
                    from_ram = true;
                    reuse_tokens = n;
                    exact_reuse = (n == prompt_tokens);
                    state_tokens = meta->entry.tokens;
                    if (want_spec) {
                        want_spec = false;
                        spec_disabled_for_ram = true;
                    }
                    log::info("qwen38: prefix RAM restore hit tokens=" + std::to_string(n) +
                              " suffix=" + std::to_string(prompt_tokens - n) +
                              " payload=" + std::to_string(meta->payload_bytes >> 20) +
                              " MiB exact=" + std::to_string(exact_reuse ? 1 : 0) +
                              " spec_disabled=" + std::to_string(spec_disabled_for_ram ? 1 : 0));
                }
            }
        }
    }

    // Any request that mutates engine state invalidates the cache until its clean end.
    prefix_cache_valid_ = false;
    mtp_cache_valid_ = false;
    drafter_cache_valid_ = false;
    prefix_cache_tokens_.clear();
    prefix_cache_image_digests_.clear();
    prefix_cache_tenant_ns_ = 0;
    if (from_ram) {
        // Host snapshots intentionally omit MTP/DFlash2 state; drop any stale spec state.
        if (native_mtp_) mtp_reset();
        if (drafter_) drafter_->reset(stream_.get());
    } else if (!reuse_hit) {
        CUDA_CHECK(cudaMemsetAsync(state_bufs_.back().data(), 0, state_bufs_.back().bytes(),
                                   stream_.get()));
        if (native_mtp_) mtp_reset();
        if (drafter_) drafter_->reset(stream_.get());
    }

    rope_pos_delta_ = 0;
    std::vector<int32_t> mrope_thw;
    std::vector<int32_t> sanitized_ids;
    const int32_t* prompt_ids = prompt.ids.data();
    struct EncodedImage {
        int begin;
        int end;
        cuda::DeviceBuffer emb;
    };
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        std::vector<VisionPromptImageInput> vision_inputs;
        vision_inputs.reserve(prompt.images.size());
        for (const PromptImage& im : prompt.images) {
            if (!im.rgb || im.rgb->empty()) {
                throw std::invalid_argument(
                    "Qwen38Engine::generate: invalid image span or image data");
            }
            vision_inputs.push_back(
                VisionPromptImageInput{im.token_pos, im.width_px, im.height_px});
        }
        const VisionPromptPlan plan = plan_vision_prompt(prompt_tokens, vision_inputs);
        mrope_thw = plan.mrope_thw;
        for (std::size_t i = 0; i < plan.images.size(); ++i) {
            const VisionPromptImageSpan& span = plan.images[i];
            if (span.token_end <= reuse_tokens) continue;
            const PromptImage& im = prompt.images[i];
            encoded_imgs.push_back(EncodedImage{
                span.token_pos, span.token_end,
                vision_->encode(im.rgb->data(), im.height_px, im.width_px)});
        }
        if (draft::has_negative_tokens(prompt.ids)) {
            const int32_t img_pad =
                model_.ple_image_token_id > 0 ? model_.ple_image_token_id : int32_t{248056};
            draft::sanitize_tokens(prompt.ids, sanitized_ids, img_pad);
            prompt_ids = sanitized_ids.data();
        }
        rope_pos_delta_ = plan.rope_pos_delta;
        log::info("qwen38: vision prompt images=" + std::to_string(prompt.images.size()) +
                  " image_tokens=" + std::to_string(plan.image_tokens) +
                  " mrope_delta=" + std::to_string(rope_pos_delta_));
    }
    if (drafter_) drafter_->set_rope_pos_offset(rope_pos_delta_, stream_.get());
    if (want_spec && reuse_tokens > 0 && mtp_suffix_) {
        // Live prefix reuse keeps MTP state, but suffix history may contain the previous
        // request's uncommitted anchor; rebuild it from the exact cached prefix.
        mtp_suffix_->reset();
        mtp_suffix_aimd_.reset();
        mtp_suffix_->append(0, std::span<const int32_t>(prompt_ids, reuse_tokens));
    }

    if (!want_spec && !spec_disabled_for_ram && (drafter_ || native_mtp_)) {
        log::info("qwen38 spec disabled: temp=" + std::to_string(sampling.temperature) +
                  " forced=" + std::to_string(sampling.forced.size()) +
                  " constraint=" + std::to_string(sampling.constraint ? 1 : 0) +
                  " modifiers=" + std::to_string(sampling.has_logit_modifiers() ? 1 : 0) +
                  " logprobs=" + std::to_string(want_logprobs ? 1 : 0) +
                  " images=" + std::to_string(prompt.images.size()) +
                  " nospec=" + std::to_string(std::getenv("QWEN38_NO_SPEC") != nullptr));
    }
    GenerateStats stats{};
    stats.prompt_tokens = prompt_tokens;
    stats.reused_tokens = reuse_tokens;
    stats.cache_created_tokens = prompt_tokens - reuse_tokens;
    stats.reuse = reuse_tokens > 0
                      ? (from_ram ? ReuseMode::parked : ReuseMode::extend)
                      : ReuseMode::none;
    if (reuse_tokens > 0) {
        log::info("qwen38: prefix cache hit src=" + std::string(from_ram ? "ram" : "vram") +
                  " reused=" + std::to_string(reuse_tokens) +
                  " suffix=" + std::to_string(prompt_tokens - reuse_tokens) +
                  " exact=" + std::to_string(exact_reuse ? 1 : 0) +
                  " spec=" + std::to_string(want_spec ? 1 : 0));
    }
    const auto t0 = std::chrono::steady_clock::now();
    int budget = max_new_tokens;
    if (!sampling.forced.empty()) {
        budget = std::min(budget, static_cast<int>(sampling.forced.size()));
    }
    const int ctx_budget = max_ctx_ - prompt_tokens;
    const bool hit_ctx_cap = budget > ctx_budget;
    if (hit_ctx_cap) budget = std::max(0, ctx_budget);
    if (on_prefill) on_prefill(reuse_tokens, prompt_tokens - reuse_tokens);

    if (drafter_ != nullptr && !has_images && std::getenv("QWEN38_SPEC_SELFTEST") != nullptr) {
        // Compare three paths on the same 8 tokens from a zero state, row by row:
        //   seq  : n sequential m=1 decode steps (true greedy reference)
        //   pref : single batched m=n forward, verify=false (normal prefill kernels)
        //   ver  : single batched m=n forward, verify=true  (speculative verification kernels)
        // Logits, argmax and taps of every row must match across all three.
        const int n = 8;
        std::vector<int32_t> tt(n);
        for (int i = 0; i < n; ++i) tt[i] = prompt.ids[static_cast<std::size_t>(i % prompt_tokens)];
        cuda::DeviceBuffer tok_dev(static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(tok_dev.data(), tt.data(), static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        const int vocab = model_.vocab_size;
        const std::size_t log_bytes = static_cast<std::size_t>(n) * vocab * sizeof(float);
        cuda::DeviceBuffer lg_seq(log_bytes), lg_pref(log_bytes), lg_ver(log_bytes);
        const std::size_t tap_row = static_cast<std::size_t>(num_taps_) * model_.hidden;
        const std::size_t tap_bytes = std::size_t(n) * tap_row * sizeof(uint16_t);
        cuda::DeviceBuffer tp_seq(tap_bytes), tp_pref(tap_bytes), tp_ver(tap_bytes);
        auto zero_state = [&]() {
            CUDA_CHECK(cudaMemsetAsync(state_bufs_.back().data(), 0, state_bufs_.back().bytes(),
                                       stream_.get()));
        };
        auto* const seq_taps = static_cast<uint16_t*>(tp_seq.data());
        auto* const pref_taps = static_cast<uint16_t*>(tp_pref.data());
        auto* const ver_taps = static_cast<uint16_t*>(tp_ver.data());
        auto* const seq_logits = static_cast<float*>(lg_seq.data());
        // seq: one token at a time on the normal decode path.
        zero_state();
        for (int r = 0; r < n; ++r) {
            forward(static_cast<const int32_t*>(tok_dev.data()) + r, 1, r, true, 0, false,
                    seq_taps + static_cast<std::size_t>(r) * tap_row, nullptr, false);
            CUDA_CHECK(cudaMemcpyAsync(seq_logits + static_cast<std::size_t>(r) * vocab,
                                       dev_logits_.data(), static_cast<std::size_t>(vocab) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_.get()));
        }
        zero_state();
        forward(static_cast<const int32_t*>(tok_dev.data()), n, 0, false, -1, false, pref_taps,
                static_cast<float*>(lg_pref.data()), false);
        zero_state();
        forward(static_cast<const int32_t*>(tok_dev.data()), n, 0, false, -1, false, ver_taps,
                static_cast<float*>(lg_ver.data()), true);
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        std::vector<float> hs(log_bytes / sizeof(float)), hp(log_bytes / sizeof(float)),
            hv(log_bytes / sizeof(float));
        CUDA_CHECK(cudaMemcpy(hs.data(), lg_seq.data(), log_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hp.data(), lg_pref.data(), log_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv.data(), lg_ver.data(), log_bytes, cudaMemcpyDeviceToHost));
        std::vector<uint16_t> ts(std::size_t(n) * tap_row), tp(std::size_t(n) * tap_row),
            tv(std::size_t(n) * tap_row);
        CUDA_CHECK(cudaMemcpy(ts.data(), tp_seq.data(), tap_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tp.data(), tp_pref.data(), tap_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tv.data(), tp_ver.data(), tap_bytes, cudaMemcpyDeviceToHost));
        auto argmax_of = [&](const std::vector<float>& h, int r) {
            int best = 0;
            for (int v = 1; v < vocab; ++v)
                if (h[static_cast<std::size_t>(r) * vocab + v] >
                    h[static_cast<std::size_t>(r) * vocab + best])
                    best = v;
            return best;
        };
        for (int r = 0; r < n; ++r) {
            const int a_s = argmax_of(hs, r);
            const int a_p = argmax_of(hp, r);
            const int a_v = argmax_of(hv, r);
            float d_pv = 0.0f, d_sv = 0.0f, d_sp = 0.0f;
            for (int v = 0; v < vocab; ++v) {
                const std::size_t idx = static_cast<std::size_t>(r) * vocab + v;
                d_pv = std::max(d_pv, std::fabs(hp[idx] - hv[idx]));
                d_sv = std::max(d_sv, std::fabs(hs[idx] - hv[idx]));
                d_sp = std::max(d_sp, std::fabs(hs[idx] - hp[idx]));
            }
            int tap_pv = 0, tap_sv = 0, tap_sp = 0;
            for (std::size_t i = 0; i < tap_row; ++i) {
                const std::size_t idx = static_cast<std::size_t>(r) * tap_row + i;
                if (std::abs(static_cast<int>(tp[idx]) - static_cast<int>(tv[idx])) > 1) ++tap_pv;
                if (std::abs(static_cast<int>(ts[idx]) - static_cast<int>(tv[idx])) > 1) ++tap_sv;
                if (std::abs(static_cast<int>(ts[idx]) - static_cast<int>(tp[idx])) > 1) ++tap_sp;
            }
            log::info("spec selftest row=" + std::to_string(r) + " argmax seq=" +
                      std::to_string(a_s) + " pref=" + std::to_string(a_p) + " ver=" +
                      std::to_string(a_v) + " maxdiff pref~ver=" + std::to_string(d_pv) +
                      " seq~ver=" + std::to_string(d_sv) + " seq~pref=" + std::to_string(d_sp) +
                      " tap_diff pref~ver=" + std::to_string(tap_pv) + " seq~ver=" +
                      std::to_string(tap_sv) + " seq~pref=" + std::to_string(tap_sp));
        }
        zero_state();
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    }

    // Short prompts (<=256 tokens) run as a single small-GEMM/int8 chunk; longer prompts are
    // split into evenly balanced chunks <= prefill_chunk_ so every chunk stays on the W8A8 int8
    // GEMM path (no tiny tail chunk falling back to bf16 weight dequantization).
    auto trace = [](const char* msg) {
        if (std::getenv("QWEN38_TRACE") != nullptr) log::info(std::string("trace: ") + msg);
    };
    trace("generate enter");
    const int suffix_tokens = prompt_tokens - reuse_tokens;
    int prefill_step = suffix_tokens;
    if (suffix_tokens > kernels::dense::k_small_gemm_max_m) {
        const int n_chunks = (suffix_tokens + prefill_chunk_ - 1) / prefill_chunk_;
        prefill_step = (suffix_tokens + n_chunks - 1) / n_chunks;
    }
    std::vector<int> checkpoint_positions;
    if (prefix_cache_enabled && prefix_ram_store_ && prompt_tokens >= prefix_ram_min_tokens_) {
        std::array<int, 4> raw_splits = prompt.checkpoint_splits;
        const int split_count = std::clamp(prompt.checkpoint_split_count, 0, 4);
        if (std::getenv("QWEN38_PREFIX_DEBUG") != nullptr) {
            std::string dbg = "qwen38 prefix debug: splits=" + std::to_string(split_count);
            for (int i = 0; i < split_count; ++i) {
                dbg += " " + std::to_string(raw_splits[static_cast<std::size_t>(i)]);
            }
            dbg += " prompt=" + std::to_string(prompt_tokens) +
                   " reuse=" + std::to_string(reuse_tokens);
            log::info(dbg);
        }
        std::sort(raw_splits.begin(), raw_splits.begin() + split_count);
        for (int i = 0; i < split_count; ++i) {
            const int pos = raw_splits[static_cast<std::size_t>(i)];
            if (pos < prefix_ram_min_tokens_ || pos <= reuse_tokens || pos >= prompt_tokens) continue;
            bool inside_image = false;
            for (const tier::ImageDigest& img : image_digests) {
                if (img.token_count > 0 && img.start_token < pos &&
                    pos < img.start_token + img.token_count) {
                    inside_image = true;
                    break;
                }
            }
            if (inside_image) continue;
            if (checkpoint_positions.empty() || pos > checkpoint_positions.back()) {
                checkpoint_positions.push_back(pos);
            }
        }
    }
    prefill_unpack_cache_.reset();
    prefill_unpack_tokens_ = 0;
    if (reuse_tokens == 0 && kv::is_sealed(kv_fmt_) && prompt_tokens > prefill_step &&
        prompt_tokens <= kernels::attn::k_gqa_prefill_unpack_max_kv &&
        std::getenv("QWEN38_NO_UNPACK_CACHE") == nullptr) {
        const std::size_t elems =
            static_cast<std::size_t>(model_.full_visits) * static_cast<std::size_t>(prompt_tokens) *
            static_cast<std::size_t>(model_.kv_heads) * static_cast<std::size_t>(model_.head_dim);
        const std::size_t cache_bytes = elems * 2 * sizeof(uint16_t);
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            free_b > cache_bytes + vram_reserve_bytes_) {
            prefill_unpack_cache_ = cuda::DeviceBuffer(cache_bytes);
            prefill_unpack_tokens_ = prompt_tokens;
            log::info("qwen38: seal prefill unpack cache=" +
                      std::to_string(cache_bytes >> 20) + " MiB tokens=" +
                      std::to_string(prompt_tokens));
        } else {
            (void)cudaGetLastError();
        }
    }
    cuda::DeviceBuffer mrope_dev_buf;
    cuda::DeviceBuffer vis_stage;
    std::vector<int32_t> vis_rows_host;
    if (has_images) {
        const std::size_t cap = static_cast<std::size_t>(std::max(prefill_step, 1));
        mrope_dev_buf = cuda::DeviceBuffer(cap * 3u * sizeof(int32_t));
        vis_stage = cuda::DeviceBuffer(cap * static_cast<std::size_t>(model_.hidden) *
                                       sizeof(__nv_bfloat16));
    }
    if (suffix_tokens == 0) {
        // Exact cached prompt: restore the logits captured at the cached state's end.
        CUDA_CHECK(cudaMemcpyAsync(dev_logits_.data(), prefix_logits_.data(),
                                   static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    std::size_t next_checkpoint = 0;
    for (int off = reuse_tokens; off < prompt_tokens;) {
        trace("prefill chunk forward");
        if (cancel.is_requested()) {
            prefill_unpack_cache_.reset();
            prefill_unpack_tokens_ = 0;
            stats.prefill_s = seconds_since(t0);
            stats.ttft_s = stats.prefill_s;
            stats.finish = FinishReason::cancelled;
            return stats;
        }
        int n = std::min(prefill_step, prompt_tokens - off);
        bool at_checkpoint = false;
        if (next_checkpoint < checkpoint_positions.size() &&
            checkpoint_positions[next_checkpoint] <= off + n) {
            n = checkpoint_positions[next_checkpoint] - off;
            at_checkpoint = true;
            ++next_checkpoint;
        }
        const bool prompt_boundary = (off + n == prompt_tokens);
        const bool want_logits = prompt_boundary || at_checkpoint;
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), prompt_ids + off,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        if (has_images) {
            const int32_t* mrope_dev = nullptr;
            const __nv_bfloat16* vis_ptr = nullptr;
            vis_rows_host.clear();
            uint16_t* const vis_dst = static_cast<uint16_t*>(vis_stage.data());
            int row_out = 0;
            const std::size_t row_bytes =
                static_cast<std::size_t>(model_.hidden) * sizeof(__nv_bfloat16);
            for (const EncodedImage& ei : encoded_imgs) {
                const int lo = std::max(off, ei.begin);
                const int hi = std::min(off + n, ei.end);
                if (lo >= hi) continue;
                const int rows = hi - lo;
                const auto* src = static_cast<const uint16_t*>(ei.emb.data()) +
                                  static_cast<std::size_t>(lo - ei.begin) * model_.hidden;
                CUDA_CHECK(cudaMemcpyAsync(vis_dst + static_cast<std::size_t>(row_out) * model_.hidden,
                                           src, static_cast<std::size_t>(rows) * row_bytes,
                                           cudaMemcpyDeviceToDevice, stream_.get()));
                for (int t = lo; t < hi; ++t) vis_rows_host.push_back(t - off);
                row_out += rows;
            }
            CUDA_CHECK(cudaMemcpyAsync(mrope_dev_buf.data(),
                                       mrope_thw.data() + static_cast<std::size_t>(off) * 3u,
                                       static_cast<std::size_t>(n) * 3u * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            mrope_dev = static_cast<const int32_t*>(mrope_dev_buf.data());
            if (row_out > 0) vis_ptr = static_cast<const __nv_bfloat16*>(vis_stage.data());
            uint16_t* const tap_ptr =
                want_spec ? static_cast<uint16_t*>(taps_prompt_dev_.data()) : nullptr;
            forward(static_cast<const int32_t*>(dev_tokens_.data()), n, off,
                    want_logits, n - 1, false, tap_ptr, nullptr, false, mrope_dev,
                    vis_ptr, vis_rows_host.data(), static_cast<int>(vis_rows_host.size()));
            if (want_spec) {
                if (drafter_ != nullptr) {
                    if (std::getenv("QWEN38_SKIP_TAPS") == nullptr) {
                        drafter_->note_prompt(std::span<const int32_t>(prompt_ids + off, n),
                                              tap_ptr, off, stream_.get());
                    }
                } else {
                    mtp_note_prompt(prompt_ids + off, n, tap_ptr, off);
                }
            }
            if (vis_ptr != nullptr) cuda::sync_setup(stream_.get());
            trace("prefill vision chunk done");
        } else if (want_spec) {
            uint16_t* const tap_ptr = static_cast<uint16_t*>(taps_prompt_dev_.data());
            forward(static_cast<const int32_t*>(dev_tokens_.data()), n, off,
                    want_logits, n - 1, false, tap_ptr, nullptr, false);
            if (drafter_ != nullptr) {
                if (std::getenv("QWEN38_SKIP_TAPS") == nullptr) {
                    drafter_->note_prompt(std::span<const int32_t>(prompt_ids + off, n),
                                          tap_ptr, off, stream_.get());
                }
            } else {
                mtp_note_prompt(prompt_ids + off, n, tap_ptr, off);
            }
            trace("prefill chunk done");
        } else {
            forward(static_cast<const int32_t*>(dev_tokens_.data()), n, off,
                    want_logits, n - 1);
        }
        if (at_checkpoint) {
            CUDA_CHECK(cudaMemcpyAsync(prefix_logits_.data(), dev_logits_.data(),
                                       static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_.get()));
            store_prefix_snapshot(std::span<const int32_t>(prompt.ids.data(), off + n),
                                  image_digests, tenant_ns, warming_prefix_,
                                  /*checkpoint=*/true);
        }
        if (on_prefill_progress) {
            const int done = std::clamp(off + n - reuse_tokens, 0, suffix_tokens);
            on_prefill_progress(done, suffix_tokens);
        }
        off += n;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    prefill_unpack_cache_.reset();
    prefill_unpack_tokens_ = 0;
    if (has_images) {
        encoded_imgs.clear();
        mrope_thw.clear();
        vis_stage.reset();
        mrope_dev_buf.reset();
    }
    trace("prefill sync done");
    if (reuse_tokens == 0) {
        state_tokens.assign(prompt.ids.begin(), prompt.ids.end());
    } else if (suffix_tokens > 0) {
        state_tokens.insert(state_tokens.end(), prompt.ids.begin() + reuse_tokens,
                            prompt.ids.end());
    }
    if (suffix_tokens > 0) {
        CUDA_CHECK(cudaMemcpyAsync(prefix_logits_.data(), dev_logits_.data(),
                                   static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    }
    prof_flush("prefill", stream_.get());
    const auto t_prefill = std::chrono::steady_clock::now();
    stats.prefill_s = std::chrono::duration<double>(t_prefill - t0).count();
    stats.ttft_s = stats.prefill_s;
    if (budget == 0) {
        stats.finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
        if (state_tokens.size() == static_cast<std::size_t>(prompt_tokens)) {
            const bool taps_ok = std::getenv("QWEN38_SKIP_TAPS") == nullptr;
            remember_live_prefix(std::move(state_tokens), image_digests, tenant_ns,
                                 prefix_cache_enabled, warming_prefix_);
            mtp_cache_valid_ = native_mtp_ && want_spec && taps_ok;
            drafter_cache_valid_ = drafter_ != nullptr && want_spec && taps_ok;
        }
        return stats;
    }

    if (want_spec) {
        const auto t_decode = std::chrono::steady_clock::now();
        const int vocab = model_.vocab_size;
        const bool taps_ok = std::getenv("QWEN38_SKIP_TAPS") == nullptr;
        bool spec_cache_synced = taps_ok;
        nn::Sampler sampler{};
        sampler.params.temperature = 0.0f;
        sampler.params.top_k = 0;
        sampler.params.top_p = 1.0f;
        sampler.params.min_p = 0.0f;
        sampler.params.softcap = 0.0f;
        auto* const argmax_dev = static_cast<int32_t*>(dev_out_token_.data());
        auto* const argmax_host = reinterpret_cast<int32_t*>(spec_argmax_host_.data());
        auto* const count_host = reinterpret_cast<int32_t*>(spec_count_host_.data());
        auto* const draft_host = reinterpret_cast<int32_t*>(spec_tokens_host_.data());
        auto* const batch_host = reinterpret_cast<int32_t*>(spec_batch_host_.data());
        auto launch_verify_argmax = [&](int rows, int host_offset = 0, int logits_row = 0) {
            nn::Ctx c = nn::Ctx::over(prefill_arena_.data(), prefill_arena_.bytes(), stream_.get());
            auto sc = c.scope();
            const nn::Tensor<const float> lt{
                static_cast<const float*>(verify_logits_.data()) +
                    static_cast<std::size_t>(logits_row) * static_cast<std::size_t>(vocab),
                rows, vocab};
            kernels::head::Workspace vws{};
            vws.scratch = spec_head_scratch_.data();
            vws.scratch_bytes = spec_head_scratch_.bytes();
            vws.counters = static_cast<uint32_t*>(spec_head_counters_.data());
            vws.counter_bytes = spec_head_counters_.bytes();
            sampler.argmax(c, lt, argmax_dev, vocab, vws);
            CUDA_CHECK(cudaMemcpyAsync(argmax_host + host_offset, argmax_dev,
                                       static_cast<std::size_t>(rows) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
        };
        auto run_wide_head = [&](int rows) {
            const int hidden = model_.hidden;
            const auto* hidden_dev = static_cast<const uint16_t*>(verify_hidden_dev_.data());
            for (int off = 0; off < rows; off += k_wide_head_rows) {
                const int chunk = std::min(k_wide_head_rows, rows - off);
                nn::Ctx c =
                    nn::Ctx::over(prefill_arena_.data(), prefill_arena_.bytes(), stream_.get());
                auto sc = c.scope();
                nn::Tensor<const __nv_bfloat16> xh{
                    reinterpret_cast<const __nv_bfloat16*>(hidden_dev +
                                                            static_cast<std::size_t>(off) * hidden),
                    chunk, hidden};
                nn::Tensor<float> logits{static_cast<float*>(verify_logits_.data()), chunk, vocab};
                nn::LmHead head{};
                head.w = weights_->lm_head;
                head.facts = &facts_;
                head.paths = &paths_;
                head.forward(c, xh, logits);
                // The fast argmax kernel handles up to 8 rows; slice the wider logits buffer.
                for (int sub = 0; sub < chunk; sub += 8) {
                    const int sub_rows = std::min(8, chunk - sub);
                    launch_verify_argmax(sub_rows, off + sub, sub);
                }
            }
        };
        auto run_verify_wide = [&](int m, int round_pos) {
            SEPPIA_CHECK(wide_suffix_enabled_ && verify_hidden_dev_.data() != nullptr,
                         "qwen38: wide verify requested without suffix hybrid");
            forward(static_cast<const int32_t*>(dev_tokens_.data()), m, round_pos, false, -1, false,
                    static_cast<uint16_t*>(taps_verify_dev_.data()), nullptr, true, nullptr, nullptr,
                    nullptr, 0, static_cast<uint16_t*>(verify_hidden_dev_.data()));
            run_wide_head(m);
            CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        };
        auto save_wide_prefix_logits = [&](int row) {
            const int hidden = model_.hidden;
            const auto* hidden_dev = static_cast<const uint16_t*>(verify_hidden_dev_.data());
            nn::Ctx c = nn::Ctx::over(prefill_arena_.data(), prefill_arena_.bytes(), stream_.get());
            auto sc = c.scope();
            nn::Tensor<const __nv_bfloat16> xh{
                reinterpret_cast<const __nv_bfloat16*>(
                    hidden_dev + static_cast<std::size_t>(row) * hidden),
                1, hidden};
            nn::Tensor<float> logits{static_cast<float*>(prefix_logits_.data()), 1, vocab};
            nn::LmHead head{};
            head.w = weights_->lm_head;
            head.facts = &facts_;
            head.paths = &paths_;
            head.forward(c, xh, logits);
        };
        auto run_verify_round = [&](int m, int round_pos) {
            if (m > 8) {
                run_verify_wide(m, round_pos);
                return;
            }
            auto direct = [&]() {
                const char* legacy = std::getenv("QWEN38_SPEC_LEGACY_POS");
                if (legacy != nullptr && legacy[0] == '1') {
                    forward(static_cast<const int32_t*>(dev_tokens_.data()), m, round_pos, false, -1,
                            false, static_cast<uint16_t*>(taps_verify_dev_.data()),
                            static_cast<float*>(verify_logits_.data()), true);
                } else {
                    *reinterpret_cast<int64_t*>(pos_host_.data()) = static_cast<int64_t>(round_pos);
                    *reinterpret_cast<int64_t*>(rope_pos_host_.data()) =
                        static_cast<int64_t>(round_pos) + rope_pos_delta_;
                    CUDA_CHECK(cudaMemcpyAsync(dev_pos_.data(), pos_host_.data(), sizeof(int64_t),
                                               cudaMemcpyHostToDevice, stream_.get()));
                    CUDA_CHECK(cudaMemcpyAsync(dev_rope_pos_.data(), rope_pos_host_.data(),
                                               sizeof(int64_t), cudaMemcpyHostToDevice,
                                               stream_.get()));
                    forward(static_cast<const int32_t*>(dev_tokens_.data()), m, 0, false, -1, true,
                            static_cast<uint16_t*>(taps_verify_dev_.data()),
                            static_cast<float*>(verify_logits_.data()), true);
                }
                launch_verify_argmax(m);
                CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
            };
            if (!graph_enabled_ || m < 2 || m > 8) {
                direct();
                return;
            }
            *reinterpret_cast<int64_t*>(pos_host_.data()) = static_cast<int64_t>(round_pos);
            *reinterpret_cast<int64_t*>(rope_pos_host_.data()) =
                static_cast<int64_t>(round_pos) + rope_pos_delta_;
            CUDA_CHECK(cudaMemcpyAsync(dev_pos_.data(), pos_host_.data(), sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(dev_rope_pos_.data(), rope_pos_host_.data(), sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream_.get()));
            if (spec_verify_graph_[static_cast<std::size_t>(m)] != nullptr) {
                CUDA_CHECK(cudaGraphLaunch(spec_verify_graph_[static_cast<std::size_t>(m)],
                                           stream_.get()));
                CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
                return;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
            CUDA_CHECK(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
            forward(static_cast<const int32_t*>(dev_tokens_.data()), m, 0, false, -1, true,
                    static_cast<uint16_t*>(taps_verify_dev_.data()),
                    static_cast<float*>(verify_logits_.data()), true);
            launch_verify_argmax(m);
            cudaGraph_t graph = nullptr;
            const cudaError_t end_err = cudaStreamEndCapture(stream_.get(), &graph);
            if (end_err == cudaSuccess) {
                cudaGraphExec_t exec = nullptr;
                const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
                if (inst_err == cudaSuccess) {
                    (void)cudaGraphDestroy(graph);
                    spec_verify_graph_[static_cast<std::size_t>(m)] = exec;
                    log::info("qwen38: spec verify CUDA graph captured m=" + std::to_string(m));
                    CUDA_CHECK(cudaGraphLaunch(exec, stream_.get()));
                    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
                    return;
                }
                log::warn("qwen38: spec verify graph instantiate failed m=" + std::to_string(m) +
                          ": " + std::string(cudaGetErrorString(inst_err)));
                (void)cudaGetLastError();
                (void)cudaGraphDestroy(graph);
            } else {
                log::warn("qwen38: spec verify graph capture failed m=" + std::to_string(m) +
                          ": " + std::string(cudaGetErrorString(end_err)));
                (void)cudaGetLastError();
            }
            direct();
        };
        auto run_argmax = [&](void* arena, std::size_t arena_bytes, const float* logits_dev,
                              int rows) {
            nn::Ctx c = nn::Ctx::over(arena, arena_bytes, stream_.get());
            auto sc = c.scope();
            const nn::Tensor<const float> lt{logits_dev, rows, vocab};
            sampler.argmax(c, lt, argmax_dev, vocab, {});
            CUDA_CHECK(cudaMemcpyAsync(spec_argmax_host_.data(), argmax_dev,
                                       static_cast<std::size_t>(rows) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        };

        run_argmax(decode_arena_.data(), decode_arena_.bytes(),
                   static_cast<const float*>(dev_logits_.data()), 1);
        int32_t anchor = argmax_host[0];
        int pos = prompt_tokens;
        int generated = 0;
        int rounds = 0;
        int accepted_total = 0;
        FinishReason finish = FinishReason::length;
        bool stop = false;
        stats.generated_tokens = generated;
        auto emit_one = [&](int32_t tok) -> bool {
            if (cancel.is_requested()) {
                finish = FinishReason::cancelled;
                return false;
            }
            ++generated;
            stats.generated_tokens = generated;
            if (on_tokens) {
                const std::array<int32_t, 1> e{tok};
                if (!on_tokens(e)) {
                    finish = FinishReason::cancelled;
                    return false;
                }
            }
            if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end()) {
                finish = FinishReason::stop;
                return false;
            }
            if (generated >= budget) {
                finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
                return false;
            }
            return true;
        };
        if (!emit_one(anchor)) stop = true;
        if (!stop && pos >= max_ctx_) {
            finish = FinishReason::ctx_limit;
            stop = true;
        }
        uint64_t draft_seed = models::resolve_seed(sampling.seed);
        if (!stop) {
            if (!native_mtp_ && drafter_) {
                const int32_t seed_tok = anchor;
                drafter_->append_suffix_tokens(pos, std::span<const int32_t>(&seed_tok, 1));
            } else if (native_mtp_ && mtp_suffix_) {
                const int32_t seed_tok = anchor;
                mtp_suffix_->append(pos, std::span<const int32_t>(&seed_tok, 1));
            }
            if (std::getenv("QWEN38_SPEC_DEBUG") != nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
                std::vector<uint16_t> tv(static_cast<std::size_t>(num_taps_) * 4);
                for (int sl = 0; sl < num_taps_; ++sl) {
                    CUDA_CHECK(cudaMemcpy(tv.data() + sl * 4,
                        reinterpret_cast<const uint16_t*>(taps_prompt_dev_.data()) +
                            static_cast<std::size_t>(sl) * model_.hidden,
                        8, cudaMemcpyDeviceToHost));
                }
                std::string msg = "spec dbg taps:";
                for (int sl = 0; sl < num_taps_; ++sl) {
                    float fv[4];
                    for (int k = 0; k < 4; ++k) {
                        uint32_t bits = static_cast<uint32_t>(tv[sl * 4 + k]) << 16;
                        memcpy(&fv[k], &bits, 4);
                    }
                    msg += " [" + std::to_string(fv[0]) + "," + std::to_string(fv[1]) + "]";
                }
                if (auto* d2 = dynamic_cast<dflash2::DFlash2*>(drafter_.get())) {
                    msg += " len=" + std::to_string(d2->length());
                }
                log::info(msg);
            }
            draft::Proposal prop{};
            if (native_mtp_) {
                // Exact prefix reuse can leave committed_pos == pos; propose always rewrites the
                // last MTP KV slot from pending_h, so align it to pos - 1 first.
                mtp_committed_pos_ = pos - 1;
                mtp_propose(anchor, pos);
            } else {
                prop = drafter_->propose(anchor, pos, 0.0f, draft_seed++, stream_.get());
            }
            trace("propose done");
            while (!stop && generated < budget && pos < max_ctx_) {
                trace("round top");
                if (cancel.is_requested()) {
                    finish = FinishReason::cancelled;
                    break;
                }
                const int round_pos = pos;
                bool wide_round = false;
                bool mtp_suffix_used = false;
                int wide_proposed = 0;
                int wide_k = 0;
                const bool dflash_hybrid =
                    !native_mtp_ && drafter_ && drafter_->kind() == draft::Kind::hybrid;
                const bool mtp_hybrid = native_mtp_ && mtp_suffix_ != nullptr;
                if (wide_suffix_enabled_ && (dflash_hybrid || mtp_hybrid)) {
                    const int rem = std::min({budget - generated - 1, max_ctx_ - pos - 1,
                                              k_wide_verify_rows - 1});
                    if (rem >= 15) {
                        const int n =
                            mtp_hybrid
                                ? draft::lookup_wide_suffix(
                                      *mtp_suffix_, mtp_suffix_aimd_, mtp_suffix_wide_max_tokens_,
                                      std::span<int32_t>(draft_host, static_cast<std::size_t>(rem)),
                                      0.0f)
                                : drafter_->wide_draft_tokens(
                                      std::span<int32_t>(draft_host, static_cast<std::size_t>(rem)),
                                      0.0f);
                        if (std::getenv("QWEN38_SPEC_DEBUG") != nullptr) {
                            log::info("wide probe pos=" + std::to_string(pos) +
                                      " n=" + std::to_string(n));
                        }
                        if (n >= 15) {
                            wide_proposed = n;
                            wide_k = std::min(n, rem);
                            wide_round = true;
                        }
                    }
                }
                int k_draft = 0;
                if (wide_round) {
                    k_draft = wide_k;
                    if (native_mtp_ && mtp_suffix_) mtp_suffix_used = true;
                } else {
                    int suffix_narrow_n = 0;
                    draft::SuffixMatch suffix_match{};
                    if (mtp_suffix_) {
                        suffix_match = mtp_suffix_->lookup(mtp_suffix_max_tokens_);
                        if (suffix_match.is_strong()) suffix_narrow_n = suffix_match.count;
                    }
                    const int cap_rem = std::min(budget - generated - 1, max_ctx_ - pos - 1);
                    if (suffix_narrow_n > 0 && cap_rem > 0) {
                        k_draft = std::min(suffix_narrow_n, cap_rem);
                        for (int i = 0; i < k_draft; ++i) {
                            draft_host[i] = suffix_match.tokens[static_cast<std::size_t>(i)];
                        }
                        mtp_suffix_used = true;
                    } else {
                        if (native_mtp_ && mtp_suffix_ && !mtp_drafts_ready_ && cap_rem > 0) {
                            mtp_ensure_drafts();
                        }
                        const int max_k = std::min(
                            {native_mtp_ ? mtp_draft_count_ : prop.max_tokens,
                             native_mtp_ ? mtp_draft_max_ : drafter_->max_tokens(),
                             budget - generated - 1, max_ctx_ - pos - 1});
                        if (max_k > 0) {
                            if (native_mtp_) {
                                k_draft = std::min(max_k, mtp_draft_count_);
                                for (int i = 0; i < k_draft; ++i) {
                                    draft_host[i] = mtp_draft_host_[static_cast<std::size_t>(i)];
                                }
                            } else {
                                k_draft = models::download_draft_tokens(
                                    prop, max_k, count_host, draft_host, stream_.get());
                            }
                        }
                    }
                }
                if (k_draft <= 0) {
                    batch_host[0] = anchor;
                    CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), batch_host, sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream_.get()));
                    forward(static_cast<const int32_t*>(dev_tokens_.data()), 1, round_pos, true, 0,
                            false, static_cast<uint16_t*>(taps_verify_dev_.data()), nullptr,
                            false);
                    const bool spec_pair_was_synced = spec_cache_synced;
                    spec_cache_synced = false;
                    state_tokens.push_back(batch_host[0]);
                    CUDA_CHECK(cudaMemcpyAsync(
                        prefix_logits_.data(), dev_logits_.data(),
                        static_cast<std::size_t>(vocab) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_.get()));
                    run_argmax(decode_arena_.data(), decode_arena_.bytes(),
                               static_cast<const float*>(dev_logits_.data()), 1);
                    const int32_t next_tok = argmax_host[0];
                    ++rounds;
                    pos = round_pos + 1;
                    auto advance_spec = [&]() {
                        const int32_t vt[1] = {next_tok};
                        if (native_mtp_) {
                            mtp_advance(vt, 1,
                                        static_cast<const uint16_t*>(taps_verify_dev_.data()),
                                        !mtp_suffix_used);
                            if (mtp_suffix_) {
                                mtp_suffix_->append(
                                    round_pos + 1, std::span<const int32_t>(vt, 1));
                            }
                        } else {
                            prop = drafter_->advance(
                                std::span<const int32_t>(vt, 1), nullptr,
                                static_cast<const uint16_t*>(taps_verify_dev_.data()), round_pos + 1,
                                0.0f, draft_seed++, stream_.get());
                        }
                        spec_cache_synced = spec_pair_was_synced;
                    };
                    if (pos < max_ctx_) advance_spec();
                    if (!emit_one(next_tok)) break;
                    if (pos >= max_ctx_) {
                        finish = FinishReason::ctx_limit;
                        break;
                    }
                    anchor = next_tok;
                    continue;
                }
                const int m = k_draft + 1;
                batch_host[0] = anchor;
                for (int i = 0; i < k_draft; ++i) {
                    batch_host[1 + i] = draft_host[i];
                }
                CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), batch_host,
                                           static_cast<std::size_t>(m) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_.get()));
                run_verify_round(m, round_pos);
                int accepted = 0;
                for (int i = 0; i < k_draft; ++i) {
                    if (argmax_host[i] == draft_host[i]) {
                        ++accepted;
                    } else {
                        break;
                    }
                }
                const int32_t next_tok = argmax_host[accepted];
                if (std::getenv("QWEN38_SPEC_DEBUG") != nullptr && rounds < 8) {
                    std::string msg = "spec round pos=" + std::to_string(round_pos) +
                                      " k=" + std::to_string(k_draft) +
                                      " acc=" + std::to_string(accepted) + " drafts=";
                    for (int i = 0; i < k_draft; ++i) msg += std::to_string(draft_host[i]) + ",";
                    msg += " argmax=";
                    for (int i = 0; i < m; ++i) msg += std::to_string(argmax_host[i]) + ",";
                    log::info(msg);
                }
                ++rounds;
                accepted_total += accepted;
                for (int i = 0; i < accepted && !stop; ++i) {
                    if (!emit_one(draft_host[i])) stop = true;
                }
                if (!stop) {
                    if (!emit_one(next_tok)) stop = true;
                }
                const int keep_rows = accepted + 1;
                if (stop) break;
                commit_gdn_state(keep_rows, wide_round);
                const bool spec_pair_was_synced = spec_cache_synced;
                spec_cache_synced = false;
                for (int i = 0; i < keep_rows; ++i) state_tokens.push_back(batch_host[i]);
                if (wide_round) {
                    save_wide_prefix_logits(accepted);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(
                        prefix_logits_.data(),
                        static_cast<const float*>(verify_logits_.data()) +
                            static_cast<std::size_t>(keep_rows - 1) * static_cast<std::size_t>(vocab),
                        static_cast<std::size_t>(vocab) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_.get()));
                }
                std::array<int32_t, k_wide_verify_rows> committed{};
                for (int i = 0; i < accepted; ++i) committed[static_cast<std::size_t>(i)] = draft_host[i];
                committed[static_cast<std::size_t>(accepted)] = next_tok;
                pos = round_pos + keep_rows;
                anchor = next_tok;
                if (!cancel.is_requested()) {
                    if (native_mtp_) {
                        mtp_advance(committed.data(), accepted + 1,
                                    static_cast<const uint16_t*>(taps_verify_dev_.data()),
                                    !mtp_suffix_used);
                        if (mtp_suffix_) {
                            mtp_suffix_->append(
                                round_pos + 1,
                                std::span<const int32_t>(committed.data(),
                                                         static_cast<std::size_t>(accepted + 1)));
                            if (wide_round) {
                                mtp_suffix_aimd_.on_round(wide_proposed, accepted);
                            }
                        }
                    } else {
                        prop = drafter_->advance(
                            std::span<const int32_t>(committed.data(), accepted + 1), nullptr,
                            static_cast<const uint16_t*>(taps_verify_dev_.data()), round_pos + 1,
                            0.0f, draft_seed++, stream_.get());
                        if (wide_round) drafter_->on_wide_round(wide_proposed, accepted);
                    }
                    spec_cache_synced = spec_pair_was_synced;
                }
                if (cancel.is_requested()) {
                    finish = FinishReason::cancelled;
                    break;
                }
                if (generated >= budget) {
                    finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
                    break;
                }
                if (pos >= max_ctx_) {
                    finish = FinishReason::ctx_limit;
                    break;
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        const std::size_t cached_token_count = state_tokens.size();
        if ((!cancel.is_requested() || cancel.is_stop_sequence()) &&
            state_tokens.size() == static_cast<std::size_t>(pos)) {
            remember_live_prefix(std::move(state_tokens), image_digests, tenant_ns,
                                 prefix_cache_enabled, warming_prefix_);
            mtp_cache_valid_ = native_mtp_ && taps_ok && spec_cache_synced;
            drafter_cache_valid_ = drafter_ != nullptr && taps_ok && spec_cache_synced;
        }
        if (std::getenv("QWEN38_PREFIX_DEBUG") != nullptr) {
            log::info("qwen38 prefix debug: speculative end finish=" +
                      std::string(name_of(finish)) + " gen=" + std::to_string(generated) +
                      " pos=" + std::to_string(pos) +
                      " tokens=" + std::to_string(cached_token_count) +
                      " spec_synced=" + std::to_string(spec_cache_synced ? 1 : 0));
        }
        if (finish == FinishReason::length && hit_ctx_cap) finish = FinishReason::ctx_limit;
        stats.finish = finish;
        stats.spec_rounds = rounds;
        stats.spec_accepted_tokens = accepted_total;
        if (generated > 1) {
            stats.decode_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_decode).count();
        } else {
            stats.prefill_s = seconds_since(t0);
            stats.ttft_s = stats.prefill_s;
        }
        if (const char* e = std::getenv("QWEN38_STATS"); e != nullptr && e[0] == '1') {
            const double dec_s = stats.decode_s > 0 ? stats.decode_s : stats.prefill_s;
            const double tps = stats.generated_tokens > 1
                                   ? static_cast<double>(stats.generated_tokens - 1) / dec_s
                                   : 0.0;
            char buf[224];
            std::snprintf(buf, sizeof(buf),
                          "qwen38 stats: prompt=%d gen=%d prefill=%.3fs decode=%.3fs (%.1f tok/s) "
                          "spec_rounds=%d spec_accepted=%d",
                          stats.prompt_tokens, stats.generated_tokens, stats.prefill_s, dec_s, tps,
                          rounds, accepted_total);
            log::info(buf);
        }
        return stats;
    }

    models::LogitModifier modifier;
    modifier.begin(penalty_buf_, sampling,
                   std::span<const int32_t>(prompt_ids, prompt_tokens), stream_.get());
    kernels::head::SamplerRng rng{models::resolve_seed(sampling.seed), 0};
    nn::Sampler sampler{};
    sampler.params.temperature = sampling.temperature;
    sampler.params.top_k = sampling.top_k.value_or(0);
    sampler.params.top_p = sampling.top_p;
    sampler.params.min_p = sampling.min_p;
    sampler.params.softcap = 0.0f;

    const int vocab = model_.vocab_size;
    std::vector<float> logprob_host;
    if (want_logprobs) logprob_host.resize(static_cast<std::size_t>(vocab));
    int pos = prompt_tokens;
    int generated = 0;
    FinishReason finish = FinishReason::length;
    bool decode_warm_ = false;
    const auto t_decode = std::chrono::steady_clock::now();
    struct TokTrace {
        bool on = false;
        bool armed = false;
        cudaEvent_t a = nullptr;
        cudaEvent_t b = nullptr;
        std::chrono::steady_clock::time_point last{};
        TokTrace() {
            const char* e = std::getenv("QWEN38_TOKTRACE");
            on = (e != nullptr && e[0] == '1');
            if (on) {
                (void)cudaEventCreate(&a);
                (void)cudaEventCreate(&b);
            }
        }
    };
    static TokTrace tt;

    for (int step = 0; step < budget; ++step) {
        if (cancel.is_requested()) {
            finish = FinishReason::cancelled;
            break;
        }
        int32_t tok = 0;
        const bool forced = static_cast<std::size_t>(step) < sampling.forced.size();
        const float* logits = nullptr;
        if (forced) {
            tok = sampling.forced[static_cast<std::size_t>(step)];
            if (want_logprobs) {
                logits = modifier.apply(static_cast<const float*>(dev_logits_.data()),
                                        static_cast<float*>(dev_logits_.data()), nullptr, 1,
                                        vocab, stream_.get());
            }
        } else {
            logits = modifier.apply(
                static_cast<const float*>(dev_logits_.data()),
                static_cast<float*>(dev_logits_.data()), nullptr, 1, vocab,
                stream_.get());
            logits = models::apply_single_bitmask(
                bitmask_buf_, logits, static_cast<float*>(dev_logits_.data()), vocab, vocab,
                sampling.constraint.get(), stream_.get());
            nn::Ctx c = nn::Ctx::over(decode_arena_.data(), decode_arena_.bytes(), stream_.get());
            auto sc = c.scope();
            auto* const argmax_dev = static_cast<int32_t*>(dev_out_token_.data());
            const nn::Tensor<const float> logits_t{logits, 1, vocab};
            if (sampling.temperature <= 0.0f) {
                sampler.argmax(c, logits_t, argmax_dev, vocab, {});
            } else {
                sampler.sample(c, logits_t, rng, argmax_dev, vocab, {});
                ++rng.counter;
            }
            if (want_logprobs) {
                CUDA_CHECK(cudaMemcpyAsync(logprob_host.data(), logits,
                                           static_cast<std::size_t>(vocab) * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_.get()));
            }
            CUDA_CHECK(cudaMemcpyAsync(token_host_.data(), argmax_dev, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
            prof_flush("decode", stream_.get());
            tok = *reinterpret_cast<const int32_t*>(token_host_.data());
            if (tt.on && tt.armed) {
                float fwd_ms = 0.0f;
                (void)cudaEventElapsedTime(&fwd_ms, tt.a, tt.b);
                const auto now = std::chrono::steady_clock::now();
                const double wall_ms =
                    std::chrono::duration<double, std::milli>(now - tt.last).count();
                tt.last = now;
                tt.armed = false;
                char tb[128];
                std::snprintf(tb, sizeof(tb),
                              "qwen38 toktrace: step=%d forward_gpu=%.2fms wall=%.2fms", step,
                              fwd_ms, wall_ms);
                log::info(tb);
            }
        }
        std::optional<TokenLogprob> token_logprob;
        if (want_logprobs) {
            if (forced) {
                CUDA_CHECK(cudaMemcpyAsync(logprob_host.data(), logits,
                                           static_cast<std::size_t>(vocab) * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_.get()));
                CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
            }
            const int top_k = sampling.logprobs ? std::max(0, sampling.logprobs_top_k) : 0;
            token_logprob = models::compute_token_logprob(
                logprob_host.data(), vocab, std::span<const int32_t>(&tok, 1), top_k);
        }

        if (sampling.constraint != nullptr) {
            const int mark = sampling.constraint->checkpoint();
            if (sampling.constraint->try_accept(tok)) {
                sampling.constraint->commit();
            } else {
                sampling.constraint->rollback_to(mark);
            }
        }
        modifier.commit(std::span<const int32_t>(&tok, 1), stream_.get());
        ++generated;
        stats.generated_tokens = generated;
        const bool stop_hit =
            std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
        if (want_logprobs && on_token_logprobs && token_logprob.has_value()) {
            const TokenLogprob row = *token_logprob;
            on_token_logprobs(std::span<const TokenLogprob>(&row, 1));
        }
        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            if (!on_tokens(emitted)) {
                finish = FinishReason::cancelled;
                break;
            }
        }
        if (stop_hit) {
            finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= budget) {
            finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
            break;
        }
        if (pos >= max_ctx_) {
            finish = FinishReason::ctx_limit;
            break;
        }
        *reinterpret_cast<int32_t*>(tok_feed_host_.data()) = tok;
        *reinterpret_cast<int64_t*>(pos_host_.data()) = pos;
        *reinterpret_cast<int64_t*>(rope_pos_host_.data()) =
            static_cast<int64_t>(pos) + rope_pos_delta_;
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), tok_feed_host_.data(), sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(dev_pos_.data(), pos_host_.data(), sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(dev_rope_pos_.data(), rope_pos_host_.data(), sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        if (tt.on && !tt.armed) {
            tt.armed = true;
            tt.last = std::chrono::steady_clock::now();
            (void)cudaEventRecord(tt.a, stream_.get());
        }
        const bool graph_usable = graph_enabled_;
        if (graph_usable && graph_ready_) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_.get()));
        } else if (graph_usable && decode_warm_) {
            CUDA_CHECK(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
            forward(static_cast<const int32_t*>(dev_tokens_.data()), 1, 0, true, 0, true);
            cudaGraph_t graph = nullptr;
            const cudaError_t end_err = cudaStreamEndCapture(stream_.get(), &graph);
            if (end_err == cudaSuccess) {
                graph_ = graph;
                const cudaError_t inst_err = cudaGraphInstantiate(&graph_exec_, graph_, 0);
                if (inst_err == cudaSuccess) {
                    graph_ready_ = true;
                    std::size_t node_n = 0;
                    (void)cudaGraphGetNodes(graph_, nullptr, &node_n);
                    log::info("qwen38: CUDA graph captured, nodes=" + std::to_string(node_n));
                    CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_.get()));
                } else {
                    log::warn("qwen38: CUDA graph instantiate failed: " +
                              std::string(cudaGetErrorString(inst_err)));
                    (void)cudaGetLastError();
                    (void)cudaGraphDestroy(graph_);
                    graph_ = nullptr;
                    graph_enabled_ = false;
                    forward(static_cast<const int32_t*>(dev_tokens_.data()), 1, 0, true, 0, true);
                }
            } else {
                log::warn("qwen38: CUDA graph capture failed: " +
                          std::string(cudaGetErrorString(end_err)));
                (void)cudaGetLastError();
                graph_enabled_ = false;
                forward(static_cast<const int32_t*>(dev_tokens_.data()), 1, 0, true, 0, true);
            }
        } else {
            forward(static_cast<const int32_t*>(dev_tokens_.data()), 1, pos, true, 0, false);
            decode_warm_ = true;
        }
        if (tt.on && tt.armed) (void)cudaEventRecord(tt.b, stream_.get());
        ++pos;
        state_tokens.push_back(tok);
    }
    CUDA_CHECK(cudaMemcpyAsync(prefix_logits_.data(), dev_logits_.data(),
                               static_cast<std::size_t>(vocab) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    if (std::getenv("QWEN38_PREFIX_DEBUG") != nullptr) {
        log::info("qwen38 prefix debug end: images=" + std::to_string(has_images ? 1 : 0) +
                  " cancel=" + std::to_string(cancel.is_requested() ? 1 : 0) +
                  " tokens=" + std::to_string(state_tokens.size()) +
                  " pos=" + std::to_string(pos) +
                  " finish=" + std::to_string(static_cast<int>(finish)));
    }
    if ((!cancel.is_requested() || cancel.is_stop_sequence()) &&
        state_tokens.size() == static_cast<std::size_t>(pos)) {
        remember_live_prefix(std::move(state_tokens), image_digests, tenant_ns,
                             prefix_cache_enabled, warming_prefix_);
        if (std::getenv("QWEN38_PREFIX_DEBUG") != nullptr) {
            log::info("qwen38 prefix debug: stored=" +
                      std::to_string(prefix_cache_tokens_.size()) + " pos=" +
                      std::to_string(pos));
        }
    }
    if (finish == FinishReason::length && hit_ctx_cap) finish = FinishReason::ctx_limit;
    stats.finish = finish;
    if (generated > 1) {
        stats.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_decode).count();
    } else {
        stats.prefill_s = seconds_since(t0);
        stats.ttft_s = stats.prefill_s;
    }
    if (const char* e = std::getenv("QWEN38_STATS"); e != nullptr && e[0] == '1') {
        const double dec_s = stats.decode_s > 0 ? stats.decode_s : stats.prefill_s;
        const double tps = stats.generated_tokens > 1
                               ? static_cast<double>(stats.generated_tokens - 1) / dec_s
                               : 0.0;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "qwen38 stats: prompt=%d gen=%d prefill=%.3fs decode=%.3fs (%.1f tok/s)",
                      stats.prompt_tokens, stats.generated_tokens, stats.prefill_s, dec_s, tps);
        log::info(buf);
    }
    return stats;
}

namespace {

std::unique_ptr<Engine> make_engine(const Options& options) {
    return std::make_unique<Qwen38Engine>(options);
}

}  // namespace

std::unique_ptr<Engine> open_engine(const Options& options) { return make_engine(options); }

}  // namespace seppia::models::qwen38
