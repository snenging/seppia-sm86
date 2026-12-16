#include "models/qwen38/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/os.h"
#include "engine/options.h"
#include "kernels/blas/blas.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "models/qwen38/kernels.h"
#include "models/qwen38/prof.h"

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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::qwen38 {
namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

Qwen38Engine::Qwen38Engine(const Options& options) : device_index_(options.device_index) {
    const auto t_start = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaSetDevice(device_index_));
    facts_ = gpu::read(device_index_);

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    const ResolvedOptions resolved = resolve_options(options, facts_, free_bytes);
    profile_ = resolved.profile;
    paths_ = profile_.precision.paths;

    const DetectedModel detected = detect_model(options.model_path);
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

    weights_ = load_weights(options.model_path, model_, stream_.get());

    decode_arena_ = cuda::DeviceBuffer(std::size_t{64} << 20);

    // GDN recurrent/conv states, allocated once and zeroed.
    const std::size_t state_total = gdn_state_bytes(model_);
    SEPPIA_CHECK(state_total > 0, "qwen38: invalid GDN state size");
    state_bufs_.emplace_back(state_total);
    CUDA_CHECK(cudaMemsetAsync(state_bufs_.back().data(), 0, state_total, stream_.get()));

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

    // Prefill arena sizing: chunks up to 2048 tokens keep a single weight-dequant per chunk.
    // Measured arena peaks: 1024 tokens -> 394 MiB, 2048 tokens -> 593 MiB; the estimate keeps
    // ~200 KB/token on top of a 224 MiB fixed part (activations, 96 MiB int32 staging, weight
    // buffer up to 89 MiB).
    const int desired_chunk =
        std::clamp(profile_.prefill_chunk_tokens > 0 ? profile_.prefill_chunk_tokens : 2048, 32,
                   2048);
    auto arena_need = [](int chunk) -> std::size_t {
        return (std::size_t{224} << 20) + static_cast<std::size_t>(chunk) * (std::size_t{205} << 10);
    };

    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const int cap = profile_.ctx.tokens > 0 ? std::min(profile_.ctx.tokens, k_native_ctx) : k_native_ctx;
    const std::size_t margin_bytes = (std::size_t{64} << 20) + arena_need(desired_chunk);
    const int fitted = gpu::fit_ctx(free_bytes, margin_bytes, kv_fmt_, cap, model_);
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

    const std::size_t k_bytes = kv::k_bytes(kv_fmt_, max_ctx_, model_);
    const std::size_t v_bytes = kv::v_bytes(kv_fmt_, max_ctx_, model_);
    const std::size_t aux_bytes = kv::aux_bytes(kv_fmt_, max_ctx_, model_);
    const int full_visits = model_.full_visits;
    kv_k_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_v_.assign(static_cast<std::size_t>(full_visits), nullptr);
    kv_bufs_.reserve(static_cast<std::size_t>(full_visits) * 2);
    for (int f = 0; f < full_visits; ++f) {
        kv_bufs_.emplace_back(std::max<std::size_t>(k_bytes, 256));
        auto* kp = static_cast<std::uint8_t*>(kv_bufs_.back().data());
        CUDA_CHECK(cudaMemsetAsync(kp, 0, k_bytes, stream_.get()));
        kv_k_[static_cast<std::size_t>(f)] = kp;
        kv_bufs_.emplace_back(std::max<std::size_t>(v_bytes + aux_bytes, 256));
        auto* vp = static_cast<std::uint8_t*>(kv_bufs_.back().data());
        CUDA_CHECK(cudaMemsetAsync(vp, 0, v_bytes + aux_bytes, stream_.get()));
        kv_v_[static_cast<std::size_t>(f)] = vp;
    }
    kv_bytes_total_ =
        static_cast<std::size_t>(full_visits) * (k_bytes + v_bytes + aux_bytes);

    // Pick the largest chunk whose arena fits the remaining free VRAM after KV allocation.
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t arena_reserve = std::size_t{64} << 20;
    const std::size_t arena_budget =
        free_bytes > arena_reserve ? free_bytes - arena_reserve : std::size_t{0};
    int chosen_chunk = 256;
    std::size_t arena_bytes = 0;
    for (int c : {2048, 1536, 1024, 768, 512, 384, 256}) {
        if (c > desired_chunk) continue;
        if (arena_need(c) <= arena_budget) {
            chosen_chunk = c;
            arena_bytes = math::align_up(arena_need(c), std::size_t{16} << 20);
            break;
        }
    }
    if (arena_bytes == 0) {
        // Tight VRAM: keep the minimum working set; the fit check above normally prevents this.
        arena_bytes = std::max<std::size_t>(arena_budget, std::size_t{128} << 20);
        chosen_chunk = 256;
    }
    prefill_chunk_ = std::clamp(chosen_chunk, 32, 2048);
    prefill_arena_ = cuda::DeviceBuffer(arena_bytes);
    log::info("qwen38: prefill chunk=" + std::to_string(prefill_chunk_) + " arena=" +
              std::to_string(arena_bytes >> 20) + " MiB");

    const int vocab = model_.vocab_size;
    dev_tokens_ = cuda::DeviceBuffer(static_cast<std::size_t>(prefill_chunk_) * sizeof(int32_t));
    dev_logits_ = cuda::DeviceBuffer(static_cast<std::size_t>(vocab) * sizeof(float));
    dev_out_token_ = cuda::DeviceBuffer(64);
    dev_pos_ = cuda::DeviceBuffer(64);
    pos_host_ = cuda::PinnedHost(64);
    tok_feed_host_ = cuda::PinnedHost(64);
    graph_enabled_ = std::getenv("QWEN38_NO_GRAPH") == nullptr &&
                     std::getenv("QWEN38_PROFILE") == nullptr;
    penalty_dev_ = cuda::DeviceBuffer(models::penalty_dev_bytes(vocab));
    penalty_host_ = cuda::PinnedHost(models::penalty_host_bytes());
    token_host_ = cuda::PinnedHost(64);
    models::bind_penalty_dev(penalty_dev_.data(), vocab, penalty_buf_);
    models::bind_penalty_host(penalty_host_.data(), penalty_buf_);

    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));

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

    ready_s_ = seconds_since(t_start);
    log::info("qwen38: ready (" + std::string(facts_.name.data()) + ", " +
              std::to_string(max_ctx_) + " ctx, kv=" + std::string(kv::name_of(kv_fmt_)) + ")");
}

Qwen38Engine::~Qwen38Engine() noexcept {
    if (stream_) {
        (void)cudaStreamSynchronize(stream_.get());
    }
    if (graph_exec_ != nullptr) (void)cudaGraphExecDestroy(graph_exec_);
    if (graph_ != nullptr) (void)cudaGraphDestroy(graph_);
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
    st.used_ctx_tokens = 0;
    st.prefill_chunk_tokens = prefill_chunk_;
    st.drafter = draft::Kind::none;
    st.has_vision = false;
    return st;
}

GenerateStats Qwen38Engine::generate(
    const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    const std::function<void(int, int)>& on_prefill,
    const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs) {
    if (prompt.ids.empty()) {
        throw std::invalid_argument("Qwen38Engine::generate: prompt is empty");
    }
    if (!prompt.images.empty()) {
        throw std::invalid_argument("Qwen38Engine::generate: vision input is not supported yet");
    }
    if (max_new_tokens < 0) {
        throw std::invalid_argument("Qwen38Engine::generate: max_new_tokens must be non-negative");
    }
    if (sampling.logprobs || on_token_logprobs) {
        throw std::invalid_argument("Qwen38Engine::generate: logprobs not supported yet");
    }
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt_tokens >= max_ctx_) {
        throw std::invalid_argument("Qwen38Engine::generate: prompt of " +
                                    std::to_string(prompt_tokens) + " tokens does not fit max_ctx " +
                                    std::to_string(max_ctx_));
    }
    CUDA_CHECK(cudaSetDevice(device_index_));
    CUDA_CHECK(cudaMemsetAsync(state_bufs_.back().data(), 0, state_bufs_.back().bytes(),
                               stream_.get()));

    GenerateStats stats{};
    stats.prompt_tokens = prompt_tokens;
    stats.reuse = ReuseMode::none;
    const auto t0 = std::chrono::steady_clock::now();
    int budget = max_new_tokens;
    if (!sampling.forced.empty()) {
        budget = std::min(budget, static_cast<int>(sampling.forced.size()));
    }
    const int ctx_budget = max_ctx_ - prompt_tokens;
    const bool hit_ctx_cap = budget > ctx_budget;
    if (hit_ctx_cap) budget = std::max(0, ctx_budget);
    if (on_prefill) on_prefill(0, 0);

    // Short prompts (<=256 tokens) run as a single small-GEMM/int8 chunk; longer prompts are
    // split into evenly balanced chunks <= prefill_chunk_ so every chunk stays on the W8A8 int8
    // GEMM path (no tiny tail chunk falling back to bf16 weight dequantization).
    int prefill_step = prompt_tokens;
    if (prompt_tokens > kernels::dense::k_small_gemm_max_m) {
        const int n_chunks = (prompt_tokens + prefill_chunk_ - 1) / prefill_chunk_;
        prefill_step = (prompt_tokens + n_chunks - 1) / n_chunks;
    }
    for (int off = 0; off < prompt_tokens; off += prefill_step) {
        if (cancel.is_requested()) {
            stats.prefill_s = seconds_since(t0);
            stats.ttft_s = stats.prefill_s;
            stats.finish = FinishReason::cancelled;
            return stats;
        }
        const int n = std::min(prefill_step, prompt_tokens - off);
        CUDA_CHECK(cudaMemcpy(dev_tokens_.data(), prompt.ids.data() + off,
                              static_cast<std::size_t>(n) * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        forward(static_cast<const int32_t*>(dev_tokens_.data()), n, off, off + n == prompt_tokens,
                n - 1);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    prof_flush("prefill", stream_.get());
    const auto t_prefill = std::chrono::steady_clock::now();
    stats.prefill_s = std::chrono::duration<double>(t_prefill - t0).count();
    stats.ttft_s = stats.prefill_s;
    if (budget == 0) {
        stats.finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
        return stats;
    }

    models::LogitModifier modifier;
    modifier.begin(penalty_buf_, sampling, prompt.ids, stream_.get());
    kernels::head::SamplerRng rng{models::resolve_seed(sampling.seed), 0};
    nn::Sampler sampler{};
    sampler.params.temperature = sampling.temperature;
    sampler.params.top_k = sampling.top_k.value_or(0);
    sampler.params.top_p = sampling.top_p;
    sampler.params.min_p = sampling.min_p;
    sampler.params.softcap = 0.0f;

    int pos = prompt_tokens;
    int generated = 0;
    FinishReason finish = FinishReason::length;
    bool decode_warm_ = false;
    const auto t_decode = std::chrono::steady_clock::now();

    for (int step = 0; step < budget; ++step) {
        if (cancel.is_requested()) {
            finish = FinishReason::cancelled;
            break;
        }
        int32_t tok = 0;
        const bool forced = static_cast<std::size_t>(step) < sampling.forced.size();
        if (forced) {
            tok = sampling.forced[static_cast<std::size_t>(step)];
        } else {
            const float* const logits = modifier.apply(
                static_cast<const float*>(dev_logits_.data()),
                static_cast<float*>(dev_logits_.data()), nullptr, 1, model_.vocab_size,
                stream_.get());
            nn::Ctx c = nn::Ctx::over(decode_arena_.data(), decode_arena_.bytes(), stream_.get());
            auto sc = c.scope();
            auto* const argmax_dev = static_cast<int32_t*>(dev_out_token_.data());
            const nn::Tensor<const float> logits_t{logits, 1, model_.vocab_size};
            if (sampling.temperature <= 0.0f) {
                sampler.argmax(c, logits_t, argmax_dev, model_.vocab_size, {});
            } else {
                sampler.sample(c, logits_t, rng, argmax_dev, model_.vocab_size, {});
                ++rng.counter;
            }
            CUDA_CHECK(cudaMemcpyAsync(token_host_.data(), argmax_dev, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
            prof_flush("decode", stream_.get());
            tok = *reinterpret_cast<const int32_t*>(token_host_.data());
        }

        modifier.commit(std::span<const int32_t>(&tok, 1), stream_.get());
        ++generated;
        stats.generated_tokens = generated;
        const bool stop_hit =
            std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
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
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), tok_feed_host_.data(), sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        CUDA_CHECK(cudaMemcpyAsync(dev_pos_.data(), pos_host_.data(), sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        if (graph_enabled_ && graph_ready_) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_.get()));
        } else if (graph_enabled_ && decode_warm_) {
            CUDA_CHECK(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
            forward(static_cast<const int32_t*>(dev_tokens_.data()), 1, 0, true, 0, true);
            cudaGraph_t graph = nullptr;
            const cudaError_t end_err = cudaStreamEndCapture(stream_.get(), &graph);
            if (end_err == cudaSuccess) {
                graph_ = graph;
                const cudaError_t inst_err = cudaGraphInstantiate(&graph_exec_, graph_, 0);
                if (inst_err == cudaSuccess) {
                    graph_ready_ = true;
                    log::info("qwen38: CUDA graph captured");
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
        ++pos;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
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
