#include "l0_common.h"

#include "core/convert.h"
#include "models/common/hybrid.h"
#include "models/common/vision/kernels.h"
#include "models/common/vision/vit_merger.h"
#include "models/qwen38/vision_prompt.h"
#include "models/qwen38/vision_scatter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include <cuda_bf16.h>

using namespace seppia;
using namespace seppia::test::l0;
namespace vk = seppia::models::vision_kernels;

namespace {

bool test_config_5120() {
    const auto cfg = seppia::models::vision::VitMergerConfig::for_llm_hidden(5120);
    const bool ok = cfg.layers == 27 && cfg.hidden == 1152 && cfg.heads == 16 &&
                    cfg.head_dim == 72 && cfg.patch_px == 16 && cfg.merge_size == 2 &&
                    cfg.mlp_dim == 4304 && cfg.pos_grid == 48 && cfg.llm_hidden == 5120 &&
                    seppia::models::vision::VitMergerConfig::standard_27l().llm_hidden == 2048;
    std::printf("%s VitMergerConfig::for_llm_hidden(5120)\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Runs merge_project with the real Qwen3.8 output width (5120) on synthetic
// structured BF16 weights so a regression back to the old hardcoded 2048 is
// caught without needing a 931 MB mmproj file.
bool test_merge_project_5120(const GpuContext& ctx) {
    constexpr int tiles = 2;
    constexpr int tiles_padded = 16;
    constexpr int k_hidden = vk::k_hidden;
    constexpr int k_merged = vk::k_merged;
    constexpr int out_dim = 5120;
    constexpr int h_rows = tiles_padded * 4;

    std::vector<float> h_f32(static_cast<std::size_t>(h_rows) * k_hidden);
    for (int r = 0; r < h_rows; ++r) {
        for (int c = 0; c < k_hidden; ++c) {
            h_f32[static_cast<std::size_t>(r) * k_hidden + c] =
                static_cast<float>(((r * 37 + c * 13) % 29) - 14) * 0.08f;
        }
    }
    std::vector<float> ln_w(k_hidden), ln_b(k_hidden, 0.0f);
    for (int c = 0; c < k_hidden; ++c) ln_w[c] = 0.9f + 0.01f * static_cast<float>(c % 21);

    // proj_in = identity (4608x4608), proj_out maps each of the 5120 outputs to
    // one of the 4608 merged channels, so the expected value is analytic.
    std::vector<uint16_t> proj_in(static_cast<std::size_t>(k_merged) * k_merged, 0);
    for (int i = 0; i < k_merged; ++i) {
        proj_in[static_cast<std::size_t>(i) * k_merged + i] = f32_to_bf16(1.0f);
    }
    std::vector<uint16_t> proj_out(static_cast<std::size_t>(out_dim) * k_merged, 0);
    for (int r = 0; r < out_dim; ++r) {
        proj_out[static_cast<std::size_t>(r) * k_merged + (r % k_merged)] = f32_to_bf16(1.0f);
    }
    std::vector<float> proj_in_bias(k_merged, 0.0f);
    std::vector<float> proj_out_bias(out_dim);
    for (int r = 0; r < out_dim; ++r) proj_out_bias[r] = 0.01f * static_cast<float>((r % 17) - 8);

    DeviceArray<float> d_h(h_f32), d_ln_w(ln_w), d_ln_b(ln_b), d_bin(proj_in_bias),
        d_bout(proj_out_bias);
    DeviceArray<uint16_t> d_pin(proj_in), d_pout(proj_out);
    DeviceArray<uint16_t> d_in_bf16(std::vector<uint16_t>(static_cast<std::size_t>(h_rows) * k_hidden, 0));
    DeviceArray<uint16_t> d_mid_bf16(std::vector<uint16_t>(static_cast<std::size_t>(tiles_padded) * k_merged, 0));
    DeviceArray<float> d_gemm(
        std::vector<float>(static_cast<std::size_t>(tiles_padded) * out_dim, 0.0f));
    DeviceArray<uint16_t> d_w_scratch(
        std::vector<uint16_t>(static_cast<std::size_t>(out_dim) * k_merged, 0));
    DeviceArray<uint16_t> d_out(
        std::vector<uint16_t>(static_cast<std::size_t>(tiles_padded) * out_dim, 0xFFFFu));
    DeviceArray<uint8_t> d_ws(std::vector<uint8_t>(std::size_t{16} << 20, 0));

    vk::BlasScratch blas{d_ws.get(), d_ws.bytes(), gpu::PrefillGemmPath::heuristic, ctx.facts.sms,
                         ctx.facts.has_fp8};
    vk::MergeWeights mw{d_ln_w.get(),
                        d_ln_b.get(),
                        d_pin.get(),
                        nullptr,
                        nullptr,
                        nullptr,
                        d_bin.get(),
                        d_pout.get(),
                        nullptr,
                        nullptr,
                        nullptr,
                        d_bout.get()};
    vk::MergeScratch ms{d_in_bf16.get(), nullptr, nullptr, d_w_scratch.get(), d_gemm.get(),
                       d_mid_bf16.get()};
    vk::merge_project(d_h.get(), tiles, tiles_padded, gpu::VisionFormat::bf16, mw, ms, d_out.get(),
                      blas, ctx.stream.get(), out_dim);
    ctx.sync();
    const auto got = d_out.download();

    // Reference: bf16(layernorm) -> gelu_exact -> + proj_out_bias.
    std::vector<double> norm_bf16(static_cast<std::size_t>(tiles) * k_merged);
    for (int r = 0; r < tiles * 4; ++r) {
        double mean = 0.0;
        for (int c = 0; c < k_hidden; ++c)
            mean += h_f32[static_cast<std::size_t>(r) * k_hidden + c];
        mean /= k_hidden;
        double var = 0.0;
        for (int c = 0; c < k_hidden; ++c) {
            const double d = h_f32[static_cast<std::size_t>(r) * k_hidden + c] - mean;
            var += d * d;
        }
        var /= k_hidden;
        const double inv = 1.0 / std::sqrt(var + 1e-6);
        for (int c = 0; c < k_hidden; ++c) {
            const float y = static_cast<float>(
                (h_f32[static_cast<std::size_t>(r) * k_hidden + c] - mean) * inv * ln_w[c] +
                ln_b[c]);
            norm_bf16[static_cast<std::size_t>(r) * k_hidden + c] =
                static_cast<double>(bf16_to_f32(f32_to_bf16(y)));
        }
    }
    auto gelu_exact = [](double x) {
        return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
    };

    double max_err = 0.0;
    double probe_err = 0.0;
    for (int t = 0; t < tiles; ++t) {
        for (int r = 0; r < out_dim; ++r) {
            const double x = norm_bf16[static_cast<std::size_t>(t) * k_merged + (r % k_merged)];
            const double ref = gelu_exact(x) + proj_out_bias[r];
            const double v = bf16_to_f32(got[static_cast<std::size_t>(t) * out_dim + r]);
            const double e = std::fabs(v - ref);
            max_err = std::max(max_err, e);
            if (r == 2048 || r == 3000 || r == out_dim - 1) probe_err = std::max(probe_err, e);
        }
    }
    const bool ok = max_err < 0.08 && probe_err < 0.08;
    std::printf("%s merge_project llm_hidden=5120: max_err=%.4f tail_err=%.4f\n",
                ok ? "PASS" : "FAIL", max_err, probe_err);
    return ok;
}

bool test_mrope_two_images(const GpuContext& ctx, Rng& rng) {
    const int prompt_tokens = 14;
    const auto plan =
        seppia::models::qwen38::plan_vision_prompt(prompt_tokens, {{2, 64, 64}, {8, 32, 64}});
    const int tokens = prompt_tokens;
    const int q_heads = 24;
    const int kv_heads = 4;
    const int head_dim = 256;
    const int rotary_dim = 64;
    const float theta = 10000000.0f;

    const auto q_f = randn(rng, static_cast<std::size_t>(tokens) * q_heads * head_dim, 1.0);
    const auto k_f = randn(rng, static_cast<std::size_t>(tokens) * kv_heads * head_dim, 1.0);
    std::vector<uint16_t> q_bf16(q_f.size()), k_bf16(k_f.size());
    for (std::size_t i = 0; i < q_f.size(); ++i) q_bf16[i] = f32_to_bf16(q_f[i]);
    for (std::size_t i = 0; i < k_f.size(); ++i) k_bf16[i] = f32_to_bf16(k_f[i]);

    DeviceArray<uint16_t> d_q(q_bf16), d_k(k_bf16);
    DeviceArray<int32_t> d_mrope(plan.mrope_thw);
    seppia::models::hybrid_ops::apply_imrope_neox_bf16(
        reinterpret_cast<__nv_bfloat16*>(d_q.get()), reinterpret_cast<__nv_bfloat16*>(d_k.get()),
        d_mrope.get(), tokens, q_heads, kv_heads, head_dim, rotary_dim, theta, ctx.stream.get());
    ctx.sync();
    const auto got_q = d_q.download();
    const auto got_k = d_k.download();

    const int half = rotary_dim / 2;
    double max_err = 0.0;
    auto check_mat = [&](const std::vector<uint16_t>& orig, const std::vector<uint16_t>& got,
                         int heads) {
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < heads; ++h) {
                const std::size_t base = (static_cast<std::size_t>(t) * heads + h) * head_dim;
                for (int p = 0; p < half; ++p) {
                    const int pos = plan.mrope_thw[static_cast<std::size_t>(t) * 3u +
                                                   static_cast<std::size_t>(p % 3)];
                    const double inv_f = std::pow(static_cast<double>(theta),
                                                  -2.0 * p / static_cast<double>(rotary_dim));
                    const double ang = static_cast<double>(pos) * inv_f;
                    const double cs = std::cos(ang);
                    const double sn = std::sin(ang);
                    const double x0 = bf16_to_f32(orig[base + p]);
                    const double x1 = bf16_to_f32(orig[base + p + half]);
                    max_err = std::max(max_err,
                                       std::fabs(bf16_to_f32(got[base + p]) - (x0 * cs - x1 * sn)));
                    max_err = std::max(
                        max_err,
                        std::fabs(bf16_to_f32(got[base + p + half]) - (x0 * sn + x1 * cs)));
                }
                for (int d = rotary_dim; d < head_dim; ++d) {
                    if (got[base + d] != orig[base + d]) max_err = 1e9;
                }
            }
        }
    };
    check_mat(q_bf16, got_q, q_heads);
    check_mat(k_bf16, got_k, kv_heads);
    const bool ok = max_err < 1.5e-2;
    std::printf("%s Qwen3.8 M-RoPE two-image positions (hd=256 rotary=64): max_err=%.4f\n",
                ok ? "PASS" : "FAIL", max_err);
    return ok;
}

bool test_scatter_two_images_cross_chunk(const GpuContext& ctx, Rng& rng) {
    const int prompt_tokens = 14;
    const int hidden = 5120;
    const auto plan =
        seppia::models::qwen38::plan_vision_prompt(prompt_tokens, {{2, 64, 64}, {8, 32, 64}});
    if (plan.images.size() != 2 || plan.images[0].n_tokens != 4 ||
        plan.images[1].n_tokens != 2) {
        std::printf("FAIL vision prompt plan shape\n");
        return false;
    }

    std::vector<std::vector<uint16_t>> img_src;
    std::vector<DeviceArray<uint16_t>> d_img;
    d_img.reserve(plan.images.size());
    for (const auto& span : plan.images) {
        std::vector<uint16_t> src(static_cast<std::size_t>(span.n_tokens) * hidden);
        for (auto& v : src) v = static_cast<uint16_t>(rng.next() & 0xFFFFu);
        img_src.push_back(src);
        d_img.emplace_back(src);
    }

    bool ok = true;
    int injected_rows = 0;
    const std::vector<std::pair<int, int>> chunks = {{0, 5}, {5, 7}, {12, 2}};
    for (const auto& [start, len] : chunks) {
        std::vector<uint16_t> hidden_host(static_cast<std::size_t>(len) * hidden, 0xDEADu);
        std::vector<uint16_t> stage_host;
        std::vector<int32_t> vis_rows;
        for (std::size_t si = 0; si < plan.images.size(); ++si) {
            const auto& span = plan.images[si];
            const int lo = std::max(start, span.token_pos);
            const int hi = std::min(start + len, span.token_end);
            if (lo >= hi) continue;
            const int rows = hi - lo;
            const std::size_t base = stage_host.size();
            stage_host.resize(base + static_cast<std::size_t>(rows) * hidden);
            const auto& src = img_src[si];
            const std::size_t src_off =
                static_cast<std::size_t>(lo - span.token_pos) * hidden;
            std::copy_n(src.begin() + static_cast<std::ptrdiff_t>(src_off),
                        static_cast<std::size_t>(rows) * hidden, stage_host.begin() + base);
            for (int t = lo; t < hi; ++t) vis_rows.push_back(t - start);
            injected_rows += rows;
        }
        DeviceArray<uint16_t> d_hidden(hidden_host);
        DeviceArray<uint16_t> d_stage(stage_host);
        seppia::models::qwen38::scatter_vision_embeddings(
            d_hidden.get(), hidden, d_stage.get(), vis_rows.data(),
            static_cast<int>(vis_rows.size()), len, ctx.stream.get());
        ctx.sync();
        const auto got = d_hidden.download();
        for (int t = 0; t < len; ++t) {
            const int global_t = start + t;
            const uint16_t* expect = nullptr;
            for (std::size_t si = 0; si < plan.images.size(); ++si) {
                const auto& span = plan.images[si];
                if (global_t >= span.token_pos && global_t < span.token_end) {
                    expect = img_src[si].data() +
                             static_cast<std::size_t>(global_t - span.token_pos) * hidden;
                    break;
                }
            }
            for (int c = 0; c < hidden; ++c) {
                const uint16_t want = expect != nullptr ? expect[c] : 0xDEADu;
                if (got[static_cast<std::size_t>(t) * hidden + c] != want) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
        if (!ok) break;
    }
    ok = ok && injected_rows == plan.image_tokens;
    std::printf("%s vision embedding scatter across chunks + two images: rows=%d\n",
                ok ? "PASS" : "FAIL", injected_rows);
    return ok;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("models_qwen38_vision", [] {
        GpuContext ctx;
        Rng rng(20261220ULL);
        bool ok = true;
        ok &= test_config_5120();
        ok &= test_merge_project_5120(ctx);
        ok &= test_mrope_two_images(ctx, rng);
        ok &= test_scatter_two_images_cross_chunk(ctx, rng);
        return ok;
    });
}