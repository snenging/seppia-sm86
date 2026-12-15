#include "nn/linear.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace seppia::nn {
namespace {

bool prefill_int8_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("QWEN38_NO_INT8_PREFILL");
        return !(e != nullptr && e[0] == '1');
    }();
    return enabled;
}

void copy_unpad_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int rows, int cols, int src_ld,
                     Stream stream) {
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpy2DAsync(dst, row_bytes, src,
                                 static_cast<std::size_t>(src_ld) * sizeof(__nv_bfloat16),
                                 row_bytes, static_cast<std::size_t>(rows),
                                 cudaMemcpyDeviceToDevice, stream));
}

void run_linear(const Linear& lin, Ctx& c, detail::NormSpec norm, Tensor<const __nv_bfloat16> x,
                detail::OutKind out_kind, Tensor<__nv_bfloat16> dst_buf) {
    const int rows = x.rows;
    const int in_cols = lin.in_features();
    const int out_cols = lin.out_features();
    if (x.cols != in_cols) throw std::invalid_argument("Linear: input cols mismatch");
    if (dst_buf.rows != rows || dst_buf.cols != out_cols) {
        throw std::invalid_argument(out_kind == detail::OutKind::write_y
                                        ? "Linear::forward: output shape mismatch"
                                        : "Linear::add_to: hidden shape mismatch");
    }
    if (rows <= 0 || in_cols <= 0 || out_cols <= 0) return;

    const gpu::Facts& facts = detail::resolve_facts(lin.facts);
    const gpu::Paths& paths = detail::resolve_paths(lin.paths);

    const int step = detail::effective_chunk(rows, lin.chunk_rows);
    const bool use_gemv = kernels::dense::supports_gemv(lin.w, step);
    const bool use_native_fp8 =
        !use_gemv && facts.has_fp8 && lin.w.format == weights::DenseFormat::fp8 &&
        lin.w.layout == weights::DenseLayout::row_major && lin.w.row_map == nullptr &&
        lin.w.scales != nullptr && lin.w.zeros == nullptr && lin.w.group_elems == 0 &&
        step >= 64 && out_cols >= 64 && in_cols >= 256 && (in_cols % 16) == 0;
    const int fp8_n_pad = use_native_fp8 ? math::align_up(out_cols, 16) : out_cols;
    const bool pad_fp8_n = use_native_fp8 && (fp8_n_pad != out_cols);
    const bool want_int8 =
        prefill_int8_enabled() && !use_gemv && !use_native_fp8 && step >= 192 && step <= 4096 &&
        lin.w.layout == weights::DenseLayout::s8tc_16x32 && lin.w.row_map == nullptr &&
        (out_cols % 16) == 0 && (in_cols % 32) == 0 && lin.w.rows == out_cols;
    const bool use_small_gemm =
        !use_gemv && !want_int8 && kernels::dense::supports_small_gemm_q8(lin.w, step);
    const bool use_int8_gemm = want_int8;
    const bool need_dequant =
        !use_gemv && !use_native_fp8 && !use_small_gemm && !use_int8_gemm &&
        (lin.w.format != weights::DenseFormat::bf16 || lin.w.row_map != nullptr);
    const bool pad_bf16_n =
        !use_gemv && !use_native_fp8 && (out_cols % 8) != 0 && step >= 16 && out_cols <= 1024 &&
        in_cols >= 256 && (in_cols % 16) == 0 &&
        (need_dequant ||
         (lin.w.format == weights::DenseFormat::bf16 &&
          lin.w.layout == weights::DenseLayout::row_major && lin.w.row_map == nullptr));
    const int bf16_n_pad = pad_bf16_n ? math::align_up(out_cols, 8) : out_cols;
    const bool need_y_tmp = out_kind == detail::OutKind::add_h && (!use_gemv || lin.has_bias());

    auto outer = c.scope();
    auto w_bf16_buf = (need_dequant || pad_bf16_n) ? c.alloc<__nv_bfloat16>(bf16_n_pad, in_cols)
                                                   : Tensor<__nv_bfloat16>{};
    auto w_fp8_pad = pad_fp8_n ? c.alloc<uint8_t>(fp8_n_pad, in_cols) : Tensor<uint8_t>{};
    auto w_fp8_scales_pad = pad_fp8_n ? c.alloc<float>(fp8_n_pad, 1) : Tensor<float>{};
    auto blas_ws = !use_gemv ? c.alloc_ws(lin.blas_workspace_bytes) : Workspace{};
    const void* w_bf16 = lin.w.data;
    const void* w_fp8_ptr = lin.w.data;
    const float* w_fp8_scales = static_cast<const float*>(lin.w.scales);
    if (!c.is_measuring()) {
        if (need_dequant || pad_bf16_n) {
            if (need_dequant) {
                kernels::dense::dequant_rows(lin.w, w_bf16_buf.data, c.stream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    w_bf16_buf.data, lin.w.data,
                    static_cast<std::size_t>(out_cols) * in_cols * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            }
            if (pad_bf16_n) {
                CUDA_CHECK(cudaMemsetAsync(
                    w_bf16_buf.data + static_cast<std::size_t>(out_cols) * in_cols, 0,
                    static_cast<std::size_t>(bf16_n_pad - out_cols) * in_cols *
                        sizeof(__nv_bfloat16),
                    c.stream));
            }
            w_bf16 = w_bf16_buf.data;
        } else if (pad_fp8_n) {
            const std::size_t valid_bytes = static_cast<std::size_t>(out_cols) * in_cols;
            const std::size_t tail_bytes = static_cast<std::size_t>(fp8_n_pad - out_cols) * in_cols;
            CUDA_CHECK(cudaMemcpyAsync(w_fp8_pad.data, lin.w.data, valid_bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemsetAsync(w_fp8_pad.data + valid_bytes, 0, tail_bytes, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(w_fp8_scales_pad.data, lin.w.scales,
                                       static_cast<std::size_t>(out_cols) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemsetAsync(
                w_fp8_scales_pad.data + out_cols, 0,
                static_cast<std::size_t>(fp8_n_pad - out_cols) * sizeof(float), c.stream));
            w_fp8_ptr = w_fp8_pad.data;
            w_fp8_scales = w_fp8_scales_pad.data;
        }
    }

    for (int r0 = 0; r0 < rows; r0 += step) {
        auto tmp = c.scope();
        const int n = std::min(step, rows - r0);
        auto norm_tmp = norm.active() ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
        auto y_f32 = use_gemv ? c.alloc<float>(n, out_cols) : Tensor<float>{};
        auto exl3_ws = (use_gemv && lin.w.format == weights::DenseFormat::exl3)
                           ? c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(n, lin.w, facts.sms))
                           : Workspace{};
        auto y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, out_cols) : Tensor<__nv_bfloat16>{};
        const bool run_fp8 = use_native_fp8 && n >= 64;
        const int m_pad = run_fp8 ? math::align_up(n, 16) : 0;
        const bool pad_y_fp8 = run_fp8 && (m_pad != n || pad_fp8_n);
        auto y_bf16_pad =
            pad_bf16_n ? c.alloc<__nv_bfloat16>(n, bf16_n_pad) : Tensor<__nv_bfloat16>{};
        if (c.is_measuring()) {
            if (run_fp8) {
                auto fp8_sc = c.scope();
                (void)c.alloc<uint8_t>(m_pad, in_cols);
                (void)c.alloc<float>(m_pad, 1);
                (void)c.alloc<__nv_bfloat16>(m_pad, fp8_n_pad);
            }
            if (use_native_fp8) {
                auto fb_sc = c.scope();
                (void)c.alloc<__nv_bfloat16>(out_cols, in_cols);
            }
            continue;
        }

        Tensor<const __nv_bfloat16> in = x.slice(r0, n);
        if (norm.active()) {
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }

        auto slice_dst = dst_buf.slice(r0, n);
        if (use_gemv) {
            if (lin.w.format == weights::DenseFormat::exl3) {
                kernels::dense::exl3_gemv(in.data, n, lin.w, y_f32.data, nullptr, exl3_ws.data,
                                          exl3_ws.bytes, facts.sms, c.stream);
            } else if (out_kind == detail::OutKind::write_y && !lin.has_bias()) {
                // Decode fast path: gemv straight into bf16 (no float staging + convert pass).
                kernels::dense::gemv_bf16(in.data, n, in_cols, lin.w, slice_dst.data, facts, paths,
                                          c.stream);
                continue;
            } else {
                kernels::dense::gemv(in.data, n, in_cols, lin.w, y_f32.data, facts, paths, c.stream);
            }
            if (out_kind == detail::OutKind::write_y) {
                kernels::norm::f32_to_bf16(y_f32.data, slice_dst.data, y_f32.numel(), c.stream);
                if (lin.has_bias()) {
                    kernels::norm::add_bias(slice_dst.data, lin.bias, n, out_cols, c.stream);
                }
            } else if (lin.has_bias()) {
                kernels::norm::f32_to_bf16(y_f32.data, y_tmp.data, y_f32.numel(), c.stream);
                kernels::norm::add_bias(y_tmp.data, lin.bias, n, out_cols, c.stream);
                add_inplace(c, slice_dst, y_tmp);
            } else {
                kernels::norm::add_f32_to_bf16(slice_dst.data, y_f32.data, y_f32.numel(), c.stream);
            }
            continue;
        }

        if (use_int8_gemm && n == step) {
            // Large prefill chunks: W8A8 per-row int8 tensor-core GEMM (cuBLASLt), weights are
            // decoded straight from s8tc tiles into int8 (no bf16 materialization).
            const int m_pad = math::align_up(n, 16);
            bool int8_ok = true;
            {
                auto sc = c.scope();
                auto w_i8 = c.alloc<int8_t>(out_cols, in_cols);
                auto w_scales = c.alloc<float>(out_cols, 1);
                auto x_i8 = c.alloc<int8_t>(m_pad, in_cols);
                auto x_scales = c.alloc<float>(m_pad, 1);
                // 96 MiB of int32 staging lets every chunk up to 1024 rows run as one GEMM
                // for the widest matrix (17408 cols), avoiding a second full weight read.
                constexpr std::size_t k_max_i32_bytes = std::size_t{96} << 20;
                const std::size_t row_i32_bytes =
                    static_cast<std::size_t>(out_cols) * sizeof(int32_t);
                int m_tile = m_pad;
                if (row_i32_bytes > 0) {
                    const int fit = static_cast<int>(k_max_i32_bytes / row_i32_bytes);
                    m_tile = std::clamp(fit & ~15, 16, m_pad);
                }
                // Split rows evenly when more than one tile is required.
                const int n_tiles_m = (n + m_tile - 1) / m_tile;
                const int tile_rows = math::align_up((n + n_tiles_m - 1) / n_tiles_m, 16);
                m_tile = std::min(m_tile, tile_rows);
                auto y_i32 = c.alloc<int32_t>(m_tile, out_cols);
                Tensor<__nv_bfloat16> dst =
                    (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                if (!c.is_measuring()) {
                    kernels::dense::detail::s8tc_dequant_int8_rows(lin.w, w_i8.data, w_scales.data,
                                                           c.stream);
                    kernels::dense::quantize_act_int8(in.data, 1, n, m_pad, in_cols, x_i8.data,
                                                      x_scales.data, c.stream);
                    for (int r0 = 0; r0 < n; r0 += m_tile) {
                        const int r_rows = std::min(m_tile, n - r0);
                        const int r_pad = math::align_up(r_rows, 16);
                        const bool ok = kernels::blas::int8_gemm(
                            x_i8.data + static_cast<std::size_t>(r0) * in_cols, in_cols,
                            w_i8.data, in_cols, y_i32.data, out_cols, r_pad, out_cols, in_cols,
                            blas_ws.data, blas_ws.bytes, c.stream, paths.prefill_gemm, facts.sms);
                        if (!ok) {
                            int8_ok = false;
                            break;
                        }
                        kernels::dense::scale_i32_to_bf16(
                            y_i32.data, out_cols,
                            dst.data + static_cast<std::size_t>(r0) * out_cols, out_cols,
                            x_scales.data + r0, w_scales.data, r_rows, out_cols, c.stream);
                    }
                }
                if (int8_ok && !c.is_measuring() && lin.has_bias()) {
                    kernels::norm::add_bias(dst.data, lin.bias, n, out_cols, c.stream);
                }
            }
            if (int8_ok) {
                if (out_kind == detail::OutKind::add_h) add_inplace(c, slice_dst, y_tmp);
                continue;
            }
            perf::state().note("int8_gemm_fallback", "nn::Linear int8_gemm unsupported; using bf16");
            // Rare fallback: dequantize to bf16 and use cuBLAS BF16 GEMM.
            auto fb = c.scope();
            auto w_tmp = c.alloc<__nv_bfloat16>(out_cols, in_cols);
            if (c.is_measuring()) continue;
            kernels::dense::dequant_rows(lin.w, w_tmp.data, c.stream);
            Tensor<__nv_bfloat16> gemm_dst =
                (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
            kernels::blas::bf16_gemm(in.data, in_cols, w_tmp.data, in_cols, gemm_dst.data,
                                     out_cols, false, n, out_cols, in_cols, blas_ws.data,
                                     blas_ws.bytes, c.stream, paths.prefill_gemm, facts.sms);
            if (lin.has_bias()) {
                kernels::norm::add_bias(gemm_dst.data, lin.bias, n, out_cols, c.stream);
            }
            if (out_kind == detail::OutKind::add_h) add_inplace(c, slice_dst, y_tmp);
            continue;
        }

        if (use_small_gemm && n == step) {
            auto sm_ws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(n, in_cols));
            if (c.is_measuring()) continue;
            if (out_kind == detail::OutKind::write_y) {
                kernels::dense::small_gemm_bf16(in.data, n, in_cols, lin.w, slice_dst.data,
                                                sm_ws.data, sm_ws.bytes, false, facts, paths,
                                                c.stream);
                if (lin.has_bias()) {
                    kernels::norm::add_bias(slice_dst.data, lin.bias, n, out_cols, c.stream);
                }
            } else {
                auto tmp_bf = c.alloc<__nv_bfloat16>(n, out_cols);
                kernels::dense::small_gemm_bf16(in.data, n, in_cols, lin.w, tmp_bf.data,
                                                sm_ws.data, sm_ws.bytes, false, facts, paths,
                                                c.stream);
                if (lin.has_bias()) {
                    kernels::norm::add_bias(tmp_bf.data, lin.bias, n, out_cols, c.stream);
                }
                add_inplace(c, slice_dst, tmp_bf);
            }
            continue;
        }

        Tensor<__nv_bfloat16> gemm_dst =
            (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
        bool gemm_done = false;
        if (run_fp8) {
            auto fp8_sc = c.scope();
            auto x_fp8 = c.alloc<uint8_t>(m_pad, in_cols);
            auto x_scales = c.alloc<float>(m_pad, 1);
            auto y_fp8_pad =
                pad_y_fp8 ? c.alloc<__nv_bfloat16>(m_pad, fp8_n_pad) : Tensor<__nv_bfloat16>{};
            kernels::dense::quantize_act_fp8(in.data, n, in_cols, x_fp8.data, x_scales.data,
                                             c.stream);
            if (m_pad != n) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8.data + static_cast<std::size_t>(n) * in_cols, 0,
                    static_cast<std::size_t>(m_pad - n) * in_cols, c.stream));
            }
            Tensor<__nv_bfloat16> fp8_dst = pad_y_fp8 ? y_fp8_pad : gemm_dst;
            if (kernels::blas::fp8_gemm(x_fp8.data, in_cols, w_fp8_ptr, in_cols, fp8_dst.data,
                                        fp8_n_pad, false, m_pad, fp8_n_pad, in_cols, false,
                                        blas_ws.data, blas_ws.bytes, c.stream, paths.prefill_gemm,
                                        facts.sms)) {
                kernels::dense::scale_bf16_rows_cols(fp8_dst.data, fp8_n_pad, x_scales.data,
                                                     w_fp8_scales, n, fp8_n_pad, c.stream);
                if (pad_fp8_n) {
                    copy_unpad_bf16(gemm_dst.data, fp8_dst.data, n, out_cols, fp8_n_pad, c.stream);
                } else if (m_pad != n) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        gemm_dst.data, fp8_dst.data,
                        static_cast<std::size_t>(n) * out_cols * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, c.stream));
                }
                gemm_done = true;
            } else {
                perf::state().note("fp8_gemm_fallback", "nn::Linear fp8_gemm unsupported; using bf16");
            }
        }
        if (!gemm_done) {
            auto fb_sc = c.scope();
            const void* w_ptr = w_bf16;
            if (use_native_fp8) {
                auto w_tmp = c.alloc<__nv_bfloat16>(out_cols, in_cols);
                kernels::dense::dequant_rows(lin.w, w_tmp.data, c.stream);
                w_ptr = w_tmp.data;
            }
            Tensor<__nv_bfloat16> out_mat = pad_bf16_n ? y_bf16_pad : gemm_dst;
            const int n_gemm = pad_bf16_n ? bf16_n_pad : out_cols;
            kernels::blas::bf16_gemm(in.data, in_cols, w_ptr, in_cols, out_mat.data, n_gemm, false,
                                     n, n_gemm, in_cols, blas_ws.data, blas_ws.bytes, c.stream,
                                     paths.prefill_gemm, facts.sms);
            if (pad_bf16_n) {
                copy_unpad_bf16(gemm_dst.data, y_bf16_pad.data, n, out_cols, bf16_n_pad, c.stream);
            }
        }
        if (lin.has_bias()) kernels::norm::add_bias(gemm_dst.data, lin.bias, n, out_cols, c.stream);
        if (out_kind == detail::OutKind::add_h) add_inplace(c, slice_dst, y_tmp);
    }
}

}

void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, {}, x, detail::OutKind::write_y, y);
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                     Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                     Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, {}, x, detail::OutKind::add_h, h);
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                    Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::add_h, h);
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                    Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::add_h, h);
}

}
