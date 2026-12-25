#include "core/memory.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <bool NeedsSum>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_flat_kernel(const __nv_bfloat16* __restrict__ x, int m_rows, int cols, int nblocks,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m_rows * nblocks;
    if (idx >= total) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

// RMSNorm (optionally fused with residual add) fused with q8_1 activation quantization.
// Grid: one 256-thread block per (row, 8-block group); each block recomputes the row's RMS
// inverse with the same reduction order as norm::rms_norm, then its 8 warps normalize and
// quantize one 32-element q8 block each.
template <bool AddMix, bool NeedsSum>
__global__ void __launch_bounds__(256)
norm_q8_1_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ mix,
                 __nv_bfloat16* __restrict__ residual_h, const float* __restrict__ weight,
                 int rows, int cols, float eps, __nv_bfloat16* __restrict__ out_norm,
                 int nblocks, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int blocks_per_row = nblocks >> 3;
    const int row = static_cast<int>(blockIdx.x) / blocks_per_row;
    if (row >= rows) return;
    const int block_in_row = static_cast<int>(blockIdx.x) - row * blocks_per_row;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
    const __nv_bfloat16* xr = x + row_off;
    const __nv_bfloat16* mr = AddMix ? (mix + row_off) : nullptr;
    __shared__ float sm[8];
    float ss = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        float v = __bfloat162float(__ldg(xr + c));
        if constexpr (AddMix) {
            v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(__ldg(mr + c))));
        }
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_reduce_sum_256(ss, sm) / static_cast<float>(cols) + eps);
    const int b = (block_in_row << 3) + warp;
    const int c = (b << 5) + lane;
    float hv = __bfloat162float(__ldg(xr + c));
    if constexpr (AddMix) {
        hv = __bfloat162float(__float2bfloat16_rn(hv + __bfloat162float(__ldg(mr + c))));
        residual_h[row_off + c] = __float2bfloat16_rn(hv);
    }
    const float y = __bfloat162float(__float2bfloat16_rn(hv * inv * __ldg(weight + c)));
    out_norm[row_off + c] = __float2bfloat16_rn(y);
    const std::size_t idx = static_cast<std::size_t>(row) * nblocks + b;
    float d = 0.0f;
    float s = 0.0f;
    quantize_f32_warp32<NeedsSum>(y, q8_qs + idx * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

template <bool AddMix>
void launch_norm_q8_1(const __nv_bfloat16* x, const __nv_bfloat16* mix,
                      __nv_bfloat16* residual_h, const float* weight, int rows, int cols,
                      float eps, __nv_bfloat16* out_norm, bool needs_sum, cudaStream_t stream,
                      int slot) {
    SEPPIA_CHECK(x != nullptr && weight != nullptr && out_norm != nullptr,
                 "dense::norm_q8_1: null pointer");
    SEPPIA_CHECK(rows >= 1 && cols > 0 && (cols & 255) == 0,
                 "dense::norm_q8_1: invalid shape");
    if constexpr (AddMix) {
        SEPPIA_CHECK(mix != nullptr && residual_h != nullptr,
                     "dense::add_norm_q8_1: null pointer");
    }
    const int nblocks = cols >> 5;
    const int blocks_per_row = nblocks >> 3;
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), slot);
    const dim3 grid(static_cast<unsigned>(rows * blocks_per_row));
    if (needs_sum) {
        norm_q8_1_kernel<AddMix, true><<<grid, 256, 0, stream>>>(
            x, mix, residual_h, weight, rows, cols, eps, out_norm, nblocks, q8.qs, q8.ds);
    } else {
        norm_q8_1_kernel<AddMix, false><<<grid, 256, 0, stream>>>(
            x, mix, residual_h, weight, rows, cols, eps, out_norm, nblocks, q8.qs, q8.ds);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

namespace detail {

Q8ScratchDev q8_scratch_for_current_device(cudaStream_t init_stream) {
    constexpr std::size_t k_qs_bytes = static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m *
                                       k_q8_max_blocks * 8 * sizeof(int32_t);
    constexpr std::size_t k_ds_bytes =
        static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m * k_q8_max_blocks * sizeof(float2);
    constexpr std::size_t k_base_partial_bytes =
        static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_q8_splitk * 16 * k_max_decode_m *
        sizeof(float);
    constexpr std::size_t k_silu_partial_bytes =
        static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_silu_splitk_max * 32 *
        k_max_decode_m * sizeof(float);
    constexpr std::size_t k_partial_bytes = k_q8_partial_floats * sizeof(float);
    static_assert(k_base_partial_bytes <= k_partial_bytes);
    static_assert(k_silu_partial_bytes <= k_partial_bytes);
    constexpr std::size_t k_done_bytes =
        static_cast<std::size_t>(k_q8_done_max_tiles) * sizeof(uint32_t);
    static std::mutex mu;
    static std::array<cuda::DeviceBuffer, 16> bufs;
    static std::array<std::atomic<std::byte*>, 16> ptrs{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    SEPPIA_CHECK(dev >= 0 && dev < static_cast<int>(bufs.size()), "dense: invalid CUDA device");
    const auto d = static_cast<std::size_t>(dev);
    std::byte* base = ptrs[d].load(std::memory_order_acquire);
    if (base == nullptr) {
        std::lock_guard<std::mutex> lock(mu);
        base = ptrs[d].load(std::memory_order_relaxed);
        if (base == nullptr) {
            cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
            struct RestoreCaptureMode {
                cudaStreamCaptureMode mode;
                bool active;
                ~RestoreCaptureMode() noexcept {
                    if (active) (void)cudaThreadExchangeStreamCaptureMode(&mode);
                }
            } restore{prev_mode, swapped};
            bufs[d] = cuda::DeviceBuffer(k_qs_bytes + k_ds_bytes + k_partial_bytes + k_done_bytes);
            base = static_cast<std::byte*>(bufs[d].data());
            cudaStream_t zstream = init_stream;
            if (zstream != nullptr) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(zstream, &cap_st) == cudaSuccess &&
                    cap_st != cudaStreamCaptureStatusNone) {
                    zstream = nullptr;
                }
            }
            if (zstream != nullptr) {
                CUDA_CHECK(cudaMemsetAsync(base + k_qs_bytes + k_ds_bytes + k_partial_bytes, 0,
                                           k_done_bytes, zstream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(base + k_qs_bytes + k_ds_bytes + k_partial_bytes, 0,
                                           k_done_bytes, nullptr));
                cuda::sync_setup(nullptr);
            }
            ptrs[d].store(base, std::memory_order_release);
        }
    }
    return Q8ScratchDev{
        reinterpret_cast<int32_t*>(base),
        reinterpret_cast<float2*>(base + k_qs_bytes),
        reinterpret_cast<float*>(base + k_qs_bytes + k_ds_bytes),
        reinterpret_cast<uint32_t*>(base + k_qs_bytes + k_ds_bytes + k_partial_bytes)};
}

}  // namespace detail

Q8Scratch q8_1_scratch(int slot) {
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), slot);
    return Q8Scratch{q8.qs, reinterpret_cast<float*>(q8.ds)};
}

void q8_1_prewarm_scratch(Stream stream) {
    (void)q8_scratch_for_current_device(stream);
}

bool can_prepare_q8_1(const weights::Dense& w, int m) noexcept {
    if (m < 1 || m > k_q8_max_m) return false;
    if (dp4a_eligible(w) || q8_smallk_eligible(w)) {
        const int max_m =
            (w.layout == weights::DenseLayout::s8tc_16x32 && s8tc_supports_format(w.format))
                ? k_q8_max_m
                : k_max_decode_m;
        if (m <= max_m) return true;
    }
    if (m >= 2 && m <= k_max_decode_m &&
        w.format == weights::DenseFormat::iq4_nl && w.data != nullptr && w.rows > 0 &&
        w.cols > 0 && (w.cols & 255) == 0 &&
        (reinterpret_cast<std::uintptr_t>(w.data) & 1u) == 0u) {
        return true;
    }
    return iq_ext_dp4a_eligible(w, m);
}

void prepare_q8_1(const void* x_bf16, int m, int cols, bool needs_sum, Stream stream, int slot) {
    SEPPIA_CHECK(x_bf16 != nullptr, "dense::prepare_q8_1: null input");
    SEPPIA_CHECK(m >= 1 && m <= k_q8_max_m, "dense::prepare_q8_1: m must be in 1..32");
    SEPPIA_CHECK(cols > 0 && (cols & 31) == 0 && (cols >> 5) <= k_q8_max_blocks,
                 "dense::prepare_q8_1: invalid cols");
    const int nblocks = cols >> 5;
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), slot);
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (needs_sum) {
        quantize_x_q8_1_flat_kernel<true>
            <<<qgrid, 128, 0, stream>>>(xp, m, cols, nblocks, q8.qs, q8.ds);
    } else {
        quantize_x_q8_1_flat_kernel<false>
            <<<qgrid, 128, 0, stream>>>(xp, m, cols, nblocks, q8.qs, q8.ds);
    }
    CUDA_CHECK(cudaGetLastError());
}

void norm_q8_1(const void* x_bf16, const float* weight_f32, int rows, int cols, float eps,
               void* out_norm_bf16, bool needs_sum, Stream stream, int slot) {
    launch_norm_q8_1<false>(static_cast<const __nv_bfloat16*>(x_bf16), nullptr, nullptr,
                            weight_f32, rows, cols, eps,
                            static_cast<__nv_bfloat16*>(out_norm_bf16), needs_sum, stream, slot);
}

void add_norm_q8_1(void* residual_h_bf16, const void* mix_bf16, const float* weight_f32,
                   int rows, int cols, float eps, void* out_norm_bf16, bool needs_sum,
                   Stream stream, int slot) {
    auto* const h = static_cast<__nv_bfloat16*>(residual_h_bf16);
    launch_norm_q8_1<true>(h, static_cast<const __nv_bfloat16*>(mix_bf16), h, weight_f32, rows,
                           cols, eps, static_cast<__nv_bfloat16*>(out_norm_bf16), needs_sum,
                           stream, slot);
}

}  // namespace seppia::kernels::dense
