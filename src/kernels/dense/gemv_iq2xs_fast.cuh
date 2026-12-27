#pragma once

#include "kernels/dense/gemv_common.cuh"

#include <cstdint>

namespace seppia::kernels::dense::detail {

// IQ2_XS decode against a shared table split into low/high 32-bit arrays
// (lo at [0..511], hi at [512..1023]) instead of the interleaved 64-bit grid.
template <weights::DenseFormat Fmt>
__device__ __forceinline__ void vec_decode_slice_iq2xs(const uint8_t* b, int u,
                                                       const uint32_t* grid, int32_t (&w)[8],
                                                       float& f0, float& f1,
                                                       const uint64_t* grid64 = nullptr) {
    if constexpr (Fmt == weights::DenseFormat::iq2_xs) {
        const float d0 = vec_half_at(b);
        const uint32_t sc = b[66 + u];
        f0 = d0 * (0.5f + static_cast<float>(sc & 15u)) * 0.25f;
        f1 = d0 * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const auto* const table = reinterpret_cast<const uint32_t*>(grid64);
        const uint32_t* const tlo = table;
        const uint32_t* const thi = table + 512;
        const uint32_t q01 = vec_u32_a2(b + 2 + 8 * u);
        const uint32_t q23 = vec_u32_a2(b + 6 + 8 * u);
        const uint32_t qw[4] = {q01 & 0xFFFFu, q01 >> 16, q23 & 0xFFFFu, q23 >> 16};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q2 = qw[l];
            const uint32_t idx = q2 & 511u;
            const uint32_t lo = tlo[idx];
            const uint32_t hi = thi[idx];
            const uint8_t signs = iq_ext::k_ksigns_iq2xs[q2 >> 9];
            w[2 * l] = vec_negate_bytes(lo, signs & 0x0Fu);
            w[2 * l + 1] = vec_negate_bytes(hi, signs >> 4);
        }
    } else {
        vec_decode_slice<Fmt>(b, u, grid, w, f0, f1, grid64);
    }
}

}  // namespace seppia::kernels::dense::detail