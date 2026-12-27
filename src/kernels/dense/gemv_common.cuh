#pragma once

#include "kernels/common/atomic.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/iq_grids.cuh"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/reduce.cuh"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/weight_tile.cuh"
#include "kernels/dense/weight_tile_dp4a.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::kernels::dense::detail {

inline constexpr int k_mma_u_bf16 = 3;
inline constexpr int k_mma_u_q = 3;
inline constexpr int k_mma_u_q_proj = 4;
inline constexpr int k_proj_splitk = 3;
inline constexpr int k_conv_splitk = 8;
inline constexpr int k_head_splitk = 3;

inline constexpr int k_q8_max_inputs = 3;
inline constexpr int k_q8_max_m = k_max_batch_decode_m;
inline constexpr int k_q8_max_blocks = 1024;
inline constexpr int k_q8_slot_blocks = k_q8_max_m * k_q8_max_blocks;
inline constexpr int k_q8_splitk = 8;
inline constexpr int k_q8_splitk_max_tiles = 32;
inline constexpr int k_silu_splitk_max = 16;

struct Q8ScratchDev {
    int32_t* qs = nullptr;
    float2* ds = nullptr;
    float* split_partial = nullptr;
    uint32_t* split_done = nullptr;
};

inline Q8ScratchDev slot_of(const Q8ScratchDev& q8, int slot) {
    SEPPIA_CHECK(slot >= 0 && slot < k_q8_max_inputs, "dense: invalid q8 scratch slot");
    const std::size_t off = static_cast<std::size_t>(slot) * k_q8_slot_blocks;
    return Q8ScratchDev{q8.qs + off * 8, q8.ds + off, q8.split_partial, q8.split_done};
}


inline bool q8_smallk_eligible(const weights::Dense& w) noexcept {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) return false;
    if (w.format != weights::DenseFormat::q8_0 || w.layout != weights::DenseLayout::row_major) {
        return false;
    }
    if ((w.cols & 31) != 0 || w.cols > 1024) return false;
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 7u) != 0u) return false;
    if (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
        return false;
    }
    return true;
}

inline bool dp4a_eligible(const weights::Dense& w) noexcept {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) return false;
    if (!supports_dp4a_format(w.format) || ((w.cols & 255) != 0)) return false;
    if ((w.cols >> 5) > k_q8_max_blocks) return false;
    using F = weights::DenseFormat;
    if (w.format == F::q8_0) {
        if ((reinterpret_cast<std::uintptr_t>(w.data) & 7u) != 0u) return false;
        if (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
            return false;
        }
        return true;
    }
    if (w.format == F::q2_0 || w.format == F::iq1_s || w.format == F::iq1_m ||
        w.format == F::iq2_xxs || w.format == F::iq2_xs || w.format == F::iq2_s ||
        w.format == F::iq3_xxs || w.format == F::iq3_s) {
        return (reinterpret_cast<std::uintptr_t>(w.data) & 1u) == 0u;
    }
    return (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u;
}

inline bool native_fused_weight_ok(const weights::Dense& w, bool allow_row_map) noexcept {
    return is_native_format(w.format) && w.layout == weights::DenseLayout::row_major &&
           w.data != nullptr && (allow_row_map || w.row_map == nullptr) &&
           (w.format == weights::DenseFormat::bf16 || w.scales != nullptr) && w.rows > 0 &&
           w.cols > 0 && (w.cols & 255) == 0;
}

inline int pick_native_mma_split_k(int rows, int cols, int num_mats, weights::DenseFormat fmt,
                                   int sms, int warps = 4) noexcept {
    const int k_unit = warps * ((fmt != weights::DenseFormat::bf16) ? 64 : 32);
    if (k_unit <= 0 || (cols % k_unit) != 0) return 0;
    const int total_units = cols / k_unit;
    const int row_tiles = (rows + 15) / 16;
    if (total_units <= 0 || row_tiles <= 0) return 0;
    if (row_tiles > k_q8_done_max_tiles) return (num_mats == 1) ? 1 : 0;
    const std::size_t per_sk = static_cast<std::size_t>(row_tiles) * num_mats * 128u;
    if (per_sk > k_q8_partial_floats) return (num_mats == 1) ? 1 : 0;
    const int cap_sk = static_cast<int>(std::min<std::size_t>(16, k_q8_partial_floats / per_sk));
    const int max_sk = std::min(total_units, cap_sk);
    const int base_ctas = row_tiles * num_mats;
    const int target = (sms > 0) ? sms : 128;
    int split_k = 1;
    while (split_k * 2 <= max_sk && base_ctas * split_k < target) split_k *= 2;
    return split_k;
}

// On sm_90+ PDL, memory-clobber loads keep dependent activation reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_x_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void pdl_fence_and_launch(uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();
}

template <int M>
struct ProjEpi {
    static constexpr int k_inputs = 3;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* xin;
    const int* segments;
    int nseg;
    int rows;
    float* out;

    __device__ __forceinline__ int input_of(int row) const {
        for (int s = 0; s < nseg; ++s) {
            const int b = __ldg(segments + 3 * s);
            const int e = __ldg(segments + 3 * s + 1);
            if (row >= b && row < e) return __ldg(segments + 3 * s + 2);
        }
        return -1;
    }

    __device__ __forceinline__ const __nv_bfloat16* x_of(int i) const {
        return xin + static_cast<std::size_t>(i) * M * k_h;
    }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        out[static_cast<std::size_t>(m) * rows + row] = round_bf16(v);
    }
};

template <int M>
struct HeadEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* x;
    int vocab;
    float* out;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        __stcs(out + static_cast<std::size_t>(m) * vocab + row,
               tanhf(round_bf16(v) / 30.0f) * 30.0f);
    }
};

template <int M>
struct GemvEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = true;
    const __nv_bfloat16* x;
    int rows;
    float* out_f32;
    uint16_t* out_bf16;
    DenseEpilogue epi = {};

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        const std::size_t off = static_cast<std::size_t>(m) * rows + row;
        if (out_bf16 != nullptr) store_dense_bf16(out_bf16, off, v, epi);
        else out_f32[off] = round_bf16(v);
    }
};

template <int M>
struct GemvAddEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = true;
    const __nv_bfloat16* x;
    int rows;
    const uint16_t* residual;
    uint16_t* out_bf16;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        const std::size_t off = static_cast<std::size_t>(m) * rows + row;
        const float rv = __bfloat162float(__ushort_as_bfloat16(residual[off]));
        out_bf16[off] = f32_to_bf16_bits(round_bf16(v) + rv);
    }
};

template <int M, bool Tree>
struct ConvEpiState {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = false;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* x;
    const float* conv_w;
    float* state;
    float* out;
    float* hist;
    const uint64_t* tree_mask;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void load_ext(int c, const float (&acc)[M],
                                             float (&ext)[M + 3]) const {
#pragma unroll
        for (int j = 0; j < 3; ++j) ext[j] = state[j * k_h + c];
#pragma unroll
        for (int m = 0; m < M; ++m) ext[3 + m] = round_bf16(acc[m]);
    }

    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
    __device__ __forceinline__ float pick_ext(int idx, const float (&ext)[M + 3]) const {
        float v = ext[0];
#pragma unroll
        for (int k = 1; k < M + 3; ++k) v = (k == idx) ? ext[k] : v;
        return v;
    }

    __device__ __forceinline__ void emit_token(int c, int m, float4 cw,
                                               const float (&ext)[M + 3]) const {
        float v0 = ext[3 + m];
        float v1, v2, v3;
        if constexpr (Tree) {
            uint64_t anc = pdl_load_gpu_relaxed_u64(tree_mask + m) & prefix_bitmask_u64(m);
            int i1 = 2, i2 = 1, i3 = 0;
            if (anc != 0ULL) {
                const int p1 = 63 - __clzll(static_cast<long long>(anc));
                i1 = 3 + p1;
                anc ^= (1ULL << p1);
                if (anc != 0ULL) {
                    const int p2 = 63 - __clzll(static_cast<long long>(anc));
                    i2 = 3 + p2;
                    anc ^= (1ULL << p2);
                    i3 = (anc != 0ULL) ? (3 + (63 - __clzll(static_cast<long long>(anc)))) : 2;
                } else {
                    i2 = 2;
                    i3 = 1;
                }
            }
            v1 = pick_ext(i1, ext);
            v2 = pick_ext(i2, ext);
            v3 = pick_ext(i3, ext);
        } else {
            v3 = ext[m];
            v2 = ext[m + 1];
            v1 = ext[m + 2];
        }
        const float s = cw.x * v3 + cw.y * v2 + cw.z * v1 + cw.w * v0;
        out[static_cast<std::size_t>(m) * k_h + c] = (s + v0) * (1.0f / sqrtf(5.0f));
        if (hist) hist[static_cast<std::size_t>(m) * k_h + c] = v0;
    }

    __device__ __forceinline__ void store(int c, const float (&acc)[M], int gl,
                                          uint32_t mask) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (gl == m) emit_token(c, m, cw, ext);
        }
        if constexpr (!Tree) {
            __syncwarp(mask);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (gl == j) state[j * k_h + c] = ext[M + j];
            }
        } else {
            (void)mask;
        }
    }

    __device__ __forceinline__ void store_row(int c, const float (&acc)[M]) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) emit_token(c, m, cw, ext);
        if constexpr (!Tree) {
#pragma unroll
            for (int j = 0; j < 3; ++j) state[j * k_h + c] = ext[M + j];
        }
    }
};

template <int M> using ConvEpi = ConvEpiState<M, false>;
template <int M> using ConvTreeEpi = ConvEpiState<M, true>;

template <weights::DenseFormat Fmt>
__device__ __forceinline__ float native_row_scale(const float* scales, std::size_t wrow) {
    if constexpr (Fmt == weights::DenseFormat::bf16) return 1.0f;
    else if constexpr (Fmt == weights::DenseFormat::fp8) return __ldg(scales + wrow);
    else return __ldg(scales + wrow) * k_int8_sm_unit;
}

template <weights::DenseFormat Fmt, bool HasB>
__device__ __forceinline__ void mma_step(float (&c)[4], const uint4& av, const uint4& bv,
                                         const uint4& x0, const uint4& x1) {
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        (void)x1;
        const uint32_t af0[4] = {av.x, HasB ? bv.x : 0u, av.y, HasB ? bv.y : 0u};
        const uint32_t af1[4] = {av.z, HasB ? bv.z : 0u, av.w, HasB ? bv.w : 0u};
        mma_m16n8k16_bf16(c, af0, x0.x, x0.y);
        mma_m16n8k16_bf16(c, af1, x0.z, x0.w);
    } else {
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        auto lo = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8
                       ? i8_sm_lo_to_bf16x2(w)
                       : fp8x::e4m3x2_to_bf16x2(static_cast<uint16_t>(w));
        };
        auto hi = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8
                       ? i8_sm_hi_to_bf16x2(w)
                       : fp8x::e4m3x2_to_bf16x2(static_cast<uint16_t>(w >> 16));
        };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t af[4] = {lo(aw[s]), HasB ? lo(bw[s]) : 0u,
                                    hi(aw[s]), HasB ? hi(bw[s]) : 0u};
            mma_m16n8k16_bf16(c, af, xw[2 * s], xw[2 * s + 1]);
        }
    }
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void mma_load_x_step(float (&c)[4], const uint4& av, const uint4& bv,
                                                const __nv_bfloat16* xp, bool lx) {
    const uint4 x0 = lx ? load_x_u4(xp) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 x1 =
        (Fmt != weights::DenseFormat::bf16 && lx) ? load_x_u4(xp + 8) : make_uint4(0u, 0u, 0u, 0u);
    mma_step<Fmt, true>(c, av, bv, x0, x1);
}

template <l2::Evict Evict>
__device__ __forceinline__ uint4 ld_stream_256b_pred(const void* ptr, bool pred, uint64_t wpol) {
    return pred ? l2::ld_stream_256b<Evict>(ptr, wpol) : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void mma_store_tile_smem(float (&sm)[8][17], const float (&c)[4], int g,
                                                    int t) {
    sm[2 * t][g] = c[0];
    sm[2 * t + 1][g] = c[1];
    sm[2 * t][g + 8] = c[2];
    sm[2 * t + 1][g + 8] = c[3];
}

template <weights::DenseFormat Fmt, int NJ, int U, l2::Evict Evict, bool Pred, bool Use256B>
__device__ __forceinline__ void mma_k_loop(float (&c)[4], const uint8_t* wa, const uint8_t* wb,
                                           const __nv_bfloat16* xp, bool la, bool lb, bool lx,
                                           uint64_t wpol, uint32_t zero_opaque, bool& waited) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;

#pragma unroll 1
    for (int jb = 0; jb < NJ; jb += U) {
        uint4 a_vec[U], b_vec[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
            auto ld_w = [&](const void* p) {
                if constexpr (Use256B) return l2::ld_stream_256b<Evict>(p, wpol);
                else return l2::ld_stream<Evict>(p, wpol);
            };
            if constexpr (Pred) {
                a_vec[u] = la ? ld_w(wa + off) : make_uint4(0u, 0u, 0u, 0u);
                b_vec[u] = lb ? ld_w(wb + off) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                a_vec[u] = ld_w(wa + off);
                b_vec[u] = ld_w(wb + off);
            }
        }
        if (!waited) {
            pdl_wait_fenced(zero_opaque);
            waited = true;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
            const uint4 x0 = lx ? load_x_u4(xp + xoff) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = (Fmt != weights::DenseFormat::bf16 && lx)
                                 ? load_x_u4(xp + xoff + 8)
                                 : make_uint4(0u, 0u, 0u, 0u);
            mma_step<Fmt, true>(c, a_vec[u], b_vec[u], x0, x1);
        }
    }
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void unpack_native8(uint32_t w0, uint32_t w1, float (&wf)[8]) {
    static_assert(Fmt == weights::DenseFormat::fp8 || Fmt == weights::DenseFormat::int8);
    if constexpr (Fmt == weights::DenseFormat::fp8) {
        fp8x::unpack_e4m3x4(w0, wf + 0);
        fp8x::unpack_e4m3x4(w1, wf + 4);
    } else {
        const uint32_t b[4] = {i8_sm_lo_to_bf16x2(w0), i8_sm_hi_to_bf16x2(w0),
                               i8_sm_lo_to_bf16x2(w1), i8_sm_hi_to_bf16x2(w1)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i + 0] = bf16_lo_to_f32(b[i]);
            wf[2 * i + 1] = bf16_hi_to_f32(b[i]);
        }
    }
}

template <int M>
__device__ __forceinline__ void accum_wf8_m(const float (&wf)[8], const __nv_bfloat16* x_base,
                                            int x_stride, int col, float (&acc)[M]) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float xf[8];
        unpack_bf16x8(load_x_u4(x_base + static_cast<std::size_t>(m) * x_stride + col), xf);
        float a = acc[m];
#pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
        acc[m] = a;
    }
}

template <weights::DenseFormat Fmt, int M>
__device__ __forceinline__ void accum_native_u2_m(uint2 wv, const __nv_bfloat16* x_base,
                                                  int x_stride, int col, float (&acc)[M]) {
    static_assert(Fmt != weights::DenseFormat::bf16);
    if constexpr (M == 1 && Fmt == weights::DenseFormat::fp8) {
        const uint4 x0 = load_x_u4(x_base + col);
        acc[0] = fp8x::dot_e4m3x4_bf16(wv.y, x0.z, x0.w,
                                       fp8x::dot_e4m3x4_bf16(wv.x, x0.x, x0.y, acc[0]));
        return;
    }
    float wf[8];
    unpack_native8<Fmt>(wv.x, wv.y, wf);
    accum_wf8_m<M>(wf, x_base, x_stride, col, acc);
}

template <weights::DenseFormat Fmt, int M>
__device__ __forceinline__ void accum_native_u4_m(uint4 wv, const __nv_bfloat16* x_base,
                                                  int x_stride, int col, float (&acc)[M]) {
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        float wf[8];
        unpack_bf16x8(wv, wf);
        accum_wf8_m<M>(wf, x_base, x_stride, col, acc);
    } else {
        accum_native_u2_m<Fmt, M>(make_uint2(wv.x, wv.y), x_base, x_stride, col, acc);
        accum_native_u2_m<Fmt, M>(make_uint2(wv.z, wv.w), x_base, x_stride, col + 8, acc);
    }
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, l2::Evict Evict>
__device__ __forceinline__ void dp4a_row_accum(const weights::Dense& w, int phys_row, int sk,
                                               int nchunks, const int32_t* __restrict__ q8_qs,
                                               const float2* __restrict__ q8_ds, int nblocks,
                                               uint64_t wpol, int lane, float (&acc)[M]) {
    if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        // Decode 4 independent 256-value blocks per loop iteration. Issuing the four block
        // loads before consuming any of them raises per-warp memory-level parallelism, which
        // matters here because each row is only ~2.5-9 KiB of raw IQ4_XS bytes.
        const auto* const w_bytes = static_cast<const uint8_t*>(w.data);
        const int ib = lane >> 2;
        const int g = lane & 3;
        const std::size_t row_block_base =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        auto block_ptr = [&](int cb) {
            const std::size_t gb = row_block_base + static_cast<std::size_t>(cb);
            return reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockIQ4_XS));
        };
        auto load_v = [&](int cb, uint32_t& vv) {
            vv = detail::ld_u32_stream<Evict>(block_ptr(cb) + 2 + lane, wpol);
        };
        auto load_headers = [&](int cb, int count) -> uint32_t {
            // Two u32 header words per block, loaded together by lanes 0..2*count-1.
            if (lane < 2 * count) {
                const int bi = lane >> 1;
                return detail::ld_u32_stream<Evict>(block_ptr(cb + bi * WarpsPerRow) + (lane & 1),
                                                    wpol);
            }
            return 0u;
        };
        auto decode_block = [&](uint32_t hdr_w, int h_lane, uint32_t vv, uint32_t& q_lo,
                                uint32_t& q_hi, float& dl) {
            const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane);
            const uint32_t scales_l = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane + 1);
            const float d = quant_f16_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            const uint32_t scales_h = h0 >> 16;
            const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            dl = d * static_cast<float>(ls - 32);
            q_lo = static_cast<uint32_t>(iq4nl_decode4_nibbles(vv & 0x0F0F0F0Fu));
            q_hi = static_cast<uint32_t>(iq4nl_decode4_nibbles((vv >> 4) & 0x0F0F0F0Fu));
        };
        auto accum_block = [&](int cb, uint32_t q_lo, uint32_t q_hi, float dl, float (&a)[M]) {
            const int blk_base = cb << 3;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t b =
                    static_cast<std::size_t>(m) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + ib);
                const int32_t dp = __dp4a(static_cast<int32_t>(q_hi), __ldg(q8_qs + b * 8 + g + 4),
                                          __dp4a(static_cast<int32_t>(q_lo),
                                                 __ldg(q8_qs + b * 8 + g), 0));
                a[m] = fmaf(dl * __ldg(q8_ds + b).x, static_cast<float>(dp), a[m]);
            }
        };
        int cb = sk;
        for (; cb + 3 * WarpsPerRow < nchunks; cb += 4 * WarpsPerRow) {
            uint32_t v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) load_v(cb + i * WarpsPerRow, v[i]);
            const uint32_t hdr_w = load_headers(cb, 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t q_lo, q_hi;
                float dl;
                decode_block(hdr_w, 2 * i, v[i], q_lo, q_hi, dl);
                accum_block(cb + i * WarpsPerRow, q_lo, q_hi, dl, acc);
            }
        }
        for (; cb < nchunks; cb += WarpsPerRow) {
            uint32_t v, q_lo, q_hi;
            float dl;
            load_v(cb, v);
            const uint32_t hdr_w = load_headers(cb, 1);
            decode_block(hdr_w, 0, v, q_lo, q_hi, dl);
            accum_block(cb, q_lo, q_hi, dl, acc);
        }
        return;
    }
    if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* const w_bytes = static_cast<const uint8_t*>(w.data);
        const int chunk64 = lane >> 3;
        const int g = lane & 7;
        const int sb_lo = 2 * chunk64;
        const int sb_hi = sb_lo + 1;
        const std::size_t row_block_base =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        auto block_ptr = [&](int cb) {
            const std::size_t gb = row_block_base + static_cast<std::size_t>(cb);
            return reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockQ4_K));
        };
        auto load_v = [&](int cb, uint32_t& vv) {
            vv = detail::ld_u32_stream<Evict>(block_ptr(cb) + 4 + lane, wpol);
        };
        auto load_headers = [&](int cb, int count) -> uint32_t {
            if (lane < 4 * count) {
                const int bi = lane >> 2;
                return detail::ld_u32_stream<Evict>(block_ptr(cb + bi * WarpsPerRow) + (lane & 3),
                                                    wpol);
            }
            return 0u;
        };
        auto decode_block = [&](uint32_t hdr_w, int h_lane, uint32_t vv, uint32_t& q_lo,
                                uint32_t& q_hi, float& ds_lo, float& dm_lo, float& ds_hi,
                                float& dm_hi) {
            const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane);
            const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane + 1);
            const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane + 2);
            const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane + 3);
            const float d = quant_f16_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            const float dmin = quant_f16_to_f32(static_cast<uint16_t>(h0 >> 16));
            uint32_t sc_lo = 0, m_lo = 0, sc_hi = 0, m_hi = 0;
            detail::decode_k4_sc_m_u32(sb_lo, s0, s1, s2, sc_lo, m_lo);
            detail::decode_k4_sc_m_u32(sb_hi, s0, s1, s2, sc_hi, m_hi);
            ds_lo = d * static_cast<float>(sc_lo);
            dm_lo = dmin * static_cast<float>(m_lo);
            ds_hi = d * static_cast<float>(sc_hi);
            dm_hi = dmin * static_cast<float>(m_hi);
            q_lo = vv & 0x0F0F0F0Fu;
            q_hi = (vv >> 4) & 0x0F0F0F0Fu;
        };
        auto accum_block = [&](int cb, uint32_t q_lo, uint32_t q_hi, float ds_lo, float dm_lo,
                               float ds_hi, float dm_hi, float (&a)[M]) {
            const int blk_base = cb << 3;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t b_lo =
                    static_cast<std::size_t>(m) * nblocks + blk_base + sb_lo;
                const std::size_t b_hi =
                    static_cast<std::size_t>(m) * nblocks + blk_base + sb_hi;
                const int32_t dp_lo =
                    __dp4a(static_cast<int32_t>(q_lo), __ldg(q8_qs + b_lo * 8 + g), 0);
                const int32_t dp_hi =
                    __dp4a(static_cast<int32_t>(q_hi), __ldg(q8_qs + b_hi * 8 + g), 0);
                const float2 xd_lo = __ldg(q8_ds + b_lo);
                const float2 xd_hi = __ldg(q8_ds + b_hi);
                a[m] = fmaf(ds_lo * xd_lo.x, static_cast<float>(dp_lo), a[m]);
                a[m] = fmaf(ds_hi * xd_hi.x, static_cast<float>(dp_hi), a[m]);
                if (g == 0) {
                    a[m] = fmaf(-dm_lo, xd_lo.y, a[m]);
                    a[m] = fmaf(-dm_hi, xd_hi.y, a[m]);
                }
            }
        };
        int cb = sk;
        for (; cb + 3 * WarpsPerRow < nchunks; cb += 4 * WarpsPerRow) {
            uint32_t v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) load_v(cb + i * WarpsPerRow, v[i]);
            const uint32_t hdr_w = load_headers(cb, 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t q_lo, q_hi;
                float ds_lo, dm_lo, ds_hi, dm_hi;
                decode_block(hdr_w, 4 * i, v[i], q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi);
                accum_block(cb + i * WarpsPerRow, q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi, acc);
            }
        }
        for (; cb < nchunks; cb += WarpsPerRow) {
            uint32_t v, q_lo, q_hi;
            float ds_lo, dm_lo, ds_hi, dm_hi;
            load_v(cb, v);
            const uint32_t hdr_w = load_headers(cb, 1);
            decode_block(hdr_w, 0, v, q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi);
            accum_block(cb, q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi, acc);
        }
        return;
    }
    if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* const w_bytes = static_cast<const uint8_t*>(w.data);
        const int chunk64 = lane >> 3;
        const int g = lane & 7;
        const int sb_lo = 2 * chunk64;
        const int sb_hi = sb_lo + 1;
        const std::size_t row_block_base =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        auto block_ptr = [&](int cb) {
            const std::size_t gb = row_block_base + static_cast<std::size_t>(cb);
            return reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockQ5_K));
        };
        auto load_v = [&](int cb, uint32_t& vv) {
            vv = detail::ld_u32_stream<Evict>(block_ptr(cb) + 12 + lane, wpol);
        };
        auto load_qh = [&](int cb, uint32_t& qh) {
            qh = detail::ld_u32_stream<Evict>(block_ptr(cb) + 4 + g, wpol);
        };
        auto load_headers = [&](int cb, int count) -> uint32_t {
            if (lane < 4 * count) {
                const int bi = lane >> 2;
                return detail::ld_u32_stream<Evict>(block_ptr(cb + bi * WarpsPerRow) + (lane & 3),
                                                    wpol);
            }
            return 0u;
        };
        auto decode_block = [&](uint32_t hdr_w, int h_lane, uint32_t vv, uint32_t qh_w,
                                uint32_t& q_lo, uint32_t& q_hi, float& ds_lo, float& dm_lo,
                                float& ds_hi, float& dm_hi) {
            const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane);
            const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane + 1);
            const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane + 2);
            const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, hdr_w, h_lane + 3);
            const float d = quant_f16_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            const float dmin = quant_f16_to_f32(static_cast<uint16_t>(h0 >> 16));
            uint32_t sc_lo = 0, m_lo = 0, sc_hi = 0, m_hi = 0;
            detail::decode_k4_sc_m_u32(sb_lo, s0, s1, s2, sc_lo, m_lo);
            detail::decode_k4_sc_m_u32(sb_hi, s0, s1, s2, sc_hi, m_hi);
            ds_lo = d * static_cast<float>(sc_lo);
            dm_lo = dmin * static_cast<float>(m_lo);
            ds_hi = d * static_cast<float>(sc_hi);
            dm_hi = dmin * static_cast<float>(m_hi);
            const uint32_t hi_lo = ((chunk64 < 3) ? (qh_w << (4 - 2 * chunk64))
                                                  : (qh_w >> 2)) & 0x10101010u;
            const uint32_t hi_hi = ((chunk64 < 2) ? (qh_w << (3 - 2 * chunk64))
                                                  : (qh_w >> (2 * chunk64 - 3))) & 0x10101010u;
            q_lo = (vv & 0x0F0F0F0Fu) | hi_lo;
            q_hi = ((vv >> 4) & 0x0F0F0F0Fu) | hi_hi;
        };
        auto accum_block = [&](int cb, uint32_t q_lo, uint32_t q_hi, float ds_lo, float dm_lo,
                               float ds_hi, float dm_hi, float (&a)[M]) {
            const int blk_base = cb << 3;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t b_lo =
                    static_cast<std::size_t>(m) * nblocks + blk_base + sb_lo;
                const std::size_t b_hi =
                    static_cast<std::size_t>(m) * nblocks + blk_base + sb_hi;
                const int32_t dp_lo =
                    __dp4a(static_cast<int32_t>(q_lo), __ldg(q8_qs + b_lo * 8 + g), 0);
                const int32_t dp_hi =
                    __dp4a(static_cast<int32_t>(q_hi), __ldg(q8_qs + b_hi * 8 + g), 0);
                const float2 xd_lo = __ldg(q8_ds + b_lo);
                const float2 xd_hi = __ldg(q8_ds + b_hi);
                a[m] = fmaf(ds_lo * xd_lo.x, static_cast<float>(dp_lo), a[m]);
                a[m] = fmaf(ds_hi * xd_hi.x, static_cast<float>(dp_hi), a[m]);
                if (g == 0) {
                    a[m] = fmaf(-dm_lo, xd_lo.y, a[m]);
                    a[m] = fmaf(-dm_hi, xd_hi.y, a[m]);
                }
            }
        };
        int cb = sk;
        for (; cb + 3 * WarpsPerRow < nchunks; cb += 4 * WarpsPerRow) {
            uint32_t v[4], qh[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                load_v(cb + i * WarpsPerRow, v[i]);
                load_qh(cb + i * WarpsPerRow, qh[i]);
            }
            const uint32_t hdr_w = load_headers(cb, 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t q_lo, q_hi;
                float ds_lo, dm_lo, ds_hi, dm_hi;
                decode_block(hdr_w, 4 * i, v[i], qh[i], q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi);
                accum_block(cb + i * WarpsPerRow, q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi, acc);
            }
        }
        for (; cb < nchunks; cb += WarpsPerRow) {
            uint32_t v, qh, q_lo, q_hi;
            float ds_lo, dm_lo, ds_hi, dm_hi;
            load_v(cb, v);
            load_qh(cb, qh);
            const uint32_t hdr_w = load_headers(cb, 1);
            decode_block(hdr_w, 0, v, qh, q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi);
            accum_block(cb, q_lo, q_hi, ds_lo, dm_lo, ds_hi, dm_hi, acc);
        }
        return;
    }
    if constexpr (Fmt == weights::DenseFormat::iq3_s) {
        const auto* const w_bytes = static_cast<const uint8_t*>(w.data);
        const int chunk64 = lane >> 3;
        const int g = lane & 7;
        const int sb_lo = 2 * chunk64;
        const int sb_hi = sb_lo + 1;
        const std::size_t row_block_base =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        auto load_block = [&](int cb, Iq3sLaneRaw& raw) {
            const std::size_t gb = row_block_base + static_cast<std::size_t>(cb);
            const auto* ptr = w_bytes + gb * sizeof(BlockIQ3_S);
            load_iq3s_lane<Evict>(ptr, wpol, lane, raw);
        };
        auto accum_block = [&](int cb, uint32_t q_lo, uint32_t q_hi, float ds_lo, float ds_hi,
                               float (&a)[M]) {
            const int blk_base = cb << 3;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t b_lo =
                    static_cast<std::size_t>(m) * nblocks + blk_base + sb_lo;
                const std::size_t b_hi =
                    static_cast<std::size_t>(m) * nblocks + blk_base + sb_hi;
                const int32_t dp_lo =
                    __dp4a(static_cast<int32_t>(q_lo), __ldg(q8_qs + b_lo * 8 + g), 0);
                const int32_t dp_hi =
                    __dp4a(static_cast<int32_t>(q_hi), __ldg(q8_qs + b_hi * 8 + g), 0);
                a[m] = fmaf(ds_lo * __ldg(q8_ds + b_lo).x, static_cast<float>(dp_lo), a[m]);
                a[m] = fmaf(ds_hi * __ldg(q8_ds + b_hi).x, static_cast<float>(dp_hi), a[m]);
            }
        };
        int cb = sk;
        for (; cb + 3 * WarpsPerRow < nchunks; cb += 4 * WarpsPerRow) {
            Iq3sLaneRaw raw[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) load_block(cb + i * WarpsPerRow, raw[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t q_lo = 0, q_hi = 0;
                float ds_lo = 0.0f, ds_hi = 0.0f;
                decode_iq3s_lane(raw[i], lane, q_lo, q_hi, ds_lo, ds_hi);
                accum_block(cb + i * WarpsPerRow, q_lo, q_hi, ds_lo, ds_hi, acc);
            }
        }
        for (; cb < nchunks; cb += WarpsPerRow) {
            Iq3sLaneRaw raw{};
            load_block(cb, raw);
            uint32_t q_lo = 0, q_hi = 0;
            float ds_lo = 0.0f, ds_hi = 0.0f;
            decode_iq3s_lane(raw, lane, q_lo, q_hi, ds_lo, ds_hi);
            accum_block(cb, q_lo, q_hi, ds_lo, ds_hi, acc);
        }
        return;
    }
    if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* const w_bytes = static_cast<const uint8_t*>(w.data);
        const std::size_t row_block_base =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        auto load_block = [&](int cb, uint32_t& u0, uint32_t& u1, bool& odd) {
            load_q6k_raw_warp<Evict>(w_bytes, row_block_base + static_cast<std::size_t>(cb), wpol,
                                     lane, u0, u1, odd);
        };
        auto accum_block = [&](int cb, int32_t q_lo, int32_t q_hi, float ds_lo, float ds_hi,
                               int sb_lo, int sb_hi, int g, float (&a)[M]) {
            const int blk_base = cb << 3;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t b_lo = static_cast<std::size_t>(m) * nblocks + blk_base + sb_lo;
                const std::size_t b_hi = static_cast<std::size_t>(m) * nblocks + blk_base + sb_hi;
                const int32_t dp_lo = __dp4a(q_lo, __ldg(q8_qs + b_lo * 8 + g), 0);
                const int32_t dp_hi = __dp4a(q_hi, __ldg(q8_qs + b_hi * 8 + g), 0);
                a[m] = fmaf(ds_lo * __ldg(q8_ds + b_lo).x, static_cast<float>(dp_lo), a[m]);
                a[m] = fmaf(ds_hi * __ldg(q8_ds + b_hi).x, static_cast<float>(dp_hi), a[m]);
            }
        };
        int cb = sk;
        for (; cb + 3 * WarpsPerRow < nchunks; cb += 4 * WarpsPerRow) {
            uint32_t u0[4], u1[4];
            bool odd[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) load_block(cb + i * WarpsPerRow, u0[i], u1[i], odd[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t q_lo = 0, q_hi = 0;
                float ds_lo = 0.0f, ds_hi = 0.0f;
                int sb_lo = 0, sb_hi = 0, g = 0;
                decode_q6k_warp(u0[i], u1[i], odd[i], lane, q_lo, q_hi, ds_lo, ds_hi, sb_lo,
                                sb_hi, g);
                accum_block(cb + i * WarpsPerRow, q_lo, q_hi, ds_lo, ds_hi, sb_lo, sb_hi, g, acc);
            }
        }
        for (; cb < nchunks; cb += WarpsPerRow) {
            uint32_t u0 = 0u, u1 = 0u;
            bool odd = false;
            load_block(cb, u0, u1, odd);
            int32_t q_lo = 0, q_hi = 0;
            float ds_lo = 0.0f, ds_hi = 0.0f;
            int sb_lo = 0, sb_hi = 0, g = 0;
            decode_q6k_warp(u0, u1, odd, lane, q_lo, q_hi, ds_lo, ds_hi, sb_lo, sb_hi, g);
            accum_block(cb, q_lo, q_hi, ds_lo, ds_hi, sb_lo, sb_hi, g, acc);
        }
        return;
    }
    if constexpr (Fmt == weights::DenseFormat::q8_0) {
        if (w.scales != nullptr) {
            if (((nchunks & 1) == 0) && ((nchunks >> 1) >= WarpsPerRow) &&
                ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u)) {
                const int nchunks512 = nchunks >> 1;
#pragma unroll 1
                for (int cb = sk; cb < nchunks512; cb += WarpsPerRow) {
                    dot512_q8_0_split<M, Evict>(w, phys_row, cb, nchunks512, q8_qs, q8_ds, nblocks,
                                                wpol, lane, acc);
                }
                return;
            }
#pragma unroll 1
            for (int cb = sk; cb < nchunks; cb += WarpsPerRow) {
                dot256_q8_0<M, Evict, true>(w, phys_row, cb, nchunks, q8_qs, q8_ds, nblocks, wpol,
                                            lane, acc);
            }
            return;
        }
#pragma unroll 1
        for (int cb = sk; cb < nchunks; cb += WarpsPerRow) {
            dot256_q8_0<M, Evict, false>(w, phys_row, cb, nchunks, q8_qs, q8_ds, nblocks, wpol,
                                         lane, acc);
        }
    } else {
        for (int cb = sk; cb < nchunks; cb += WarpsPerRow) {
            dot256_dp4a<Fmt, M, Evict>(w, phys_row, cb, nchunks, q8_qs, q8_ds, nblocks, wpol, lane,
                                       acc);
        }
    }
}

__device__ __forceinline__ uint32_t vec_u32_a2(const uint8_t* p) {
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}

__device__ __forceinline__ float vec_half_at(const uint8_t* p) {
    return quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ int vec_negate_bytes(uint32_t g, uint32_t bits) {
    const uint32_t ones = ((bits & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((g ^ (ones * 0xFFu)) + ones);
}

__device__ __forceinline__ void vec_scale_min_k4(const uint8_t* s, int j, int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

template <weights::DenseFormat Fmt>
inline constexpr bool k_vec_dp4a_format = Fmt == weights::DenseFormat::iq4_xs ||
                                           Fmt == weights::DenseFormat::q2_k ||
                                           Fmt == weights::DenseFormat::q4_k ||
                                           Fmt == weights::DenseFormat::q5_k ||
                                           Fmt == weights::DenseFormat::q6_k ||
                                           Fmt == weights::DenseFormat::iq3_s ||
                                           Fmt == weights::DenseFormat::iq3_xxs ||
                                           Fmt == weights::DenseFormat::iq2_xs ||
                                           Fmt == weights::DenseFormat::iq2_s ||
                                           Fmt == weights::DenseFormat::iq2_xxs;

template <weights::DenseFormat Fmt>
inline constexpr std::size_t k_vec_block_bytes =
    (Fmt == weights::DenseFormat::iq4_xs)
        ? sizeof(BlockIQ4_XS)
        : ((Fmt == weights::DenseFormat::q2_k)
               ? sizeof(BlockQ2_K)
               : ((Fmt == weights::DenseFormat::q4_k)
               ? sizeof(BlockQ4_K)
               : ((Fmt == weights::DenseFormat::q5_k)
                      ? sizeof(BlockQ5_K)
                      : ((Fmt == weights::DenseFormat::q6_k)
                             ? sizeof(BlockQ6_K)
                             : ((Fmt == weights::DenseFormat::iq3_s)
                                    ? sizeof(BlockIQ3_S)
                                    : ((Fmt == weights::DenseFormat::iq3_xxs)
                                           ? 98u
                                           : ((Fmt == weights::DenseFormat::iq2_xs)
                                                  ? 74u
                                                  : ((Fmt == weights::DenseFormat::iq2_s)
                                                         ? 82u
                                                         : 66u))))))));

inline bool vec_weight_aligned(weights::DenseFormat fmt, const void* data) noexcept {
    const auto p = reinterpret_cast<std::uintptr_t>(data);
    if (fmt == weights::DenseFormat::q2_k) return (p & 3u) == 0u;
    if (fmt == weights::DenseFormat::q4_k || fmt == weights::DenseFormat::q5_k) {
        return (p & 15u) == 0u;
    }
    if (fmt == weights::DenseFormat::iq4_xs) return (p & 7u) == 0u;
    if (fmt == weights::DenseFormat::q6_k || fmt == weights::DenseFormat::iq3_s) {
        return (p & 1u) == 0u;
    }
    if (fmt == weights::DenseFormat::iq3_xxs || fmt == weights::DenseFormat::iq2_xs ||
        fmt == weights::DenseFormat::iq2_s || fmt == weights::DenseFormat::iq2_xxs) {
        return (p & 1u) == 0u;
    }
    return false;
}

// Decodes one 32-value slice (sub-block u of a 256-value super-block) into eight
// int8x4 words in value order plus its scale factors. Matches ggml's dequantize.
template <weights::DenseFormat Fmt>
__device__ __forceinline__ void vec_decode_slice(const uint8_t* b, int u, const uint32_t* grid,
                                                 int32_t (&w)[8], float& f0, float& f1,
                                                 const uint64_t* grid64 = nullptr) {
    if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const uint32_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
        const int ls =
            ((b[4 + (u >> 1)] >> (4 * (u & 1))) & 0x0F) | (((sh >> (2 * u)) & 3u) << 4);
        f0 = vec_half_at(b) * static_cast<float>(ls - 32);
        f1 = 0.0f;
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b + 8 + 16 * u));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b + 16 + 16 * u));
        const uint32_t q[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = iq4nl_decode4_nibbles(q[j] & 0x0F0F0F0Fu);
            w[j + 4] = iq4nl_decode4_nibbles((q[j] >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        int sc = 0, m = 0;
        vec_scale_min_k4(b + 4, u, sc, m);
        f0 = dm.x * static_cast<float>(sc);
        f1 = dm.y * static_cast<float>(m);
        const uint4* qs = reinterpret_cast<const uint4*>(b + 16 + 32 * (u >> 1));
        const uint4 a0 = __ldg(&qs[0]);
        const uint4 a1 = __ldg(&qs[1]);
        const uint32_t v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const int shift = 4 * (u & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = static_cast<int32_t>((v[i] >> shift) & 0x0F0F0F0Fu);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        int sc = 0, m = 0;
        vec_scale_min_k4(b + 4, u, sc, m);
        f0 = dm.x * static_cast<float>(sc);
        f1 = dm.y * static_cast<float>(m);
        const uint4* qh = reinterpret_cast<const uint4*>(b + 16);
        const uint4* ql = reinterpret_cast<const uint4*>(b + 48 + 32 * (u >> 1));
        const uint4 h0 = __ldg(&qh[0]), h1 = __ldg(&qh[1]);
        const uint4 l0 = __ldg(&ql[0]), l1 = __ldg(&ql[1]);
        const uint32_t hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const uint32_t lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const int shift = 4 * (u & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t qv = ((lv[i] >> shift) & 0x0F0F0F0Fu) |
                                (((hv[i] >> u) << 4) & 0x10101010u);
            w[i] = static_cast<int32_t>(qv);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const int h = u >> 2;
        const int q = u & 3;
        const float d = vec_half_at(b + 208);
        const auto* sc = reinterpret_cast<const int8_t*>(b + 192 + 8 * h);
        f0 = d * static_cast<float>(sc[2 * q]);
        f1 = d * static_cast<float>(sc[2 * q + 1]);
        const uint8_t* ql = b + 64 * h + 32 * (q & 1);
        const uint8_t* qh = b + 128 + 32 * h;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v =
                ((vec_u32_a2(ql + 4 * i) >> (4 * (q >> 1))) & 0x0F0F0F0Fu) |
                (((vec_u32_a2(qh + 4 * i) >> (2 * q)) << 4) & 0x30303030u);
            w[i] = static_cast<int32_t>(v ^ 0xE0E0E0E0u ^ ((v & 0x20202020u) * 6u));
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq3_s) {
        const uint32_t q0 = vec_u32_a2(b + 2 + 8 * u);
        const uint32_t q1 = vec_u32_a2(b + 6 + 8 * u);
        const uint32_t qh = b[66 + u];
        const uint32_t sg = vec_u32_a2(b + 74 + 4 * u);
        const int sc = (b[106 + (u >> 1)] >> (4 * (u & 1))) & 0x0F;
        f0 = vec_half_at(b) * static_cast<float>(1 + 2 * sc);
        f1 = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t idx =
                (((e < 4 ? q0 : q1) >> (8 * (e & 3))) & 0xFFu) | ((qh << (8 - e)) & 0x100u);
            w[e] = vec_negate_bytes(grid[idx], sg >> (4 * e));
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
        const float d0 = vec_half_at(b);
        const uint32_t aux = vec_u32_a2(b + 66 + 4 * u);
        f0 = d0 * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        f1 = 0.0f;
        const uint32_t* const g = grid ? grid : iq_ext::k_iq3xxs_grid;
        const uint32_t qlo = vec_u32_a2(b + 2 + 8 * u);
        const uint32_t qhi = vec_u32_a2(b + 6 + 8 * u);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t word = (l < 2) ? qlo : qhi;
            const int sh = (l & 1) ? 16 : 0;
            const uint8_t signs = iq_ext::k_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            w[2 * l] = vec_negate_bytes(g[(word >> sh) & 0xFFu], signs & 0x0Fu);
            w[2 * l + 1] = vec_negate_bytes(g[(word >> (sh + 8)) & 0xFFu], signs >> 4);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq2_xs) {
        const float d0 = vec_half_at(b);
        const uint32_t sc = b[66 + u];
        f0 = d0 * (0.5f + static_cast<float>(sc & 15u)) * 0.25f;
        f1 = d0 * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint64_t* const g = grid64 ? grid64 : iq_ext::k_iq2xs_grid;
        const uint32_t q01 = vec_u32_a2(b + 2 + 8 * u);
        const uint32_t q23 = vec_u32_a2(b + 6 + 8 * u);
        const uint32_t qw[4] = {q01 & 0xFFFFu, q01 >> 16, q23 & 0xFFFFu, q23 >> 16};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q2 = qw[l];
            const uint64_t grid = g[q2 & 511u];
            const uint8_t signs = iq_ext::k_ksigns_iq2xs[q2 >> 9];
            w[2 * l] = vec_negate_bytes(static_cast<uint32_t>(grid), signs & 0x0Fu);
            w[2 * l + 1] = vec_negate_bytes(static_cast<uint32_t>(grid >> 32), signs >> 4);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq2_s) {
        const float d0 = vec_half_at(b);
        const uint8_t* const qs = b + 2;
        const uint32_t qh = b[66 + u];
        const uint32_t sc = b[74 + u];
        f0 = d0 * (0.5f + static_cast<float>(sc & 15u)) * 0.25f;
        f1 = d0 * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint64_t* const g = grid64 ? grid64 : iq_ext::k_iq2s_grid;
        const uint32_t qb = vec_u32_a2(qs + 4 * u);
        const uint32_t sb = vec_u32_a2(qs + 32 + 4 * u);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qb >> (8 * l)) & 0xFFu) |
                                 ((qh << (8 - 2 * l)) & 0x300u);
            const uint32_t signs = (sb >> (8 * l)) & 0xFFu;
            const uint64_t grid = g[idx];
            w[2 * l] = vec_negate_bytes(static_cast<uint32_t>(grid), signs & 0x0Fu);
            w[2 * l + 1] = vec_negate_bytes(static_cast<uint32_t>(grid >> 32), signs >> 4);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq2_xxs) {
        const float d0 = vec_half_at(b);
        const uint32_t a0 = vec_u32_a2(b + 2 + 8 * u);
        const uint32_t a1 = vec_u32_a2(b + 6 + 8 * u);
        f0 = d0 * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        f1 = 0.0f;
        const uint64_t* const g = grid64 ? grid64 : iq_ext::k_iq2xxs_grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = g[(a0 >> (8 * l)) & 0xFFu];
            const uint8_t signs = iq_ext::k_ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
            w[2 * l] = vec_negate_bytes(static_cast<uint32_t>(grid), signs & 0x0Fu);
            w[2 * l + 1] = vec_negate_bytes(static_cast<uint32_t>(grid >> 32), signs >> 4);
        }
    }
}

__device__ __forceinline__ float vec_slice_dot_q2k(const uint8_t* b, int u, const int32_t (&a)[8],
                                                   float ad, int su0, int su1) {
    const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(b + 80));
    const float dmin = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(b + 82));
    const uint32_t sc0 = b[2 * u];
    const uint32_t sc1 = b[2 * u + 1];
    const float ds0 = d * static_cast<float>(sc0 & 0x0Fu);
    const float dm0 = dmin * static_cast<float>(sc0 >> 4);
    const float ds1 = d * static_cast<float>(sc1 & 0x0Fu);
    const float dm1 = dmin * static_cast<float>(sc1 >> 4);
    const uint32_t* qs = reinterpret_cast<const uint32_t*>(b + 16);
    const int half = u >> 2;
    const int shift = 2 * (u & 3);
    int32_t dp0 = 0;
    int32_t dp1 = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w0 = (qs[half * 8 + g] >> shift) & 0x03030303u;
        const uint32_t w1 = (qs[half * 8 + 4 + g] >> shift) & 0x03030303u;
        dp0 = __dp4a(static_cast<int32_t>(w0), a[g], dp0);
        dp1 = __dp4a(static_cast<int32_t>(w1), a[4 + g], dp1);
    }
    return ad * ((ds0 * static_cast<float>(dp0) - dm0 * static_cast<float>(su0)) +
                 (ds1 * static_cast<float>(dp1) - dm1 * static_cast<float>(su1)));
}

__device__ __forceinline__ int vec_q2k_sum16(const int32_t (&a)[8], int half) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) s = __dp4a(0x01010101, a[half * 4 + i], s);
    return s;
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ float vec_slice_dot(const int32_t (&w)[8], float f0, float f1,
                                               const int32_t (&a)[8], float ad, float asum) {
    if constexpr (Fmt == weights::DenseFormat::q4_k || Fmt == weights::DenseFormat::q5_k) {
        int32_t dp = __dp4a(w[0], a[0], 0);
        dp = __dp4a(w[1], a[1], dp);
        dp = __dp4a(w[2], a[2], dp);
        dp = __dp4a(w[3], a[3], dp);
        dp = __dp4a(w[4], a[4], dp);
        dp = __dp4a(w[5], a[5], dp);
        dp = __dp4a(w[6], a[6], dp);
        dp = __dp4a(w[7], a[7], dp);
        return fmaf(f0 * ad, static_cast<float>(dp), -f1 * asum);
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        int32_t dlo = __dp4a(w[0], a[0], 0);
        dlo = __dp4a(w[1], a[1], dlo);
        dlo = __dp4a(w[2], a[2], dlo);
        dlo = __dp4a(w[3], a[3], dlo);
        int32_t dhi = __dp4a(w[4], a[4], 0);
        dhi = __dp4a(w[5], a[5], dhi);
        dhi = __dp4a(w[6], a[6], dhi);
        dhi = __dp4a(w[7], a[7], dhi);
        return fmaf(f0 * ad, static_cast<float>(dlo), (f1 * ad) * static_cast<float>(dhi));
    } else if constexpr (Fmt == weights::DenseFormat::iq2_xs || Fmt == weights::DenseFormat::iq2_s) {
        int32_t dlo = __dp4a(w[0], a[0], 0);
        dlo = __dp4a(w[1], a[1], dlo);
        dlo = __dp4a(w[2], a[2], dlo);
        dlo = __dp4a(w[3], a[3], dlo);
        int32_t dhi = __dp4a(w[4], a[4], 0);
        dhi = __dp4a(w[5], a[5], dhi);
        dhi = __dp4a(w[6], a[6], dhi);
        dhi = __dp4a(w[7], a[7], dhi);
        return fmaf(f0 * ad, static_cast<float>(dlo), (f1 * ad) * static_cast<float>(dhi));
    } else {
        int32_t dp = __dp4a(w[0], a[0], 0);
        dp = __dp4a(w[1], a[1], dp);
        dp = __dp4a(w[2], a[2], dp);
        dp = __dp4a(w[3], a[3], dp);
        dp = __dp4a(w[4], a[4], dp);
        dp = __dp4a(w[5], a[5], dp);
        dp = __dp4a(w[6], a[6], dp);
        dp = __dp4a(w[7], a[7], dp);
        return (f0 * ad) * static_cast<float>(dp);
    }
}

__device__ __forceinline__ void vec_load_act32(const int32_t* q8_qs, const float2* q8_ds, int s,
                                               int32_t (&a)[8], float& ad, float& asum) {
    const int4* qp = reinterpret_cast<const int4*>(q8_qs + s * 8);
    const int4 a0 = qp[0];
    const int4 a1 = qp[1];
    a[0] = a0.x;
    a[1] = a0.y;
    a[2] = a0.z;
    a[3] = a0.w;
    a[4] = a1.x;
    a[5] = a1.y;
    a[6] = a1.z;
    a[7] = a1.w;
    const float2 ds = __ldg(q8_ds + s);
    ad = ds.x;
    asum = ds.y;
}

// Stride 132 (4 mod 32, 16B aligned) prevents SMEM bank conflicts on STS.128 and MMA loads.
template <int M>
union MmaQ8TileSmem {
    struct alignas(16) {
        uint32_t w[16][132];
        float d[16][17];
    } q;
    float red[4][M][17];
};

template <int M, l2::Evict Evict, bool CheckValid = false>
__device__ __forceinline__ void mma_q8_split_reduce(
    const weights::Dense& w, const int (&phys_rows)[4], int sk, int split_k, int nblocks,
    int nchunks512, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
    uint64_t wpol, int warp, int lane, MmaQ8TileSmem<M>& sm, bool sync_after_last) {
    const int rg = lane >> 2;
    const int t = lane & 3;
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w.scales);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = sk; c < nchunks512; c += split_k) {
        uint4 qw[4];
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (CheckValid) {
                if (phys_rows[k] < 0) {
                    qw[k] = make_uint4(0u, 0u, 0u, 0u);
                    dp[k] = 0u;
                    continue;
                }
            }
            const std::size_t gb =
                static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks512) +
                static_cast<std::size_t>(c);
            qw[k] = l2::ld_stream<Evict>(qs_u4 + gb * 32u + static_cast<std::size_t>(lane), wpol);
            dp[k] = (lane < 8) ? detail::ld_u32_stream<Evict>(
                                     ds_u32 + gb * 8u + static_cast<std::size_t>(lane), wpol)
                               : 0u;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r_local = warp * 4 + k;
            *reinterpret_cast<uint4*>(sm.q.w[r_local] + lane * 4) = qw[k];
            if (lane < 8) {
                sm.q.d[r_local][lane * 2] =
                    quant_f16_to_f32(static_cast<uint16_t>(dp[k] & 0xFFFFu));
                sm.q.d[r_local][lane * 2 + 1] =
                    quant_f16_to_f32(static_cast<uint16_t>(dp[k] >> 16));
            }
        }
        __syncthreads();

        const int blk_base = c << 4;
#pragma unroll
        for (int ws = 0; ws < 4; ++ws) {
            const int sb = warp * 4 + ws;
            const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                      sm.q.w[rg][sb * 8 + 4 + t], sm.q.w[rg + 8][sb * 8 + 4 + t]};
            const uint32_t b0 =
                (rg < M)
                    ? static_cast<uint32_t>(__ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                    : 0u;
            const uint32_t b1 =
                (rg < M) ? static_cast<uint32_t>(
                               __ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                         : 0u;
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, b0, b1);
            const float d_a = sm.q.d[rg][sb];
            const float d_b = sm.q.d[rg + 8][sb];
            const float xd0 =
                (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb).x : 0.0f;
            const float xd1 =
                (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb).x : 0.0f;
            acc[0] = fmaf(d_a * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(d_a * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(d_b * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(d_b * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
        if (sync_after_last || (c + split_k < nchunks512)) __syncthreads();
    }
    if (!sync_after_last) __syncthreads();

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        sm.red[warp][m0][rg] = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[warp][m1][rg] = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();
}

__device__ __forceinline__ void emit_q8_blk_warp32(uint16_t bf_bits, int32_t* q8_qs_out,
                                                   float2* q8_ds_out, std::size_t blk, int lane) {
    float qd = 0.0f;
    float qs = 0.0f;
    quantize_f32_warp32<true>(bf16_bits_to_f32(bf_bits), q8_qs_out + blk * 8, qd, &qs, lane);
    if (lane == 0) q8_ds_out[blk] = make_float2(qd, qs);
}

__device__ __forceinline__ uint16_t ld_cg_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

template <weights::DenseFormat Fmt, class Fn>
void dispatch_native_evict(bool use_l2, Fn&& fn) {
    if (use_l2) {
        fn(std::integral_constant<weights::DenseFormat, Fmt>{},
           std::integral_constant<l2::Evict, l2::Evict::first>{});
    } else {
        fn(std::integral_constant<weights::DenseFormat, Fmt>{},
           std::integral_constant<l2::Evict, l2::Evict::none>{});
    }
}

template <class Fn>
void dispatch_native_mma(weights::DenseFormat fmt, bool use_l2, Fn&& fn) {
    SEPPIA_CHECK(fmt != weights::DenseFormat::fp8,
                 "dense: DenseFormat::fp8 must route through fp8_a16");
    if (fmt == weights::DenseFormat::int8) {
        dispatch_native_evict<weights::DenseFormat::int8>(use_l2, std::forward<Fn>(fn));
    } else {
        dispatch_native_evict<weights::DenseFormat::bf16>(use_l2, std::forward<Fn>(fn));
    }
}

template <class Fn>
struct DispatchNativeM12 {
    int m;
    Fn& fn;
    template <class Fc, class Ec>
    void operator()(Fc fc, Ec ec) const {
        if (m == 1) fn(fc, std::integral_constant<int, 1>{}, ec);
        else fn(fc, std::integral_constant<int, 2>{}, ec);
    }
};

template <class Fn>
void dispatch_native_m12(weights::DenseFormat fmt, int m, bool use_l2, Fn&& fn) {
    dispatch_native_mma(fmt, use_l2, DispatchNativeM12<Fn>{m, fn});
}

Q8ScratchDev q8_scratch_for_current_device(cudaStream_t init_stream = nullptr);
void validate_weight(const weights::Dense& w, int expected_k, bool allow_row_map);

void launch_native_mma_silu(const weights::Dense& w, const void* x_bf16, int m,
                            uint16_t* out_bf16, float* tail_out, const SiluQ8Spec& spec,
                            int sms, bool use_pdl, bool use_l2, Stream stream);
void launch_native_mma_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up,
                              const void* x_bf16, int m, uint16_t* out_bf16, int sms,
                              bool use_pdl, bool use_l2, Stream stream);

void launch_dp4a_or_tile_proj(const weights::Dense& w, int m, const void* xin_bf16,
                              const int* segments, int nseg, float* out, int sms, bool use_pdl,
                              bool use_l2, Stream stream);
void launch_dp4a_or_tile_conv(const weights::Dense& w, int m, const void* x_bf16,
                              const float* conv_w, float* conv_state, float* out,
                              float* conv_hist, const uint64_t* tree_mask, int sms, bool use_pdl,
                              bool use_l2, Stream stream);
void launch_dp4a_or_tile_head(const weights::Dense& w, int m, const void* x_bf16, float* out,
                              int sms, bool use_pdl, bool use_l2, Stream stream);
void launch_dp4a_or_tile_gemv(const weights::Dense& w, int m, const void* x_bf16,
                              float* out_f32, uint16_t* out_bf16, int sms, bool use_pdl,
                              bool use_l2, Stream stream, DenseEpilogue epi = {});
void launch_dp4a_or_tile_gemv_add(const weights::Dense& w, int m, const void* x_bf16,
                                  const uint16_t* residual, uint16_t* out_bf16, int sms,
                                  bool use_pdl, bool use_l2, Stream stream);
void launch_dp4a_gemv_prepared(const weights::Dense& w, int m, const Q8ScratchDev& q8,
                               const void* x_bf16, uint16_t* out_bf16, int sms, bool use_pdl,
                               bool use_l2, Stream stream);
bool launch_dp4a_gemv_add_m1(const weights::Dense& w, const void* x_bf16, uint16_t* residual,
                             uint16_t* out_bf16, int sms, bool use_pdl, bool use_l2,
                             Stream stream);
bool launch_dp4a_gemv_add_m1_prepared(const weights::Dense& w, const Q8ScratchDev& q8,
                                      uint16_t* residual, uint16_t* out_bf16, int sms,
                                      bool use_pdl, bool use_l2, Stream stream);

void launch_native_gemv(const void* x_bf16, int m, int k, const weights::Dense& w,
                        float* out_f32, uint16_t* out_bf16, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream, DenseEpilogue epi = {});

void fp8_a16_proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments,
                  int nseg, float* out, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream);
void fp8_a16_proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
                       float* conv_state, float* out, float* conv_hist, const uint64_t* tree_mask,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

}  // namespace seppia::kernels::dense::detail

