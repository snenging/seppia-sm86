#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/iq_grids.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

using namespace iq_ext;

__device__ __forceinline__ uint16_t iq_ld16(const uint8_t* p) {
    // Every 16-bit field in the extended IQ/Q2_0 blocks is 2-byte aligned.
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t iq_ld32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__host__ __device__ constexpr int iq_qk(weights::DenseFormat fmt) {
    return (fmt == weights::DenseFormat::q2_0)
               ? 64
               : (fmt == weights::DenseFormat::pq2_0 || fmt == weights::DenseFormat::ptq1_0) ? 128
                                                                                              : 256;
}

__host__ __device__ constexpr int iq_block_bytes(weights::DenseFormat fmt) {
    switch (fmt) {
        case weights::DenseFormat::q2_0: return 18;
        case weights::DenseFormat::pq2_0: return 34;
        case weights::DenseFormat::ptq1_0: return 28;
        case weights::DenseFormat::iq1_s: return 50;
        case weights::DenseFormat::iq1_m: return 56;
        case weights::DenseFormat::iq2_xxs: return 66;
        case weights::DenseFormat::iq2_xs: return 74;
        case weights::DenseFormat::iq2_s: return 82;
        case weights::DenseFormat::iq3_xxs: return 98;
        default: return 0;
    }
}

__device__ __forceinline__ float iq_load_d(const uint8_t* p) {
    return __half2float(__ushort_as_half(iq_ld16(p)));
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void iq_decode8(const uint8_t* p, int sub, float (&out)[8]) {
    if constexpr (Fmt == weights::DenseFormat::iq2_xxs) {
        const int ib = sub >> 5;
        const int l = (sub & 31) >> 3;
        const uint32_t a0 = iq_ld32(p + 2 + 8 * ib);
        const uint32_t a1 = iq_ld32(p + 2 + 8 * ib + 4);
        const float d = iq_load_d(p) * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const uint64_t grid = k_iq2xxs_grid[(a0 >> (8 * l)) & 0xffu];
        const uint8_t signs = k_ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = static_cast<float>((grid >> (8 * j)) & 0xffu);
            out[j] = d * ((signs & k_kmask_iq2xs[j]) ? -v : v);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq2_xs) {
        const int ib = sub >> 5;
        const int l = (sub & 31) >> 3;
        const uint16_t q2 = iq_ld16(p + 2 + 2 * (4 * ib + l));
        const uint64_t grid = k_iq2xs_grid[q2 & 511u];
        const uint8_t signs = k_ksigns_iq2xs[q2 >> 9];
        const uint8_t sc = p[66 + ib];
        const uint8_t nib = (l < 2) ? static_cast<uint8_t>(sc & 15u) : static_cast<uint8_t>(sc >> 4);
        const float d = iq_load_d(p) * (0.5f + static_cast<float>(nib)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = static_cast<float>((grid >> (8 * j)) & 0xffu);
            out[j] = d * ((signs & k_kmask_iq2xs[j]) ? -v : v);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq2_s) {
        const int ib = sub >> 5;
        const int l = (sub & 31) >> 3;
        const uint8_t* qs = p + 2;
        const uint8_t* signs = qs + 32;
        const uint8_t qh = p[66 + ib];
        const uint32_t idx = static_cast<uint32_t>(qs[4 * ib + l]) |
                             ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
        const uint64_t grid = k_iq2s_grid[idx];
        const uint8_t sbyte = signs[4 * ib + l];
        const uint8_t sc = p[74 + ib];
        const uint8_t nib = (l < 2) ? static_cast<uint8_t>(sc & 15u) : static_cast<uint8_t>(sc >> 4);
        const float d = iq_load_d(p) * (0.5f + static_cast<float>(nib)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = static_cast<float>((grid >> (8 * j)) & 0xffu);
            out[j] = d * ((sbyte & k_kmask_iq2xs[j]) ? -v : v);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
        const int ib = sub >> 5;
        const int l = (sub & 31) >> 3;
        const uint8_t* qs = p + 2 + 8 * ib;
        const uint32_t aux = iq_ld32(p + 2 + 64 + 4 * ib);
        const float d = iq_load_d(p) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t g1 = k_iq3xxs_grid[qs[2 * l + 0]];
        const uint32_t g2 = k_iq3xxs_grid[qs[2 * l + 1]];
        const uint8_t signs = k_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
            const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
            out[j] = d * ((signs & k_kmask_iq2xs[j]) ? -v1 : v1);
            out[j + 4] = d * ((signs & k_kmask_iq2xs[j + 4]) ? -v2 : v2);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq1_s) {
        const int ib = sub >> 5;
        const int l = (sub & 31) >> 3;
        const uint16_t qh = iq_ld16(p + 34 + 2 * ib);
        const float d = iq_load_d(p) * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t idx = static_cast<uint32_t>(p[2 + 4 * ib + l]) |
                             ((static_cast<uint32_t>((qh >> (3 * l)) & 7u)) << 8);
        const uint64_t grid = k_iq1s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t g = static_cast<int8_t>((grid >> (8 * j)) & 0xffu);
            out[j] = d * (static_cast<float>(g) + delta);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q2_0 ||
                         Fmt == weights::DenseFormat::pq2_0) {
        const float d = iq_load_d(p);
        // sub is always a multiple of 8 weights; eight 2-bit values occupy one uint16.
        const uint16_t bits = iq_ld16(p + 2 + (sub >> 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = (bits >> (2 * j)) & 3;
            out[j] = static_cast<float>(q - 1) * d;
        }
    } else if constexpr (Fmt == weights::DenseFormat::ptq1_0) {
        // block: qs[24] (bytes 0..15 cover trits 0..4 of elems 0..79 at stride 16;
        // bytes 16..23 cover trits 0..4 of elems 80..119 at stride 8), qh[2] interleaved
        // elems 120..127, fp16 scale at byte 26. Each 8-weight chunk uses one trit slot.
        static constexpr uint8_t kPow3[6] = {1, 3, 9, 27, 81, 243};
        const float d = iq_load_d(p + 26);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = sub + j;
            uint8_t q;
            if (idx < 120) {
                if (idx < 80) {
                    q = static_cast<uint8_t>(p[idx & 15] * kPow3[idx >> 4]);
                } else {
                    const int k = idx - 80;
                    q = static_cast<uint8_t>(p[16 + (k & 7)] * kPow3[k >> 3]);
                }
            } else {
                const int k = idx - 120;
                q = static_cast<uint8_t>(p[24 + (k & 1)] * kPow3[k >> 1]);
            }
            const int xi = (static_cast<uint16_t>(q) * 3u) >> 8;
            out[j] = static_cast<float>(xi - 1) * d;
        }
    } else {  // iq1_m
        const int ib = sub >> 5;
        const int l = (sub & 31) >> 3;
        const uint16_t sc0 = iq_ld16(p + 48);
        const uint16_t sc1 = iq_ld16(p + 50);
        const uint16_t sc2 = iq_ld16(p + 52);
        const uint16_t sc3 = iq_ld16(p + 54);
        const uint16_t d_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) |
                                                       ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float d = __half2float(__ushort_as_half(d_bits));
        const int qhi = ib >> 1;
        const int shift = 6 * (ib & 1);
        const uint16_t sc = iq_ld16(p + 48 + 2 * qhi);
        const float dl1 = d * static_cast<float>(2 * ((sc >> (shift + 0)) & 7u) + 1);
        const float dl2 = d * static_cast<float>(2 * ((sc >> (shift + 3)) & 7u) + 1);
        const uint8_t qh0 = p[32 + 2 * ib];
        const uint8_t qh1 = p[32 + 2 * ib + 1];
        const uint8_t* qs = p + 4 * ib;
        uint32_t idx;
        float delta;
        if (l == 0) {
            idx = qs[0] | ((static_cast<uint32_t>(qh0) << 8) & 0x700u);
            delta = (qh0 & 0x08u) ? -0.125f : 0.125f;
        } else if (l == 1) {
            idx = qs[1] | ((static_cast<uint32_t>(qh0) << 4) & 0x700u);
            delta = (qh0 & 0x80u) ? -0.125f : 0.125f;
        } else if (l == 2) {
            idx = qs[2] | ((static_cast<uint32_t>(qh1) << 8) & 0x700u);
            delta = (qh1 & 0x08u) ? -0.125f : 0.125f;
        } else {
            idx = qs[3] | ((static_cast<uint32_t>(qh1) << 4) & 0x700u);
            delta = (qh1 & 0x80u) ? -0.125f : 0.125f;
        }
        const float dl = (l < 2) ? dl1 : dl2;
        const uint64_t grid = k_iq1s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t g = static_cast<int8_t>((grid >> (8 * j)) & 0xffu);
            out[j] = dl * (static_cast<float>(g) + delta);
        }
    }
}

__device__ __forceinline__ void iq_decode8_rt(weights::DenseFormat fmt, const uint8_t* p,
                                              int sub, float (&out)[8]) {
    switch (fmt) {
        case weights::DenseFormat::iq2_xxs:
            iq_decode8<weights::DenseFormat::iq2_xxs>(p, sub, out);
            break;
        case weights::DenseFormat::iq2_xs:
            iq_decode8<weights::DenseFormat::iq2_xs>(p, sub, out);
            break;
        case weights::DenseFormat::iq2_s:
            iq_decode8<weights::DenseFormat::iq2_s>(p, sub, out);
            break;
        case weights::DenseFormat::iq3_xxs:
            iq_decode8<weights::DenseFormat::iq3_xxs>(p, sub, out);
            break;
        case weights::DenseFormat::iq1_s:
            iq_decode8<weights::DenseFormat::iq1_s>(p, sub, out);
            break;
        case weights::DenseFormat::q2_0:
            iq_decode8<weights::DenseFormat::q2_0>(p, sub, out);
            break;
        case weights::DenseFormat::pq2_0:
            iq_decode8<weights::DenseFormat::pq2_0>(p, sub, out);
            break;
        case weights::DenseFormat::ptq1_0:
            iq_decode8<weights::DenseFormat::ptq1_0>(p, sub, out);
            break;
        default:
            iq_decode8<weights::DenseFormat::iq1_m>(p, sub, out);
            break;
    }
}

// Return the dot product of eight decoded weights with eight bf16-as-float inputs.
template <weights::DenseFormat Fmt>
__device__ __forceinline__ float iq_dot8(const uint8_t* p, int sub, const float (&xf)[8]) {
    if constexpr (Fmt == weights::DenseFormat::q2_0 ||
                  Fmt == weights::DenseFormat::pq2_0) {
        const float d = iq_load_d(p);
        const uint16_t bits = iq_ld16(p + 2 + (sub >> 2));
        float s0 = 0.0f;
        float s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const int q0 = (bits >> (2 * j)) & 3;
            const int q1 = (bits >> (2 * j + 2)) & 3;
            s0 = fmaf(static_cast<float>(q0 - 1), xf[j], s0);
            s1 = fmaf(static_cast<float>(q1 - 1), xf[j + 1], s1);
        }
        return d * (s0 + s1);
    } else {
        float wv[8];
        iq_decode8<Fmt>(p, sub, wv);
        float s0 = 0.0f;
        float s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            s0 = fmaf(wv[j], xf[j], s0);
            s1 = fmaf(wv[j + 1], xf[j + 1], s1);
        }
        return s0 + s1;
    }
}

__device__ __forceinline__ void iq_ext_store_bf16(uint16_t* dst, std::size_t off, float v,
                                                  DenseEpilogue epi) {
    if (epi.kind == DenseEpilogueKind::add_residual) {
        dst[off] = f32_to_bf16_bits(bf16_bits_to_f32(dst[off]) + v);
    } else if (epi.kind == DenseEpilogueKind::squared_relu_tanh) {
        dst[off] = f32_to_bf16_bits(squared_relu_tanh_act(v, epi.act_clamp));
    } else {
        dst[off] = f32_to_bf16_bits(v);
    }
}

__device__ __forceinline__ void store_m1(const weights::Dense& w, int row, float v,
                                         float* __restrict__ out_f32,
                                         uint16_t* __restrict__ out_bf16,
                                         DenseEpilogue epi = {}) {
    if (out_bf16 != nullptr) {
        iq_ext_store_bf16(out_bf16, static_cast<std::size_t>(row), v, epi);
    } else {
        out_f32[row] = round_bf16(v);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ const uint8_t* iq_row_ptr(const weights::Dense& w, int row) {
    constexpr int k_qk = iq_qk(Fmt);
    constexpr int k_bb = iq_block_bytes(Fmt);
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    return static_cast<const uint8_t*>(w.data) +
           static_cast<std::size_t>(phys) * (w.cols / k_qk) * k_bb;
}

// PTQ1_0 fast decode: QK=128, 28-byte block [qs0..23][qh0..1][fp16 d].
// Each 8-weight chunk is either 8 bytes sharing one base-3 trit slot or, at sub=120,
// the interleaved qh bytes. SWAR decodes four bytes into four signed int8 weights at once.
__device__ __forceinline__ uint32_t ptq1_pow3(int n) {
    return n == 0 ? 1u : n == 1 ? 3u : n == 2 ? 9u : n == 3 ? 27u : 81u;
}

__device__ __forceinline__ uint32_t ptq1_decode4_s8(uint32_t b4, uint32_t p3) {
    const uint32_t a = __byte_perm(b4, 0u, 0x4140u);  // [b0,0,b1,0]
    const uint32_t b = __byte_perm(b4, 0u, 0x4342u);  // [b2,0,b3,0]
    const uint32_t ra = ((((a * p3) & 0x00FF00FFu) * 3u) >> 8);
    const uint32_t rb = ((((b * p3) & 0x00FF00FFu) * 3u) >> 8);
    const uint32_t dg = __byte_perm(ra, rb, 0x6420u);  // digits 0..2 in bytes 0..3
    return (dg + 0x7F7F7F7Fu) ^ 0x80808080u;           // 0->-1, 1->0, 2->1
}

__device__ __forceinline__ void ptq1_decode_qh_s8(uint8_t qh0, uint8_t qh1, uint32_t& wlo,
                                                  uint32_t& whi) {
    // qh0/qh1 hold two 4-trit base-3 fractional streams packed in two 16-bit lanes.
    // Repeated *3 takes the next trit in bits 8..9 of each lane; zero the low byte so
    // the two lanes never carry into each other.
    uint32_t v = static_cast<uint32_t>(qh0) | (static_cast<uint32_t>(qh1) << 16);
    uint32_t p = v * 3u;
    const uint32_t d0 = (p >> 8) & 0x00030003u;
    v = p & 0x00FF00FFu;
    p = v * 3u;
    const uint32_t d1 = (p >> 8) & 0x00030003u;
    v = p & 0x00FF00FFu;
    p = v * 3u;
    const uint32_t d2 = (p >> 8) & 0x00030003u;
    v = p & 0x00FF00FFu;
    p = v * 3u;
    const uint32_t d3 = (p >> 8) & 0x00030003u;
    const uint32_t lo = __byte_perm(d0, d1, 0x6420u);
    const uint32_t hi = __byte_perm(d2, d3, 0x6420u);
    wlo = (lo + 0x7F7F7F7Fu) ^ 0x80808080u;
    whi = (hi + 0x7F7F7F7Fu) ^ 0x80808080u;
}

__device__ __forceinline__ void ptq1_decode8_s8(const uint8_t* bp, int sub, uint32_t& wlo,
                                                uint32_t& whi) {
    if (sub < 120) {
        const uint8_t* q;
        int n;
        if (sub < 80) {
            n = sub >> 4;
            q = bp + (sub & 15);
        } else {
            n = (sub - 80) >> 3;
            q = bp + 16;
        }
        const uint32_t p3 = ptq1_pow3(n);
        wlo = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(q)), p3);
        whi = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(q + 4)), p3);
        return;
    }
    ptq1_decode_qh_s8(bp[24], bp[25], wlo, whi);
}

__device__ __forceinline__ float ptq1_load_d(const uint8_t* bp) { return iq_load_d(bp + 26); }

__global__ void __launch_bounds__(256)
gemv_ptq1_0_dp4a_swiglu_m1_kernel(weights::Dense wg, weights::Dense wu,
                                  const int32_t* __restrict__ q8_qs,
                                  const float2* __restrict__ q8_ds,
                                  uint16_t* __restrict__ out_bf16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= wg.rows) return;
    const int pg = (wg.row_map != nullptr) ? __ldg(wg.row_map + row) : row;
    const int pu = (wu.row_map != nullptr) ? __ldg(wu.row_map + row) : row;
    const int blocks = wg.cols >> 7;
    const uint8_t* gbase = static_cast<const uint8_t*>(wg.data) +
                           static_cast<std::size_t>(pg) * blocks * 28;
    const uint8_t* ubase = static_cast<const uint8_t*>(wu.data) +
                           static_cast<std::size_t>(pu) * blocks * 28;
    const int2* xbase = reinterpret_cast<const int2*>(q8_qs);
    const int chunks = wg.cols >> 8;
    float accg = 0.0f;
    float accu = 0.0f;
    // Lanes 0..29 cover the 15 qs chunks of each 128-weight block in a 256-col pair;
    // lanes 30/31 idle here and all 32 lanes handle the qh tail chunks in the epilogue.
    if (lane < 30) {
        const int pair_blk = (lane >= 15) ? 1 : 0;
        const int sub_idx = (lane >= 15) ? (lane - 15) : lane;
        const int sub = sub_idx << 3;
        const int n = (sub < 80) ? (sub >> 4) : ((sub - 80) >> 3);
        const int qoff = (sub < 80) ? (sub & 15) : 16;
        const uint32_t p3 = ptq1_pow3(n);
        const int blk_off = pair_blk * 28;
        const uint8_t* gp = gbase + blk_off + qoff;
        const uint8_t* up = ubase + blk_off + qoff;
        const uint8_t* gd = gbase + blk_off + 26;
        const uint8_t* ud = ubase + blk_off + 26;
        const int wc = (pair_blk << 4) + sub_idx;
        const int2* xp = xbase + wc;
        const float2* dsp = q8_ds + (wc >> 2);
#pragma unroll 4
        for (int cb = 0; cb < chunks; ++cb) {
            const uint32_t glo = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(gp)), p3);
            const uint32_t ghi = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(gp + 4)), p3);
            const uint32_t ulo = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(up)), p3);
            const uint32_t uhi = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(up + 4)), p3);
            const float dg = iq_load_d(gd);
            const float du = iq_load_d(ud);
            const int2 xq = __ldg(xp);
            const float xd = __ldg(dsp).x;
            const int dpg = __dp4a(static_cast<int>(ghi), xq.y,
                                   __dp4a(static_cast<int>(glo), xq.x, 0));
            const int dpu = __dp4a(static_cast<int>(uhi), xq.y,
                                   __dp4a(static_cast<int>(ulo), xq.x, 0));
            accg = fmaf(dg * xd, static_cast<float>(dpg), accg);
            accu = fmaf(du * xd, static_cast<float>(dpu), accu);
            gp += 56;
            up += 56;
            gd += 56;
            ud += 56;
            xp += 32;
            dsp += 8;
        }
    }
    const uint8_t* gb = gbase + static_cast<std::size_t>(lane) * 28;
    const uint8_t* ub = ubase + static_cast<std::size_t>(lane) * 28;
    const int2* qh_xp = xbase + (lane << 4) + 15;
    const float2* qh_dsp = q8_ds + (((lane << 4) + 15) >> 2);
    for (int bi = lane; bi < blocks; bi += 32) {
        uint32_t glo, ghi, ulo, uhi;
        ptq1_decode_qh_s8(gb[24], gb[25], glo, ghi);
        ptq1_decode_qh_s8(ub[24], ub[25], ulo, uhi);
        const float dg = ptq1_load_d(gb);
        const float du = ptq1_load_d(ub);
        const int2 xq = __ldg(qh_xp);
        const float xd = __ldg(qh_dsp).x;
        const int dpg = __dp4a(static_cast<int>(ghi), xq.y,
                               __dp4a(static_cast<int>(glo), xq.x, 0));
        const int dpu = __dp4a(static_cast<int>(uhi), xq.y,
                               __dp4a(static_cast<int>(ulo), xq.x, 0));
        accg = fmaf(dg * xd, static_cast<float>(dpg), accg);
        accu = fmaf(du * xd, static_cast<float>(dpu), accu);
        gb += 896;
        ub += 896;
        qh_xp += 512;
        qh_dsp += 128;
    }
    const float g = round_bf16(warp_sum(accg));
    const float u = round_bf16(warp_sum(accu));
    if (lane == 0) out_bf16[row] = f32_to_bf16_bits(silu_f32(g) * u);
}

__global__ void __launch_bounds__(256)
gemv_ptq1_0_dp4a_multi_kernel(weights::Dense w0, uint16_t* __restrict__ o0, int rows0,
                              weights::Dense w1, uint16_t* __restrict__ o1, int rows1,
                              weights::Dense w2, uint16_t* __restrict__ o2, int total_rows,
                              const int32_t* __restrict__ q8_qs,
                              const float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 8 + warp;
    if (g >= total_rows) return;
    weights::Dense w;
    uint16_t* out;
    int row;
    if (g < rows0) {
        w = w0;
        out = o0;
        row = g;
    } else if (g < rows0 + rows1) {
        w = w1;
        out = o1;
        row = g - rows0;
    } else {
        w = w2;
        out = o2;
        row = g - rows0 - rows1;
    }
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int blocks = w.cols >> 7;
    const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                          static_cast<std::size_t>(phys) * blocks * 28;
    const int2* xbase = reinterpret_cast<const int2*>(q8_qs);
    const int chunks = w.cols >> 8;
    float acc = 0.0f;
    if (lane < 30) {
        const int pair_blk = (lane >= 15) ? 1 : 0;
        const int sub_idx = (lane >= 15) ? (lane - 15) : lane;
        const int sub = sub_idx << 3;
        const int n = (sub < 80) ? (sub >> 4) : ((sub - 80) >> 3);
        const int qoff = (sub < 80) ? (sub & 15) : 16;
        const uint32_t p3 = ptq1_pow3(n);
        const int blk_off = pair_blk * 28;
        const uint8_t* bp = rowp + blk_off + qoff;
        const uint8_t* dp = rowp + blk_off + 26;
        const int wc = (pair_blk << 4) + sub_idx;
        const int2* xp = xbase + wc;
        const float2* dsp = q8_ds + (wc >> 2);
#pragma unroll 4
        for (int cb = 0; cb < chunks; ++cb) {
            const uint32_t wlo = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(bp)), p3);
            const uint32_t whi = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(bp + 4)), p3);
            const float d = iq_load_d(dp);
            const int2 xq = __ldg(xp);
            const float xd = __ldg(dsp).x;
            const int dq = __dp4a(static_cast<int>(whi), xq.y,
                                  __dp4a(static_cast<int>(wlo), xq.x, 0));
            acc = fmaf(d * xd, static_cast<float>(dq), acc);
            bp += 56;
            dp += 56;
            xp += 32;
            dsp += 8;
        }
    }
    const uint8_t* qh_bp = rowp + static_cast<std::size_t>(lane) * 28;
    const int2* qh_xp = xbase + (lane << 4) + 15;
    const float2* qh_dsp = q8_ds + (((lane << 4) + 15) >> 2);
    for (int bi = lane; bi < blocks; bi += 32) {
        uint32_t wlo, whi;
        ptq1_decode_qh_s8(qh_bp[24], qh_bp[25], wlo, whi);
        const float d = ptq1_load_d(qh_bp);
        const int2 xq = __ldg(qh_xp);
        const float xd = __ldg(qh_dsp).x;
        const int dq = __dp4a(static_cast<int>(whi), xq.y,
                              __dp4a(static_cast<int>(wlo), xq.x, 0));
        acc = fmaf(d * xd, static_cast<float>(dq), acc);
        qh_bp += 896;
        qh_xp += 512;
        qh_dsp += 128;
    }
    const float v = warp_sum(acc);
    if (lane == 0) out[row] = f32_to_bf16_bits(v);
}

// Decode fast path: each warp computes R output rows while loading the input vector once.
template <weights::DenseFormat Fmt, int R>
__global__ void __launch_bounds__(256)
gemv_iq_ext_m1_rowsN_kernel(weights::Dense w, const __nv_bfloat16* __restrict__ x,
                            float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16,
                            DenseEpilogue epi) {
    constexpr int k_qk = iq_qk(Fmt);
    constexpr int k_bb = iq_block_bytes(Fmt);
    constexpr int k_cpb = k_qk >> 3;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * R;
    if (row0 >= w.rows) return;
    const uint8_t* ptr[R];
    bool valid[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        valid[r] = row < w.rows;
        ptr[r] = valid[r] ? iq_row_ptr<Fmt>(w, row) : nullptr;
        acc[r] = 0.0f;
    }
    const int chunks = w.cols >> 3;
    for (int c = lane; c < chunks; c += 32) {
        const int block = c / k_cpb;
        const int sub = (c - block * k_cpb) << 3;
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + c * 8));
        float xf[8];
        unpack_bf16x8(xv, xf);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (valid[r]) acc[r] += iq_dot8<Fmt>(ptr[r] + block * k_bb, sub, xf);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        const float v = warp_sum(acc[r]);
        if (lane == 0) store_m1(w, row0 + r, v, out_f32, out_bf16, epi);
    }
}

__device__ __forceinline__ uint32_t q20_expand4_s8(uint32_t b) {
    const uint32_t v = (b & 3u) | ((b & 0x0Cu) << 6) | ((b & 0x30u) << 12) |
                       ((b & 0xC0u) << 18);
    return __vsub4(v, 0x01010101u);
}

// Q2_0 decode/dot on the Q8_1 activation path: each lane covers 8 contiguous weights
// inside one 32-weight q8 block, so eight bf16->f32 conversions + FMAs collapse into
// two dp4a instructions.
__device__ __forceinline__ uint16_t q20_ld16_stream(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short v;
    asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<uint16_t>(v);
#else
    return iq_ld16(p);
#endif
}

__device__ __forceinline__ float q20_ld_d_stream(const uint8_t* p) {
    return __half2float(__ushort_as_half(q20_ld16_stream(p)));
}
template <weights::DenseFormat Fmt>
constexpr int q20_subblocks = (Fmt == weights::DenseFormat::pq2_0) ? 4 : 2;
template <weights::DenseFormat Fmt>
constexpr int q20_block_bytes = (Fmt == weights::DenseFormat::pq2_0) ? 34 : 18;
template <weights::DenseFormat Fmt>
constexpr int q20_chunk_bytes = (8 / q20_subblocks<Fmt>) * q20_block_bytes<Fmt>;

// PTQ1_0 DP4A decode path for M tokens (M=1 also used by prepared single-token calls).
template <int M, bool Head>
__global__ void __launch_bounds__(256)
gemv_ptq1_0_dp4a_multi_m_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds, float* __restrict__ out_f32,
                                uint16_t* __restrict__ out_bf16, DenseEpilogue epi) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= w.rows) return;
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int blocks = w.cols >> 7;
    const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                          static_cast<std::size_t>(phys) * blocks * 28;
    const int sb = lane >> 2;
    const int q = lane & 3;
    const int blk_in_chunk = sb >> 2;
    const int sub = ((sb & 3) << 5) + (q << 3);
    const uint8_t* bp = rowp + blk_in_chunk * 28;
    const int nblocks = w.cols >> 5;
    const int chunks = w.cols >> 8;
    float acc[M];
#pragma unroll
    for (int mi = 0; mi < M; ++mi) acc[mi] = 0.0f;
    for (int cb = 0; cb < chunks; ++cb) {
        uint32_t wlo, whi;
        ptq1_decode8_s8(bp, sub, wlo, whi);
        const float d = ptq1_load_d(bp);
        const int qblk = (cb << 3) + sb;
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            const int blk = mi * nblocks + qblk;
            const int2 xq = __ldg(reinterpret_cast<const int2*>(q8_qs + blk * 8) + q);
            const float xd = __ldg(q8_ds + blk).x;
            const int dq = __dp4a(static_cast<int>(whi), xq.y,
                                  __dp4a(static_cast<int>(wlo), xq.x, 0));
            acc[mi] = fmaf(d * xd, static_cast<float>(dq), acc[mi]);
        }
        bp += 56;
    }
#pragma unroll
    for (int mi = 0; mi < M; ++mi) {
        const float v = warp_sum(acc[mi]);
        if (lane == 0) {
            const std::size_t dst = static_cast<std::size_t>(mi) * w.rows + row;
            if constexpr (Head) {
                __stcs(out_f32 + dst, tanhf(round_bf16(v) / 30.0f) * 30.0f);
            } else if (out_bf16 != nullptr) {
                iq_ext_store_bf16(out_bf16, dst, v, epi);
            } else {
                out_f32[dst] = round_bf16(v);
            }
        }
    }
}

template <bool Head, bool AddResidual = false>
__global__ void __launch_bounds__(256)
gemv_ptq1_0_dp4a_m1_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, float* __restrict__ out_f32,
                           uint16_t* __restrict__ out_bf16,
                           const uint16_t* __restrict__ residual) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= w.rows) return;
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int blocks = w.cols >> 7;
    const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                          static_cast<std::size_t>(phys) * blocks * 28;
    const int2* xbase = reinterpret_cast<const int2*>(q8_qs);
    const int chunks = w.cols >> 8;
    float acc = 0.0f;
    if (lane < 30) {
        const int pair_blk = (lane >= 15) ? 1 : 0;
        const int sub_idx = (lane >= 15) ? (lane - 15) : lane;
        const int sub = sub_idx << 3;
        const int n = (sub < 80) ? (sub >> 4) : ((sub - 80) >> 3);
        const int qoff = (sub < 80) ? (sub & 15) : 16;
        const uint32_t p3 = ptq1_pow3(n);
        const int blk_off = pair_blk * 28;
        const uint8_t* bp = rowp + blk_off + qoff;
        const uint8_t* dp = rowp + blk_off + 26;
        const int wc = (pair_blk << 4) + sub_idx;
        const int2* xp = xbase + wc;
        const float2* dsp = q8_ds + (wc >> 2);
#pragma unroll 4
        for (int cb = 0; cb < chunks; ++cb) {
            const uint32_t wlo = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(bp)), p3);
            const uint32_t whi = ptq1_decode4_s8(__ldg(reinterpret_cast<const uint32_t*>(bp + 4)), p3);
            const float d = iq_load_d(dp);
            const int2 xq = __ldg(xp);
            const float xd = __ldg(dsp).x;
            const int dq = __dp4a(static_cast<int>(whi), xq.y,
                                  __dp4a(static_cast<int>(wlo), xq.x, 0));
            acc = fmaf(d * xd, static_cast<float>(dq), acc);
            bp += 56;
            dp += 56;
            xp += 32;
            dsp += 8;
        }
    }
    const uint8_t* qh_bp = rowp + static_cast<std::size_t>(lane) * 28;
    const int2* qh_xp = xbase + (lane << 4) + 15;
    const float2* qh_dsp = q8_ds + (((lane << 4) + 15) >> 2);
    for (int bi = lane; bi < blocks; bi += 32) {
        uint32_t wlo, whi;
        ptq1_decode_qh_s8(qh_bp[24], qh_bp[25], wlo, whi);
        const float d = ptq1_load_d(qh_bp);
        const int2 xq = __ldg(qh_xp);
        const float xd = __ldg(qh_dsp).x;
        const int dq = __dp4a(static_cast<int>(whi), xq.y,
                              __dp4a(static_cast<int>(wlo), xq.x, 0));
        acc = fmaf(d * xd, static_cast<float>(dq), acc);
        qh_bp += 896;
        qh_xp += 512;
        qh_dsp += 128;
    }
    const float v = warp_sum(acc);
    if (lane == 0) {
        if constexpr (AddResidual) {
            const float rv = __bfloat162float(__ushort_as_bfloat16(residual[row]));
            out_bf16[row] = f32_to_bf16_bits(rv + round_bf16(v));
        } else if constexpr (Head) {
            __stcs(out_f32 + row, tanhf(round_bf16(v) / 30.0f) * 30.0f);
        } else if (out_bf16 != nullptr) {
            out_bf16[row] = f32_to_bf16_bits(v);
        } else {
            out_f32[row] = round_bf16(v);
        }
    }
}

template <weights::DenseFormat Fmt, int R, bool Head, bool AddResidual = false>
__global__ void __launch_bounds__(256)
gemv_q2_0_dp4a_m1_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, float* __restrict__ out_f32,
                         uint16_t* __restrict__ out_bf16,
                         const uint16_t* __restrict__ residual) {
    constexpr int k_sub = q20_subblocks<Fmt>;
    constexpr int k_bb = q20_block_bytes<Fmt>;
    constexpr int k_chunk = q20_chunk_bytes<Fmt>;
    constexpr int k_qk = 32 * k_sub;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * R;
    if (row0 >= w.rows) return;
    const int sb = lane >> 2;
    const int q = lane & 3;
    const uint8_t* wp[R];
    const uint8_t* dp[R];
    float acc[R];
    bool valid[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        valid[r] = row < w.rows;
        const int rr = valid[r] ? row : (w.rows - 1);
        const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + rr) : rr;
        const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                              static_cast<std::size_t>(phys) * (w.cols / k_qk) * k_bb;
        wp[r] = rowp + (sb / k_sub) * k_bb + 2 + (sb % k_sub) * 8 + (q << 1);
        dp[r] = rowp + (sb / k_sub) * k_bb;
        acc[r] = 0.0f;
    }
    const int2* xp = reinterpret_cast<const int2*>(q8_qs + sb * 8) + q;
    const float2* dsp = q8_ds + sb;
    const int chunks = w.cols >> 8;
    for (int cb = 0; cb < chunks; ++cb) {
        const int2 xq = __ldg(xp);
        const float xd = __ldg(dsp).x;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t bits = iq_ld16(wp[r]);
            const float d = iq_load_d(dp[r]);
            const uint32_t qlo = q20_expand4_s8(bits & 0xFFu);
            const uint32_t qhi = q20_expand4_s8(bits >> 8);
            const int dpv = __dp4a(static_cast<int>(qhi), xq.y,
                                   __dp4a(static_cast<int>(qlo), xq.x, 0));
            acc[r] = fmaf(d * xd, static_cast<float>(dpv), acc[r]);
            wp[r] += k_chunk;
            dp[r] += k_chunk;
        }
        xp += 32;
        dsp += 8;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        const float v = warp_sum(acc[r]);
        if (lane == 0) {
            if constexpr (Head) {
                __stcs(out_f32 + (row0 + r), tanhf(round_bf16(v) / 30.0f) * 30.0f);
            } else if constexpr (AddResidual) {
                const float rv =
                    __bfloat162float(__ushort_as_bfloat16(residual[row0 + r]));
                out_bf16[row0 + r] = f32_to_bf16_bits(rv + round_bf16(v));
            } else {
                store_m1(w, row0 + r, v, out_f32, out_bf16);
            }
        }
    }
}

// Q2_0/PQ2_0 decode fast path for gate/up: one warp streams both rows with a shared
// Q8_1 activation and writes silu(gate) * up directly to bf16.
template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256)
gemv_q2_0_swiglu_m1_kernel(weights::Dense wg, weights::Dense wu,
                           const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, uint16_t* __restrict__ out_bf16) {
    constexpr int k_sub = q20_subblocks<Fmt>;
    constexpr int k_bb = q20_block_bytes<Fmt>;
    constexpr int k_chunk = q20_chunk_bytes<Fmt>;
    constexpr int k_qk = 32 * k_sub;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= wg.rows) return;
    const int sb = lane >> 2;
    const int q = lane & 3;
    const int pg = (wg.row_map != nullptr) ? __ldg(wg.row_map + row) : row;
    const int pu = (wu.row_map != nullptr) ? __ldg(wu.row_map + row) : row;
    const uint8_t* gbase = static_cast<const uint8_t*>(wg.data) +
                           static_cast<std::size_t>(pg) * (wg.cols / k_qk) * k_bb;
    const uint8_t* ubase = static_cast<const uint8_t*>(wu.data) +
                           static_cast<std::size_t>(pu) * (wu.cols / k_qk) * k_bb;
    const uint8_t* wp =
        gbase + (sb / k_sub) * k_bb + 2 + (sb % k_sub) * 8 + (q << 1);
    const uint8_t* up =
        ubase + (sb / k_sub) * k_bb + 2 + (sb % k_sub) * 8 + (q << 1);
    const uint8_t* dp = gbase + (sb / k_sub) * k_bb;
    const uint8_t* dup = ubase + (sb / k_sub) * k_bb;
    const int2* xp = reinterpret_cast<const int2*>(q8_qs + sb * 8) + q;
    const float2* dsp = q8_ds + sb;
    float accg = 0.0f;
    float accu = 0.0f;
    const int chunks = wg.cols >> 8;
    for (int cb = 0; cb < chunks; ++cb) {
        const int2 xq = __ldg(xp);
        const float xd = __ldg(dsp).x;
        const uint16_t bg = iq_ld16(wp);
        const uint16_t bu = iq_ld16(up);
        const float dg = iq_load_d(dp);
        const float du = iq_load_d(dup);
        const int dpg = __dp4a(static_cast<int>(q20_expand4_s8(bg >> 8)), xq.y,
                               __dp4a(static_cast<int>(q20_expand4_s8(bg & 0xFFu)), xq.x, 0));
        const int dpu = __dp4a(static_cast<int>(q20_expand4_s8(bu >> 8)), xq.y,
                               __dp4a(static_cast<int>(q20_expand4_s8(bu & 0xFFu)), xq.x, 0));
        accg = fmaf(dg * xd, static_cast<float>(dpg), accg);
        accu = fmaf(du * xd, static_cast<float>(dpu), accu);
        wp += k_chunk;
        up += k_chunk;
        dp += k_chunk;
        dup += k_chunk;
        xp += 32;
        dsp += 8;
    }
    const float g = round_bf16(warp_sum(accg));
    const float u = round_bf16(warp_sum(accu));
    if (lane == 0) out_bf16[row] = f32_to_bf16_bits(silu_f32(g) * u);
}
// Multi-matrix Q2_0/PQ2_0 decode path: one warp per output row, selecting the matrix by global row.
// All matrices must share cols/format (and hence the same prepared Q8_1 activation).
template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256)
gemv_q2_0_dp4a_m1_multi_kernel(
    weights::Dense w0, uint16_t* __restrict__ o0, int rows0,
    weights::Dense w1, uint16_t* __restrict__ o1, int rows1,
    weights::Dense w2, uint16_t* __restrict__ o2, int total_rows,
    const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds) {
    constexpr int k_sub = q20_subblocks<Fmt>;
    constexpr int k_bb = q20_block_bytes<Fmt>;
    constexpr int k_chunk = q20_chunk_bytes<Fmt>;
    constexpr int k_qk = 32 * k_sub;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 8 + warp;
    if (g >= total_rows) return;
    weights::Dense w;
    uint16_t* out;
    int row;
    if (g < rows0) {
        w = w0;
        out = o0;
        row = g;
    } else if (g < rows0 + rows1) {
        w = w1;
        out = o1;
        row = g - rows0;
    } else {
        w = w2;
        out = o2;
        row = g - rows0 - rows1;
    }
    const int sb = lane >> 2;
    const int q = lane & 3;
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                          static_cast<std::size_t>(phys) * (w.cols / k_qk) * k_bb;
    const uint8_t* wp =
        rowp + (sb / k_sub) * k_bb + 2 + (sb % k_sub) * 8 + (q << 1);
    const uint8_t* dp = rowp + (sb / k_sub) * k_bb;
    const int2* xp = reinterpret_cast<const int2*>(q8_qs + sb * 8) + q;
    const float2* dsp = q8_ds + sb;
    float acc = 0.0f;
    const int chunks = w.cols >> 8;
    for (int cb = 0; cb < chunks; ++cb) {
        const int2 xq = __ldg(xp);
        const float xd = __ldg(dsp).x;
        const uint16_t bits = iq_ld16(wp);
        const float d = iq_load_d(dp);
        const uint32_t qlo = q20_expand4_s8(bits & 0xFFu);
        const uint32_t qhi = q20_expand4_s8(bits >> 8);
        const int dpv = __dp4a(static_cast<int>(qhi), xq.y,
                               __dp4a(static_cast<int>(qlo), xq.x, 0));
        acc = fmaf(d * xd, static_cast<float>(dpv), acc);
        wp += k_chunk;
        dp += k_chunk;
        xp += 32;
        dsp += 8;
    }
    const float v = warp_sum(acc);
    if (lane == 0) out[row] = f32_to_bf16_bits(v);
}

// Q2_0/PQ2_0 DP4A decode path for M tokens (verify / shortlist head).
template <weights::DenseFormat Fmt, int M, bool Head>
__global__ void __launch_bounds__(256)
gemv_q2_0_dp4a_multi_m_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                              const float2* __restrict__ q8_ds, float* __restrict__ out_f32,
                              uint16_t* __restrict__ out_bf16, DenseEpilogue epi) {
    constexpr int k_sub = q20_subblocks<Fmt>;
    constexpr int k_bb = q20_block_bytes<Fmt>;
    constexpr int k_chunk = q20_chunk_bytes<Fmt>;
    constexpr int k_qk = 32 * k_sub;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= w.rows) return;
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int blocks = w.cols / k_qk;
    const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                          static_cast<std::size_t>(phys) * blocks * k_bb;
    const int sb = lane >> 2;
    const int q = lane & 3;
    const uint8_t* bp = rowp + (sb / k_sub) * k_bb;
    const int off = 2 + (sb % k_sub) * 8 + (q << 1);
    const int nblocks = w.cols >> 5;
    const int chunks = w.cols >> 8;
    float acc[M];
#pragma unroll
    for (int mi = 0; mi < M; ++mi) acc[mi] = 0.0f;
    for (int cb = 0; cb < chunks; ++cb) {
        const uint16_t bits = iq_ld16(bp + off);
        const float d = iq_load_d(bp);
        const uint32_t qlo = q20_expand4_s8(bits & 0xFFu);
        const uint32_t qhi = q20_expand4_s8(bits >> 8);
        const int qblk = (cb << 3) + sb;
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            const int blk = mi * nblocks + qblk;
            const int2 xq = __ldg(reinterpret_cast<const int2*>(q8_qs + blk * 8) + q);
            const float xd = __ldg(q8_ds + blk).x;
            const int dp = __dp4a(static_cast<int>(qhi), xq.y,
                                  __dp4a(static_cast<int>(qlo), xq.x, 0));
            acc[mi] = fmaf(d * xd, static_cast<float>(dp), acc[mi]);
        }
        bp += k_chunk;
    }
#pragma unroll
    for (int mi = 0; mi < M; ++mi) {
        const float v = warp_sum(acc[mi]);
        if (lane == 0) {
            const std::size_t dst = static_cast<std::size_t>(mi) * w.rows + row;
            if constexpr (Head) {
                __stcs(out_f32 + dst, tanhf(round_bf16(v) / 30.0f) * 30.0f);
            } else if (out_bf16 != nullptr) {
                iq_ext_store_bf16(out_bf16, dst, v, epi);
            } else {
                out_f32[dst] = round_bf16(v);
            }
        }
    }
}

// Multi-token / head fallback. Runtime format switch; M in 1..8.
template <int M, bool Head>
__global__ void __launch_bounds__(256)
gemv_iq_ext_multi_kernel(weights::Dense w, int block_bytes, const __nv_bfloat16* __restrict__ x,
                         float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16,
                         DenseEpilogue epi) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= w.rows) return;
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int qk = iq_qk(w.format);
    const int cpb = qk >> 3;
    const int blocks = w.cols / qk;
    const int chunks = w.cols / 8;
    const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                          static_cast<std::size_t>(phys) * blocks * block_bytes;
    float acc[M];
#pragma unroll
    for (int mi = 0; mi < M; ++mi) acc[mi] = 0.0f;
    for (int c = lane; c < chunks; c += 32) {
        float wv[8];
        const int block = c / cpb;
        const int sub = (c - block * cpb) << 3;
        iq_decode8_rt(w.format, rowp + block * block_bytes, sub, wv);
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<std::size_t>(mi) * w.cols + c * 8));
            float xf[8];
            unpack_bf16x8(xv, xf);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[mi] = fmaf(wv[j], xf[j], acc[mi]);
        }
    }
#pragma unroll
    for (int mi = 0; mi < M; ++mi) {
        float v = warp_sum(acc[mi]);
        if (lane == 0) {
            const std::size_t dst = static_cast<std::size_t>(mi) * w.rows + row;
            if constexpr (Head) {
                __stcs(out_f32 + dst, tanhf(round_bf16(v) / 30.0f) * 30.0f);
            } else if (out_bf16 != nullptr) {
                iq_ext_store_bf16(out_bf16, dst, v, epi);
            } else {
                out_f32[dst] = round_bf16(v);
            }
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256)
dequant_iq_ext_kernel(weights::Dense w, int total8, uint4* __restrict__ dst) {
    constexpr int k_qk = iq_qk(Fmt);
    constexpr int k_bb = iq_block_bytes(Fmt);
    constexpr int k_cpb = k_qk >> 3;
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= total8) return;
    const int blocks = w.cols / k_qk;
    const int chunks = w.cols >> 3;
    const int row = g / chunks;
    const int c8 = g - row * chunks;
    const int phys = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int block = c8 / k_cpb;
    const int sub = (c8 - block * k_cpb) << 3;
    const uint8_t* rowp = static_cast<const uint8_t*>(w.data) +
                          static_cast<std::size_t>(phys) * blocks * k_bb;
    float f[8];
    iq_decode8<Fmt>(rowp + block * k_bb, sub, f);
    dst[g] = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                        pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256)
embed_iq_ext_kernel(const int64_t* __restrict__ tokens, weights::Dense table,
                    const float* __restrict__ norm_w, float* __restrict__ out) {
    constexpr int k_qk = iq_qk(Fmt);
    constexpr int k_bb = iq_block_bytes(Fmt);
    constexpr int k_cpb = k_qk >> 3;
    extern __shared__ float row_buf[];
    __shared__ float warp_ss[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t tok_i64 = __ldg(tokens + m);
    float* dst = out + static_cast<std::size_t>(m) * table.cols;
    if (static_cast<uint64_t>(tok_i64) >= static_cast<uint64_t>(table.rows)) {
        for (int col = tid; col < table.cols; col += 256) dst[col] = 0.0f;
        return;
    }
    const int tok = static_cast<int>(tok_i64);
    const int phys = (table.row_map != nullptr) ? __ldg(table.row_map + tok) : tok;
    if (phys < 0 || static_cast<int64_t>(phys) >= table.rows) {
        for (int col = tid; col < table.cols; col += 256) dst[col] = 0.0f;
        return;
    }
    const int blocks = table.cols / k_qk;
    const int chunks = table.cols >> 3;
    const uint8_t* rowp = static_cast<const uint8_t*>(table.data) +
                          static_cast<std::size_t>(phys) * blocks * k_bb;
    float ss = 0.0f;
    for (int c = tid; c < chunks; c += 256) {
        float wv[8];
        const int block = c / k_cpb;
        const int sub = (c - block * k_cpb) << 3;
        iq_decode8<Fmt>(rowp + block * k_bb, sub, wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = round_bf16(wv[j]);
            row_buf[c * 8 + j] = val;
            ss = __fadd_rn(ss, __fmul_rn(val, val));
        }
    }
    const float inv =
        rsqrtf(__fadd_rn(__fmul_rn(block_reduce_sum_256(ss, warp_ss), 1.0f / table.cols), 1e-6f));
    for (int c = tid; c < chunks; c += 256) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = c * 8 + j;
            dst[col] = round_bf16(__fmul_rn(__fmul_rn(row_buf[col], inv), norm_w[col]));
        }
    }
}

template <weights::DenseFormat Fmt>
void launch_iq_ext_m1_fmt(const weights::Dense& w, const void* x_bf16, float* out_f32,
                          uint16_t* out_bf16, Stream stream, DenseEpilogue epi) {
    constexpr int k_rows = 4;
    const unsigned rows_per_block = 8u * static_cast<unsigned>(k_rows);
    const dim3 grid(static_cast<unsigned>((w.rows + rows_per_block - 1) / rows_per_block));
    gemv_iq_ext_m1_rowsN_kernel<Fmt, k_rows><<<grid, 256, 0, stream>>>(
        w, static_cast<const __nv_bfloat16*>(x_bf16), out_f32, out_bf16, epi);
}

template <int M>
void launch_iq_ext_multi_m(const weights::Dense& w, int block_bytes, const void* x_bf16,
                           float* out_f32, uint16_t* out_bf16, Stream stream, DenseEpilogue epi) {
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    gemv_iq_ext_multi_kernel<M, false><<<grid, 256, 0, stream>>>(
        w, block_bytes, static_cast<const __nv_bfloat16*>(x_bf16), out_f32, out_bf16, epi);
}

template <int M>
void launch_iq_ext_head_m(const weights::Dense& w, int block_bytes, const void* x_bf16,
                          float* out, Stream stream) {
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    gemv_iq_ext_multi_kernel<M, true><<<grid, 256, 0, stream>>>(
        w, block_bytes, static_cast<const __nv_bfloat16*>(x_bf16), out, nullptr,
        DenseEpilogue{});
}

bool q20_fast_eligible(const weights::Dense& w, int m) noexcept {
    return (w.format == weights::DenseFormat::q2_0 ||
            w.format == weights::DenseFormat::pq2_0) &&
           w.data != nullptr && w.rows > 0 && (w.cols & 255) == 0 &&
           (w.cols >> 5) <= 576 &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 1u) == 0u && m >= 1 && m <= 8;
}

template <weights::DenseFormat Fmt, int M>
void launch_q20_multi_m(const weights::Dense& w, const void* x_bf16, float* out_f32,
                        uint16_t* out_bf16, Stream stream, DenseEpilogue epi) {
    prepare_q8_1(x_bf16, M, w.cols, false, stream, 2);
    const Q8Scratch q8 = q8_1_scratch(2);
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    gemv_q2_0_dp4a_multi_m_kernel<Fmt, M, false><<<grid, 256, 0, stream>>>(
        w, q8.qs, reinterpret_cast<const float2*>(q8.ds), out_f32, out_bf16, epi);
}

template <weights::DenseFormat Fmt, int M>
void launch_q20_head_m(const weights::Dense& w, const void* x_bf16, float* out, Stream stream) {
    prepare_q8_1(x_bf16, M, w.cols, false, stream, 2);
    const Q8Scratch q8 = q8_1_scratch(2);
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    gemv_q2_0_dp4a_multi_m_kernel<Fmt, M, true><<<grid, 256, 0, stream>>>(
        w, q8.qs, reinterpret_cast<const float2*>(q8.ds), out, nullptr, DenseEpilogue{});
}

template <weights::DenseFormat Fmt>
void launch_q20_multi_switch(const weights::Dense& w, int m, const void* x_bf16, float* out_f32,
                             uint16_t* out_bf16, Stream stream, DenseEpilogue epi) {
    switch (m) {
        case 2: launch_q20_multi_m<Fmt, 2>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 3: launch_q20_multi_m<Fmt, 3>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 4: launch_q20_multi_m<Fmt, 4>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 5: launch_q20_multi_m<Fmt, 5>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 6: launch_q20_multi_m<Fmt, 6>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 7: launch_q20_multi_m<Fmt, 7>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 8: launch_q20_multi_m<Fmt, 8>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
        default: break;
    }
}

template <weights::DenseFormat Fmt>
void launch_q20_head_switch(const weights::Dense& w, int m, const void* x_bf16, float* out,
                            Stream stream) {
    switch (m) {
        case 2: launch_q20_head_m<Fmt, 2>(w, x_bf16, out, stream); break;
        case 3: launch_q20_head_m<Fmt, 3>(w, x_bf16, out, stream); break;
        case 4: launch_q20_head_m<Fmt, 4>(w, x_bf16, out, stream); break;
        case 5: launch_q20_head_m<Fmt, 5>(w, x_bf16, out, stream); break;
        case 6: launch_q20_head_m<Fmt, 6>(w, x_bf16, out, stream); break;
        case 7: launch_q20_head_m<Fmt, 7>(w, x_bf16, out, stream); break;
        case 8: launch_q20_head_m<Fmt, 8>(w, x_bf16, out, stream); break;
        default: break;
    }
}

bool ptq1_fast_eligible(const weights::Dense& w, int m) noexcept {
    return w.format == weights::DenseFormat::ptq1_0 && w.data != nullptr && w.rows > 0 &&
           (w.cols & 255) == 0 && (w.cols >> 5) <= 576 &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u && m >= 1 && m <= 8;
}

template <int M>
void launch_ptq1_0_multi_m(const weights::Dense& w, const void* x_bf16, float* out_f32,
                           uint16_t* out_bf16, Stream stream, DenseEpilogue epi) {
    prepare_q8_1(x_bf16, M, w.cols, false, stream, 2);
    const Q8Scratch q8 = q8_1_scratch(2);
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    gemv_ptq1_0_dp4a_multi_m_kernel<M, false><<<grid, 256, 0, stream>>>(
        w, q8.qs, reinterpret_cast<const float2*>(q8.ds), out_f32, out_bf16, epi);
}

template <int M>
void launch_ptq1_0_head_m(const weights::Dense& w, const void* x_bf16, float* out,
                          Stream stream) {
    prepare_q8_1(x_bf16, M, w.cols, false, stream, 2);
    const Q8Scratch q8 = q8_1_scratch(2);
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    gemv_ptq1_0_dp4a_multi_m_kernel<M, true><<<grid, 256, 0, stream>>>(
        w, q8.qs, reinterpret_cast<const float2*>(q8.ds), out, nullptr, DenseEpilogue{});
}

template <weights::DenseFormat Fmt>
void launch_dequant_fmt(const weights::Dense& w, void* out_bf16, Stream stream) {
    const int total8 = static_cast<int>(static_cast<int64_t>(w.rows) * (w.cols / 8));
    const unsigned grid = static_cast<unsigned>((total8 + 255) / 256);
    dequant_iq_ext_kernel<Fmt><<<grid, 256, 0, stream>>>(w, total8,
                                                         static_cast<uint4*>(out_bf16));
}

template <weights::DenseFormat Fmt>
void launch_embed_fmt(const int64_t* tokens, int m, const weights::Dense& table,
                      const float* norm_w, float* out, Stream stream) {
    const std::size_t smem = static_cast<std::size_t>(table.cols) * sizeof(float);
    embed_iq_ext_kernel<Fmt><<<static_cast<unsigned>(m), 256, smem, stream>>>(
        tokens, table, norm_w, out);
}

}  // namespace

bool is_iq_ext_format(weights::DenseFormat fmt) noexcept {
    return fmt == weights::DenseFormat::q2_0 || fmt == weights::DenseFormat::pq2_0 ||
           fmt == weights::DenseFormat::ptq1_0 || fmt == weights::DenseFormat::iq1_s ||
           fmt == weights::DenseFormat::iq1_m || fmt == weights::DenseFormat::iq2_xxs ||
           fmt == weights::DenseFormat::iq2_xs || fmt == weights::DenseFormat::iq2_s ||
           fmt == weights::DenseFormat::iq3_xxs;
}

bool iq_ext_dp4a_eligible(const weights::Dense& w, int m) noexcept {
    if (m != 1 || (w.cols & 255) != 0 || (w.cols >> 5) > 576) return false;
    if (w.format == weights::DenseFormat::q2_0 ||
        w.format == weights::DenseFormat::pq2_0) {
        return (reinterpret_cast<std::uintptr_t>(w.data) & 1u) == 0u;
    }
    if (w.format == weights::DenseFormat::ptq1_0) {
        return ptq1_fast_eligible(w, 1);
    }
    return false;
}

void launch_iq_ext_gemv_prepared(const weights::Dense& w, int m, const int32_t* q8_qs,
                                 const float* q8_ds, float* out_f32, uint16_t* out_bf16,
                                 Stream stream) {
    SEPPIA_CHECK(iq_ext_dp4a_eligible(w, m),
                 "dense::launch_iq_ext_gemv_prepared: format not eligible");
    constexpr int k_rows = 1;
    const dim3 grid(static_cast<unsigned>((w.rows + 8 * k_rows - 1) / (8 * k_rows)));
    if (w.format == weights::DenseFormat::ptq1_0) {
        gemv_ptq1_0_dp4a_m1_kernel<false><<<grid, 256, 0, stream>>>(
            w, q8_qs, reinterpret_cast<const float2*>(q8_ds), out_f32, out_bf16, nullptr);
    } else if (w.format == weights::DenseFormat::pq2_0) {
        gemv_q2_0_dp4a_m1_kernel<weights::DenseFormat::pq2_0, k_rows, false>
            <<<grid, 256, 0, stream>>>(
                w, q8_qs, reinterpret_cast<const float2*>(q8_ds), out_f32, out_bf16, nullptr);
    } else {
        gemv_q2_0_dp4a_m1_kernel<weights::DenseFormat::q2_0, k_rows, false>
            <<<grid, 256, 0, stream>>>(
                w, q8_qs, reinterpret_cast<const float2*>(q8_ds), out_f32, out_bf16, nullptr);
    }
}

void launch_iq_ext_gemv_add_prepared(const weights::Dense& w, int m, const int32_t* q8_qs,
                                     const float* q8_ds, const uint16_t* residual,
                                     uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(iq_ext_dp4a_eligible(w, m) && residual != nullptr && out_bf16 != nullptr,
                 "dense::launch_iq_ext_gemv_add_prepared: format not eligible");
    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    if (w.format == weights::DenseFormat::ptq1_0) {
        gemv_ptq1_0_dp4a_m1_kernel<false, true><<<grid, 256, 0, stream>>>(
            w, q8_qs, reinterpret_cast<const float2*>(q8_ds), nullptr, out_bf16, residual);
    } else if (w.format == weights::DenseFormat::pq2_0) {
        gemv_q2_0_dp4a_m1_kernel<weights::DenseFormat::pq2_0, 1, false, true>
            <<<grid, 256, 0, stream>>>(
                w, q8_qs, reinterpret_cast<const float2*>(q8_ds), nullptr, out_bf16, residual);
    } else {
        gemv_q2_0_dp4a_m1_kernel<weights::DenseFormat::q2_0, 1, false, true>
            <<<grid, 256, 0, stream>>>(
                w, q8_qs, reinterpret_cast<const float2*>(q8_ds), nullptr, out_bf16, residual);
    }
}

bool iq_ext_swiglu_eligible(const weights::Dense& wg, const weights::Dense& wu) noexcept {
    return wg.rows == wu.rows && wg.cols == wu.cols && wg.rows > 0 &&
           wg.format == wu.format && iq_ext_dp4a_eligible(wg, 1) &&
           iq_ext_dp4a_eligible(wu, 1);
}

void launch_iq_ext_swiglu_prepared(const weights::Dense& wg, const weights::Dense& wu,
                                   const int32_t* q8_qs, const float* q8_ds,
                                   uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(iq_ext_swiglu_eligible(wg, wu) && out_bf16 != nullptr,
                 "dense::launch_iq_ext_swiglu_prepared: format not eligible");
    const dim3 grid(static_cast<unsigned>((wg.rows + 7) / 8));
    if (wg.format == weights::DenseFormat::ptq1_0) {
        gemv_ptq1_0_dp4a_swiglu_m1_kernel<<<grid, 256, 0, stream>>>(
            wg, wu, q8_qs, reinterpret_cast<const float2*>(q8_ds), out_bf16);
    } else if (wg.format == weights::DenseFormat::pq2_0) {
        gemv_q2_0_swiglu_m1_kernel<weights::DenseFormat::pq2_0><<<grid, 256, 0, stream>>>(
            wg, wu, q8_qs, reinterpret_cast<const float2*>(q8_ds), out_bf16);
    } else {
        gemv_q2_0_swiglu_m1_kernel<weights::DenseFormat::q2_0><<<grid, 256, 0, stream>>>(
            wg, wu, q8_qs, reinterpret_cast<const float2*>(q8_ds), out_bf16);
    }
}

bool iq_ext_gemv_pair_eligible(const weights::Dense& w0, const weights::Dense& w1) noexcept {
    return w0.cols == w1.cols && w0.rows > 0 && w1.rows > 0 &&
           w0.format == w1.format && iq_ext_dp4a_eligible(w0, 1) &&
           iq_ext_dp4a_eligible(w1, 1);
}

bool iq_ext_gemv_triple_eligible(const weights::Dense& w0, const weights::Dense& w1,
                                 const weights::Dense& w2) noexcept {
    return iq_ext_gemv_pair_eligible(w0, w1) && w0.cols == w2.cols && w2.rows > 0 &&
           w2.format == w0.format && iq_ext_dp4a_eligible(w2, 1);
}

void launch_iq_ext_gemv_pair_prepared(const weights::Dense& w0, const weights::Dense& w1,
                                      const int32_t* q8_qs, const float* q8_ds,
                                      uint16_t* out0, uint16_t* out1, Stream stream) {
    SEPPIA_CHECK(iq_ext_gemv_pair_eligible(w0, w1) && out0 != nullptr && out1 != nullptr,
                 "dense::launch_iq_ext_gemv_pair_prepared: format not eligible");
    const int total = w0.rows + w1.rows;
    const dim3 grid(static_cast<unsigned>((total + 7) / 8));
    weights::Dense w2{};
    w2.cols = w0.cols;
    w2.format = w0.format;
    if (w0.format == weights::DenseFormat::ptq1_0) {
        gemv_ptq1_0_dp4a_multi_kernel<<<grid, 256, 0, stream>>>(
            w0, out0, w0.rows, w1, out1, w1.rows, w2, nullptr, total, q8_qs,
            reinterpret_cast<const float2*>(q8_ds));
    } else if (w0.format == weights::DenseFormat::pq2_0) {
        gemv_q2_0_dp4a_m1_multi_kernel<weights::DenseFormat::pq2_0>
            <<<grid, 256, 0, stream>>>(
                w0, out0, w0.rows, w1, out1, w1.rows, w2, nullptr, total, q8_qs,
                reinterpret_cast<const float2*>(q8_ds));
    } else {
        gemv_q2_0_dp4a_m1_multi_kernel<weights::DenseFormat::q2_0>
            <<<grid, 256, 0, stream>>>(
                w0, out0, w0.rows, w1, out1, w1.rows, w2, nullptr, total, q8_qs,
                reinterpret_cast<const float2*>(q8_ds));
    }
}

void launch_iq_ext_gemv_triple_prepared(const weights::Dense& w0, const weights::Dense& w1,
                                        const weights::Dense& w2, const int32_t* q8_qs,
                                        const float* q8_ds, uint16_t* out0, uint16_t* out1,
                                        uint16_t* out2, Stream stream) {
    SEPPIA_CHECK(iq_ext_gemv_triple_eligible(w0, w1, w2) && out0 != nullptr && out1 != nullptr &&
                     out2 != nullptr,
                 "dense::launch_iq_ext_gemv_triple_prepared: format not eligible");
    const int total = w0.rows + w1.rows + w2.rows;
    const dim3 grid(static_cast<unsigned>((total + 7) / 8));
    if (w0.format == weights::DenseFormat::ptq1_0) {
        gemv_ptq1_0_dp4a_multi_kernel<<<grid, 256, 0, stream>>>(
            w0, out0, w0.rows, w1, out1, w1.rows, w2, out2, total, q8_qs,
            reinterpret_cast<const float2*>(q8_ds));
    } else if (w0.format == weights::DenseFormat::pq2_0) {
        gemv_q2_0_dp4a_m1_multi_kernel<weights::DenseFormat::pq2_0>
            <<<grid, 256, 0, stream>>>(
                w0, out0, w0.rows, w1, out1, w1.rows, w2, out2, total, q8_qs,
                reinterpret_cast<const float2*>(q8_ds));
    } else {
        gemv_q2_0_dp4a_m1_multi_kernel<weights::DenseFormat::q2_0>
            <<<grid, 256, 0, stream>>>(
                w0, out0, w0.rows, w1, out1, w1.rows, w2, out2, total, q8_qs,
                reinterpret_cast<const float2*>(q8_ds));
    }
}

void launch_iq_ext_gemv(const weights::Dense& w, int m, const void* x_bf16, float* out_f32,
                        uint16_t* out_bf16, Stream stream, DenseEpilogue epi) {
    const int block_bytes = static_cast<int>(weights::dense_spec(w.format).block_bytes);
    if (m == 1) {
        const bool fast_m1 = iq_ext_dp4a_eligible(w, 1);
        if (fast_m1 && epi.kind == DenseEpilogueKind::add_residual && out_bf16 != nullptr) {
            prepare_q8_1(x_bf16, 1, w.cols, false, stream, 2);
            const Q8Scratch q8 = q8_1_scratch(2);
            launch_iq_ext_gemv_add_prepared(w, 1, q8.qs, q8.ds, out_bf16, out_bf16, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (fast_m1 && epi.kind == DenseEpilogueKind::none) {
            prepare_q8_1(x_bf16, 1, w.cols, false, stream, 2);
            const Q8Scratch q8 = q8_1_scratch(2);
            launch_iq_ext_gemv_prepared(w, 1, q8.qs, q8.ds, out_f32, out_bf16, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        switch (w.format) {
            case weights::DenseFormat::q2_0:
                launch_iq_ext_m1_fmt<weights::DenseFormat::q2_0>(w, x_bf16, out_f32, out_bf16,
                                                                 stream, epi);
                break;
            case weights::DenseFormat::pq2_0:
                launch_iq_ext_m1_fmt<weights::DenseFormat::pq2_0>(w, x_bf16, out_f32, out_bf16,
                                                                  stream, epi);
                break;
            case weights::DenseFormat::ptq1_0:
                launch_iq_ext_m1_fmt<weights::DenseFormat::ptq1_0>(w, x_bf16, out_f32, out_bf16,
                                                                   stream, epi);
                break;
            case weights::DenseFormat::iq2_xxs:
                launch_iq_ext_m1_fmt<weights::DenseFormat::iq2_xxs>(w, x_bf16, out_f32, out_bf16,
                                                                    stream, epi);
                break;
            case weights::DenseFormat::iq2_xs:
                launch_iq_ext_m1_fmt<weights::DenseFormat::iq2_xs>(w, x_bf16, out_f32, out_bf16,
                                                                   stream, epi);
                break;
            case weights::DenseFormat::iq2_s:
                launch_iq_ext_m1_fmt<weights::DenseFormat::iq2_s>(w, x_bf16, out_f32, out_bf16,
                                                                  stream, epi);
                break;
            case weights::DenseFormat::iq3_xxs:
                launch_iq_ext_m1_fmt<weights::DenseFormat::iq3_xxs>(w, x_bf16, out_f32, out_bf16,
                                                                    stream, epi);
                break;
            case weights::DenseFormat::iq1_s:
                launch_iq_ext_m1_fmt<weights::DenseFormat::iq1_s>(w, x_bf16, out_f32, out_bf16,
                                                                  stream, epi);
                break;
            case weights::DenseFormat::iq1_m:
                launch_iq_ext_m1_fmt<weights::DenseFormat::iq1_m>(w, x_bf16, out_f32, out_bf16,
                                                                  stream, epi);
                break;
            default:
                SEPPIA_CHECK(false, "dense::launch_iq_ext_gemv: unsupported format");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (q20_fast_eligible(w, m)) {
        if (w.format == weights::DenseFormat::pq2_0) {
            launch_q20_multi_switch<weights::DenseFormat::pq2_0>(w, m, x_bf16, out_f32, out_bf16,
                                                                 stream, epi);
        } else {
            launch_q20_multi_switch<weights::DenseFormat::q2_0>(w, m, x_bf16, out_f32, out_bf16,
                                                                stream, epi);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (ptq1_fast_eligible(w, m)) {
        switch (m) {
            case 2: launch_ptq1_0_multi_m<2>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
            case 3: launch_ptq1_0_multi_m<3>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
            case 4: launch_ptq1_0_multi_m<4>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
            case 5: launch_ptq1_0_multi_m<5>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
            case 6: launch_ptq1_0_multi_m<6>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
            case 7: launch_ptq1_0_multi_m<7>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
            case 8: launch_ptq1_0_multi_m<8>(w, x_bf16, out_f32, out_bf16, stream, epi); break;
            default: break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    switch (m) {
        case 2: launch_iq_ext_multi_m<2>(w, block_bytes, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 3: launch_iq_ext_multi_m<3>(w, block_bytes, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 4: launch_iq_ext_multi_m<4>(w, block_bytes, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 5: launch_iq_ext_multi_m<5>(w, block_bytes, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 6: launch_iq_ext_multi_m<6>(w, block_bytes, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 7: launch_iq_ext_multi_m<7>(w, block_bytes, x_bf16, out_f32, out_bf16, stream, epi); break;
        case 8: launch_iq_ext_multi_m<8>(w, block_bytes, x_bf16, out_f32, out_bf16, stream, epi); break;
        default: SEPPIA_CHECK(false, "dense::launch_iq_ext_gemv: m must be in 1..8");
    }
    CUDA_CHECK(cudaGetLastError());
}

void head_iq_ext(const weights::Dense& w, int m, const void* x_bf16, float* out, Stream stream) {
    if (m == 1 && iq_ext_dp4a_eligible(w, 1)) {
        prepare_q8_1(x_bf16, 1, w.cols, false, stream, 2);
        const Q8Scratch q8 = q8_1_scratch(2);
        const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
        if (w.format == weights::DenseFormat::ptq1_0) {
            gemv_ptq1_0_dp4a_m1_kernel<true, false><<<grid, 256, 0, stream>>>(
                w, q8.qs, reinterpret_cast<const float2*>(q8.ds), out, nullptr, nullptr);
        } else if (w.format == weights::DenseFormat::pq2_0) {
            gemv_q2_0_dp4a_m1_kernel<weights::DenseFormat::pq2_0, 1, true, false>
                <<<grid, 256, 0, stream>>>(
                    w, q8.qs, reinterpret_cast<const float2*>(q8.ds), out, nullptr, nullptr);
        } else {
            gemv_q2_0_dp4a_m1_kernel<weights::DenseFormat::q2_0, 1, true, false>
                <<<grid, 256, 0, stream>>>(
                    w, q8.qs, reinterpret_cast<const float2*>(q8.ds), out, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (q20_fast_eligible(w, m)) {
        if (w.format == weights::DenseFormat::pq2_0) {
            launch_q20_head_switch<weights::DenseFormat::pq2_0>(w, m, x_bf16, out, stream);
        } else {
            launch_q20_head_switch<weights::DenseFormat::q2_0>(w, m, x_bf16, out, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (ptq1_fast_eligible(w, m)) {
        switch (m) {
            case 2: launch_ptq1_0_head_m<2>(w, x_bf16, out, stream); break;
            case 3: launch_ptq1_0_head_m<3>(w, x_bf16, out, stream); break;
            case 4: launch_ptq1_0_head_m<4>(w, x_bf16, out, stream); break;
            case 5: launch_ptq1_0_head_m<5>(w, x_bf16, out, stream); break;
            case 6: launch_ptq1_0_head_m<6>(w, x_bf16, out, stream); break;
            case 7: launch_ptq1_0_head_m<7>(w, x_bf16, out, stream); break;
            case 8: launch_ptq1_0_head_m<8>(w, x_bf16, out, stream); break;
            default: break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int block_bytes = static_cast<int>(weights::dense_spec(w.format).block_bytes);
    switch (m) {
        case 1: launch_iq_ext_head_m<1>(w, block_bytes, x_bf16, out, stream); break;
        case 2: launch_iq_ext_head_m<2>(w, block_bytes, x_bf16, out, stream); break;
        case 3: launch_iq_ext_head_m<3>(w, block_bytes, x_bf16, out, stream); break;
        case 4: launch_iq_ext_head_m<4>(w, block_bytes, x_bf16, out, stream); break;
        case 5: launch_iq_ext_head_m<5>(w, block_bytes, x_bf16, out, stream); break;
        case 6: launch_iq_ext_head_m<6>(w, block_bytes, x_bf16, out, stream); break;
        case 7: launch_iq_ext_head_m<7>(w, block_bytes, x_bf16, out, stream); break;
        case 8: launch_iq_ext_head_m<8>(w, block_bytes, x_bf16, out, stream); break;
        default: SEPPIA_CHECK(false, "dense::head_iq_ext: m must be in 1..8");
    }
    CUDA_CHECK(cudaGetLastError());
}

void dequant_iq_ext_rows(const weights::Dense& w, void* out_bf16, Stream stream) {
    switch (w.format) {
        case weights::DenseFormat::q2_0: launch_dequant_fmt<weights::DenseFormat::q2_0>(w, out_bf16, stream); break;
        case weights::DenseFormat::pq2_0: launch_dequant_fmt<weights::DenseFormat::pq2_0>(w, out_bf16, stream); break;
        case weights::DenseFormat::ptq1_0: launch_dequant_fmt<weights::DenseFormat::ptq1_0>(w, out_bf16, stream); break;
        case weights::DenseFormat::iq2_xxs: launch_dequant_fmt<weights::DenseFormat::iq2_xxs>(w, out_bf16, stream); break;
        case weights::DenseFormat::iq2_xs: launch_dequant_fmt<weights::DenseFormat::iq2_xs>(w, out_bf16, stream); break;
        case weights::DenseFormat::iq2_s: launch_dequant_fmt<weights::DenseFormat::iq2_s>(w, out_bf16, stream); break;
        case weights::DenseFormat::iq3_xxs: launch_dequant_fmt<weights::DenseFormat::iq3_xxs>(w, out_bf16, stream); break;
        case weights::DenseFormat::iq1_s: launch_dequant_fmt<weights::DenseFormat::iq1_s>(w, out_bf16, stream); break;
        case weights::DenseFormat::iq1_m: launch_dequant_fmt<weights::DenseFormat::iq1_m>(w, out_bf16, stream); break;
        default: SEPPIA_CHECK(false, "dense::dequant_iq_ext_rows: unsupported format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void embed_iq_ext(const int64_t* tokens, int m, const weights::Dense& table,
                  const float* norm_w, float* out, Stream stream) {
    switch (table.format) {
        case weights::DenseFormat::q2_0: launch_embed_fmt<weights::DenseFormat::q2_0>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::pq2_0: launch_embed_fmt<weights::DenseFormat::pq2_0>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::ptq1_0: launch_embed_fmt<weights::DenseFormat::ptq1_0>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::iq2_xxs: launch_embed_fmt<weights::DenseFormat::iq2_xxs>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::iq2_xs: launch_embed_fmt<weights::DenseFormat::iq2_xs>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::iq2_s: launch_embed_fmt<weights::DenseFormat::iq2_s>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::iq3_xxs: launch_embed_fmt<weights::DenseFormat::iq3_xxs>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::iq1_s: launch_embed_fmt<weights::DenseFormat::iq1_s>(tokens, m, table, norm_w, out, stream); break;
        case weights::DenseFormat::iq1_m: launch_embed_fmt<weights::DenseFormat::iq1_m>(tokens, m, table, norm_w, out, stream); break;
        default: SEPPIA_CHECK(false, "dense::embed_iq_ext: unsupported format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense