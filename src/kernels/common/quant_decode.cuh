#pragma once

#include "kernels/common/iq3s_grid.cuh"
#include "kernels/common/iq_grids.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__

namespace seppia::kernels::qdec {

namespace iq_tab = ::seppia::kernels::dense::iq_ext;

__device__ __forceinline__ uint16_t ld16_b2(const uint16_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint32_t ld32_b2(const uint16_t* p) {
    return static_cast<uint32_t>(__ldg(p)) | (static_cast<uint32_t>(__ldg(p + 1)) << 16);
}

// 4 sign bits in nib[0..3] negate matching bytes of packed unsigned magnitudes (< 128).
__device__ __forceinline__ uint32_t apply_sign_nib4(uint32_t mag4, uint32_t nib4) {
    const uint32_t mask = static_cast<uint32_t>(
        __vcmpne4(static_cast<int32_t>((nib4 * 0x01010101u) & 0x08040201u), 0));
    return static_cast<uint32_t>(
        __vsub4(static_cast<int32_t>(mag4 ^ mask), static_cast<int32_t>(mask)));
}

// 7-bit IQ sign code -> 8-bit even-parity sign mask in bits [7:0].
__device__ __forceinline__ uint32_t unpack_iq_ksigns(uint32_t v7) {
    const uint32_t v = v7 & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

__device__ __forceinline__ void unpack_i8x4_f32(uint32_t packed, float scale, float* out) {
    out[0] = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * scale;
    out[1] = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * scale;
    out[2] = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * scale;
    out[3] = static_cast<float>(static_cast<int8_t>(packed >> 24)) * scale;
}

__device__ __forceinline__ void decode8_iq1_s(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint16_t qh = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 34 + ib * 2));
    const float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t qs_b = static_cast<uint32_t>(__ldg(blk + 2 + ib * 4 + l));
    const uint32_t idx = qs_b | ((static_cast<uint32_t>(qh >> (3 * l)) & 7u) << 8);
    const uint64_t g64 = __ldg(iq_tab::k_iq1s_grid + idx);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int8_t g = static_cast<int8_t>((g64 >> (8 * i)) & 0xFFu);
        out[i] = dl * (static_cast<float>(g) + delta);
    }
}

__device__ __forceinline__ void decode8_iq1_m(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const auto* sc16 = reinterpret_cast<const uint16_t*>(blk + 48);
    const uint16_t s0 = ld16_b2(sc16 + 0);
    const uint16_t s1 = ld16_b2(sc16 + 1);
    const uint16_t s2 = ld16_b2(sc16 + 2);
    const uint16_t s3 = ld16_b2(sc16 + 3);
    const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                  ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const float d = quant_f16_to_f32(d_bits);
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint16_t sc_w = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
    const int sc_shift = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
    const float dl = d * static_cast<float>(2u * ((sc_w >> sc_shift) & 7u) + 1u);
    const uint8_t qhb = __ldg(blk + 32 + 2 * ib + (l >> 1));
    const uint32_t qhl =
        (l & 1) ? static_cast<uint32_t>(qhb >> 4) : static_cast<uint32_t>(qhb & 0x0Fu);
    const uint32_t idx = static_cast<uint32_t>(__ldg(blk + ib * 4 + l)) | ((qhl & 7u) << 8);
    const float delta = (qhl & 8u) ? -0.125f : 0.125f;
    const uint64_t g64 = __ldg(iq_tab::k_iq1s_grid + idx);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int8_t g = static_cast<int8_t>((g64 >> (8 * i)) & 0xFFu);
        out[i] = dl * (static_cast<float>(g) + delta);
    }
}

__device__ __forceinline__ void decode8_iq2_xxs(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint32_t a0 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8));
    const uint32_t a1 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 6 + ib * 8));
    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    const uint64_t g64 = __ldg(iq_tab::k_iq2xxs_grid + ((a0 >> (8 * l)) & 0xFFu));
    const uint32_t signs = unpack_iq_ksigns(a1 >> (7 * l));
    const uint32_t q0 = apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu);
    const uint32_t q1 = apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu);
    unpack_i8x4_f32(q0, db, out + 0);
    unpack_i8x4_f32(q1, db, out + 4);
}

__device__ __forceinline__ void decode8_iq2_xs(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint16_t q16 = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2));
    const uint8_t sc_b = __ldg(blk + 66 + ib);
    const uint32_t ls =
        (l < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu) : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint64_t g64 = __ldg(iq_tab::k_iq2xs_grid + (q16 & 511u));
    const uint32_t signs = unpack_iq_ksigns(static_cast<uint32_t>(q16 >> 9));
    const uint32_t q0 = apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu);
    const uint32_t q1 = apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu);
    unpack_i8x4_f32(q0, db, out + 0);
    unpack_i8x4_f32(q1, db, out + 4);
}

__device__ __forceinline__ void decode8_iq2_s(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint32_t qs_b = static_cast<uint32_t>(__ldg(blk + 2 + ib * 4 + l));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + ib));
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 34 + ib * 4 + l));
    const uint8_t sc_b = __ldg(blk + 74 + ib);
    const uint32_t ls =
        (l < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu) : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint32_t idx = qs_b | ((qh_b << (8 - 2 * l)) & 0x300u);
    const uint64_t g64 = __ldg(iq_tab::k_iq2s_grid + idx);
    const uint32_t q0 = apply_sign_nib4(static_cast<uint32_t>(g64), s_b & 0x0Fu);
    const uint32_t q1 = apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (s_b >> 4) & 0x0Fu);
    unpack_i8x4_f32(q0, db, out + 0);
    unpack_i8x4_f32(q1, db, out + 4);
}

__device__ __forceinline__ void decode8_iq3_xxs(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint32_t a = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 66 + ib * 4));
    const float db = d * (0.5f + static_cast<float>(a >> 28)) * 0.5f;
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2)));
    const uint32_t g0 = __ldg(iq_tab::k_iq3xxs_grid + (q2 & 0xFFu));
    const uint32_t g1 = __ldg(iq_tab::k_iq3xxs_grid + (q2 >> 8));
    const uint32_t signs = unpack_iq_ksigns(a >> (7 * l));
    unpack_i8x4_f32(apply_sign_nib4(g0, signs & 0x0Fu), db, out + 0);
    unpack_i8x4_f32(apply_sign_nib4(g1, (signs >> 4) & 0x0Fu), db, out + 4);
}

__device__ __forceinline__ void decode8_iq3_s(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
    const uint32_t ls =
        (ib & 1) ? static_cast<uint32_t>(sc_b >> 4) : static_cast<uint32_t>(sc_b & 0x0Fu);
    const float db = d * static_cast<float>(1u + 2u * ls);
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2)));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + ib));
    const uint32_t i0 = (q2 & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x100u);
    const uint32_t i1 = (q2 >> 8) | ((qh_b << (7 - 2 * l)) & 0x100u);
    const uint32_t g0 = __ldg(::k_iq3s_grid + i0);
    const uint32_t g1 = __ldg(::k_iq3s_grid + i1);
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 74 + ib * 4 + l));
    unpack_i8x4_f32(apply_sign_nib4(g0, s_b & 0x0Fu), db, out + 0);
    unpack_i8x4_f32(apply_sign_nib4(g1, (s_b >> 4) & 0x0Fu), db, out + 4);
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq1_s(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float* __restrict__ q8_d, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint16_t qh = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 34 + sb * 2));
    const float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t idx = static_cast<uint32_t>(__ldg(blk + 2 + sb * 4 + g)) |
                         ((static_cast<uint32_t>(qh >> (3 * g)) & 7u) << 8);
    const uint64_t g64 = __ldg(iq_tab::k_iq1s_grid + idx);
    const int32_t q0 = static_cast<int32_t>(static_cast<uint32_t>(g64));
    const int32_t q1 = static_cast<int32_t>(static_cast<uint32_t>(g64 >> 32));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t x0 = q8_qs[b * 8 + 2 * g];
        const int32_t x1 = q8_qs[b * 8 + 2 * g + 1];
        const int32_t dp = __dp4a(q1, x1, __dp4a(q0, x0, 0));
        const int32_t sum_x8 = __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
        const float xd = q8_d[b];
        acc[m] = fmaf(dl * xd,
                      fmaf(delta, static_cast<float>(sum_x8), static_cast<float>(dp)), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq1_m(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float* __restrict__ q8_d, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const auto* sc16 = reinterpret_cast<const uint16_t*>(blk + 48);
    const uint16_t s0 = ld16_b2(sc16 + 0);
    const uint16_t s1 = ld16_b2(sc16 + 1);
    const uint16_t s2 = ld16_b2(sc16 + 2);
    const uint16_t s3 = ld16_b2(sc16 + 3);
    const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                  ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const float d = quant_f16_to_f32(d_bits);
    const uint16_t sc_w = (sb < 2) ? s0 : (sb < 4) ? s1 : (sb < 6) ? s2 : s3;
    const int sc_shift = 6 * (sb & 1) + (g >= 2 ? 3 : 0);
    const float dl = d * static_cast<float>(2u * ((sc_w >> sc_shift) & 7u) + 1u);
    const uint8_t qhb = __ldg(blk + 32 + 2 * sb + (g >> 1));
    const uint32_t qhl =
        (g & 1) ? static_cast<uint32_t>(qhb >> 4) : static_cast<uint32_t>(qhb & 0x0Fu);
    const uint32_t idx = static_cast<uint32_t>(__ldg(blk + sb * 4 + g)) | ((qhl & 7u) << 8);
    const float delta = (qhl & 8u) ? -0.125f : 0.125f;
    const uint64_t g64 = __ldg(iq_tab::k_iq1s_grid + idx);
    const int32_t q0 = static_cast<int32_t>(static_cast<uint32_t>(g64));
    const int32_t q1 = static_cast<int32_t>(static_cast<uint32_t>(g64 >> 32));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t x0 = q8_qs[b * 8 + 2 * g];
        const int32_t x1 = q8_qs[b * 8 + 2 * g + 1];
        const int32_t dp = __dp4a(q1, x1, __dp4a(q0, x0, 0));
        const int32_t sum_x8 = __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
        acc[m] = fmaf(dl * q8_d[b],
                      fmaf(delta, static_cast<float>(sum_x8), static_cast<float>(dp)), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq2_xxs(const uint8_t* blk, int blk_base,
                                                 const int32_t* __restrict__ q8_qs,
                                                 const float* __restrict__ q8_d, int nblocks,
                                                 int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t a0 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 2 + sb * 8));
    const uint32_t a1 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 6 + sb * 8));
    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    const uint64_t g64 = __ldg(iq_tab::k_iq2xxs_grid + ((a0 >> (8 * g)) & 0xFFu));
    const uint32_t signs = unpack_iq_ksigns(a1 >> (7 * g));
    const int32_t q0 =
        static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu));
    const int32_t q1 = static_cast<int32_t>(
        apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, q8_qs[b * 8 + 2 * g + 1],
                                  __dp4a(q0, q8_qs[b * 8 + 2 * g], 0));
        acc[m] = fmaf(db * q8_d[b], static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq2_xs(const uint8_t* blk, int blk_base,
                                                const int32_t* __restrict__ q8_qs,
                                                const float* __restrict__ q8_d, int nblocks,
                                                int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint16_t q16 = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sb * 4 + g) * 2));
    const uint8_t sc_b = __ldg(blk + 66 + sb);
    const uint32_t ls =
        (g < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu) : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint64_t g64 = __ldg(iq_tab::k_iq2xs_grid + (q16 & 511u));
    const uint32_t signs = unpack_iq_ksigns(static_cast<uint32_t>(q16 >> 9));
    const int32_t q0 =
        static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu));
    const int32_t q1 = static_cast<int32_t>(
        apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, q8_qs[b * 8 + 2 * g + 1],
                                  __dp4a(q0, q8_qs[b * 8 + 2 * g], 0));
        acc[m] = fmaf(db * q8_d[b], static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq2_s(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float* __restrict__ q8_d, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t qs_b = static_cast<uint32_t>(__ldg(blk + 2 + sb * 4 + g));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + sb));
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 34 + sb * 4 + g));
    const uint8_t sc_b = __ldg(blk + 74 + sb);
    const uint32_t ls =
        (g < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu) : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint32_t idx = qs_b | ((qh_b << (8 - 2 * g)) & 0x300u);
    const uint64_t g64 = __ldg(iq_tab::k_iq2s_grid + idx);
    const int32_t q0 =
        static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64), s_b & 0x0Fu));
    const int32_t q1 = static_cast<int32_t>(
        apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (s_b >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, q8_qs[b * 8 + 2 * g + 1],
                                  __dp4a(q0, q8_qs[b * 8 + 2 * g], 0));
        acc[m] = fmaf(db * q8_d[b], static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq3_xxs(const uint8_t* blk, int blk_base,
                                                 const int32_t* __restrict__ q8_qs,
                                                 const float* __restrict__ q8_d, int nblocks,
                                                 int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t a = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 66 + sb * 4));
    const float db = d * (0.5f + static_cast<float>(a >> 28)) * 0.5f;
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sb * 4 + g) * 2)));
    const uint32_t g0 = __ldg(iq_tab::k_iq3xxs_grid + (q2 & 0xFFu));
    const uint32_t g1 = __ldg(iq_tab::k_iq3xxs_grid + (q2 >> 8));
    const uint32_t signs = unpack_iq_ksigns(a >> (7 * g));
    const int32_t q0 = static_cast<int32_t>(apply_sign_nib4(g0, signs & 0x0Fu));
    const int32_t q1 = static_cast<int32_t>(apply_sign_nib4(g1, (signs >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, q8_qs[b * 8 + 2 * g + 1],
                                  __dp4a(q0, q8_qs[b * 8 + 2 * g], 0));
        acc[m] = fmaf(db * q8_d[b], static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq3_s(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float* __restrict__ q8_d, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint8_t sc_b = __ldg(blk + 106 + (sb >> 1));
    const uint32_t ls =
        (sb & 1) ? static_cast<uint32_t>(sc_b >> 4) : static_cast<uint32_t>(sc_b & 0x0Fu);
    const float db = d * static_cast<float>(1u + 2u * ls);
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sb * 4 + g) * 2)));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + sb));
    const uint32_t i0 = (q2 & 0xFFu) | ((qh_b << (8 - 2 * g)) & 0x100u);
    const uint32_t i1 = (q2 >> 8) | ((qh_b << (7 - 2 * g)) & 0x100u);
    const uint32_t g0 = __ldg(::k_iq3s_grid + i0);
    const uint32_t g1 = __ldg(::k_iq3s_grid + i1);
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 74 + sb * 4 + g));
    const int32_t q0 = static_cast<int32_t>(apply_sign_nib4(g0, s_b & 0x0Fu));
    const int32_t q1 = static_cast<int32_t>(apply_sign_nib4(g1, (s_b >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, q8_qs[b * 8 + 2 * g + 1],
                                  __dp4a(q0, q8_qs[b * 8 + 2 * g], 0));
        acc[m] = fmaf(db * q8_d[b], static_cast<float>(dp), acc[m]);
    }
}

}  // namespace seppia::kernels::qdec

#endif

