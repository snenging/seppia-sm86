#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/s8tc_tiles.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_group_m = 8;

// XOR with ((row >> 1) & 3) maps 8 consecutive 64B rows across all 32 SMEM banks without conflicts.
__device__ __forceinline__ uint32_t swizzle_u4_byte_off(int row, int chunk16) {
    const int swiz = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row * 4 + swiz) * 16);
}

template <int k_n_tiles>
__device__ __forceinline__ void ld_b_tile_raw(uint32_t read_base, uint32_t ks_xor,
                                              const uint32_t (&b_ld_off)[k_n_tiles / 2],
                                              uint32_t (&rb)[k_n_tiles][2]) {
#pragma unroll
    for (int np = 0; np < k_n_tiles / 2; ++np) {
        uint32_t b4[4];
        ldmatrix_x4(b4, read_base + (b_ld_off[np] ^ ks_xor));
        rb[2 * np + 0][0] = b4[0];
        rb[2 * np + 0][1] = b4[1];
        rb[2 * np + 1][0] = b4[2];
        rb[2 * np + 1][1] = b4[3];
    }
}

template <int k_n_tiles, bool k_sign_mag>
__device__ __forceinline__ void unpack_b_tile_in_place(uint32_t (&rb)[k_n_tiles][2]) {
    if constexpr (k_sign_mag) {
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            rb[nt][0] = i8_sm_word_to_i8x4(rb[nt][0]);
            rb[nt][1] = i8_sm_word_to_i8x4(rb[nt][1]);
        }
    }
}

template <int k_bm, int k_bn, int k_bk, int k_wm, int k_wn, int k_stages, int k_min_ctas,
          bool k_sign_mag>
__global__ void __launch_bounds__(k_wm * k_wn * 32, k_min_ctas)
w8a8_gemm_bf16_kernel(const uint8_t* __restrict__ x_i8, int ldx,
                      const uint8_t* __restrict__ w_i8, int ldw,
                      const float* __restrict__ x_scales, const float* __restrict__ w_scales,
                      uint16_t* __restrict__ y_bf16, int ldy, int m, int n, int k) {
    static_assert(k_bk == 64);
    static_assert(k_stages >= 2);
    static_assert((k_bm % (k_wm * 16)) == 0);
    static_assert((k_bn % (k_wn * 16)) == 0);

    constexpr int k_warps = k_wm * k_wn;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_warp_m = k_bm / k_wm;
    constexpr int k_warp_n = k_bn / k_wn;
    constexpr int k_m_tiles = k_warp_m / 16;
    constexpr int k_n_tiles = k_warp_n / 8;
    constexpr int k_a_stage_bytes = k_bm * k_bk;
    constexpr int k_b_stage_bytes = k_bn * k_bk;
    constexpr int k_stage_bytes = k_a_stage_bytes + k_b_stage_bytes;
    constexpr int k_smem_bytes = k_stages * k_stage_bytes;
    constexpr int k_epi_stride = k_bn + 8;
    static_assert(k_bm * k_epi_stride * static_cast<int>(sizeof(uint16_t)) <= k_smem_bytes);
    static_assert(((k_bm * 4) % k_threads) == 0);
    static_assert(((k_bn * 4) % k_threads) == 0);
    static_assert(k_m_tiles >= 2);

    // Dynamic SMEM avoids exceeding sm_120's 48 KiB static limit (+1 KiB reserved SMEM per CTA).
    extern __shared__ uint4 smem_raw[];
    auto* smem_buf = reinterpret_cast<uint8_t*>(smem_raw);

    const int grid_m = (m + k_bm - 1) / k_bm;
    const int grid_n = (n + k_bn - 1) / k_bn;
    const int blocks_in_group = k_group_m * grid_n;
    const int group_id = static_cast<int>(blockIdx.x) / blocks_in_group;
    const int first_m = group_id * k_group_m;
    const int group_size_m = min(grid_m - first_m, k_group_m);
    const int rem = static_cast<int>(blockIdx.x) - group_id * blocks_in_group;
    const int bm = first_m + (rem % group_size_m);
    const int bn = rem / group_size_m;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / k_wn) * k_warp_m;
    const int warp_n = (warp_id % k_wn) * k_warp_n;

    const uint32_t smem_base = smem_addr(smem_buf);

    constexpr int k_a_iters = (k_bm * 4) / k_threads;
    constexpr int k_b_iters = (k_bn * 4) / k_threads;
    constexpr int k_rows_per_iter = k_threads / 4;

    const int cp_chunk = tid & 3;
    const int cp_row0 = tid >> 2;

    const uint8_t* a_row_ptr[k_a_iters];
    bool a_row_ok[k_a_iters];
    uint32_t a_dst_off[k_a_iters];
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int lr = cp_row0 + i * k_rows_per_iter;
        const int gr = bm * k_bm + lr;
        a_row_ok[i] = (gr < m);
        a_row_ptr[i] = x_i8 + (a_row_ok[i] ? (static_cast<std::size_t>(gr) * ldx) : 0u);
        a_dst_off[i] = swizzle_u4_byte_off(lr, cp_chunk);
    }

    const uint8_t* b_row_ptr[k_b_iters];
    bool b_row_ok[k_b_iters];
    uint32_t b_dst_off[k_b_iters];
#pragma unroll
    for (int i = 0; i < k_b_iters; ++i) {
        const int lr = cp_row0 + i * k_rows_per_iter;
        const int gr = bn * k_bn + lr;
        b_row_ok[i] = (gr < n);
        b_row_ptr[i] = w_i8 + (b_row_ok[i] ? (static_cast<std::size_t>(gr) * ldw) : 0u);
        b_dst_off[i] = static_cast<uint32_t>(k_a_stage_bytes) + swizzle_u4_byte_off(lr, cp_chunk);
    }

    auto issue_stage = [&](int stage_idx, int kt) {
        const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * k_stage_bytes);
        const int k_col = kt * k_bk + cp_chunk * 16;
        const bool k_ok = (k_col < k);
        const int k_off = k_ok ? k_col : 0;
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int bytes = (a_row_ok[i] && k_ok) ? 16 : 0;
            cp_async16(stage_base + a_dst_off[i], a_row_ptr[i] + k_off, bytes);
        }
#pragma unroll
        for (int i = 0; i < k_b_iters; ++i) {
            const int bytes = (b_row_ok[i] && k_ok) ? 16 : 0;
            cp_async16(stage_base + b_dst_off[i], b_row_ptr[i] + k_off, bytes);
        }
    };

    const int num_kt = (k + k_bk - 1) >> 6;
#pragma unroll
    for (int s = 0; s < k_stages - 1; ++s) {
        if (s < num_kt) issue_stage(s, s);
        cp_async_commit();
    }

    int32_t acc[k_m_tiles][k_n_tiles][4];
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            acc[mt][nt][0] = 0;
            acc[mt][nt][1] = 0;
            acc[mt][nt][2] = 0;
            acc[mt][nt][3] = 0;
        }
    }

    // Flipping k_sub from 0 to 1 toggles chunk16 bit 1, which XORs the swizzled byte offset by 32.
    const int a_lane_row = lane & 15;
    const int a_lane_hi = lane >> 4;
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_hi = (lane >> 3) & 1;

    uint32_t a_ld_off[k_m_tiles];
    uint32_t b_ld_off[k_n_tiles / 2];
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        a_ld_off[mt] = swizzle_u4_byte_off(warp_m + mt * 16 + a_lane_row, a_lane_hi);
    }
#pragma unroll
    for (int np = 0; np < k_n_tiles / 2; ++np) {
        b_ld_off[np] = static_cast<uint32_t>(k_a_stage_bytes) +
                       swizzle_u4_byte_off(warp_n + np * 16 + b_lane_row, b_lane_hi);
    }

    int smem_read = 0;
    int smem_write = k_stages - 1;

    for (int kt = 0; kt < num_kt; ++kt) {
        cp_async_wait<k_stages - 2>();
        __syncthreads();

        const int next_kt = kt + (k_stages - 1);
        if (next_kt < num_kt) issue_stage(smem_write, next_kt);
        cp_async_commit();

        const uint32_t read_base = smem_base + static_cast<uint32_t>(smem_read * k_stage_bytes);

        uint32_t ra[2][4];
        uint32_t rb[2][k_n_tiles][2];
        ld_b_tile_raw<k_n_tiles>(read_base, 0u, b_ld_off, rb[0]);
        ldmatrix_x4(ra[0], read_base + a_ld_off[0]);
        ldmatrix_x4(ra[1], read_base + a_ld_off[1]);
        unpack_b_tile_in_place<k_n_tiles, k_sign_mag>(rb[0]);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t cur_xor = static_cast<uint32_t>(ks * 32);
            const uint32_t nxt_xor = 32u;
#pragma unroll
            for (int mt = 0; mt < k_m_tiles; ++mt) {
                const int cur_slot = mt & 1;
                if (ks == 0 && mt == k_m_tiles - 2) {
                    ld_b_tile_raw<k_n_tiles>(read_base, nxt_xor, b_ld_off, rb[1]);
                } else if (ks == 0 && mt == k_m_tiles - 1) {
                    unpack_b_tile_in_place<k_n_tiles, k_sign_mag>(rb[1]);
                }
                if ((mt & 1) == 0) {
#pragma unroll
                    for (int nt = 0; nt < k_n_tiles; ++nt) {
                        mma_m16n8k32_s8(acc[mt][nt], ra[cur_slot], rb[ks][nt]);
                    }
                } else {
#pragma unroll
                    for (int nt = k_n_tiles - 1; nt >= 0; --nt) {
                        mma_m16n8k32_s8(acc[mt][nt], ra[cur_slot], rb[ks][nt]);
                    }
                }
                if (mt + 2 < k_m_tiles) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[mt + 2] ^ cur_xor));
                } else if (ks == 0 && mt == k_m_tiles - 2) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[0] ^ nxt_xor));
                } else if (ks == 0 && mt == k_m_tiles - 1) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[1] ^ nxt_xor));
                }
            }
        }

        smem_read = (smem_read + 1 == k_stages) ? 0 : (smem_read + 1);
        smem_write = (smem_write + 1 == k_stages) ? 0 : (smem_write + 1);
    }

    cp_async_wait_all();
    __syncthreads();

    auto* smem_y = reinterpret_cast<uint16_t*>(smem_buf);
    const int gid = lane >> 2;
    const int gth = lane & 3;

    float sw_lo[k_n_tiles];
    float sw_hi[k_n_tiles];
#pragma unroll
    for (int nt = 0; nt < k_n_tiles; ++nt) {
        const int c0 = bn * k_bn + warp_n + nt * 8 + gth * 2;
        sw_lo[nt] = (c0 < n) ? __ldg(w_scales + c0) : 0.0f;
        sw_hi[nt] = (c0 + 1 < n) ? __ldg(w_scales + c0 + 1) : 0.0f;
    }

#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        const int lr0 = warp_m + mt * 16 + gid;
        const int lr1 = lr0 + 8;
        const int gr0 = bm * k_bm + lr0;
        const int gr1 = bm * k_bm + lr1;
        const float sx0 = (gr0 < m) ? __ldg(x_scales + gr0) : 0.0f;
        const float sx1 = (gr1 < m) ? __ldg(x_scales + gr1) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            const int lc0 = warp_n + nt * 8 + gth * 2;
            const uint32_t p0 =
                pack_bf16x2(static_cast<float>(acc[mt][nt][0]) * (sx0 * sw_lo[nt]),
                            static_cast<float>(acc[mt][nt][1]) * (sx0 * sw_hi[nt]));
            const uint32_t p1 =
                pack_bf16x2(static_cast<float>(acc[mt][nt][2]) * (sx1 * sw_lo[nt]),
                            static_cast<float>(acc[mt][nt][3]) * (sx1 * sw_hi[nt]));
            *reinterpret_cast<uint32_t*>(smem_y + lr0 * k_epi_stride + lc0) = p0;
            *reinterpret_cast<uint32_t*>(smem_y + lr1 * k_epi_stride + lc0) = p1;
        }
    }
    __syncthreads();

    const int row_base = bm * k_bm;
    const int col_base = bn * k_bn;
    const int valid_m = min(k_bm, m - row_base);
    const int valid_n = min(k_bn, n - col_base);
    if (valid_n == k_bn && (ldy & 7) == 0 &&
        (reinterpret_cast<std::uintptr_t>(y_bf16) & 15u) == 0u) {
        constexpr int k_vec_per_row = k_bn / 8;
        const int total_vecs = valid_m * k_vec_per_row;
        for (int idx = tid; idx < total_vecs; idx += k_threads) {
            const int r = idx / k_vec_per_row;
            const int c8 = idx - r * k_vec_per_row;
            const uint4 v = *reinterpret_cast<const uint4*>(smem_y + r * k_epi_stride + c8 * 8);
            *reinterpret_cast<uint4*>(y_bf16 + static_cast<std::size_t>(row_base + r) * ldy +
                                      col_base + c8 * 8) = v;
        }
    } else {
        const int total_elems = valid_m * valid_n;
        for (int idx = tid; idx < total_elems; idx += k_threads) {
            const int r = idx / valid_n;
            const int c = idx - r * valid_n;
            y_bf16[static_cast<std::size_t>(row_base + r) * ldy + col_base + c] =
                smem_y[r * k_epi_stride + c];
        }
    }
}



template <weights::DenseFormat Fmt>
struct S8tcRawTile {
    uint2 ql;
    uint32_t aux;
    uint32_t aux2;
    uint32_t s0_bits;
    uint32_t s1_bits;
    // Row-major IQ4_XS path: 4 packed qs bytes per row for the current 32-col subblock.
    uint32_t iq_qs0;
    uint32_t iq_qs1;
    float iq_dl0;
    float iq_dl1;
};

__device__ __forceinline__ float2 half2_bits_to_float2(uint32_t bits) {
    return __half22float2(__halves2half2(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)),
                                        __ushort_as_half(static_cast<unsigned short>(bits >> 16))));
}

// Loads the per-lane raw tile words for the fused kernel; returns zero for out-of-range tiles.
template <weights::DenseFormat Fmt>
__device__ __forceinline__ S8tcRawTile<Fmt> load_s8tc_raw(const uint8_t* __restrict__ tp,
                                                          int lane, int gid) {
    S8tcRawTile<Fmt> r{};
    if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* t = reinterpret_cast<const detail::S8tcTileQ4_K*>(tp);
        r.ql = t->ql[lane];
        r.s0_bits = *reinterpret_cast<const uint32_t*>(&t->dm[gid]);
        r.s1_bits = *reinterpret_cast<const uint32_t*>(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* t = reinterpret_cast<const detail::S8tcTileQ5_K*>(tp);
        r.ql = t->ql[lane];
        r.aux = static_cast<uint32_t>(t->qh[lane]);
        r.s0_bits = *reinterpret_cast<const uint32_t*>(&t->dm[gid]);
        r.s1_bits = *reinterpret_cast<const uint32_t*>(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* t = reinterpret_cast<const detail::S8tcTileQ6_K*>(tp);
        r.ql = t->ql[lane];
        r.aux = t->qh[lane];
        r.s0_bits = *reinterpret_cast<const uint32_t*>(&t->sc[gid]);
        r.s1_bits = *reinterpret_cast<const uint32_t*>(&t->sc[gid + 8]);
    }
    return r;
}

template <int k_bm, int k_bn, int k_bk, int k_wm, int k_wn, int k_stages, int k_min_ctas,
          weights::DenseFormat k_fmt, bool k_pair = false>
__global__ void __launch_bounds__(k_wm * k_wn * 32, k_min_ctas)
w8a8_gemm_bf16_s8tc_kernel(const uint8_t* __restrict__ x_i8, int ldx,
                           const uint8_t* __restrict__ w_tiles,
                           const float* __restrict__ x_scales,
                           const float* __restrict__ w_scales,
                           uint16_t* __restrict__ y_bf16, int ldy, int m, int n, int k,
                           const uint8_t* __restrict__ w_tiles2 = nullptr,
                           const float* __restrict__ w_scales2 = nullptr) {
    static_assert(k_bk == 64);
    static_assert(k_stages >= 2);
    static_assert((k_bm % (k_wm * 16)) == 0);
    static_assert((k_bn % (k_wn * 16)) == 0);

    constexpr int k_warps = k_wm * k_wn;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_warp_m = k_bm / k_wm;
    constexpr int k_warp_n = k_bn / k_wn;
    constexpr int k_m_tiles = k_warp_m / 16;
    constexpr int k_n_tiles = k_warp_n / 8;
    constexpr int k_a_stage_bytes = k_bm * k_bk;
    constexpr int k_b_one_bytes = k_bn * k_bk;
    constexpr int k_b_stage_bytes = k_b_one_bytes * (k_pair ? 2 : 1);
    constexpr int k_stage_bytes = k_a_stage_bytes + k_b_stage_bytes;
    constexpr int k_smem_bytes = k_stages * k_stage_bytes;
    constexpr int k_epi_stride = k_bn + 8;
    static_assert(k_bm * k_epi_stride * static_cast<int>(sizeof(uint16_t)) <= k_smem_bytes);
    static_assert(((k_bm * 4) % k_threads) == 0);
    static_assert(k_m_tiles >= 2);

    // Each s8tc tile (16 rows x 32 cols) has 4 word-tasks (row0/row1 x low/high 16 cols).
    constexpr int k_tasks_stage = k_bn / 2;
    static_assert((k_tasks_stage % k_warps) == 0);
    constexpr int k_word_tasks_per_warp = k_tasks_stage / k_warps;
    static_assert(k_word_tasks_per_warp == 1 || (k_word_tasks_per_warp % 4) == 0);
    constexpr int k_raw_tiles_per_warp =
        (k_word_tasks_per_warp >= 4) ? (k_word_tasks_per_warp / 4) : 1;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<k_fmt>();
    static_assert(k_tb > 0);
    constexpr int k_chunks_total = k_word_tasks_per_warp;
    constexpr int k_mma_steps = 2 * k_m_tiles;
    constexpr bool k_chunks_ge_steps = k_chunks_total >= k_mma_steps;
    constexpr int k_chunks_per_step = k_chunks_ge_steps ? (k_chunks_total / k_mma_steps) : 1;
    constexpr int k_steps_per_chunk = k_chunks_ge_steps ? 1 : (k_mma_steps / k_chunks_total);
    static_assert(k_chunks_ge_steps ? (k_chunks_total % k_mma_steps == 0)
                                    : (k_mma_steps % k_chunks_total == 0));

    extern __shared__ uint4 smem_raw[];
    auto* smem_buf = reinterpret_cast<uint8_t*>(smem_raw);

    const int grid_m = (m + k_bm - 1) / k_bm;
    const int grid_n = (n + k_bn - 1) / k_bn;
    const int blocks_in_group = k_group_m * grid_n;
    const int group_id = static_cast<int>(blockIdx.x) / blocks_in_group;
    const int first_m = group_id * k_group_m;
    const int group_size_m = min(grid_m - first_m, k_group_m);
    const int rem = static_cast<int>(blockIdx.x) - group_id * blocks_in_group;
    const int bm = first_m + (rem % group_size_m);
    const int bn = rem / group_size_m;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / k_wn) * k_warp_m;
    const int warp_n = (warp_id % k_wn) * k_warp_n;

    const uint32_t smem_base = smem_addr(smem_buf);

    constexpr int k_a_iters = (k_bm * 4) / k_threads;
    constexpr int k_rows_per_iter = k_threads / 4;

    const int cp_chunk = tid & 3;
    const int cp_row0 = tid >> 2;

    const uint8_t* a_row_ptr[k_a_iters];
    bool a_row_ok[k_a_iters];
    uint32_t a_dst_off[k_a_iters];
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int lr = cp_row0 + i * k_rows_per_iter;
        const int gr = bm * k_bm + lr;
        a_row_ok[i] = (gr < m);
        a_row_ptr[i] = x_i8 + (a_row_ok[i] ? (static_cast<std::size_t>(gr) * ldx) : 0u);
        a_dst_off[i] = swizzle_u4_byte_off(lr, cp_chunk);
    }

    auto issue_a = [&](int stage_idx, int kt) {
        const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * k_stage_bytes);
        const int k_col = kt * k_bk + cp_chunk * 16;
        const bool k_ok = (k_col < k);
        const int k_off = k_ok ? k_col : 0;
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int bytes = (a_row_ok[i] && k_ok) ? 16 : 0;
            cp_async16(stage_base + a_dst_off[i], a_row_ptr[i] + k_off, bytes);
        }
    };

    const int n_blks = k >> 5;
    const int n_row_tiles = (n + 15) >> 4;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int b_tile_row0 = bn * (k_bn / 16);
    const int b_row0 = bn * k_bn;

    // Prefetch raw s8tc tile words for one B stage (issued before MMA to hide latency).
    auto load_b_raw = [&](const uint8_t* wt, S8tcRawTile<k_fmt> (&raw)[k_raw_tiles_per_warp],
                          int kt) {
        const int blk_k0 = kt * 2;
#pragma unroll
        for (int j = 0; j < k_raw_tiles_per_warp; ++j) {
            const int tile_in_stage = (k_word_tasks_per_warp >= 4)
                                          ? (warp_id * k_raw_tiles_per_warp + j)
                                          : (warp_id >> 2);
            const int trow_local = tile_in_stage >> 1;
            const int blk_local = tile_in_stage & 1;
            if constexpr (k_fmt == weights::DenseFormat::iq4_xs) {
                const int gr0 = b_row0 + trow_local * 16 + gid;
                const int gr1 = gr0 + 8;
                const int sb = blk_k0 + blk_local;
                const int blocks_per_row = k >> 8;
                const int block_idx = sb >> 3;
                const int ib = sb & 7;
                S8tcRawTile<k_fmt> out{};
                auto load_row = [&](int gr, uint32_t& qs, float& dl) {
                    if (gr < n) {
                        const std::uint8_t* p =
                            wt +
                            (static_cast<std::size_t>(gr) * blocks_per_row + block_idx) *
                                sizeof(BlockIQ4_XS);
                        const float d = quant_f16_to_f32(load_u16_unaligned(p));
                        const uint32_t scales_l = load_u32_unaligned(p + 4);
                        const uint16_t scales_h = load_u16_unaligned(p + 2);
                        const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0x0Fu) |
                                                        (((scales_h >> (2 * ib)) & 3u) << 4));
                        dl = d * static_cast<float>(ls - 32);
                        qs = load_u32_unaligned(p + 8 + ib * 16 + gth * 4);
                    }
                };
                load_row(gr0, out.iq_qs0, out.iq_dl0);
                load_row(gr1, out.iq_qs1, out.iq_dl1);
                raw[j] = out;
            } else {
                const int trow_global = b_tile_row0 + trow_local;
                if (trow_global < n_row_tiles) {
                    const std::size_t tile_off =
                        (static_cast<std::size_t>(trow_global) * n_blks + blk_k0 + blk_local) * k_tb;
                    raw[j] = load_s8tc_raw<k_fmt>(wt + tile_off, lane, gid);
                } else {
                    raw[j] = S8tcRawTile<k_fmt>{};
                }
            }
        }
    };

    // Per-row inverse int8 scales only depend on (bn, warp, lane): hoist out of the K loop.
    // Out-of-range rows get inv=0, which makes every decoded byte zero without a branch.
    float tile_inv0[k_raw_tiles_per_warp];
    float tile_inv1[k_raw_tiles_per_warp];
    float tile_inv0_u[k_pair ? k_raw_tiles_per_warp : 1];
    float tile_inv1_u[k_pair ? k_raw_tiles_per_warp : 1];
#pragma unroll
    for (int j = 0; j < k_raw_tiles_per_warp; ++j) {
        const int tile_in_stage = (k_word_tasks_per_warp >= 4)
                                      ? (warp_id * k_raw_tiles_per_warp + j)
                                      : (warp_id >> 2);
        const int trow_local = tile_in_stage >> 1;
        const int gr0 = b_row0 + trow_local * 16 + gid;
        const int gr1 = gr0 + 8;
        const float s0 = (gr0 < n) ? __ldg(w_scales + gr0) : 0.0f;
        const float s1 = (gr1 < n) ? __ldg(w_scales + gr1) : 0.0f;
        tile_inv0[j] = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
        tile_inv1[j] = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
        if constexpr (k_pair) {
            const float u0 = (gr0 < n) ? __ldg(w_scales2 + gr0) : 0.0f;
            const float u1 = (gr1 < n) ? __ldg(w_scales2 + gr1) : 0.0f;
            tile_inv0_u[j] = (u0 > 0.0f) ? (1.0f / u0) : 0.0f;
            tile_inv1_u[j] = (u1 > 0.0f) ? (1.0f / u1) : 0.0f;
        }
    }

    // Per-task smem byte offsets are invariant across K: precompute once per block.
    uint32_t chunk_off[k_chunks_total];
#pragma unroll
    for (int c = 0; c < k_chunks_total; ++c) {
        const int j = (k_word_tasks_per_warp >= 4) ? (c >> 2) : 0;
        const int q = (k_word_tasks_per_warp >= 4) ? (c & 3) : (warp_id & 3);
        const int tile_in_stage = (k_word_tasks_per_warp >= 4)
                                      ? (warp_id * k_raw_tiles_per_warp + j)
                                      : (warp_id >> 2);
        const int trow_local = tile_in_stage >> 1;
        const int blk_local = tile_in_stage & 1;
        const bool row1 = (q & 2) != 0;
        const bool hi = (q & 1) != 0;
        const int lr = trow_local * 16 + gid + (row1 ? 8 : 0);
        const int cc = blk_local * 2 + (hi ? 1 : 0);
        chunk_off[c] = swizzle_u4_byte_off(lr, cc) + gth * 4;
    }

    // Decode one 4-value word-task (tile j, q: 0=row0 low,1=row0 high,2=row1 low,3=row1 high)
    // from prefetched raw words and store it at the precomputed SMEM offset.
    auto decode_chunk_into = [&](const S8tcRawTile<k_fmt>& r, int j, int q, uint32_t off,
                                 uint8_t* dst_base, const float* tinv0, const float* tinv1) {
        const bool row1 = (q & 2) != 0;
        const bool hi = (q & 1) != 0;
        uint32_t word = 0u;
        float dw = 0.0f;
        float dm = 0.0f;
        if constexpr (k_fmt == weights::DenseFormat::iq4_xs) {
            const uint32_t qs = row1 ? r.iq_qs1 : r.iq_qs0;
            const float dl = row1 ? r.iq_dl1 : r.iq_dl0;
            const float inv = row1 ? tinv1[j] : tinv0[j];
            const uint32_t nib_shift = hi ? 4u : 0u;
            const uint32_t sel = (qs >> nib_shift) & 0x0F0F0F0Fu;
            const uint32_t lut = static_cast<uint32_t>(iq4nl_decode4_nibbles(sel));
            uint32_t pk[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float f = dl * static_cast<float>(
                                         static_cast<int8_t>((lut >> (8 * k)) & 0xFFu));
                pk[k] = __float_as_uint(fmaf(f, inv, 12582912.0f));
            }
            const uint32_t lo = __byte_perm(pk[0], pk[1], 0x0040u);
            const uint32_t hi2 = __byte_perm(pk[2], pk[3], 0x0040u);
            *reinterpret_cast<uint32_t*>(dst_base + off) = __byte_perm(lo, hi2, 0x5410u);
        } else {
        if constexpr (k_fmt == weights::DenseFormat::q4_k) {
            const uint32_t bits = row1 ? r.ql.y : r.ql.x;
            word = hi ? ((bits >> 4) & 0x0F0F0F0Fu) : (bits & 0x0F0F0F0Fu);
            const float2 f = half2_bits_to_float2(row1 ? r.s1_bits : r.s0_bits);
            dw = f.x;
            dm = f.y;
        } else if constexpr (k_fmt == weights::DenseFormat::q5_k) {
            const uint32_t qh16 = r.aux;
            const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
            const uint32_t bits = row1 ? r.ql.y : r.ql.x;
            const uint32_t lo = hi ? ((bits >> 4) & 0x0F0F0F0Fu) : (bits & 0x0F0F0F0Fu);
            const int sh = 4 - (hi ? 1 : 0) - (row1 ? 2 : 0);
            word = lo | ((q32 << sh) & 0x10101010u);
            const float2 f = half2_bits_to_float2(row1 ? r.s1_bits : r.s0_bits);
            dw = f.x;
            dm = f.y;
        } else if constexpr (k_fmt == weights::DenseFormat::q6_k) {
            const uint32_t qh = r.aux;
            const uint32_t bits = row1 ? r.ql.y : r.ql.x;
            const uint32_t lo = hi ? ((bits >> 4) & 0x0F0F0F0Fu) : (bits & 0x0F0F0F0Fu);
            uint32_t qpart;
            if (!row1 && !hi) {
                qpart = (qh << 4) & 0x30303030u;
            } else if (!row1 && hi) {
                qpart = (qh << 2) & 0x30303030u;
            } else if (row1 && !hi) {
                qpart = qh & 0x30303030u;
            } else {
                qpart = (qh >> 2) & 0x30303030u;
            }
            word = static_cast<uint32_t>(__vsub4(static_cast<int>(lo | qpart), 0x20202020));
            const float2 f = half2_bits_to_float2(row1 ? r.s1_bits : r.s0_bits);
            dw = f.x;
            dm = f.y;
        }
        const float inv = row1 ? tinv1[j] : tinv0[j];
        uint32_t pk[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float f;
            if constexpr (k_fmt == weights::DenseFormat::q6_k) {
                const uint32_t b = __byte_perm(word, 0u, 0x4440u + k);
                const int32_t sb = static_cast<int8_t>(static_cast<uint8_t>(b));
                const float bf = __uint_as_float(0x4B400000u + static_cast<uint32_t>(sb)) -
                                 12582912.0f;
                f = (hi ? dm : dw) * bf;
            } else {
                // PRMT places byte k into the low byte of 0x4B400000 in one instruction.
                const uint32_t magic = __byte_perm(word, 0x4B400000u, 0x7640u + k);
                const float bf = __uint_as_float(magic) - 12582912.0f;
                f = fmaf(dw, bf, -dm);
            }
            // Magic-number round: fmaf(f, inv, 1.5*2^23) places the signed int8 in the low byte.
            pk[k] = __float_as_uint(fmaf(f, inv, 12582912.0f));
        }
        const uint32_t lo = __byte_perm(pk[0], pk[1], 0x0040u);
        const uint32_t hi2 = __byte_perm(pk[2], pk[3], 0x0040u);
        *reinterpret_cast<uint32_t*>(dst_base + off) = __byte_perm(lo, hi2, 0x5410u);
        }
    };

    const int num_kt = (k + k_bk - 1) >> 6;
    S8tcRawTile<k_fmt> init_raw[k_raw_tiles_per_warp];
#pragma unroll
    for (int s = 0; s < k_stages - 1; ++s) {
        if (s < num_kt) {
            issue_a(s, s);
            load_b_raw(w_tiles, init_raw, s);
            uint8_t* dst = smem_buf + static_cast<std::size_t>(s) * k_stage_bytes + k_a_stage_bytes;
#pragma unroll
            for (int chunk = 0; chunk < k_chunks_total; ++chunk) {
                const int j = (k_word_tasks_per_warp >= 4) ? (chunk >> 2) : 0;
                const int q = (k_word_tasks_per_warp >= 4) ? (chunk & 3) : (warp_id & 3);
                decode_chunk_into(init_raw[j], j, q, chunk_off[chunk], dst, tile_inv0, tile_inv1);
            }
            if constexpr (k_pair) {
                S8tcRawTile<k_fmt> init_raw_u[k_raw_tiles_per_warp];
                load_b_raw(w_tiles2, init_raw_u, s);
#pragma unroll
                for (int chunk = 0; chunk < k_chunks_total; ++chunk) {
                    const int j = (k_word_tasks_per_warp >= 4) ? (chunk >> 2) : 0;
                    const int q = (k_word_tasks_per_warp >= 4) ? (chunk & 3) : (warp_id & 3);
                    decode_chunk_into(init_raw_u[j], j, q, chunk_off[chunk],
                                      dst + k_b_one_bytes, tile_inv0_u, tile_inv1_u);
                }
            }
        }
        cp_async_commit();
    }

    constexpr int k_acc_ops = k_pair ? 2 : 1;
    int32_t acc[k_acc_ops][k_m_tiles][k_n_tiles][4];
#pragma unroll
    for (int op = 0; op < k_acc_ops; ++op) {
#pragma unroll
        for (int mt = 0; mt < k_m_tiles; ++mt) {
#pragma unroll
            for (int nt = 0; nt < k_n_tiles; ++nt) {
                acc[op][mt][nt][0] = 0;
                acc[op][mt][nt][1] = 0;
                acc[op][mt][nt][2] = 0;
                acc[op][mt][nt][3] = 0;
            }
        }
    }

    const int a_lane_row = lane & 15;
    const int a_lane_hi = lane >> 4;
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_hi = (lane >> 3) & 1;

    uint32_t a_ld_off[k_m_tiles];
    uint32_t b_ld_off[k_n_tiles / 2];
    uint32_t b_ld_off_u[k_pair ? (k_n_tiles / 2) : 1];
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        a_ld_off[mt] = swizzle_u4_byte_off(warp_m + mt * 16 + a_lane_row, a_lane_hi);
    }
#pragma unroll
    for (int np = 0; np < k_n_tiles / 2; ++np) {
        const uint32_t off = swizzle_u4_byte_off(warp_n + np * 16 + b_lane_row, b_lane_hi);
        b_ld_off[np] = static_cast<uint32_t>(k_a_stage_bytes) + off;
        if constexpr (k_pair) {
            b_ld_off_u[np] = static_cast<uint32_t>(k_a_stage_bytes + k_b_one_bytes) + off;
        }
    }

    int smem_read = 0;
    int smem_write = k_stages - 1;

    for (int kt = 0; kt < num_kt; ++kt) {
        cp_async_wait<k_stages - 2>();
        __syncthreads();

        const int next_kt = kt + (k_stages - 1);
        const int produce_kt = min(next_kt, num_kt - 1);
        issue_a(smem_write, produce_kt);
        cp_async_commit();

        S8tcRawTile<k_fmt> raw_b[k_raw_tiles_per_warp];
        S8tcRawTile<k_fmt> raw_bu[k_pair ? k_raw_tiles_per_warp : 1];
        load_b_raw(w_tiles, raw_b, produce_kt);
        if constexpr (k_pair) load_b_raw(w_tiles2, raw_bu, produce_kt);
        uint8_t* decode_dst =
            smem_buf + static_cast<std::size_t>(smem_write) * k_stage_bytes + k_a_stage_bytes;

        const uint32_t read_base = smem_base + static_cast<uint32_t>(smem_read * k_stage_bytes);

        uint32_t ra[2][4];
        uint32_t rb[2][k_n_tiles][2];
        uint32_t rbu[2][k_n_tiles][2];
        ld_b_tile_raw<k_n_tiles>(read_base, 0u, b_ld_off, rb[0]);
        if constexpr (k_pair) ld_b_tile_raw<k_n_tiles>(read_base, 0u, b_ld_off_u, rbu[0]);
        ldmatrix_x4(ra[0], read_base + a_ld_off[0]);
        ldmatrix_x4(ra[1], read_base + a_ld_off[1]);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t cur_xor = static_cast<uint32_t>(ks * 32);
            const uint32_t nxt_xor = 32u;
#pragma unroll
            for (int mt = 0; mt < k_m_tiles; ++mt) {
                const int cur_slot = mt & 1;
                if (ks == 0 && mt == k_m_tiles - 2) {
                    ld_b_tile_raw<k_n_tiles>(read_base, nxt_xor, b_ld_off, rb[1]);
                    if constexpr (k_pair) {
                        ld_b_tile_raw<k_n_tiles>(read_base, nxt_xor, b_ld_off_u, rbu[1]);
                    }
                }
                if ((mt & 1) == 0) {
#pragma unroll
                    for (int nt = 0; nt < k_n_tiles; ++nt) {
                        mma_m16n8k32_s8(acc[0][mt][nt], ra[cur_slot], rb[ks][nt]);
                        if constexpr (k_pair) {
                            mma_m16n8k32_s8(acc[1][mt][nt], ra[cur_slot], rbu[ks][nt]);
                        }
                    }
                } else {
#pragma unroll
                    for (int nt = k_n_tiles - 1; nt >= 0; --nt) {
                        mma_m16n8k32_s8(acc[0][mt][nt], ra[cur_slot], rb[ks][nt]);
                        if constexpr (k_pair) {
                            mma_m16n8k32_s8(acc[1][mt][nt], ra[cur_slot], rbu[ks][nt]);
                        }
                    }
                }
                if (mt + 2 < k_m_tiles) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[mt + 2] ^ cur_xor));
                } else if (ks == 0 && mt == k_m_tiles - 2) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[0] ^ nxt_xor));
                } else if (ks == 0 && mt == k_m_tiles - 1) {
                    ldmatrix_x4(ra[cur_slot], read_base + (a_ld_off[1] ^ nxt_xor));
                }
                {
                    const int step = ks * k_m_tiles + mt;
                    if constexpr (k_chunks_ge_steps) {
#pragma unroll
                        for (int c = 0; c < k_chunks_per_step; ++c) {
                            const int chunk = step * k_chunks_per_step + c;
                            const int j = (k_word_tasks_per_warp >= 4) ? (chunk >> 2) : 0;
                            const int q = (k_word_tasks_per_warp >= 4) ? (chunk & 3)
                                                                       : (warp_id & 3);
                            decode_chunk_into(raw_b[j], j, q, chunk_off[chunk], decode_dst,
                                              tile_inv0, tile_inv1);
                            if constexpr (k_pair) {
                                decode_chunk_into(raw_bu[j], j, q, chunk_off[chunk],
                                                  decode_dst + k_b_one_bytes, tile_inv0_u,
                                                  tile_inv1_u);
                            }
                        }
                    } else if ((step % k_steps_per_chunk) == k_steps_per_chunk - 1) {
                        const int chunk = step / k_steps_per_chunk;
                        const int j = (k_word_tasks_per_warp >= 4) ? (chunk >> 2) : 0;
                        const int q = (k_word_tasks_per_warp >= 4) ? (chunk & 3) : (warp_id & 3);
                        decode_chunk_into(raw_b[j], j, q, chunk_off[chunk], decode_dst,
                                          tile_inv0, tile_inv1);
                        if constexpr (k_pair) {
                            decode_chunk_into(raw_bu[j], j, q, chunk_off[chunk],
                                              decode_dst + k_b_one_bytes, tile_inv0_u,
                                              tile_inv1_u);
                        }
                    }
                }
            }
        }

        smem_read = (smem_read + 1 == k_stages) ? 0 : (smem_read + 1);
        smem_write = (smem_write + 1 == k_stages) ? 0 : (smem_write + 1);
    }

    cp_async_wait_all();
    __syncthreads();

    auto* smem_y = reinterpret_cast<uint16_t*>(smem_buf);
    const int gid_e = lane >> 2;
    const int gth_e = lane & 3;

    float sw_lo[k_n_tiles];
    float sw_hi[k_n_tiles];
    float sw_lo_u[k_pair ? k_n_tiles : 1];
    float sw_hi_u[k_pair ? k_n_tiles : 1];
#pragma unroll
    for (int nt = 0; nt < k_n_tiles; ++nt) {
        const int c0 = bn * k_bn + warp_n + nt * 8 + gth_e * 2;
        sw_lo[nt] = (c0 < n) ? __ldg(w_scales + c0) : 0.0f;
        sw_hi[nt] = (c0 + 1 < n) ? __ldg(w_scales + c0 + 1) : 0.0f;
        if constexpr (k_pair) {
            sw_lo_u[nt] = (c0 < n) ? __ldg(w_scales2 + c0) : 0.0f;
            sw_hi_u[nt] = (c0 + 1 < n) ? __ldg(w_scales2 + c0 + 1) : 0.0f;
        }
    }

#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        const int lr0 = warp_m + mt * 16 + gid_e;
        const int lr1 = lr0 + 8;
        const int gr0 = bm * k_bm + lr0;
        const int gr1 = bm * k_bm + lr1;
        const float sx0 = (gr0 < m) ? __ldg(x_scales + gr0) : 0.0f;
        const float sx1 = (gr1 < m) ? __ldg(x_scales + gr1) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            const int lc0 = warp_n + nt * 8 + gth_e * 2;
            float y00 = static_cast<float>(acc[0][mt][nt][0]) * (sx0 * sw_lo[nt]);
            float y01 = static_cast<float>(acc[0][mt][nt][1]) * (sx0 * sw_hi[nt]);
            float y10 = static_cast<float>(acc[0][mt][nt][2]) * (sx1 * sw_lo[nt]);
            float y11 = static_cast<float>(acc[0][mt][nt][3]) * (sx1 * sw_hi[nt]);
            if constexpr (k_pair) {
                const float u00 = static_cast<float>(acc[1][mt][nt][0]) * (sx0 * sw_lo_u[nt]);
                const float u01 = static_cast<float>(acc[1][mt][nt][1]) * (sx0 * sw_hi_u[nt]);
                const float u10 = static_cast<float>(acc[1][mt][nt][2]) * (sx1 * sw_lo_u[nt]);
                const float u11 = static_cast<float>(acc[1][mt][nt][3]) * (sx1 * sw_hi_u[nt]);
                y00 = (y00 / (1.0f + __expf(-y00))) * u00;
                y01 = (y01 / (1.0f + __expf(-y01))) * u01;
                y10 = (y10 / (1.0f + __expf(-y10))) * u10;
                y11 = (y11 / (1.0f + __expf(-y11))) * u11;
            }
            const uint32_t p0 = pack_bf16x2(y00, y01);
            const uint32_t p1 = pack_bf16x2(y10, y11);
            *reinterpret_cast<uint32_t*>(smem_y + lr0 * k_epi_stride + lc0) = p0;
            *reinterpret_cast<uint32_t*>(smem_y + lr1 * k_epi_stride + lc0) = p1;
        }
    }
    __syncthreads();

    const int row_base = bm * k_bm;
    const int col_base = bn * k_bn;
    const int valid_m = min(k_bm, m - row_base);
    const int valid_n = min(k_bn, n - col_base);
    if (valid_n == k_bn && (ldy & 7) == 0 &&
        (reinterpret_cast<std::uintptr_t>(y_bf16) & 15u) == 0u) {
        constexpr int k_vec_per_row = k_bn / 8;
        const int total_vecs = valid_m * k_vec_per_row;
        for (int idx = tid; idx < total_vecs; idx += k_threads) {
            const int r = idx / k_vec_per_row;
            const int c8 = idx - r * k_vec_per_row;
            const uint4 v = *reinterpret_cast<const uint4*>(smem_y + r * k_epi_stride + c8 * 8);
            *reinterpret_cast<uint4*>(y_bf16 + static_cast<std::size_t>(row_base + r) * ldy +
                                      col_base + c8 * 8) = v;
        }
    } else {
        const int total_elems = valid_m * valid_n;
        for (int idx = tid; idx < total_elems; idx += k_threads) {
            const int r = idx / valid_n;
            const int c = idx - r * valid_n;
            y_bf16[static_cast<std::size_t>(row_base + r) * ldy + col_base + c] =
                smem_y[r * k_epi_stride + c];
        }
    }
}

template <int k_bm, int k_bn, int k_bk, int k_wm, int k_wn, int k_stages, int k_min_ctas,
          bool k_sign_mag>
void launch_w8a8_cfg(int ctas, const uint8_t* x, const uint8_t* w, uint16_t* y,
                     const W8A8Gemm& args, Stream stream) {
    constexpr int k_smem_bytes = k_stages * (k_bm + k_bn) * k_bk;
    constexpr int k_threads = k_wm * k_wn * 32;
    auto fn = w8a8_gemm_bf16_kernel<k_bm, k_bn, k_bk, k_wm, k_wn, k_stages, k_min_ctas, k_sign_mag>;
    if constexpr (k_smem_bytes > 32768) {
        set_dynamic_smem_once(fn, k_smem_bytes);
    }
    fn<<<static_cast<unsigned>(ctas), k_threads, k_smem_bytes, stream>>>(
        x, args.ldx, w, args.ldw, args.x_scales, args.w_scales, y, args.ldy, args.m, args.n,
        args.k);
}

template <bool k_sign_mag>
void launch_w8a8_gemm(const W8A8Gemm& args, const gpu::Facts& facts, Stream stream) {
    const auto* x = static_cast<const uint8_t*>(args.x_i8);
    const auto* w = static_cast<const uint8_t*>(args.w_i8);
    auto* y = static_cast<uint16_t*>(args.y_bf16);

    const int sms = facts.sms > 0 ? facts.sms : 80;
    const int ctas_128x128 = ((args.m + 127) / 128) * ((args.n + 127) / 128);
    const int ctas_128x64 = ((args.m + 127) / 128) * ((args.n + 63) / 64);

    if (args.m >= 128 && args.n >= 128 && ctas_128x128 >= sms) {
        launch_w8a8_cfg<128, 128, 64, 2, 4, 3, 2, k_sign_mag>(ctas_128x128, x, w, y, args, stream);
    } else if (args.m >= 128 && ctas_128x64 >= sms) {
        launch_w8a8_cfg<128, 64, 64, 4, 2, 4, 2, k_sign_mag>(ctas_128x64, x, w, y, args, stream);
    } else {
        const int ctas_64x64 = ((args.m + 63) / 64) * ((args.n + 63) / 64);
        launch_w8a8_cfg<64, 64, 64, 2, 2, 4, 3, k_sign_mag>(ctas_64x64, x, w, y, args, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}


template <int k_bm, int k_bn, int k_bk, int k_wm, int k_wn, int k_stages, int k_min_ctas,
          weights::DenseFormat k_fmt>
void launch_w8a8_s8tc_cfg(int ctas, const uint8_t* x, const uint8_t* w_tiles, uint16_t* y,
                          const W8A8GemmS8tc& args, Stream stream) {
    constexpr int k_smem_bytes = k_stages * (k_bm + k_bn) * k_bk;
    constexpr int k_threads = k_wm * k_wn * 32;
    auto fn =
        w8a8_gemm_bf16_s8tc_kernel<k_bm, k_bn, k_bk, k_wm, k_wn, k_stages, k_min_ctas, k_fmt>;
    if constexpr (k_smem_bytes > 32768) {
        set_dynamic_smem_once(fn, k_smem_bytes);
    }
    fn<<<static_cast<unsigned>(ctas), k_threads, k_smem_bytes, stream>>>(
        x, args.ldx, w_tiles, args.x_scales, args.w->int8_row_scales, y, args.ldy, args.m,
        args.w->rows, args.w->cols, nullptr, nullptr);
}

template <weights::DenseFormat k_fmt>
void launch_w8a8_gemm_s8tc_fmt(const W8A8GemmS8tc& args, const gpu::Facts& facts,
                               Stream stream) {
    const auto* x = static_cast<const uint8_t*>(args.x_i8);
    const auto* w = static_cast<const uint8_t*>(args.w->data);
    auto* y = static_cast<uint16_t*>(args.y_bf16);
    const int m = args.m;
    const int n = args.w->rows;
    const int sms = facts.sms > 0 ? facts.sms : 80;

    // Estimate relative kernel time from wave fill: area is normalized to a 256x128 block.
    auto wave_cost = [&](int bm, int bn, int ctas_per_sm, double eff) {
        const int gm = (m + bm - 1) / bm;
        const int gn = (n + bn - 1) / bn;
        const int ctas = gm * gn;
        const int cap = sms * ctas_per_sm;
        const int full = ctas / cap;
        const int rem = ctas - full * cap;
        const double area =
            static_cast<double>(bm) * bn / (256.0 * 128.0);
        double t = static_cast<double>(full) * (area * ctas_per_sm);
        if (rem > 0) {
            const int per_sm = (rem + sms - 1) / sms;
            t += area * per_sm;
        }
        return t * eff;
    };
    const double c256x128 = wave_cost(256, 128, 1, 1.00);
    const double c256x64 = wave_cost(256, 64, 2, 1.10);
    const double c128x128 = wave_cost(128, 128, 2, 1.18);
    const double c128x64 = wave_cost(128, 64, 2, 1.18);
    const double c64x64 = wave_cost(64, 64, 2, 1.20);

    const int ctas_256x128 = ((m + 255) / 256) * ((n + 127) / 128);
    const int ctas_256x64 = ((m + 255) / 256) * ((n + 63) / 64);
    const int ctas_128x128 = ((m + 127) / 128) * ((n + 127) / 128);
    const int ctas_128x64 = ((m + 127) / 128) * ((n + 63) / 64);
    const int ctas_64x64 = ((m + 63) / 64) * ((n + 63) / 64);

    if (c256x128 <= c256x64 && c256x128 <= c128x128 && c256x128 <= c128x64 &&
        c256x128 <= c64x64) {
        launch_w8a8_s8tc_cfg<256, 128, 64, 4, 4, 3, 1, k_fmt>(ctas_256x128, x, w, y, args, stream);
    } else if (c256x64 <= c128x128 && c256x64 <= c128x64 && c256x64 <= c64x64) {
        launch_w8a8_s8tc_cfg<256, 64, 64, 2, 4, 2, 2, k_fmt>(ctas_256x64, x, w, y, args, stream);
    } else if (c128x128 <= c128x64 && c128x128 <= c64x64) {
        launch_w8a8_s8tc_cfg<128, 128, 64, 2, 4, 3, 2, k_fmt>(ctas_128x128, x, w, y, args, stream);
    } else if (c128x64 <= c64x64) {
        launch_w8a8_s8tc_cfg<128, 64, 64, 4, 2, 4, 2, k_fmt>(ctas_128x64, x, w, y, args, stream);
    } else {
        launch_w8a8_s8tc_cfg<64, 64, 64, 2, 2, 4, 3, k_fmt>(ctas_64x64, x, w, y, args, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int k_bm, int k_bn, int k_bk, int k_wm, int k_wn, int k_stages, int k_min_ctas,
          weights::DenseFormat k_fmt>
void launch_w8a8_pair_cfg(int ctas, const uint8_t* x, const uint8_t* w_gate,
                          const uint8_t* w_up, uint16_t* y, const W8A8GemmGateUp& args,
                          Stream stream) {
    constexpr int k_smem_bytes = k_stages * (k_bm + 2 * k_bn) * k_bk;
    constexpr int k_threads = k_wm * k_wn * 32;
    auto fn = w8a8_gemm_bf16_s8tc_kernel<k_bm, k_bn, k_bk, k_wm, k_wn, k_stages, k_min_ctas,
                                         k_fmt, true>;
    if constexpr (k_smem_bytes > 32768) {
        set_dynamic_smem_once(fn, k_smem_bytes);
    }
    fn<<<static_cast<unsigned>(ctas), k_threads, k_smem_bytes, stream>>>(
        x, args.ldx, w_gate, args.x_scales, args.gate->int8_row_scales, y, args.ldy, args.m,
        args.gate->rows, args.gate->cols, w_up, args.up->int8_row_scales);
}

bool s8tc_w8a8_format_supported(weights::DenseFormat fmt) noexcept {
    switch (fmt) {
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
            return true;
        default:
            return false;
    }
}

}  // namespace

bool supports_w8a8_gemm(int m, int n, int k, int ldx, int ldw, int ldy,
                        const gpu::Facts& facts) noexcept {
    return facts.cc_major >= 8 && m > 0 && n > 0 && k >= 32 && (k % 32) == 0 && ldx >= k &&
           (ldx % 16) == 0 && ldw >= k && (ldw % 16) == 0 && ldy >= n;
}

void w8a8_gemm(const W8A8Gemm& args, const gpu::Facts& facts, Stream stream) {
    if (args.m == 0 || args.n == 0) return;
    SEPPIA_CHECK(supports_w8a8_gemm(args.m, args.n, args.k, args.ldx, args.ldw, args.ldy, facts),
                 "dense::w8a8_gemm: invalid shape or arch");
    SEPPIA_CHECK(args.x_i8 != nullptr && args.w_i8 != nullptr && args.x_scales != nullptr &&
                     args.w_scales != nullptr && args.y_bf16 != nullptr,
                 "dense::w8a8_gemm: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(args.x_i8) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(args.w_i8) & 15u) == 0u,
                 "dense::w8a8_gemm: x_i8 and w_i8 must be 16-byte aligned");
    if (args.w_sign_mag) {
        launch_w8a8_gemm<true>(args, facts, stream);
    } else {
        launch_w8a8_gemm<false>(args, facts, stream);
    }
}

bool supports_w8a8_gemm_s8tc(const weights::Dense& w, int m, int ldy,
                             const gpu::Facts& facts) noexcept {
    if (facts.cc_major < 8 || m <= 0 || w.data == nullptr || w.rows <= 0 || w.cols < 64 ||
        (w.cols % 64) != 0 || ldy < w.rows ||
        (reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u) {
        return false;
    }
    if (w.format == weights::DenseFormat::iq4_xs) {
        return w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
               w.int8_row_scales != nullptr && (w.cols % 256) == 0;
    }
    if (w.layout != weights::DenseLayout::s8tc_16x32 || w.row_map != nullptr ||
        w.int8_row_scales == nullptr) {
        return false;
    }
    return s8tc_w8a8_format_supported(w.format);
}

void w8a8_gemm_s8tc(const W8A8GemmS8tc& args, const gpu::Facts& facts, Stream stream) {
    if (args.m == 0 || args.w == nullptr || args.w->rows == 0) return;
    SEPPIA_CHECK(supports_w8a8_gemm_s8tc(*args.w, args.m, args.ldy, facts),
                 "dense::w8a8_gemm_s8tc: invalid descriptor or shape");
    SEPPIA_CHECK(args.x_i8 != nullptr && args.x_scales != nullptr && args.y_bf16 != nullptr,
                 "dense::w8a8_gemm_s8tc: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(args.x_i8) & 15u) == 0u,
                 "dense::w8a8_gemm_s8tc: x_i8 must be 16-byte aligned");
    switch (args.w->format) {
        case weights::DenseFormat::q4_k:
            launch_w8a8_gemm_s8tc_fmt<weights::DenseFormat::q4_k>(args, facts, stream);
            break;
        case weights::DenseFormat::q5_k:
            launch_w8a8_gemm_s8tc_fmt<weights::DenseFormat::q5_k>(args, facts, stream);
            break;
        case weights::DenseFormat::q6_k:
            launch_w8a8_gemm_s8tc_fmt<weights::DenseFormat::q6_k>(args, facts, stream);
            break;
        case weights::DenseFormat::iq4_xs:
            launch_w8a8_gemm_s8tc_fmt<weights::DenseFormat::iq4_xs>(args, facts, stream);
            break;
        default:
            SEPPIA_CHECK(false, "dense::w8a8_gemm_s8tc: unsupported format");
    }
}

bool supports_w8a8_gemm_gate_up(const weights::Dense& gate, const weights::Dense& up, int m,
                                int ldy, const gpu::Facts& facts) noexcept {
    if (facts.cc_major < 8 || m <= 0 || gate.format != weights::DenseFormat::iq4_xs ||
        up.format != weights::DenseFormat::iq4_xs ||
        gate.layout != weights::DenseLayout::row_major ||
        up.layout != weights::DenseLayout::row_major || gate.row_map != nullptr ||
        up.row_map != nullptr || gate.data == nullptr || up.data == nullptr ||
        gate.int8_row_scales == nullptr || up.int8_row_scales == nullptr ||
        gate.rows != up.rows || gate.cols != up.cols || gate.rows <= 0 || gate.cols < 256 ||
        (gate.cols % 256) != 0 || ldy < gate.rows) {
        return false;
    }
    return (reinterpret_cast<std::uintptr_t>(gate.data) & 15u) == 0u &&
           (reinterpret_cast<std::uintptr_t>(up.data) & 15u) == 0u;
}

void w8a8_gemm_gate_up(const W8A8GemmGateUp& args, const gpu::Facts& facts, Stream stream) {
    SEPPIA_CHECK(args.m > 0 && args.gate != nullptr && args.up != nullptr,
                 "dense::w8a8_gemm_gate_up: invalid arguments");
    SEPPIA_CHECK(supports_w8a8_gemm_gate_up(*args.gate, *args.up, args.m, args.ldy, facts),
                 "dense::w8a8_gemm_gate_up: unsupported descriptor or shape");
    SEPPIA_CHECK(args.x_i8 != nullptr && args.x_scales != nullptr && args.y_bf16 != nullptr,
                 "dense::w8a8_gemm_gate_up: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(args.x_i8) & 15u) == 0u,
                 "dense::w8a8_gemm_gate_up: x_i8 must be 16-byte aligned");
    const auto* x = static_cast<const uint8_t*>(args.x_i8);
    const auto* wg = static_cast<const uint8_t*>(args.gate->data);
    const auto* wu = static_cast<const uint8_t*>(args.up->data);
    auto* y = static_cast<uint16_t*>(args.y_bf16);
    const int m = args.m;
    const int n = args.gate->rows;
    const int sms = facts.sms > 0 ? facts.sms : 80;
    auto wave_cost = [&](int bm, int bn, int ctas_per_sm, double eff) {
        const int gm = (m + bm - 1) / bm;
        const int gn = (n + bn - 1) / bn;
        const int ctas = gm * gn;
        const int cap = sms * ctas_per_sm;
        const int full = ctas / cap;
        const int rem = ctas - full * cap;
        const double area = static_cast<double>(bm) * bn / (128.0 * 128.0);
        double t = static_cast<double>(full) * (area * ctas_per_sm);
        if (rem > 0) {
            const int per_sm = (rem + sms - 1) / sms;
            t += area * per_sm;
        }
        return t * eff;
    };
    const double c128x128 = wave_cost(128, 128, 1, 1.00);
    const double c128x64 = wave_cost(128, 64, 2, 1.10);
    const double c64x64 = wave_cost(64, 64, 2, 1.20);
    const int ctas_128x128 = ((m + 127) / 128) * ((n + 127) / 128);
    const int ctas_128x64 = ((m + 127) / 128) * ((n + 63) / 64);
    const int ctas_64x64 = ((m + 63) / 64) * ((n + 63) / 64);
    if (c128x128 <= c128x64 && c128x128 <= c64x64) {
        launch_w8a8_pair_cfg<128, 128, 64, 2, 4, 3, 1, weights::DenseFormat::iq4_xs>(
            ctas_128x128, x, wg, wu, y, args, stream);
    } else if (c128x64 <= c64x64) {
        launch_w8a8_pair_cfg<128, 64, 64, 4, 2, 4, 1, weights::DenseFormat::iq4_xs>(
            ctas_128x64, x, wg, wu, y, args, stream);
    } else {
        launch_w8a8_pair_cfg<64, 64, 64, 2, 2, 4, 2, weights::DenseFormat::iq4_xs>(
            ctas_64x64, x, wg, wu, y, args, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
