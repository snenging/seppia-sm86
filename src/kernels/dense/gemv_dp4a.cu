#include "kernels/common/atomic.cuh"
#include "kernels/dense/gemv_common.cuh"
#include "kernels/dense/gemv_iq2xs_fast.cuh"

#include <cstdlib>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
#define SEPPIA_GEMV_TILE_LB __launch_bounds__(256, 4)
#else
#define SEPPIA_GEMV_TILE_LB __launch_bounds__(256)
#endif

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather>
__global__ void SEPPIA_GEMV_TILE_LB gemv_tile_kernel(weights::Dense w, uint32_t zero_opaque,
                                                     Epi epi) {
#undef SEPPIA_GEMV_TILE_LB
    using Tile = WeightTile<Fmt>;
    const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= w.rows) return;
    const int in = epi.input_of(row);
    if (in < 0) return;
    const int phys_row = Gather ? pdl_load_gpu_relaxed_i32(w.row_map + row) : row;
    const __nv_bfloat16* x_base = epi.x_of(in);
    const int cols = w.cols;

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int col = lane * 8; col < cols; col += 256) {
        const int block_idx = col / Tile::k_block_k;
        const int sub_k = col % Tile::k_block_k;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, block_idx);
        if constexpr (M == 1) {
            const uint4 xv = load_x_u4(x_base + col);
            const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
            acc[0] += Tile::dot8(st, sub_k, xb);
        } else {
            float wf[8];
            Tile::decode8_f32(st, sub_k, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = load_x_u4(x_base + static_cast<std::size_t>(m) * cols + col);
                const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
                acc[m] += detail::dot_f32x8_bf16x2(wf, xb);
            }
        }
    }

    const float scale = Tile::load_row_scale(w, phys_row);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, lane, 0xFFFFFFFFu);
    }
}

template <int M, bool NeedsSum, class Epi>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_kernel(int cols, int nblocks, int32_t* __restrict__ q8_qs,
                       float2* __restrict__ q8_ds, Epi epi) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = M * nblocks;
    if (idx >= total) return;
    const int in = static_cast<int>(blockIdx.y);
    const __nv_bfloat16* x_base = epi.x_of(in);
    if (x_base == nullptr) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    const std::size_t out_idx = static_cast<std::size_t>(in) * total + idx;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x_base + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + out_idx * 8, d, &s, lane);
    if (lane == 0) q8_ds[out_idx] = make_float2(d, s);
}

// Runtime-row counterpart of quantize_x_q8_1_kernel for the Q4_K m=9..16 wide path.
template <bool NeedsSum, class Epi>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_rows_kernel(int cols, int nblocks, int m_rows, int32_t* __restrict__ q8_qs,
                            float2* __restrict__ q8_ds, Epi epi) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m_rows * nblocks;
    if (idx >= total) return;
    const int in = static_cast<int>(blockIdx.y);
    const __nv_bfloat16* x_base = epi.x_of(in);
    if (x_base == nullptr) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    const std::size_t out_idx = static_cast<std::size_t>(in) * total + idx;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x_base + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + out_idx * 8, d, &s, lane);
    if (lane == 0) q8_ds[out_idx] = make_float2(d, s);
}

template <int M>
constexpr int k_smallk_min_blocks =
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
    (M <= 2 ? 4 : (M == 3 ? 3 : 2));
#else
    (M <= 4 ? 4 : 2);
#endif

template <int M, int L, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, k_smallk_min_blocks<M>)
gemv_dp4a_q8_smallk_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(L == 4 || L == 8 || L == 16);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_rows_per_cta = 256 / L;
    const int tid = static_cast<int>(threadIdx.x);
    const int local_row = tid / L;
    const int gl = tid & (L - 1);
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + local_row;
    const bool valid = row < w.rows;
    const int phys_row = (valid && w.row_map != nullptr) ? pdl_load_gpu_relaxed_i32(w.row_map + row) : row;
    const int nblocks = w.cols >> 5;
    const uint64_t wpol = l2::policy<Evict>();
    const bool split_aligned16 =
        (w.scales != nullptr) && ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        for (int b = gl; b < nblocks; b += L) {
            const std::size_t gblk = static_cast<std::size_t>(phys_row) * nblocks + b;
            uint32_t wq[8];
            float d = 0.0f;
            if (w.scales != nullptr) {
                const uint8_t* qp = static_cast<const uint8_t*>(w.data) + gblk * 32u;
                d = quant_f16_to_f32(
                    l2::ld_u16_hinted<Evict>(static_cast<const uint16_t*>(w.scales) + gblk, wpol));
                if (split_aligned16) {
                    const uint4 v0 =
                        l2::ld_stream<Evict>(reinterpret_cast<const uint4*>(qp) + 0, wpol);
                    const uint4 v1 =
                        l2::ld_stream<Evict>(reinterpret_cast<const uint4*>(qp) + 1, wpol);
                    wq[0] = v0.x; wq[1] = v0.y; wq[2] = v0.z; wq[3] = v0.w;
                    wq[4] = v1.x; wq[5] = v1.y; wq[6] = v1.z; wq[7] = v1.w;
                } else {
                    const uint2 v0 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 0, wpol);
                    const uint2 v1 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 1, wpol);
                    const uint2 v2 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 2, wpol);
                    const uint2 v3 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 3, wpol);
                    wq[0] = v0.x; wq[1] = v0.y; wq[2] = v1.x; wq[3] = v1.y;
                    wq[4] = v2.x; wq[5] = v2.y; wq[6] = v3.x; wq[7] = v3.y;
                }
            } else {
                const uint8_t* bp =
                    static_cast<const uint8_t*>(w.data) + gblk * sizeof(BlockQ8_0);
                d = quant_f16_to_f32(l2::ld_u16_hinted<Evict>(bp, wpol));
                const auto* q16 = reinterpret_cast<const uint16_t*>(bp + 2);
#pragma unroll
                for (int i = 0; i < 8; ++i) wq[i] = ld32_b2(q16 + 2 * i);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t xb = static_cast<std::size_t>(m) * nblocks + b;
                const uint4 x0 = pdl_load_gpu_relaxed_u4(q8_qs + xb * 8);
                const uint4 x1 = pdl_load_gpu_relaxed_u4(q8_qs + xb * 8 + 4);
                int32_t dp = __dp4a(static_cast<int32_t>(wq[0]), static_cast<int32_t>(x0.x), 0);
                dp = __dp4a(static_cast<int32_t>(wq[1]), static_cast<int32_t>(x0.y), dp);
                dp = __dp4a(static_cast<int32_t>(wq[2]), static_cast<int32_t>(x0.z), dp);
                dp = __dp4a(static_cast<int32_t>(wq[3]), static_cast<int32_t>(x0.w), dp);
                dp = __dp4a(static_cast<int32_t>(wq[4]), static_cast<int32_t>(x1.x), dp);
                dp = __dp4a(static_cast<int32_t>(wq[5]), static_cast<int32_t>(x1.y), dp);
                dp = __dp4a(static_cast<int32_t>(wq[6]), static_cast<int32_t>(x1.z), dp);
                dp = __dp4a(static_cast<int32_t>(wq[7]), static_cast<int32_t>(x1.w), dp);
                acc[m] =
                    fmaf(d * pdl_load_gpu_relaxed_f32x2(q8_ds + xb).x, static_cast<float>(dp), acc[m]);
            }
        }
    }

    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = group_reduce_sum<L>(acc[m]);
    if (valid && gl == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
    }
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, (M <= 3 ? 4 : 3))
gemv_dp4a_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs_base,
                 const float2* __restrict__ q8_ds_base, uint32_t zero_opaque, Epi epi) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4 || WarpsPerRow == 8);
    static_assert(WarpsPerRow == 1 || (Epi::k_inputs == 1 && Epi::k_scatter));
    constexpr int k_rows_per_cta = 8 / WarpsPerRow;
    constexpr int k_row_iters = (WarpsPerRow == 1 && M == 1) ? 4 : 1;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / WarpsPerRow;
    const int sk = warp % WarpsPerRow;
const int cols = w.cols;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

    pdl_fence_and_launch(zero_opaque);

    if constexpr (WarpsPerRow == 1) {
        const int base_row = static_cast<int>(blockIdx.x) * (k_rows_per_cta * k_row_iters) + lr;
#pragma unroll 1
        for (int rr = 0; rr < k_row_iters; ++rr) {
            const int row = base_row + rr * k_rows_per_cta;
            if (row >= w.rows) break;
            const int in = epi.input_of(row);
            if (in < 0) continue;
            const int phys_row = (w.row_map != nullptr) ? pdl_load_gpu_relaxed_i32(w.row_map + row) : row;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            const std::size_t in_off = static_cast<std::size_t>(in) * M * nblocks;
            dp4a_row_accum<Fmt, M, 1, Evict>(w, phys_row, sk, nchunks,
                                             q8_qs_base + in_off * 8, q8_ds_base + in_off, nblocks,
                                             wpol, lane, acc);
            float v[M];
#pragma unroll
            for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]);
            if constexpr (Epi::k_scatter) {
                if (lane == 0) {
#pragma unroll
                    for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
                }
            } else {
                epi.store(row, v, lane, 0xFFFFFFFFu);
            }
        }
        return;
    } else {
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    bool valid = row < w.rows;
    const int in = valid ? epi.input_of(row) : -1;
    if (in < 0) valid = false;
    const int phys_row = (valid && w.row_map != nullptr) ? pdl_load_gpu_relaxed_i32(w.row_map + row) : row;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        const std::size_t in_off = static_cast<std::size_t>(in) * M * nblocks;
        const int32_t* q8_qs = q8_qs_base + in_off * 8;
        const float2* q8_ds = q8_ds_base + in_off;
        dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, phys_row, sk, nchunks, q8_qs, q8_ds, nblocks,
                                                   wpol, lane, acc);
    }

    __shared__ float sm_red[k_rows_per_cta][WarpsPerRow][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[lr][sk][m] = part;
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
        const int r = static_cast<int>(threadIdx.x);
        const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
        if (out_row < w.rows) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < WarpsPerRow; ++k) s += sm_red[r][k][m];
                epi.store1(out_row, m, s);
            }
        }
    }
    }
}
template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_mma_q5q6_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(Fmt == weights::DenseFormat::q5_k || Fmt == weights::DenseFormat::q6_k);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;

    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            union {
                float2 q5[k_tile_rows][9];
                float q6[k_tile_rows][17];
            } ds;
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < nchunks; ++c) {
        if constexpr (Fmt == weights::DenseFormat::q5_k) {
            uint32_t hdr_r[4];
            uint32_t vl_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                const auto* ptr_u32 =
                    reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockQ5_K));
                hdr_r[k] = (lane < 12) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
                vl_r[k] = detail::ld_u32_stream<Evict>(ptr_u32 + 12 + lane, wpol);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q5k_to_smem(hdr_r[k], vl_r[k], lane, sm.q.w[r_local], sm.q.ds.q5[r_local]);
            }
        } else {
            uint32_t u0_r[4];
            uint32_t u1_r[4];
            bool odd_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                load_q6k_raw_warp<Evict>(w_bytes, gb, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane, sm.q.w[r_local],
                                   sm.q.ds.q6[r_local]);
            }
        }
        __syncthreads();

        const int blk_base = c << 3;
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            if constexpr (Fmt == weights::DenseFormat::q5_k) {
                const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                          sm.q.w[rg][sb * 8 + 4 + t],
                                          sm.q.w[rg + 8][sb * 8 + 4 + t]};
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
                const float2 dm_a = sm.q.ds.q5[rg][sb];
                const float2 dm_b = sm.q.ds.q5[rg + 8][sb];
                const float2 xd0 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb)
                                               : make_float2(0.0f, 0.0f);
                const float2 xd1 = (2 * t + 1 < M)
                                       ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb)
                                       : make_float2(0.0f, 0.0f);
                acc[0] = fmaf(dm_a.x * xd0.x, static_cast<float>(d_int[0]),
                              fmaf(-dm_a.y, xd0.y, acc[0]));
                acc[1] = fmaf(dm_a.x * xd1.x, static_cast<float>(d_int[1]),
                              fmaf(-dm_a.y, xd1.y, acc[1]));
                acc[2] = fmaf(dm_b.x * xd0.x, static_cast<float>(d_int[2]),
                              fmaf(-dm_b.y, xd0.y, acc[2]));
                acc[3] = fmaf(dm_b.x * xd1.x, static_cast<float>(d_int[3]),
                              fmaf(-dm_b.y, xd1.y, acc[3]));
            } else {
                const float xd0 =
                    (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb).x : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb).x : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + p * 4 + t],
                                              sm.q.w[rg + 8][sb * 8 + p * 4 + t], 0u, 0u};
                    const uint32_t bx =
                        (rg < M) ? static_cast<uint32_t>(__ldg(
                                       q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                                 : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds.q6[rg][2 * sb + p];
                    const float ds_b = sm.q.ds.q6[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
        }
        if (c + 1 < nchunks) __syncthreads();
    }

    __syncthreads();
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

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        epi.store1(r0 + pr, pm, sum);
    }
}

__device__ __forceinline__ int unpack_q4k_scales_few(const int* scales, int ksc) {
    return ((scales[(ksc % 2) + (ksc != 0)] >> (4 * (ksc & (ksc / 2)))) & 0x0F0F0F0F) |
           ((scales[ksc / 2] >> (2 * (ksc % 2))) & 0x30303030);
}

// Q4_K few-row path for m=2..8: 4 warps split K, cp.async double-buffered 256-value units,
// register-only Q4_K decode straight from the shared ring. Mirrors llama.cpp's mul_mat_q_few.
template <int M, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128)
gemv_q4k_few_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                    const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(M >= 2 && M <= 8);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr int k_rows_tile = 16;
    constexpr int k_unit_bytes = sizeof(BlockQ4_K);  // 144B
    constexpr int k_unit_chunks = k_unit_bytes / 16; // 9
    union alignas(16) Smem {
        uint8_t ring[k_warps][2][k_rows_tile][k_unit_bytes];
        float red[k_warps][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_rows_tile;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nunits = w.cols >> 8;
    if (nunits <= 0) return;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const std::size_t row_bytes = static_cast<std::size_t>(nunits) * k_unit_bytes;
    const uint64_t wpol = l2::policy<Evict>();

    auto load_stage = [&](int stage, int iu) {
        uint8_t* dst = &sm.ring[warp][stage][0][0];
        const uint8_t* base = w_bytes + static_cast<std::size_t>(iu) * k_unit_bytes;
        for (int c = lane; c < k_rows_tile * k_unit_chunks; c += 32) {
            const int lr = c / k_unit_chunks;
            const int ch = c - lr * k_unit_chunks;
            const int logical = min(r0 + lr, w.rows - 1);
            const int phys = (Gather && w.row_map != nullptr) ? __ldg(w.row_map + logical) : logical;
            const uint8_t* src = base + static_cast<std::size_t>(phys) * row_bytes +
                                 static_cast<std::size_t>(ch) * 16;
            l2::cp_async16<Evict>(dst + lr * k_unit_bytes + ch * 16, src, wpol);
        }
    };

    // Preload the first K unit of this warp's K-slice.
    if (warp < nunits) load_stage(0, warp);
    cp_async_commit();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int iter = 0;
    for (int iu = warp; iu < nunits; iu += k_warps, ++iter) {
        const int next_iu = iu + k_warps;
        if (next_iu < nunits) load_stage((iter + 1) & 1, next_iu);
        cp_async_commit();
        cp_async_wait<1>();
        __syncwarp();

        const uint8_t* stage = &sm.ring[warp][iter & 1][0][0];
        const uint8_t* xr[2] = {stage + static_cast<std::size_t>(rg) * k_unit_bytes,
                                stage + static_cast<std::size_t>(rg + 8) * k_unit_bytes};
        int qs[2][4][2];
        int sc[2][2];
        int mn[2][2];
        float d[2];
        float dmin[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto* bx = reinterpret_cast<const BlockQ4_K*>(xr[r]);
            const int4 hdr = *reinterpret_cast<const int4*>(bx);
            const int scales[3] = {hdr.y, hdr.z, hdr.w};
            sc[r][0] = unpack_q4k_scales_few(scales, 0);
            sc[r][1] = unpack_q4k_scales_few(scales, 1);
            mn[r][0] = unpack_q4k_scales_few(scales, 2);
            mn[r][1] = unpack_q4k_scales_few(scales, 3);
            d[r] = quant_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            dmin[r] = quant_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
            const int* qp = reinterpret_cast<const int*>(bx->qs);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qs[r][j][0] = qp[8 * j + t];
                qs[r][j][1] = qp[8 * j + 4 + t];
            }
        }

        const int col0 = 2 * t;
        const int col1 = col0 + 1;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const int j = sb >> 1;
            const int shift = 4 * (sb & 1);
            const int blk = iu * 8 + sb;
            const int ls_a = (sc[0][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            const int ls_b = (sc[1][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            const int mn_a = (mn[0][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            const int mn_b = (mn[1][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            uint32_t b0 = 0u, b1 = 0u;
            if (rg < M) {
                const int32_t* qrow =
                    q8_qs + (static_cast<std::size_t>(rg) * nblocks + blk) * 8;
                b0 = static_cast<uint32_t>(__ldg(qrow + t));
                b1 = static_cast<uint32_t>(__ldg(qrow + 4 + t));
            }
            const float2 xd0 =
                (col0 < M) ? __ldg(q8_ds + static_cast<std::size_t>(col0) * nblocks + blk)
                           : make_float2(0.0f, 0.0f);
            const float2 xd1 =
                (col1 < M) ? __ldg(q8_ds + static_cast<std::size_t>(col1) * nblocks + blk)
                           : make_float2(0.0f, 0.0f);
            const uint32_t lo0 = (static_cast<uint32_t>(qs[0][j][0]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t lo1 = (static_cast<uint32_t>(qs[1][j][0]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t hi0 = (static_cast<uint32_t>(qs[0][j][1]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t hi1 = (static_cast<uint32_t>(qs[1][j][1]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t a_op[4] = {lo0, lo1, hi0, hi1};
            int32_t c[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(c, a_op, b0, b1);
            const float ds_a = d[0] * static_cast<float>(ls_a);
            const float ds_b = d[1] * static_cast<float>(ls_b);
            const float dm_a = dmin[0] * static_cast<float>(mn_a);
            const float dm_b = dmin[1] * static_cast<float>(mn_b);
            acc[0] = fmaf(ds_a * xd0.x, static_cast<float>(c[0]), acc[0]);
            acc[1] = fmaf(ds_a * xd1.x, static_cast<float>(c[1]), acc[1]);
            acc[2] = fmaf(ds_b * xd0.x, static_cast<float>(c[2]), acc[2]);
            acc[3] = fmaf(ds_b * xd1.x, static_cast<float>(c[3]), acc[3]);
            acc[0] = fmaf(-dm_a, xd0.y, acc[0]);
            acc[1] = fmaf(-dm_a, xd1.y, acc[1]);
            acc[2] = fmaf(-dm_b, xd0.y, acc[2]);
            acc[3] = fmaf(-dm_b, xd1.y, acc[3]);
        }
        __syncwarp();
    }
    cp_async_wait_all();

    __syncthreads();
    const int m0 = 2 * t;
    const int m1 = m0 + 1;
    if (m0 < M) {
        sm.red[warp][m0][rg] = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[warp][m1][rg] = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float sum = sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                          sm.red[3][pm][pr];
        epi.store1(r0 + pr, pm, sum);
    }
}

// Q4_K wide few-row path for runtime m=9..16: same weight ring as the m=2..8 kernel,
// reused across two m16n8k32 N-tiles (tokens 0..7 and 8..15).
template <class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128)
gemv_q4k_few_wide_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi,
                         int m_actual) {
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr int k_rows_tile = 16;
    constexpr int k_unit_bytes = sizeof(BlockQ4_K);  // 144B
    constexpr int k_unit_chunks = k_unit_bytes / 16; // 9
    union alignas(16) Smem {
        uint8_t ring[k_warps][2][k_rows_tile][k_unit_bytes];
        float red[k_warps][16][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_rows_tile;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nunits = w.cols >> 8;
    if (nunits <= 0) return;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const std::size_t row_bytes = static_cast<std::size_t>(nunits) * k_unit_bytes;
    const uint64_t wpol = l2::policy<Evict>();

    auto load_stage = [&](int stage, int iu) {
        uint8_t* dst = &sm.ring[warp][stage][0][0];
        const uint8_t* base = w_bytes + static_cast<std::size_t>(iu) * k_unit_bytes;
        for (int c = lane; c < k_rows_tile * k_unit_chunks; c += 32) {
            const int lr = c / k_unit_chunks;
            const int ch = c - lr * k_unit_chunks;
            const int logical = min(r0 + lr, w.rows - 1);
            const int phys = (Gather && w.row_map != nullptr) ? __ldg(w.row_map + logical) : logical;
            const uint8_t* src = base + static_cast<std::size_t>(phys) * row_bytes +
                                 static_cast<std::size_t>(ch) * 16;
            l2::cp_async16<Evict>(dst + lr * k_unit_bytes + ch * 16, src, wpol);
        }
    };

    if (warp < nunits) load_stage(0, warp);
    cp_async_commit();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    int iter = 0;
    for (int iu = warp; iu < nunits; iu += k_warps, ++iter) {
        const int next_iu = iu + k_warps;
        if (next_iu < nunits) load_stage((iter + 1) & 1, next_iu);
        cp_async_commit();
        cp_async_wait<1>();
        __syncwarp();

        const uint8_t* stage = &sm.ring[warp][iter & 1][0][0];
        const uint8_t* xr[2] = {stage + static_cast<std::size_t>(rg) * k_unit_bytes,
                                stage + static_cast<std::size_t>(rg + 8) * k_unit_bytes};
        int qs[2][4][2];
        int sc[2][2];
        int mn[2][2];
        float d[2];
        float dmin[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto* bx = reinterpret_cast<const BlockQ4_K*>(xr[r]);
            const int4 hdr = *reinterpret_cast<const int4*>(bx);
            const int scales[3] = {hdr.y, hdr.z, hdr.w};
            sc[r][0] = unpack_q4k_scales_few(scales, 0);
            sc[r][1] = unpack_q4k_scales_few(scales, 1);
            mn[r][0] = unpack_q4k_scales_few(scales, 2);
            mn[r][1] = unpack_q4k_scales_few(scales, 3);
            d[r] = quant_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            dmin[r] = quant_f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
            const int* qp = reinterpret_cast<const int*>(bx->qs);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qs[r][j][0] = qp[8 * j + t];
                qs[r][j][1] = qp[8 * j + 4 + t];
            }
        }

#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const int j = sb >> 1;
            const int shift = 4 * (sb & 1);
            const int blk = iu * 8 + sb;
            const int ls_a = (sc[0][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            const int ls_b = (sc[1][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            const int mn_a = (mn[0][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            const int mn_b = (mn[1][sb >> 2] >> (8 * (sb & 3))) & 0xFF;
            const uint32_t lo0 = (static_cast<uint32_t>(qs[0][j][0]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t lo1 = (static_cast<uint32_t>(qs[1][j][0]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t hi0 = (static_cast<uint32_t>(qs[0][j][1]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t hi1 = (static_cast<uint32_t>(qs[1][j][1]) >> shift) & 0x0F0F0F0Fu;
            const uint32_t a_op[4] = {lo0, lo1, hi0, hi1};
            const float ds_a = d[0] * static_cast<float>(ls_a);
            const float ds_b = d[1] * static_cast<float>(ls_b);
            const float dm_a = dmin[0] * static_cast<float>(mn_a);
            const float dm_b = dmin[1] * static_cast<float>(mn_b);
#pragma unroll
            for (int cg = 0; cg < 2; ++cg) {
                const int tbase = cg * 8;
                uint32_t b0 = 0u, b1 = 0u;
                if (tbase + rg < m_actual) {
                    const int32_t* qrow =
                        q8_qs + (static_cast<std::size_t>(tbase + rg) * nblocks + blk) * 8;
                    b0 = static_cast<uint32_t>(__ldg(qrow + t));
                    b1 = static_cast<uint32_t>(__ldg(qrow + 4 + t));
                }
                const int col0 = tbase + 2 * t;
                const int col1 = col0 + 1;
                const float2 xd0 =
                    (col0 < m_actual)
                        ? __ldg(q8_ds + static_cast<std::size_t>(col0) * nblocks + blk)
                        : make_float2(0.0f, 0.0f);
                const float2 xd1 =
                    (col1 < m_actual)
                        ? __ldg(q8_ds + static_cast<std::size_t>(col1) * nblocks + blk)
                        : make_float2(0.0f, 0.0f);
                int32_t c[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(c, a_op, b0, b1);
                acc[cg][0] = fmaf(ds_a * xd0.x, static_cast<float>(c[0]), acc[cg][0]);
                acc[cg][1] = fmaf(ds_a * xd1.x, static_cast<float>(c[1]), acc[cg][1]);
                acc[cg][2] = fmaf(ds_b * xd0.x, static_cast<float>(c[2]), acc[cg][2]);
                acc[cg][3] = fmaf(ds_b * xd1.x, static_cast<float>(c[3]), acc[cg][3]);
                acc[cg][0] = fmaf(-dm_a, xd0.y, acc[cg][0]);
                acc[cg][1] = fmaf(-dm_a, xd1.y, acc[cg][1]);
                acc[cg][2] = fmaf(-dm_b, xd0.y, acc[cg][2]);
                acc[cg][3] = fmaf(-dm_b, xd1.y, acc[cg][3]);
            }
        }
        __syncwarp();
    }
    cp_async_wait_all();

    __syncthreads();
#pragma unroll
    for (int cg = 0; cg < 2; ++cg) {
        const int m0 = cg * 8 + 2 * t;
        const int m1 = m0 + 1;
        if (m0 < m_actual) {
            sm.red[warp][m0][rg] = acc[cg][0];
            sm.red[warp][m0][rg + 8] = acc[cg][2];
        }
        if (m1 < m_actual) {
            sm.red[warp][m1][rg] = acc[cg][1];
            sm.red[warp][m1][rg + 8] = acc[cg][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int pm = idx >> 4;
        const int pr = idx & 15;
        if (pm < m_actual && (r0 + pr) < w.rows) {
            const float sum = sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                              sm.red[3][pm][pr];
            epi.store1(r0 + pr, pm, sum);
        }
    }
}

template <class Epi, bool Gather>
void launch_q4k_few_wide(const weights::Dense& w, int m, const Q8ScratchDev& q8, bool use_pdl,
                         bool use_l2, cudaStream_t stream, Epi epi) {
    const int nblocks = w.cols >> 5;
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4),
                     static_cast<unsigned>(Epi::k_inputs));
    quantize_x_q8_1_rows_kernel<true, Epi><<<qgrid, 128, 0, stream>>>(
        w.cols, nblocks, m, q8.qs, q8.ds, epi);
    CUDA_CHECK(cudaGetLastError());
    l2::dispatch_evict(Epi::k_allow_splitk && use_l2, [&](auto ev_c) {
        constexpr auto k_fn =
            gemv_q4k_few_wide_kernel<Epi, Gather, decltype(ev_c)::value>;
        set_smem_carveout_once(k_fn, 100);
        const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
        launch_dense(k_fn, grid, 128, 0, 1, false, use_pdl, stream, w, q8.qs, q8.ds, 0u,
                     epi, m);
    });
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_mma_quant_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                      const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(M >= 2 && M <= 8);
    static_assert(Fmt == weights::DenseFormat::iq4_xs || Fmt == weights::DenseFormat::q4_k ||
                  Fmt == weights::DenseFormat::iq3_s ||
                  Fmt == weights::DenseFormat::iq3_xxs ||
                  Fmt == weights::DenseFormat::iq2_xxs ||
                  Fmt == weights::DenseFormat::iq2_xs ||
                  Fmt == weights::DenseFormat::iq2_s ||
                  Fmt == weights::DenseFormat::q2_k ||
                  Fmt == weights::DenseFormat::q3_k ||
                  Fmt == weights::DenseFormat::iq4_nl);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_hdr_words = (Fmt == weights::DenseFormat::q4_k) ? 4 : 2;
    constexpr std::size_t k_block_bytes =
        Fmt == weights::DenseFormat::q4_k       ? sizeof(BlockQ4_K)
        : Fmt == weights::DenseFormat::iq4_xs   ? sizeof(BlockIQ4_XS)
        : Fmt == weights::DenseFormat::iq3_s    ? sizeof(BlockIQ3_S)
        : Fmt == weights::DenseFormat::iq3_xxs  ? sizeof(BlockIQ3_XXS)
        : Fmt == weights::DenseFormat::iq2_xxs  ? sizeof(BlockIQ2_XXS)
        : Fmt == weights::DenseFormat::iq2_xs   ? sizeof(BlockIQ2_XS)
        : Fmt == weights::DenseFormat::iq2_s    ? sizeof(BlockIQ2_S)
        : Fmt == weights::DenseFormat::q2_k     ? sizeof(BlockQ2_K)
        : Fmt == weights::DenseFormat::q3_k     ? sizeof(BlockQ3_K)
                                                : 8u * sizeof(BlockIQ4_NL);
    constexpr bool k_half_scales = Fmt == weights::DenseFormat::iq2_xs ||
                                   Fmt == weights::DenseFormat::iq2_s ||
                                   Fmt == weights::DenseFormat::q2_k ||
                                   Fmt == weights::DenseFormat::q3_k;
    union Smem {
        struct {
            uint32_t w[16][68];
            float ds[16][16];
            float dm[16][16];
        } q;
        float red[4][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    if (nchunks <= 0) return;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t row_bytes = static_cast<std::size_t>(nchunks) * k_block_bytes;
    const int row_base = warp * 4;

    auto resolve_phys = [&](int r_local) -> int {
        const int row = r0 + r_local;
        return (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row)
                              : 0;
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < nchunks; ++c) {
        if constexpr (Fmt == weights::DenseFormat::iq3_s) {
            Iq3sLaneRaw raw_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int phys = resolve_phys(row_base + k);
                const auto* ptr = w_bytes + static_cast<std::size_t>(phys) * row_bytes +
                                  static_cast<std::size_t>(c) * k_block_bytes;
                load_iq3s_lane<Evict>(ptr, wpol, lane, raw_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int rr = row_base + k;
                unpack_iq3s_to_smem(raw_r[k], lane, sm.q.w[rr], sm.q.ds[rr]);
            }
        } else if constexpr (Fmt == weights::DenseFormat::iq3_xxs ||
                             Fmt == weights::DenseFormat::iq2_xxs ||
                             Fmt == weights::DenseFormat::iq2_xs ||
                             Fmt == weights::DenseFormat::iq2_s) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int rr = row_base + k;
                const int phys = resolve_phys(rr);
                const auto* ptr = w_bytes + static_cast<std::size_t>(phys) * row_bytes +
                                  static_cast<std::size_t>(c) * k_block_bytes;
                unpack_iq_to_smem<Fmt>(ptr, lane, sm.q.w[rr], sm.q.ds[rr]);
            }
        } else if constexpr (Fmt == weights::DenseFormat::q2_k) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int rr = row_base + k;
                const int phys = resolve_phys(rr);
                const auto* ptr = w_bytes + static_cast<std::size_t>(phys) * row_bytes +
                                  static_cast<std::size_t>(c) * k_block_bytes;
                unpack_q2k_to_smem(ptr, lane, sm.q.w[rr], sm.q.ds[rr], sm.q.dm[rr]);
            }
        } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int rr = row_base + k;
                const int phys = resolve_phys(rr);
                const auto* ptr = w_bytes + static_cast<std::size_t>(phys) * row_bytes +
                                  static_cast<std::size_t>(c) * k_block_bytes;
                unpack_q3k_to_smem(ptr, lane, sm.q.w[rr], sm.q.ds[rr]);
            }
        } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int rr = row_base + k;
                const int phys = resolve_phys(rr);
                const auto* ptr = w_bytes + static_cast<std::size_t>(phys) * row_bytes +
                                  static_cast<std::size_t>(c) * k_block_bytes;
                unpack_iq4nl_to_smem(ptr, lane, sm.q.w[rr], sm.q.ds[rr]);
            }
        } else {
            uint32_t hdr_r[4] = {0u, 0u, 0u, 0u};
            uint32_t v_r[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int phys = resolve_phys(row_base + k);
                const auto* ptr = reinterpret_cast<const uint32_t*>(
                    w_bytes + static_cast<std::size_t>(phys) * row_bytes + c * k_block_bytes);
                if (lane < k_hdr_words) hdr_r[k] = detail::ld_u32_stream<Evict>(ptr + lane, wpol);
                v_r[k] = detail::ld_u32_stream<Evict>(ptr + k_hdr_words + lane, wpol);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int rr = row_base + k;
                if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
                    unpack_iq4xs_to_smem(hdr_r[k], v_r[k], lane, sm.q.w[rr], sm.q.ds[rr]);
                } else {
                    unpack_q4k_to_smem(hdr_r[k], v_r[k], lane, sm.q.w[rr], sm.q.ds[rr],
                                       sm.q.dm[rr]);
                }
            }
        }
        __syncthreads();

        const int blk_base = c << 3;
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            const uint32_t a_lo0 = sm.q.w[rg][sb * 8 + t];
            const uint32_t a_lo1 = sm.q.w[rg + 8][sb * 8 + t];
            const uint32_t a_hi0 = sm.q.w[rg][sb * 8 + 4 + t];
            const uint32_t a_hi1 = sm.q.w[rg + 8][sb * 8 + 4 + t];
            const uint32_t b0 =
                (rg < M) ? static_cast<uint32_t>(__ldg(
                               q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                         : 0u;
            const uint32_t b1 =
                (rg < M) ? static_cast<uint32_t>(__ldg(
                               q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                         : 0u;
            const float2 xd0 =
                (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb)
                            : make_float2(0.0f, 0.0f);
            const float2 xd1 =
                (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb)
                                : make_float2(0.0f, 0.0f);
            if constexpr (k_half_scales) {
                const uint32_t a_lo[2] = {a_lo0, a_lo1};
                const uint32_t a_hi[2] = {a_hi0, a_hi1};
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};
                mma_m16n8k16_s8(d_lo, a_lo, b0);
                mma_m16n8k16_s8(d_hi, a_hi, b1);
                const float ds_a0 = sm.q.ds[rg][2 * sb];
                const float ds_a1 = sm.q.ds[rg][2 * sb + 1];
                const float ds_b0 = sm.q.ds[rg + 8][2 * sb];
                const float ds_b1 = sm.q.ds[rg + 8][2 * sb + 1];
                acc[0] = fmaf(ds_a0 * xd0.x, static_cast<float>(d_lo[0]), acc[0]);
                acc[1] = fmaf(ds_a0 * xd1.x, static_cast<float>(d_lo[1]), acc[1]);
                acc[2] = fmaf(ds_b0 * xd0.x, static_cast<float>(d_lo[2]), acc[2]);
                acc[3] = fmaf(ds_b0 * xd1.x, static_cast<float>(d_lo[3]), acc[3]);
                acc[0] = fmaf(ds_a1 * xd0.x, static_cast<float>(d_hi[0]), acc[0]);
                acc[1] = fmaf(ds_a1 * xd1.x, static_cast<float>(d_hi[1]), acc[1]);
                acc[2] = fmaf(ds_b1 * xd0.x, static_cast<float>(d_hi[2]), acc[2]);
                acc[3] = fmaf(ds_b1 * xd1.x, static_cast<float>(d_hi[3]), acc[3]);
                if constexpr (Fmt == weights::DenseFormat::q2_k) {
                    int s_lo = __dp4a(0x01010101, static_cast<int32_t>(b0), 0);
                    int s_hi = __dp4a(0x01010101, static_cast<int32_t>(b1), 0);
                    s_lo += __shfl_xor_sync(0xFFFFFFFFu, s_lo, 1);
                    s_lo += __shfl_xor_sync(0xFFFFFFFFu, s_lo, 2);
                    s_hi += __shfl_xor_sync(0xFFFFFFFFu, s_hi, 1);
                    s_hi += __shfl_xor_sync(0xFFFFFFFFu, s_hi, 2);
                    const int src0 = 4 * (2 * t);
                    const int src1 = 4 * (2 * t + 1);
                    const int s0_lo = __shfl_sync(0xFFFFFFFFu, s_lo, src0);
                    const int s1_lo = __shfl_sync(0xFFFFFFFFu, s_lo, src1);
                    const int s0_hi = __shfl_sync(0xFFFFFFFFu, s_hi, src0);
                    const int s1_hi = __shfl_sync(0xFFFFFFFFu, s_hi, src1);
                    const float dm_a0 = sm.q.dm[rg][2 * sb];
                    const float dm_a1 = sm.q.dm[rg][2 * sb + 1];
                    const float dm_b0 = sm.q.dm[rg + 8][2 * sb];
                    const float dm_b1 = sm.q.dm[rg + 8][2 * sb + 1];
                    acc[0] = fmaf(-dm_a0, xd0.x * static_cast<float>(s0_lo), acc[0]);
                    acc[1] = fmaf(-dm_a0, xd1.x * static_cast<float>(s1_lo), acc[1]);
                    acc[2] = fmaf(-dm_b0, xd0.x * static_cast<float>(s0_lo), acc[2]);
                    acc[3] = fmaf(-dm_b0, xd1.x * static_cast<float>(s1_lo), acc[3]);
                    acc[0] = fmaf(-dm_a1, xd0.x * static_cast<float>(s0_hi), acc[0]);
                    acc[1] = fmaf(-dm_a1, xd1.x * static_cast<float>(s1_hi), acc[1]);
                    acc[2] = fmaf(-dm_b1, xd0.x * static_cast<float>(s0_hi), acc[2]);
                    acc[3] = fmaf(-dm_b1, xd1.x * static_cast<float>(s1_hi), acc[3]);
                }
            } else {
                const uint32_t a_op[4] = {a_lo0, a_lo1, a_hi0, a_hi1};
                int32_t d_int[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(d_int, a_op, b0, b1);
                const float ds_a = sm.q.ds[rg][sb];
                const float ds_b = sm.q.ds[rg + 8][sb];
                acc[0] = fmaf(ds_a * xd0.x, static_cast<float>(d_int[0]), acc[0]);
                acc[1] = fmaf(ds_a * xd1.x, static_cast<float>(d_int[1]), acc[1]);
                acc[2] = fmaf(ds_b * xd0.x, static_cast<float>(d_int[2]), acc[2]);
                acc[3] = fmaf(ds_b * xd1.x, static_cast<float>(d_int[3]), acc[3]);
                if constexpr (Fmt == weights::DenseFormat::q4_k) {
                    const float dm_a = sm.q.dm[rg][sb];
                    const float dm_b = sm.q.dm[rg + 8][sb];
                    acc[0] = fmaf(-dm_a, xd0.y, acc[0]);
                    acc[1] = fmaf(-dm_a, xd1.y, acc[1]);
                    acc[2] = fmaf(-dm_b, xd0.y, acc[2]);
                    acc[3] = fmaf(-dm_b, xd1.y, acc[3]);
                }
            }
        }
        if (c + 1 < nchunks) __syncthreads();
    }

    __syncthreads();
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

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        epi.store1(r0 + pr, pm, sum);
    }
}

template <int M, int ChunksPerStep, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
gemv_mma_q5k_cpasync_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_u4_row = ChunksPerStep * 11;
    // Odd uint4 stride (11->44 u32 = 12 mod 32; 23->92 u32 = 28 mod 32) avoids SMEM bank conflicts.
    constexpr int k_stride = (ChunksPerStep == 1) ? 11 : 23;
    union Smem {
        uint4 raw[2][16][k_stride];
        float red[k_warps][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t row_bytes = static_cast<std::size_t>(nchunks) * sizeof(BlockQ5_K);
    const std::size_t step_bytes = static_cast<std::size_t>(ChunksPerStep) * sizeof(BlockQ5_K);

    auto resolve_row = [&](int r_local) -> const uint8_t* {
        const int row = r0 + r_local;
        const int phys =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
        return w_bytes + static_cast<std::size_t>(phys) * row_bytes;
    };

    const int r_a = (ChunksPerStep == 2) ? (warp * 2) : (warp * 4 + (lane / k_u4_row));
    const int o_a = (ChunksPerStep == 2) ? lane : (lane % k_u4_row);
    const int r_b = (ChunksPerStep == 2) ? (warp * 2 + 1) : (warp * 4 + ((lane + 32) / k_u4_row));
    const int o_b = (ChunksPerStep == 2) ? lane : ((lane + 32) % k_u4_row);
    const uint8_t* ptr_a = resolve_row(r_a) + o_a * 16;
    const uint8_t* ptr_b = resolve_row(r_b) + o_b * 16;

    auto issue_stage = [&](int step, int st) {
        const std::size_t off = static_cast<std::size_t>(step) * step_bytes;
        if constexpr (ChunksPerStep == 2) {
            if (lane < k_u4_row) {
                l2::cp_async16<Evict>(&sm.raw[st][r_a][lane], ptr_a + off, wpol);
                l2::cp_async16<Evict>(&sm.raw[st][r_b][lane], ptr_b + off, wpol);
            }
        } else {
            l2::cp_async16<Evict>(&sm.raw[st][r_a][o_a], ptr_a + off, wpol);
            if (lane < 12) {
                l2::cp_async16<Evict>(&sm.raw[st][r_b][o_b], ptr_b + off, wpol);
            }
        }
        cp_async_commit();
    };

    if (nsteps > 0) issue_stage(0, 0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;

    for (int step = 0; step < nsteps; ++step) {
        const int st = step & 1;
        if (step + 1 < nsteps) {
            issue_stage(step + 1, st ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const auto* ra = reinterpret_cast<const uint32_t*>(&sm.raw[st][rg][cip * 11]);
        const auto* rb = reinterpret_cast<const uint32_t*>(&sm.raw[st][rg + 8][cip * 11]);
        mma_q5k_smem_block<M>(ra, rb, lw, rg, t, nblocks, (step * ChunksPerStep + cip) << 3, q8_qs,
                              q8_ds, acc);
        if (step + 2 < nsteps) __syncthreads();
    }

    const float sum = mma_cpasync_reduce_row<M, k_warps>(sm.red, acc, tid, warp, rg, t, r0, w.rows);
    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) epi.store1(r0 + pr, pm, sum);
}

template <int M, int ChunksPerStep, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
gemv_mma_q6k_cpasync_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_step_bytes = ChunksPerStep * static_cast<int>(sizeof(BlockQ6_K));
    constexpr int k_u4_row = (k_step_bytes + 14 + 15) / 16;
    // Stride 15 (60 u32 = 28 mod 32) or 29 (116 u32 = 20 mod 32) avoids bank conflicts across rg=0..7.
    constexpr int k_stride = k_u4_row + 1;
    union Smem {
        struct {
            uint4 raw[2][16][k_stride];
            uint8_t off[2][16];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    const int r_a = tid / k_u4_row;
    const int o_a = tid - r_a * k_u4_row;
    const int row_a = r0 + r_a;
    const int phys_a =
        (row_a < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row_a) : row_a)
                         : 0;

    const int idx_b = tid + k_threads;
    const bool has_b = idx_b < 16 * k_u4_row;
    const int r_b = has_b ? (idx_b / k_u4_row) : 0;
    const int o_b = has_b ? (idx_b - r_b * k_u4_row) : 0;
    const int row_b = r0 + r_b;
    const int phys_b =
        (has_b && row_b < w.rows)
            ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row_b) : row_b)
            : 0;

    const std::size_t row_bytes = static_cast<std::size_t>(nchunks) * sizeof(BlockQ6_K);
    const std::uintptr_t base_a =
        reinterpret_cast<std::uintptr_t>(w_bytes) + static_cast<std::size_t>(phys_a) * row_bytes;
    const std::uintptr_t base_b =
        reinterpret_cast<std::uintptr_t>(w_bytes) + static_cast<std::size_t>(phys_b) * row_bytes;

    auto issue_stage = [&](int step, int st) {
        const std::size_t step_off = static_cast<std::size_t>(step) * k_step_bytes;
        l2::cp_async16_slice<Evict>(&sm.q.raw[st][r_a][o_a], &sm.q.off[st][r_a],
                                        base_a + step_off, k_step_bytes, o_a, wpol);
        if (has_b) {
            l2::cp_async16_slice<Evict>(&sm.q.raw[st][r_b][o_b], &sm.q.off[st][r_b],
                                            base_b + step_off, k_step_bytes, o_b, wpol);
        }
        cp_async_commit();
    };

    if (nsteps > 0) issue_stage(0, 0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;
    const int half = lw >> 1;
    const int q = lw & 1;

    auto load_xd = [&](int mi, int blk) { return __ldg(q8_ds + mi * nblocks + blk).x; };

    for (int step = 0; step < nsteps; ++step) {
        const int st = step & 1;
        if (step + 1 < nsteps) {
            issue_stage(step + 1, st ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t* pa = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg]) + sm.q.off[st][rg] +
                            cip * sizeof(BlockQ6_K);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg + 8]) +
                            sm.q.off[st][rg + 8] + cip * sizeof(BlockQ6_K);
        const int blk_base = (step * ChunksPerStep + cip) << 3;
        mma_q6k_smem_block<M>(pa, pb, half, q, rg, t, nblocks, blk_base, q8_qs, load_xd, acc);
        if (step + 2 < nsteps) __syncthreads();
    }

    const float sum = mma_cpasync_reduce_row<M, k_warps>(sm.red, acc, tid, warp, rg, t, r0, w.rows);
    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) epi.store1(r0 + pr, pm, sum);
}

template <int M, int SplitK, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 6)
gemv_mma_q8_split_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                         uint32_t* __restrict__ split_done, uint32_t zero_opaque, Epi epi) {
    static_assert(SplitK == 1 || SplitK == k_q8_splitk);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8TileSmem<M> sm;
    __shared__ bool sm_is_last;

    if constexpr (SplitK == 1) {
        pdl_fence_and_launch(zero_opaque);
    } else {
        pdl_wait_fenced(zero_opaque);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = (SplitK == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, SplitK, nblocks, nchunks512, q8_qs, q8_ds,
                                  wpol, warp, lane, sm, false);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if constexpr (SplitK == 1) {
        if (pm < M && (r0 + pr) < w.rows) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            epi.store1(r0 + pr, pm, sum);
        }
    } else {
        if (pm < M) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            __stcg(&split_partial[(static_cast<std::size_t>(bx) * SplitK +
                                   static_cast<std::size_t>(sk)) *
                                      16 * M +
                                  pm * 16 + pr],
                   sum);
        }
        __syncthreads();
        if (tid == 0) {
            sm_is_last = (splitk_arrive_last_u32(split_done, bx, SplitK) != 0u);
        }
        __syncthreads();
        if (!sm_is_last) return;
        if (pm < M && (r0 + pr) < w.rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * SplitK * 16 * M +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) {
                total += __ldcg(&split_partial[base_off + static_cast<std::size_t>(k) * 16 * M]);
            }
            epi.store1(r0 + pr, pm, total);
        }
    }
}

template <weights::DenseFormat Fmt, int M, int Chunks, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_cpasync(dim3 grid, bool use_pdl, cudaStream_t stream, const weights::Dense& w,
                        const Q8ScratchDev& q8, Epi epi) {
    (void)use_pdl;
    if constexpr (Fmt == weights::DenseFormat::q5_k) {
        constexpr auto k_fn = gemv_mma_q5k_cpasync_kernel<M, Chunks, Epi, Gather, Evict>;
        set_smem_carveout_once(k_fn, 100);
        launch_dense(k_fn, grid, Chunks * 128, 0, 1, false, false, stream, w, q8.qs, q8.ds, 0u,
                     epi);
    } else {
        constexpr auto k_fn = gemv_mma_q6k_cpasync_kernel<M, Chunks, Epi, Gather, Evict>;
        set_smem_carveout_once(k_fn, 100);
        launch_dense(k_fn, grid, Chunks * 128, 0, 1, false, false, stream, w, q8.qs, q8.ds, 0u,
                     epi);
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_q5q6_fmt(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                         cudaStream_t stream, Epi epi) {
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) {
        const int nchunks = w.cols >> 8;
        const bool prefer_1 = (Fmt == weights::DenseFormat::q5_k) && (sms >= 100);
        if (!prefer_1 && (nchunks & 1) == 0 && nchunks >= 2) {
            launch_mma_cpasync<Fmt, M, 2, Epi, Gather, Evict>(grid, use_pdl, stream, w, q8, epi);
        } else {
            launch_mma_cpasync<Fmt, M, 1, Epi, Gather, Evict>(grid, use_pdl, stream, w, q8, epi);
        }
        return;
    }
    (void)use_pdl;
    launch_dense(gemv_mma_q5q6_kernel<Fmt, M, Epi, Gather, Evict>, grid, 128, 0, 1, false, false,
                 stream, w, q8.qs, q8.ds, 0u, epi);
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
bool try_launch_mma_q8_split(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                             cudaStream_t stream, Epi epi) {
    if (w.scales == nullptr || (w.cols & 511) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u) {
        return false;
    }
    const int nchunks = w.cols >> 8;
    const int nchunks512 = nchunks >> 1;
    const int n_tiles = (w.rows + 15) / 16;
    if constexpr (Epi::k_allow_splitk && !Gather) {
        if (q8.split_partial != nullptr && q8.split_done != nullptr &&
            n_tiles <= k_q8_splitk_max_tiles && nchunks512 >= k_q8_splitk) {
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(k_q8_splitk));
            launch_dense(gemv_mma_q8_split_kernel<M, k_q8_splitk, Epi, Gather, Evict>, grid, 128, 0,
                         1, false, false, stream, w, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                         0u, epi);
            return true;
        }
    }
    (void)use_pdl;
    if (n_tiles >= 64) {
        const dim3 grid(static_cast<unsigned>(n_tiles));
        launch_dense(gemv_mma_q8_split_kernel<M, 1, Epi, Gather, Evict>, grid, 128, 0, 1, false,
                     false, stream, w, q8.qs, q8.ds, nullptr, nullptr, 0u, epi);
        return true;
    }
    return false;
}

template <weights::DenseFormat Fmt, class Epi, bool Gather>
__global__ void __launch_bounds__(128) gemv_vec_m1_kernel(
    weights::Dense w, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
    uint32_t zero_opaque, Epi epi) {
    static_assert(k_vec_dp4a_format<Fmt>);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr std::size_t k_block_bytes = k_vec_block_bytes<Fmt>;
    constexpr int k_table_words = (Fmt == weights::DenseFormat::iq3_s)
                                      ? 512
                                      : ((Fmt == weights::DenseFormat::iq2_xs) ? 1024 : 0);
    __shared__ __align__(16) uint32_t table[k_table_words > 0 ? k_table_words : 1];
    if constexpr (k_table_words > 0) {
        if constexpr (Fmt == weights::DenseFormat::iq2_xs) {
            const auto* const src2 = reinterpret_cast<const uint2*>(iq_ext::k_iq2xs_grid);
            for (int i = static_cast<int>(threadIdx.x); i < 512; i += k_warps * 32) {
                const uint2 v = __ldg(&src2[i]);
                table[i] = v.x;
                table[512 + i] = v.y;
            }
        } else {
            const uint32_t* const src = k_iq3s_grid;
            for (int i = static_cast<int>(threadIdx.x); i < k_table_words; i += k_warps * 32) {
                table[i] = src[i];
            }
        }
        __syncthreads();
    }
    const uint32_t* grid = (Fmt == weights::DenseFormat::iq3_s) ? table : nullptr;
    const uint64_t* grid64 =
        (Fmt == weights::DenseFormat::iq2_xs) ? reinterpret_cast<const uint64_t*>(table) : nullptr;
    pdl_fence_and_launch(zero_opaque);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int u = lane & 7;
    const int blk_lane = lane >> 3;
    const int slices = w.cols >> 5;
    const int full = slices >> 5;
    const int rem = slices & 31;
    const auto* const wb = static_cast<const uint8_t*>(w.data);
    const std::size_t row_bytes =
        static_cast<std::size_t>(w.cols >> 8) * k_block_bytes;
    const int row_stride = static_cast<int>(gridDim.x) * k_warps * 2;

    for (int row0 = (static_cast<int>(blockIdx.x) * k_warps + warp) * 2; row0 < w.rows;
         row0 += row_stride) {
        const int row1 = row0 + 1;
        const bool v1 = row1 < w.rows;
        const int phys0 = Gather ? __ldg(w.row_map + row0) : row0;
        const int phys1 = v1 ? (Gather ? __ldg(w.row_map + row1) : row1) : 0;
        const uint8_t* const rp0 = wb + static_cast<std::size_t>(phys0) * row_bytes;
        const uint8_t* const rp1 = wb + static_cast<std::size_t>(phys1) * row_bytes;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll 4
        for (int it = 0; it < full; ++it) {
            const int s = lane + 32 * it;
            int32_t aw[8];
            float ad = 0.0f, asum = 0.0f;
            vec_load_act32(q8_qs, q8_ds, s, aw, ad, asum);
            const int bi = blk_lane + 4 * it;
            if constexpr (Fmt == weights::DenseFormat::q2_k) {
                const int su0 = vec_q2k_sum16(aw, 0);
                const int su1 = vec_q2k_sum16(aw, 1);
                acc0 += vec_slice_dot_q2k(rp0 + static_cast<std::size_t>(bi) * k_block_bytes, u,
                                          aw, ad, su0, su1);
                if (v1) {
                    acc1 += vec_slice_dot_q2k(rp1 + static_cast<std::size_t>(bi) * k_block_bytes,
                                              u, aw, ad, su0, su1);
                }
            } else {
                int32_t sw[8];
                float f0 = 0.0f, f1 = 0.0f;
                vec_decode_slice_iq2xs<Fmt>(rp0 + static_cast<std::size_t>(bi) * k_block_bytes, u,
                                           grid, sw, f0, f1, grid64);
                acc0 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                if (v1) {
                    vec_decode_slice_iq2xs<Fmt>(rp1 + static_cast<std::size_t>(bi) * k_block_bytes,
                                               u, grid, sw, f0, f1, grid64);
                    acc1 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                }
            }
        }
        if (rem != 0 && lane < rem) {
            const int s = (full << 5) + lane;
            int32_t aw[8];
            float ad = 0.0f, asum = 0.0f;
            vec_load_act32(q8_qs, q8_ds, s, aw, ad, asum);
            const int bi = s >> 3;
            const int uu = s & 7;
            if constexpr (Fmt == weights::DenseFormat::q2_k) {
                const int su0 = vec_q2k_sum16(aw, 0);
                const int su1 = vec_q2k_sum16(aw, 1);
                acc0 += vec_slice_dot_q2k(rp0 + static_cast<std::size_t>(bi) * k_block_bytes, uu,
                                          aw, ad, su0, su1);
                if (v1) {
                    acc1 += vec_slice_dot_q2k(rp1 + static_cast<std::size_t>(bi) * k_block_bytes,
                                              uu, aw, ad, su0, su1);
                }
            } else {
                int32_t sw[8];
                float f0 = 0.0f, f1 = 0.0f;
                vec_decode_slice_iq2xs<Fmt>(rp0 + static_cast<std::size_t>(bi) * k_block_bytes, uu, grid,
                                      sw, f0, f1, grid64);
                acc0 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                if (v1) {
                    vec_decode_slice_iq2xs<Fmt>(rp1 + static_cast<std::size_t>(bi) * k_block_bytes, uu,
                                          grid, sw, f0, f1, grid64);
                    acc1 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                }
            }
        }
        const float out0 = warp_reduce_sum(acc0);
        if (lane == 0) epi.store1(row0, 0, out0);
        if (v1) {
            const float out1 = warp_reduce_sum(acc1);
            if (lane == 0) epi.store1(row1, 0, out1);
        }
    }
}

template <weights::DenseFormat Fmt, class Epi, bool Gather>
__global__ void __launch_bounds__(192) gemv_vec_m1_split3_kernel(
    weights::Dense w, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
    uint32_t zero_opaque, Epi epi) {
    static_assert(k_vec_dp4a_format<Fmt>);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 6;
    constexpr std::size_t k_block_bytes = k_vec_block_bytes<Fmt>;
    constexpr int k_table_words = (Fmt == weights::DenseFormat::iq3_s)
                                      ? 512
                                      : ((Fmt == weights::DenseFormat::iq2_xs) ? 1024 : 0);
    __shared__ __align__(16) uint32_t table[k_table_words > 0 ? k_table_words : 1];
    __shared__ float part[2][3][2][32];
    if constexpr (k_table_words > 0) {
        const uint32_t* src = nullptr;
        if constexpr (Fmt == weights::DenseFormat::iq3_s) {
            src = k_iq3s_grid;
        } else {
            src = reinterpret_cast<const uint32_t*>(iq_ext::k_iq2xs_grid);
        }
        for (int i = static_cast<int>(threadIdx.x); i < k_table_words; i += k_warps * 32) {
            table[i] = src[i];
        }
        __syncthreads();
    }
    const uint32_t* grid = (Fmt == weights::DenseFormat::iq3_s) ? table : nullptr;
    const uint64_t* grid64 =
        (Fmt == weights::DenseFormat::iq2_xs) ? reinterpret_cast<const uint64_t*>(table) : nullptr;
    pdl_fence_and_launch(zero_opaque);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int pair_slot = warp / 3;
    const int ksplit = warp % 3;
    const int u = lane & 7;
    const int blk_lane = lane >> 3;
    const int slices = w.cols >> 5;
    const int full = slices >> 5;
    const int rem = slices & 31;
    const int chunk_base = full / 3;
    const int chunk_extra = full % 3;
    const int it_begin =
        ksplit * chunk_base + (ksplit < chunk_extra ? ksplit : chunk_extra);
    const int it_end = it_begin + chunk_base + (ksplit < chunk_extra ? 1 : 0);
    const auto* const wb = static_cast<const uint8_t*>(w.data);
    const std::size_t row_bytes =
        static_cast<std::size_t>(w.cols >> 8) * k_block_bytes;
    const int num_pairs = (w.rows + 1) >> 1;
    const int pair_stride = static_cast<int>(gridDim.x) * 2;

    for (int base_pair = static_cast<int>(blockIdx.x) * 2; base_pair < num_pairs;
         base_pair += pair_stride) {
        const int pair = base_pair + pair_slot;
        const bool active = pair < num_pairs;
        const int row0 = pair * 2;
        const int row1 = row0 + 1;
        const bool v1 = active && row1 < w.rows;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (active) {
            const int phys0 = Gather ? __ldg(w.row_map + row0) : row0;
            const int phys1 = v1 ? (Gather ? __ldg(w.row_map + row1) : row1) : 0;
            const uint8_t* const rp0 = wb + static_cast<std::size_t>(phys0) * row_bytes;
            const uint8_t* const rp1 = wb + static_cast<std::size_t>(phys1) * row_bytes;
#pragma unroll 4
            for (int it = it_begin; it < it_end; ++it) {
                const int s = lane + 32 * it;
                int32_t aw[8];
                float ad = 0.0f, asum = 0.0f;
                vec_load_act32(q8_qs, q8_ds, s, aw, ad, asum);
                const int bi = blk_lane + 4 * it;
                {
                    int32_t sw[8];
                    float f0 = 0.0f, f1 = 0.0f;
                    vec_decode_slice_iq2xs<Fmt>(rp0 + static_cast<std::size_t>(bi) * k_block_bytes, u,
                                          grid, sw, f0, f1, grid64);
                    acc0 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                }
                if (v1) {
                    int32_t sw[8];
                    float f0 = 0.0f, f1 = 0.0f;
                    vec_decode_slice_iq2xs<Fmt>(rp1 + static_cast<std::size_t>(bi) * k_block_bytes, u,
                                          grid, sw, f0, f1, grid64);
                    acc1 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                }
            }
            if (ksplit == 0 && rem != 0 && lane < rem) {
                const int s = (full << 5) + lane;
                int32_t aw[8];
                float ad = 0.0f, asum = 0.0f;
                vec_load_act32(q8_qs, q8_ds, s, aw, ad, asum);
                const int bi = s >> 3;
                const int uu = s & 7;
                {
                    int32_t sw[8];
                    float f0 = 0.0f, f1 = 0.0f;
                    vec_decode_slice_iq2xs<Fmt>(rp0 + static_cast<std::size_t>(bi) * k_block_bytes, uu,
                                          grid, sw, f0, f1, grid64);
                    acc0 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                }
                if (v1) {
                    int32_t sw[8];
                    float f0 = 0.0f, f1 = 0.0f;
                    vec_decode_slice_iq2xs<Fmt>(rp1 + static_cast<std::size_t>(bi) * k_block_bytes, uu,
                                          grid, sw, f0, f1, grid64);
                    acc1 += vec_slice_dot<Fmt>(sw, f0, f1, aw, ad, asum);
                }
            }
        }
        part[pair_slot][ksplit][0][lane] = acc0;
        part[pair_slot][ksplit][1][lane] = acc1;
        __syncthreads();
        if (active && ksplit == 0) {
            const float s0 = part[pair_slot][0][0][lane] + part[pair_slot][1][0][lane] +
                             part[pair_slot][2][0][lane];
            const float out0 = warp_reduce_sum(s0);
            if (lane == 0) epi.store1(row0, 0, out0);
            if (v1) {
                const float s1 = part[pair_slot][0][1][lane] + part[pair_slot][1][1][lane] +
                                 part[pair_slot][2][1][lane];
                const float out1 = warp_reduce_sum(s1);
                if (lane == 0) epi.store1(row1, 0, out1);
            }
        }
        __syncthreads();
    }
}

template <weights::DenseFormat Fmt, class Epi, bool Gather>
void launch_gemv_vec_m1_split3(const weights::Dense& w, const Q8ScratchDev& q8, int sms,
                               bool use_pdl, cudaStream_t stream, Epi epi) {
    if constexpr (Fmt == weights::DenseFormat::iq2_xs) {
        set_smem_carveout_once(gemv_vec_m1_split3_kernel<Fmt, Epi, Gather>, 100);
    }
    static const int resident = [] {
        int b = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &b, gemv_vec_m1_split3_kernel<Fmt, Epi, Gather>, 192, 0) != cudaSuccess) {
            b = 1;
        }
        return b > 0 ? b : 1;
    }();
    const int groups = (w.rows + 3) / 4;
    const int blocks = std::min(groups, resident * std::max(sms, 1));
    if (blocks <= 0) return;
    launch_dense(gemv_vec_m1_split3_kernel<Fmt, Epi, Gather>,
                 dim3(static_cast<unsigned>(blocks)), 192, 0, 1, false, use_pdl, stream, w,
                 q8.qs, q8.ds, 0u, epi);
}

template <weights::DenseFormat Fmt, class Epi, bool Gather>
void launch_gemv_vec_m1(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                        cudaStream_t stream, Epi epi) {
    static const int split3_mode = [] {
        const char* e = std::getenv("QWEN38_SPLIT3");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    if constexpr (Fmt != weights::DenseFormat::q2_k) {
        if (split3_mode != 0 && w.rows <= 20000) {
            launch_gemv_vec_m1_split3<Fmt, Epi, Gather>(w, q8, sms, use_pdl, stream, epi);
            return;
        }
    }
    if constexpr (Fmt == weights::DenseFormat::iq2_xs) {
        set_smem_carveout_once(gemv_vec_m1_kernel<Fmt, Epi, Gather>, 100);
    }
    static const int resident = [] {
        int b = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &b, gemv_vec_m1_kernel<Fmt, Epi, Gather>, 128, 0) != cudaSuccess) {
            b = 1;
        }
        return b > 0 ? b : 1;
    }();
    static const int cap = [] {
        const char* e = std::getenv("QWEN38_VEC_RESIDENT");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    const int slots = (cap > 0 && cap < resident) ? cap : resident;
    const int groups = (w.rows + 7) / 8;
    const int blocks = std::min(groups, slots * std::max(sms, 1));
    if (blocks <= 0) return;
    launch_dense(gemv_vec_m1_kernel<Fmt, Epi, Gather>, dim3(static_cast<unsigned>(blocks)), 128, 0,
                 1, false, use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
}

template <int M, int WarpsPerRow, class Epi, l2::Evict Evict>
void launch_dp4a_gemv_wpr(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                          cudaStream_t stream, Epi epi) {
    (void)use_pdl;
    constexpr int k_rpc = 8 / WarpsPerRow;
    constexpr int k_row_iters = (WarpsPerRow == 1 && M == 1) ? 4 : 1;
    const dim3 grid(static_cast<unsigned>((w.rows + k_rpc * k_row_iters - 1) /
                                          (k_rpc * k_row_iters)));
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_dp4a_kernel<k_fmt, M, WarpsPerRow, Epi, Evict>, grid, 256, 0, 1, false,
                     false, stream, w, q8.qs, q8.ds, 0u, epi);
    });
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
void launch_gemv_mma_quant(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                           cudaStream_t stream, Epi epi) {
    if constexpr (Fmt == weights::DenseFormat::q4_k && Epi::k_inputs == 1 && Epi::k_scatter) {
        const char* env = std::getenv("SEPPIA_Q4K_FEW");
        const bool enabled = (env == nullptr) || (env[0] != '0');
        if (enabled && (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) {
            constexpr auto k_few = gemv_q4k_few_kernel<M, Epi, Gather, Evict>;
            set_smem_carveout_once(k_few, 100);
            const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
            launch_dense(k_few, grid, 128, 0, 1, false, use_pdl, stream, w, q8.qs, q8.ds, 0u,
                         epi);
            return;
        }
    }
    constexpr auto k_fn = gemv_mma_quant_kernel<Fmt, M, Epi, Gather, Evict>;
    set_smem_carveout_once(k_fn, 100);
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    launch_dense(k_fn, grid, 128, 0, 1, false, use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
void launch_dp4a_gemv_evict(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                            cudaStream_t stream, Epi epi) {
    if constexpr (M == 1 && Epi::k_inputs == 1 && Epi::k_scatter) {
        if (vec_weight_aligned(w.format, w.data) &&
            std::getenv("QWEN38_WPR_GEMV") == nullptr) {
            bool launched = false;
            dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
                constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
                if constexpr (k_vec_dp4a_format<k_fmt>) {
                    launch_gemv_vec_m1<k_fmt, Epi, Gather>(w, q8, sms, use_pdl, stream, epi);
                    launched = true;
                }
            });
            if (launched) return;
        }
    }
    if constexpr (Epi::k_inputs == 1 && Epi::k_scatter) {
        if (q8_smallk_eligible(w)) {
            const int nblocks = w.cols >> 5;
            if (nblocks <= 12) {
                const dim3 grid(static_cast<unsigned>((w.rows + 63) / 64));
                launch_dense(gemv_dp4a_q8_smallk_kernel<M, 4, Epi, Evict>, grid, 256, 0, 1, false,
                             use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
                return;
            }
            if (nblocks <= 24) {
                const dim3 grid(static_cast<unsigned>((w.rows + 31) / 32));
                launch_dense(gemv_dp4a_q8_smallk_kernel<M, 8, Epi, Evict>, grid, 256, 0, 1, false,
                             use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
                return;
            }
            if (!try_launch_mma_q8_split<M, Epi, Gather, Evict>(w, q8, use_pdl, stream, epi)) {
                const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
                launch_dense(gemv_dp4a_q8_smallk_kernel<M, 16, Epi, Evict>, grid, 256, 0, 1, false,
                             use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
                return;
            }
            return;
        }
    }
if constexpr (M >= 1 && Epi::k_inputs == 1 && Epi::k_scatter) {
        if constexpr (M >= 2) {
            if ((w.cols & 255) == 0 && (w.cols >> 8) > 0) {
                switch (w.format) {
                case weights::DenseFormat::iq4_xs:
                    launch_gemv_mma_quant<weights::DenseFormat::iq4_xs, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::q4_k:
                    launch_gemv_mma_quant<weights::DenseFormat::q4_k, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::iq3_s:
                    launch_gemv_mma_quant<weights::DenseFormat::iq3_s, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::iq3_xxs:
                    launch_gemv_mma_quant<weights::DenseFormat::iq3_xxs, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::iq2_xxs:
                    launch_gemv_mma_quant<weights::DenseFormat::iq2_xxs, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::iq2_xs:
                    launch_gemv_mma_quant<weights::DenseFormat::iq2_xs, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::iq2_s:
                    launch_gemv_mma_quant<weights::DenseFormat::iq2_s, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::q2_k:
                    launch_gemv_mma_quant<weights::DenseFormat::q2_k, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::q3_k:
                    launch_gemv_mma_quant<weights::DenseFormat::q3_k, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                case weights::DenseFormat::iq4_nl:
                    launch_gemv_mma_quant<weights::DenseFormat::iq4_nl, M, Epi, Gather, Evict>(
                        w, q8, use_pdl, stream, epi);
                    return;
                default:
                    break;
                }
            }
        }
        if (w.format == weights::DenseFormat::q5_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q5_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q6_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q6_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q8_0 &&
            try_launch_mma_q8_split<M, Epi, Gather, Evict>(w, q8, use_pdl, stream, epi)) {
            return;
        }
    }
    if constexpr (Epi::k_allow_splitk && !Gather) {
        const int nchunks = w.cols >> 8;
        const int target = (sms > 0 ? sms : 82) * 6;
        if (w.rows <= target && nchunks >= 8) {
            launch_dp4a_gemv_wpr<M, 8, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 2 * target && nchunks >= 4) {
            launch_dp4a_gemv_wpr<M, 4, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 4 * target && nchunks >= 2) {
            launch_dp4a_gemv_wpr<M, 2, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
    }
    launch_dp4a_gemv_wpr<M, 1, Epi, Evict>(w, q8, use_pdl, stream, epi);
}

template <int M, class Epi, bool Gather>
void launch_dp4a_gemv(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                      bool use_l2, cudaStream_t stream, Epi epi) {
    l2::dispatch_evict(Epi::k_allow_splitk && use_l2, [&](auto ev_c) {
        launch_dp4a_gemv_evict<M, Epi, Gather, decltype(ev_c)::value>(w, q8, sms, use_pdl, stream,
                                                                      epi);
    });
}

template <int M, class Epi, bool Gather>
void launch_tile_format(const weights::Dense& w, int sms, bool use_pdl, bool use_l2,
                        cudaStream_t stream, Epi epi) {
    const bool iq4nl_mma = M >= 2 && Epi::k_inputs == 1 && Epi::k_scatter &&
                           w.format == weights::DenseFormat::iq4_nl && w.data != nullptr &&
                           w.rows > 0 && w.cols > 0 && (w.cols & 255) == 0 &&
                           (reinterpret_cast<std::uintptr_t>(w.data) & 1u) == 0u;
    const bool use_dp4a = dp4a_eligible(w) || iq4nl_mma ||
                          (Epi::k_inputs == 1 && Epi::k_scatter && q8_smallk_eligible(w));
    if (use_dp4a) {
        const int nblocks = w.cols >> 5;
        const Q8ScratchDev q8 = q8_scratch_for_current_device();
        const dim3 qgrid(static_cast<unsigned>((M * nblocks + 3) / 4),
                         static_cast<unsigned>(Epi::k_inputs));
        const bool needs_sum = q8_1_needs_sum(w.format);
        if (needs_sum) {
            quantize_x_q8_1_kernel<M, true, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        } else {
            quantize_x_q8_1_kernel<M, false, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        }
        CUDA_CHECK(cudaGetLastError());
        launch_dp4a_gemv<M, Epi, Gather>(w, q8, sms, use_pdl, use_l2, stream, epi);
        return;
    }

    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    dispatch_quant_format(w.format, "dense: unsupported tile format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_tile_kernel<k_fmt, M, Epi, Gather>, grid, 256, 0, 1, false, use_pdl,
                     stream, w, 0u, epi);
    });
}

template <int M>
void launch_dp4a_gemv_prepared_m(const weights::Dense& w, const Q8ScratchDev& q8,
                                 const void* x_bf16, uint16_t* out_bf16, int sms, bool use_pdl,
                                 bool use_l2, cudaStream_t stream) {
    GemvEpi<M> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, nullptr, out_bf16};
    if (w.row_map != nullptr) {
        launch_dp4a_gemv<M, GemvEpi<M>, true>(w, q8, sms, use_pdl, use_l2, stream, epi);
    } else {
        launch_dp4a_gemv<M, GemvEpi<M>, false>(w, q8, sms, use_pdl, use_l2, stream, epi);
    }
}

}  // namespace

namespace detail {

void launch_dp4a_or_tile_proj(const weights::Dense& w, int m, const void* xin_bf16,
                              const int* segments, int nseg, float* out, int sms, bool use_pdl,
                              bool use_l2, Stream stream) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            constexpr bool k_gather = std::decay_t<decltype(gather_tag)>::value;
            ProjEpi<k_m> epi{static_cast<const __nv_bfloat16*>(xin_bf16), segments, nseg, w.rows,
                             out};
            launch_tile_format<k_m, ProjEpi<k_m>, k_gather>(w, sms, use_pdl, use_l2, stream, epi);
        });
    });
}

void launch_dp4a_or_tile_conv(const weights::Dense& w, int m, const void* x_bf16,
                              const float* conv_w, float* conv_state, float* out,
                              float* conv_hist, const uint64_t* tree_mask, int sms, bool use_pdl,
                              bool use_l2, Stream stream) {
    dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
        constexpr int k_m = std::decay_t<decltype(mc)>::value;
        if (tree_mask != nullptr) {
            ConvTreeEpi<k_m> epi{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state,
                                 out, conv_hist, tree_mask};
            launch_tile_format<k_m, ConvTreeEpi<k_m>, false>(w, sms, use_pdl, use_l2, stream,
                                                             epi);
        } else {
            ConvEpi<k_m> epi{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state, out,
                             conv_hist};
            launch_tile_format<k_m, ConvEpi<k_m>, false>(w, sms, use_pdl, use_l2, stream, epi);
        }
    });
}

void launch_dp4a_or_tile_head(const weights::Dense& w, int m, const void* x_bf16, float* out,
                              int sms, bool use_pdl, bool use_l2, Stream stream) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            constexpr bool k_gather = std::decay_t<decltype(gather_tag)>::value;
            HeadEpi<k_m> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out};
            launch_tile_format<k_m, HeadEpi<k_m>, k_gather>(w, sms, use_pdl, use_l2, stream, epi);
        });
    });
}

bool launch_dp4a_gemv_add_m1(const weights::Dense& w, const void* x_bf16, uint16_t* residual,
                             uint16_t* out_bf16, int sms, bool use_pdl, bool use_l2,
                             Stream stream) {
    if (w.layout != weights::DenseLayout::row_major || w.row_map != nullptr ||
        !dp4a_eligible(w) || !vec_weight_aligned(w.format, w.data) || (w.cols & 255) != 0) {
        return false;
    }
    const Q8ScratchDev q8 = q8_scratch_for_current_device();
    const int nblocks = w.cols >> 5;
    const dim3 qgrid(static_cast<unsigned>((nblocks + 3) / 4), 1u);
    GemvAddEpi<1> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, residual, out_bf16};
    if (q8_1_needs_sum(w.format)) {
        quantize_x_q8_1_kernel<1, true, GemvAddEpi<1>><<<qgrid, 128, 0, stream>>>(
            w.cols, nblocks, q8.qs, q8.ds, epi);
    } else {
        quantize_x_q8_1_kernel<1, false, GemvAddEpi<1>><<<qgrid, 128, 0, stream>>>(
            w.cols, nblocks, q8.qs, q8.ds, epi);
    }
    CUDA_CHECK(cudaGetLastError());
    if (std::getenv("QWEN38_WPR_GEMV") != nullptr) {
        GemvAddEpi<1> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, residual, out_bf16};
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_dp4a_gemv_wpr<1, 1, GemvAddEpi<1>, decltype(ev_c)::value>(w, q8, use_pdl,
                                                                              stream, epi);
        });
        return true;
    }
    bool launched = false;
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        if constexpr (k_vec_dp4a_format<k_fmt>) {
            launch_gemv_vec_m1<k_fmt, GemvAddEpi<1>, false>(w, q8, sms, use_pdl, stream, epi);
            launched = true;
        }
    });
    return launched;
}

bool launch_dp4a_gemv_add_m1_prepared(const weights::Dense& w, const Q8ScratchDev& q8,
                                      uint16_t* residual, uint16_t* out_bf16, int sms,
                                      bool use_pdl, bool use_l2, Stream stream) {
    (void)use_l2;
    if (w.layout != weights::DenseLayout::row_major || w.row_map != nullptr ||
        !dp4a_eligible(w) || !vec_weight_aligned(w.format, w.data) || (w.cols & 255) != 0) {
        return false;
    }
    GemvAddEpi<1> epi{nullptr, w.rows, residual, out_bf16};
    if (std::getenv("QWEN38_WPR_GEMV") != nullptr) {
        const Q8ScratchDev q8d = q8;
        (void)q8d;
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            launch_dp4a_gemv_wpr<1, 1, GemvAddEpi<1>, decltype(ev_c)::value>(w, q8, use_pdl,
                                                                              stream, epi);
        });
        return true;
    }
    bool launched = false;
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        if constexpr (k_vec_dp4a_format<k_fmt>) {
            launch_gemv_vec_m1<k_fmt, GemvAddEpi<1>, false>(w, q8, sms, use_pdl, stream, epi);
            launched = true;
        }
    });
    return launched;
}

void launch_dp4a_or_tile_gemv(const weights::Dense& w, int m, const void* x_bf16,
                              float* out_f32, uint16_t* out_bf16, int sms, bool use_pdl,
                              bool use_l2, Stream stream, DenseEpilogue epi) {
    const char* few_env = std::getenv("SEPPIA_Q4K_FEW");
    const bool few_enabled = (few_env == nullptr) || (few_env[0] != '0');
    if (few_enabled && m >= 9 && m <= 16 && w.format == weights::DenseFormat::q4_k &&
        w.layout == weights::DenseLayout::row_major && w.data != nullptr && w.rows > 0 &&
        w.cols >= 256 && (w.cols & 255) == 0 &&
        (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u && (w.cols >> 5) <= k_q8_max_blocks) {
        const Q8ScratchDev q8 = q8_scratch_for_current_device();
        dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
            constexpr bool k_gather = std::decay_t<decltype(gather_tag)>::value;
            GemvEpi<16> ge{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16,
                           epi};
            launch_q4k_few_wide<GemvEpi<16>, k_gather>(w, m, q8, use_pdl, use_l2, stream, ge);
        });
        return;
    }
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            constexpr bool k_gather = std::decay_t<decltype(gather_tag)>::value;
            GemvEpi<k_m> ge{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16,
                            epi};
            launch_tile_format<k_m, GemvEpi<k_m>, k_gather>(w, sms, use_pdl, use_l2, stream, ge);
        });
    });
}


void launch_dp4a_gemv_prepared(const weights::Dense& w, int m, const Q8ScratchDev& q8,
                               const void* x_bf16, uint16_t* out_bf16, int sms, bool use_pdl,
                               bool use_l2, Stream stream) {
    dispatch_m(m, "dense::gemv_bf16_prepared: m must be in 1..8", [&](auto mc) {
        launch_dp4a_gemv_prepared_m<std::decay_t<decltype(mc)>::value>(
            w, q8, x_bf16, out_bf16, sms, use_pdl, use_l2, stream);
    });
}

}  // namespace detail
}  // namespace seppia::kernels::dense

