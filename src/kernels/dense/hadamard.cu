#include "seppia/types.h"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace seppia::kernels::dense {
namespace {

constexpr int k_block = 1024;
constexpr int k_threads = 256;

template <bool Inverse, bool GdnPerm, bool FuseQ8>
__global__ void __launch_bounds__(k_threads)
hadamard_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ signs,
                __nv_bfloat16* __restrict__ out, int cols, int32_t* __restrict__ q8_qs,
                float2* __restrict__ q8_ds) {
    __shared__ float s[k_block];
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int base = blk * k_block;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(row) * cols;

#pragma unroll
    for (int i = tid; i < k_block; i += k_threads) {
        float v;
        if constexpr (!Inverse && GdnPerm) {
            const int g = base + i;
            const int hd = g % 128;
            const int t = g / 128;
            const int rep = t % 3;
            const int nk = t / 3;
            const int orig = hd + 128 * (nk + 16 * rep);
            v = __bfloat162float(xr[orig]);
        } else {
            v = __bfloat162float(xr[base + i]);
        }
        if constexpr (!Inverse) {
            if (signs != nullptr) v *= signs[base + i];
        }
        s[i] = v;
    }
    __syncthreads();

#pragma unroll
    for (int len = 1; len < k_block; len <<= 1) {
        for (int p = tid; p < k_block / 2; p += k_threads) {
            const int idx = (p / len) * (2 * len) + (p % len);
            const float a = s[idx];
            const float b = s[idx + len];
            s[idx] = a + b;
            s[idx + len] = a - b;
        }
        __syncthreads();
    }

    constexpr float k_scale = 1.0f / 32.0f;
    if (out != nullptr) {
        __nv_bfloat16* orow = out + static_cast<std::size_t>(row) * cols;
#pragma unroll
        for (int i = tid; i < k_block; i += k_threads) {
            float v = s[i] * k_scale;
            if constexpr (Inverse) {
                if (signs != nullptr) v *= signs[base + i];
            }
            orow[base + i] = __float2bfloat16_rn(v);
        }
    }
    if constexpr (FuseQ8) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int qblock_base = (blk * k_block) >> 5;
        const int nblocks_row = cols >> 5;
        for (int b = warp; b < k_block / 32; b += k_threads / 32) {
            const float vf = s[b * 32 + lane] * k_scale;
            const float yf = __bfloat162float(__float2bfloat16_rn(vf));
            float amax = fabsf(yf);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const bool valid = (amax > 1e-30f) && isfinite(amax);
            const float d = valid ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = valid ? (127.0f / amax) : 0.0f;
            const int32_t q = max(-127, min(127, __float2int_rn(yf * inv_d)));
            const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
            const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
            if ((lane & 3) == 0) {
                const std::size_t idx = static_cast<std::size_t>(row) * nblocks_row +
                                        static_cast<std::size_t>(qblock_base + b);
                q8_qs[idx * 8 + (lane >> 2)] =
                    static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                if (lane == 0) q8_ds[idx] = make_float2(d, 0.0f);
            }
        }
    }
}
}  // namespace

void hadamard_transform(const void* x_bf16, int rows, int cols, const float* signs,
                        bool gdn_perm, bool inverse, void* out_bf16, Stream stream) {
    if (rows <= 0 || cols <= 0 || (cols % k_block) != 0 || x_bf16 == nullptr ||
        out_bf16 == nullptr) {
        throw std::invalid_argument("dense::hadamard_transform: invalid argument");
    }
    const dim3 grid(static_cast<unsigned>(cols / k_block), static_cast<unsigned>(rows));
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* op = static_cast<__nv_bfloat16*>(out_bf16);
    if (inverse) {
        hadamard_kernel<true, false, false>
            <<<grid, k_threads, 0, stream>>>(xp, signs, op, cols, nullptr, nullptr);
    } else if (gdn_perm) {
        hadamard_kernel<false, true, false>
            <<<grid, k_threads, 0, stream>>>(xp, signs, op, cols, nullptr, nullptr);
    } else {
        hadamard_kernel<false, false, false>
            <<<grid, k_threads, 0, stream>>>(xp, signs, op, cols, nullptr, nullptr);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("dense::hadamard_transform: ") +
                                 cudaGetErrorString(err));
    }
}

void hadamard_transform_q8(const void* x_bf16, int cols, const float* signs, bool gdn_perm,
                           void* out_bf16, int q8_slot, Stream stream) {
    if (cols <= 0 || (cols % k_block) != 0 || x_bf16 == nullptr) {
        throw std::invalid_argument("dense::hadamard_transform_q8: invalid argument");
    }
    const Q8Scratch q8 = q8_1_scratch(q8_slot);
    const dim3 grid(static_cast<unsigned>(cols / k_block), 1u);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* op = static_cast<__nv_bfloat16*>(out_bf16);
    auto* ds = reinterpret_cast<float2*>(q8.ds);
    if (gdn_perm) {
        hadamard_kernel<false, true, true>
            <<<grid, k_threads, 0, stream>>>(xp, signs, op, cols, q8.qs, ds);
    } else {
        hadamard_kernel<false, false, true>
            <<<grid, k_threads, 0, stream>>>(xp, signs, op, cols, q8.qs, ds);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("dense::hadamard_transform_q8: ") +
                                 cudaGetErrorString(err));
    }
}

}  // namespace seppia::kernels::dense