#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels {

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t* p, uint32_t val) {
    uint32_t old;
    // Acquire-release GPU atomic orders producer stores before consumer L2 reads without membar.gl.
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(p), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ uint32_t splitk_arrive_last_u32(uint32_t* split_done, int tile_idx,
                                                           int arrivals) {
    const uint32_t ticket = atom_add_acq_rel_gpu(split_done + tile_idx, 1u);
    const uint32_t is_last = (ticket == static_cast<uint32_t>(arrivals - 1)) ? 1u : 0u;
    if (is_last != 0u) __stcg(split_done + tile_idx, 0u);
    return is_last;
}

}  // namespace seppia::kernels
