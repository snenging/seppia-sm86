# Qwen3.8-27B dense support (milestone 1)

This fork adds a **text-only, all-weights-in-VRAM** engine path for Qwen3.8-27B (HF
`Qwen3_5ForCausalLM`, GGUF architecture `qwen35`) on top of Seppia v0.6.4.

## What works

- GGUF loading (single-file or split GGUF) for Qwen3.8-27B:
  - 64 layers: 48 Gated DeltaNet layers + 16 gated full-attention layers (interval 4)
  - hidden 5120, FFN 17408 (dense SwiGLU), vocab 248320
  - GDN 16 QK heads / 48 V heads / head_dim 128 / conv_k 4
  - full attention 24 Q / 4 KV / head_dim 256, Q+gate interleaved, per-head QK RMSNorm,
    partial RoPE (rotary_dim 64, theta 1e7)
  - MTP layer (`nextn_predict_layers=1`, block 64) is skipped
- Dense weights stay resident in VRAM; KV cache uses the generic GQA kernels in
  `fp8` (default) or `bf16` mode. GDN recurrent/conv state (~150 MiB) is fixed-size.
- Seppia HTTP server (`seppia serve`), OpenAI-compatible chat completions, greedy and
  temperature sampling, repetition/presence/frequency penalties and logit bias via the
  shared `LogitModifier`; stop ids, callbacks and cancellation are supported.

### Verified locally

RTX 3080 20 GB, `Qwen3.8-27B-Ultimate-Heretic-...-MTP-Q4_K_M.gguf` (15.4 GiB weights,
17,288 MiB after s8tc repack), `--ctx 4096 --quant kv=fp8`:

- Startup: ~9 s (weights loaded + repacked to s8tc tiles + state + KV), `qwen38 | gguf`
  detected by `doctor`.
- Short Chinese prompt: coherent reasoning + answer.
- Prefill (steady clocks, measured in a tight request burst — idle gaps let the card drop to
  low-power clocks and single requests can run ~1.4x slower until boost returns): 21-token
  prompt 0.070 s TTFT (~303 tok/s, INT8 small-GEMM path); 419-token prompt 0.290 s
  (~1,445 tok/s, was 0.550 s); 724-token prompt 0.386 s (~1,876 tok/s, was 0.525 s);
  1021-token prompt 0.474 s (~2,154 tok/s, one chunk); 1493-token prompt 0.657 s
  (~2,272 tok/s, one chunk, was 0.773 s); 2046-token prompt 0.840 s (~2,436 tok/s, one
  chunk, was 0.951 s). First request after startup pays a one-time driver/cuBLASLt
  algorithm-warm cost.
- Decode: **34.8 tok/s** steady (greedy, graph replay), up from 24.7 tok/s before the
  optimization pass (+40%); per-token stage split at ~30 ms: MLP 17.4 ms, GDN 7.6 ms,
  attention 2.3 ms, norms 1.4 ms, LM head 1.55 ms.
- Sequential requests on the same server work (GDN state is reset per request).

Example:

```powershell
seppia.exe serve E:/LM_models/.../Qwen3.8-27B-...-Q4_K_M.gguf --ctx 4096 --no-vision --quant kv=fp8
```

## Optimization pass (decode/prefill + CUDA Graph)

- **s8tc weight repack at load** (`load.cpp`): every quantized dense matrix except the
  embedding table is packed into `s8tc_16x32` tiles (`repack_to_s8tc`); enables INT8
  tensor-core GEMV (`s8tc_gemv_q8`) for decode and `small_gemm_bf16` for prefill.
- **K=5120 / K=17408 dense GEMV**, `k_q8_max_blocks` 512 → 576 (`gemv.cu`): Qwen3.8 hidden
  5120 and FFN 17408 input widths now hit the native fast dispatch (previously K=17408
  exceeded the q8 activation block limit).
- **Decode fast paths in `nn`**: `nn::Linear` writes bf16 directly via `gemv_bf16` (no
  float staging + convert); `nn::Mlp` uses the fused gate+up+SwiGLU GEMV
  (`gemv_swiglu_bf16_prepared`, s8tc branch) for rows 1..8.
- **Prefill fast paths**: `nn::Linear` routes 9..191-row calls through `small_gemm_bf16`
  (INT8 tensor-core tiles, no whole-matrix dequantization). Rows ≥192 use a W8A8 per-row
  INT8 GEMM: `s8tc_dequant_int8_rows` (in `s8tc.cu`) decodes s8tc tiles straight into
  row-major int8 with per-row float scales (no bf16 materialization), activations are
  quantized with `quantize_act_int8`, and `blas::int8_gemm` (cuBLASLt, with the upstream
  sm_86 tile pin) runs the GEMM, followed by `scale_i32_to_bf16`. Set
  `QWEN38_NO_INT8_PREFILL=1` to fall back to the previous bf16 path (for A/B or bit-stable
  prefill; outputs before and after are both coherent, first reasoning tokens can differ
  slightly due to per-row int8 rounding). Prefill chunks are capped at **2048 tokens** and
  prompts longer than that are split into **evenly balanced** chunks so no tiny tail chunk
  falls onto the slow bf16 path; the int32 GEMM staging budget was raised to 96 MiB so
  every chunk ≤1024 runs as a single cuBLASLt GEMM for the widest matrices (17408 cols),
  avoiding a second full weight read. Chunk size and `prefill_arena_` are chosen
  **adaptively from the VRAM left after the KV cache**: the arena estimate is 224 MiB +
  205 KiB/token (measured peaks: 1024 tokens → 394 MiB, 2048 tokens → 593 MiB), picking the
  largest of {2048, 1536, 1024, 768, 512, 384, 256} that fits with 64 MiB headroom. On the
  3080 20 GB this selects chunk 2048 / arena 640 MiB at both `--ctx 4096` (711 MiB free)
  and `--ctx 8192` (577 MiB free). `QWEN38_PEAK=1` logs arena peak bytes per forward;
  startup logs `qwen38: prefill chunk=... arena=... MiB`.
- **CUDA Graph decode** (`engine.cpp`, `forward.cpp`): position is passed as a device
  scalar (`dev_pos_`) to RoPE / KV pack / GQA decode, so the whole decode forward is
  captured once (after one warm step) and replayed with `cudaGraphLaunch`. Token id and
  position are written asynchronously from pinned host memory (no blocking H2D copy).
  Disable with `QWEN38_NO_GRAPH=1`. Outputs remain coherent (greedy/temperature).
- **Debug profiling**: `QWEN38_PROFILE=1` prints per-stage times (embed/norm/gdn/attn/mlp/
  head) via `src/models/qwen38/prof.{h,cpp}`; profiling disables graph capture.

Note: s8tc repack adds ~9% weight footprint (+1.45 GiB) because tiles pad 16×32 rows;
this fits 20 GB with 24 GB cards having ample headroom. Prefill for ≥192-row chunks uses
per-row W8A8 int8 GEMM (cuBLASLt), ~3–3.6× faster than the earlier bf16 fallback on 3080.

### Prefill phase measurements (`QWEN38_MBENCH=1`)

Startup microbenchmark at M=1024 on `mlp_gate` (N=17408, K=5120, 89.1M weights), steady
clocks:

| phase | time | effective |
|---|---:|---|
| `s8tc_dequant_int8_rows` (2-pass exact row amax, read tiles twice + write int8) | 0.41–0.43 ms | ~490 GB/s |
| `blas::int8_gemm` (cuBLASLt, sm_86 pin) | 0.87–1.13 ms | ~161 TOPS (≈68% of 238 TOPS dense peak) |
| `scale_i32_to_bf16` epilogue | 0.157 ms | ~680 GB/s |
| `quantize_act_int8` | 0.026 ms | — |

Model-wide, the per-chunk dequant pass is a fixed **~110 ms** (independent of token count:
~37% of a 419-token prefill, ~23% of a 1021-token prefill); `mlp_down` dequant (320 tiles,
K=17408) is the slowest shape at ~0.6 ms vs ~0.3 ms for `gdn_qkv`.

Two alternatives were evaluated and rejected on sm_86:

- **Direct block-scaled s8tc W8A8 GEMM** (read 16×32 tiles straight into `mma.m16n8k32.s8`
  with per-32-element `(d, m)` scaling): on paper the int8 MACs take ~0.195 ms/token on
  238 TOPS, but the per-k-block fp32 epilogue (int32→float + scale + `-m*sum` correction per
  output element per 32 k) needs ~3 ops per element vs 32 MACs → ~0.20 ms/token of pure
  ALU (~2x the tensor time when accounting for issue slots). Since cuBLASLt already reaches
  68% of peak with per-row scales, the block-scaled kernel would be slower end-to-end; the
  per-row quantization drift it would fix is small (outputs remain coherent and correct).
- **Multi-stream overlap of dequant with int8 GEMM** (N-sliced double buffering on a second
  stream): isolated benchmark showed no overlap — sequential full 1.42 ms vs sliced
  pipelined 1.46–1.72 ms — because the cuBLASLt kernel occupies the SMs completely, so the
  dequant kernel cannot co-reside; events/launches only added overhead. A first version
  also lacked a cross-call stream ordering event and corrupted arena buffers; fixed but
  then reverted as non-beneficial.
- **Coalesced write staging in the dequant kernel** (SMEM tile staging + full-sector
  `uint4` stores): measured 0.426 ms vs 0.408 ms baseline, no gain (the original 4-byte
  stores already merged in L2); reverted.

## Implementation map

- `src/models/qwen38/arch.h` — dimensions, layer schedule, default `ModelConfig`.
- `src/models/qwen38/probe.cpp` — `qwen35` / `qwen3_5` family detection, JSON and GGUF config.
- `src/models/qwen38/load.cpp` — GGUF weight loading into `weights::Dense`, norm vectors
  (GGUF stores offset RMSNorm `1+w` already baked), small alpha/beta projections dequantized to BF16.
- `src/models/qwen38/forward.cpp` — eager forward: embedding, GDN layers, gated GQA layers,
  dense SwiGLU MLP, final norm, LM head.
- `src/models/qwen38/engine.cpp` — `Engine` implementation (chunked prefill, decode loop,
  sampling/penalties, context auto-fit).
- `src/models/qwen38/kernels.cu` — Q extraction (from interleaved Q+gate) with per-head RMSNorm.
- `src/kernels/gdn/norm_gated_silu.cu` — GDN gated RMSNorm with **SiLU** gate (Qwen3.5/3.8),
  added alongside the existing sigmoid variant used by Qwen4.
- `src/models/common/model.h`, `registry.cpp`, `engine/live.cpp`, `CMakeLists.txt` — family
  registration and engine dispatch (qwen38 paths bypass `LiveEngine` for now).

## Known limitations / next steps

1. **No speculative decoding yet**: DFlash2 (`Qwen3.8-27B-DFlash2` Q4_K_M/Q8_0 GGUF is
   available locally) and the native MTP layer are not wired in; decode is plain GEMV at
   ~25 tok/s (bandwidth-bound).
2. **No vision**: `mmproj` vision tower is not supported (`--no-vision`); text only.
3. **KV formats**: `bf16`/`fp8` only; SealKV/low-bit KV are not wired to this path.
4. **Weight formats**: GGUF only; q8_0 raw tensors currently rejected; HF safetensors and
   EXL3 loaders are not implemented for this family.
5. **Performance**: decode is CUDA-Graphed but still dense GEMV at ~35 tok/s (memory
   bandwidth bound, ~17.3 GiB read/token); no speculative decoding yet. Prefill uses
   W8A8 per-row int8 GEMM in balanced ≥192-row chunks (cap 2048, arena adaptive to free
   VRAM), small-GEMM for shorter chunks.
6. **Product features**: prefix reuse/parking, logprobs, `validate`/`ppl` integration and
   checkpoint APIs are not exposed yet (engine implements `Engine` directly rather than
   `ModelRuntime` + `LiveEngine`).
