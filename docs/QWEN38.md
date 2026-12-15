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
- Prefill: 21-token prompt 0.069 s TTFT (~303 tok/s); 419-token prompt 0.550 s TTFT
  (~761 tok/s); first request after startup pays ~0.4 s one-time driver module load.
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
- **Prefill fast paths**: `nn::Linear` routes 9..256-row calls through
  `small_gemm_bf16` (INT8 tensor-core tiles, no whole-matrix dequantization). Prompts
  ≤256 tokens run as a single small-GEMM chunk; longer prompts use 512-token chunks.
- **CUDA Graph decode** (`engine.cpp`, `forward.cpp`): position is passed as a device
  scalar (`dev_pos_`) to RoPE / KV pack / GQA decode, so the whole decode forward is
  captured once (after one warm step) and replayed with `cudaGraphLaunch`. Token id and
  position are written asynchronously from pinned host memory (no blocking H2D copy).
  Disable with `QWEN38_NO_GRAPH=1`. Outputs remain coherent (greedy/temperature).
- **Debug profiling**: `QWEN38_PROFILE=1` prints per-stage times (embed/norm/gdn/attn/mlp/
  head) via `src/models/qwen38/prof.{h,cpp}`; profiling disables graph capture.

Note: s8tc repack adds ~9% weight footprint (+1.45 GiB) because tiles pad 16×32 rows;
this fits 20 GB with 24 GB cards having ample headroom. The 419-token long-prompt path
currently uses the bf16-GEMM fallback (dequant + cuBLAS) because `small_gemm_bf16` is
tuned for small m; replacing it with a real weight-reuse INT8 GEMM is the next prefill
lever.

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
   bandwidth bound, ~17.3 GiB read/token); no speculative decoding yet. Prefill for
   prompts >256 tokens falls back to whole-matrix dequant + bf16 GEMM.
6. **Product features**: prefix reuse/parking, logprobs, `validate`/`ppl` integration and
   checkpoint APIs are not exposed yet (engine implements `Engine` directly rather than
   `ModelRuntime` + `LiveEngine`).
