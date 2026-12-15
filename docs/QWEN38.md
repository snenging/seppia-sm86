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

RTX 3080 20 GB, `Qwen3.8-27B-Ultimate-Heretic-...-MTP-Q4_K_M.gguf` (15.4 GiB weights),
`--ctx 4096 --quant kv=fp8`:

- Startup: ~8 s (weights + state + KV allocated), `qwen38 | gguf` detected by `doctor`.
- Short Chinese prompt: coherent reasoning + answer, 25 tok/s decode.
- 419-token prompt (multi-chunk prefill, chunk 256): 754 tok/s prefill, coherent output.
- Sequential requests on the same server work (GDN state is reset per request).

Example:

```powershell
seppia.exe serve E:/LM_models/.../Qwen3.8-27B-...-Q4_K_M.gguf --ctx 4096 --no-vision --quant kv=fp8
```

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
5. **Performance**: no CUDA Graph capture, no Q8 activation fusion, no Qwen4-style fused GDN
   kernels, and `nn::Linear` dequantizes quantized weights on prefill (hence 256-token chunk
   dequant cost). Decode does one host sync per token for sampling.
6. **Product features**: prefix reuse/parking, logprobs, `validate`/`ppl` integration and
   checkpoint APIs are not exposed yet (engine implements `Engine` directly rather than
   `ModelRuntime` + `LiveEngine`).
