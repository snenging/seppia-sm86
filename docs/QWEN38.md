# Qwen3.8-27B dense support (on Seppia v0.7.0)

This fork adds a **text-only, all-weights-in-VRAM** engine path for Qwen3.8-27B (HF
`Qwen3_5ForCausalLM`, GGUF architecture `qwen35`) on top of **Seppia v0.7.0**
(upstream `b6953c6`, imported as commit `3e4ed5d`).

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
- The Qwen3.8 engine is hooked into `seppia::open_engine()` by checking
  `models::detect_model()`; other families continue to use the upstream `LiveEngine`.

## Verified locally (v0.7.0 baseline)

RTX 3080 20 GB, `Qwen3.8-27B-Ultimate-Heretic-...-MTP-Q4_K_M.gguf` (15.4 GiB weights,
17,288 MiB after s8tc repack), `--ctx 4096 --quant kv=fp8`:

- Startup: ~10 s load + repack, ~20 s to ready banner on v0.7.0.
- Correctness: `7*8 -> 56`, France capital -> `Paris`, clear-sky color -> `Blue`,
  Chinese self-introduction coherent (reasoning content + final answer).
- Decode: **34.0–34.2 tok/s** steady (greedy, CUDA Graph replay), matching the previous
  v0.6.4-fork level (~34.8 tok/s) within measurement noise.
- Prefill (steady clocks, request burst):
  - 21–23-token prompt: ~70 ms TTFT (~300–328 tok/s, small-GEMM path)
  - 916-token prompt: 0.461 s (~1,988 tok/s)
  - 1,277-token prompt: 0.547–0.560 s (~2,280–2,340 tok/s)
  - 2,419-token prompt (2 balanced chunks of ~1,210): 1.532 s (~1,579 tok/s)
- Sequential requests on the same server work (GDN state is reset per request).

Example:

```powershell
seppia.exe serve E:/LM_models/.../Qwen3.8-27B-...-Q4_K_M.gguf --ctx 4096 --no-vision --kv-grow off --quant kv=fp8
```

## Migration from the v0.6.4 fork

Upstream v0.7.0 refactored dense kernels and the model layer heavily; this port keeps the
Qwen3.8 model layer and re-applies only the minimal delta needed on the new base:

- **Moved as-is**: `src/models/qwen38/` (arch/config probe, GGUF loader, forward, engine
  with CUDA Graph decode + adaptive prefill chunk/arena, kernels, profiler) and
  `src/kernels/gdn/norm_gated_silu.cu` (GDN output gate uses **SiLU**; upstream's
  `rms_norm_gated_sigmoid*` stays untouched for other families). `gdn.h` declares
  `rms_norm_gated_silu`.
- **Registration**: `ArchFamily::qwen38` in `models/common/model.h`, family entry in
  `models/common/registry.cpp`, `seppia::open_engine()` interception in
  `src/engine/live.cpp`, and CMake targets `seppia_model_qwen38_host` /
  `seppia_model_qwen38`. `seppia_model_qwen38_host` is linked by
  `seppia_models_common_host` (private) and `seppia_engine_host`; `seppia_model_qwen38`
  is linked by `seppia_engine_cuda`.
- **Prefill without full-matrix dequant**:
  - ≥128-row chunks use upstream v0.7.0 native `nn::Linear` W8A8 path:
    `dequant_int8_rows` (s8tc → row-major int8 + per-row scale) → `quantize_act_int8`
    → fused sm_86+ `w8a8_gemm` (`mma.m16n8k32.s8`, fused scale + bf16 epilogue). This
    replaces the v0.6.4 fork's cuBLASLt-based W8A8 path.
  - 9..127-row chunks are routed back to `small_gemm_bf16` (s8tc GEMV tiles) in
    `nn/linear.cpp`; otherwise v0.7.0 falls back to full bf16 weight dequantization
    (~4× slower short-prompt TTFT).
- **Decode fast paths restored in `nn`**:
  - `nn/linear.cpp`: when a GEMV writes the final output without bias, call
    `gemv_bf16` directly (no float scratch + `f32_to_bf16` pass).
  - `nn/mlp.cpp`: the fork preserves the fused gate+up+SwiGLU GEMV
    (`prepare_q8_1` + `gemv_swiglu_bf16_prepared`, s8tc branch) for rows 1..8.
- **Shape support**: `k_q8_max_blocks` 512 → 576 (`gemv_common.cuh`); native GEMV
  accepts `cols == 5120` / `17408` (`gemv.cu` `supports_gemv` and `gemv_native.cu`
  dispatch). These are required for hidden 5120 / FFN 17408.
- **Engine API updates for v0.7.0**: `Engine::generate` callback `on_prefill` now takes
  `(int reused_tokens, int cache_created_tokens)`; `LiveStats` fields stay compatible.
- **Unchanged from the v0.6.4 fork**: adaptive prefill chunk (up to 2048) and arena
  sizing (224 MiB + 205 KiB/token, chosen from free VRAM after KV allocation), GDN
  state reset per request, balanced multi-chunk prompt split, CUDA Graph decode with
  device position scalar.

## Debug switches

- `QWEN38_NO_GRAPH=1`: disable CUDA Graph decode capture (eager forward; also disabled
  when `QWEN38_PROFILE=1`).
- `QWEN38_PROFILE=1`: per-stage timing (embed/norm/gdn/attn/mlp/head) per token, synced
  at each stage boundary (adds runtime overhead; for breakdowns only).
- `QWEN38_PEAK=1`: log prefill arena peak bytes per forward.
- `QWEN38_STATS=1`: log engine-side per-request `prefill/decode` seconds and tok/s.
- `QWEN38_GEMVBENCH=1`: startup microbenchmark of `gemv_bf16` / `gemv_f32` /
  `gemv_bf16_prepared` on `mlp_gate` (17408×5120), `mlp_down` (5120×17408),
  `gdn_qkv` (10240×5120), `gdn_z` (6144×5120).
- `QWEN38_PBENCH=1`: startup prefill microbenchmark over the 10 projection shapes
  (weighted by 48 GDN + 16 full-attention layers) at M=1024 and M=2048: logs
  `dequant_int8_rows`, `quantize_act_int8`, `w8a8_gemm` and `w8a8_gemm_s8tc` (fused)
  times plus weighted `old_total` vs `fused_total` (about 5 s of burn-in first to lift
  GPU clocks).
- `QWEN38_NO_W8A8_FUSED=1`: force the staged dequant + `w8a8_gemm` path.
- `QWEN38_FUSED_PREFILL_MAX_M=<int>`: max prefill rows for using the fused s8tc kernel
  (default 1280; longer chunks keep the amortised dequant path).
- Graph capture status is logged: `qwen38: CUDA graph captured` or a warning with the
  CUDA error string.

## Prefill dequant/GEMM split (measured 2026-12-16, RTX 3080 20 GB)

`QWEN38_PBENCH=1` measures the ten Qwen3.8 projection shapes weighted by their layer
counts (48 GDN + 16 full-attention layers, 24.33B projection weights):

| M | `dequant_int8_rows` | `quantize_act_int8` | `w8a8_gemm` | dequant+quant share |
|---:|---:|---:|---:|---:|
| 1024 | 124.2 ms | 17.5 ms | 256.1 ms | 35.6% (of 397.8 ms projections) |
| 2048 | 124.7 ms | 33.9 ms | 520.4 ms | 23.4% (of 678.9 ms projections) |

- Dequant cost is constant per chunk (weights don't depend on M). The original kernel read
  every s8tc tile twice (row-amax pass + write pass) at ~330–460 GB/s effective. GEMM
  achieves ~194 TOPS (≈82% of the 3080's 238 TOPS INT8 peak) at both sizes.
- Real profiles (`QWEN38_PROFILE=1`, ~890-token prompt, steady burst): gdn+attn+mlp =
  412 ms of which dequant+quant ≈ 141 ms (~34%); the remaining ~20 ms/layer across
  stages is attention/GDN/conv/SwiGLU/residual kernels. At ~900–1024 tokens dequant
  is ~30–33% of prefill wall; at a full 2048-token chunk it is ~21%.
- Decision on MMQ-style in-GEMM k-quant decode (Basalt/llama.cpp style): **rejected**.
  Ampere has no block-scaled MMA, so per-32-K-block scales force an fp32 epilogue per
  mma (llama.cpp MMQ does the same); our earlier block-scaled W8A8 experiment
  measured ~2× tensor time, which eats the dequant saving.

### Dequant kernel optimization (implemented)

- `weights::Dense::int8_row_scales` (mirrored in `nn::CodedTensor`, so `nn` views keep
  it) is filled once at load by `kernels::dense::s8tc_precompute_int8_row_scales`
  (`s8tc_int8_row_scales_kernel`: one amax pass over each 16-row tile, scale =
  amax/127). Qwen3.8's projections need ~3.9M rows = ~15.6 MB VRAM; other s8tc users
  (qwen4) leave it null and keep the old path. `dequant_int8_rows` dispatches to a
  single-pass cached kernel when the field is set, copying the scales (D2D) to the
  caller's `out_scales`.
- The cached kernel splits K freely to fill the SMs (`target_ctas = 12 × SMs`,
  `k_splits ≤ 32`); first version with a 2×SM target was 104.2 ms, the 12× target
  99.5 ms (fixes starved `mlp_down`, 320 tiles only).
- Measured with `QWEN38_PBENCH=1` (RTX 3080 20 GB):

  | M | before | after | note |
  |---:|---:|---:|---|
  | 1024 | 124.2 ms | 99.5 ms | -20%; `mlp_down` 0.585→0.427, `gdn_qkv` 0.282→0.205 |
  | 2048 | 124.7 ms | 99.9 ms | -20% |
  | 917-token prompt, steady burst (wall) | 461 ms (1,988 tok/s) | 429 ms (2,136 tok/s) | +7% |

- Rejected micro-variants: 4×4 lane-transpose to 16-byte `uint4` stores was slower
  (110.7 ms vs 104.2 ms) — stores weren't the limiter; kept 4-byte stores.
- Remaining staging cost: ~99.5 ms dequant + 17.5 ms quant per chunk (~31% of
  projection time at M=1024).

### Fused s8tc→int8 decode W8A8 GEMM (implemented)

`kernels::dense::w8a8_gemm_s8tc` (`src/kernels/dense/w8a8_gemm.cu`) reads weights
directly from `s8tc_16x32` tiles and decodes them into the swizzled int8 SMEM B tile
inside the GEMM K loop, removing the 24.3 GB int8 staging write+read per chunk. It is
used by `nn::Linear` when the weight has `int8_row_scales` (q4_k / q5_k / q6_k) and
the prefill step is at most `QWEN38_FUSED_PREFILL_MAX_M` (default 1280 rows).

- Pipeline: raw tile words (`ql`, `qh`, `dm`/`sc`) are prefetched into registers before
  the MMA section of each K step; decode work is split into 4-value "word tasks"
  (16 rows × 16 cols of an s8tc tile each, one per 32-lane warp) and interleaved between
  the MMA sub-steps so ALU work overlaps tensor work. Output SMEM offsets and per-row
  inverse scales are hoisted out of the K loop; out-of-range rows get `inv = 0` and a
  zeroed tile, producing zero bytes without branches.
- Decode math replaces int↔float conversion-pipe ops (the first bottleneck: 32 I2FP +
  32 F2I per warp per K step) with full-rate ALU magic-number conversion: `PRMT` places
  a byte into the low bits of `0x4B400000`, one `FADD` yields `float(b)`, and
  `fmaf(f, inv, 1.5*2^23)` rounds directly into the low byte so 3 `PRMT`s pack four int8
  values. Iteration count went 531 → 237 → 211 instructions per warp per K step
  (256x128, 4×4 warps), and ~29% slower than the bare GEMM remains decode ALU that
  cannot fully overlap.
- Configs and dispatch: `256x128` (1 CTA/SM, 4×4 warps), `256x64` (2 CTAs/SM),
  `128x128`, `128x64`, `64x64`. A wave-cost model picks the config (e.g. `256x64` wins
  partial-wave-heavy `N=5120` shapes by spreading the tail wave across 2× SMs; `256x128`
  wins `N=17408`). `512x32` was tried and rejected: quarter-tile decode per warp looked
  ideal, but halving `BN` doubles the int8 activation matrix re-reads from DRAM and it
  ran ~2.5× slower.
- Measured on RTX 3080 20 GB (`--ctx 4096 --kv fp8`, greedy outputs **identical** to the
  old dequant+GEMM path):
  - 395-token prompt, steady burst: **219–221 ms TTFT** (fused) vs 265–266 ms (old), ~17% faster.
  - 845-token prompt: **764 ms** vs 838 ms, ~9% faster.
  - `QWEN38_PBENCH=1`, M=1024: fused total 445.2 ms vs old total 459.8 ms (+3.2% in that
    thermal state); M=2048: 689.0 vs 637.3 ms (**-8.1%**) because the fixed 99.5 ms
    dequant pass amortises as M grows. Threshold 1280 keeps the old path for longer
    chunks; raise/lower it with `QWEN38_FUSED_PREFILL_MAX_M` or force off with
    `QWEN38_NO_W8A8_FUSED=1`.

## History / what the v0.6.4 fork contributed (retained in `main`)

The earlier fork (`main`, commit `4ad8f9a`) achieved prefill improvements with a
hand-written W8A8 path (`s8tc_dequant_int8_rows` + cuBLASLt int8 GEMM + i32→bf16
scaling) and adaptive chunk up to 2048 tokens. On v0.7.0 the same prefill outcome is
provided by upstream's fused `w8a8_gemm`, and the adaptive chunk/arena logic in
`src/models/qwen38/engine.cpp` is kept unchanged. Experiments rejected in that
milestone (block-scaled self-written W8A8, multi-stream dequant/GEMM overlap, SMEM
coalesced dequant store) remain documented in git history under `main`.

## Implementation map

- `src/models/qwen38/arch.h` — dimensions, layer schedule, default `ModelConfig`.
- `src/models/qwen38/probe.cpp` — `qwen35` / `qwen3_5` family detection, JSON and GGUF config.
- `src/models/qwen38/load.cpp` — GGUF weight loading into `weights::Dense`, norm vectors
  (GGUF stores offset RMSNorm `1+w` already baked), small alpha/beta projections dequantized to BF16.
- `src/models/qwen38/forward.cpp` — eager forward: embedding, GDN layers, gated GQA layers,
  dense SwiGLU MLP, final norm, LM head.
- `src/models/qwen38/engine.cpp` — `Engine` implementation (chunked prefill, decode loop,
  sampling/penalties, context auto-fit, CUDA Graph decode, debug switches).
- `src/models/qwen38/kernels.cu` — Q extraction (from interleaved Q+gate) with per-head RMSNorm.
- `src/kernels/gdn/norm_gated_silu.cu` — GDN gated RMSNorm with **SiLU** gate (Qwen3.5/3.8),
  added alongside the existing sigmoid variant used by Qwen4.
- `src/models/common/model.h`, `registry.cpp`, `engine/live.cpp`, `CMakeLists.txt` — family
  registration and engine dispatch (qwen38 paths bypass `LiveEngine` for now).

## Known limitations / next steps

1. **No speculative decoding yet**: DFlash2 (`Qwen3.8-27B-DFlash2` Q4_K_M/Q8_0 GGUF is
   available locally) and the native MTP layer are not wired in; decode is plain GEMV at
   ~34 tok/s (bandwidth-bound). v0.7.0 brings ready DFlash2/Suffix infrastructure to build on.
2. **No vision**: `mmproj` vision tower is not supported (`--no-vision`); text only.
3. **KV formats**: `bf16`/`fp8` only; upstream SealKV (`seal2`/`seal4` etc.) is not wired
   to this path yet.
4. **Weight formats**: GGUF only; q8_0 raw tensors currently rejected; HF safetensors and
   EXL3 loaders are not implemented for this family.
5. **Product features**: prefix reuse/parking, logprobs, `validate`/`ppl` integration and
   checkpoint APIs are not exposed yet (engine implements `Engine` directly rather than
   `ModelRuntime` + `LiveEngine`).
