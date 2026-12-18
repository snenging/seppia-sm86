# Qwen3.8-27B dense support (Seppia v0.7.0 fork)

Last updated: 2026-12-18

This fork adds a **text-only, all-weights-in-VRAM** engine path for Qwen3.8-27B
(GGUF architecture `qwen35`) on top of **Seppia v0.7.0** (upstream `b6953c6`, imported as
commit `3e4ed5d`).

## What works

- **Model architecture**: 64 layers — 48 Gated DeltaNet layers + 16 gated full-attention
  layers (interval 4); hidden 5120, FFN 17408 (dense SwiGLU), vocab 248320; GDN
  16 QK heads / 48 V heads / head_dim 128 / conv_k 4; full attention 24 Q / 4 KV /
  head_dim 256, interleaved Q+gate, per-head QK RMSNorm, partial RoPE (rotary_dim 64,
  theta 1e7).
- **GGUF weight loading**:
  - `bf16` / `f16` / `f32` tensors, plus quantized dense tensors:
    `q4_k`, `q5_k`, `q6_k`, `iq4_xs`, `iq3_s`, `iq2_xxs`, `iq2_xs`, `iq2_s`,
    and `q2_0` (GGUF type 42, used by the Ternary-Bonsai model).
  - **Prism Hadamard metadata** (`prism.hadamard.version` 1/2, block size 1024,
    normalized Sylvester–Walsh transform, sign widths/values and optional
    `gdn_v_grouped` / inverse-weight names) is detected and applied for Ternary Q2_0.
  - Default dense weight layout is **raw row-major** (`QWEN38_S8TC=1` opts back into
    `s8tc_16x32` repack; on IQ4_XS/IQ3_S that adds roughly 4 GiB and may leave no room
    for KV/drafter).
  - Raw `q8_0` tensors are still rejected; HF safetensors / EXL3 are not supported for
    this family.
- **KV cache (all-VRAM)**:
  - `bf16`, `fp8`, `seal4`, `seal42`, `seal3`, `seal2`.
  - Compatibility mapping: `int8` / `k8v4` → `fp8`; `int4` / `fp4` / `tq4` → `seal4`;
    `tq3` → `seal3`.
  - SealKV prefill uses a persistent unpack cache for multi-chunk prompts
    (`QWEN38_NO_UNPACK_CACHE=1` disables it).
- **Speculative decoding** (greedy only: `temperature <= 0`, no forced tokens,
  constraints or logit modifiers; `QWEN38_NO_SPEC=1` disables):
  - External **DFlash2** drafter: auto-discovered or supplied via `--drafter-path`
    (int4 weights, block size 8, tap layers `[5, 19, 33, 47, 61]`, ~1.1 GiB VRAM reserve).
  - Embedded **native MTP** block (`blk.64`, `nextn_predict_layers=1`) when no external
    DFlash2 drafter is used; default `max_tokens = 7` (range 1–7 via drafter options /
    `SEPPIA_DRAFT_TOKENS`).
- **Runtime features**: `seppia serve` HTTP server, OpenAI-compatible chat completions,
  greedy/temperature sampling, shared repetition/presence/frequency penalties and logit
  bias, stop ids, callbacks and cancellation; sequential requests reset GDN/MTP state.
- **Prefill**: manual `--prefill-chunk` / `SEPPIA_PREFILL_CHUNK`, default **2048**,
  clamped to `[32, 8192]`; no auto-probing or silent step-down. Arena + tap buffers are
  budgeted from a measured peak (`measure_prefill_arena_bytes`), and startup fails with
  a clear message if the chosen chunk does not fit. Multi-chunk prompts are split into
  balanced chunks.

## Verified models and performance (RTX 3080 20 GB, sm_86)

All numbers below are steady-state after warm-up, greedy (`temperature=0`), RTX 3080
20 GB. `free VRAM` is the engine-reported free memory after weight load and before KV /
arena / drafter allocation. `no-spec decode` uses `QWEN38_NO_SPEC=1` and `--drafter none`.

| Model | Weight VRAM | Free VRAM after load | No-spec decode | Prefill | Speculative decode |
|---|---:|---:|---:|---:|---:|
| IQ4_XS (`Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf`) | 13,853 MiB | 4,899 MiB | **41.6 tok/s** bf16 / **41.2** seal4 | seal4: 2,290 tok/s @ chunk 2048; 2,575 @ 8192 | — |
| Orca GSQ-RCO (`...IQ3_XXS-v2.1.gguf`) | 9,847 MiB | 8,767 MiB | **53.9 tok/s** bf16 / **53.3** seal4 (3372-token prompt) | seal4: ~1,855 tok/s @ chunk 8192 | DFlash2: **~131 tok/s** (96 gen, 81 accepted / 13 rounds) |
| Ternary Q2_0 (`...Q2_0-mtp.gguf`) | 7,490 MiB | 11,275 MiB | **67.4 tok/s** bf16 / **67.0** seal4 | seal4: 1,724 tok/s @ chunk 8192; 1,481 @ 2048 (6695-token prompt) | native MTP: **79.4 tok/s** (96 gen, 80 accepted / 14 rounds) |

Notes:

- Decode measurements use a 121-token prompt + 256 generated tokens unless noted;
  long-prompt checks (3372 tokens) stay within ~1% for IQ4_XS and Orca.
- The earlier Q4_K_M baseline model remains supported by the k-quant kernels, but the
  primary optimized targets are IQ4_XS / IQ3_S (Orca GSQ-RCO) / Q2_0 (Ternary).
- Greedy token-alignment acceptance: strict token-for-token equality with plain decode
  currently **fails** for DFlash2/MTP (first divergence 16–105 tokens even with bf16;
  batched verify kernels are not bit-identical to m=1 decode). The speculative
  `max_tokens` off-by-one count was fixed; see `docs/SPEC_ALIGNMENT.md`.

## CHUNK scaling and prefill arena

IQ4_XS + seal4 prefill speed on a 6,695-token prompt (gen=1), and the measured arena
sizes after the arena fix:

| CHUNK | IQ4_XS bf16 prefill | IQ4_XS seal4 prefill | Notes |
|---:|---:|---:|---:|
| 1024 | 2,238 tok/s | 2,101 tok/s | small chunks lose GEMM efficiency |
| 2048 | 2,442 tok/s | 2,290 tok/s | default, safe baseline |
| 4096 | 2,687 tok/s | 2,502 tok/s | best speed/VRAM trade-off |
| 8192 | 2,756 tok/s | 2,575 tok/s | +3% over 4096 for much more arena |

- Post-fix measured arena: IQ4_XS chunk 8192 = **1,360 MiB**; Orca chunk 8192 =
  **1,456 MiB**; Ternary Q2_0 chunk 8192 = **2,336 MiB**, chunk 2048 = **768 MiB**.
- Before the measured-arena fix, Ternary Q2_0 with chunk 4096/8192 failed with
  `bump: overflow`. After the fix both chunks run, and the IQ4_XS regression output
  hash is unchanged.

## KV quantisation measurements and reliability

Decode overhead from seal4 vs bf16 is about **1–1.5%**; prefill overhead is about
**6–7%**. Examples:

- IQ4_XS: decode 41.6 → 41.2 tok/s; prefill @ chunk 2048: 2,442 → 2,290 tok/s.
- Orca GSQ-RCO: decode 53.9 → 53.3 tok/s (3372-token prompt).
- Ternary Q2_0: decode 65.7 → 64.9 tok/s; short-prompt bf16 67.4 / seal4 67.0.

Determinism (same short prompt, `temperature=0`, `ctx 4096`, `chunk 8192`,
`QWEN38_NO_SPEC=1`, `--drafter none`):

- `bf16` and `fp8`: repeatable across all runs (fp8 25/25 identical hash).
- `seal4`: 5/5 short and 5/5 long consistent after the arena fix; before the fix,
  repeated runs produced different hashes alongside the arena overflow.
- `seal2`: 17 runs total, 16 consistent and 1 divergent (output length 929 vs 934).
- `seal3` 5/5 and `seal42` 6/6 consistent, but sample size is small.

The seal core kernels (`seal_codec.cuh`, `seal_pack.cu`, `gqa_pack.cu`, `gqa_decode*.cu`,
`gqa_prefill.cu`, `kv.h`) are byte-identical to upstream Seppia v0.7.0; Qwen3.8 only adds
format mapping and glue. The low-frequency `seal2` divergence therefore appears to be an
upstream seal-path issue rather than a Qwen3.8 adaptation regression, but the exact
kernel line has not been isolated yet. Prefer `bf16`/`fp8` when bit-exact repeatability
is required.

## Debug switches

- `QWEN38_NO_GRAPH=1`: disable decode CUDA Graph capture.
- `QWEN38_PROFILE=1`: per-stage timing (embed/norm/gdn/attn/mlp/head; disables graph).
- `QWEN38_PEAK=1`: log prefill arena peak bytes per forward.
- `QWEN38_STATS=1`: log `prefill/decode` timing and speculative round/accept counts.
- `QWEN38_NO_SPEC=1`: disable DFlash2 and native MTP speculation.
- `QWEN38_NO_DRAFT_GRAPH=1`: disable drafter-side CUDA Graph.
- `QWEN38_NO_UNPACK_CACHE=1`: disable seal prefill unpack cache.
- `QWEN38_ROW_MAJOR=1`: force all quantized weights to stay raw row-major.
- `QWEN38_S8TC=1`: opt into s8tc weight repacking (higher VRAM, not default).
- `QWEN38_GEMVBENCH=1` / `QWEN38_PBENCH=1`: startup decode/prefill microbenchmarks.
- `QWEN38_NO_W8A8_FUSED=1` / `QWEN38_FUSED_PREFILL_MAX_M=<int>`: prefill kernel controls
  (s8tc path; default max rows 1280).
- `QWEN38_VEC_RESIDENT=<int>` / `QWEN38_WPR_GEMV=1`: GEMV occupancy/layout experiments.
- `QWEN38_SPEC_SELFTEST=1`, `QWEN38_SPEC_DEBUG=1`, `QWEN38_SPEC_DUMP=<path>`,
  `QWEN38_TAP_DELTA=<int>`, `QWEN38_SKIP_TAPS=1`: speculative-decoding diagnostics.
- `QWEN38_TRACE=1` / `QWEN38_TOKTRACE=1`: request/decode tracing.

## Implementation map

- `src/models/qwen38/arch.h` — dimensions, layer schedule, KV format mapping, config.
- `src/models/qwen38/probe.cpp` — `qwen35` / `qwen3_5` detection and config parsing.
- `src/models/qwen38/load.cpp` — GGUF loading, Prism Hadamard metadata, MTP block,
  Iq4 row scales, norm vectors, row-major/s8tc selection.
- `src/models/qwen38/forward.cpp` — prefill/decode forward, GDN/GQA layers, dense MLP,
  MTP forward, tap collection, seal step, measured prefill arena (`forward_ctx`,
  `measure_prefill_arena_bytes`).
- `src/models/qwen38/engine.cpp` — `Engine` implementation: chunked prefill, decode loop,
  CUDA Graph, DFlash2/native-MTP spec loops, GDN state replay, sampling, arena/chunk
  validation.
- `src/models/qwen38/kernels.cu` — Q extraction + per-head RMSNorm.
- `src/kernels/gdn/norm_gated_silu.cu` — GDN gated RMSNorm with **SiLU** gate.
- `src/kernels/dense/iq_ext.cu`, `iq3s_grid.cuh`, `iq_grids.cuh`,
  `gemv_iq2xs_fast.cuh`, `hadamard.cu` — IQ/Q2_0 dequant/GEMV and Hadamard kernels.
- `src/kernels/dense/` — dp4a/MMA GEMV, fused SwiGLU, q8 activation quant,
  `s8tc` repack and fused W8A8 GEMM paths.
- `src/kernels/attn/gqa_prefill_seal.cu`, `gqa_qsa.h` — seal prefill unpack cache.
- `src/models/common/dflash2*` — DFlash2 drafter integration and kernels.
- `src/engine/live.cpp`, `src/models/common/model.h`, `registry.cpp`, `CMakeLists.txt` —
  engine dispatch and build wiring.
- `docs/QWEN38_SPEC_HANDOFF.md` — current handoff notes, benchmarks and open items.

## Known limitations / next steps

1. **SealKV non-determinism**: rare `seal2` divergence remains; root cause not isolated.
   Needs a single-layer / kernel-level repeatability test and/or upstream model repro.
2. **No vision**: `mmproj` vision tower is unsupported (`--no-vision`); text only.
3. **Weight formats**: GGUF only; raw `q8_0` rejected; no HF safetensors or EXL3 loader.
4. **KV aliases**: `int8` currently maps to `fp8`, not a true int8 cache.
5. **Memory trade-off**: IQ4_XS leaves only ~4.9 GiB after load; chunk 8192 + large ctx
   + external drafter can exceed VRAM, so keep chunk 2048 or lower the chunk if startup
   reports insufficient arena/tap space.
6. **Product features**: prefix reuse/parking, logprobs, `validate`/`ppl` integration and
   checkpoint APIs are not exposed yet (engine implements `Engine` directly rather than
   `ModelRuntime` + `LiveEngine`).

## History

The original v0.6.4 fork targeted Q4_K_M and added a hand-written W8A8 prefill path,
balanced chunking, CUDA Graph decode, and fused GEMV/SwiGLU. After migration to the
v0.7.0 base, this fork added multi-quant GEMV/dequant paths (IQ4_XS, IQ3_S, IQ2 family,
Q2_0/Hadamard), SealKV formats and prefill unpack cache, DFlash2 and native MTP
speculation, measured prefill arena sizing, and the current CHUNK defaults. Earlier
dequant/s8tc microbenchmark details remain available in git history (`dad3409` and
earlier commits) and in `docs/` history files.