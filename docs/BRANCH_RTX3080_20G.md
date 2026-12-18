# `sm86-rtx3080-20g` branch notes

## Purpose

Long-lived hardware-focused branch for **NVIDIA RTX 3080 20GB (`sm_86`, 20 GiB VRAM, 32 GiB host RAM)**.

Base:

- Seppia **v0.7.0** (`b6953c6`), imported through commit `3e4ed5d`
- Existing **Qwen3.8-27B dense** support from branch `qwen38-v070`
- Original v0.7.0 model paths remain available, including Qwen4-35B-A3B MoE and Inkling-2-Mini
- `src/models/qwen4/` keeps the v0.7.0 baseline behavior by default; sm86 topic changes are runtime-gated via `src/models/common/sm86_flags.h` (see the Qwen4 optimization log below)

## Optimization rules

1. Keep hardware optimizations runtime-gated by capability and memory budget (`sm_86`, VRAM size/available budget, explicit CLI/env override if needed).
2. Do not hardcode a GPU product name or a single model filename as the only enable condition.
3. Preserve existing behavior and outputs for other hardware and for original v0.7.0 models.
4. Keep model-specific changes under `src/models/<family>/`; shared kernel changes must remain valid for other models.
5. Record any fast-path/fallback decision through the engine's performance telemetry; do not add silent fast-path bypasses.
6. Keep one logical change per topic branch and merge only after the compatibility and benchmark checks below.

## Branch layout

- `sm86-rtx3080-20g`: integration branch
- Topic branches:
  - `opt/sm86-qwen4-moe`
  - `opt/sm86-prefill`
  - `opt/sm86-sealkv`
  - `opt/sm86-dflash2`
- `qwen38-v070`: base Qwen3.8 v0.7.0 branch (kept untouched)
- `qwen4-iq-moe-v080`: local v0.8.0 experiment backup (not merged into this branch)

## Compatibility and benchmark checklist

Before merging a topic branch:

1. Build/test the changed area on RTX 3080 20GB with the `sm86` preset.
2. Run the repository checks from `CONTRIBUTING.md`:
   - style/lint checks (`scripts/style_scan.py`, `scripts/perf_lint.py`, relevant `scripts/test_*.py`)
   - CPU tests where applicable (`ctest -L cpu`)
   - CUDA tests/sanitizers and spill checks when touching CUDA, loaders, or MoE placement
3. Qwen3.8 smoke test: load and generate text/code with the existing Qwen3.8 test model.
4. Qwen4 IQ4_XS regression test on the same machine:
   - load with `--ple-io direct` and external PLE
   - 32K prefill
   - 5000-token Chinese writing and code generation
   - no-draft and draft modes
   - record decode tok/s, prefill tok/s, VRAM, pinned host RAM, and graph/spec state
5. At least one original v0.7.0 model smoke test (for example Qwen4-35B-A3B or Inkling-2-Mini) to confirm default behavior is unchanged.
6. Comparisons must use identical model, quantization, context length, sampling parameters, speculator, cache state, and GPU.

Reference baseline measured on this RTX 3080 20GB machine with the vanilla v0.7.0 engine for Qwen4-35B-A3B IQ4_XS, `ctx=262144`, `prefill_chunk=4096`, `ple-io=direct`, `kv=seal4`, 5000 tokens at temperature 0.7, thinking off:

| Mode | Layout | Writing (tok/s) | Code (tok/s) |
| --- | --- | ---: | ---: |
| No draft | 7 tail MoE layers, 3.29 GiB pinned host | 132.1 | 132.7 |
| DFlash2 draft (7 tokens) | 7 tail MoE layers, 3.29 GiB pinned host | 115.3 | 231.1 |

These numbers are a reference only; re-run them on this branch before using them for regression comparisons.

## Qwen4 optimization log (2026-12-18)

First Qwen4 topic batch implemented on `sm86-rtx3080-20g`. All changes are additive and gated; default (no env) keeps v0.7.0 Qwen4 behavior.

Switches (`src/models/common/sm86_flags.h`):

| Env | Default | Purpose |
| --- | --- | --- |
| `SEPPIA_SM86_HEAD_S8TC` | `0` | `1`: prefer s8tc q6k for `m>1`; `2`: also use s8tc argmax/sampling head and skip the pruned unembed table (~0.25 GiB VRAM saved) |
| `SEPPIA_SM86_BALANCED_PREFILL_CHUNKS` | off | Split Qwen4 prefill into equal chunks instead of `chunk_cap` plus tail |
| `SEPPIA_SM86_DIRECT_PLE_TREE` | off | DFlash2 tree verification with direct-PLE tree-spec staging (`qwen4: spec tree verify=ON (direct-PLE staging)` log) |
| `SEPPIA_SM86_DFLASH2_WIDE_KEEP` | off | Preserve `tree_wide_win_` across same-state `set_tree_mode` calls; decouple wide window from explicit `--draft-tokens < 15` |
| `SEPPIA_SM86_PREFILL_UNPACK_CACHE` | off | Persistent per-full-layer BF16 K/V unpack cache for chunked SealKV prefill (`seal prefill unpack cache=...` log) |
| `SEPPIA_SM86_PREFILL_UNPACK_HEADROOM_MB` | `256` | Extra free-VRAM headroom required before allocating the unpack cache |

Test setup: Qwen4-35B-A3B IQ4_XS, `kv=seal4`, `--ctx 262144 --prefill-chunk 4096 --moe-host-mb 1536 --ple-io direct`, external PLE Q4, `max_tokens=5000`, temperature 0.7, top_p 0.95, thinking off; DFlash2 `--draft-tokens 7` where enabled. Each writing request hit `finish=stop` early at a different length, so tok/s and acceptance are compared per decode second; run-to-run variance is about ±5%.

Decode results:

| Config | Writing tok/s | Code tok/s | Accept (writing/code) | VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: |
| v0.7.0 branch default, no draft | 132.1 | 133.6 | — | 18.97 |
| Branch default, DFlash2 chain (build default) | 110.0 | 250.3 | 0.71 / 3.74 | 19.37–19.45 |
| `SEPPIA_SM86_HEAD_S8TC=2`, chain | 108.3 | 254.2 | 0.68 / 3.88 | 19.12–19.19 |
| `SEPPIA_SM86_DFLASH2_WIDE_KEEP=1`, chain | 111.0 | 241.3 | 0.74 / 3.83 | 19.45 |
| `SEPPIA_SM86_DIRECT_PLE_TREE=1`, chain replaced by tree | 98.3 | 212.8 | 1.09 / 3.55 | 19.34 |

Prefill results (draft off unless noted; prompt requests generated ~8K/16K tokens):

| Config | Prompt tokens | prefill_s | tok/s |
| --- | ---: | ---: | ---: |
| Default chunks (`SEPPIA_SM86_BALANCED_PREFILL_CHUNKS` off) | 4166 | 0.787 | 5293 |
| Balanced chunks | 4166 | 0.831 | 5013 |
| Default chunks | 8102 | 1.031 | 7858 |
| Balanced chunks | 8102 | 1.034 | 7836 |
| Default chunks | 16118 | 2.049 | 7866 |
| Balanced chunks | 16118 | 2.054 | 7847 |
| Default chunks, draft off (32K baseline) | 32150 | 4.447 | 7230 |
| Default chunks, draft off (64K baseline) | 64262 | 8.653 | 7427 |
| Unpack cache on, draft off (same build/session) | 8102 | 1.242 | 6523 |
| Unpack cache off, draft off (same session) | 8102 | 1.083 | 7481 |
| Unpack cache on, draft off (same session) | 16118 | 2.074 | 7771 |
| Unpack cache off, draft off (same session) | 16118 | 1.996 | 8075 |
| Unpack cache on, draft on + `HEAD_S8TC=2` | 8102 | 1.260 | 6430 |
| Unpack cache on, draft on + `HEAD_S8TC=2` | 16118 | 2.118 | 7610 |

Conclusions from this batch:

- `HEAD_S8TC=2` is the only clear win: saves ~0.25 GiB VRAM with neutral decode/prefill speed, and its writing/code outputs were coherent. Keep env-gated for now; it frees enough headroom to fit the 314 MiB unpack cache with draft active.
- Direct-PLE tree verification works correctly (full 5000-token writing/code runs and coherent output; `accept` rose for writing) but is 10–15% slower than chain verification because every tree round needs tree-spec D2H, host PLE row staging, and extra sync. Keep default off; do not invest in segmented shortlist / dual-image PLE overlap until this overhead is reduced.
- Balanced chunk splitting is neutral at exact 4K multiples and ~5% slower at 4166 tokens (smaller M tiles reduce GEMM efficiency; the old small tail chunk is cheap). Keep default off.
- `DFLASH2_WIDE_KEEP` showed no measurable gain in the current chain path with `--draft-tokens 7` (wide window is only used when tree mode/wide verification triggers); keep default off.
- The SealKV unpack cache activates (e.g. `158 MiB tokens=8097` / `314 MiB tokens=16113`) and produces correct outputs, but is net negative at 8K and 16K (-3% to -13%): per-request allocation/free and forced chunk-0 unpack outweigh saved unpack work; Qwen4 prefill is attention-bound. Keep default off; only revisit if the cache becomes persistent and 32K+ prefill is enabled.

## Qwen4 IQ series MoE support (phase 4, 2026-12-18)

Model inspected: `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-abliterated.gguf`. Despite the filename it is a mixed-format GSQ-RCO export: most expert gate/up/down tensors are `iq3_s`, some are `iq3_xxs`; layer 1 gate/up are `iq1_m`; layer 0/2 gate/up are `iq2_xxs`; layer 3 gate/up are `iq2_xs`; layer 4/22 gate/up are `iq2_s`; layer 40 is `q4_k`; down layers 15/35 include `iq3_xxs` and other layers include `iq2_s`/`iq2_xxs`.

Implemented (all additive; existing formats and v0.7 default paths unchanged):

- `ExpertFormat` and `quant_blocks.cuh`: added `iq1_s` (50 B), `iq1_m` (56 B), `iq2_xxs` (66 B), `iq2_xs` (74 B), `iq2_s` (82 B), `iq3_xxs` (98 B), `iq3_s` (110 B), all with block size 256; GGUF type mapping and `storage_to_expert()` updated.
- New `src/kernels/common/quant_decode.cuh`: `decode8_*` and `dp4a_256_*` for all seven formats. Uses the v0.7 `iq_grids.cuh` / `iq3s_grid.cuh` tables. Important: v0.7 `k_iq1s_grid` stores signed int8 bytes (`0xff/0x00/0x01`) while v0.8 uses 4-bit codes, so IQ1 decode reads signed bytes directly and adds `delta`; do not copy v0.8's nibble logic.
- `src/kernels/moe/decode_formats.cuh`: generic `decode_row_chunk32` fallback for the seven IQ formats (used by generic up/down and wgemm fallback).
- `src/kernels/moe/wgemm.cu`: prefill-only lane4 IQ decode (`decode_iq_chunk32_lane4`) inside `wgemm_generic_body`; each lane decodes only the 4 bf16x2 words needed by its MMA fragment. Mapping: `byte_off = (c & 1) * 2`, `hi_word = (c >= 2)`.
- `src/kernels/moe/up_kquant.cu` / `down_kquant.cu` and `up.cu` / `down.cu`: m=1 decode fast path for IQ formats using shared q8 activation + `iq_dp4a_256`; IQ1 delta term uses `delta * sum(q8)` per 32-value block. m>1 (including DFlash2 verify batches) still uses the generic BF16 MMA decode path.
- No IQ format has an `s8tc_16x256` layout path; IQ models load in row-major layout.

Benchmarks (same RTX 3080 20G profile: `kv=seal4,vision=int8`, `ctx=262144`, `moe-host-mb=1536`, `prefill-chunk=4096`, `ple-io=direct`, external PLE Q4; 5000 max output tokens, temperature 0.7, top_p 0.95, thinking off; writing ends at `finish=stop` early unless noted):

| Test | Writing tok/s | Code tok/s | Accept (writing/code) | VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: |
| IQ3_S no draft (2819 / 3112 tokens) | 133.4 | 134.8 | — | 14.66 |
| IQ3_S DFlash2 draft 7 (5000 / 2557 tokens) | 133.6 | 194.4 | 1.21 / 3.26 | 15.17–15.18 |
| Reference IQ4_XS no draft | 132.1 | 132.7 | — | — |
| Reference IQ4_XS DFlash2 draft 7 | 115.3 | 231.1 | — | — |

Prefill results (draft off, `--skip-decode`; final build):

| Prompt tokens | prefill_s | tok/s | VRAM (GiB) |
| ---: | ---: | ---: | ---: |
| 32150 (32K test) | 5.653 | 5687 | 14.82 |
| 64262 (64K test) | 11.166 | 5755 | 15.09 |
| IQ4_XS baseline 32K / 64K | 4.447 / 8.653 | 7230 / 7427 | — |

Conclusions:

- The mixed IQ3_S model loads, produces coherent Chinese writing and Python code, and fits comfortably below the 20 GiB VRAM limit with `kv=seal4`.
- Removing the IQ3_S prefill lane4 bottleneck raised short-prompt prefill from ~2.25k to ~2.5k tok/s and gives 5.69k / 5.76k tok/s at 32K / 64K, still ~21–22% below IQ4_XS because IQ table lookups and per-subblock scales cost more than q4_k/q6_k arithmetic.
- m=1 dp4a fast path lifts short decode from ~107–119 to ~119–127 tok/s; long-form no-draft writing/code (~133 tok/s) matches IQ4_XS. With DFlash2 draft, code reaches 194 tok/s (+44% vs no draft) while writing acceptance stays low (~1.21) and is flat vs no draft.
- Remaining Phase 4/5 work: add an IQ fast path for m>1 draft verification (currently generic MMA), optionally extend IQ formats to s8tc or optimize IQ prefill table lookups, then proceed to phase 5 fused s8tc/wgemm threshold, row-scale precompute, and small-M path selection experiments.

### Phase 4 wrap-up: m>1 IQ dp4a and IQ s8tc layout (2026-12-18)

- m>1 IQ dp4a fast path (`moe_up_iq_multi_fast_kernel` / `moe_down_iq_multi_fast_kernel`) was implemented and tested with 7 IQ formats. On this mixed IQ3_S model with DFlash2 draft 7 it is consistently slower per spec round than the generic BF16 MMA path (writing +3.5–5.1%, code +6.9–8.6%), because generic BF16 tensor-core MMA covers 16 tokens per instruction while dp4a processes tokens one by one. The m>1 fast path is therefore **opt-in** via `SEPPIA_SM86_IQ_MULTI_DP4A=1` and disabled by default; the m=1 IQ dp4a fast path remains enabled by default.
- `s8tc_16x256` layout support added for all seven IQ formats (`iq1_s/iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s`). Tiles keep the compact raw block bytes (`16 x block_bytes`, 50/56/66/74/82/98/110 B per row) in `MoeS8tcTileIQRaw<kBlockBytes>` aliases; repack, trait/dispatch, `s8tc_repack_lane`, `s8tc_mma_tile_sb`, `decode_s8tc_row_chunk32`, and `wgemm` prefill paths are wired up. Uniform 32-column-scale formats use a single s8 int8 MMA; formats with two 16-column half scales (`iq1_m`, `iq2_xs`, `iq2_s`) split the MMA into low/high halves. IQ1's ±0.125 delta is folded into scaled int8 weights (`8*q ± 1`, scale `/8`). Prefill uses a lane4 IQ decoder directly from the s8tc tile row; naive quarter decoding initially regressed long prefill by ~9% due to 4x redundant table lookups, and switching to the lane4 path recovered it.
- IQ3_S final A/B (same seed 12345, 1500 max tokens, DFlash2 draft 7; per-round timing is decode_s / spec_graph replays):
  - Generic layout: writing 16.090 s / 919 rounds = 17.51 ms/round (93.2 tok/s, accept 0.61); code 7.791 s / 360 = 21.64 ms/round (192.4 tok/s, accept 3.16).
  - s8tc layout: writing 15.303 s / 882 = 17.35 ms/round (98.0 tok/s, accept 0.68); code 7.865 s / 366 = 21.49 ms/round (190.6 tok/s, accept 3.10). Decode per-round gain is ~0.7–0.9%; tok/s differences come mainly from changed acceptance under the different numeric path.
- Prefill final A/B (draft off, warmed same-session sequence, `prefill-chunk=4096`, VRAM 14.82 GiB at 32K for both):

| Prompt tokens | Generic prefill_s / tok/s | IQ s8tc prefill_s / tok/s | s8tc delta |
| ---: | ---: | ---: | ---: |
| 4070 | 0.697 s / 5839 | 0.681 s / 5977 | +2.4% |
| 8102 | 1.342 s / 6037 | 1.312 s / 6175 | +2.3% |
| 32150 | 5.396 s / 5958 | 5.262 s / 6110 | +2.5% |

- Verification: IQ3_S loads with mixed IQ+q4_k formats in s8tc layout, produces coherent Chinese writing and Python code with draft on (m>1) and no draft (m=1), and 4K/8K/32K prefill requests complete normally. Default build enables IQ s8tc for supported shapes; `SEPPIA_SM86_IQ_MULTI_DP4A` defaults off.

## License

This branch remains under Seppia's **BUSL-1.1** license (`LICENSE`); preserve the license and copyright notices when redistributing. See `CLA.md` for the upstream contribution process if proposing changes back to `sfumato-ai/seppia`.