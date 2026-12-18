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

## License

This branch remains under Seppia's **BUSL-1.1** license (`LICENSE`); preserve the license and copyright notices when redistributing. See `CLA.md` for the upstream contribution process if proposing changes back to `sfumato-ai/seppia`.