# `sm86-rtx3080-20g` branch notes

## Purpose

Long-lived hardware-focused branch for **NVIDIA RTX 3080 20GB (`sm_86`, 20 GiB VRAM, 32 GiB host RAM)**.

Base:

- Seppia **v0.7.0** (`b6953c6`), imported through commit `3e4ed5d`
- Existing **Qwen3.8-27B dense** support from branch `qwen38-v070`
- Original v0.7.0 model paths remain available, including Qwen4-35B-A3B MoE and Inkling-2-Mini
- `src/models/qwen4/` is preserved unchanged from v0.7.0 so Qwen4 MoE stays on the v0.7.0 engine behavior; future Qwen4 optimizations are added on separate topic branches from here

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

## License

This branch remains under Seppia's **BUSL-1.1** license (`LICENSE`); preserve the license and copyright notices when redistributing. See `CLA.md` for the upstream contribution process if proposing changes back to `sfumato-ai/seppia`.