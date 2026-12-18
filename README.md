<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="seppia-sm86" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">Seppia 的 RTX 3080 20G（sm_86）专用分支</h3>

<p align="center">
  <a href="#中文"><b>中文</b></a> · <a href="#english"><b>English</b></a>
</p>

---

## 中文

`seppia-sm86` 是 [Seppia](https://github.com/sfumato-ai/seppia) 的一个硬件导向分支，面向 **RTX 3080 20GB（sm_86）**，以 **Seppia v0.7.0（`b6953c6`）** 为基线，而不是从上游 `main` 切出来的。它做两件事：给 v0.7.0 补上 Qwen3.8-27B 稠密模型和 Qwen4 的 IQ 系列量化支持，再针对这张 20G 卡做调优。原有 v0.7.0 的模型路径（Qwen4-35B-A3B、Inkling-2-Mini）保持可用；sm86 相关改动默认由运行时开关门控，不开开关时行为与 v0.7.0 一致。

### 与上游的区别

| | 上游 Seppia | 本分支 |
| --- | --- | --- |
| 基线 | 上游 `main` | v0.7.0（`b6953c6`） |
| Qwen3.8-27B 稠密模型 | — | 支持 |
| Qwen4 MoE 的 IQ 系列量化 | v0.8 起 | 支持 IQ1_S 到 IQ3_S 全套（含 v0.7.0 原有格式） |
| IQ 的 `s8tc_16x256` 布局 | — | 7 种 IQ 格式均支持 |
| sm86 专用运行时开关 | — | 10 个，见下文与分支文档 |
| 目标硬件 | 24G–180G 多卡型 | RTX 3080 20GB（sm_86） |

上游 v0.7.0 之后的改动没有合入本分支；需要上游新功能请使用官方仓库。引擎的完整功能、CLI 参考和原始模型说明也以上游 README 与 [docs/CLI.md](docs/CLI.md) 为准。

### 适配的模型与量化

| 模型 | 结构 | 量化 | 备注 |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** | MoE，256 专家 / top-8，hidden 2048，inter 512 | **新增**：IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S<br>**沿用 v0.7.0**：IQ4_XS、IQ4_NL、Q2_K–Q6_K、Q8_0、BF16、MXFP4、NVFP4、FP8、EXL3 等 | 外置 PLE（Q4）+ mmproj BF16 + DFlash2 草稿模型。IQ3_S 导出为混合格式：主体 `iq3_s`，另有 `iq1_m` / `iq2_*` / `iq3_xxs` / `q4_k` 层 |
| **Qwen3.8-27B** | 稠密，64 层：48 层 Gated DeltaNet + 16 层门控全注意力，hidden 5120，FFN 17408 | bf16 / f16 / f32、Q4_K / Q5_K / Q6_K、IQ4_XS、IQ3_S、IQ2_XXS / IQ2_XS / IQ2_S、Q2_0（Ternary）<br>KV：bf16 / fp8 / seal4 / seal42 / seal3 / seal2 | 纯文本，权重全驻显存；支持 DFlash2 与内置原生 MTP 投机解码 |
| **Inkling-2-Mini** | 原 v0.7.0 | 原 v0.7.0 | 未改动，仅做回归确认 |

### 改了什么

**Qwen3.8-27B 稠密支持**：`qwen35` GGUF 架构的加载与推理，含 Gated DeltaNet / 全注意力混合层、量化稠密权重（含 Ternary Q2_0 与 Prism Hadamard 元数据）、全显存 KV、DFlash2 / 原生 MTP 投机解码，以及按实测峰值预算的 prefill arena。细节见 [docs/QWEN38.md](docs/QWEN38.md)。

**Qwen4 IQ 系列量化**：新增 7 种 IQ 格式（块大小 256）的 GGUF 解析、解码表、m=1 dp4a 解码快路径、`s8tc_16x256` 布局以及 prefill lane 解码。m>1 的 IQ dp4a 已实现但实测比通用 BF16 MMA 慢，默认关闭（`SEPPIA_SM86_IQ_MULTI_DP4A=1` 才启用）。

**RTX 3080 专项**：
- **有收益**：`SEPPIA_SM86_HEAD_S8TC=2` 省约 0.25 GiB 显存、速度中性；`SEPPIA_SM86_FUSED_M1=1` 让无草稿 m=1 解码快 9–10%（激活转 int8，数值路径与草稿模式一致，默认关闭）。
- **诊断探针**：`SEPPIA_SM86_PREFILL_TR`（强制 tile 高度 32 会慢约 18%）、`SEPPIA_SM86_PREFILL_GEMM`（强制 IQ4_XS 走 bf16 会使 32K 预填充慢 24.5%）。
- **测过但默认关闭**：均衡 chunk 切分、Direct-PLE 树验证、wide window 保持、SealKV prefill 解包缓存、m>1 IQ dp4a。

完整开关表与每项实测结论见 [docs/BRANCH_RTX3080_20G.md](docs/BRANCH_RTX3080_20G.md)。

### 速度测试（RTX 3080 20GB）

测试条件：`kv=seal4`、`ctx=262144`、`prefill-chunk=4096`、`moe-host-mb=1536`、`ple-io=direct`、外置 PLE Q4、seed 12345、1500 输出 token；草稿为 DFlash2 7 token。不同数值路径之间以每轮耗时为口径（`ms/轮 = decode_s / spec_graph replays`），tok/s 会随接受率浮动。

**Qwen4-35B-A3B 生成（中文写作 / Python 代码）**

| 量化 | 模式 | 中文写作 | 代码 | 32K 显存 |
| --- | --- | ---: | ---: | ---: |
| IQ3_S | DFlash2 草稿 7 | 98.0 tok/s · 17.35 ms/轮 · accept 0.68 | 190.6 tok/s · 21.49 ms/轮 · accept 3.10 | 15.2 GiB |
| IQ4_XS | DFlash2 草稿 7 | 103.4 tok/s · 16.04 ms/轮 · accept 0.64 | 239.4 tok/s · 18.69 ms/轮 · accept 3.46 | 19.4 GiB |
| IQ3_S | 无草稿 | 101.2 tok/s · 9.88 ms/轮 | 103.0 tok/s · 9.71 ms/轮 | 14.7 GiB |
| IQ3_S | 无草稿 + `FUSED_M1=1` | 111.1 tok/s · 9.00 ms/轮 | 114.8 tok/s · 8.71 ms/轮 | 14.7 GiB |
| IQ4_XS | 无草稿 | 130.6 tok/s · 7.66 ms/轮 | 135.2 tok/s · 7.40 ms/轮 | 19.0 GiB |

**Qwen4-35B-A3B 预填充**（无草稿，`prefill-chunk=4096`）

| 输入 token | IQ3_S | IQ4_XS |
| ---: | ---: | ---: |
| 4070 | 5977 tok/s | 6672 tok/s |
| 8102 | 6175 tok/s | 7889 tok/s |
| 32150 | 6110 tok/s | 7719 tok/s |

**Qwen3.8-27B**（greedy，`kv=seal4`）

| 量化 | 权重显存 | 解码（无投机） | 预填充 | 投机解码 |
| --- | ---: | ---: | ---: | ---: |
| IQ4_XS | 13.5 GiB | 41.6 tok/s（bf16）/ 41.2（seal4） | 2,290 tok/s @2048；2,575 @8192 | — |
| IQ3_XXS（GSQ-RCO） | 9.6 GiB | 53.9 / 53.3 tok/s | ~1,855 tok/s @8192 | DFlash2 约 131 tok/s |
| Q2_0（Ternary） | 7.3 GiB | 67.4 / 67.0 tok/s | 1,724 tok/s @8192 | 原生 MTP 79.4 tok/s |

一句话总结：IQ3_S 比 IQ4_XS 慢约 8–24%，换来 4.3 GiB 显存余量；差距来自 IQ 只能走 bf16 解码路径而 IQ4_XS 走 int8 MMA，属于结构性的。

### 构建

需要 CMake、CUDA 13.x（`sm_86`）以及 MSVC 2022（Windows）或 GCC/Clang（Linux）。

```bash
cmake --preset sm86
cmake --build --preset sm86
```

Windows 下先在 "x64 Native Tools Command Prompt for VS 2022" 或已加载 `vcvars64.bat` 的终端中执行。产物为 `build/sm86/seppia.exe`（Linux 为 `seppia`）。

### 文档与许可

- [docs/BRANCH_RTX3080_20G.md](docs/BRANCH_RTX3080_20G.md)：分支规则、运行时开关总表、各阶段实测记录
- [docs/QWEN38.md](docs/QWEN38.md)：Qwen3.8-27B 适配细节、KV 量化测量、调试开关
- 上游项目：[sfumato-ai/seppia](https://github.com/sfumato-ai/seppia)
- 许可：沿用上游 **BUSL-1.1**（见 [LICENSE](LICENSE)），保留原版权与许可声明

---

## English

`seppia-sm86` is a hardware-focused fork of [Seppia](https://github.com/sfumato-ai/seppia) for the **RTX 3080 20GB (sm_86)**, based on **Seppia v0.7.0 (`b6953c6`)** rather than upstream `main`. It adds Qwen3.8-27B dense support and Qwen4 IQ-series quantization support on top of v0.7.0, then tunes for the 20GB card. Original v0.7.0 model paths (Qwen4-35B-A3B, Inkling-2-Mini) remain available; every sm86 change is runtime-gated, so the default behaviour matches v0.7.0.

### How it differs from upstream

| | Upstream Seppia | This fork |
| --- | --- | --- |
| Base | upstream `main` | v0.7.0 (`b6953c6`) |
| Qwen3.8-27B dense | — | Supported |
| Qwen4 MoE IQ quantization | from v0.8 | Full IQ1_S–IQ3_S set (plus all original v0.7.0 formats) |
| IQ `s8tc_16x256` layout | — | All 7 IQ formats |
| sm86-specific runtime switches | — | 10, see below and the branch notes |
| Target hardware | 24–180 GB GPUs | RTX 3080 20GB (sm_86) |

Changes made after v0.7.0 upstream are not merged here; use the official repository if you need them. For full engine features, CLI reference and original model docs, refer to the upstream README and [docs/CLI.md](docs/CLI.md).

### Supported models and quantizations

| Model | Architecture | Quantizations | Notes |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** | MoE, 256 experts / top-8, hidden 2048, inter 512 | **New**: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S<br>**From v0.7.0**: IQ4_XS, IQ4_NL, Q2_K–Q6_K, Q8_0, BF16, MXFP4, NVFP4, FP8, EXL3, etc. | External PLE (Q4) + mmproj BF16 + DFlash2 drafter. The IQ3_S export is mixed-format: mostly `iq3_s`, with some `iq1_m` / `iq2_*` / `iq3_xxs` / `q4_k` layers |
| **Qwen3.8-27B** | Dense, 64 layers: 48 Gated DeltaNet + 16 gated full-attention, hidden 5120, FFN 17408 | bf16 / f16 / f32, Q4_K / Q5_K / Q6_K, IQ4_XS, IQ3_S, IQ2_XXS / IQ2_XS / IQ2_S, Q2_0 (Ternary)<br>KV: bf16 / fp8 / seal4 / seal42 / seal3 / seal2 | Text-only, all weights resident in VRAM; DFlash2 and built-in native MTP speculative decoding |
| **Inkling-2-Mini** | Original v0.7.0 | Original v0.7.0 | Untouched, regression-checked only |

### What changed

**Qwen3.8-27B dense support**: `qwen35` GGUF loading and inference, including the Gated DeltaNet / full-attention hybrid layers, quantized dense weights (with Ternary Q2_0 and Prism Hadamard metadata), all-in-VRAM KV, DFlash2 / native MTP speculative decoding, and a prefill arena budgeted from measured peaks. See [docs/QWEN38.md](docs/QWEN38.md).

**Qwen4 IQ-series quantization**: GGUF parsing, decode tables, an m=1 dp4a decode fast path, `s8tc_16x256` layout and prefill lane decoding for 7 IQ formats (block size 256). The m>1 IQ dp4a path is implemented but measured slower than the generic BF16 MMA path, so it is off by default (`SEPPIA_SM86_IQ_MULTI_DP4A=1` enables it).

**RTX 3080 tuning**:
- **Wins**: `SEPPIA_SM86_HEAD_S8TC=2` saves ~0.25 GiB of VRAM at neutral speed; `SEPPIA_SM86_FUSED_M1=1` speeds up no-draft m=1 decode by 9–10% (activation becomes int8, same numeric path as draft mode; off by default).
- **Diagnostic probes**: `SEPPIA_SM86_PREFILL_TR` (forcing tile height 32 is ~18% slower), `SEPPIA_SM86_PREFILL_GEMM` (forcing IQ4_XS to bf16 makes 32K prefill 24.5% slower).
- **Measured, off by default**: balanced chunk splitting, Direct-PLE tree verification, wide-window keep, SealKV prefill unpack cache, m>1 IQ dp4a.

The full switch table with per-item verdicts is in [docs/BRANCH_RTX3080_20G.md](docs/BRANCH_RTX3080_20G.md).

### Benchmarks (RTX 3080 20GB)

Setup: `kv=seal4`, `ctx=262144`, `prefill-chunk=4096`, `moe-host-mb=1536`, `ple-io=direct`, external PLE Q4, seed 12345, 1500 output tokens; DFlash2 draft with 7 tokens where enabled. Across different numeric paths, compare per-round time (`ms/round = decode_s / spec_graph replays`); tok/s varies with acceptance.

**Qwen4-35B-A3B generation (Chinese writing / Python code)**

| Quant | Mode | Writing | Code | VRAM @32K |
| --- | --- | ---: | ---: | ---: |
| IQ3_S | DFlash2 draft 7 | 98.0 tok/s · 17.35 ms/round · accept 0.68 | 190.6 tok/s · 21.49 ms/round · accept 3.10 | 15.2 GiB |
| IQ4_XS | DFlash2 draft 7 | 103.4 tok/s · 16.04 ms/round · accept 0.64 | 239.4 tok/s · 18.69 ms/round · accept 3.46 | 19.4 GiB |
| IQ3_S | no draft | 101.2 tok/s · 9.88 ms/round | 103.0 tok/s · 9.71 ms/round | 14.7 GiB |
| IQ3_S | no draft + `FUSED_M1=1` | 111.1 tok/s · 9.00 ms/round | 114.8 tok/s · 8.71 ms/round | 14.7 GiB |
| IQ4_XS | no draft | 130.6 tok/s · 7.66 ms/round | 135.2 tok/s · 7.40 ms/round | 19.0 GiB |

**Qwen4-35B-A3B prefill** (no draft, `prefill-chunk=4096`)

| Prompt tokens | IQ3_S | IQ4_XS |
| ---: | ---: | ---: |
| 4070 | 5977 tok/s | 6672 tok/s |
| 8102 | 6175 tok/s | 7889 tok/s |
| 32150 | 6110 tok/s | 7719 tok/s |

**Qwen3.8-27B** (greedy, `kv=seal4`)

| Quant | Weight VRAM | Decode (no spec) | Prefill | Speculative |
| --- | ---: | ---: | ---: | ---: |
| IQ4_XS | 13.5 GiB | 41.6 tok/s (bf16) / 41.2 (seal4) | 2,290 tok/s @2048; 2,575 @8192 | — |
| IQ3_XXS (GSQ-RCO) | 9.6 GiB | 53.9 / 53.3 tok/s | ~1,855 tok/s @8192 | DFlash2 ~131 tok/s |
| Q2_0 (Ternary) | 7.3 GiB | 67.4 / 67.0 tok/s | 1,724 tok/s @8192 | native MTP 79.4 tok/s |

Summary: IQ3_S is ~8–24% slower than IQ4_XS but frees 4.3 GiB of VRAM. The gap is structural — IQ3_S runs the bf16 decode path while IQ4_XS uses the int8 MMA path.

### Build

Requires CMake, CUDA 13.x (`sm_86`) and MSVC 2022 (Windows) or GCC/Clang (Linux).

```bash
cmake --preset sm86
cmake --build --preset sm86
```

On Windows, run from the "x64 Native Tools Command Prompt for VS 2022" or any shell with `vcvars64.bat` loaded. Output: `build/sm86/seppia.exe` (Linux: `seppia`).

### Docs & License

- [docs/BRANCH_RTX3080_20G.md](docs/BRANCH_RTX3080_20G.md): branch rules, runtime switch table, per-phase measurements
- [docs/QWEN38.md](docs/QWEN38.md): Qwen3.8-27B details, KV quantization measurements, debug switches
- Upstream: [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia)
- License: inherited **BUSL-1.1** (see [LICENSE](LICENSE)); original copyright and license notices retained