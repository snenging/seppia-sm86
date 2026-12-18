# Qwen3.8 引擎交接文档（2026-12-18）

状态：**多量化模型、SealKV、DFlash2/MTP、prefill arena 修复均已在工作区实现并验证，代码与文档已提交。**
唯一未关闭项是 SealKV 家族的低频非确定性（见 §5）。

## 1. 仓库与构建

- 仓库：`E:/AID/Xengines/seppia-qwen38`
- 二进制：`build/sm86/seppia.exe`（最新构建 2026-12-18 09:20，含以下全部改动）
- 构建（VS 2022 DevCmd）：

```powershell
cmd /c '"D:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\Tools\VsDevCmd.bat" -arch=x64 && cmake --build E:\AID\Xengines\seppia-qwen38\build\sm86 --config Release -j 12'
```

- 本地测试脚本：`E:/tmp/kv_chunk_bench.py`（不在 repo 里）；repo 根目录另有 `_*.py`
  调试/自测脚本。
- 运行测速时确认关闭豆包/系统动画，测完确认没有残留 `seppia` 进程。

## 2. 当前支持能力

### 模型与量化

- 架构：Qwen3.8-27B / GGUF `qwen35`，48 GDN + 16 gated GQA 层，dense SwiGLU，
  partial RoPE，head_dim 256。
- 已验证模型：
  - IQ4_XS：`E:/LM_models/SC117/Qwen3.8-27B-Uncensored-FIT-GGUF/Qwen3.8-27B-Uncensored-FIT-13.5G-IQ4_XS.gguf`
  - Orca GSQ-RCO：`E:/LM_models/RentedNoodle/Qwen3.8-27B-OrcaRouter-GSQ-RCO-IQ3_XXS-Uncensored/Qwen3.8-27B-OrcaRouter-GSQ-RCO-IQ3_XXS-v2.1.gguf`
  - Ternary Q2_0：`E:/LM_models/kelsey1337/Ternary-Bonsai-2.5-27B-Uncensored-MTP-GGUF/Ternary-Bonsai-2.5-27B-Uncensored-Q2_0-mtp.gguf`
  - 早期 Q4_K_M 模型仍兼容，但不再是优化主线。
- 稠密量化格式：`q4_k/q5_k/q6_k`、`iq4_xs`、`iq3_s`、`iq2_xxs/iq2_xs/iq2_s`、
  `q2_0`（GGUF type 42）；Ternary 的 `prism.hadamard` 元数据（block 1024、signs、
  inverse/gdn_v_grouped）已接入。默认 row-major 权重；`QWEN38_S8TC=1` 才重新启用
  s8tc 重排（IQ4/IQ3 会多占约 4 GiB）。

### KV 与 SealKV

- `qwen38/arch.h` 支持：`bf16 / fp8 / seal4 / seal42 / seal3 / seal2`。
- 映射：`int8/k8v4 → fp8`；`int4/fp4/tq4 → seal4`；`tq3 → seal3`。
- seal prefill 多 chunk 时走持久化 unpack cache；`QWEN38_NO_UNPACK_CACHE=1` 关闭。

### 投机解码

- 外部 **DFlash2**：自动发现或 `--drafter-path` 指定；int4、block=8、tap 层
  `[5,19,33,47,61]`，约 1.1 GiB VRAM reserve。
- 原生 **MTP**：模型带 `blk.64` 且没有外部 DFlash2 时启用；`max_tokens`
  默认 7（1–7，可由 drafter 选项/`SEPPIA_DRAFT_TOKENS` 调整）。
- 仅在 greedy（`temperature <= 0`，无 forced/constraint/logit modifier，
  且未设 `QWEN38_NO_SPEC=1`）时启用。

### Prefill CHUNK 与 Arena

- 手动设置：`--prefill-chunk` 或 `SEPPIA_PREFILL_CHUNK`；**默认 2048**，范围
  `[32, 8192]`，不自动探测、不静默降档；装不下会在启动时报所需/可用字节数。
- arena 由 `forward_ctx` measure-only 实测峰值后分配（旧固定估算已移除）。

## 3. 最新实测数据（RTX 3080 20 GB，greedy，无投机）

| 模型 | 加载权重 | 加载后可用 VRAM | 无投机 Decode | Prefill |
|---|---:|---:|---:|---:|
| IQ4_XS | 13,853 MiB | 4,899 MiB | 41.6 tok/s bf16 / 41.2 seal4 | seal4 2,290 @ chunk 2048，2,575 @8192 |
| Orca GSQ-RCO | 9,847 MiB | 8,767 MiB | 53.9 bf16 / 53.3 seal4（3372 提示） | seal4 ~1,855 @8192 |
| Ternary Q2_0 | 7,490 MiB | 11,275 MiB | 67.4 bf16 / 67.0 seal4 | seal4 1,724 @8192（6695 提示） |

投机速度：

- Orca + 外部 DFlash2：**~131 tok/s**（96 gen，13 轮，接受 81；无投机约 54）。
- Ternary + 原生 MTP：**79.4 tok/s**（96 gen，14 轮，接受 80；无投机约 67）。
- 逐 token 对齐验收：**严格逐 token 未通过**（DFlash2/MTP/bf16 均在前 16–105 token 分叉），详见 `docs/SPEC_ALIGNMENT.md`；另修复了投机路径 `max_tokens` 少输出 1 token 的计数 bug。

Prefill chunk 对比（IQ4_XS，6695-token 提示）：

| CHUNK | bf16 | seal4 |
|---:|---:|---:|
| 1024 | 2,238 tok/s | 2,101 tok/s |
| 2048 | 2,442 tok/s | 2,290 tok/s |
| 4096 | 2,687 tok/s | 2,502 tok/s |
| 8192 | 2,756 tok/s | 2,575 tok/s |

- seal4 相比 bf16：decode 约 -1–1.5%，prefill 约 -6–7%。
- 实测 arena 峰值（修复后）：IQ4_XS chunk8192 = 1,360 MiB；Orca chunk8192 =
  1,456 MiB；Ternary chunk8192 = 2,336 MiB、chunk2048 = 768 MiB。
- Ternary 在修复前 chunk4096/8192 会 `bump: overflow`，现已正常跑通；IQ4 回归
  输出 hash 未变。

## 4. 已做优化与重测结论

保留：

- 多量化 GEMV/dequant（IQ4_XS、IQ3_S/GSQ-RCO、IQ2 系列、Q2_0 + Hadamard）；
- q8 激活量化、融合门控 SwiGLU、GDN/norm 融合、CUDA Graph decode；
- seal prefill unpack cache、实测 arena、手动 CHUNK 默认 2048；
- DFlash2 与原生 MTP 两条投机路径。

关闭动画后重新测试（详细日志在 `E:/tmp/option_*.log`）：

- `QWEN38_VEC_RESIDENT=4`：无收益；IQ4 42.3→42.5（噪声），Orca 默认 55.0，
  cap4 降到 49.5；保持默认自动 occupancy。
- CUDA Graph：普通 decode 开图约快 7–8%（IQ4 39.5→42.2，Orca 50.9→55.1）；
  MTP 79.7 vs 79.6、DFlash2 131.1 vs 131.4，差异在噪声内；保持开启。
- Q2_0 微调：base 67.7；unroll2 66.1、动态 smem 64.6、split4 61.7，均变慢并回退；
  Hadamard 1024-thread shuffle 68.7 vs 67.5，收益太小，恢复基线。

## 5. 未关闭问题：SealKV 低频非确定性

实测（短提示 121 / `ctx4096` / `chunk8192` / `QWEN38_NO_SPEC=1` / `--drafter none`，
`temperature=0`，256 tokens）：

- `bf16`、`fp8` 重复稳定（fp8 累计 25/25 一致）。
- `seal4`：arena 修复后短 5/5、长 5/5 一致；修复前曾出现多次 hash 不一致。
- `seal2`：累计 17 次中 16 次一致，1 次输出长度 929（正常 934），hash 不同。
- `seal3` 5/5、`seal42` 6/6 一致，但样本仍少。

源码归属：

- `seal_codec.cuh`、`seal_pack.cu`、`gqa_pack.cu`、`gqa_decode.cu`、
  `gqa_decode_tc.cu`、`gqa_decode_device.cuh`、`gqa_prefill.cu`、`include/seppia/kv.h`
  等与上游 `3e4ed5d (Seppia v0.7.0)` 完全一致；上游 qwen4/inkling2 原本就使用 seal。
- Qwen3.8 只新增 `arch.h` 的格式映射和 `seal_step_all_layers` 接入；
  测试配置（单 chunk）不会走我们改过的 `gqa_prefill_seal.cu` unpack-cache 分支。
- 结论：该问题指向原引擎 seal 路径，在 Qwen3.8 上暴露；具体竞态/未初始化行尚未定位。
  需要单层 seal codec/pack/decode 重复性测试，或用上游 qwen4/inkling2 同配置复现。
  在根因定位前，要求逐比特可复现的场景优先用 `bf16`/`fp8`。

## 6. 后续待办

1. 定位并修复 seal 路径低频非确定性（优先 `seal2` 复现）。
2. 给 DFlash2 / 原生 MTP 补 greedy 输出与普通 decode 的逐 token 对齐验收。
3. 按需更新 `docs/QWEN38.md` 中的性能数字；保持本交接文档与最新 benchmark 同步。
4. 不要把 IQ4/IQ3 默认改回 s8tc；除非确认显存档位足够（IQ4 加载后仅剩 4.9 GiB）。