# seppia-sm86

Seppia 的 **RTX 3080 20G（`sm_86`）+ 32G RAM** 特调仓库，基于上游 [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia)。本仓库不是上游 README 的副本，主要记录本 fork 相对上游的改动、适配的模型架构、量化挡位和实测速度。

预编译包见 [Releases](https://github.com/snenging/seppia-sm86/releases)：

| Release | 分支 / 提交 | 版本 | 资产 |
|---|---|---|---|
| [`sm86-v0.8.0-r1`](https://github.com/snenging/seppia-sm86/releases/tag/sm86-v0.8.0-r1)（Latest） | `sm86` @ `5f72b519` | `seppia v0.8.0` | Windows x64 zip（含 `seppia.exe` + `cublasLt64_13.dll` + `cudart64_13.dll` + 许可/声明/README） |
| [`dense-v0.8.0`](https://github.com/snenging/seppia-sm86/releases/tag/dense-v0.8.0) | `dense` @ `dense-v0.8.0` | `seppia v0.8.0`（Qwen3.8 dense） | 同上 |
| [`dense-v0.7.0`](https://github.com/snenging/seppia-sm86/releases/tag/dense-v0.7.0) | `dense` @ `44aa6172` | `seppia v0.7.0`（Qwen3.8 dense） | 同上 |

压缩包不包含模型权重、PLE、mmproj、DFlash2；校验值见各 Release 附带的 `SHA256SUMS.txt`。

## 分支布局

| 分支 | 基线 | 用途 |
|---|---|---|
| `main` | 上游 `upstream/main` = `e0e19aaa` | 纯上游镜像，不放本地提交 |
| `sm86`（默认） | 上游 v0.8.0 `e0e19aaa` + 3 个提交 | Qwen4-35B-A3B MoE + RTX 3080 20G sm86 特调主线 |
| `dense` | 上游 v0.7.0 `b6953c6` + Qwen3.8 适配 | Qwen3.8-27B dense 独立产品线 |

`dense` 不并入 `sm86`：上游 v0.8 的 `src/models/qwen35` 是 Qwen3.5/3.6 MoE（GGUF arch `qwen35`），而 Qwen3.8-27B dense 的 GGUF arch 名同样是 `qwen35`，直接合入会与 `qwen38` probe 冲突；两条线保持独立，未来需要时另开移植分支。

---

## 对上游做的改动

### `sm86` 分支：v0.8.0 + 3 个 sm86 端口提交

上游 v0.8.0 的官方预编译 exe 在 32G 主机上会因 #334 fail-closed MoE host spill 校验拒载 Qwen4（要求约 18.6 GiB pinned host，而本机安全预算约 5.8 GiB）。本分支在 `e0e19aaa` 之上移植了 3 个提交：

| 提交 | 改动 | 关键点 |
|---|---|---|
| `a3f10b72` | hybrid MoE spill 显存规划器 | 前缀整层驻留显存，仅尾部放不下的层做 LRU + fetch_scratch；host pinned 预算只按实际溢出层计算，并加 `kv_growth_reserve`；适配 CPU 规划器单测。32G 主机恢复可加载 |
| `e108ec5a` | PLE-direct CUDA Graph + DFlash2 codebook 覆盖 | 非 UVA 的 `--ple-io direct` 不再禁用 Qwen4 decode/spec CUDA Graph；新增 `SEPPIA_DFLASH2_CODEBOOK_QUANT=int4|int8|bf16` |
| `5f72b519` | fetch-scratch 槽位合并为 LRU 缓存 | 规划器仍输出 `primary_vram_slots + fetch_scratch_slots`，加载时合并为单一 LRU 池；尾层每层缓存从 87/256 提升到 151/256（同显存预算下），早期测试代码 165.7 → 217.4 tok/s |

运行参数层面的适配（不改代码）：

- `SEPPIA_PRUNED_UNEMBED=0` 省约 0.25 GiB 静态显存；配合 `--vram-reserve 512mb`，无草稿尾层 7 → 6、开草稿 10 → 9，同 seed 输出与默认一致。
- v0.8 CLI：`--vision dynamic --vision-path PATH`（旧的 `--vision PATH` 写法被拒）；不要传旧 `--moe-host-mb 1536`。
- 旧 v0.7 fork 的 `SEPPIA_SM86_*` 开关、fused-m1、`s8tc_16x256` 布局未搬入 v0.8 主线（上游 0.8 已重写 roofline/MTP/batch）；旧 v0.7 状态归档在 tag `sm86-v0.7.0`。

### `dense` 分支：Qwen3.8-27B dense（基于 v0.7.0）

相对 v0.7 vendored 基线（`3e4ed5d9`）约 70 个文件 `+12,046 / -171`，其中 `src/models/qwen38` 为 11 个新文件，注册 family 为 `ArchFamily::qwen38`。

- 文本专用、全权重驻留 VRAM 的 Qwen3.8-27B dense 路径（GGUF arch `qwen35`）
- GGUF 权重加载：`bf16/f16/f32`，以及 `q4_k / q5_k / q6_k / iq4_xs / iq3_s / iq2_xxs / iq2_xs / iq2_s / q2_0 / pq2_0 / ptq1_0` 等（含 PrismML 三元格式）
- 支持 Ternary Q2_0 的 Prism Hadamard 元数据（`prism.hadamard.version` 1/2，block 1024，归一化 Sylvester–Walsh 变换）
- KV 全 VRAM：`bf16 / fp8 / seal4 / seal42 / seal3 / seal2`；SealKV prefill 带持久 unpack 缓存（多 chunk prompt）
- 投机解码（仅 greedy）：外部 DFlash2 drafter（int4 block 8，tap layers `[5,19,33,47,61]`，约 1.1 GiB 预留）或内置 native MTP（`blk.64`，默认最多 7 tokens；MTP shortlist 支持 `q6_k/q8_0/q4_k/q5_k/q3_k/q4_0/q5_0/iq4_xs/q2_0/pq2_0/ptq1_0`）
- 默认权重排布为 raw row-major（`QWEN38_S8TC=1` 可切回 `s8tc_16x32` repack，但会多占约 4 GiB 显存）
- `--prefill-chunk` 默认 2048，范围 `[32, 8192]`；按实测峰值预算 arena
- 限制：不支持 raw `q8_0`；不支持 HF safetensors / EXL3；纯文本，不含视觉
- 已知限制：DFlash2 / MTP 的 greedy 投机解码与 plain decode 并非逐 token 完全一致（首次分歧 16–105 token，batched verify kernel 非 bit-identical），详见 [docs/QWEN38.md](https://github.com/snenging/seppia-sm86/blob/dense/docs/QWEN38.md) 与 [docs/SPEC_ALIGNMENT.md](https://github.com/snenging/seppia-sm86/blob/dense/docs/SPEC_ALIGNMENT.md)

---

## 适配的模型架构

| 分支 | 模型 | 架构要点 | 执行方式 |
|---|---|---|---|
| `sm86` | Qwen4-35B-A3B MoE | 40 层 MoE；外部 Q4 PLE 表；DFlash2 草稿 | 上游 v0.8 kernel；混合 MoE spill（前缀层独占 VRAM + 尾层 LRU 缓存） |
| `dense` | Qwen3.8-27B dense（GGUF arch `qwen35`） | 64 层 = 48 Gated DeltaNet + 16 gated full-attention（interval 4）；hidden 5120；FFN 17408 dense SwiGLU；vocab 248320；GDN 16 QK / 48 V heads、head_dim 128、conv_k 4；full attention 24 Q / 4 KV heads、head_dim 256、Q+gate 交错、per-head QK RMSNorm、partial RoPE（rotary_dim 64，theta 1e7） | 文本专用、全权重驻留 VRAM；seal 系列 KV；DFlash2 或 native MTP 投机解码 |

---

## 量化挡位

### Qwen4-35B-A3B（`sm86`）

| 项 | 实测 / 推荐挡位 | 说明 |
|---|---|---|
| 模型权重 | `UD-IQ4_XS`（主推）；`GSQ-RCO-IQ3_S`（混合格式） | IQ4_XS 使用分片命名 GGUF（测试目录仅存 00001-of-00002，v0.8 加载器要求分片齐全，本机用无分片后缀单文件硬链接指向 shard 00001 加载）；IQ3_S 为 mostly iq3_s + iq3_xxs/iq1_m/iq2_xxs/iq2_xs/iq2_s/q4_k 混合层 |
| KV cache | `kv=seal4` | 本分支实测组合 `--quant kv=seal4,draft=int4,vision=int8`；其他上游档位未重新标定 |
| 草稿模型 | DFlash2，`draft=int4`，`--draft-tokens 7` | `SEPPIA_DFLASH2_CODEBOOK_QUANT=int4|int8|bf16` 可覆盖 codebook 量化格式；`--drafter none` 为无草稿模式 |
| 视觉权重 | `vision=int8` + `--vision dynamic` 层流式 | mmproj BF16 外置 |
| 静态 VRAM | `SEPPIA_PRUNED_UNEMBED=0` + `--embed-host` + `--vram-reserve 512mb` | 相对默认省约 0.25 GiB，尾层 7→6 / 10→9 |

### Qwen3.8-27B dense（`dense`）

| 项 | 支持 / 实测挡位 | 说明 |
|---|---|---|
| 模型权重格式 | `bf16 / f16 / f32`；`q4_k / q5_k / q6_k / iq4_xs / iq3_s / iq2_xxs / iq2_xs / iq2_s / q2_0` | 实测模型：IQ4_XS（FIT-13.5G）、Orca GSQ-RCO IQ3_XXS-v2.1、Ternary Q2_0-mtp；raw `q8_0` 拒绝 |
| KV cache | `bf16 / fp8 / seal4 / seal42 / seal3 / seal2` | 兼容别名：`int8`、`k8v4` → `fp8`；`int4`、`fp4`、`tq4` → `seal4`；`tq3` → `seal3` |
| 投机解码 | DFlash2 外部 drafter（int4）或内置 native MTP（1–7 tokens） | 仅 greedy 路径；可用 `QWEN38_NO_SPEC=1` / `--drafter none` 关闭 |
| 权重排布 | 默认 raw row-major；`QWEN38_S8TC=1` 可启用 `s8tc_16x32` repack | repack 会额外占用约 4 GiB，20G 卡上可能挤占 KV/草稿空间 |

---

## 测试速度

测试环境：**RTX 3080 20G（sm_86）/ Windows 11 / 32 GB RAM / CUDA 13.3 / 驱动 621.47**。除非另注，v0.8 数据来自同口径 A/B（`temperature=0.7`、`top_p=0.95`、`max_tokens=5000`、`seed=12345`、`enable_thinking=false`；prefill 为 greedy `max_tokens=1`，`--ctx 262144 --prefill-chunk 4096 --ple-io direct`）。

### `sm86` — Qwen4-35B-A3B IQ4_XS（v0.8 端口最终参数）

| 配置 | 布局 / pinned host | 写作 tok/s（ms/round, accept） | 代码 tok/s（ms/round, accept） | Prefill 8K / 16K / 32K tok/s |
|---|---|---:|---:|---:|
| v0.8 无草稿（`PRUNED=0`, `r512`） | 6/40 尾层，162/256 slots × 6，2.89 GiB | 124.0（8.06 ms） | 128.6（7.78 ms） | 7943 / 8479 / 8256 |
| v0.8 DFlash2 k=7（`PRUNED=0`, `r512`） | 9/40 尾层，165/256 slots × 9，4.11 GiB | 102.8（17.15 ms, 0.75） | 248.4（18.57 ms, 3.61） | 7537 / 8055 / 7870 |
| v0.7 参考，无草稿 | 7/40 尾层，120/256 slots × 7，3.29 GiB | 130.3（7.68 ms） | 133.8（7.48 ms） | 7273 / 7824 / 7628 |
| v0.7 参考，DFlash2 k=7 | 7/40 尾层，120/256 slots × 7，3.29 GiB | 103.5（15.87 ms, 0.63） | 236.1（18.95 ms, 3.48） | 7138 / 7657 / 7473 |

- 相对 v0.7：开草稿时代码 tok/s 约 **+5%**、每轮快约 2%；写作原始 tok/s 持平但每轮慢约 8%（本版尾层 9 vs 7）；prefill 快约 5%。
- 无草稿时 decode 每轮比 v0.7 慢 4–6%，prefill 快 8–9%；纯无草稿长上下文对速度敏感时 v0.7 仍略优。
- `SEPPIA_PRUNED_UNEMBED=0`：相同时 seed 输出内容/token 数与默认一致（3975/3278、3024/2848）。
- IQ3_S（GSQ-RCO，全驻留）：DFlash2 k=7 + `--vram-reserve 768mb`，0/40 尾层，显存 18.94/20.00 GiB，代码 225.8 tok/s（20.2 ms/round，accept 3.56，3566 tokens）。
- Argus 实测（v0.8 开草稿 `PRUNED=0` r512）：就绪时内存用 16.69 GiB / 可用 15.21 GiB，GPU 19547/20253 MiB；32K prefill 后内存用 17.67 GiB / 可用 14.23 GiB，GPU 19733 MiB、100%、45.4°C、295.8 W；v0.7 开草稿 32K 后内存可用仅 12.18 GiB，v0.8 多约 2 GiB 余量。

### `dense` — Qwen3.8-27B dense（RTX 3080 20G）

稳态 greedy（`temperature=0`），除非另注为 121-token prompt + 256 生成；`free VRAM` 为权重加载后、KV/arena/drafter 分配前的空闲显存。

| 模型（权重挡位） | 权重 VRAM | 加载后空闲 | 无投机 decode（bf16 / seal4） | Prefill（seal4） | 投机 decode |
|---|---:|---:|---:|---:|---:|
| IQ4_XS（FIT-13.5G） | 13,853 MiB | 4,899 MiB | 41.6 / 41.2 tok/s | 2,290 @chunk2048；2,575 @8192 | — |
| Orca GSQ-RCO IQ3_XXS-v2.1 | 9,847 MiB | 8,767 MiB | 53.9 / 53.3 tok/s | ~1,855 @8192 | DFlash2：**~131 tok/s**（96 gen，81 accepted / 13 rounds） |
| Ternary Q2_0-mtp | 7,490 MiB | 11,275 MiB | 67.4 / 67.0 tok/s | 1,724 @8192；1,481 @2048（6695 prompt） | native MTP：**79.4 tok/s**（96 gen，80 accepted / 14 rounds） |

IQ4_XS + seal4 prefill chunk 扫描（6,695-token prompt，gen=1）：`1024：2,101`、`2048：2,290`、`4096：2,502`、`8192：2,575 tok/s`（默认 2048，4096 为速度/显存折中）。

---

## 快速使用

模型权重、PLE、mmproj、DFlash2 均需自备，下载压缩包后直接使用包内 `bin\seppia.exe`（已附 CUDA 13 运行库）。

### `sm86`：Qwen4-35B-A3B（IQ4_XS + DFlash2 推荐参数）

```bat
set SEPPIA_PRUNED_UNEMBED=0
bin\seppia.exe serve <IQ4_XS.gguf> ^
  --quant kv=seal4,draft=int4,vision=int8 --embed-host ^
  --ctx 262144 --prefill-chunk 4096 ^
  --ple-path <PLE-Q4.gguf> --ple-io direct ^
  --drafter dflash2 --drafter-path <DFlash2-BF16> --draft-tokens 7 ^
  --vision dynamic --vision-path <mmproj-BF16.gguf> ^
  --vram-reserve 512mb --port 8100
```

无草稿：去掉 drafter 参数，改为 `--drafter none --quant kv=seal4,vision=int8`。

### `dense`：Qwen3.8-27B dense

```bat
bin\seppia.exe serve <Qwen3.8-27B-dense.gguf> ^
  --quant kv=seal4 --drafter none --prefill-chunk 4096 --port 8100
```

需要 DFlash2 投机解码时加 `--drafter-path <DFlash2-BF16>`（仅 greedy）。

### 源码编译（`sm86`，v0.8）

环境：Windows 11 x64、VS2022 `vcvars64.bat`、CUDA 13.3、Ninja。

```bat
cmake --preset sm86 -DSEPPIA_BUILD_TESTS=OFF
cmake --build build/sm86 -j 12
```

CPU 规划器单测：`cmake --preset cpu-tests` 后跑 `build-cpu\Debug\test_gpu_memory_plan.exe`。

---

## 文档与许可

- `sm86` CLI 与环境变量：[docs/CLI.md](docs/CLI.md)
- `dense` Qwen3.8 支持与性能说明：[dense:docs/QWEN38.md](https://github.com/snenging/seppia-sm86/blob/dense/docs/QWEN38.md)
- `dense` 采样对齐：[dense:docs/SPEC_ALIGNMENT.md](https://github.com/snenging/seppia-sm86/blob/dense/docs/SPEC_ALIGNMENT.md)
- 上游项目：[sfumato-ai/seppia](https://github.com/sfumato-ai/seppia)
- 许可证沿用上游 [LICENSE](LICENSE)（BUSL-1.1，含商业使用门槛条款）；预编译包同时附带 `THIRD_PARTY_NOTICES.txt`。