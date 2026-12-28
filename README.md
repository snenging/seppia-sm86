# seppia-sm86

Seppia 的 `sm_86` 分支，面向 RTX 3080 20G。当前主线基于上游 **v0.8.6**（稳定标签 `v0.8.6` = `d0a32cde`，本机构建 `build/v086-sm86/seppia.exe`；已发布预编译包仍为 [`sm86-v0.8.4`](https://github.com/snenging/seppia-sm86/releases/tag/sm86-v0.8.4)），保留 Qwen3.8 适配；针对 **Muse-Glimmer-1.5-30B 的 INT4-Q4_K、UD-IQ4_XS** 两种量化格式写了定制路径，速度比上游的通用策略更快，但相对 llama.cpp 没有领先太多。同一二进制继续支持 Qwen4-35B-A3B 等上游模型。`dense` 分支已冻结为历史参考。

| 项目 | 说明 |
| --- | --- |
| 最新发布 | [`sm86-v0.8.4`](https://github.com/snenging/seppia-sm86/releases/tag/sm86-v0.8.4)（Windows 预编译包；v0.8.6 迁移记录 `seppia_v086_sm86_migration_20261227.md` 存于外层工作区 `Xengines/docs/`） |
| 平台 | Windows x64 · CUDA 13.3 · `sm_86` |
| 实机环境 | RTX 3080 20G（20479 MiB）/ 32 GB RAM / Windows 11 |
| 许可证 | BUSL-1.1，见 [LICENSE](LICENSE)；预编译包附带 `THIRD_PARTY_NOTICES.txt` |

## 特性

- **Muse-Glimmer INT4-Q4_K / UD-IQ4_XS 定制路径**：针对这两种量化格式写了定制路径，速度比上游的通用策略更快（相对 llama.cpp 没有领先太多）。INT4-Q4_K 保留 raw Q4_K 行主序（不再走上游 s8tc 预重排，省约 1.55 GiB 显存）；Q4_K few-row MMA GEMV 覆盖 m=2..15，m=16 走上游 `native_wide` 通用分派（Q4_K 仍落到本地 wide few-row 内核）；所有 Muse 量化档位默认自动把 `token_embd.weight` 留在主机共享内存（约省 0.7～2.5 GiB 显存，`--embed-host off` 可关闭）；`pruned_unembed` 默认关闭；默认 `prefill-chunk=2048`，用户设置只作上限，不按显存/草稿自动压小。
- **Muse DFlash2**：支持 5 层 tap 采集、256 行草稿上下文投影、逐层 KV 环、selector codebook 默认放主机 UVA（省 50.9 MiB）、强门控宽 suffix；代码任务推荐 `--quant kv=bf16,draft=int4 --draft-tokens 7`。
- **Qwen3.8-27B dense**：GGUF `Q4_K_M` / `IQ4_XS` / `IQ3_S` / `IQ3_XXS` / `IQ2` 系列、三值 `PQ2_0` / `PTQ1_0` / `Q2_0`；KV 支持 `bf16` / `fp8` / `seal4` / `seal42` / `seal3` / `seal2`；原生 MTP、DFlash2（safetensors / GGUF 草稿）与 suffix hybrid；v0.8.6 已适配调用方持有 Q8 workspace。
- **Qwen4-35B-A3B**：MoE + host-streamed PLE；支持 NVFP4 / FP8 / GGUF、MTP、Hybrid DFlash2+Suffix、Vision；保留混合 gate/up 专家体积 probe 修复。
- **上游 v0.8.6 能力**：保留弹性 VMM 显存规划、前缀 KV 复用、磁盘 L3 KV（本地 v6 分块恢复校验）、结构化输出、folded LoRA、`logprobs`、CUDA Graph、OpenAI 兼容 serve，并合入 v0.8.6 的 3-GPU parity、elastic VMM 与 spill prefill 修复。

## 快速开始

模型权重、PLE、mmproj、DFlash2 草稿均需自备。

### Muse-Glimmer-1.5-30B INT4-Q4_K + DFlash2（推荐）

```bat
set SEPPIA_PRUNED_UNEMBED=0
bin\seppia.exe serve <Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf> ^
  --drafter dflash2 ^
  --drafter-path <dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf> ^
  --quant kv=bf16,draft=int4 --draft-tokens 7 ^
  --ctx 4096 --prefill-chunk 2048 --max-batch 1 ^
  --default-effort low --vram-reserve-mib 1024 --port 8100
```

- 代码任务用 `kv=bf16` 接受率最高；重复文本可试 `kv=fp8`。无草稿用 `--drafter none`。
- `--prefill-chunk` 是上限：默认 2048，手动设 512/1024/4096 都按你的值执行；4096 更快但峰值显存多约 187 MiB。
- 所有 Muse 量化档位（INT4-Q4_K / UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_M / UD-IQ3_XXS / UD-Q3_K_XL / GSQ-RCO-IQ3_S）默认自动启用主机 embedding，无需再传 `--embed-host on`；冷门场景可显式 `--embed-host off` 关闭。

### Qwen3.8-27B dense · 2K 上下文 + MTP

```bat
bin\seppia.exe serve <Qwen3.8-27B-CRACK-IQ4_XS.gguf> ^
  --quant kv=bf16 --drafter mtp --draft-tokens 7 ^
  --ctx 2048 --embed-host --max-batch 1 --port 8099
```

### Qwen3.8-27B dense · 2K 上下文 + DFlash2 GGUF

```bat
bin\seppia.exe serve <Qwen3.8-27B-CRACK-Q4_K_M.gguf> ^
  --quant kv=bf16 --drafter dflash2 ^
  --drafter-path <Qwen3.8-27B-DFlash2-Q4_K_M.gguf> ^
  --draft-tokens 7 --ctx 2048 --embed-host --max-batch 1 --port 8099
```

- DFlash2 也支持 `<Qwen3.8-27B-DFlash2-BF16>` 目录和 `Q8_0.gguf`；非 `dflash-*.gguf` 命名请显式传 `--drafter-path`。
- 三值模型（`PQ2_0 / PTQ1_0 / Q2_0`）跳过 DFlash2；多模态加 `--vision-path <mmproj-BF16.gguf>`（不需要时加 `--no-vision`）。
- 长上下文自行调大 `--ctx`；Q4_K_M + DFlash2 在 2048 ctx 下峰值显存已到约 19.2 GiB，贴近 20G 上限。

### Qwen4-35B-A3B · IQ4_XS + DFlash2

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

## 性能实测

### Muse INT4-Q4_K（RTX 3080 20G，Argus，同模型同草稿对照上游 v0.8.3）

配置：`--effort low`、`kv=bf16`、`ctx 4096`、`--prefill-chunk 2048`、`--embed-host on`、`--max-batch 1`、`--vram-reserve-mib 1024`、关闭 `pruned_unembed`。

| 场景 | 上游 v0.8.3 | 本版 v0.8.3 | 提升 |
| --- | ---: | ---: | --- |
| 代码任务 `code_lru`，无草稿 | 34.6 tok/s / 257.5 ms | **41.9 tok/s / 204.2 ms** | **+21.1% / TTFT -20.7%** |
| 代码任务 `code_lru`，DFlash2 dt7 | 83.9 tok/s / 293.7 ms | **108.9 tok/s / 236.5 ms** | **+29.8% / TTFT -19.5%** |
| 2776-token 预填充 + DFlash2 | 2.186 s / 1269.9 tok/s | **1.547 s / 1794.4 tok/s** | **耗时 -29.2% / 吞吐 +41.3%** |
| `long_a` 1588 无草稿（历史同口径） | prefill 2081.2 / decode 36.57 | **2577.5 / 44.16 tok/s** | **+23.8% / +20.8%** |

- 峰值显存：代码无草稿 17.2 → **15.9 GiB**，代码 DFlash2 18.9 → **18.2 GiB**，长预填充 + DFlash2 18.9 → **18.3 GiB**。
- UD-IQ4_XS 也走了定制路径：Argus 实测无草稿 32.83 tok/s、峰值显存 17520 MiB；相对 llama.cpp 没有领先太多。
- Argus：GPU 100%，active 平均功率 191–300 W，CPU 峰值约 10%，主机内存约 13.6 GiB。
- KV 选择（`code_lru` / `repeat` 512 token，DFlash2）：`code_lru` bf16 约 103–109 tok/s 最快；`repeat` fp8 147.8、seal4 144.2、bf16 109.7 tok/s。

### Qwen3.8 实测（sm86-v0.8.4，RTX 3080 20G）

口径：21-token Python 提示词生成 96 token、greedy、`--quant kv=bf16 --ctx 2048 --embed-host --max-batch 1`，`QWEN38_STATS=1` 记录 decode 速度；DFlash2 使用 `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`，MTP/DFlash2 默认 7 个草稿 token（单位 tok/s）：

| 模型权重 | 无草稿 | MTP+suffix | DFlash2+suffix |
| --- | ---: | ---: | ---: |
| Qwen3.8 `IQ4_XS` | 42.0 | 101.5–102.7 | **158.1–160.0** |
| Qwen3.8 `Q4_K_M` | 37.5 | 112.0–112.5 | **146.9–148.2** |
| Qwen3.8 `IQ3_S` | 48.9 | 93.8–94.0 | **112.5–115.5** |
| Qwen3.8 `IQ3_XXS` | 52.9 | 100.5–100.7 | **115.9–117.9** |
| Ternary `PTQ1_0` | 55.9 | **80.5–81.2** | 15.8（不适用） |

- 原生 MTP 在四个非三值模型上 18–19 轮接受 76–77；DFlash2 14–15 轮接受 80–81。
- 三值 `PTQ1_0` 挂 DFlash2 只有 15.8 tok/s（92 轮仅接受 3 个草稿），跳过 DFlash2，走 MTP。
- `IQ4_XS` 的 DFlash2 两轮输出均为 260 字符，与无草稿/MTP（255 字符）不同，属于已知分叉现象；其余模型输出与无草稿/MTP 逐字一致。
- 显存峰值：IQ4_XS + DFlash2 约 17.8 GiB，Q4_K_M + DFlash2 约 19.2 GiB，IQ3_S 约 15.1 GiB，IQ3_XXS 约 13.4 GiB。
- Qwen4-35B-A3B 回归（IQ4_XS + PLE-Q4，`ctx=4096`）：smoke 无草稿 chat/code 137.1/141.9、DFlash2 172.9/190.0 tok/s。

## 当前边界

- 单槽单请求；不支持 `sleep_to_ram`、动态 LoRA、独立 `suffix` / `dspark`，或 MTP 与 DFlash2 同时工作。
- DFlash2 支持 safetensors BF16 目录和 GGUF 草稿；三值模型（`PQ2_0 / PTQ1_0 / Q2_0`）跳过 DFlash2。
- Muse 的 `pruned_unembed` 默认关闭；需要时用 `SEPPIA_PRUNED_UNEMBED=1` 开启。KV 量化会降低代码任务 DFlash2 接受率。
- 主模型不支持 raw `q8_0`、HF safetensors、EXL3；QSA indexer 未接入，按稠密 attention 回退。

## 编译

环境：Windows 11 x64、VS2022 `vcvars64.bat`、CUDA 13.3、Ninja。

```bat
cmake -S . -B build/v086-sm86 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DSEPPIA_ENABLE_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSEPPIA_BUILD_TESTS=ON -DSEPPIA_BUILD_CLI=ON
cmake --build build/v086-sm86 --target seppia seppia_cpu_tests -j 8
```

## 链接

- 预编译包：[Releases](https://github.com/snenging/seppia-sm86/releases)
- CLI 与环境变量：[docs/CLI.md](docs/CLI.md)
- 上游项目：[sfumato-ai/seppia](https://github.com/sfumato-ai/seppia)
- 许可证：[LICENSE](LICENSE)（BUSL-1.1，含商业使用门槛条款）