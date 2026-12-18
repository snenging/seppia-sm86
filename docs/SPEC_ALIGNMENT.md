# Qwen3.8 greedy 投机解码对齐验收

日期：2026-12-19  
引擎：`E:\AID\Xengines\seppia-qwen38\build\sm86\seppia.exe`（qwen38-v070，含本轮 `generated` 计数修复）  
测试目录：`E:\AID\Xengines\spec-align\`

## 1. 测试方法

使用 `seppia validate --prompts prompts.json --json ...` 直接导出生成 token ID，逐 token 比较普通解码与投机解码。两边共用：

- `--ctx 4096 --no-vision --kv-grow off --prefill-chunk 2048`
- `--temperature 0 --effort off`（greedy）
- 三个提示词：`code_json`（最多 512 tok）、`cn_essay`（最多 384 tok）、`logic_explain`（最多 256 tok）
- 无投机：`--drafter none` + `QWEN38_NO_SPEC=1`
- 投机：Orca/IQ4 用 `--drafter dflash2 --drafter-path E:\LM_models\Qwen\Qwen3.8-27B\Qwen3.8-27B-DFlash2-BF16`；Ternary 用 `--drafter mtp --draft-tokens 7`
- KV：初始复测用 `seal4`；Orca 另加 `bf16` 排除 seal4 影响

## 2. 结果：严格逐 token 对齐未通过

`first_diff` 是首个不同 token 的 0-based 下标；`NONE` 表示整段完全一致。

| 模型 + 投机 | KV | prompt | plain 长度 | spec 长度 | first_diff | 文本完全一致 |
|---|---|---:|---:|---:|---:|---|
| Orca GSQ-RCO + DFlash2 | bf16 | code_json | 512 | 512 | 105 | 否 |
| | | cn_essay | 356 (EOS) | 384 (cap) | 64 | 否 |
| | | logic_explain | 256 | 256 | 16 | 否 |
| Orca GSQ-RCO + DFlash2 | seal4 | code_json | 512 | 512 | 202 | 否 |
| | | cn_essay | 354 (EOS) | 384 (cap) | 64 | 否 |
| | | logic_explain | 256 | 256 | 20 | 否 |
| Ternary Q2_0 + 原生 MTP | seal4 | code_json | 512 | 512 | 407 | 否 |
| | | cn_essay | 369 (EOS) | 384 (cap) | 28 | 否 |
| | | logic_explain | 256 | 256 | 27 | 否 |
| IQ4_XS + DFlash2 | seal4 | code_json | 512 | 512 | 91 | 否 |
| | | cn_essay | 384 (cap) | 374 (EOS) | 105 | 否 |
| | | logic_explain | 241 (EOS) | 256 | 223 | 否 |

分叉后的文本仍是通顺、同主题的改写，不是乱码；但 greedy 下已经不是逐 token 相同的确定性输出。

## 3. 原因证据

`QWEN38_SPEC_SELFTEST=1`（Orca，bf16，8 个相同 token 上比较 m=1 顺序 decode、m=n 普通 prefill、m=n verify 路径）：

- 8 行 argmax 全部一致；
- `seq~ver` 最大 logit 差 **0.1875–0.75**；
- `seq~pref` 最大 logit 差也有 **0.1875–0.4375**；
- 隐藏 tap 差超过 1 个 bf16 ulp 的元素数约 **14,968–20,004 / 25,600**。

即批量 forward / verify kernel 与单 token decode kernel 本身不是逐比特等价的数值路径；投机在接近 tie 的 greedy 分叉点就会选到不同 token，之后序列整体漂移。DFlash2、MTP、IQ4/IQ3 都出现，不属于某一种草稿模型独有。

另外：
- Orca + DFlash2 在 `bf16` 下重复运行完全一致（确定性差异，非随机 race）；
- `seal4` 下 Orca + DFlash2 重复运行，前两个 prompt 一致，第三个 prompt 在第 175 个 token 处发生一次重复间分叉，符合 seal4 已知的低频非确定性。

## 4. 本轮顺带修复

投机路径 `generated` 初始值误设为 1，而 `emit_one` 又自增一次，导致达到 `max_tokens` 时少输出 1 个 token（512 只能输出 511、256 只能输出 255，但 `stats.generated_tokens` 虚报为 512/256）。

已修复：`src/models/qwen38/engine.cpp` 中改为 `int generated = 0;`，重新编译后：
- 达到 cap 的 prompt 均正确输出 512 / 256 token；
- 普通解码输出与修复前一致（仅投机路径受影响）。

## 5. 结论与后续

- **严格验收结论：未通过。** 目前不能宣称 Qwen3.8 的 greedy 投机输出与普通解码逐 token 一致。
- 若只要求语义/质量可用，现有输出正常；若要求严格 greedy 等价，需要让 verify（m>1）与 decode（m=1）走数值完全一致的算子，或引入上游 `validate --verify-path / --path` 的 tie-margin（0.5 logit）验收标准。
- 注意：`seppia validate --verify-path` 目前对 Qwen3.8 不可用，因为 `LogitsSession` 走 `models::open_model`，而 Qwen3.8 是独立的 `Qwen38Engine`，需要补专用宽度 1 logits 校验入口。

原始结果：`prompts.json`、`*_nospec*.json`、`*_dflash2*_fixed.json`、`tern_mtp_fixed.json`、`iq4_dflash2_fixed.json`、`summary.json`；复算脚本：`compare.py`。

## 6. 分叉点的前两名候选分数差

用临时 `QWEN38_TOPGAP` 普通解码日志（`topgap_*.log`）在首个分叉位置读取：

- `top1` = 普通解码选中的 token；`top2` = 投机路径选中的 token；
- `gap12` = 普通解码 `top1 logit - top2 logit`。

| 模型 + 投机 | KV | prompt | 首分叉 | 普通 top1-token | 投机 token | gap12 |
|---|---|---|---:|---:|---:|---:|
| Orca + DFlash2 | bf16 | code_json | 105 | 14048 | 1401 | 0.125 |
| | | cn_essay | 64 | 111554 | 106913 | 0.125 |
| | | logic_explain | 16 | 98917 | 105634 | 0.0 |
| Orca + DFlash2 | seal4 | code_json | 71* | 34707 | 1412 | 0.125 |
| | | cn_essay | 64 | 111554 | 106913 | 0.125 |
| | | logic_explain | 20 | 98853 | 120194 | 0.0 |
| Ternary + MTP | seal4 | code_json | 407 | 17098 | 318 | 0.25 |
| | | cn_essay | 28 | 101829 | 97561 | 0.125 |
| | | logic_explain | 27 | 220 | 2972 | 0.0 |
| IQ4_XS + DFlash2 | seal4 | code_json | 91 | 1445 | 464 | 0.125 |
| | | cn_essay | 105 | 115927 | 99165 | 0.125 |
| | | logic_explain | 223 | 100532 | 97487 | 0.25 |

\* 本次带日志的普通解码自身在 code_json 第 71 个 token 处提前分叉（见下），因此该处与既有投机输出首次比较位置从原 202 变为 71；其余分叉位置不变。

结果汇总：

- **12/12 个首分叉点，投机选中的都是普通解码的第二名候选**，没有跳到第三名或更远。
- gap12 分布：**3 个 0、7 个 0.125、2 个 0.25**；中位数 **0.125**，最大 **0.25**（logit 单位）。
- 说明投机路径的数值扰动实际只在“前两名几乎打平”的位置翻转，并没有在 margin 较大的位置任意换词。

横向参考：llama.cpp 的公开实测中，抽查 300 个分叉点，286 个 log-prob 差 <0.2（中位 0.03），另有 14 个不属于近 tie。我们这组 12 个点全部 ≤0.25、中位 0.125；样本很小且模型/计算路径不同，不能直接排序，但性质相同（都是近 tie 翻转），本次没有出现大 margin 翻转。

注意：记录日志时重复普通解码，Orca `bf16` 的 cn_essay 在第 195 token、`seal4` 的 code_json 在第 71 token 出现了普通解码自身跨运行分叉，说明该模型在普通解码下也存在少量数值不确定性；后续若要严格逐字节复现需一并排查。

原始数据：`topgap_*.log`、`topgap_*_out.json`、`divergence_gaps.json`；生成脚本：`gap_at_divergence.py`。