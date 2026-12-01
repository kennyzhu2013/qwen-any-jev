# FPR10 影子运行方案（2026-11-24）

## 目标

在真实目标流量上验证冻结 probe 的 FPR10 操作点，回答两个问题：

1. recall 是否稳定 ≥0.90；
2. 13% 左右的正常误报在真实复核容量下是否可承受。

不训练、不调阈值、不选层；只做影子打分和人工复核。

## 冻结配置

- 模型：Qwen3.5-4B 最后一 token，layer 24，L2 0.1，class weight balanced。
- 头：`runs/v2/probe/probe_head.npz`。
- 阈值：**0.1403**（dev 冻结 FPR10）；可选对照 0.1480（同 recall、正常 FPR 约 12.55%）。
- 打分脚本：`eval/features.py --task v2` + `eval/score_external.py`（外部批次）或同等的在线特征管线。

## 实际数据（2026-11-24）

- 来源：`/nfsdisk3/dataset/industry_card/Agent_dataset/CQ_highrisk_level_1101-1116.csv`（已登记在 `高质量数据集.csv`）。
- 原始 3,336 条，去重后 **3,334 条**；2026-11-01..11-16 共 16 天，全部 `cq_agent_risk_level=高风险`。
- agent silver 标签：涉诈 2,665 / 非涉诈 669（涉诈率约 **79.9%**），主要场景：引导加微 1,599、贷款相关 436、ab贷 370、年报 257、验证码 255、引流 151。
- 这是**高风险富集流量**，不是普通全量流量：precision vs silver 会偏高，不能替代 8,268 条正常集上的 FPR 估计；影子运行用它验证 recall 和复核量，正常 FPR 仍以外部正常集为准。
- `高质量数据集.csv` 总览：28,151 条；正常 14,656、高风险 3,524、中风险 70、低风险 9,901；影子集占高风险部分的 3,336/3,524。
- 打分输入 `runs/external_cq/shadow_1101_1116.jsonl`；输出目录 `runs/external_cq/shadow_1101_1116/`。

## 数据与复核

- 时间窗：连续 2 周目标流量（建议 ≥20,000 通；若日量小则延长到累计 2 万）。
- 影子模式：不拦截、不改变现有流程，只记录 `P(涉诈)`、是否 ≥0.1403、callid、时间、业务线。
- 复核：
  - 所有被标记（score ≥0.1403）的通话进入人工复核；若量太大，按业务线/分数分层抽 50%，并记录抽样权重。
  - 另随机抽 200 条未标记通话做 FN 审计（估计漏报）。
- 标签：按 `assets/spec.md` 的 4.2 定义；记录 `is_fraud`、场景、依据、复核人。

## 指标

- 主指标：recall（复核确认的 4.2 正例中，score ≥0.1403 的比例），目标 ≥0.90。
- 次指标：precision、每日标记量、每日确认正例数、复核工时/条、FPR（用 FN 审计的未标记样本估计）。
- 分层：按业务线、日期、通话时长、agent 4.1 场景（贷款/引流/催收等）。
- 漂移：每周对比分数分布和标记率；若标记率偏离 13.4% 超过 ±3pp，暂停并排查。

## 预期复核量（按当前指标估算，非实际打分）

- 高风险集 3,334 条：agent 涉诈 2,665、非涉诈 669。
- 若 recall 0.933、非涉诈 FPR 13.4%：预计标记约 **2,577 条（77%）**，其中 TP≈2,487、FP≈90，precision≈96.5%；按 16 天约 **161 条/天**。
- 这是高风险富集流量的估算；普通全量流量按 1% 涉诈率估算约 142 条/千通、precision≈6.6%。

## 产出

- `runs/external_cq/shadow_1101_1116.jsonl`：3,334 条去重影子数据（含 agent silver 标签）。
- `runs/external_cq/features_shadow_1101_1116.npz`：v2 特征。
- `runs/external_cq/shadow_1101_1116/predictions.jsonl` / `summary.json`：冻结头打分；`shadow_summary.json` 为对照 agent silver 的汇总。
- `runs/external_cq/shadow_1101_1116/review.xlsx`：说明、汇总、已标记全量、未标记抽样 200，以及引导加微专项（已标记 587 + 未标记抽样 200）。
- `runs/external_cq/shadow_1101_1116/flagged.csv` / `unflagged_sample.csv`：机读复核清单。
- `runs/external_cq/shadow_1101_1116/monitor.json`：人工复核后的 precision / estimated recall（`eval/shadow_monitor.py`）。

## Go / No-go

| 结果 | 决策 |
|---|---|
| recall ≥0.90 且复核量可承受、无显著漂移 | 线性 probe 上线；不训 LoRA |
| recall ≥0.90 但复核量超容量 | 保留 probe，增加二阶段分诊/降采样；不训 LoRA |
| recall <0.90 且差距来自正例覆盖/标签 | 补正例/修标签；不训 LoRA |
| recall <0.90 且确认是表示能力上限 | 才评估 M1 LoRA（需同一 gate/外部集对照） |

## 参考成本（external 数据）

| 阈值 | 正常 FPR | forward recall | 1% 涉诈率：标记/千通、precision | 10% 涉诈率：标记/千通、precision |
|---:|---:|---:|---:|---:|
| 0.1403 | 13.4% | 0.933 | 142、6.6% | 214、43.6% |
| 0.1480 | 12.6% | 0.933 | 134、7.0% | 206、45.2% |
| 0.1750 | 10.0% | 0.867 | 108、8.1% | 177、49.1% |
| 0.2745 | 5.0% | 0.800 | 58、13.9% | 125、64.0% |

> 若真实流量涉诈率接近 1%，FPR10 的 precision 只有约 7%，复核主要是正常通话；影子运行必须先确认业务能承受这个量，或同步设计二阶段。
