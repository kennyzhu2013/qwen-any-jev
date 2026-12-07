# 新标准评估集（v2，含 10.22 人工复核与重庆正常数据）

- 源文件：`assets/复核数据_v2.csv`（sha256 `89f6f902483e90a2…`）
- 生成链：`eval/merge_review_batch.py` → `scripts/backfill_spec_review.py` → `eval/merge_human_review.py` → `eval/prepare_v2.py`
- 样本：9381 条 = human_0729 1447 条 + agent_1022 6353 条 + human_cq_normal 1581 条。
- **2026-12-01 新增**：`assets/复核数据_hq_gold.csv`（29,905 条）作为 `高质量数据集.csv` 的人工金标（含 3,334 条业务确认的高风险池）；本目录 9,381 条冻结评估集不变，高风险任务需用新 gold 重建 cal/dev/gate，不能直接把新 gold 塞进现有 gate。
- **高风险任务重建**：`goldens_highrisk_v2.jsonl` 35,427 条（cal 29,587 / dev 2,548 / gate 1,204 / external 2,088；高风险 4,775 = 4.2 3,566 + 4.1高 1,209；external 11/15–11/25 时间外推）。切分按时间 + 近重复簇，脚本 `eval/build_highrisk_gold.py`，统计 `runs/v2/highrisk_gold_split.json`；`external` 的 `human_hq_match_1115-1125` 子集是干净匹配批，`human_highrisk_1101_1116` 子集是高风险富集批，报告需分开。
- **高风险 probe 复评（2026-12-01）**：layer 32 / L2 0.01 / cw none；dev 0.906 @FPR10。gate @FPR10 recall **0.890**（4.2 **0.898** / 4.1高 **0.866**）FPR 0.055；external 0.892（4.2 **0.928** / 4.1高 **0.792**）FPR 0.088。详见 `runs/v2/report_highrisk_v2.md`。
- **4.1 专用头 + 主头联合（2026-12-01）**：4.1 头（layer 24 / L2 0.01 / none / t41=0.0248）单独 gate 4.1 0.921 / external 0.875，但 4.2 弱。4.1 头 + 主头的 2D OR 在 dev FPR≤10% 约束下：gate 0.898（4.2 0.884 / 4.1高 0.937）FPR 5.9%；external **0.903**（4.2 0.913 / 4.1高 **0.875**）FPR 9.0%。无约束 OR external 0.957 但 FPR 12.3%，突破 FPR10。详见 `runs/v2/report_41_main.md`。
- **场景路由 + 二阶段分诊（2026-12-03）**：Stage 1 OR external 335 标记（16.0%）/ recall 0.957；loan-vs-rest 路由头 flagged 子集 loan recall 0.621。预测类别分诊在 external score 阈值 0.10 下：复核 **283（13.6%）**，overall **0.935**（4.2 0.942 / 4.1高 0.917）；0.15 下 251（12.0%）/ 0.903。金标类别上界 0.10→283/0.946、0.15→244/0.925。详见 `runs/v2/scene_router_report.md`。
- **flagged 训练路由（2026-12-07）**：`--train-mode flagged` 把 flagged 子集 loan recall 提到 external 0.891 / gate 0.886 / dev 0.894，但 precision 降到 external 0.917 / gate 0.495 / dev 0.572；分诊 0.10 external 281/0.935（与全量训练持平），0.15 241/0.892、0.20 210/0.871、0.25 188/0.849，均低于全量训练/金标上界。**暂不采用 flagged-only 路由；0.10 仍用全量训练路由。** 详见 `runs/v2/scene_router_flagged_report.md`。
- **影子冻结与下一轮口径（2026-12-07）**：影子冻结 Stage 1 OR + 全量路由 0.10 + 主头 `pmain>=tmain` 保护；必须抽检被清除流测 TP 清除率。external 11/15–11/25 已相当于 dev，不再用于选阈值；最终检查需 11/26 之后的新批次，只看一次。下一轮选型只在 dev 上做，目标为固定复核量下最小化 TP 清除数；安全难例=被清除 TP/清除流高风险，效率难例=误留复核的非贷款；4.1 正例补充仍留后续版本。协议见 `runs/v2/shadow_protocol_v2.md`。
- **业务确认采用 A（2026-12-07）**：自动清除 predicted 贷款相关（`p_loan>=0.5`）且 `max(p41,pmain)<0.10`；predicted non-loan 一律保留。`p_loan>=0.5` 是路由类别决策，0.10 是清除阈值，二者不可混用；不采用清除 predicted non-loan 的 B 方案。
- **下一轮 clearability 干跑（2026-12-07）**：cal flagged 8,071、dev 固定复核 971（38.1%）；选中 layer 24 / L2 0.1 / none / t=0.0950。dev TP 清除 21 / 最终 recall 0.922；gate 确认 502（41.7%）/ TP 清除 18 / 最终 recall 0.908（4.2 0.911 / 4.1高 0.898），**差于冻结 loan-router 0.10（gate 507 / TP 清除 9 / 0.926）**。不采用；只改目标、无影子安全难例不足以提升；下一轮等影子清除流标签。详见 `runs/v2/triage_clearability_report.md`。
- **影子评分/抽样管线（2026-12-07）**：`eval/score_triage.py` 使用冻结 Stage 1 OR + 全量 loan-router 0.10 + 主头保护；`eval/make_triage_shadow_workbook.py` 生成清除流（分数带分层）、未标记流（日期/cohort 分层估 FN）、保留复核流抽样工作簿。Dry-run（external，仅验证管线）：2,088 / Stage 1 335 / 清除 52 / 保留 283 / 未标记 1,753；清除流全量、未标记抽 300、保留复核全量。产物 `runs/v2/shadow_dryrun/`；**不是影子结论，等 11/26 之后新批次。**
- 拆分：cal 3755（human_0729 580 + agent_1022 2542 + human_cq_normal 633；涉诈 366） / dev 1876（human_0729 289 + agent_1022 1271 + human_cq_normal 316；涉诈 186） / gate 3750（human_0729 578 + agent_1022 2540 + human_cq_normal 632；涉诈 367）
- `human_0729` 的 1447 个 id 沿用 `eval/splits.json` 的冻结拆分；`agent_1022` 与 `human_cq_normal` 按近重复簇整簇分配（簇不跨 split），新正常行按 40/20/40 补入。

## 三个 cohort（重要）

- `human_0729`：1447 条，2026-07-29 人工确认；主门禁与 v1/v2 配对比较只用这个 cohort。
- `agent_1022`：6353 条，来自 `assets/10.22 复核结果.xlsx`，覆盖 2026-10-23..2026-11-04。其中 6246 条采用 `assets/10.22agent和人工复核结果.xlsx` 的人工复核，107 条保留 242 条队列的 spec 复核裁定。风险分布：{'低风险': 6116, '高风险': 176, '合规': 13, '中风险': 48}；涉诈 50 条。
- `human_cq_normal`：1581 条，来自 `assets/重庆行业卡人工复核正常数据.xlsx`，全部为人工复核正常/合规；用于补充正常类，尤其是 gate 的正常样本。
- 全量近重复簇 8586 个（多行簇 91 个，最大 643 条）；新正常行与既有行同簇 0 个，未跨 split。
- 主门禁口径：`split=gate` 且 `cohort=human_0729`（578 条）；`human_cq_normal` gate（632 条）用于正常类 recall；`agent_1022` gate （2540 条）只作外部人工复核对照。

## 标签语义（重要）

新标准把旧的粗标签 `涉诈` 拆成两层：

- `is_violation=1`：命中任一违规/涉诈场景，共 7633 条；其中 4.2 涉诈 919 条，仅 4.1 违规 6714 条；
- `is_fraud=1`：命中 4.2 涉诈场景（均为高风险），共 919 条（human_0729 869 + agent_1022 50 + human_cq_normal 0）；
- `非涉诈` = 合规 + 仅 4.1 违规，共 8462 条。

**二分类任务的目标是 `is_fraud`，不是旧的 `label`。** 旧人工 `label=涉诈` 的 1287 条中，869 条是 4.2 涉诈，418 条降为仅 4.1 违规（负类）。全量涉诈占比 919/9381 = 9.8%。

## 三套任务

v2 的 prompt/rubric 定义在 `eval/task_v2.py`；特征提取与 probe 复评使用
`eval/features.py --task v2`、`eval/probe.py` 与 `eval/report_v2.py`。

- `goldens.jsonl`：`请判断该通话是否属于4.2涉诈场景（而非仅属于4.1违规）：`，选项 ['非涉诈', '涉诈']，全部 9381 条。
- `goldens_scene.jsonl`：`请判断该通话的违规业务大类：`，选项 ['引流第三方平台', '贷款相关', '法律服务', '企业营销与招商服务', '商品推销', '商业地产', '违规催收', '其他']，仅非涉诈的 4.1 违规行（6714 条）。
- `goldens_fraud_type.jsonl`：`请判断该通话的4.2涉诈类型：`，选项 ['个体工商户年报补录收费', '引导贷款用户添加第三方微信', '手机租赁套路贷', '套路运', '网贷平台退息退费', '证券投资类', '贷款相关-ab贷']，仅 `is_fraud=1` 行（919 条）。

## 复核状态

- `needs_review=1`：0 条（human_0729 0 + agent_1022 0 + human_cq_normal 0）。
- 242 条复核队列全部关闭，回填 `label_source=spec_review` 242 条；其中 agent_1022 的 107 条保留 spec 裁定，未被人批复核覆盖。
- 逐条结论与证据见 `runs/labels_v2/review_queue_复核结论.csv`；两种复核来源的 107 条重叠冲突见 `runs/labels_v2/spec_review/conflicts_human1022_vs_spec.csv`。

## v2 probe 复评（2026-11-05）

> 2026-11-24 业务确认：部署口径以 **FPR10（dev 冻结阈值 0.1403）** 为主操作点，recall 目标 ≥0.90；`runs/v2/report.md` 中的 argmax 仍是预注册主门禁，保留作审计对照。外部验证见 `runs/external_cq/fpr10_operating_point.md`。

- 特征：`runs/v2/features_binary.npz`（9381×4×2560，最后一 token，层 8/16/24/32）；probe 选中 layer 24、L2 0.1、class weight balanced。
- dev（选择用，gate 未参与）：bal 0.952、涉诈 recall 0.935、非涉诈 recall 0.969、ECE 0.011。
- 主门禁 `human_0729` gate（578 条）：
  - argmax：bal 0.891、涉诈 recall 0.934、非涉诈 recall 0.848、precision 0.903、PR-AUC 0.976、ECE 0.024（tp/fn/fp/tn = 325/23/35/195）；四项绝对门禁仅涉诈 recall 差 1.6pp，**未通过**。
  - dev 冻结的 `probe@FPR5`（阈值 0.3075）：recall 0.951 / TNR 0.761 / bal 0.856 / ECE 0.029，四项绝对门禁**通过**。
  - dev 冻结的 `probe@FPR10`（阈值 0.1403）：recall 0.983 / TNR 0.626 / bal 0.804 / ECE 0.057，四项绝对门禁**通过**。
  - dev 冻结的 `probe@dev-R95`（阈值 0.390，dev 上 recall≥0.95 前提下最大化 TNR）：recall 0.945 / TNR 0.809 / bal 0.877，仍差 0.5pp **未通过**。
- 采样不确定性：涉诈类 348 条，argmax recall 0.934 的 Wilson 95% CI 0.903–0.956；若真实 recall=0.95，观测到 ≤325/348 的概率约 10.8%。点估计未过门禁，但在 n=348 下无法与 0.95 统计区分；近重复簇使区间偏窄，门禁仍按预注册点估计判定。
- 阈值迁移：dev 选点的 FPR 在 gate 上明显放大——argmax 3.1% → 主门禁负类 15.2% / `human_cq_normal` 14.9%；FPR5 5% → 23.9% / 23.1%；FPR10 10% → 37.4% / 34.2%。原因是负类构成/批次不同（主门禁负类 167/230 为仅 4.1 违规，`human_cq_normal` 为另一批纯合规）。`@FPR5`/`@FPR10` 只是 dev 选点目标，不是线上 FPR 保证，上线前需用目标流量重新校准。
- 补充 cohort（gate，argmax）：`human_cq_normal` 632 条全正常，TNR 0.851（94 条误报）；`agent_1022` 2540 条（19 涉诈）recall 0.684 / TNR 0.992；全量 gate bal 0.938 / recall 0.921 / TNR 0.956。
- 对比 v1 冻结 probe（同 578 条，按 v2 标签重评分）：v1 bal 0.601 / recall 0.902 / TNR 0.300；v2−v1 Δbal +0.290 [0.251, 0.327]，McNemar p=3.03e-29（混入 rubric 变化，仅诊断）。
- 错误：误报以仅 4.1 违规负类为主（正常 109、贷款相关 32），漏报以 4.2 难例为主（引导加微 11、ab贷 9）。
- 完整报告与机读结果：`runs/v2/report.md`、`runs/v2/gate_results.json`；复现命令见报告第 7 节。

## 已知限制

- `agent_1022` 的 6,246 条是 10.22 人工复核，107 条是 spec 复核；两套口径在 107 条重叠上仍有 19 条风险、17 条场景、2 条涉诈分歧，当前按「专项 spec 裁定优先」保留。
- `agent_1022` 只有 50 条 4.2 涉诈，不能单独估计涉诈 recall；它主要补充低/中/高风险违规负类。
- `agent_1022` 与 `human_cq_normal` 都是单批 snapshot；拆分按近重复簇分组而不是时间外推，簇内模板不跨 split，但同一业务的不同模板仍可能跨 split。
- `human_0729` 的 4.1 风险等级/类型多为规则推断，只有 16 条有明确人工风险备注；新标准 22 类涉诈场景中有 15 类在本数据中无样本。
- `human_cq_normal` 的 gate 正常样本为 632 条，全部来自 2026-08 批次，不是时间外推；正常 recall 仍需在真实时间窗上复核。

## 审计字段

- `cohort`：`human_0729` / `agent_1022` / `human_cq_normal`；`source_file`：原始文件。
- `label`：`非涉诈`/`涉诈`（由 `is_fraud` 派生）；`is_violation`/`is_fraud`：0/1。
- `risk_level`：合规/低/中/高；`scene_category`/`scene_subtype`：新分类。
- `label_source`：`old_category`/`manual_note`/`rule:*`/`spec_review`/`human_1022`/`human_cq_normal`。
- `proposed_*`：历史建议字段，复核完成后已清空；原始建议见 `review_queue_combined.csv`。
