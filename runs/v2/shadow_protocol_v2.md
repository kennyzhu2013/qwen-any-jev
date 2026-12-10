# 二阶段分诊影子运行协议 v2（2026-12-07 冻结）

## 目标

在真实目标流量上验证冻结的二阶段分诊：

1. 测 **Stage 1 recall**（高召回 OR 是否漏掉高风险）；
2. 测 **最终 recall** 与 **被清除流中的 TP 清除率**（静默漏判）；
3. 测复核量、复核 precision、清除 precision；
4. 为下一轮路由头提供**安全难例**监督信号（被清除的 TP / 清除流中的高风险样本）。

## 冻结配置（不再调参）

- Stage 1：`p41 >= 0.02478269301354885` OR `pmain >= 0.10603086650371552`。
- Stage 2 路由：全量训练路由头（layer 32 / L2 0.1 / class_weight balanced），`p_loan >= 0.5` 判为“贷款相关”。
- 自动清除规则：**flagged 且 predicted 贷款相关（`p_loan >= 0.5`）且 `max(p41, pmain) < 0.10`**；predicted non-loan 一律保留。
- 主头保护：`pmain >= 0.1060` 一律不自动清除。当前清除条件要求 `max < 0.10`，因此该保护自动成立；实现时仍显式写出，避免后续改阈值时丢失。
- 不在这批影子数据上选层/选阈值；不把 external 11/15–11/25 继续当调参集。

## 阈值语义（2026-12-07 业务确认：采用 A）

- **决策**：采用 A——自动清除 `predicted 贷款相关`（`p_loan >= 0.5`）且 `max(p41, pmain) < 0.10`；**predicted non-loan 一律保留**。不采用“清除 predicted non-loan”的 B 方案。
- `p_loan >= 0.5` 是路由头的**类别决策**（`p_loan = P(scene=贷款相关)`），**不是**自动清除阈值；不要把它和 0.10 混成一个尺度。
- `max(p41, pmain) < 0.10` 是**自动清除阈值**，沿用此前已验证的旧尺度；本次不改。
- 当前清除对象是 `pred_loan_related = p_loan >= 0.5` 且 `max(p41, pmain) < 0.10`；**predicted non-loan 一律保留**。
- 背景（B 方案被否的原因）：external flagged 的非贷款类别 124 条中有 **78 条高风险**（ab贷 26、引导加微 29、引流 8、手机租赁 5、年报 4、其他 3、证券/验证码/冒充快递各 1）；直接清除 predicted non-loan 会损失这部分 recall。若以后要做 B，必须换 clearability/安全头并重新验证。
- 若要调整 `p_loan` 的 0.5 阈值，必须在 dev 上输出 `p_loan` 阈值 → predicted loan rate / flagged loan recall / flagged loan precision 的映射表；0.10 仍只用于清除。

## 目标流量

- 11/26 之后的新批次，或另一批未参与任何选择的目标流量；只看一次。
- 当前仓库只有到 11/25 的批次；11/26–12/06 尚无数据，影子需等待新批次。

## 抽样与标签

### 1. Stage 1 未标记流（FN 审计）

- 从 Stage 1 未标记通话中随机抽 200–500 条（按日期/业务线分层）。
- 目的：估计 Stage 1 recall 的分母漏报；这是最终 recall 的必要组成。

### 2. Stage 1 标记流

- 全部标记通话进入二阶段；保留复核记录。
- 按业务容量可对“保留复核”的条目抽样，但记录抽样权重。

### 3. 被清除流（关键）

- 对被自动清除的通话抽样；不能只看保留复核的条目。
- 抽样设计：
  - 若清除量 ≤ 300/天，全部复核；
  - 否则按分数带分层抽样：`[0,0.02)`、`[0.02,0.05)`、`[0.05,0.08)`、`[0.08,0.10)`，每带至少 50–100 条或全量；
  - 再按日期、场景、cohort 分层，记录抽样权重。
- 标签：按 `assets/spec.md` 标注 `is_fraud` / 4.1 高风险 / 4.2 / 场景 / 依据。
- 重点：**低分带是静默漏判的高风险区**；安全难例主要从这里产生。

### 4. 效率难例

- “非贷款条目被路由为 loan 并保留复核”属于效率问题（浪费复核量），不是静默漏判。
- 可作为降低无效复核的难例，但不能作为安全训练的主集；优先级低于被清除的 TP。

## 指标（按 4.1/4.2 分开）

- Stage 1 recall = Stage 1 标记的 TP / 全部高风险（用未标记抽样估计 FN）。
- 最终 recall = 保留复核的 TP / 全部高风险。
- **TP 清除数 / TP 清除率** = 被自动清除的高风险 / 全部高风险；按 4.1/4.2、分数带、场景拆分。
- 清除 precision = 清除流 TP / 清除流总数。
- 复核量 / 复核率 = 保留复核数 / 总通话。
- 复核 precision = 保留复核 TP / 保留复核总数。
- 所有比例给 Wilson 95% CI；抽样时按抽样权重加权。

## 评分与抽样管线

一键 triage 管线（推荐）：

```bash
.venv312/bin/python eval/run_shadow.py \
  --source <target.csv> --name <batch> \
  --device cuda --unflagged-n 1000
```

`run_shadow.py` 的 triage 默认只提 **layer 24/32**（冻结头只用这两层）；`--reuse-features` 会校验 feature ids 与当前 goldens 完全一致、且包含所需层；批次会与 `eval_v2/goldens_highrisk_v2.jsonl` 做 ID/正文重叠检查，命中即拒绝，只有显式 `--allow-overlap`（dry-run）才放行。

手动步骤：

```bash
# 0) 冻结 router 头（已生成；如需重跑）
.venv312/bin/python eval/fit_loan_router.py

# 1) 目标批次先转 goldens（id/state/source_date/cohort/category）并提特征
.venv312/bin/python eval/features.py --task highrisk --layers 24,32 \
  --goldens <target.jsonl> --out runs/v2/shadow/<batch>_features.npz

# 2) 冻结规则打分（Stage 1 + loan-router + 主头保护）
.venv312/bin/python eval/score_triage.py \
  --features runs/v2/shadow/<batch>_features.npz \
  --goldens <target.jsonl> \
  --out runs/v2/shadow/<batch>_predictions.jsonl

# 3) 生成清除流/未标记流/保留复核抽样工作簿
.venv312/bin/python eval/make_triage_shadow_workbook.py \
  --predictions runs/v2/shadow/<batch>_predictions.jsonl \
  --goldens <target.jsonl> \
  --out-dir runs/v2/shadow/<batch> \
  --unflagged-n 1000

# 4) 人工填完 复核_is_fraud / 复核_risk_level 后结算（阈值按业务填）
.venv312/bin/python eval/triage_shadow_monitor.py \
  --workbook runs/v2/shadow/<batch>/shadow_workbook.xlsx \
  --max-tp-clear-rate <x> --min-stage1-recall <y> --max-review-rate <z>
```

- 0)–3) 一键：`.venv312/bin/python eval/run_shadow.py --source <CQ_export.csv> --name <batch>`（默认 `--pipeline triage`）。
- 4) 输出 `monitor.json` 与 `monitor_report.md`：各流按抽样分层与 `sample_weight` 加权；区间为分层 Dirichlet 后验 95% 区间（Jeffreys 先验按人口分摊到各层，全量复核层固定），go/no-go 同时给点估计与区间保守端（≤ 看上界，≥ 看下界）。标注缺失、`is_fraud=1` 但非高风险、权重与人口不符时退出码 2；未填完可用 `--allow-incomplete` 看中间结果。

- 冻结 router 头：`runs/v2/scene_router/probe_head.npz`；Stage 1 头：`runs/v2/probe_41high_v2/probe_head_41.npz`、`runs/v2/probe_highrisk_v2/probe_head.npz`。
- Dry-run（external 11/15–11/25，仅验证管线）：`runs/v2/shadow_dryrun/`；2,088 条 / Stage 1 335 / 清除 52 / 保留 283 / 未标记 1,753；清除流全量 52，未标记抽 300（权重约 5.8–6.0），保留复核 283 全量。**不是影子结论，不能用于选阈值。**
- 工作簿复核列空白；高风险 = `复核_risk_level=高`（4.2 = 其中 `复核_is_fraud=1`，4.1高 = 其余），不要只看 `复核_is_fraud`。
- 结算脚本验证（用 external 金标回填 dry-run 工作簿，只验证脚本，不是影子结论）：清除流/保留复核为全量，TP 清除 2、复核 precision 30.7% 与真值一致；未标记流点估计 3 条高风险（真值 4），95% 区间 [3.1, 24.7]，Stage 1 recall 区间 [78.3%, 96.6%] 覆盖真值 95.7%。按原抽样器重抽 400 次：真值落在上界之上 0%（保守侧无漏报）；3% 合成患病率下双侧覆盖 95.8%。未标记抽 300 时区间下界离 90% recall 还远，若要据此判 go，需加大 `--unflagged-n`；`run_shadow.py` 现默认 **1000**。

## Go / No-go

| 结果 | 决策 |
|---|---|
| TP 清除率可接受（按业务漏判代价定阈值）且复核量可承受 | 冻结配置进入下一轮路由目标训练 |
| TP 清除率过高 | 收紧 0.10 阈值或回退到全局 2D OR；不要直接用 flagged 训练 |
| Stage 1 recall 不足 | 先修 Stage 1，二阶段无从补救 |
| 复核量超容量 | 降低保留量，但必须同时看 TP 清除率，不能只看复核量 |

## 下一轮训练（本轮不跑）

- 只改目标，不先加数据规模：以「固定最终复核量下最小化 TP 清除数」为选型标准；并列时最大化清除 precision。
- 每个候选配置在 dev 上输出完整指标：Stage 1 recall → 最终 recall → TP 清除数 → 清除 FP 数 → 复核量 → 复核 precision → 清除 precision；不只看 loan recall/precision。
- 难负例：
  - **安全难例**（主）：影子清除流中的人工确认 TP / 高风险样本；
  - **效率难例**（次）：误留复核的非贷款条目；
  - gate 的假 loan 只作效率难例，不作安全主集。
- 选择只在 dev 上做；gate 仅作确认；新批次只看一次；external 11/15–11/25 不再用于选阈值。
- 4.1 正例补充仍留在后续版本，本轮不混入。
- 不引入 Agent `scene_category`；3 类路由以后再考虑。
