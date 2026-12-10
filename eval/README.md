# M0.5 评估集（冻结）

- 源文件：`assets/0729复核人工确认数据.csv`（sha256 `0798fa1696625933…`）
- 生成脚本：`eval/prepare.py`（salt `risk-jev-m0.5-v1`）
- 样本：1447 条，全部来自 2026-07-29 单日人工复核数据
- 拆分：cal 580 / dev 289 / gate 578

> 新标准 v2 标签（4.1/4.2 分层、`is_fraud` 二分类目标）见
> `assets/0729复核人工确认数据_v2.csv` 与 `eval_v2/README.md`。
> 当前 v2 数据集 `assets/复核数据_v2.csv` 共 9381 条：
> `human_0729` 1447 + `agent_1022` 6353（10.22 人工复核 6246 + spec 裁定 107）
> + `human_cq_normal` 1581（重庆行业卡正常数据）。评估集以 `eval_v2/` 为准。
> 生成链：`eval/relabel.py` → `eval/merge_review_batch.py`
> → `scripts/backfill_spec_review.py` → `eval/merge_human_review.py`
> → `eval/prepare_v2.py`；诊断脚本 `eval/diagnose_v2.py`。
> 107 条双复核来源冲突见
> `runs/labels_v2/spec_review/conflicts_human1022_vs_spec.csv`
> （当前按「专项 spec 裁定优先」保留）。
> 本目录的 v1 artifacts 保持冻结，不要用 v2 覆盖。

## 标签语义（重要）

源文件 `label` 只有两个值：`正常` 与 `涉诈`。`category` 仅对 `label=涉诈` 的行填写。
复核备注中有 10 条明确写“低风险”、6 条写“高风险”，它们全部仍被标为 `涉诈`。
因此这里的 `涉诈` 应理解为**需要按涉诈/违规处置**的粗标签，不能等同于刑事诈骗；
风险等级（合规/低/中/高）在源数据中没有系统标注，M0.5 不把风险等级作为门禁指标。

`人工复核` 与 `备注` 只覆盖少数行，保留在 goldens 中作为审计线索，不参与评分。

## 拆分

- 按 `(label, 粗类型)` 分层，层内按 `sha256(salt + data_id)` 排序后按 40/20/40 分配。
- `cal`：估计固定 prior、训练线性 probe、拟合温度；`dev`：选层/选正则/选阈值；
  `gate`：只用于最终报告，不参与任何选择。
- 源数据只有一天，没有用户/时间字段，无法做时间外推拆分；这是本评估集的硬限制。
- 已做 SimHash（字符 3-gram, 64-bit）近重复检查：Hamming ≤ 4 的样本对为 0，
  精确重复 content 也为 0；同一天同一话术模板的语义泄漏仍可能存在。

## 二分类任务（goldens.jsonl）

- 问题：`请判断该通话对应的业务是否需要按涉诈风险处置：`
- 选项：['正常', '涉诈']
- 全部 1447 条；`涉诈` 1287 条（89.0%），`正常` 160 条（11.0%）。
- 该任务是不平衡二分类：准确率会被多数类主导，报告必须同时看 `涉诈` recall、
  `正常` recall（TNR）、固定 FPR 下的 recall、macro TPR、PR-AUC 与配对置信区间。

## 类型任务（goldens_category.jsonl）

- 问题：`请判断其涉诈类型：`
- 选项：['贷款相关-ab贷', '贷款相关', '个体工商户年报补录收费', '引导贷款用户添加第三方微信', '证券投资类', '违规催收']
- 只保留 top-6 类型的 1243 条涉诈样本；其余 44 条长尾类型（8 个类型，单项 1–13 条）
  不进入类型任务，但保留在二分类任务中。
- 类型任务的条件准确率不能直接乘二分类准确率当作端到端指标；端到端需另行定义。

## 已知限制

- 单日、单批次数据；同一天的外呼活动可能共享话术，gate 不是时间外推。
- 正常类只有 160 条，gate 约 64 条；`正常` recall 的 95% Wilson CI 约 ±12pp。
- 标签含噪：话术边界依赖规范细节，`正常` 与低风险违规之间可能存在人工分歧。
- `涉诈` 类别内混合了低风险违规与高风险涉诈，二分类标签不携带风险等级。

## 审计字段

- `id`：源 `data_id`；`source_row`：CSV 数据行号（不含表头）；`split`：cal/dev/gate。
- `state`：通话转写原文；`category`：源类型；`category_coarse`：top-6 或 `其他`。
- `risk_note` / `review_note`：源 `人工复核` / `备注`，可为空。

## 产物

- `runs/m0.5/features_binary.npz`：最后一层隐藏状态特征（1447×4×2560），由 `eval/features.py` 生成。
- `runs/m0.5/probe/`：probe 网格、选中头、全量预测（`predictions.jsonl` / `predictions_riskfirst.jsonl`）。
- `runs/m0.5/dev/results.json`：cal/dev 上 raw/L0 各变体的逐行决策与指标。
- `runs/m0.5/selection.json`：cal/dev 上冻结的温度、prior 强度和 probe 配置。
- `runs/m0.5/gate/results.json`：gate 上冻结配置的唯一一次评分（含派生配置）。
- `runs/m0.5/frontier_dev.json` / `frontier_gate.json`：扫阈值得到的操作点前沿（post-hoc）。
- `runs/m0.5/triage.json`：三路分流（自动正常 / 转人工 / 自动涉诈）的 dev 选点与 gate 评估（post-hoc）。
- `runs/m0.5/report.md`：由 `eval/report.py` 渲染的最终报告。
- `assets/0729复核人工确认数据_v2.csv`：0729 人工数据的 v2 重标（`is_violation` / `is_fraud` / `risk_level` / `scene_category`）。
- `assets/复核数据_v2.csv`：**当前 v2 主数据集，9381 条**，三个 cohort：`human_0729` 1447、`agent_1022` 6353、`human_cq_normal` 1581；`cohort` / `source_file` / `label_source` 保留来源。
- `assets/复核数据_hq_gold.csv`：**高质量数据集人工金标（2026-12-01 口径）**，29,905 条（30,670 原始去重后）。来源为 `高质量数据集.csv` 的 4 个 `*_match_result.csv`（26,571 条）+ `CQ_highrisk_level_1101-1116.csv`（3,334 条，业务确认人工金标；源导出仅 `cq_agent_*`，原始字段保留为 `old_*`，`gold_status=human_gold_confirmed`）。分布：合规 14,635 / 低风险 11,651 / 中风险 79 / 高风险 3,540（4.2 2,676 + 4.1 高 864）；`is_fraud=1` 2,676。`*_unmatch_result.csv` 仍不是金标。生成脚本 `eval/import_hq_gold.py`，统计 `runs/hq_gold/summary.json`；与 `复核数据_v2.csv` 有 3,763 个 ID 重叠（高风险 49、4.2 28），合并时必须去重。
- `assets/复核数据_v2.pre_human1022.bak.csv`：并入 10.22 人批复核与重庆正常数据之前的 7800 条备份。
- `assets/复核数据_v2.pre_specreview.bak.csv`：242 条专项复核回填之前的备份。
- `runs/labels_v2/summary.json` / `review_queue.csv`：0729 cohort 的标签分布与历史 135 条待复核队列（已完成）。
- `runs/labels_v2/summary_combined.json`：当前 9381 条的标签分布；历史 7800 条版本见 `summary_combined.pre_review.bak.json`。
- `runs/labels_v2/review_queue_combined.csv` / `.xlsx`：**历史** 242 条待复核队列与人工复核工作簿，全部已关闭，保留作审计线索。
- `runs/labels_v2/review_queue_复核结论.csv`：242 条逐条复核结论（`复核_is_fraud` / 场景 / 风险 / 依据 / 来源 / 是否改判）。
- `runs/labels_v2/spec_review/`：复核报告 `复核报告.md`、引擎明细 `verdicts.csv`、合并结论 `final_conclusions.csv`、裁定证据 `disagreements.md`、双复核来源冲突 `conflicts_human1022_vs_spec.csv`。
- `runs/labels_v2/human_review_merge_summary.json`：10.22 人批复核 + 重庆正常数据合并的统计与口径（含 107 条优先级规则）。
- `eval/make_review_workbook.py`：由 `review_queue_combined.csv` 生成复核工作簿（历史工具，可复跑）。
- `eval/merge_human_review.py`：并入 10.22 人批复核与重庆正常数据的合并脚本（默认 dry-run，`--write` 落盘）。
- `runs/labels_v2/extra_splits.json` / `extra_details.jsonl`：agent_1022 + human_cq_normal 的拆分与原始 LLM 标注明细；并入正常数据前的版本见 `extra_splits.pre_normal.bak.json`。
- `runs/labels_v2/probe_v2_diagnostic.json`：v1 probe 在 v2 `is_fraud` 上按 cohort 的重评分诊断（仅 human cohort，非 v2 模型）。
- `eval_v2/`：v2 goldens（二分类 **9381** / 4.1 大类 **6714** / 4.2 类型 **919**）、簇级拆分 `splits.json`、`stats.json` 与 README。
- `eval/task_v2.py`：v2（4.2 涉诈）的 prompt/rubric 定义；`eval/features.py --task v2` 据此提特征。
- `runs/v2/features_binary.npz`：v2 全量特征（9381×4×2560，最后一 token，层 8/16/24/32）。
- `runs/v2/probe/`：v2 probe 网格、选中头与全量预测（`predictions.jsonl`）。
- `runs/v2/report.md` / `runs/v2/gate_results.json`：由 `eval/report_v2.py` 生成的 v2 probe 主门禁、FPR5/FPR10 操作点、与 v1 配对比较及错误分析。
- `runs/external_cq/`：重庆行业卡外部批次汇总（`summary_by_file.csv` / `summary_scene_long.csv`）、去重后的外部正常集 `normal_1030.jsonl`、时间外推池 `forward_1103_1113.jsonl`、冻结 probe 打分结果（`normal_1030/`、`normal_1030_unmatch/`、`forward_1103_1113/`）、外部复核工作簿 `review_queue_external.xlsx`、抽样复核 `review_sample.xlsx`、已确认正例 `confirmed_positive.csv`、抽样计划 `sampling_plan.csv`、抽样噪声估计 `sample_noise_estimates.csv`、贷款/顶名规则复核 `loan_recheck.md` / `loan_recheck.csv`、最终外部标签 `labels_external_final.csv`、待定 105 条 `pending_105.csv`、时间外推结果 `forward_eval.json`、合并外部正例 recall `combined_recall.json`、最终状态汇总 `final_state.json`、FPR10 主操作点决策 `fpr10_operating_point.md`、成本曲线 `fpr10_cost_curve.csv`、影子运行方案 `shadow_run_protocol.md`、影子运行数据 `shadow_1101_1116.jsonl` 与输出 `shadow_1101_1116/`（`initial_results.md`、`review.xlsx`、`shadow_summary.json`、`flagged.csv`、`unflagged_sample.csv`）、20261115-1125 匹配批次 `match_1115_1125.jsonl` 与输出 `match_1115_1125/`、标签策略 `labeling_policy.md` 与复评报告 `report.md`；打分脚本为 `eval/score_external.py`。
- `eval/external_labels.py`：解析外部 `CQ_Agent_res`（违规/涉诈 + 风险 + 场景/子类），并生成仅供复核参考的 v2 建议标签。
- `eval/make_external_review_workbook.py`：由外部 JSONL 与冻结 probe 预测生成复核工作簿（agent 涉诈 / 正常冲突 / 旧涉诈-agent 正常三个队列）。
- `eval/plan_external_review.py`：生成已确认正例、按场景分层抽样计划（88/193）与抽样汇总。
- `eval/make_external_sample_workbook.py`：把抽样清单渲染成人工复核工作簿。
- `eval/apply_external_sample.py`：读取填好的抽样复核结论（CSV/XLSX，支持 GBK），支持 `--overrides` 按审计文件覆盖个别结论；按场景估计 precision/Wilson CI，并按「点估计≥0.90 且下界≥0.70」自动采纳该场景剩余行，产出 `labels_external_final.csv`。
- `eval/eval_external_forward.py`：只用已决定标签，在 11-04..11-13 时间外推集上计算冻结 probe 的 recall/TNR 与 Wilson CI，输出 `forward_eval.json`；未决 agent 涉诈行排除。
- `eval/make_shadow_workbook.py`：把 2026-11-01..11-16 高风险影子数据的冻结打分渲染成复核工作簿（已标记全量 + 未标记随机 200 条 FN 审计），并输出 `shadow_summary.json`。
- `eval/shadow_monitor.py`：读取填好的旧版（4.2 单头）影子复核工作簿，按已标记复核和未标记抽样外推，输出 precision、estimated recall 与 `monitor.json`。二阶段分诊工作簿用 `triage_shadow_monitor.py`。
- `eval/run_shadow.py`：影子运行一键管线。默认 `--pipeline triage`：CSV → goldens（`label=未标注`）→ highrisk 特征（默认只提 **layer 24/32**）→ `score_triage` → 分诊抽样工作簿，产物在 `runs/v2/shadow/<name>/`；`--pipeline legacy` 保留 v2 特征 → `score_external` → `review.xlsx` 旧流程。`--reuse-features` 会校验 feature ids 与 goldens 一致、且包含所需层；批次默认与 `eval_v2/goldens_highrisk_v2.jsonl` 做 ID/正文重叠检查并拒绝重叠，`--allow-overlap` 仅供 dry-run；`--unflagged-n` 默认 1000。
- `eval/eval_labeled_batch.py`：对带标签的外部批次（如 1115-1125 匹配集）按冻结阈值计算 recall/TNR/CI 与 FN，输出 `eval.json`。
- `eval/task_highrisk.py`：高风险任务（`risk_level=高风险`，含 4.1 高风险）的 prompt/rubric。
- `eval/probe_highrisk.py`：高风险线性头；dev 非高风险 FPR≤10% 校准阈值、gate 只评一次，输出 `runs/v2/probe_highrisk/` 与 `runs/v2/gate_results_highrisk.json`。
- `eval/eval_stratified.py`：分层/加权评估，支持 `--stratum-col`、`--weights`、按日期/簇 bootstrap 与 Wilson CI，阈值从 gate JSON 读取。
- `eval/archive/probe_41high.py`：专用 4.1 高风险头；与 4.2 头 OR 组合，阈值 dev FPR≤10% 校准，产出 `runs/v2/probe_41high/` 与 `runs/v2/gate_results_41high.json`。
- `eval_v2/goldens_highrisk.jsonl`：9,381 条高风险 goldens（高 1,285 / 非高 8,096）。
- `runs/v2/features_highrisk.npz`、`runs/v2/probe_highrisk/`、`runs/v2/gate_results_highrisk.json`、`runs/v2/highrisk_report.md`、`runs/v2/highrisk_stratified.json`：高风险头与首版评估。
- `eval/build_highrisk_gold.py` / `eval_v2/goldens_highrisk_v2.jsonl` / `runs/v2/highrisk_gold_split.json`：2026-12-01 重建的高风险任务数据（35,427 条；cal 29,587 / dev 2,548 / gate 1,204 / external 2,088；高风险 4,775 = 4.2 3,566 + 4.1高 1,209；时间 + 近重复簇；external 为 11/15–11/25 时间外推）。
- `eval/merge_feature_shards.py` / `runs/v2/features_highrisk_v2.npz`：高分片并行提特征后的合并产物。
- `eval/report_highrisk.py` / `runs/v2/gate_results_highrisk_v2.json` / `runs/v2/report_highrisk_v2.md`：重建后的高风险 probe 报告，gate/external 与 4.2/4.1 分开报告。结果：layer 32 / L2 0.01 / cw none；gate @FPR10 recall 0.890（4.2 0.898 / 4.1高 0.866），external 0.892（4.2 0.928 / 4.1高 0.792）；gate recall 差 1.0pp 未过，FPR/ECE 通过。
- `eval/probe_41high_v2.py` / `runs/v2/probe_41high_v2/` / `runs/v2/gate_results_41high_v2.json`：在新 gold 上重训专用 4.1 头（gate 4.1 0.921 / external 0.875）并与新训专用 4.2 头做 OR/联合阈值；专用 4.2 头偏弱（gate 0.836 / external 0.841），4.1+专用4.2 头在 dev FPR10 下 external 仅 0.871，不采用。
- `eval/archive/combine_41_main.py` / `runs/v2/combine_41_main.json` / `runs/v2/report_41_main.md`：4.1 专用头 + 全高风险主头。各自 dev FPR10 的 OR 可达 external 0.957，但 external FPR 12.3%（突破 FPR10）；dev 组合 FPR≤10% 的 2D OR 网格（t41=0.0448、tmain=0.1387）得到 **gate 0.898（4.2 0.884 / 4.1高 0.937）FPR 5.9%，external 0.903（4.2 0.913 / 4.1高 0.875）FPR 9.0%**。
- `eval/scene_router.py` / `runs/v2/scene_router.json` / `runs/v2/scene_router_report.md`：loan-vs-rest 场景路由 + Stage 1 OR 的二阶段分诊。路由头 layer 32 / L2 0.1 / balanced，全量 external loan recall 0.953 / precision 0.996，但 flagged 子集 loan recall 0.621；预测类别分诊在 external 0.10 阈值下复核 **283（13.6%）**、overall **0.935**（4.2 0.942 / 4.1高 0.917）；金标类别上界 283 / 0.946。
- `runs/v2/scene_router_flagged.json` / `.md`（`--train-mode flagged`）：flagged 子集 loan recall 提高（external 0.891 / gate 0.886 / dev 0.894），但 precision 下降（external 0.917 / gate 0.495 / dev 0.572）；分诊 0.10 external 281/0.935（与全量训练基本持平），0.15 241/0.892、0.20 210/0.871、0.25 188/0.849（均低于全量训练/金标上界）。**flagged-only 训练暂未带来净收益，0.10 仍建议用全量训练路由头；后续在 flagged/难负例框架内做 precision-aware 选型。**
- `runs/v2/shadow_protocol_v2.md`：2026-12-07 冻结的二阶段分诊影子协议：Stage 1 OR + 全量路由 0.10 + 主头保护；必须抽检被清除流测 TP 清除率，抽未标记流估 Stage 1 FN。**external 11/15–11/25 已相当于 dev，不再用于选阈值；最终检查需 11/26 之后的新批次，只看一次。** 下一轮选型只在 dev 上做，目标为固定复核量下最小化 TP 清除数，难例以「被清除的 TP/清除流高风险」为主、「误留复核的非贷款」为辅。**业务确认采用 A：清除 predicted 贷款相关（p_loan>=0.5）且 max<0.10；predicted non-loan 保留；0.5 是路由决策，0.10 是清除阈值，不可混用。**
- `eval/archive/triage_clearability.py` / `runs/v2/triage_clearability.json` / `runs/v2/triage_clearability_report.md`：下一轮 clearability 头 dev 干跑（cal flagged 8,071，dev 固定复核 971 / 38.1%）。选中 layer 24 / L2 0.1 / none / threshold 0.0950：dev TP 清除 21 / 清除 FP 58 / 最终 recall 0.922（4.2 0.926 / 4.1高 0.907）；**gate 确认 502（41.7%）/ TP 清除 18 / 最终 recall 0.908（4.2 0.911 / 4.1高 0.898），差于冻结 loan-router 0.10（gate 507 / TP 清除 9 / 0.926）**。不采用；只改目标、无影子安全难例不足以提升。产物含 `runs/v2/triage_clearability/`。
- `eval/fit_loan_router.py` / `eval/score_triage.py` / `eval/make_triage_shadow_workbook.py` / `runs/v2/shadow_dryrun/`：影子评分与抽样管线。冻结 router 头在 `runs/v2/scene_router/probe_head.npz`；`score_triage.py` 应用 Stage 1 OR + loan-router 0.10 + 主头保护；`make_triage_shadow_workbook.py` 生成清除流/未标记流/保留复核抽样工作簿（高风险 = `复核_risk_level=高`）；`triage_shadow_monitor.py` 结算填好的工作簿：按抽样分层加权估计 TP 清除数/率、清除 precision、Stage 1 / 最终 recall、复核率与复核 precision（按 4.2 / 4.1高 拆分），分层 Dirichlet 后验 95% 区间（全量复核层固定），可选 go/no-go 阈值按区间保守端检查；标注缺失或不一致时退出码 2。Dry-run（external，仅验证管线）：2,088 条 / Stage 1 335 / 清除 52 / 保留 283 / 未标记 1,753；清除流全量、未标记抽 300（权重约 5.8–6.0）、保留复核全量。**不是影子结论，等 11/26 之后新批次。**
- `scripts/recompute_recall_at_fpr.py` / `runs/recall_at_fpr_recompute.md`：2026-12-08 按修复后的 `recall_at_fpr` 重算历史报告/JSON。关键值：m0.5 gate recall@FPR5 raw 0.232 / L0 0.191 / probe 0.459；v2 gate_full recall@FPR10 0.970、gate_primary（human_0729）0.879。原文件备份 `*.pre_recallfix.bak`；probe_grid 中未选中配置的 grid 条目未重训。
- `eval/heads.py`：所有线性头共用的机械部分——`standardize` / `fit_logistic` / `predict` / `threshold_for_fpr`、`grid_search`（层 × L2 × class_weight，dev 选型规则由各脚本以回调传入）、`fit_head` 重拟合、`save_head` / `load_head` / `head_probs`（numpy 打分，影子管线不依赖 torch）。`probe.py`、`probe_highrisk.py`、`probe_41high_v2.py`、`scene_router.py`、`fit_loan_router.py`、`score_external.py`、`score_triage.py` 均基于它。
- `eval/fileio.py`：`load_jsonl` / `write_jsonl` / `load_by_id`（按 `id` 建索引，可 `missing_ok`）/ `load_csv` / `load_csv_with_header`（utf-8-sig → gb18030 → gbk 回退，Excel 导出的 GBK CSV 也能读）/ `load_features` / `sha256_file`。新脚本读写文件优先用这里的函数。
- `eval/report_fmt.py`：报告脚本共用的 Markdown 格式化（`num` 浮点保留小数、整数原样；`fixed` 整数也保留小数；`ci`；`table`）。已提交报告的逐字节输出依赖这些规则，改动前先跑对拍。
- 检查：`.venv312/bin/python -m ruff check .` 与 `.venv312/bin/python -m pytest`（开发依赖见 `requirements-dev.txt`，另需 CPU 版 torch）。GitHub Actions（`.github/workflows/ci.yml`）在 push main 和 PR 时跑同样两步；CI 用 sparse checkout 跳过 `.npz`、`assets/`、`.jsonl`、`.xlsx`，测试不要依赖这些文件，确需时用 `pytest.mark.skipif` 兜底。ruff 规则在 `ruff.toml`，`eval/archive/` 不检查。
- `scripts/parity_probe_refactor.py`：在两个 git ref 上用同一输入跑上述脚本，逐文件对比（JSON/JSONL/MD 逐字节、`.npz` 逐数组），用于确认重构不改变冻结产物。
- `eval/archive/`：已关闭实验的脚本（`probe_41high.py`、`combine_41_main.py`、`triage_clearability.py`），见该目录 README。

## 高风险任务重建复现

```bash
# 1) 金标 + 时间/近重复簇切分
.venv312/bin/python eval/build_highrisk_gold.py --write

# 2) 4 个 shard 并行提特征（GPU 3-6），再合并
bash runs/v2/run_features_highrisk_v2.sh
.venv312/bin/python eval/merge_feature_shards.py \
  --goldens eval_v2/goldens_highrisk_v2.jsonl \
  --shards runs/v2/features_highrisk_v2_shard0.npz \
           runs/v2/features_highrisk_v2_shard1.npz \
           runs/v2/features_highrisk_v2_shard2.npz \
           runs/v2/features_highrisk_v2_shard3.npz \
  --out runs/v2/features_highrisk_v2.npz

# 3) dev 选型/校准，gate 与 external 各评一次
.venv312/bin/python eval/probe_highrisk.py \
  --features runs/v2/features_highrisk_v2.npz \
  --goldens eval_v2/goldens_highrisk_v2.jsonl \
  --out-dir runs/v2/probe_highrisk_v2 \
  --gate-results runs/v2/gate_results_highrisk_v2.json \
  --external-split external

# 4) 报告（4.2 / 4.1 高风险分开）
.venv312/bin/python eval/report_highrisk.py \
  --results runs/v2/gate_results_highrisk_v2.json \
  --split runs/v2/highrisk_gold_split.json \
  --out runs/v2/report_highrisk_v2.md
```

注意：`runs/v2/features_highrisk_v2*.npz` 约 1–1.5GB，**不要提交到 git**（远程单文件上限 100MB）；保留在本地或用外部存储。
