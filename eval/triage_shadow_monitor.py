#!/usr/bin/env python
"""Settle a reviewed two-stage triage shadow workbook (``shadow_protocol_v2.md``).

Reads the filled ``shadow_workbook.xlsx`` written by
``eval/make_triage_shadow_workbook.py`` plus its ``sampling_summary.json`` and
estimates, separately for 4.2 / 4.1 high-risk:

  * Stage 1 recall = (high in cleared + high in kept) / all high;
  * final recall = high in kept / all high;
  * TP cleared count and TP clear rate = high in cleared / all high;
  * clear precision = high in cleared / cleared;
  * review volume / rate and review precision = high in kept / kept.

Positive class is ``复核_risk_level == 高`` (4.2 is always high-risk; a row
with ``复核_is_fraud == 1`` is 4.2, any other high-risk row is 4.1 high).

Estimation is stratified with the strata the sampler used (cleared: score
band; unflagged / kept: source_date x cohort): each stratum contributes its
population times its reviewed high-risk rate.  95% CIs come from per-stratum
Dirichlet posterior draws with a population-split Jeffreys prior (fully reviewed strata are
fixed); single-stream proportions also
get a Wilson CI on the Kish effective sample size.

Usage:
  python eval/triage_shadow_monitor.py --workbook runs/v2/shadow/<batch>/shadow_workbook.xlsx
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import wilson_ci  # noqa: E402

STREAMS = {"cleared": "清除流抽检", "unflagged": "未标记FN抽检", "kept": "保留复核抽检"}
HIGH_VALUES = {"高", "高风险"}
RISK_VALUES = {"合规", "低", "中", "高", "低风险", "中风险", "高风险"}
TYPES = ("all", "4.2", "4.1高")


@dataclass
class Stratum:
    population: float
    census: bool
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    scenes: list[str] = field(default_factory=list)
    n_rows: int = 0


def stratum_key(stream: str, row: dict) -> str:
    if stream == "cleared":
        return str(row.get("score_band") or "")
    return f"{row.get('source_date') or ''}|{row.get('cohort') or ''}"


def parse_is_fraud(value) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    if text in ("1", "1.0", "是"):
        return 1
    if text in ("0", "0.0", "否"):
        return 0
    raise ValueError(f"复核_is_fraud must be 1/0, got {value!r}")


def parse_risk(value) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    if text not in RISK_VALUES:
        raise ValueError(f"复核_risk_level must be one of 合规/低/中/高, got {value!r}")
    return text


def read_sheet(ws) -> list[dict]:
    rows = ws.iter_rows(values_only=True)
    header = [str(h) if h is not None else "" for h in next(rows)]
    return [dict(zip(header, r)) for r in rows if any(v not in (None, "") for v in r)]


def load_streams(workbook: Path) -> dict[str, list[dict]]:
    from openpyxl import load_workbook

    wb = load_workbook(workbook, read_only=True, data_only=True)
    missing = [s for s in STREAMS.values() if s not in wb.sheetnames]
    if missing:
        raise SystemExit(f"workbook lacks sheets {missing}")
    return {name: read_sheet(wb[sheet]) for name, sheet in STREAMS.items()}


def build_strata(stream: str, rows: list[dict], errors: list[str],
                 unreviewed: collections.Counter) -> dict[str, Stratum]:
    grouped: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        grouped[stratum_key(stream, r)].append(r)
    strata = {}
    for key, members in grouped.items():
        weights = {round(float(r.get("sample_weight") or 1.0), 9) for r in members}
        if len(weights) != 1:
            errors.append(f"{stream}/{key}: mixed sample_weight {sorted(weights)}")
            continue
        weight = weights.pop()
        high, f42, f41, scenes = [], [], [], []
        for r in members:
            try:
                is_fraud = parse_is_fraud(r.get("复核_is_fraud"))
                risk = parse_risk(r.get("复核_risk_level"))
            except ValueError as exc:
                errors.append(f"{stream}/{r.get('id')}: {exc}")
                continue
            if is_fraud is None and risk is None:
                unreviewed[stream] += 1
                continue
            if is_fraud is None or risk is None:
                errors.append(f"{stream}/{r.get('id')}: fill both 复核_is_fraud and 复核_risk_level")
                continue
            is_high = risk in HIGH_VALUES
            if is_fraud == 1 and not is_high:
                errors.append(f"{stream}/{r.get('id')}: 4.2 (is_fraud=1) must be 高风险, got {risk}")
                continue
            high.append(is_high)
            f42.append(is_high and is_fraud == 1)
            f41.append(is_high and is_fraud == 0)
            scenes.append(str(r.get("复核_scene") or "") if is_high else "")
        strata[key] = Stratum(
            population=weight * len(members),
            census=abs(weight - 1.0) < 1e-9 and len(high) == len(members),
            labels={"all": np.asarray(high, bool), "4.2": np.asarray(f42, bool),
                    "4.1高": np.asarray(f41, bool)},
            scenes=scenes, n_rows=len(members),
        )
    return strata


def stream_totals(strata: dict[str, Stratum], rng: np.random.Generator | None = None):
    """Estimated high-risk count per type.

    With ``rng``, each non-census stratum's (4.2, 4.1高, other) rates are drawn
    from a Dirichlet posterior instead of resampling rows: a plain bootstrap
    collapses to a zero-width interval when a sampled stratum has no high-risk
    rows, which is the usual case for the unflagged stream.  One stream-level
    Jeffreys prior (0.5 per category) is split across strata by population
    share, so many small strata do not each add half a phantom positive.
    """
    totals = dict.fromkeys(TYPES, 0.0)
    sampled_pop = sum(s.population for s in strata.values() if not s.census) or 1.0
    for s in strata.values():
        n = len(s.labels["all"])
        if n == 0:
            continue
        k42 = float(s.labels["4.2"].sum())
        k41 = float(s.labels["4.1高"].sum())
        if rng is None or s.census:
            p42, p41 = k42 / n, k41 / n
        else:
            a = 0.5 * s.population / sampled_pop
            p42, p41, _ = rng.dirichlet([k42 + a, k41 + a, n - k42 - k41 + a])
        totals["4.2"] += s.population * p42
        totals["4.1高"] += s.population * p41
    totals["all"] = totals["4.2"] + totals["4.1高"]
    return totals


def metrics_from(totals: dict[str, dict[str, float]], pops: dict[str, float]) -> dict:
    n_all = sum(pops.values())
    out: dict[str, float | None] = {}
    for t in TYPES:
        high = totals["cleared"][t] + totals["kept"][t] + totals["unflagged"][t]
        out[f"high_total[{t}]"] = high
        out[f"stage1_recall[{t}]"] = (totals["cleared"][t] + totals["kept"][t]) / high if high else None
        out[f"final_recall[{t}]"] = totals["kept"][t] / high if high else None
        out[f"tp_cleared[{t}]"] = totals["cleared"][t]
        out[f"tp_clear_rate[{t}]"] = totals["cleared"][t] / high if high else None
        out[f"unflagged_high[{t}]"] = totals["unflagged"][t]
    out["clear_precision"] = totals["cleared"]["all"] / pops["cleared"] if pops["cleared"] else None
    out["review_precision"] = totals["kept"]["all"] / pops["kept"] if pops["kept"] else None
    out["unflagged_high_rate"] = (totals["unflagged"]["all"] / pops["unflagged"]
                                  if pops["unflagged"] else None)
    out["review_rate"] = pops["kept"] / n_all if n_all else None
    return out


def kish_wilson(strata: dict[str, Stratum]) -> list[float] | None:
    """Wilson CI of a stream's high-risk rate on the Kish effective n."""
    w, y = [], []
    for s in strata.values():
        n = len(s.labels["all"])
        if n:
            w += [s.population / n] * n
            y += s.labels["all"].tolist()
    if not w:
        return None
    w_arr, y_arr = np.asarray(w), np.asarray(y, float)
    n_eff = w_arr.sum() ** 2 / (w_arr ** 2).sum()
    p = float((w_arr * y_arr).sum() / w_arr.sum())
    n_round = max(1, int(round(n_eff)))
    return list(wilson_ci(int(round(p * n_round)), n_round))


def band_breakdown(strata: dict[str, Stratum]) -> dict:
    out = {}
    for key in sorted(strata):
        s = strata[key]
        n = len(s.labels["all"])
        out[key] = {
            "population": s.population, "reviewed": n,
            "high_rate": float(s.labels["all"].mean()) if n else None,
            "tp_cleared_est": s.population * float(s.labels["all"].mean()) if n else None,
        }
    return out


def scene_breakdown(strata: dict[str, Stratum]) -> dict:
    est: dict[str, float] = collections.defaultdict(float)
    for s in strata.values():
        n = len(s.labels["all"])
        for scene in s.scenes:
            if scene:
                est[scene] += s.population / n
    return dict(sorted(est.items(), key=lambda kv: -kv[1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workbook", required=True)
    ap.add_argument("--summary", default=None,
                    help="sampling_summary.json (default: next to the workbook)")
    ap.add_argument("--out", default=None, help="monitor JSON (default: next to the workbook)")
    ap.add_argument("--report", default=None, help="Markdown report (default: next to the workbook)")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="estimate from reviewed rows even if some sampled rows are blank")
    ap.add_argument("--max-tp-clear-rate", type=float, default=None)
    ap.add_argument("--min-stage1-recall", type=float, default=None)
    ap.add_argument("--min-final-recall", type=float, default=None)
    ap.add_argument("--max-review-rate", type=float, default=None)
    args = ap.parse_args(argv)

    workbook = Path(args.workbook)
    summary_path = Path(args.summary) if args.summary else workbook.parent / "sampling_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    streams = load_streams(workbook)

    errors: list[str] = []
    unreviewed: collections.Counter = collections.Counter()
    strata = {name: build_strata(name, rows, errors, unreviewed) for name, rows in streams.items()}
    pops = {name: float(summary["samples"][name]["population"]) for name in STREAMS}
    for name in STREAMS:
        weighted = sum(s.population for s in strata[name].values())
        if strata[name] and abs(weighted - pops[name]) > 0.5:
            errors.append(f"{name}: Σ sample_weight {weighted:.1f} != population {pops[name]:.0f}")
        empty = [k for k, s in strata[name].items() if len(s.labels["all"]) == 0]
        if empty:
            errors.append(f"{name}: strata with no reviewed rows {empty}")
        if pops[name] and not strata[name]:
            errors.append(f"{name}: population {pops[name]:.0f} but no sampled rows")
    if unreviewed and not args.allow_incomplete:
        errors.append(f"unreviewed sampled rows {dict(unreviewed)}; finish review or pass "
                      "--allow-incomplete")
    if errors:
        print("\n".join(f"ERROR {e}" for e in errors), file=sys.stderr)
        return 2

    point = metrics_from({n: stream_totals(strata[n]) for n in STREAMS}, pops)
    rng = np.random.default_rng(args.seed)
    draws = [metrics_from({n: stream_totals(strata[n], rng) for n in STREAMS}, pops)
             for _ in range(args.draws)]
    ci = {}
    for key in point:
        vals = np.asarray([d[key] for d in draws if d[key] is not None], float)
        ci[key] = ([float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
                   if len(vals) else None)

    checks = []
    for name, key, bound, op in (
        ("TP 清除率 ≤", "tp_clear_rate[all]", args.max_tp_clear_rate, "le"),
        ("Stage 1 recall ≥", "stage1_recall[all]", args.min_stage1_recall, "ge"),
        ("最终 recall ≥", "final_recall[all]", args.min_final_recall, "ge"),
        ("复核率 ≤", "review_rate", args.max_review_rate, "le"),
    ):
        if bound is None:
            continue
        value = point[key]
        # Conservative side of the CI: upper bound for "≤" limits, lower for "≥".
        lo_hi = ci.get(key)
        robust = None if lo_hi is None else (lo_hi[1] if op == "le" else lo_hi[0])
        ok = value <= bound if op == "le" else value >= bound
        ok_ci = None if robust is None else (robust <= bound if op == "le" else robust >= bound)
        checks.append({"check": f"{name} {bound}", "metric": key, "value": value,
                       "ci_bound": robust, "pass_point": bool(ok),
                       "pass_ci": None if ok_ci is None else bool(ok_ci)})

    result = {
        "workbook": str(workbook),
        "dry_run": bool(summary.get("dry_run")),
        "populations": {**pops, "total": sum(pops.values())},
        "reviewed": {n: int(sum(len(s.labels["all"]) for s in strata[n].values())) for n in STREAMS},
        "unreviewed": dict(unreviewed),
        "metrics": point,
        "ci95": ci,
        "wilson_kish": {n: kish_wilson(strata[n]) for n in STREAMS},
        "cleared_by_band": band_breakdown(strata["cleared"]),
        "cleared_high_by_scene": scene_breakdown(strata["cleared"]),
        "unflagged_high_by_scene": scene_breakdown(strata["unflagged"]),
        "checks": checks,
        "posterior": {"draws": args.draws, "seed": args.seed},
    }
    out = Path(args.out) if args.out else workbook.parent / "monitor.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = Path(args.report) if args.report else workbook.parent / "monitor_report.md"
    report.write_text(render_report(result), encoding="utf-8")
    print(render_report(result))
    print(f"wrote {out} and {report}")
    return 0


def render_report(r: dict) -> str:
    m, ci = r["metrics"], r["ci95"]

    def f(key, pct=True):
        v = m.get(key)
        if v is None:
            return "—"
        lo_hi = ci.get(key)
        text = f"{v:.1%}" if pct else f"{v:.1f}"
        if lo_hi:
            text += (f" [{lo_hi[0]:.1%}, {lo_hi[1]:.1%}]" if pct
                     else f" [{lo_hi[0]:.1f}, {lo_hi[1]:.1f}]")
        return text

    pops = r["populations"]
    lines = ["# 二阶段分诊影子结算", ""]
    if r["dry_run"]:
        lines += ["> ⚠ dry-run 工作簿：只验证管线，不能用于上线结论。", ""]
    lines += [
        f"- 总通话 {pops['total']:.0f}：清除 {pops['cleared']:.0f} / 保留复核 {pops['kept']:.0f} / "
        f"Stage 1 未标记 {pops['unflagged']:.0f}",
        f"- 已复核：清除流 {r['reviewed']['cleared']} / 保留复核 {r['reviewed']['kept']} / "
        f"未标记 {r['reviewed']['unflagged']}；未填 {r['unreviewed'] or 0}",
        "- 高风险 = `复核_risk_level=高`；4.2 = 其中 `复核_is_fraud=1`，4.1高 = 其余。"
        "区间为分层 Dirichlet 后验抽样 95% 区间（Jeffreys 先验按人口分摊到各层）；全量复核的分层固定。",
        "",
        "| 指标 | 全部高风险 | 4.2 | 4.1高 |",
        "|---|---|---|---|",
    ]
    for label, key, pct in (
        ("估计高风险总数", "high_total", False),
        ("Stage 1 recall", "stage1_recall", True),
        ("最终 recall", "final_recall", True),
        ("TP 清除数（静默漏判）", "tp_cleared", False),
        ("TP 清除率", "tp_clear_rate", True),
        ("Stage 1 漏报（未标记中的高风险）", "unflagged_high", False),
    ):
        lines.append(f"| {label} | " + " | ".join(f(f"{key}[{t}]", pct) for t in TYPES) + " |")
    wk = r["wilson_kish"]

    def w(name):
        return "—" if not wk.get(name) else f"Wilson [{wk[name][0]:.1%}, {wk[name][1]:.1%}]"

    lines += [
        "",
        "| 单流比例 | 估计 | 单流 Wilson（Kish n_eff） |",
        "|---|---|---|",
        f"| 清除 precision（清除流中高风险占比） | {f('clear_precision')} | {w('cleared')} |",
        f"| 复核 precision | {f('review_precision')} | {w('kept')} |",
        f"| 未标记流高风险率 | {f('unflagged_high_rate')} | {w('unflagged')} |",
        f"| 复核率 | {m['review_rate']:.1%} | — |",
        "",
        "## 清除流按分数带",
        "",
        "| 分数带 | 清除量 | 已复核 | 高风险率 | 估计 TP 清除 |",
        "|---|---:|---:|---:|---:|",
    ]
    for band, b in r["cleared_by_band"].items():
        rate = "—" if b["high_rate"] is None else f"{b['high_rate']:.1%}"
        tp = "—" if b["tp_cleared_est"] is None else f"{b['tp_cleared_est']:.1f}"
        lines.append(f"| {band} | {b['population']:.0f} | {b['reviewed']} | {rate} | {tp} |")
    for title, key in (("清除流高风险按场景（估计数）", "cleared_high_by_scene"),
                       ("未标记流高风险按场景（估计数）", "unflagged_high_by_scene")):
        lines += ["", f"## {title}", ""]
        scenes = r[key]
        lines += [f"- {k or '（未填场景）'}：{v:.1f}" for k, v in scenes.items()] or ["- 无"]
    if r["checks"]:
        lines += ["", "## Go / No-go 检查", "",
                  "| 检查 | 点估计 | CI 保守端 | 点估计通过 | CI 通过 |", "|---|---:|---:|---|---|"]
        for c in r["checks"]:
            bound = "—" if c["ci_bound"] is None else f"{c['ci_bound']:.1%}"
            lines.append(f"| {c['check']} | {c['value']:.1%} | {bound} | "
                         f"{'✓' if c['pass_point'] else '✗'} | "
                         f"{'—' if c['pass_ci'] is None else ('✓' if c['pass_ci'] else '✗')} |")
    lines += ["", "决策表见 `runs/v2/shadow_protocol_v2.md`「Go / No-go」。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
