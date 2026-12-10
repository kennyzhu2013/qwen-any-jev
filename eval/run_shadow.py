#!/usr/bin/env python
"""One-command shadow-run pipeline for a new high-risk CSV batch.

Does not train or select anything.

--pipeline triage (default; runs/v2/shadow_protocol_v2.md):
  build deduped goldens -> highrisk features -> score_triage (frozen Stage 1 +
  loan router + main-head protection) -> cleared / unflagged / kept sampling
  workbook under runs/v2/shadow/<name>/.  After review, settle it with
  eval/triage_shadow_monitor.py.

--pipeline legacy: v2 features -> score_external (frozen 4.2 head) ->
  make_shadow_workbook under runs/external_cq/<name>/.

Usage:
  python eval/run_shadow.py --source /path/to/CQ_highrisk_level_YYYYMMDD-YYYYMMDD.csv \
      --name shadow_YYYYMMDD_YYYYMMDD --device cuda
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.fileio import load_jsonl, write_jsonl  # noqa: E402


def state_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text or "").encode("utf-8")).hexdigest()


def source_date_of(row: dict, rid: str) -> str:
    for key in ("source_date", "date", "call_date"):
        value = str(row.get(key) or "").strip()
        if value:
            return value
    return rid[:8]


def check_reference_overlap(rows: list[dict], allow: bool = False,
                            reference: Path | None = None) -> None:
    """Refuse a shadow batch that overlaps the frozen train/dev/gate/external rows."""
    path = reference or (ROOT / "eval_v2" / "goldens_highrisk_v2.jsonl")
    if not path.exists():
        print(f"overlap check skipped: {path} absent")
        return
    ref = load_jsonl(path)
    ref_ids = {str(r.get("id")) for r in ref if r.get("id")}
    ref_hashes = {state_hash(str(r.get("state") or "")) for r in ref}
    id_overlap = [str(r["id"]) for r in rows if str(r["id"]) in ref_ids]
    content_overlap = [str(r["id"]) for r in rows if state_hash(str(r.get("state") or "")) in ref_hashes]
    if (id_overlap or content_overlap) and not allow:
        raise SystemExit(
            "shadow batch overlaps the frozen reference: "
            f"{len(id_overlap)} id overlap, {len(content_overlap)} content overlap; "
            f"examples id={id_overlap[:5]} content={content_overlap[:5]}. "
            "Use --allow-overlap only for an explicit dry-run."
        )
    print(f"overlap check: {len(id_overlap)} id / {len(content_overlap)} content overlaps"
          + (" (allowed)" if allow else ""))


def validate_features(path: Path, rows: list[dict], required_layers: list[int]) -> None:
    """Ensure a reused cache matches the current goldens and contains required layers."""
    data = np.load(path, allow_pickle=True)
    ids = [str(x) for x in data["ids"]]
    expected = [str(r["id"]) for r in rows]
    if ids != expected:
        raise SystemExit(
            f"{path}: feature ids do not match goldens ({len(ids)} vs {len(expected)}); "
            "delete the cache or rerun without --reuse-features"
        )
    layers = {int(x) for x in data["layers"]}
    missing = sorted(set(required_layers) - layers)
    if missing:
        raise SystemExit(f"{path}: missing layers {missing}; required {required_layers}")
    print(f"features validated: {len(ids)} rows, layers={sorted(layers)}")


def csv_to_goldens(source: Path, name: str, pipeline: str) -> list[dict]:
    """Dedupe a CQ export by call id; agent fields are kept for reference only."""
    with source.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    seen: set[str] = set()
    out = []
    for r in rows:
        rid = r.get("data_id") or r.get("callid") or r.get("id")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        agent_fraud = int(r.get("cq_agent_is_fraud") or 0)
        if pipeline == "legacy":
            label = "agent_涉诈" if agent_fraud == 1 else "agent_非涉诈"
        else:
            # Unlabelled batch: score_triage copies label/is_fraud into predictions,
            # so do not let agent output pose as gold.
            label = "未标注"
        out.append({
            "id": rid,
            "state": r.get("content") or r.get("state") or "",
            "label": label,
            "split": name,
            "cohort": name,
            "category": r.get("cq_agent_scene_category") or "",
            "source_file": source.name,
            "source_date": source_date_of(r, rid),
            "agent_is_fraud": agent_fraud,
            "agent_scene": r.get("cq_agent_scene_category") or "",
            "agent_subtype": r.get("cq_agent_scene_subtype") or "",
            "agent_risk": r.get("cq_agent_risk_level") or "",
        })
    return out


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pipeline", choices=["triage", "legacy"], default="triage")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter for the pipeline steps")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--unflagged-n", type=int, default=1000,
                    help="triage: unflagged-stream sample size; 300 is too small "
                         "for a conservative Stage-1 recall lower bound")
    ap.add_argument("--layers", default=None,
                    help="feature layers; default 24,32 for triage and "
                         "8,16,24,32 for legacy")
    ap.add_argument("--reuse-features", action="store_true",
                    help="skip feature extraction when the features file already exists "
                         "(ids and required layers are validated)")
    ap.add_argument("--allow-overlap", action="store_true",
                    help="allow overlap with the frozen reference; only for explicit dry-runs")
    args = ap.parse_args(argv)

    default_layers = "24,32" if args.pipeline == "triage" else "8,16,24,32"
    layers_arg = args.layers or default_layers
    required_layers = [int(x) for x in layers_arg.split(",") if x.strip()]

    if args.pipeline == "triage":
        out_dir = ROOT / "runs" / "v2" / "shadow"
        features = out_dir / f"{args.name}_features.npz"
    else:
        out_dir = ROOT / "runs" / "external_cq"
        features = out_dir / f"features_{args.name}.npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    goldens = out_dir / f"{args.name}.jsonl"
    batch_dir = out_dir / args.name

    rows = csv_to_goldens(Path(args.source), args.name, args.pipeline)
    write_jsonl(goldens, rows)
    print(f"goldens: {goldens} ({len(rows)} rows)")
    check_reference_overlap(rows, allow=args.allow_overlap)

    py = args.python
    if args.reuse_features and features.exists():
        print(f"reusing {features}")
        validate_features(features, rows, required_layers)
    else:
        run([py, str(ROOT / "eval/features.py"),
             "--task", "highrisk" if args.pipeline == "triage" else "v2",
             "--goldens", str(goldens), "--out", str(features),
             "--device", args.device, "--batch-size", str(args.batch_size),
             "--layers", layers_arg])
        if features.exists():
            validate_features(features, rows, required_layers)

    if args.pipeline == "triage":
        predictions = out_dir / f"{args.name}_predictions.jsonl"
        run([py, str(ROOT / "eval/score_triage.py"),
             "--features", str(features), "--goldens", str(goldens),
             "--out", str(predictions)])
        run([py, str(ROOT / "eval/make_triage_shadow_workbook.py"),
             "--predictions", str(predictions), "--goldens", str(goldens),
             "--out-dir", str(batch_dir), "--unflagged-n", str(args.unflagged_n)])
        workbook = batch_dir / "shadow_workbook.xlsx"
        print(f"shadow run ready: {workbook}")
        print(f"after review: {py} eval/triage_shadow_monitor.py --workbook {workbook}")
    else:
        run([py, str(ROOT / "eval/score_external.py"),
             "--features", str(features), "--out-dir", str(batch_dir)])
        run([py, str(ROOT / "eval/make_shadow_workbook.py"),
             "--goldens", str(goldens),
             "--predictions", str(batch_dir / "predictions.jsonl"),
             "--out-dir", str(batch_dir)])
        print(f"shadow run ready: {batch_dir / 'review.xlsx'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
