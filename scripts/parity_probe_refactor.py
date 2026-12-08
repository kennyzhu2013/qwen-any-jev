#!/usr/bin/env python
"""Check that the probe scripts produce identical outputs at two git refs.

Runs each probe/scoring script from an old ref (via ``git worktree``) and from
the current working tree on the same inputs, then compares every output file:
JSON/JSONL/Markdown byte-for-byte, ``.npz`` array-by-array.  Exit code 1 on
any difference.

Usage (GPU box with the real caches):
  python scripts/parity_probe_refactor.py --old-ref <sha-before-refactor> \
      --features-highrisk runs/v2/features_highrisk_v2.npz

Cases whose feature file is missing are skipped and reported as such.
"""
from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def cases(args) -> list[tuple[str, str, list[str], str | None]]:
    """(name, script relpath, argv with {out}, required feature file)."""
    hr, m05 = args.features_highrisk, args.features_m05
    return [
        ("probe_m05", "eval/probe.py",
         ["--features", m05, "--out-dir", "{out}/probe"], m05),
        ("probe_highrisk", "eval/probe_highrisk.py",
         ["--features", hr, "--goldens", args.goldens_highrisk,
          "--out-dir", "{out}/head", "--gate-results", "{out}/gate.json"], hr),
        ("probe_41high_v2", "eval/probe_41high_v2.py",
         ["--features", hr, "--goldens", args.goldens_highrisk,
          "--out-dir", "{out}/head", "--gate-results", "{out}/gate.json"], hr),
        ("scene_router_all", "eval/scene_router.py",
         ["--features", hr, "--goldens", args.goldens_highrisk,
          "--out", "{out}/router.json", "--report", "{out}/router.md"], hr),
        ("scene_router_flagged", "eval/scene_router.py",
         ["--features", hr, "--goldens", args.goldens_highrisk, "--train-mode", "flagged",
          "--out", "{out}/router.json", "--report", "{out}/router.md"], hr),
        ("fit_loan_router", "eval/fit_loan_router.py",
         ["--features", hr, "--goldens", args.goldens_highrisk,
          "--out-dir", "{out}/head"], hr),
        ("score_external", "eval/score_external.py",
         ["--features", args.features_score_v2, "--out-dir", "{out}/score"],
         args.features_score_v2),
        ("score_triage", "eval/score_triage.py",
         ["--features", args.features_score_highrisk, "--goldens", args.goldens_score_highrisk,
          "--out", "{out}/triage.jsonl"], args.features_score_highrisk),
    ]


def compare_npz(a: Path, b: Path) -> str | None:
    with np.load(a, allow_pickle=True) as x, np.load(b, allow_pickle=True) as y:
        if sorted(x.files) != sorted(y.files):
            return f"keys {sorted(x.files)} != {sorted(y.files)}"
        for k in x.files:
            if x[k].dtype != y[k].dtype or x[k].shape != y[k].shape:
                return f"{k}: {x[k].dtype}{x[k].shape} != {y[k].dtype}{y[k].shape}"
            if not np.array_equal(x[k], y[k]):
                diff = np.abs(x[k].astype(float) - y[k].astype(float)).max() \
                    if x[k].dtype.kind in "fc" else "n/a"
                return f"{k}: values differ (max abs {diff})"
    return None


def compare_dirs(old: Path, new: Path) -> list[str]:
    problems = []
    old_files = {p.relative_to(old) for p in old.rglob("*") if p.is_file()}
    new_files = {p.relative_to(new) for p in new.rglob("*") if p.is_file()}
    for rel in sorted(old_files ^ new_files):
        problems.append(f"{rel}: only in {'old' if rel in old_files else 'new'}")
    for rel in sorted(old_files & new_files):
        a, b = old / rel, new / rel
        if rel.suffix == ".npz":
            msg = compare_npz(a, b)
            if msg:
                problems.append(f"{rel}: {msg}")
        elif not filecmp.cmp(a, b, shallow=False):
            problems.append(f"{rel}: bytes differ")
    return problems


def run(python: str, script: Path, argv: list[str], out: Path, log: Path) -> float:
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        subprocess.run([python, str(script), *[a.replace("{out}", str(out)) for a in argv]],
                       cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=True)
    return time.perf_counter() - started


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-ref", required=True)
    ap.add_argument("--work", default="/tmp/parity_probe_refactor")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--features-highrisk", default="runs/v2/features_highrisk_v2.npz")
    ap.add_argument("--goldens-highrisk", default="eval_v2/goldens_highrisk_v2.jsonl")
    ap.add_argument("--features-m05", default="runs/m0.5/features_binary.npz")
    ap.add_argument("--features-score-v2",
                    default="runs/external_cq/features_match_1115_1125.npz")
    ap.add_argument("--features-score-highrisk",
                    default="runs/external_cq/features_match_1115_1125_highrisk.npz")
    ap.add_argument("--goldens-score-highrisk",
                    default="runs/external_cq/match_1115_1125_highrisk.jsonl")
    ap.add_argument("--only", default="", help="comma-separated case names")
    args = ap.parse_args()

    work = Path(args.work)
    old_tree = work / "old_tree"
    if work.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(old_tree)],
                       cwd=ROOT, capture_output=True)
        shutil.rmtree(work)
    work.mkdir(parents=True)
    subprocess.run(["git", "worktree", "add", "--detach", str(old_tree), args.old_ref],
                   cwd=ROOT, check=True, capture_output=True)

    only = {x for x in args.only.split(",") if x}
    failed = False
    try:
        for name, script, argv, required in cases(args):
            if only and name not in only:
                continue
            if required and not (ROOT / required).exists():
                print(f"SKIP {name}: missing {required}")
                continue
            if not (old_tree / script).exists():
                print(f"SKIP {name}: {script} not at {args.old_ref}")
                continue
            old_out, new_out = work / "old" / name, work / "new" / name
            t_old = run(args.python, old_tree / script, argv, old_out, work / f"{name}.old.log")
            t_new = run(args.python, ROOT / script, argv, new_out, work / f"{name}.new.log")
            problems = compare_dirs(old_out, new_out)
            status = "OK  " if not problems else "DIFF"
            n_files = sum(1 for p in new_out.rglob("*") if p.is_file())
            print(f"{status} {name}: {n_files} files (old {t_old:.0f}s / new {t_new:.0f}s)")
            for p in problems:
                print(f"     {p}")
            failed |= bool(problems)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(old_tree)],
                       cwd=ROOT, capture_output=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
