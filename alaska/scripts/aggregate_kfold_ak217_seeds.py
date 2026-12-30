"""
Aggregate the Alaska spatial 5-fold CV results.

Adapted from the CONUS aggregate_kfold.py. Same structure -- per-fold load,
disjointness assertion, blowup flagging, fixed-epoch and best-epoch policies --
with the AK layout, basin universe, and exclusions.

Every basin here is predicted by a model that never saw it, so the combined
per-basin table is a genuine ungauged-basin result across all 39 basins.

Usage:
    python aggregate_kfold_ak.py \
        --runs-root /uufs/.../civil-group1/McLatchy/results \
        --out-dir   /uufs/.../civil-group1/McLatchy/results/kfold_ak_summary
"""

from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RUN_DIR_GLOB = "kfold_ak217_{variant}/fold{fold}/ak217_*"
VARIANTS = ["no_q_screened", "no_q_seed1", "no_q_seed2", "no_q_seed3"]
N_FOLDS = 5
EXPECTED_UNIVERSE = 217

# 15236900 blew up in the temporal test (RMSE 4461 C, NSE ~0, KGE -0.75) and was
# the second-worst basin in validation. Kept in the tables but reported
# separately -- it is a real behaviour worth explaining, not a nuisance to hide.
WATCH_BASINS = {"15236900"}
BLOWUP_NSE_THRESHOLD = -10.0
BLOWUP_RMSE_THRESHOLD = 20.0     # degrees C; anything above this is unphysical


@dataclass
class FoldResult:
    variant: str
    fold: int
    epoch: int
    run_dir: Path
    metrics_df: pd.DataFrame


def find_best_epoch(run_dir: Path) -> int:
    val_dir = run_dir / "validation"
    if not val_dir.exists():
        raise FileNotFoundError(f"no validation dir at {val_dir}")
    best_epoch, best_nse = None, -np.inf
    for epoch_dir in sorted(val_dir.glob("model_epoch*")):
        p = epoch_dir / "validation_results.p"
        if not p.exists():
            continue
        try:
            res = pickle.load(open(p, "rb"))
        except (pickle.UnpicklingError, EOFError) as e:
            print(f"  WARNING: {p}: {e}", file=sys.stderr)
            continue
        nses = []
        for _, bd in res.items():
            for fd in bd.values():
                if isinstance(fd, dict) and "NSE" in fd:
                    v = fd["NSE"]
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        nses.append(v)
        if not nses:
            continue
        med = float(np.median(nses))
        if med > best_nse:
            best_nse, best_epoch = med, int(epoch_dir.name.replace("model_epoch", ""))
    if best_epoch is None:
        raise RuntimeError(f"no usable validation results in {run_dir}")
    return best_epoch


def ensure_test_results(run_dir: Path, epoch: int) -> Path:
    p = run_dir / "test" / f"model_epoch{epoch:03d}" / "test_results.p"
    if p.exists():
        return p
    print(f"  evaluating {run_dir.name} @ epoch {epoch}...")
    cmd = ["nh-run", "evaluate", "--run-dir", str(run_dir),
           "--epoch", str(epoch), "--gpu", "-1"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"  evaluate failed:\n{e.stdout}\n{e.stderr}", file=sys.stderr)
        raise
    if not p.exists():
        raise FileNotFoundError(f"evaluate ran but {p} missing")
    return p


def results_to_dataframe(p: Path) -> pd.DataFrame:
    res = pickle.load(open(p, "rb"))
    rows = []
    for basin, bd in res.items():
        for freq, fd in bd.items():
            if not isinstance(fd, dict):
                continue
            row = {"basin_id": str(basin).zfill(8), "frequency": freq}
            for k, v in fd.items():
                if isinstance(v, (int, float)):
                    row[k] = v
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"no metrics in {p}")
    if "1H" in df.frequency.values:
        df = df[df.frequency == "1H"].copy()
    return df.set_index("basin_id").drop(columns="frequency")


def resolve_run_dir(variant, fold, runs_root: Path) -> Path:
    pat = RUN_DIR_GLOB.format(variant=variant, fold=fold)
    m = sorted(runs_root.glob(pat))
    if not m:
        raise FileNotFoundError(f"no run dir for '{pat}' under {runs_root}")
    if len(m) > 1:
        raise RuntimeError(f"multiple run dirs for '{pat}': {[x.name for x in m]}")
    return m[0]


def load_fold(variant, fold, runs_root, policy, fixed_epoch) -> FoldResult:
    rd = resolve_run_dir(variant, fold, runs_root)
    epoch = fixed_epoch if policy == "fixed" else find_best_epoch(rd)
    df = results_to_dataframe(ensure_test_results(rd, epoch))
    return FoldResult(variant, fold, epoch, rd, df)


def combine_folds(fold_results, variant) -> pd.DataFrame:
    parts = []
    for fr in fold_results:
        df = fr.metrics_df.copy()
        df["fold"], df["epoch"], df["variant"] = fr.fold, fr.epoch, fr.variant
        parts.append(df)
    combined = pd.concat(parts, axis=0)

    dup = combined.index.value_counts()
    dup = dup[dup > 1]
    if len(dup):
        raise AssertionError(f"[{variant}] basins in multiple folds: {dup.to_dict()}")

    print(f"  [{variant}] {len(combined)} basins covered "
          f"(expected {EXPECTED_UNIVERSE})")
    if len(combined) != EXPECTED_UNIVERSE:
        print(f"  [{variant}] WARNING: coverage != {EXPECTED_UNIVERSE}. "
              f"Some basins likely had no valid test observations.", file=sys.stderr)
    return combined


def flag_blowups(combined, variant):
    if "NSE" not in combined.columns:
        return combined
    bad = combined[(combined.NSE < BLOWUP_NSE_THRESHOLD) |
                   (combined.get("RMSE", 0) > BLOWUP_RMSE_THRESHOLD)]
    known = bad[bad.index.isin(WATCH_BASINS)]
    new = bad[~bad.index.isin(WATCH_BASINS)]
    if len(known):
        print(f"  [{variant}] known problem basin(s) again: {list(known.index)}")
        print(known[["NSE", "KGE", "RMSE", "fold"]].round(3).to_string())
    if len(new):
        print(f"  [{variant}] *** NEW BLOWUPS ***", file=sys.stderr)
        print(new[["NSE", "KGE", "RMSE", "fold"]].round(3).to_string(), file=sys.stderr)
    return combined


def headline(combined):
    out = {"n_basins": int(len(combined))}
    clean = combined[(combined.NSE > BLOWUP_NSE_THRESHOLD) &
                     (combined.get("RMSE", 0) < BLOWUP_RMSE_THRESHOLD)]
    out["n_clean"] = int(len(clean))
    for m in ("NSE", "KGE", "RMSE"):
        if m in combined.columns:
            v = clean[m].dropna()
            v = v[np.isfinite(v)]
            out[f"median_{m}"] = float(v.median()) if len(v) else np.nan
            out[f"mean_{m}"] = float(v.mean()) if len(v) else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fixed-epoch", type=int, default=30)
    ap.add_argument("--skip-best-epoch", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary, tables = [], {}
    policies = ["fixed"] + ([] if args.skip_best_epoch else ["best"])

    for policy in policies:
        print(f"\n=== epoch policy: {policy} "
              f"({'epoch ' + str(args.fixed_epoch) if policy == 'fixed' else 'best val NSE per fold'}) ===")
        for variant in VARIANTS:
            print(f"\n[{variant}]")
            frs = []
            for fold in range(1, N_FOLDS + 1):
                fr = load_fold(variant, fold, args.runs_root, policy, args.fixed_epoch)
                frs.append(fr)
                print(f"  fold {fold}: epoch {fr.epoch}, {len(fr.metrics_df)} basins")
            c = flag_blowups(combine_folds(frs, variant), variant)
            c.to_csv(args.out_dir / f"kfold_ak_{variant}_{policy}.csv")
            tables[(policy, variant)] = c
            row = headline(c)
            row.update(variant=variant, epoch_policy=policy,
                       epochs_used=",".join(str(f.epoch) for f in frs))
            summary.append(row)

    s = pd.DataFrame(summary)
    s.to_csv(args.out_dir / "kfold_ak_summary.csv", index=False)

    print("\n" + "=" * 74)
    print("ALASKA SPATIAL CV -- every basin predicted by a model that never saw it")
    print("=" * 74)
    print(s[["epoch_policy", "variant", "n_basins", "n_clean",
             "median_NSE", "median_KGE", "median_RMSE"]].round(3).to_string(index=False))

    # paired per-basin comparison at the fixed epoch
    key_n, key_w = ("fixed", "no_q"), ("fixed", "with_q")
    if key_n in tables and key_w in tables:
        n, w = tables[key_n], tables[key_w]
        both = n.index.intersection(w.index)
        cmp = pd.DataFrame({
            "NSE_withq": w.loc[both, "NSE"],
            "NSE_noq": n.loc[both, "NSE"],
            "RMSE_withq": w.loc[both, "RMSE"],
            "RMSE_noq": n.loc[both, "RMSE"],
        })
        cmp["d_NSE"] = cmp.NSE_noq - cmp.NSE_withq
        cmp.to_csv(args.out_dir / "kfold_ak_paired.csv")
        clean = cmp[(cmp.NSE_withq > BLOWUP_NSE_THRESHOLD) &
                    (cmp.NSE_noq > BLOWUP_NSE_THRESHOLD)]
        print(f"\npaired over {len(clean)} basins:")
        print(f"  median NSE   with Q {clean.NSE_withq.median():.3f}"
              f"   no Q {clean.NSE_noq.median():.3f}"
              f"   delta {clean.d_NSE.median():+.3f}")
        print(f"  median RMSE  with Q {clean.RMSE_withq.median():.3f}"
              f"   no Q {clean.RMSE_noq.median():.3f}")
        print(f"  basins where dropping Q HELPS: {(clean.d_NSE > 0).sum()} / {len(clean)}")

    print("\nReference (temporal split, seen basins) -- fill from the\n  ak217_temporal_no_q run; the numbers below are from the OLD 39-basin set:")
    print("  with-Q: NSE 0.889, KGE 0.897, RMSE 0.87 C")
    print("  no-Q:   NSE 0.867, KGE 0.897, RMSE 0.97 C")
    print(f"\nwrote {args.out_dir}")


if __name__ == "__main__":
    main()