#!/usr/bin/env python
"""Seed spread for the 217-basin hourly stream temperature LSTM.

Four runs of the SAME configuration (trial 25: 4 epochs, seq_length 504,
hidden 96, batch 256, screened data) differing only in random seed. Anything
that varies between them is training stochasticity and nothing else, so the
spread here is the smallest difference that may be called a difference.

Three questions, in order of how much they matter:

  1. How wide is the noise floor, and does it swallow the hyperparameter
     differences we have been reading into the four-way table?
  2. Are the negative-NSE basins the SAME catchments in every run? If yes,
     poor skill is a property of the catchment and supports the controls-on-
     skill claim. If no, "which basins are hard" is not a stable finding.
  3. Which individual basins are seed-sensitive, i.e. where a single run
     tells you least about the model?

Usage
-----
python compare_seeds.py --csv-dir results/kfold_217_seeds
python compare_seeds.py --csv-dir results/kfold_217_seeds --plot
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The four-way configuration comparison, for context only. These are NOT
# seeds of one config -- hidden_size, seq_length and batch_size differ, which
# changes how many random numbers initialisation consumes, so the shared seed
# integer never put them on common ground. That is the whole reason the seed
# spread below is needed to interpret them.
CONFIG_TABLE = pd.DataFrame(
    [
        ("pre-tuning 30ep seq168", 0.651, 0.733, 2.120, 36),
        ("trial 18   4ep seq336", 0.628, 0.738, 2.023, 28),
        ("trial 25   4ep seq504", 0.641, 0.748, 2.033, 35),
        ("trial 25   screened  ", 0.632, 0.709, 2.106, 40),
    ],
    columns=["config", "NSE", "KGE", "RMSE", "n_neg"],
)

METRICS = ["NSE", "KGE", "RMSE"]
BASIN_CANDIDATES = ["basin", "basin_id", "station", "gauge_id", "index"]


def find_basin_col(df: pd.DataFrame) -> str:
    """Locate the basin identifier, wherever the aggregation put it.

    The aggregation writes with to_csv() on a frame whose index may or may not
    be the basin, so on re-read the identifier is sometimes a named column,
    sometimes 'Unnamed: 0'. Guessing wrong silently produces a merge on the
    wrong key and a table of NaN, which is why this raises instead.
    """
    for c in BASIN_CANDIDATES:
        if c in df.columns:
            return c
    if df.columns[0].startswith("Unnamed"):
        return df.columns[0]
    raise SystemExit(
        f"cannot find a basin column in {list(df.columns)}; "
        f"pass --basin-col explicitly"
    )


def find_metric_cols(df: pd.DataFrame) -> dict[str, str]:
    """Map NSE/KGE/RMSE onto the actual column spellings.

    NeuralHydrology writes frequency-suffixed names such as 'NSE_1H' when a
    run uses use_frequencies, and bare 'NSE' when it does not. Both appear in
    this project depending on which script wrote the file.
    """
    out = {}
    lower = {c.lower(): c for c in df.columns}
    for m in METRICS:
        if m.lower() in lower:
            out[m] = lower[m.lower()]
            continue
        hits = [c for c in df.columns if c.lower().startswith(m.lower())]
        # exclude anything that looks like a per-fold or per-epoch duplicate
        hits = [h for h in hits if "fold" not in h.lower()]
        if hits:
            out[m] = sorted(hits, key=len)[0]
    missing = [m for m in METRICS if m not in out]
    if missing:
        print(f"  note: no column found for {missing}", file=sys.stderr)
    return out


def load(csv_dir: Path, policy: str, basin_col: str | None):
    """Read one per-basin CSV per variant into {variant: DataFrame}."""
    pats = [f"kfold_ak_*_{policy}.csv", f"kfold_ak_*{policy}*.csv", "*.csv"]
    files: list[Path] = []
    for pat in pats:
        files = sorted(csv_dir.glob(pat))
        if files:
            break
    if not files:
        raise SystemExit(f"no CSVs under {csv_dir}")

    frames = {}
    for f in files:
        # variant name sits between the fixed prefix and the policy suffix
        stem = f.stem
        for strip in ("kfold_ak_", f"_{policy}"):
            stem = stem.replace(strip, "")
        df = pd.read_csv(f)
        bc = basin_col or find_basin_col(df)
        df = df.rename(columns={bc: "basin"})
        df["basin"] = df["basin"].astype(str)
        frames[stem] = df
        print(f"  loaded {f.name:48s} {len(df):4d} basins  variant={stem}")
    return frames


def pooled_summary(frames, mcols) -> pd.DataFrame:
    rows = []
    for v, df in frames.items():
        r = {"variant": v, "n": len(df)}
        for m, c in mcols.items():
            s = pd.to_numeric(df[c], errors="coerce")
            r[f"median_{m}"] = s.median()
            r[f"mean_{m}"] = s.mean()
        if "NSE" in mcols:
            r["n_neg_NSE"] = int((pd.to_numeric(df[mcols["NSE"]],
                                                errors="coerce") < 0).sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("variant")


def spread_block(summary: pd.DataFrame, mcols) -> pd.DataFrame:
    """Range across seeds, beside the range across configurations."""
    rows = []
    for m in mcols:
        col = f"median_{m}"
        if col not in summary:
            continue
        seed_lo, seed_hi = summary[col].min(), summary[col].max()
        cfg_lo, cfg_hi = CONFIG_TABLE[m].min(), CONFIG_TABLE[m].max()
        rows.append({
            "metric": m,
            "seed_min": seed_lo,
            "seed_max": seed_hi,
            "seed_range": seed_hi - seed_lo,
            "config_range": cfg_hi - cfg_lo,
            "ratio": (cfg_hi - cfg_lo) / (seed_hi - seed_lo)
                     if seed_hi > seed_lo else np.nan,
        })
    if "n_neg_NSE" in summary:
        lo, hi = summary["n_neg_NSE"].min(), summary["n_neg_NSE"].max()
        c_lo, c_hi = CONFIG_TABLE["n_neg"].min(), CONFIG_TABLE["n_neg"].max()
        rows.append({"metric": "n_neg_NSE", "seed_min": lo, "seed_max": hi,
                     "seed_range": hi - lo, "config_range": c_hi - c_lo,
                     "ratio": (c_hi - c_lo) / (hi - lo) if hi > lo else np.nan})
    return pd.DataFrame(rows).set_index("metric")


def basin_matrix(frames, mcols, metric="NSE") -> pd.DataFrame:
    """One column per variant, one row per basin, for a single metric."""
    if metric not in mcols:
        raise SystemExit(f"{metric} not available")
    wide = None
    for v, df in frames.items():
        s = df.set_index("basin")[mcols[metric]]
        s = pd.to_numeric(s, errors="coerce").rename(v)
        wide = s.to_frame() if wide is None else wide.join(s, how="outer")
    return wide


def failure_identity(wide: pd.DataFrame) -> None:
    """Is the same set of basins failing in every run?"""
    neg = wide < 0
    n_runs = neg.shape[1]
    times_neg = neg.sum(axis=1)

    print(f"\n  basins with NSE < 0 in ...")
    for k in range(n_runs, 0, -1):
        ids = times_neg[times_neg == k].index.tolist()
        print(f"    exactly {k}/{n_runs} runs: {len(ids):3d}")
    ever = int((times_neg > 0).sum())
    always = int((times_neg == n_runs).sum())
    print(f"    ever negative:    {ever}")
    print(f"    always negative:  {always}")
    if ever:
        print(f"    always/ever:      {always / ever:.2f}"
              "   (near 1.0 = failure is a property of the basin;"
              " near 0 = training artifact)")

    print("\n  pairwise Jaccard of the negative-NSE sets:")
    for a, b in itertools.combinations(wide.columns, 2):
        sa, sb = set(wide.index[neg[a]]), set(wide.index[neg[b]])
        u = len(sa | sb)
        print(f"    {a:16s} vs {b:16s}  {len(sa & sb):3d}/{u:3d}"
              f"  = {len(sa & sb) / u:.2f}" if u else f"    {a} vs {b}: empty")


def sensitivity(wide: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """Which basins move most between seeds."""
    out = pd.DataFrame({
        "mean_NSE": wide.mean(axis=1),
        "std_NSE": wide.std(axis=1),
        "min_NSE": wide.min(axis=1),
        "max_NSE": wide.max(axis=1),
    })
    out["range_NSE"] = out["max_NSE"] - out["min_NSE"]
    return out.sort_values("range_NSE", ascending=False).head(n)


def make_plot(wide: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, VERM = "#0072B2", "#D55E00"
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # one ECDF per seed: if the curves lie on top of each other, the
    # configuration differences in the four-way table are noise
    for v in wide.columns:
        s = wide[v].dropna().sort_values()
        ax[0].plot(s.values, np.arange(1, len(s) + 1) / len(s),
                   lw=1.4, label=v)
    ax[0].set_xlim(-1, 1)
    ax[0].set_xlabel("NSE")
    ax[0].set_ylabel("cumulative fraction of basins")
    ax[0].axvline(0, color="0.6", lw=0.8, ls="--")
    ax[0].legend(frameon=False, fontsize=8)

    # per-basin seed range, worst first
    rng = (wide.max(axis=1) - wide.min(axis=1)).sort_values(ascending=False)
    ax[1].plot(np.arange(len(rng)), rng.values, lw=1.2, color=VERM)
    ax[1].set_xlabel("basin, ranked by seed sensitivity")
    ax[1].set_ylabel("NSE range across seeds")
    ax[1].axhline(rng.median(), color=BLUE, lw=1.0, ls="--",
                  label=f"median {rng.median():.3f}")
    ax[1].legend(frameon=False, fontsize=8)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"\n  wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument("--policy", default="fixed")
    ap.add_argument("--basin-col", default=None)
    ap.add_argument("--metric", default="NSE")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out-fig", type=Path, default=Path("figures/seed_spread.png"))
    args = ap.parse_args()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 40)

    print("loading")
    frames = load(args.csv_dir, args.policy, args.basin_col)
    mcols = find_metric_cols(next(iter(frames.values())))
    print(f"  metric columns: {mcols}")

    print("\n" + "=" * 74)
    print("POOLED SKILL, one row per seed (same config, same data)")
    print("=" * 74)
    summary = pooled_summary(frames, mcols)
    print(summary.round(4).to_string())

    print("\n" + "=" * 74)
    print("NOISE FLOOR: seed range vs configuration range")
    print("=" * 74)
    sp = spread_block(summary, mcols)
    print(sp.round(4).to_string())
    print("\n  ratio < 1  -> the configuration differences are SMALLER than")
    print("                seed noise, so the four-way table is one result")
    print("  ratio > 2  -> the configuration differences are real")

    print("\n" + "=" * 74)
    print("DOES THE SAME SET OF BASINS FAIL EVERY TIME?")
    print("=" * 74)
    wide = basin_matrix(frames, mcols, args.metric)
    failure_identity(wide)

    print("\n" + "=" * 74)
    print(f"MOST SEED-SENSITIVE BASINS ({args.metric})")
    print("=" * 74)
    print(sensitivity(wide).round(3).to_string())

    wide.to_csv(args.csv_dir / f"seed_matrix_{args.metric}.csv")
    print(f"\n  wrote {args.csv_dir / f'seed_matrix_{args.metric}.csv'}")

    if args.plot:
        args.out_fig.parent.mkdir(parents=True, exist_ok=True)
        make_plot(wide, summary, args.out_fig)


if __name__ == "__main__":
    main()
