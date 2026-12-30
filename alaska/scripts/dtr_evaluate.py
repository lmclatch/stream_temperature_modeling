#!/usr/bin/env python3
"""
evaluate_dtr.py -- does the model reproduce the diel temperature range?

This is the question an hourly model exists to answer. Skill at the daily mean
says little about whether the diel cycle is captured, and a model that damps
the daily swing can still post a good NSE. So the comparison here is on the
daily range itself: for every day, the observed max minus min against the
simulated max minus min.

Two choices make the comparison fair rather than flattering:

Simulated and observed ranges are computed over the SAME hours. Observations
have gaps, and taking the simulated range over all 24 hours while the observed
range comes from whichever hours happened to be recorded would inflate the
simulated swing for free.

Days are kept only when enough hours were observed (--min-hours, default 20),
because a day with six observations cannot show its true range, and including
such days makes the model look like it over-predicts.

Reads the test_results.p that `nh-run evaluate` already wrote, so it needs no
GPU and reruns nothing.

Outputs
-------
  <out-dir>/dtr_by_basin.csv    one row per basin
  <out-dir>/dtr_evaluation.png  observed vs simulated, and the bias spread

Usage
-----
  python evaluate_dtr.py --run-glob "kfold_ak217_no_q/fold*/ak217_kfold_*"
  python evaluate_dtr.py --run-glob "kfold_ak217_no_q_tuned/fold*/ak217_tuned_*"
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path("/uufs/chpc.utah.edu/common/home/u1566670")
RESULTS = HOME / "civil-group1/McLatchy/results"

BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
INK = "#1a1a1a"
INK_MUTED = "#6b6b6b"
GRID = "#d9d9d6"
SURFACE = "#fcfcfb"


def style(ax, spines=("left", "bottom")):
    ax.set_facecolor(SURFACE)
    for sd in ("top", "right", "left", "bottom"):
        ax.spines[sd].set_visible(sd in spines)
        ax.spines[sd].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=3)
    ax.set_axisbelow(True)


def fold_of(run_dir: Path) -> int | None:
    """Fold number from a run directory path such as .../fold3/ak217_..."""
    for part in (run_dir.parent.name, run_dir.name):
        digits = "".join(c for c in part.split("fold")[-1] if c.isdigit())
        if "fold" in part and digits:
            return int(digits)
    return None


def epochs_from_metrics(path: Path) -> dict[int, int]:
    """fold -> epoch, as recorded by the aggregation.

    The reported skill came from a particular checkpoint per fold -- the
    best-epoch policy picked 7, 16, 6, 5, 4 rather than the final epoch. The
    diel analysis has to read those same checkpoints, or it describes a
    different model than the metrics table does.
    """
    m = pd.read_csv(path)
    if not {"fold", "epoch"} <= set(m.columns):
        raise ValueError(f"{path} lacks fold/epoch columns")
    out = (m.groupby("fold")["epoch"]
             .agg(lambda s: int(s.mode().iloc[0])).to_dict())
    return {int(k): int(v) for k, v in out.items()}


def find_results(run_dir: Path, epoch: int | None):
    """The test_results.p for a run, preferring an explicit epoch."""
    cands = sorted(run_dir.glob("test/model_epoch*/test_results.p"))
    if not cands:
        return None
    if epoch is not None:
        want = f"model_epoch{epoch:03d}"
        for c in cands:
            if want in str(c):
                return c
        return None
    if len(cands) > 1:
        print(f"    {len(cands)} epochs available "
              f"({', '.join(c.parent.name.replace('model_epoch', '') for c in cands)})"
              f"; using the highest -- pass --from-metrics to match "
              f"the reported run")
    return cands[-1]


def series_from(ds, target: str):
    """(obs, sim) hourly series from one basin's evaluation xarray."""
    names = list(ds.data_vars)
    obs_v = next((v for v in names if v.endswith("_obs")), None)
    sim_v = next((v for v in names if v.endswith("_sim")), None)
    if obs_v is None or sim_v is None:
        return None, None
    o, s = ds[obs_v], ds[sim_v]
    if "time_step" in o.dims:
        o = o.isel(time_step=-1)
        s = s.isel(time_step=-1)
    obs = o.to_series()
    sim = s.to_series()
    obs.index = pd.to_datetime(obs.index)
    sim.index = pd.to_datetime(sim.index)
    return obs, sim


def basin_dtr(obs: pd.Series, sim: pd.Series, min_hours: int):
    """Per-day observed and simulated range, over identical hours."""
    df = pd.DataFrame({"obs": obs, "sim": sim}).dropna()
    if df.empty:
        return None
    g = df.resample("D")
    n = g["obs"].count()
    rng_o = g["obs"].max() - g["obs"].min()
    rng_s = g["sim"].max() - g["sim"].min()
    keep = n >= min_hours
    if keep.sum() < 10:
        return None
    return pd.DataFrame({"dtr_obs": rng_o[keep], "dtr_sim": rng_s[keep]})


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, default=RESULTS)
    ap.add_argument("--run-glob",
                    default="kfold_ak217_no_q/fold*/ak217_kfold_*",
                    help="run directories, relative to --runs-root")
    ap.add_argument("--epoch", type=int, default=None,
                    help="one epoch for every fold")
    ap.add_argument("--from-metrics", default=None,
                    help="take each fold's epoch from this aggregation csv, "
                         "so the diel analysis reads the same checkpoints the "
                         "reported skill came from")
    ap.add_argument("--target", default="stream_temperature")
    ap.add_argument("--min-hours", type=int, default=20,
                    help="hours a day must have observed to count")
    ap.add_argument("--months", nargs="+", type=int, default=None,
                    help="restrict to these months, e.g. 6 7 8")
    ap.add_argument("--out-dir", type=Path, default=Path("results/dtr"))
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    runs = sorted(p for p in args.runs_root.glob(args.run_glob) if p.is_dir())
    if not runs:
        sys.exit(f"no run dirs matching {args.run_glob} under {args.runs_root}")
    print(f"{len(runs)} run directories")

    fold_epoch: dict[int, int] = {}
    if args.from_metrics:
        fold_epoch = epochs_from_metrics(Path(args.from_metrics))
        print(f"epochs from {Path(args.from_metrics).name}: "
              f"{ {k: fold_epoch[k] for k in sorted(fold_epoch)} }")

    rows = []
    for rd in runs:
        ep = args.epoch
        if ep is None and fold_epoch:
            f = fold_of(rd)
            ep = fold_epoch.get(f)
            if ep is None:
                print(f"  {rd.name}: no epoch recorded for fold {f}")
        p = find_results(rd, ep)
        if p is None:
            print(f"  {rd.name}: no test_results.p "
                  f"(has the evaluation run?)")
            continue
        with p.open("rb") as fh:
            res = pickle.load(fh)
        print(f"  {rd.name}: {len(res)} basins from "
              f"{p.parent.name}")
        for basin, freqs in res.items():
            for freq, payload in freqs.items():
                ds = payload.get("xr") if isinstance(payload, dict) else None
                if ds is None:
                    continue
                obs, sim = series_from(ds, args.target)
                if obs is None:
                    continue
                if args.months:
                    m = obs.index.month.isin(args.months)
                    obs, sim = obs[m], sim[m]
                d = basin_dtr(obs, sim, args.min_hours)
                if d is None or d.empty:
                    continue
                diff = d.dtr_sim - d.dtr_obs
                rows.append(dict(
                    basin_id=str(basin), fold=rd.parent.name, n_days=len(d),
                    dtr_obs=float(d.dtr_obs.mean()),
                    dtr_sim=float(d.dtr_sim.mean()),
                    bias=float(diff.mean()),
                    rmse=float(np.sqrt((diff ** 2).mean())),
                    r=float(d.dtr_obs.corr(d.dtr_sim)),
                    ratio=float(d.dtr_sim.mean() / d.dtr_obs.mean())
                    if d.dtr_obs.mean() > 0 else np.nan))

    if not rows:
        sys.exit("no basin produced a usable diel range")
    t = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv = args.out_dir / "dtr_by_basin.csv"
    t.to_csv(csv, index=False)

    print(f"\n{len(t)} basins, {int(t.n_days.sum()):,} basin-days")
    print(f"  observed  mean DTR  {t.dtr_obs.mean():.2f} °C")
    print(f"  simulated mean DTR  {t.dtr_sim.mean():.2f} °C")
    print(f"  bias         median {t.bias.median():+.2f} °C   "
          f"mean {t.bias.mean():+.2f}")
    print(f"  amplitude ratio med  {t.ratio.median():.2f}  "
          f"(1 = diel range reproduced)")
    print(f"  daily-DTR r  median  {t.r.median():.2f}")
    print(f"-> {csv}")

    # ---- figure -------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0]
    hi = float(max(t.dtr_obs.max(), t.dtr_sim.max())) * 1.08
    ax.plot([0, hi], [0, hi], color=INK_MUTED, lw=1.0, ls="--", zorder=2)
    ax.annotate("1:1", xy=(hi * 0.93, hi * 0.93), fontsize=9,
                color=INK_MUTED)
    ax.scatter(t.dtr_obs, t.dtr_sim, s=20, color=BLUE, alpha=0.6,
               linewidths=0, zorder=3)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel("observed mean diel range (°C)", fontsize=10, color=INK)
    ax.set_ylabel("simulated mean diel range (°C)", fontsize=10, color=INK)
    ax.grid(True, color=GRID, lw=0.5)
    style(ax)
    ax.text(0.03, 0.97, "below the line = damped diel cycle",
            transform=ax.transAxes, va="top", fontsize=8.5, color=INK_MUTED)

    ax = axes[1]
    x = np.sort(t.bias.values)
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", color=VERM, lw=2.0, zorder=3)
    ax.axvline(0, color=INK_MUTED, lw=0.9, ls=":", zorder=2)
    med = float(t.bias.median())
    ax.plot([med], [0.5], marker="o", ms=5, color=VERM, zorder=4)
    ax.annotate(f"median {med:+.2f} °C", xy=(med, 0.5), xytext=(8, -4),
                textcoords="offset points", fontsize=9, color=VERM)
    ax.set_xlabel("diel range bias, simulated − observed (°C)",
                  fontsize=10, color=INK)
    ax.set_ylabel("fraction of basins", fontsize=10, color=INK)
    ax.set_ylim(0, 1)
    ax.grid(True, color=GRID, lw=0.5)
    style(ax)
    ax.text(0.03, 0.97, "left of 0 = under-predicts the swing",
            transform=ax.transAxes, va="top", fontsize=8.5, color=INK_MUTED)

    lab = args.label or ("summer only" if args.months else "all days")
    fig.suptitle(f"Diel temperature range, {len(t)} held-out basins ({lab})",
                 x=0.006, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        p = args.out_dir / f"dtr_evaluation.{ext}"
        fig.savefig(p, dpi=220, facecolor=SURFACE)
        print(f"-> {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
