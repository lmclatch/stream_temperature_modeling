#!/usr/bin/env python3
"""
screen_sensor_exposure.py -- find days where the logger was measuring air.

A stream temperature logger stranded on a gravel bar at low flow records air,
not water, and the record it produces is physically impossible: 25 degC daily
swings against a basin mean diel range of about 2.5, maxima above 30 in
catchments that never exceed 20. Those hours train the model, inflate
exceedance counts, and are the first thing a hydrologist questions.

Four day-level tests, run on days with enough observed hours:

  too_hot      daily max above --abs-max (default 25 degC). Alaska streams
               reach that only in extremes.
  wild_swing   daily range above --dtr-max (default 10 degC). Water's thermal
               mass forbids it.
  fast_change  an hour-to-hour step above --rate-max (default 3 degC/h).
  tracks_air   the specific one: the day's water range is at least --ratio-max
               of the AIR range (default 0.8) and the two peak within
               --lag-max hours (default 2) of each other. Water damps and lags
               air; a sensor in air does neither. This is evidence of the
               mechanism rather than an arbitrary bound, so it is the test
               worth citing.

Whole days are flagged rather than individual hours: exposure is a day-scale
condition, and hour-level masking leaves ragged records that are worse to
train on than clean gaps.

Outputs
-------
  <out-dir>/exposure_by_basin.csv   one row per basin
  <out-dir>/exposure_flagged.csv    one row per flagged basin-day
  <out-dir>/exposure_screen.png     how much is flagged, and against skill
  with --apply: cleaned .nc copies with the flagged days set to NaN

Usage
-----
  python screen_sensor_exposure.py
  python screen_sensor_exposure.py --metrics results/kfold_217_tuned2/kfold_ak_no_q_fixed.csv
  python screen_sensor_exposure.py --apply --out-nc <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

G2 = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/hourly_streamtemp")
DEFAULT_DATA = G2 / "nh_data_ak_217"

BLUE = "#0072B2"
VERM = "#D55E00"
INK = "#1a1a1a"
INK_MUTED = "#6b6b6b"
GRID = "#d9d9d6"
SURFACE = "#fcfcfb"

TESTS = ["too_hot", "wild_swing", "fast_change", "tracks_air"]


def style(ax, spines=("left", "bottom")):
    ax.set_facecolor(SURFACE)
    for sd in ("top", "right", "left", "bottom"):
        ax.spines[sd].set_visible(sd in spines)
        ax.spines[sd].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=3)
    ax.set_axisbelow(True)


def retention(obs: pd.Series, flagged_days: set, args) -> dict:
    """What is left of a basin's record once the flagged days are removed.

    Masking days can take a short record below the threshold that admitted it
    in the first place, so a basin is re-judged after screening rather than
    assumed to survive it. A year counts when it holds at least --min-days
    observed days, matching the audit's own rule.
    """
    o = obs.dropna()
    before_days = pd.Index(o.index.normalize()).unique()
    after_days = pd.Index([d for d in before_days if d not in flagged_days])

    def qual_years(days):
        if len(days) == 0:
            return 0
        s = pd.Series(1, index=pd.DatetimeIndex(days))
        return int((s.groupby(s.index.year).count() >= args.min_days).sum())

    return dict(
        hours_before=int(len(o)),
        hours_after=int(o[~pd.Index(o.index.normalize()).isin(flagged_days)]
                        .shape[0]),
        days_before=len(before_days), days_after=len(after_days),
        years_before=qual_years(before_days),
        years_after=qual_years(after_days))


def circ_lag(h_w, h_a):
    """Hours between two peak hours, wrapped to [-12, 12]."""
    d = (h_w - h_a + 12) % 24 - 12
    return d


def screen_basin(obs: pd.Series, air: pd.Series | None, args) -> pd.DataFrame:
    """Day-level flags for one basin."""
    df = pd.DataFrame({"w": obs}).dropna()
    if df.empty:
        return pd.DataFrame()
    if air is not None:
        df["a"] = air.reindex(df.index)

    # hour-to-hour step, only across genuinely consecutive hours: a step
    # measured across a six-hour gap is not a rate of change
    dt = df.index.to_series().diff().dt.total_seconds() / 3600.0
    step = df.w.diff().abs().where(dt == 1.0)

    g = df.groupby(df.index.normalize())
    out = pd.DataFrame({
        "n_hours": g.w.count(),
        "w_max": g.w.max(),
        "w_min": g.w.min(),
    })
    out["w_dtr"] = out.w_max - out.w_min
    out["max_step"] = step.groupby(df.index.normalize()).max()

    if air is not None and df["a"].notna().any():
        out["a_dtr"] = g.a.max() - g.a.min()
        # hour of the daily peak, for water and for air
        hw = g.w.apply(lambda s: s.index[int(np.argmax(s.values))].hour)
        ha = g.a.apply(lambda s: s.index[int(np.argmax(s.values))].hour
                       if s.notna().any() else np.nan)
        out["peak_lag"] = circ_lag(hw.astype(float), ha.astype(float))
        out["dtr_ratio"] = out.w_dtr / out.a_dtr.replace(0, np.nan)
    else:
        out["a_dtr"] = np.nan
        out["peak_lag"] = np.nan
        out["dtr_ratio"] = np.nan

    out = out[out.n_hours >= args.min_hours].copy()
    if out.empty:
        return out

    out["too_hot"] = out.w_max > args.abs_max
    out["wild_swing"] = out.w_dtr > args.dtr_max
    out["fast_change"] = out.max_step > args.rate_max
    out["tracks_air"] = ((out.dtr_ratio >= args.ratio_max)
                         & (out.peak_lag.abs() <= args.lag_max)
                         & (out.a_dtr > args.min_air_dtr))
    out[TESTS] = out[TESTS].fillna(False)
    # Only the selected tests decide. tracks_air fires on any day a shallow
    # sun-exposed stream follows air closely, which is real physics rather
    # than a broken sensor, so it is reported but off by default.
    out["flagged"] = out[args.tests].any(axis=1)
    return out


def main():
    import xarray as xr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--target", default="stream_temperature")
    ap.add_argument("--air", default="temperature_2m")
    ap.add_argument("--metrics", default=None,
                    help="per-basin metrics csv, to test whether flagged "
                         "basins are the poorly predicted ones")
    ap.add_argument("--tests", nargs="+", default=["too_hot", "wild_swing",
                                                   "fast_change"],
                    choices=TESTS,
                    help="which tests decide a day is flagged; all four are "
                         "reported either way. tracks_air is off by default "
                         "because it fires on legitimately shallow streams")
    ap.add_argument("--min-days", type=int, default=30,
                    help="observed days a year needs to count, matching the "
                         "audit's open-water rule")
    ap.add_argument("--min-years", type=int, default=1,
                    help="qualifying years a basin needs after screening")
    ap.add_argument("--min-hours", type=int, default=20,
                    help="observed hours a day needs before it is judged")
    ap.add_argument("--abs-max", type=float, default=25.0)
    ap.add_argument("--dtr-max", type=float, default=10.0)
    ap.add_argument("--rate-max", type=float, default=3.0)
    ap.add_argument("--ratio-max", type=float, default=0.8)
    ap.add_argument("--lag-max", type=float, default=2.0)
    ap.add_argument("--min-air-dtr", type=float, default=3.0,
                    help="air range a day needs before the ratio means "
                         "anything; on a flat air day the ratio is noise")
    ap.add_argument("--apply", action="store_true",
                    help="write cleaned .nc copies with flagged days NaN")
    ap.add_argument("--out-nc", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results/exposure"))
    args = ap.parse_args()

    ts = args.data_dir / "time_series"
    files = sorted(ts.glob("*.nc"))
    if not files:
        sys.exit(f"no .nc under {ts}")
    print(f"{len(files)} basins in {ts}")

    rows, flagged_all = [], []
    for f in files:
        ds = xr.open_dataset(f)
        if args.target not in ds.data_vars:
            ds.close(); continue
        obs = ds[args.target].to_series()
        obs.index = pd.to_datetime(obs.index)
        air = None
        if args.air in ds.data_vars:
            air = ds[args.air].to_series()
            air.index = pd.to_datetime(air.index)
            if air.max() > 150:            # kelvin
                air = air - 273.15
        ds.close()

        d = screen_basin(obs, air, args)
        if d.empty:
            continue
        d.insert(0, "basin_id", f.stem)
        fl = set(d.index[d.flagged])
        r = retention(obs, fl, args)
        clean_max = float(d.loc[~d.flagged, "w_max"].max()) if (~d.flagged).any() \
            else np.nan
        rows.append(dict(
            basin_id=f.stem, n_days=len(d),
            n_flagged=int(d.flagged.sum()),
            pct_flagged=100.0 * d.flagged.mean(),
            w_max=float(d.w_max.max()),
            w_max_after=clean_max,
            max_dtr=float(d.w_dtr.max()),
            **r,
            keep=bool(r["years_after"] >= args.min_years),
            **{t: int(d[t].sum()) for t in TESTS}))
        flagged_all.append(d[d.flagged])

    if not rows:
        sys.exit("nothing could be screened")
    S = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    S.to_csv(args.out_dir / "exposure_by_basin.csv", index=False)
    F = pd.concat(flagged_all) if flagged_all else pd.DataFrame()
    if not F.empty:
        F.to_csv(args.out_dir / "exposure_flagged.csv")

    tot_days, tot_flag = int(S.n_days.sum()), int(S.n_flagged.sum())
    print(f"\n{tot_days:,} basin-days screened, {tot_flag:,} flagged "
          f"({100.0 * tot_flag / tot_days:.2f}%)")
    print(f"{int((S.n_flagged > 0).sum())} of {len(S)} basins have at least "
          f"one flagged day")
    for t in TESTS:
        print(f"  {t:12s} {int(S[t].sum()):7,d} days   "
              f"{int((S[t] > 0).sum()):3d} basins")
    print(f"\nhottest observations, and what screening leaves behind:")
    print(S.nlargest(10, "w_max")[["basin_id", "w_max", "w_max_after",
                                   "max_dtr", "pct_flagged",
                                   "years_before", "years_after", "keep"]]
          .round(2).to_string(index=False))

    # ---- can the affected basins still be used? -------------------------
    hit = S[S.n_flagged > 0]
    drop = S[~S.keep]
    print(f"\nafter screening, with >= {args.min_years} year(s) of "
          f">= {args.min_days} observed days required:")
    print(f"  {len(hit)} basins lost days; "
          f"{int((hit.years_after < hit.years_before).sum())} lost a whole "
          f"qualifying year")
    print(f"  {len(S) - len(drop)} of {len(S)} basins still qualify")
    if len(drop):
        print(f"\n  these {len(drop)} would fall below the threshold:")
        print(drop[["basin_id", "pct_flagged", "hours_before", "hours_after",
                    "years_before", "years_after"]]
              .to_string(index=False))
        print(f"\n  dropping them changes the basin count, so the folds "
              f"would need regenerating")
    keep_list = args.out_dir / "basins_after_screening.txt"
    keep_list.parent.mkdir(parents=True, exist_ok=True)
    keep_list.write_text("\n".join(sorted(S.loc[S.keep, "basin_id"])) + "\n")
    print(f"\n-> {keep_list} ({int(S.keep.sum())} basins)")

    # ---- does bad data explain the poor basins? ------------------------
    J = None
    if args.metrics:
        m = pd.read_csv(args.metrics, dtype={"basin_id": str})
        m["basin_id"] = m.basin_id.str.strip()
        J = S.merge(m[["basin_id", "NSE", "KGE"]], on="basin_id", how="inner")
        if J.empty:
            print("\nmetrics did not join -- check basin_id spellings")
            J = None
        else:
            dirty = J[J.pct_flagged > 0]
            clean = J[J.pct_flagged == 0]
            print(f"\n{len(J)} basins joined to metrics")
            print(f"  with flagged days    n={len(dirty):3d}  "
                  f"median NSE {dirty.NSE.median():.3f}")
            print(f"  with none            n={len(clean):3d}  "
                  f"median NSE {clean.NSE.median():.3f}")
            worst = J.nsmallest(10, "NSE")
            print(f"\n  the 10 worst basins by NSE, with their flag rate:")
            print(worst[["basin_id", "NSE", "pct_flagged", "w_max"]]
                  .round(2).to_string(index=False))
            print(f"\n  of the 10 worst, {int((worst.pct_flagged > 0).sum())} "
                  f"have flagged days")

    # ---- figure --------------------------------------------------------
    ncol = 2 if J is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(5.4 * ncol, 4.0), squeeze=False)
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0][0]
    ax.hist(S.w_max, bins=40, color=BLUE, alpha=0.8)
    ax.axvline(args.abs_max, color=VERM, lw=1.4, ls="--")
    ax.annotate(f" {args.abs_max:g} °C", xy=(args.abs_max, ax.get_ylim()[1]),
                va="top", fontsize=9, color=VERM)
    ax.set_xlabel("highest hourly temperature in the record (°C)",
                  fontsize=9.5, color=INK)
    ax.set_ylabel("basins", fontsize=9.5, color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    style(ax)

    if J is not None:
        ax = axes[0][1]
        ax.scatter(J.pct_flagged, J.NSE.clip(lower=-1), s=22, color=BLUE,
                   alpha=0.6, linewidths=0)
        ax.axhline(0, color=GRID, lw=0.9)
        rho = J.pct_flagged.corr(J.NSE, method="spearman")
        ax.set_xlabel("% of days flagged", fontsize=9.5, color=INK)
        ax.set_ylabel("NSE (clipped at −1)", fontsize=9.5, color=INK)
        ax.text(0.97, 0.05, f"ρ = {rho:+.2f}", transform=ax.transAxes,
                ha="right", fontsize=10, fontweight="bold", color=VERM)
        ax.grid(True, color=GRID, lw=0.5)
        style(ax)

    fig.suptitle("Sensor exposure screening", x=0.006, ha="left",
                 fontsize=12.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = args.out_dir / "exposure_screen.png"
    fig.savefig(p, dpi=220, facecolor=SURFACE)
    plt.close(fig)
    print(f"\n-> {args.out_dir}/exposure_by_basin.csv")
    print(f"-> {p}")

    # ---- optionally write cleaned series --------------------------------
    if args.apply:
        out_nc = args.out_nc or (args.data_dir.parent /
                                 (args.data_dir.name + "_screened"))
        tsd = out_nc / "time_series"
        tsd.mkdir(parents=True, exist_ok=True)
        bad = {b: set(g.index) for b, g in F.groupby("basin_id")} \
            if not F.empty else {}
        n_written = 0
        for f in files:
            ds = xr.open_dataset(f).load()
            days = bad.get(f.stem)
            if days and args.target in ds.data_vars:
                tname = next(iter(ds.coords))
                t = pd.to_datetime(ds[tname].values)
                mask = pd.Series(t.normalize()).isin(days).values
                v = ds[args.target].values.astype(float)
                v[mask] = np.nan
                ds[args.target].values = v
            ds.to_netcdf(tsd / f.name)
            ds.close()
            n_written += 1
        print(f"\n-> {n_written} cleaned series in {tsd}")
        print(f"   copy attributes/ across, then point a config at {out_nc}")


if __name__ == "__main__":
    main()
