"""
Thermograph comparison figure for the talk: predicted vs observed hourly stream
temperature for a REPRESENTATIVE (median-NSE) basin in each region.

Two stacked panels (CONUS top, AK bottom), each:
  - a zoomed window of the open-water season (so diurnal structure is visible —
    a full multi-year trace smears the hourly cycles into a blur)
  - observed (black) vs predicted (colored) hourly stream temperature
  - annotated with that basin's NSE and RMSE

Picks the basin whose NSE is the MEDIAN of each run (representative, not
cherry-picked). Reads NH's validation_results.p + validation_metrics.csv.

Usage:
    python plot_thermograph_comparison.py \
        --conus-run <conus_noQ_run_dir> \
        --ak-run    <ak_noQ_run_dir> \
        --epoch 30 \
        --weeks 3 \
        [--out figures/thermograph_comparison.png]
"""

import argparse
import glob
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_run(run_dir: Path, epoch: int, period: str = "validation"):
    """Return (metrics_df, results_dict) for a run at a given epoch."""
    mcsv = run_dir / period / f"model_epoch{epoch:03d}" / f"{period}_metrics.csv"
    rpkl = run_dir / period / f"model_epoch{epoch:03d}" / f"{period}_results.p"
    df = pd.read_csv(mcsv)
    df["basin"] = df["basin"].astype(str).str.zfill(8)
    with open(rpkl, "rb") as f:
        results = pickle.load(f)
    return df, results


def median_basin(df: pd.DataFrame) -> str:
    """Basin whose NSE is closest to the median NSE (the representative basin)."""
    clean = df.dropna(subset=["NSE"]).copy()
    med = clean["NSE"].median()
    row = clean.iloc[(clean["NSE"] - med).abs().argmin()]
    return row["basin"], row["NSE"], row.get("RMSE", np.nan)


def get_obs_sim(results: dict, basin: str):
    """Pull observed/simulated 1D arrays + time index for a basin from results.p."""
    key = basin if basin in results else (int(basin) if basin.isdigit() and int(basin) in results else None)
    if key is None:
        return None, None, None
    freq = list(results[key].keys())[0]
    ds = results[key][freq]["xr"]
    obs_var = [v for v in ds.data_vars if "obs" in v][0]
    sim_var = obs_var.replace("_obs", "_sim")
    obs = ds[obs_var].values.squeeze()
    sim = ds[sim_var].values.squeeze()
    tcoord = "date" if "date" in ds.coords else list(ds.coords)[0]
    time = pd.DatetimeIndex(ds[tcoord].values)
    return time, obs, sim


def pick_window(time, obs, weeks: int, start_date: str | None = None):
    """Find a window to display. If start_date given, use it; else pick the
    densest contiguous window (most finite obs)."""
    s = pd.Series(obs, index=time)
    hours = weeks * 7 * 24
    if start_date is not None:
        start_ts = pd.Timestamp(start_date)
        # nearest index at/after start_date
        pos = int(np.searchsorted(time.values, np.datetime64(start_ts)))
        pos = max(0, min(pos, len(s) - hours))
        return pos, pos + hours
    if len(s) <= hours:
        return 0, len(s)
    finite = np.isfinite(s.values).astype(int)
    csum = np.concatenate([[0], np.cumsum(finite)])
    counts = csum[hours:] - csum[:-hours]
    start = int(np.argmax(counts))
    return start, start + hours


def basin_name(run_dir: Path, basin: str) -> str:
    """Look up a human-readable station name from the run's attributes CSV.
    Falls back to the bare site number if not found."""
    # NH copies attributes into the data dir; also check common columns
    for cand in glob.glob(str(run_dir / "**" / "attributes*.csv"), recursive=True) + \
                glob.glob(str(run_dir.parent / "**" / "attributes*.csv"), recursive=True):
        try:
            a = pd.read_csv(cand, dtype=str)
            idcol = next((c for c in ("basin", "gauge_id", "site_no") if c in a.columns), a.columns[0])
            a[idcol] = a[idcol].str.replace(r"^[a-zA-Z]+_", "", regex=True).str.zfill(8)
            namecol = next((c for c in ("StationNm", "station_nm", "name", "gauge_name", "basin_name") if c in a.columns), None)
            if namecol:
                hit = a.loc[a[idcol] == basin, namecol]
                if len(hit):
                    return str(hit.iloc[0])
        except Exception:
            continue
    return basin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conus-run", type=Path, required=True)
    p.add_argument("--ak-run", type=Path, required=True)
    p.add_argument("--epoch", type=int, default=30)
    p.add_argument("--period", default="validation")
    p.add_argument("--weeks", type=int, default=3, help="window length to display")
    p.add_argument("--conus-start", default=None,
                   help="display window start for CONUS (e.g. 2024-07-15); default densest")
    p.add_argument("--ak-start", default=None,
                   help="display window start for AK (e.g. 2022-07-15); default densest")
    p.add_argument("--conus-name", default=None,
                   help="override station name shown for CONUS panel")
    p.add_argument("--ak-name", default=None,
                   help="override station name shown for AK panel")
    p.add_argument("--out", type=Path, default=Path("thermograph_comparison.png"))
    args = p.parse_args()

    panels = [
        ("CONUS", args.conus_run, "#2E5090", args.conus_start, args.conus_name),
        ("Alaska", args.ak_run, "#B5651D", args.ak_start, args.ak_name),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    for ax, (region, run_dir, color, start_date, name_override) in zip(axes, panels):
        df, results = load_run(run_dir, args.epoch, args.period)
        basin, nse, rmse = median_basin(df)
        name = name_override or basin_name(run_dir, basin)
        time, obs, sim = get_obs_sim(results, basin)
        if time is None:
            ax.text(0.5, 0.5, f"{region}: basin {basin} not in results",
                    transform=ax.transAxes, ha="center")
            continue
        i0, i1 = pick_window(time, obs, args.weeks, start_date)
        t, o, s = time[i0:i1], obs[i0:i1], sim[i0:i1]

        ax.plot(t, o, color="black", lw=1.1, label="Observed", alpha=0.9)
        ax.plot(t, s, color=color, lw=1.1, label="Predicted", alpha=0.85)
        ax.set_ylabel("Stream T (°C)")
        title_name = f"{name} (USGS {basin})" if name != basin else f"basin {basin}"
        ax.set_title(
            f"{region} — {title_name}  (NSE = {nse:.2f}, RMSE = {rmse:.2f} °C)",
            fontsize=11, loc="left")
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Date (open-water season)")
    fig.suptitle(
        f"Hourly stream temperature: predicted vs observed "
        f"({args.weeks}-week window, no-streamflow model)",
        y=1.0, fontsize=13)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")
    print("Tip: AK panel's flatter curve = thermal buffering (low variance) — "
          "good RMSE even where NSE is modest.")


if __name__ == "__main__":
    main()