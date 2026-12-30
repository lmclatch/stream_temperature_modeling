#!/usr/bin/env python
"""Aggregate hourly CV predictions to daily and score them.

Answers: how much of the 2.01 C hourly RMSE is temporal resolution rather
than skill deficit? Also reports daily MAXIMA, which is the quantity a
daily-resolution model cannot recover.
"""
import argparse, pickle, glob
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="/uufs/chpc.utah.edu/common/home/u1566670/"
                "civil-group1/McLatchy/results/kfold_ak217_no_q_screened")
ap.add_argument("--min-hours", type=int, default=20,
                help="observed hours required to form a daily value")
ap.add_argument("--tz-shift", type=int, default=0,
                help="hours to shift before taking calendar days")
ap.add_argument("--criterion", type=float, default=13.0)
ap.add_argument("--out", default="results/daily_aggregate_eval.csv")
a = ap.parse_args()

def nse(o, s):
    return 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)

def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2
                       + (s.std() / o.std() - 1) ** 2
                       + (s.mean() / o.mean() - 1) ** 2)

rows = []
for f in sorted(glob.glob(f"{a.run}/fold*/**/model_epoch004/test_results.p",
                          recursive=True)):
    with open(f, "rb") as fh:
        res = pickle.load(fh)
    for basin, byfreq in res.items():
        d = byfreq[next(iter(byfreq))]
        ds = d["xr"] if isinstance(d, dict) and "xr" in d else d
        ov = next(v for v in ds.data_vars if v.endswith("_obs"))
        sv = next(v for v in ds.data_vars if v.endswith("_sim"))

        df = ds[[ov, sv]].to_dataframe().reset_index()
        tcol = "date" if "date" in df else df.columns[0]
        df = (df.set_index(pd.to_datetime(df[tcol]))[[ov, sv]]
                .groupby(level=0).mean().sort_index())
        df.columns = ["obs", "sim"]
        if a.tz_shift:
            df.index = df.index + pd.Timedelta(hours=a.tz_shift)

        # pair first: score sim only where obs exists
        df = df[df["obs"].notna() & df["sim"].notna()]
        if df.empty:
            continue

        # hourly
        h_rmse = float(np.sqrt(((df.sim - df.obs) ** 2).mean()))
        h_nse  = float(nse(df.obs.values, df.sim.values))

        # daily, only from days with enough paired hours
        g = df.groupby(df.index.floor("D"))
        keep = g["obs"].count() >= a.min_hours
        dmean = g.mean()[keep]
        dmax  = g.max()[keep]
        if len(dmean) < 30:
            continue

        rows.append(dict(
            basin=str(basin),
            n_days=len(dmean),
            hourly_rmse=h_rmse,
            hourly_nse=h_nse,
            daily_mean_rmse=float(np.sqrt(((dmean.sim - dmean.obs) ** 2).mean())),
            daily_mean_nse=float(nse(dmean.obs.values, dmean.sim.values)),
            daily_mean_kge=float(kge(dmean.obs.values, dmean.sim.values)),
            daily_max_rmse=float(np.sqrt(((dmax.sim - dmax.obs) ** 2).mean())),
            daily_max_bias=float((dmax.sim - dmax.obs).mean()),
            exc_obs=int((dmax.obs > a.criterion).sum()),
            exc_sim=int((dmax.sim > a.criterion).sum()),
            exc_obs_from_dailymean=int((dmean.obs > a.criterion).sum()),
        ))

r = pd.DataFrame(rows).drop_duplicates("basin")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
r.to_csv(a.out, index=False)

print(f"basins: {len(r)}   min_hours={a.min_hours}  tz_shift={a.tz_shift}\n")
for c in ["hourly_rmse", "hourly_nse", "daily_mean_rmse", "daily_mean_nse",
          "daily_mean_kge", "daily_max_rmse", "daily_max_bias"]:
    print(f"  median {c:18s} {r[c].median():7.3f}")
print(f"\nexceedance of {a.criterion} C, summed over basins:")
print(f"  observed daily max        {r.exc_obs.sum()}")
print(f"  simulated daily max       {r.exc_sim.sum()}")
print(f"  observed DAILY MEAN       {r.exc_obs_from_dailymean.sum()}"
      "   <- what a daily dataset would report")
print("\n->", a.out)
