#!/usr/bin/env python
"""
Decompose prediction error into bias, variability and correlation terms,
and report conditional bias by temperature and season.

MSE = bias^2 + (sd_sim - sd_obs)^2 + 2*sd_sim*sd_obs*(1 - r)   [exact identity]
"""
import argparse, pickle, glob
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="/uufs/chpc.utah.edu/common/home/u1566670/"
                "civil-group1/McLatchy/results/kfold_ak217_no_q_screened")
ap.add_argument("--min-hours", type=int, default=20)
ap.add_argument("--out-dir", default="results/bias")
a = ap.parse_args()

per_basin, pooled = [], []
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
        df = df[df.obs.notna() & df.sim.notna()]
        if df.empty:
            continue

        g = df.groupby(df.index.floor("D"))
        keep = g["obs"].count() >= a.min_hours
        dmean, dmax = g.mean()[keep], g.max()[keep]
        if len(dmean) < 30:
            continue

        o, s = dmean.obs.values, dmean.sim.values
        bias = s.mean() - o.mean()
        so, ss = o.std(), s.std()
        r = np.corrcoef(o, s)[0, 1]
        b2, var_t = bias**2, (ss - so)**2
        cor_t = 2 * ss * so * (1 - r)
        mse = b2 + var_t + cor_t

        per_basin.append(dict(
            basin=str(basin), n_days=len(dmean),
            rmse=np.sqrt(mse), bias=bias,
            bias_frac=b2/mse, var_frac=var_t/mse, cor_frac=cor_t/mse,
            sd_ratio=ss/so, r=r,
            max_bias=(dmax.sim - dmax.obs).mean(),
            obs_mean=o.mean(),
        ))
        p = dmean.copy()
        p["basin"] = str(basin)
        p["month"] = p.index.month
        pooled.append(p)

pb = pd.DataFrame(per_basin).drop_duplicates("basin")
pl = pd.concat(pooled)
Path(a.out_dir).mkdir(parents=True, exist_ok=True)
pb.to_csv(f"{a.out_dir}/per_basin_bias.csv", index=False)

print(f"basins: {len(pb)}\n")
print("--- MSE decomposition (median share of MSE, daily means)")
for c, lab in [("bias_frac", "bias^2"), ("var_frac", "variance error"),
               ("cor_frac", "correlation error")]:
    print(f"  {lab:20s} {pb[c].median():6.1%}")

print("\n--- bias distribution across basins (degC)")
q = pb.bias.quantile([.1, .25, .5, .75, .9])
print(f"  p10 {q[.1]:+.2f}   p25 {q[.25]:+.2f}   median {q[.5]:+.2f}"
      f"   p75 {q[.75]:+.2f}   p90 {q[.9]:+.2f}")
print(f"  mean of per-basin bias {pb.bias.mean():+.3f}")
print(f"  sd   of per-basin bias {pb.bias.std():.3f}   <- transferability")
print(f"  median |bias|          {pb.bias.abs().median():.3f}")
print(f"  median daily-max bias  {pb.max_bias.median():+.3f}")
print(f"  median sd_sim/sd_obs   {pb.sd_ratio.median():.3f}")

pl = pl.assign(err=pl.sim - pl.obs)

print("\n--- conditional bias by POOLED observed daily-mean decile")
dec = pd.qcut(pl.obs, 10, labels=False, duplicates="drop")
t = pl.groupby(dec).agg(obs_lo=("obs", "min"), obs_hi=("obs", "max"),
                        bias=("err", "mean"), n=("err", "size"))
for i, row in t.iterrows():
    print(f"  d{int(i)+1:<2d} {row.obs_lo:5.1f}-{row.obs_hi:5.1f} C   "
          f"bias {row.bias:+6.3f}   n={int(row.n):,}")

print("\n--- conditional bias by WITHIN-BASIN observed decile")
pl["q"] = pl.groupby("basin")["obs"].transform(
    lambda x: pd.qcut(x, 10, labels=False, duplicates="drop"))
w = pl.dropna(subset=["q"]).groupby("q").agg(bias=("err", "mean"),
                                             n=("err", "size"))
for qq, row in w.iterrows():
    print(f"  q{int(qq)+1:<2d} bias {row.bias:+6.3f}   n={int(row.n):,}")

print("\n--- bias by month (pooled)")
m = pl.groupby("month").agg(bias=("err", "mean"), n=("err", "size"))
for mo, row in m.iterrows():
    print(f"  {mo:02d}  bias {row.bias:+6.3f}   n={int(row.n):,}")

print("\n->", f"{a.out_dir}/per_basin_bias.csv")
