"""
Benchmark models for hourly Alaska stream temperature.


GAUGED (temporal split, each model fitted on the basin's own training history):
  persist24    Tw(t) = Tw(t-24). Same hour, previous day. Hourly autocorrelation
               makes this unreasonably strong; it is the benchmark most hourly
               papers omit and most would fail.
  climatology  Per-basin mean by (day-of-year, hour-of-day) from the training
               period. Zero inputs. Encodes both the seasonal and diel cycles,
               which is most of the variance at hourly resolution.
  linear       Tw = a + b*Ta. Stefan and Preud'homme (1993).
  mohseni      Four-parameter logistic, Mohseni et al. (1998):
                   Tw = mu + (alpha - mu) / (1 + exp(gamma*(beta - Ta)))
               The low-end flattening matters more in Alaska than anywhere --
               water cannot go below 0 while air goes to -40.
  lag_linear   Tw = a + b*Ta(t) + c*mean(Ta, 24h) + d*mean(Ta, 168h).
               The hard one. Has thermal inertia AND the diel cycle, so it is
               close to the null hypothesis "the LSTM learned nothing but
               damped, lagged air temperature".

UNGAUGED (spatial folds, nothing fitted on the held-out basin):
  pooled_*     The three regressions fitted across all training-fold basins at
               once, applied to the held-out basin.
  donor_linear Fitted on the single most attribute-similar training basin
               (standardised Euclidean distance over the static set). The
               classic physical-similarity donor baseline in regionalisation.

METRICS. NSE at hourly resolution is dominated by the seasonal cycle, so every
benchmark here will post a respectable NSE and NSE will not separate them.
The metric that does is dtr_ratio -- predicted mean daily temperature range
over observed. A climatology gets the average swing right by construction and
the day-to-day variation wrong. A lagged-linear model damps every basin by the
same factor. An LSTM that has actually learned something reproduces
BASIN-SPECIFIC damping. Look at dtr_ratio and dtr_r before NSE.

Also reported: sd_ratio and bias, to line up with the variance-collapse
diagnostics already in use.

FAIRNESS. The LSTM cannot predict before hour 168 of any evaluation period
(seq_length). --warmup-hours drops the same lead-in from the benchmarks so
they are scored on identical timestamps.

Usage:
    python benchmark_ak.py --out-dir <results dir>
    python benchmark_ak.py --out-dir <dir> --folds-dir <kfold dir>   # spatial too
"""

import argparse
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)

NH = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/"
          "hourly_streamtemp/nh_data_ak_217_screened")

# Matches config/folds_ak_217_screened/no_q_fold*.yml, which writes these as
# dd/mm/yyyy. The spatial CV holds out BASINS, not years, so the test span is
# the whole record and overlaps the training span in time. That is not
# leakage: the held-out basins contribute nothing to fitting.
TRAIN = ("1995-01-01", "2022-12-31")
VALID = ("2023-01-01", "2025-12-31")
TEST = ("1995-01-01", "2025-12-31")

# The 11 statics shared with the CONUS transfer schema, used for donor distance.
STATICS = ["snw_pc_syr", "ele_mt_sav", "slp_dg_sav", "poly_area_km2",
           "pre_mm_syr", "ari_ix_sav", "tmp_dc_syr", "for_pc_sse",
           "cly_pc_sav", "snd_pc_sav", "swc_pc_syr"]

MIN_TRAIN_HOURS = 24 * 90      # a basin needs a real training record
MIN_EVAL_HOURS = 24 * 30       # ... and a real evaluation record


# ---------------------------------------------------------------- data loading

def load_basin(basin: str, nh: Path):
    """Hourly frame for one basin: observed water temp, air temp, lagged air.

    Returns None if either file is missing or the forcings are degenerate
    (all-NaN or zero-variance, which the aggregation bugs used to produce).
    """
    ts = nh / "time_series" / f"{basin}.nc"
    if not ts.exists():
        return None, None

    # Air temperature comes from the SAME merged file as the target, so the
    # benchmarks see exactly the forcing the LSTM trained on. The separate
    # era5_forcing_v2 / era5_forcing directories are the pre-merge layout and
    # predate the deaccumulation fix, so they are only a fallback for older
    # datasets.
    vintage, a = "merged", None
    with xr.open_dataset(ts) as d:
        idx = pd.to_datetime(d.date.values)
        w = pd.Series(np.asarray(d.stream_temperature.values, dtype=float),
                      index=idx).sort_index()
        if "temperature_2m" in d.data_vars:
            a = pd.Series(np.asarray(d.temperature_2m.values, dtype=float),
                          index=idx).sort_index()

    if a is None:
        v2 = nh / "era5_forcing_v2" / f"{basin}.nc"
        oldf = nh / "era5_forcing" / f"{basin}.nc"
        forcing = v2 if v2.exists() else (oldf if oldf.exists() else None)
        if forcing is None:
            return None, None
        vintage = "v2" if forcing == v2 else "old"
        with xr.open_dataset(forcing) as d:
            a = pd.Series(np.asarray(d.temperature_2m.values, dtype=float),
                          index=pd.to_datetime(d.date.values)).sort_index()

    # Kelvin or Celsius depending on which pipeline wrote the file. Decide from
    # the data rather than assuming: both conventions exist in this project.
    if np.nanmax(a.values) > 150:
        a = a - 273.15

    if not np.isfinite(a.values).any() or float(np.nanstd(a.values)) == 0:
        return None, None

    f = pd.DataFrame({"tw": w, "ta": a}).sort_index()
    f = f[~f.index.duplicated(keep="first")]
    # Regular hourly grid; gaps become NaN. Built from a Timedelta rather than
    # a frequency string ("1H" vs "1h") so this works across pandas versions.
    if len(f) == 0:
        return None, None
    f = f.reindex(pd.date_range(f.index.min(), f.index.max(),
                                freq=pd.Timedelta(hours=1)))
    # Lagged air temperature on the regular grid. min_periods keeps the window
    # honest: a 24-hour mean over 6 observations is not a 24-hour mean.
    f["ta24"] = f.ta.rolling(24, min_periods=20).mean()
    f["ta168"] = f.ta.rolling(168, min_periods=140).mean()
    f["tw_lag24"] = f.tw.shift(24)
    f["doy"] = f.index.dayofyear
    f["hour"] = f.index.hour
    return f, vintage


def window(f, span, warmup):
    lo, hi = pd.Timestamp(span[0]), pd.Timestamp(span[1])
    return f.loc[lo + pd.Timedelta(hours=warmup): hi]


# -------------------------------------------------------------------- metrics

MIN_DAY_HOURS = 24      # set by --min-day-hours
MIN_DTR_DAYS = 20       # set by --min-dtr-days


def dtr(s: pd.Series) -> pd.Series:
    """Daily range over days with at least MIN_DAY_HOURS observations.

    The default is a full 24, because max-minus-min over 18 hours is
    systematically smaller than over 24 and partial days would bias damping low
    in exactly the gappiest basins. But if the record has enough scattered
    hourly dropout that almost no day is complete, this metric reports nothing
    at all -- so the threshold is a dial. Relaxing it trades a small downward
    bias in DTR for many more scorable days, and the bias is shared by every
    model in the table, so the COMPARISON stays fair even where the absolute
    DTR is a little low.
    """
    s = s.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    day = s.index.normalize()
    n = s.groupby(day).size()
    g = s.groupby(day)
    r = g.max() - g.min()
    return r[n.reindex(r.index).values >= MIN_DAY_HOURS]


def score(obs: pd.Series, sim: pd.Series) -> dict:
    j = pd.concat({"o": obs, "s": sim}, axis=1).dropna()
    if len(j) < MIN_EVAL_HOURS:
        return {}
    o, s = j.o.values, j.s.values
    so, ss = o.std(ddof=1), s.std(ddof=1)
    denom = ((o - o.mean()) ** 2).sum()
    nse = 1 - ((s - o) ** 2).sum() / denom if denom > 0 else np.nan
    r = np.corrcoef(o, s)[0, 1] if so > 0 and ss > 0 else np.nan
    alpha = ss / so if so > 0 else np.nan
    beta = s.mean() / o.mean() if abs(o.mean()) > 1e-6 else np.nan
    kge = (1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
           if np.isfinite([r, alpha, beta]).all() else np.nan)

    # The hourly-specific metrics. Three of them, because the obvious two are
    # not enough.
    do, ds = dtr(j.o), dtr(j.s)
    dj = pd.concat({"o": do, "s": ds}, axis=1).dropna()
    dtr_ratio = dtr_r = dtr_r_anom = np.nan
    if len(dj) >= MIN_DTR_DAYS and dj.o.mean() > 0:
        dtr_ratio = dj.s.mean() / dj.o.mean()
        dtr_r = dj.s.corr(dj.o)
        # dtr_r is inflated by the SEASONAL cycle in diel range -- big swings in
        # July, none under ice -- which any climatology reproduces with no
        # inputs at all. Removing each series' own day-of-year mean leaves the
        # question that matters: does the model know why TODAY's swing differs
        # from the typical swing for this date? A climatology scores ~0 here by
        # construction. 
        d2 = dj.copy()
        d2["doy"] = d2.index.dayofyear
        clim_o = d2.groupby("doy").o.transform("mean")
        clim_s = d2.groupby("doy").s.transform("mean")
        ao, as_ = d2.o - clim_o, d2.s - clim_s
        if ao.std() > 1e-9 and as_.std() > 1e-9:
            dtr_r_anom = ao.corr(as_)

    return dict(n=len(j), nse=nse, kge=kge,
                rmse=float(np.sqrt(((s - o) ** 2).mean())),
                bias=float(s.mean() - o.mean()),
                sd_ratio=ss / so if so > 0 else np.nan,
                dtr_ratio=dtr_ratio, dtr_r=dtr_r, dtr_r_anom=dtr_r_anom,
                n_days=len(dj))


# --------------------------------------------------------------------- models

def fit_ols(X: pd.DataFrame, y: pd.Series):
    """Least squares with an intercept. Returns coefficients or None."""
    j = pd.concat([X, y.rename("_y")], axis=1).dropna()
    if len(j) < MIN_TRAIN_HOURS:
        return None
    A = np.column_stack([np.ones(len(j)), j[X.columns].values])
    try:
        return np.linalg.lstsq(A, j._y.values, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None


def apply_ols(coef, X: pd.DataFrame) -> pd.Series:
    if coef is None:
        return pd.Series(np.nan, index=X.index)
    A = np.column_stack([np.ones(len(X)), X.values])
    return pd.Series(A @ coef, index=X.index)


def fit_mohseni(ta: pd.Series, tw: pd.Series):
    """Mohseni et al. (1998) four-parameter logistic.

    Tw = mu + (alpha - mu) / (1 + exp(gamma*(beta - Ta)))
    """
    from scipy.optimize import curve_fit
    j = pd.concat({"a": ta, "w": tw}, axis=1).dropna()
    if len(j) < MIN_TRAIN_HOURS:
        return None
    # Subsample: 100k hourly points is plenty and curve_fit is not fast.
    if len(j) > 100_000:
        j = j.sample(100_000, random_state=0).sort_index()

    def f(a, alpha, mu, beta, gamma):
        return mu + (alpha - mu) / (1 + np.exp(np.clip(gamma * (beta - a), -50, 50)))

    p0 = [j.w.quantile(0.99), max(j.w.quantile(0.01), 0.0), j.a.median(), 0.2]
    try:
        p, _ = curve_fit(f, j.a.values, j.w.values, p0=p0, maxfev=20000,
                         bounds=([0, -2, -30, 0.01], [40, 15, 30, 5]))
        return p
    except Exception:
        return None


def apply_mohseni(p, ta: pd.Series) -> pd.Series:
    if p is None:
        return pd.Series(np.nan, index=ta.index)
    alpha, mu, beta, gamma = p
    z = np.clip(gamma * (beta - ta.values), -50, 50)
    return pd.Series(mu + (alpha - mu) / (1 + np.exp(z)), index=ta.index)


def climatology(train: pd.DataFrame, evl: pd.DataFrame) -> pd.Series:
    """Per-basin mean water temperature by (day-of-year, hour-of-day).

    Smoothed over a +/-5 day window so single-day sampling noise does not
    become the prediction. Falls back to the day-of-year mean, then the
    overall mean, where a cell is empty.
    """
    t = train.dropna(subset=["tw"])
    if len(t) < MIN_TRAIN_HOURS:
        return pd.Series(np.nan, index=evl.index)
    cell = t.groupby(["doy", "hour"]).tw.mean()
    # Reindex BOTH axes explicitly. If the training record happens to contain
    # no observations at some hour, that column would be absent and every
    # later positional lookup would silently read the wrong hour.
    grid = (cell.unstack("hour")
            .reindex(index=range(1, 367), columns=range(24)))
    # circular smoothing across day-of-year
    grid = (pd.concat([grid, grid, grid])
            .rolling(11, min_periods=1, center=True).mean()
            .iloc[len(grid):2 * len(grid)])
    by_doy = t.groupby("doy").tw.mean().reindex(range(1, 367))
    overall = t.tw.mean()
    out = np.array([grid.values[d - 1, h] for d, h in
                    zip(evl.doy.values, evl.hour.values)], dtype=float)
    fb = by_doy.reindex(evl.doy.values).values
    out = np.where(np.isfinite(out), out, fb)
    return pd.Series(np.where(np.isfinite(out), out, overall), index=evl.index)


# ------------------------------------------------------------- gauged family

def run_gauged(frames, eval_span, warmup):
    rows = []
    for b, f in frames.items():
        tr = window(f, TRAIN, 0)
        ev = window(f, eval_span, warmup)
        if tr.tw.notna().sum() < MIN_TRAIN_HOURS or ev.tw.notna().sum() < MIN_EVAL_HOURS:
            continue

        preds = {
            "persist24": ev.tw_lag24,
            "climatology": climatology(tr, ev),
            "linear": apply_ols(fit_ols(tr[["ta"]], tr.tw), ev[["ta"]]),
            "mohseni": apply_mohseni(fit_mohseni(tr.ta, tr.tw), ev.ta),
            "lag_linear": apply_ols(fit_ols(tr[["ta", "ta24", "ta168"]], tr.tw),
                                    ev[["ta", "ta24", "ta168"]]),
        }
        for name, sim in preds.items():
            m = score(ev.tw, sim)
            if m:
                rows.append(dict(basin=b, model=name, split="gauged", **m))
    return rows


# ------------------------------------------------------------ ungauged family

def read_folds(folds_dir: Path):
    """Fold membership from whatever make_ak_folds.py wrote.

    Looks for per-fold test/holdout basin lists. Returns {fold: [basins]} or
    None if nothing recognisable is found -- in which case the spatial family
    is skipped rather than silently evaluated on folds that do not match the
    LSTM run.
    """
    if folds_dir is None or not folds_dir.exists():
        return None
    out = {}
    pats = ["**/*test*basin*.txt", "**/*holdout*.txt", "**/fold*/*test*.txt",
            "**/*fold*_test.txt"]
    for pat in pats:
        for f in sorted(folds_dir.glob(pat)):
            key = next((p for p in f.parts[::-1] if "fold" in p.lower()), f.stem)
            ids = [x.strip().zfill(8) for x in f.read_text().split() if x.strip()]
            if ids:
                out.setdefault(key, []).extend(ids)
        if out:
            break
    return out or None


def _thin(f: pd.DataFrame, cap: int = 60_000) -> pd.DataFrame:
    """Even subsample of a basin's training rows, preserving time order."""
    if len(f) <= cap:
        return f
    return f.iloc[:: int(np.ceil(len(f) / cap))]


def donor(target: str, pool: list, A: pd.DataFrame):
    """Most attribute-similar training basin, standardised Euclidean."""
    cols = [c for c in STATICS if c in A.columns]
    if not cols or target not in A.index:
        return None
    Z = (A[cols] - A[cols].mean()) / A[cols].std(ddof=0).replace(0, np.nan)
    Z = Z.dropna(axis=1, how="all")
    cand = [p for p in pool if p in Z.index and p != target]
    if not cand:
        return None
    d = ((Z.loc[cand] - Z.loc[target]) ** 2).sum(axis=1, skipna=True)
    return d.idxmin() if d.notna().any() else None


def run_ungauged(frames, folds, A, eval_span, warmup):
    rows = []
    for fold, held in folds.items():
        held = [b for b in held if b in frames]
        pool = [b for b in frames if b not in held]
        if not held or not pool:
            continue

        # Pooled fits: every training-fold basin's training-period hours.
        # Subsampled per basin -- 30 basins x 14 years of hourly data is ~3.7M
        # rows, and the regression coefficients are identical to 4 decimal
        # places on a tenth of that. Keeps the login-node footprint small.
        tr = pd.concat([_thin(window(frames[b], TRAIN, 0)) for b in pool])
        fits = {
            "pooled_linear": ("ols", fit_ols(tr[["ta"]], tr.tw), ["ta"]),
            "pooled_lag_linear": ("ols", fit_ols(tr[["ta", "ta24", "ta168"]], tr.tw),
                                  ["ta", "ta24", "ta168"]),
            "pooled_mohseni": ("moh", fit_mohseni(tr.ta, tr.tw), None),
        }

        for b in held:
            ev = window(frames[b], eval_span, warmup)
            if ev.tw.notna().sum() < MIN_EVAL_HOURS:
                continue
            preds = {}
            for name, (kind, p, cols) in fits.items():
                preds[name] = (apply_ols(p, ev[cols]) if kind == "ols"
                               else apply_mohseni(p, ev.ta))
            dn = donor(b, pool, A)
            if dn is not None:
                dtr_ = window(frames[dn], TRAIN, 0)
                preds["donor_linear"] = apply_ols(fit_ols(dtr_[["ta"]], dtr_.tw),
                                                  ev[["ta"]])
            for name, sim in preds.items():
                m = score(ev.tw, sim)
                if m:
                    rows.append(dict(basin=b, model=name, split="ungauged",
                                     fold=fold, donor=dn if "donor" in name else "",
                                     **m))
    return rows


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--folds-dir", type=Path, default=None,
                    help="directory make_ak_folds.py wrote, for the spatial family")
    ap.add_argument("--eval", choices=["test", "validation"], default="test")
    ap.add_argument("--warmup-hours", type=int, default=168,
                    help="dropped from the start of the eval period, matching "
                         "the LSTM's seq_length so timestamps line up")
    ap.add_argument("--nh-dir", type=Path, default=NH)
    ap.add_argument("--min-day-hours", type=int, default=24,
                    help="hours a day needs before its range is used for DTR. "
                         "24 (default) is strictest and unbiased; relax to ~20 "
                         "if the report says too few days are scorable")
    ap.add_argument("--min-dtr-days", type=int, default=20,
                    help="scorable days a basin needs before DTR is reported")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    global MIN_DAY_HOURS, MIN_DTR_DAYS
    MIN_DAY_HOURS, MIN_DTR_DAYS = args.min_day_hours, args.min_dtr_days

    nh = args.nh_dir
    span = TEST if args.eval == "test" else VALID

    basins = sorted(Path(f).stem.zfill(8)
                    for f in glob.glob(str(nh / "time_series" / "*.nc")))
    if not basins:
        raise SystemExit(f"no .nc files under {nh / 'time_series'}")
    frames, srcs, skipped = {}, {}, []
    for b in basins:
        f, src = load_basin(b, nh)
        if f is None:
            skipped.append(b)
        else:
            frames[b], srcs[b] = f, src
    print(f"{len(frames)} basins loaded "
          f"(v2 forcings: {sum(v == 'v2' for v in srcs.values())}, "
          f"old: {sum(v == 'old' for v in srcs.values())})")
    if skipped:
        print(f"skipped {len(skipped)}: {skipped}")

    # Does the evaluation period actually contain data? The AK config header
    # notes the merged record once ended 2023-08 while test_end_date is 2025.
    cov = {b: int(window(f, span, args.warmup_hours).tw.notna().sum())
           for b, f in frames.items()}
    live = sum(v >= MIN_EVAL_HOURS for v in cov.values())
    print(f"\n{args.eval} period {span[0]}..{span[1]} "
          f"(+{args.warmup_hours}h warmup): {live}/{len(frames)} basins have "
          f">= {MIN_EVAL_HOURS}h of observations")
    if live == 0:
        raise SystemExit(
            f"no basin has usable observations in the {args.eval} period. "
            f"The record may end before it starts -- check the merged time "
            f"series end date against the config, then rerun with "
            f"--eval validation.")
    if live < len(frames) / 2:
        print("  WARNING: fewer than half the basins have data here. Any "
              "comparison against the LSTM on this period is thin.")

    rows = run_gauged(frames, span, args.warmup_hours)

    A = pd.DataFrame()
    attrs = nh / "attributes" / "attributes.csv"
    if attrs.exists():
        A = pd.read_csv(attrs, dtype={"basin": str})
        A["basin"] = A.basin.str.zfill(8)
        A = A.set_index("basin")

    folds = read_folds(args.folds_dir)
    if folds:
        print(f"\nspatial folds: {len(folds)} "
              f"({sum(len(v) for v in folds.values())} held-out basin slots)")
        rows += run_ungauged(frames, folds, A, span, args.warmup_hours)
    else:
        print("\nno fold files found -- spatial (ungauged) family skipped. "
              "Pass --folds-dir pointing at what make_ak_folds.py wrote.")

    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("no model scored on any basin")

    out = args.out_dir / f"benchmarks_{args.eval}.csv"
    d.to_csv(out, index=False)

    cols = ["nse", "kge", "rmse", "bias", "sd_ratio", "dtr_ratio", "dtr_r",
            "dtr_r_anom", "n_days"]
    for sp in ["gauged", "ungauged"]:
        s = d[d.split == sp]
        if s.empty:
            continue
        g = (s.groupby("model")[cols].median()
             .join(s.groupby("model").basin.nunique().rename("basins")))
        order = ["basins"] + cols
        print(f"\n{'='*92}\n{sp.upper()}  --  median across basins, "
              f"{args.eval} period\n{'='*92}")
        print(g[order].round(3).sort_values("kge", ascending=False).to_string())

    # n_days is a trap worth naming: DTR needs COMPLETE 24-hour days, and a
    # lagged model inherits the observations' gaps twice over, so persist24 can
    # end up with too few scorable days to report a diel metric at all.
    nb = d.basin.nunique()
    thin = (d[d.n_days < MIN_DTR_DAYS].groupby("model").basin.nunique()
            .pipe(lambda s: s[s >= max(2, nb // 4)]))
    if len(thin):
        print(f"\nDTR unscorable (of {nb} basins): "
              + ", ".join(f"{m} {int(v)}" for m, v in thin.items()))
        print(f"  persist24 is expected here -- a 24-h lag inherits the "
              f"observations' gaps twice,\n  so almost no day has "
              f"{MIN_DAY_HOURS} paired hours. If the OTHER models are also "
              f"thin, rerun\n  with --min-day-hours 20: the DTR bias that "
              f"introduces is shared by every model,\n  so the comparison "
              f"stays fair.")

    print(f"""
{'='*78}
HOW TO READ THIS
{'='*78}
dtr_ratio is the number that matters. 1.0 means the model reproduces the
observed mean daily temperature swing; below 1 means it damps the diel cycle,
above 1 means it exaggerates it. Expect climatology near 1.0 by construction
with a poor dtr_r, and the regressions to sit at one damping factor for every
basin regardless of regime.

dtr_r_anom is the honest day-to-day metric, and the one to judge the LSTM on.
Plain dtr_r is inflated by the seasonal cycle in diel range -- large swings in
July, none under ice -- which a climatology reproduces with no inputs at all.
dtr_r_anom removes each series' own day-of-year mean, so it asks whether the
model knows why TODAY's swing differs from the typical swing for this date.
A climatology scores ~0 there by construction. If your LSTM also scores ~0,
its apparent diel skill is the seasonal cycle wearing a costume.

Your LSTM has to beat these on dtr_ratio and dtr_r_anom, basin by basin, to
support the claim that hourly modelling adds something. Beating them on NSE
alone does not, because NSE at hourly resolution is carried by the seasonal
cycle, which a climatology with no inputs already has.

If persist24 wins on NSE, that is not a failure of your model -- it is why
persistence belongs in the table and why reviewers ask for it.

wrote {out}""")


if __name__ == "__main__":
    main()