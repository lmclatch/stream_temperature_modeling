"""
Audit the AKTEMP stream stations against the SAME criteria as the USGS basins.

Selection rules are inherited from audit_ak_basins.py rather than restated, so
the combined dataset is selected on one rule:

    >= 4 years, < 10% missing, hourly or finer,
    assessed INSIDE the detected open-water season.

OPEN WATER is detected, not assumed. audit_ak_basins.detect_open_water_mask is
imported and called directly -- 5-day centred rolling median of daily mean
temperature, > 1 degC, longest contiguous run per calendar year, >= 30 days.
A fixed May-September window would have been a different definition from the
USGS side and would have made the two halves of the dataset incomparable;
southeast Alaska is ice-free well past 153 days a year.

The detector takes an hourly series and resamples to daily internally, so the
daily summaries pass through unchanged: `.resample("1D").mean()` on an already
daily series is a no-op, and the 5-sample rolling median is 5 days either way.

WHAT THE DOWNLOADED FILES ARE: AKTEMP's DAILY export -- one row per day with
n_values, min/mean/max. Raw sub-daily values are not here, but:
  - `n_values` gives the underlying logger resolution without any download
  - `mean_temp_c` drives the open-water detector
  - `max_temp_c - min_temp_c` IS the diel range, already computed

MISSINGNESS IS NOT IDENTICALLY DEFINED to the USGS side, and should not be
claimed to be. There, it is the share of open-water HOURS lacking a co-located
temperature-discharge pair. Here there is no discharge and no hourly grid, so
it is the share of detected open-water DAYS that are absent or incomplete. Both
columns are reported; recompute at hourly resolution once the raw data is in
hand if exact parity matters.

PLAUSIBILITY bounds are taken from download_ak_data.py and applied before
anything else. AKTEMP aggregates from thirty-odd providers with varying QC, and
one numeric sentinel is enough to poison a season: a single -333331 degC
reading in basin 15236900 produced a training loss of ~2e5 instead of ~0.04.

Usage:
    python audit_aktemp.py --dir <alaska dir> --out-dir <results dir>
"""

import argparse
import csv
import glob
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ERA5-Land boxes already downloaded, as (north, west, south, east).
BOXES = {
    "main":     (62.0, -153.0, 54.5, -129.5),
    "west":     (66.5, -178.0, 52.0, -153.0),
    "interior": (66.5, -153.0, 62.0, -129.5),
}

# From download_ak_data.PLAUSIBLE[PARAM_T]. Loose on purpose: this catches
# sentinels and gross sensor failure, never a real warm-season extreme.
PLAUSIBLE_T = (-1.0, 35.0)

MIN_YEARS = 4.0          # audit_ak_basins --min-years
MAX_PCT_MISSING = 10.0   # audit_ak_basins --max-pct-missing
MIN_PER_DAY = 18         # hourly or finer, allowing for a few missed readings

AUDIT_PATH = Path(__file__).resolve().parent / "audit_ak_basins.py"
DATE_NAMES = ["date", "datetime", "timestamp", "day"]


def load_detector(audit_path: Path):
    """Import the USGS audit's open-water detector: one source of truth."""
    spec = importlib.util.spec_from_file_location("audit_ak_basins", audit_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "detect_open_water_mask"):
        raise AttributeError(f"{audit_path} has no detect_open_water_mask()")
    return mod.detect_open_water_mask, mod


def which_box(lat, lon):
    hits = [n for n, (nth, w, s, e) in BOXES.items()
            if s <= lat <= nth and w <= lon <= e]
    return ",".join(hits) if hits else ""


def classify_raw(n_per_day):
    """Underlying logger resolution, inferred from observations per day."""
    if not np.isfinite(n_per_day):
        return "unknown"
    if n_per_day >= 200:
        return "5-min or finer"
    if n_per_day >= 70:
        return "15-min"
    if n_per_day >= 36:
        return "30-min"
    if n_per_day >= MIN_PER_DAY:
        return "hourly"
    if n_per_day >= 5:
        return "sub-daily, coarse"
    return "daily or spot"


def read_daily(path: Path):
    """One series' daily rows, with implausible temperatures removed."""
    try:
        head = path.open(errors="replace").readline()
    except OSError:
        return None
    try:
        sep = csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    try:
        d = pd.read_csv(path, sep=sep, dtype=str, engine="python",
                        on_bad_lines="skip", comment="#")
    except Exception:
        return None
    if d.empty:
        return None
    d.columns = [c.strip().lower() for c in d.columns]
    dcol = next((c for c in DATE_NAMES if c in d.columns), None)
    if dcol is None:
        return None

    out = pd.DataFrame({"date": pd.to_datetime(d[dcol], errors="coerce")})
    for c in ("n_values", "min_temp_c", "mean_temp_c", "max_temp_c"):
        out[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
    out = out.dropna(subset=["date"])

    # Plausibility, before anything downstream sees the values -- but applied
    # surgically rather than wholesale, because the three columns feed
    # different things.
    #
    # mean_temp_c drives the open-water detector, so an implausible mean makes
    # the whole day unusable and it is dropped.
    #
    # min_temp_c and max_temp_c feed only the diel range, so an implausible
    # one of those voids the range and nothing else. Dropping the day would
    # discard a real observation: a shoulder-season minimum a little below
    # zero is sensor noise around freezing, not a failed sensor, and those
    # days still carry a valid mean.
    lo, hi = PLAUSIBLE_T
    n_bad = 0

    m = out.mean_temp_c
    bad_mean = m.notna() & ((m < lo) | (m > hi))
    n_bad += int(bad_mean.sum())
    out = out[~bad_mean]

    for c in ("min_temp_c", "max_temp_c"):
        v = out[c]
        bad = v.notna() & ((v < lo) | (v > hi))
        n_bad += int(bad.sum())
        out.loc[bad, c] = np.nan

    out.attrs["n_implausible"] = n_bad
    return out


def station_daily(paths):
    """One station's combined daily record across all its series.

    Redeployments and replaced loggers appear as separate series at the same
    station; they are one record. Where two series cover the same day, the one
    with more underlying observations wins.
    """
    frames, n_bad = [], 0
    for p in paths:
        d = read_daily(p)
        if d is not None and len(d):
            n_bad += d.attrs.get("n_implausible", 0)
            frames.append(d)
    if not frames:
        return None, 0
    d = pd.concat(frames, ignore_index=True)
    d = (d.sort_values("n_values", ascending=False)
         .drop_duplicates(subset="date", keep="first")
         .sort_values("date")
         .set_index("date"))
    # Regular daily grid so the detector's resample and rolling window behave.
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    return d.reindex(full), n_bad


def assess(d: pd.DataFrame, detect) -> dict:
    """Open-water season, coverage and completeness for one station."""
    if d is None or d.mean_temp_c.notna().sum() < 30:
        return {}

    ow = detect(d.mean_temp_c)              # boolean, one value per day
    ow = ow.reindex(d.index, fill_value=False).astype(bool)
    n_ow = int(ow.sum())
    if n_ow == 0:
        return dict(n_years=0.0, total_open_water_days=0,
                    pct_missing=100.0, pct_missing_samples=100.0)

    season = d[ow]
    n_mode = np.nan
    if d.n_values.notna().any():
        m = d.n_values.round().mode()
        if len(m):
            n_mode = float(m.iloc[0])

    # A day counts as present when it has a temperature and at least 90% of the
    # modal observation count. An 18-hour day is not a day: its range is
    # systematically narrower than a full one, which would bias damping low in
    # exactly the gappiest records.
    thresh = 0.9 * n_mode if np.isfinite(n_mode) and n_mode > 1 else 1
    complete = season.mean_temp_c.notna() & (season.n_values >= thresh)
    n_complete = int(complete.sum())

    years = sorted(set(season.index[complete].year))
    # Season length is per year in which a season was DETECTED, not per year
    # with complete data. Using the latter as the denominator produced
    # impossible values -- a station with many open-water days but one
    # complete year reported 509 days per year.
    ow_years = sorted(set(season.index.year))
    pct_missing = 100.0 * (n_ow - n_complete) / n_ow

    # Sample-level equivalent: the share of expected raw observations absent
    # across the season. Closer in spirit to the USGS hourly figure, but
    # conservative for sub-hourly loggers, where a missing 15-minute reading
    # does not make its hour missing.
    if np.isfinite(n_mode) and n_mode > 0:
        pct_samples = 100.0 * (1 - season.n_values.sum() / (n_mode * n_ow))
    else:
        pct_samples = np.nan

    dtr = (season.max_temp_c - season.min_temp_c)[complete].dropna()
    return dict(
        n_years=float(len(years)),
        n_season_years=len(ow_years),
        total_open_water_days=n_ow,
        open_water_days_complete=n_complete,
        open_water_days_per_year=round(n_ow / max(len(ow_years), 1), 1),
        pct_missing=round(pct_missing, 2),
        pct_missing_samples=round(float(np.clip(pct_samples, 0, 100)), 2)
        if np.isfinite(pct_samples) else np.nan,
        n_per_day=n_mode,
        first_obs=d.index.min(), last_obs=d.index.max(),
        span_years=round((d.index.max() - d.index.min()).days / 365.25, 2),
        mean_dtr=float(dtr.mean()) if len(dtr) else np.nan,
        max_temp=float(season.max_temp_c[complete].max()) if n_complete else np.nan,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--catalog", default="aktemp_catalog_streams_only.csv")
    ap.add_argument("--data-dir", default="aktemp_downloaded_data_streams")
    ap.add_argument("--audit-path", type=Path, default=AUDIT_PATH)
    ap.add_argument("--min-years", type=float, default=MIN_YEARS)
    ap.add_argument("--max-pct-missing", type=float, default=MAX_PCT_MISSING)
    ap.add_argument("--min-total-days", type=int, default=0,
                    help="minimum OBSERVED open-water days, summed over the "
                         "record. Guards against short seasonal deployments "
                         "that look complete because they only recorded a "
                         "sliver of the season. 0 disables it.")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    detect, mod = load_detector(args.audit_path)
    print(f"open-water detector from {args.audit_path}")
    print(f"  > {mod.OPEN_WATER_TEMP_C} degC, {mod.OPEN_WATER_SMOOTH_DAYS}-day "
          f"median, >= {mod.OPEN_WATER_MIN_SEASON_DAYS} days per year")
    print(f"thresholds: >= {args.min_years} yr, < {args.max_pct_missing}% "
          f"missing, hourly or finer  (matching audit_ak_basins.py)")

    cat = pd.read_csv(args.dir / args.catalog, dtype=str)
    for c in ("latitude", "longitude"):
        cat[c] = pd.to_numeric(cat[c], errors="coerce")
    if "waterbody_type" in cat.columns:
        cat = cat[cat.waterbody_type.str.upper().eq("STREAM")]
    print(f"\ncatalog: {len(cat)} stream series, "
          f"{cat.station_id.nunique()} stations")

    files = {}
    for f in glob.glob(str(args.dir / args.data_dir / "*.csv")):
        m = re.search(r"series[_-]?(\d+)", Path(f).name, re.I)
        if m:
            files.setdefault(m.group(1), Path(f))
    print(f"data files on disk: {len(files)}")

    cat["sid"] = cat.series_id.astype(str).str.strip()
    groups = list(cat.groupby("station_id"))
    if args.sample:
        groups = groups[: args.sample]

    recs, n_implausible, no_file = {}, 0, 0
    for i, (station, g) in enumerate(groups, 1):
        paths = [files[s] for s in g.sid if s in files]
        if not paths:
            no_file += 1
            continue
        d, nb = station_daily(paths)
        n_implausible += nb
        a = assess(d, detect)
        if a:
            first = g.iloc[0]
            a.update(station_code=first.station_code,
                     provider=first.provider_code,
                     waterbody=first.waterbody_name,
                     lat=first.latitude, lon=first.longitude,
                     n_series=len(paths))
            recs[station] = a
        if i % 100 == 0:
            print(f"  assessed {i}/{len(groups)} stations")

    st = pd.DataFrame.from_dict(recs, orient="index")
    st.index.name = "station_id"
    st["raw_resolution"] = st.n_per_day.map(classify_raw)
    st["box"] = [which_box(a, o) for a, o in zip(st.lat, st.lon)]
    st["in_era5"] = st.box.ne("")

    if n_implausible:
        print(f"\n{n_implausible} day(s) dropped for temperatures outside "
              f"{PLAUSIBLE_T} degC")
    if no_file:
        print(f"{no_file} stations had no data file")

    # ---- the same three gates as the USGS audit, plus geography ------------
    #
    # And optionally a fourth. The open-water detector finds the ice-free
    # season IN THE DATA THAT EXISTS, so a logger deployed June-August reports
    # a 90-day season and near-zero missingness: complete within what it
    # recorded. Consistent with how the USGS audit defines things, but AKTEMP
    # deployments are seasonal by design, so a short record can clear the
    # completeness gate trivially. --min-total-days guards against that by
    # requiring a minimum of actual observed open-water days.
    g_res = st.n_per_day >= MIN_PER_DAY
    g_yrs = st.n_years >= args.min_years
    g_mis = st.pct_missing < args.max_pct_missing
    g_tot = st.total_open_water_days >= args.min_total_days
    st["passes_all"] = g_res & g_yrs & g_mis & g_tot & st.in_era5

    print(f"\n{'='*78}\nSTATIONS: {len(st)}\n{'='*78}")
    print("\nunderlying resolution:")
    print(st.raw_resolution.value_counts().to_string())
    print("\nopen-water season length (days per year), detected:")
    print(st.open_water_days_per_year.describe().round(1).to_string())
    print(f"""
gates, applied one at a time:
  hourly or finer                        {int(g_res.sum()):4d} of {len(st)}
  ... and >= {args.min_years:g} open-water years           {int((g_res & g_yrs).sum()):4d}
  ... and < {args.max_pct_missing:g}% missing in season      {int((g_res & g_yrs & g_mis).sum()):4d}
  ... and >= {args.min_total_days} total open-water days {int((g_res & g_yrs & g_mis & g_tot).sum()):4d}
  ... and inside a downloaded ERA5 tile  {int(st.passes_all.sum()):4d}   <- SELECTED
""")
    # What a total-days floor would cost, so it can be set deliberately.
    base = g_res & g_yrs & g_mis & st.in_era5
    print("effect of a --min-total-days floor on the selected set:")
    for t in (0, 200, 400, 600, 800, 1200):
        print(f"  >= {t:5d} observed open-water days: "
              f"{int((base & (st.total_open_water_days >= t)).sum()):4d} stations")
    print()
    sel = st[st.passes_all]
    cols = ["station_code", "provider", "raw_resolution", "n_years",
            "open_water_days_per_year", "total_open_water_days",
            "pct_missing", "mean_dtr", "max_temp", "box"]
    if len(sel):
        print("selected, top 25 by open-water days:")
        print(sel.sort_values("total_open_water_days", ascending=False)[cols]
              .head(25).round(2).to_string())

    # why the rest failed, so the thresholds can be tuned deliberately
    print(f"\nfailures among hourly-or-finer stations:")
    h = st[g_res]
    print(f"  too few open-water years (< {args.min_years:g}): "
          f"{int((h.n_years < args.min_years).sum())}")
    hy = h[h.n_years >= args.min_years]
    print(f"  enough years but too gappy (>= {args.max_pct_missing:g}%): "
          f"{int((hy.pct_missing >= args.max_pct_missing).sum())}")
    print(f"  outside the ERA5 tiles: {int((~h.in_era5).sum())}")

    if st.mean_dtr.notna().any():
        print(f"\n{'='*78}\nDIEL RANGE, open-water season, complete days only"
              f"\n{'='*78}")
        print(st.loc[st.passes_all, "mean_dtr"].describe().round(2).to_string())
        print("\nAlready computed from max_temp_c minus min_temp_c -- no raw "
              "download needed.\nThis is the amplitude half of the diel "
              "analysis, and the quantity a daily-mean\nmodel cannot produce. "
              "PHASE still needs the raw clock.")

    st.to_csv(args.out_dir / "aktemp_station_audit.csv")
    sel.to_csv(args.out_dir / "aktemp_selected.csv")
    print(f"""
wrote {args.out_dir / 'aktemp_station_audit.csv'}  every station
      {args.out_dir / 'aktemp_selected.csv'}       the selected set

NOTE ON MISSINGNESS: pct_missing here is the share of detected open-water DAYS
absent or incomplete. The USGS audit's figure is the share of open-water HOURS
lacking a co-located temperature-discharge pair. Related, not identical --
there is no discharge in AKTEMP and no hourly grid in these files. Say which
is which in the methods, and recompute at hourly once the raw data is in.""")


if __name__ == "__main__":
    main()