"""
Discover USGS gauges in Alaska that have BOTH hourly stream temperature (00010)
and discharge (00060) co-located at the same site, with sufficient data length
and completeness for hourly stream temperature LSTM training.

AK analog to the CONUS basin audit. Adapted for AK:
  - No CAMELS reference-basin requirement (accept any USGS gauge with
    co-located hourly Q+T).
  - Same data thresholds as CONUS by default (>=4 yr, <10% missing, hourly).

DISCOVERY ONLY. The actual hourly Q+T download is a separate step
(download_ak_data.py), run after you review this audit.

Usage:
    python alaska/scripts/audit_ak_basins.py \
        --out-dir alaska/data \
        --min-years 4 \
        --max-pct-missing 10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

try:
    from dataretrieval import nwis
except ImportError:
    print("ERROR: dataretrieval not installed. Run:\n    pip install dataretrieval",
          file=sys.stderr)
    sys.exit(1)


# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

PARAM_T = "00010"    # Water temperature, degrees C
PARAM_Q = "00060"    # Discharge, cubic feet per second
STATE_CODE = "AK"
SITE_TYPE_STREAM = "ST"   # USGS stream gauge site type
PER_SITE_DELAY_S = 0.5    # politeness throttle between per-site IV probes

# --- Open-water (ice-free) season detection ---
# AK streams are ice-affected for much of the year. Under ice, discharge is
# not reliably computed and temperature is pinned near 0 C with no dynamic
# range -- neither input nor target is meaningful, so we model only the
# open-water season. Following the ACCS Alaska stream-temperature protocol
# (use the full open-water period rather than a fixed calendar window), we
# detect each site-year's open-water span DATA-DRIVEN from the temperature
# record: the longest contiguous run of days with smoothed daily-mean
# temperature above OPEN_WATER_TEMP_C. The same per-year window is then applied
# to discharge for its completeness calculation.
OPEN_WATER_TEMP_C = 1.0       # above this (after smoothing) = ice-free
OPEN_WATER_SMOOTH_DAYS = 5    # rolling-median window to ignore sensor noise
OPEN_WATER_MIN_SEASON_DAYS = 30  # ignore site-years with <30 open-water days


# ----------------------------------------------------------------------------
# Step 1: Discover candidate sites
# ----------------------------------------------------------------------------

def discover_ak_qt_sites() -> pd.DataFrame:
    """All AK stream-site data series for discharge and/or water temperature.

    Uses seriesCatalogOutput=True so the response contains one row per
    site/parameter/data-type combination, with parm_cd, data_type_cd,
    begin_date, end_date, and count_nu. (A plain what_sites call returns only
    site locations with no per-parameter availability columns.)
    """
    print(f"Querying USGS site catalog for AK parameters {PARAM_T} and {PARAM_Q}...")
    # nwis.get_record returns a single DataFrame (unlike what_sites / get_iv,
    # which return a (df, metadata) tuple).
    df = nwis.get_record(
        service="site",
        stateCd=STATE_CODE,
        parameterCd=[PARAM_T, PARAM_Q],
        siteType=SITE_TYPE_STREAM,
        seriesCatalogOutput=True,
    )
    if df is None or len(df) == 0:
        raise RuntimeError("No AK series returned -- check API status")
    print(f"  {len(df)} site-series records returned")
    return df


def filter_to_qt_iv_sites(sites_df: pd.DataFrame) -> pd.DataFrame:
    """Keep sites that have BOTH parameters as instantaneous/unit values.

    The site catalog uses data_type_cd to flag the kind of series. Continuous
    sub-daily sensor data is coded 'iv' (instantaneous) in some responses and
    'uv' (unit values) in others; we accept either. Daily 'dv', annual 'aw',
    etc. are excluded because we need sub-hourly data to build hourly series.
    """
    df = sites_df.copy()
    df.columns = [c.lower() for c in df.columns]

    required = {"site_no", "parm_cd", "data_type_cd"}
    missing = required - set(df.columns)
    if missing:
        print(f"  WARNING: expected columns missing: {missing}", file=sys.stderr)
        print(f"  Available: {list(df.columns)}", file=sys.stderr)
        raise KeyError(
            f"Site catalog missing {missing}. Got columns: {list(df.columns)}. "
            f"Ensure discover_ak_qt_sites() used seriesCatalogOutput=True."
        )

    # Continuous sub-daily series: accept iv or uv
    dtype = df["data_type_cd"].astype(str).str.lower()
    sub_daily = df[dtype.isin(["iv", "uv"])]
    sub_daily = sub_daily[
        sub_daily["parm_cd"].astype(str).str.zfill(5).isin([PARAM_T, PARAM_Q])
    ]
    print(f"  {len(sub_daily)} continuous (iv/uv) records for parameters of interest")

    by_site = sub_daily.groupby("site_no")["parm_cd"].apply(
        lambda s: set(s.astype(str).str.zfill(5)))
    qualifying = by_site[by_site.apply(lambda x: {PARAM_T, PARAM_Q}.issubset(x))]
    site_ids = sorted(qualifying.index)
    print(f"  {len(site_ids)} sites have BOTH Q and T as continuous values")

    rows = []
    for sid in site_ids:
        site_recs = sub_daily[sub_daily["site_no"] == sid]
        row = {"site_no": sid}
        for p, label in [(PARAM_T, "temp"), (PARAM_Q, "q")]:
            recs = site_recs[site_recs["parm_cd"].astype(str).str.zfill(5) == p]
            begin = (recs["begin_date"].min()
                     if "begin_date" in recs.columns and len(recs) else None)
            end = (recs["end_date"].max()
                   if "end_date" in recs.columns and len(recs) else None)
            row[f"{label}_begin"] = begin
            row[f"{label}_end"] = end
            # Catalog-based span estimate (approximate: end - begin in years).
            # This is the period of record, not completeness -- the per-site
            # IV probe later computes actual completeness.
            try:
                yrs = (pd.to_datetime(end) - pd.to_datetime(begin)).days / 365.25
                row[f"{label}_catalog_years"] = round(yrs, 1)
            except (ValueError, TypeError):
                row[f"{label}_catalog_years"] = None
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Step 2: Per-site availability probe
# ----------------------------------------------------------------------------

def detect_open_water_mask(temp_hourly: pd.Series) -> pd.Series:
    """Detect the open-water (ice-free) season from an hourly temperature series.

    For each calendar year independently, the open-water season is the longest
    contiguous run of days whose smoothed daily-mean temperature exceeds
    OPEN_WATER_TEMP_C. Returns a boolean Series aligned to temp_hourly's index,
    True for hours inside a detected open-water season.

    Per-year detection captures interannual variability and climate-driven
    season lengthening (warm years -> longer windows). Site-years with fewer
    than OPEN_WATER_MIN_SEASON_DAYS open-water days contribute no open-water
    hours (treated as no usable season that year).
    """
    if len(temp_hourly) == 0:
        return pd.Series(False, index=temp_hourly.index)

    # Daily mean, smoothed with a centered rolling median to suppress noise
    # and brief sub-threshold excursions (e.g. a single cold summer day).
    daily = temp_hourly.resample("1D").mean()
    smoothed = daily.rolling(OPEN_WATER_SMOOTH_DAYS, center=True,
                             min_periods=1).median()
    above = smoothed > OPEN_WATER_TEMP_C

    # Build a per-day open-water flag, choosing the longest contiguous
    # above-threshold run within each calendar year.
    open_day = pd.Series(False, index=daily.index)
    for year, year_mask in above.groupby(above.index.year):
        # year_mask is a boolean Series for one calendar year
        vals = year_mask.values
        idx = year_mask.index
        # Find contiguous True runs
        best_start, best_len = None, 0
        run_start, run_len = None, 0
        for i, v in enumerate(vals):
            if v:
                if run_start is None:
                    run_start, run_len = i, 1
                else:
                    run_len += 1
                if run_len > best_len:
                    best_start, best_len = run_start, run_len
            else:
                run_start, run_len = None, 0
        if best_start is not None and best_len >= OPEN_WATER_MIN_SEASON_DAYS:
            run_idx = idx[best_start:best_start + best_len]
            open_day.loc[run_idx] = True

    # Map the per-day flag back onto the hourly index
    open_day_for_hour = open_day.reindex(
        temp_hourly.index.normalize(), method="ffill")
    open_day_for_hour.index = temp_hourly.index
    return open_day_for_hour.fillna(False).astype(bool)


def check_site_availability(site_no: str,
                            params: tuple = (PARAM_T, PARAM_Q),
                            start: str = "1980-01-01",
                            end: str | None = None) -> dict:
    """Pull full IV record, resample to hourly, compute availability stats
    (years, pct missing on hourly grid, native sampling interval).

    IMPORTANT: get_iv returns only the most recent observation if no date
    range is given, so we always pass an explicit start/end spanning the
    plausible period of record.
    """
    if end is None:
        end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    result = {"site_no": site_no}
    try:
        df, _ = nwis.get_iv(sites=site_no, parameterCd=list(params),
                            start=start, end=end)
    except Exception as e:
        result["error"] = f"get_iv failed: {e.__class__.__name__}: {e}"
        return result

    if df is None or len(df) == 0:
        result["error"] = "empty get_iv response"
        return result

    if not isinstance(df.index, pd.DatetimeIndex):
        if "datetime" in df.columns:
            df = df.set_index("datetime")
        else:
            result["error"] = "no datetime index"
            return result
    df.index = pd.to_datetime(df.index, utc=True)

    # --- Extract hourly series for both parameters ---
    hourly_by_param = {}
    native_by_param = {}
    obs_by_param = {}
    span_years_by_param = {}
    n_estimated_excluded = 0
    for p, label in [(PARAM_T, "temp"), (PARAM_Q, "q")]:
        val_cols = [c for c in df.columns if p in c and "_cd" not in c]
        if not val_cols:
            hourly_by_param[label] = None
            continue
        series = pd.to_numeric(df[val_cols[0]], errors="coerce")

        # For discharge, exclude ESTIMATED values using the qualifier column.
        # USGS qualifier codes: "e" = edited/estimated, "P" = provisional,
        # "A" = approved, "Ice" = ice-affected (already NaN from to_numeric).
        # We drop "e" (inferred, not measured) but keep provisional/approved.
        # (Temperature keeps all values; the estimate concern is Q under ice
        # break-up where flow is interpolated.)
        if label == "q":
            qual_cols = [c for c in df.columns if p in c and c.endswith("_cd")]
            if qual_cols:
                qual = df[qual_cols[0]].astype(str)
                is_estimated = qual.str.contains("e", case=True, na=False)
                n_estimated_excluded = int((is_estimated & series.notna()).sum())
                series = series.mask(is_estimated)

        valid = series.dropna()
        if len(valid) == 0:
            hourly_by_param[label] = None
            continue
        # Native sampling interval (median consecutive delta, minutes)
        if len(valid) > 1:
            deltas = valid.index.to_series().diff().dropna()
            native_by_param[label] = float(deltas.median().total_seconds() / 60.0)
        else:
            native_by_param[label] = None
        obs_by_param[label] = int(len(valid))
        span_days = (valid.index.max() - valid.index.min()).total_seconds() / 86400
        span_years_by_param[label] = span_days / 365.25
        # Hourly grid over the full period of record for this parameter
        hourly = series.resample("1h").mean()
        full_range = pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h")
        hourly_by_param[label] = hourly.reindex(full_range)

    result["q_estimated_hours_excluded"] = n_estimated_excluded

    # --- Detect open-water season from the TEMPERATURE record ---
    # Temperature is the best observer of ice condition. The detected per-year
    # open-water window is applied to BOTH parameters' completeness.
    temp_hourly = hourly_by_param.get("temp")
    if temp_hourly is None:
        # No temperature -> can't define open-water season; site is unusable
        for label in ("temp", "q"):
            result[f"{label}_has_data"] = (hourly_by_param.get(label) is not None)
            result[f"{label}_n_years"] = 0.0
            result[f"{label}_open_water_pct_missing"] = 100.0
            result[f"{label}_pct_missing_fullspan"] = 100.0
            result[f"{label}_open_water_days_per_year"] = 0.0
            result[f"{label}_native_interval_min"] = None
        result["error"] = "no temperature series; cannot detect open-water season"
        return result

    open_water_mask = detect_open_water_mask(temp_hourly)
    total_open_water_days = float(open_water_mask.sum() / 24.0)

    # --- Combined co-located open-water season (Reading B) ---
    # The usable record is where temperature says ice-free AND both T and Q are
    # actually present. There's no value in an open-water temperature hour with
    # no co-located discharge to pair with it, so completeness and the year
    # count are assessed on this joint mask -- a single co-located criterion
    # rather than separate T and Q checks.
    q_hourly = hourly_by_param.get("q")

    # Align everything to the temperature hourly index (the season reference).
    t_present = temp_hourly.notna()
    if q_hourly is not None:
        q_present_on_t = q_hourly.reindex(temp_hourly.index).notna()
    else:
        q_present_on_t = pd.Series(False, index=temp_hourly.index)

    # Full-span diagnostics (retained for transparency)
    result["temp_pct_missing_fullspan"] = round(float((~t_present).mean() * 100.0), 2)
    if q_hourly is not None:
        result["q_pct_missing_fullspan"] = round(
            float(q_hourly.isna().mean() * 100.0), 2)
    else:
        result["q_pct_missing_fullspan"] = 100.0

    # Within the open-water window: how complete is the CO-LOCATED record?
    # "Expected" hours = open-water hours. "Present" = both T and Q present.
    in_season = open_water_mask
    n_season_hours = int(in_season.sum())
    if n_season_hours == 0:
        result["has_data"] = False
        result["n_years"] = 0.0
        result["colocated_pct_missing"] = 100.0
        result["open_water_days_per_year"] = 0.0
        result["n_colocated_years"] = 0
        result["total_open_water_days"] = round(total_open_water_days, 1)
        # Mirror onto temp_/q_ names so apply_filters still works
        for label in ("temp", "q"):
            result[f"{label}_has_data"] = (hourly_by_param.get(label) is not None)
            result[f"{label}_n_years"] = 0.0
            result[f"{label}_pct_missing"] = 100.0
        return result

    both_present = (t_present & q_present_on_t)
    colocated_present_in_season = both_present & in_season
    # % missing = open-water hours lacking a co-located (T,Q) pair
    colocated_pct_missing = float(
        (in_season.sum() - colocated_present_in_season.sum())
        / in_season.sum() * 100.0)

    # Count distinct years that have ANY co-located open-water data, and
    # average open-water-season length (days/year) over those years.
    colocated_idx = temp_hourly.index[colocated_present_in_season.values]
    if len(colocated_idx) > 0:
        colocated_years = sorted(set(colocated_idx.year))
        n_colocated_years = len(colocated_years)
        ow_days_per_year = (n_season_hours / 24.0) / max(n_colocated_years, 1)
    else:
        n_colocated_years = 0
        ow_days_per_year = 0.0

    # Per-parameter native interval / obs for diagnostics
    for label in ("temp", "q"):
        result[f"{label}_native_interval_min"] = (
            round(native_by_param.get(label), 1)
            if native_by_param.get(label) else None)
        result[f"{label}_n_obs"] = obs_by_param.get(label, 0)
        result[f"{label}_has_data"] = (hourly_by_param.get(label) is not None)

    # Primary co-located metrics
    result["has_data"] = True
    result["colocated_pct_missing"] = round(colocated_pct_missing, 2)
    result["n_colocated_years"] = n_colocated_years
    result["open_water_days_per_year"] = round(ow_days_per_year, 1)
    result["total_open_water_days"] = round(total_open_water_days, 1)

    # Mirror onto the temp_/q_ column names that apply_filters expects, so the
    # pass/fail logic operates on the SINGLE co-located criterion: both
    # parameters share the same co-located completeness and year count.
    for label in ("temp", "q"):
        result[f"{label}_n_years"] = float(n_colocated_years)
        result[f"{label}_pct_missing"] = round(colocated_pct_missing, 2)

    return result


def run_availability_audit(summary_df: pd.DataFrame,
                           checkpoint_path: Path,
                           progress_every: int = 1) -> pd.DataFrame:
    """Probe each site, writing results incrementally to checkpoint_path.

    Resumable: on restart, any site already present in checkpoint_path is
    skipped, so a disconnect/crash only costs the site in flight. Delete the
    checkpoint file to force a full re-probe.
    """
    sites = summary_df["site_no"].astype(str).tolist()

    # Load already-completed sites from the checkpoint, if present.
    done_rows = []
    done_sites = set()
    if checkpoint_path.exists():
        try:
            prev = pd.read_csv(checkpoint_path, dtype={"site_no": str})
            done_rows = prev.to_dict("records")
            done_sites = set(prev["site_no"].astype(str))
            print(f"  Resuming: {len(done_sites)} sites already probed "
                  f"(from {checkpoint_path.name})")
        except Exception as e:
            print(f"  WARNING: could not read checkpoint ({e}); starting fresh",
                  file=sys.stderr)

    remaining = [s for s in sites if s not in done_sites]
    print(f"\nProbing availability for {len(remaining)} of {len(sites)} sites "
          f"({len(done_sites)} skipped)...")
    print("  (slow -- pulls full multi-year IV record per site, throttled)")

    rows = list(done_rows)
    for i, site_no in enumerate(remaining, start=1):
        print(f"  [{i}/{len(remaining)}] {site_no}", flush=True)
        rec = check_site_availability(site_no)
        rows.append(rec)
        # Incremental write after every site so progress survives a disconnect.
        pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
        time.sleep(PER_SITE_DELAY_S)

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Step 3: Filters
# ----------------------------------------------------------------------------

def apply_filters(audit_df: pd.DataFrame,
                  min_years: float, max_pct_missing: float) -> pd.DataFrame:
    """Apply the co-located open-water criterion.

    With Reading B, completeness and year count are a SINGLE co-located figure
    (open-water hours where both T and Q are present), mirrored onto both
    temp_ and q_ columns. So passing reduces to one test on the co-located
    metrics rather than separate T and Q gates.
    """
    df = audit_df.copy()
    has = df.get("has_data", False)
    if hasattr(has, "fillna"):
        has = has.fillna(False)
    n_years = df.get("n_colocated_years", df.get("temp_n_years", 0))
    pct_missing = df.get("colocated_pct_missing", df.get("temp_pct_missing", 100))

    df["passes_all"] = (
        has.astype(bool)
        & (n_years >= min_years)
        & (pct_missing < max_pct_missing))
    return df


# ----------------------------------------------------------------------------
# Step 4: Metadata enrichment
# ----------------------------------------------------------------------------

def enrich_with_metadata(audit_df: pd.DataFrame) -> pd.DataFrame:
    passing = audit_df.loc[audit_df["passes_all"], "site_no"].tolist()
    if not passing:
        return audit_df
    print(f"\nFetching metadata for {len(passing)} passing sites...")
    try:
        meta = nwis.get_record(sites=passing, service="site")
    except Exception as e:
        print(f"  WARNING: metadata fetch failed ({e})", file=sys.stderr)
        return audit_df
    keep = [c for c in ["site_no", "station_nm", "dec_lat_va", "dec_long_va",
                        "alt_va", "drain_area_va", "huc_cd"] if c in meta.columns]
    meta_small = meta[keep].drop_duplicates(subset="site_no")
    return audit_df.merge(meta_small, on="site_no", how="left")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    global OPEN_WATER_TEMP_C
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-years", type=float, default=4.0)
    parser.add_argument("--max-pct-missing", type=float, default=10.0)
    parser.add_argument("--open-water-temp-c", type=float, default=OPEN_WATER_TEMP_C,
                        help="Smoothed daily-mean temp above this = ice-free")
    parser.add_argument("--skip-availability", action="store_true")
    args = parser.parse_args()

    # Allow CLI override of the open-water threshold for sensitivity testing.
    OPEN_WATER_TEMP_C = args.open_water_temp_c

    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = discover_ak_qt_sites()
    raw.to_csv(args.out_dir / "ak_raw_what_sites.csv", index=False)
    print(f"  Wrote {args.out_dir / 'ak_raw_what_sites.csv'}")

    summary = filter_to_qt_iv_sites(raw)
    summary.to_csv(args.out_dir / "ak_candidate_sites.csv", index=False)
    print(f"  Wrote {args.out_dir / 'ak_candidate_sites.csv'}")

    if args.skip_availability:
        print("\nSkipping per-site availability probe (--skip-availability).")
        return

    audit = run_availability_audit(
        summary, checkpoint_path=args.out_dir / "ak_availability_audit.csv")
    audit.to_csv(args.out_dir / "ak_availability_audit.csv", index=False)
    print(f"  Wrote {args.out_dir / 'ak_availability_audit.csv'}")

    audit = apply_filters(audit, args.min_years, args.max_pct_missing)
    n_passing = int(audit["passes_all"].sum())
    print(f"\n{n_passing} of {len(audit)} sites pass thresholds "
          f"(>={args.min_years} yr, <{args.max_pct_missing}% missing on Q and T)")

    audit = enrich_with_metadata(audit)
    audit.to_csv(args.out_dir / "ak_basin_audit_full.csv", index=False)
    selected = audit[audit["passes_all"]].copy()
    selected.to_csv(args.out_dir / "ak_basin_audit_selected.csv", index=False)
    print(f"\nWrote final audit:")
    print(f"  {args.out_dir / 'ak_basin_audit_full.csv'}  ({len(audit)} sites)")
    print(f"  {args.out_dir / 'ak_basin_audit_selected.csv'}  ({n_passing} sites)")

    print(f"\nCo-located open-water breakdown:")
    print(f"  pass (>={args.min_years} co-located open-water yrs, "
          f"<{args.max_pct_missing}% missing): {n_passing}")
    print(f"  fail: {int((~audit['passes_all']).sum())}")
    # Distribution of why sites fail, for tuning thresholds
    if "n_colocated_years" in audit.columns:
        too_few_years = int((audit["n_colocated_years"] < args.min_years).sum())
        print(f"    of which too few co-located years (<{args.min_years}): "
              f"{too_few_years}")
    if "colocated_pct_missing" in audit.columns:
        enough_years = audit[audit.get("n_colocated_years", 0) >= args.min_years]
        too_gappy = int((enough_years.get("colocated_pct_missing", 100)
                         >= args.max_pct_missing).sum())
        print(f"    enough years but too gappy (>={args.max_pct_missing}% "
              f"missing): {too_gappy}")


if __name__ == "__main__":
    main()