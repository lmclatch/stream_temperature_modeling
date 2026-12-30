"""
Download raw sub-daily AKTEMP stream temperature and write one NetCDF per
station in NeuralHydrology generic format.

Mirrors download_ak_data.py exactly in output structure, QC and resumability,
so AKTEMP stations drop into the same NH data directory as the USGS basins:

    coords    : ['date']                  hourly, UTC, tz-naive
    data_vars : ['stream_temperature']    float32
                 (no 'discharge' -- AKTEMP has none)

ENDPOINT: /series/{id}/values returns [{datetime, temp_c}] with ISO-8601
timestamps carrying an explicit Z.

TIMEZONE -- settled, not assumed. The raw timestamps really are UTC, and the
API's own daily aggregation is what proves it. Series 1000 begins
2020-07-09T11:00:00Z and its first daily row reports n_values = 21. Were 11:00
a naive local time, only 13 hourly readings could fall before midnight. 11:00
UTC is 03:00 Alaska daylight time, and 03:00 through 23:00 is exactly 21. The
final day agrees: it ends 14:00Z = 06:00 local, and the daily row reports 7.

So the raw series align with ERA5-Land, which is also UTC, with no conversion.
The DAILY export is binned on Alaska local dates, which is why daily statistics
must be recomputed from these files rather than reused from that export.

This is checked rather than trusted. --verify-tz reports, per station, the
mean solar hour at which stream temperature peaks, computed from longitude.
Physically that must fall in the afternoon: water warms after solar noon and
cools overnight. A station peaking before dawn has shifted timestamps, whatever
its metadata claims, and the column exists so a reviewer can see the check was
made.

QC, inherited from download_ak_data.py:
  - plausibility bounds on temperature, applied per OBSERVATION and BEFORE
    hourly resampling. A sentinel folded into an hourly mean contaminates the
    whole hour; filtered first, it costs one reading. Out-of-range values are
    set to NaN, never clipped -- a sensor reporting -333331 C is not reporting
    a very cold stream, it is reporting nothing.
  - one <id>.nc per station means that station is DONE (resumable)
  - safe write: <id>.nc.tmp then atomic rename, so a killed job never leaves a
    half-file that looks finished
  - a per-station status row appended to a checkpoint CSV

A station's several series (redeployments, replaced loggers) are one record:
they are concatenated, de-duplicated by timestamp keeping the first, and
resampled onto a single continuous hourly index.

Usage:
    python download_aktemp_raw.py \\
        --selected  data/aktemp_audit/aktemp_selected.csv \\
        --catalog   aktemp_catalog_streams_only.csv \\
        --out-dir   /uufs/.../nh_data_ak/time_series_aktemp
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

BASE_URL = "https://u5ozso2814.execute-api.us-west-2.amazonaws.com/api/public"

VAR_T = "stream_temperature"      # must match the USGS netCDFs exactly
TIME_COORD = "date"
OUT_DTYPE = "float32"
ID_PREFIX = "AKTEMP_"             # keeps AKTEMP ids from colliding with
                                  # 8-digit USGS site numbers

# download_ak_data.PLAUSIBLE[PARAM_T]
PLAUSIBLE_T = (-1.0, 35.0)

SLEEP_BETWEEN = 0.25
MAX_RETRIES = 3
RETRY_BACKOFF = 5.0


# ---------------------------------------------------------------- API access

def get_json(url: str, params: dict | None = None, retries: int = MAX_RETRIES):
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=300)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            if attempt == retries:
                raise
            wait = RETRY_BACKOFF * attempt
            print(f"      attempt {attempt}: {exc} -- retry in {wait:.0f}s")
            time.sleep(wait)
    return None


def _values_window(series_id, a: pd.Timestamp | None, b: pd.Timestamp | None):
    """Raw values for one series, optionally restricted to [a, b].

    `start` and `end` are the parameter names the API honours -- confirmed by
    probing: they return a clean 200, while start_date/from/startDate are
    ignored and the full payload is attempted instead.
    """
    params = {}
    if a is not None:
        params["start"] = a.strftime("%Y-%m-%d")
    if b is not None:
        params["end"] = b.strftime("%Y-%m-%d")
    # One retry only. A 502 here is usually deterministic (the response is too
    # large for the gateway), so retrying three times wastes a minute before
    # the split that actually fixes it.
    return get_json(f"{BASE_URL}/series/{series_id}/values", params or None,
                    retries=2)


def _fetch_recursive(series_id, a, b, depth=0, max_depth=6) -> list:
    """Values over [a, b], halving the window whenever the gateway fails.

    Long series exceed the API's response limit and come back 502 rather than
    with a useful error. Series 59, for instance, holds 175,069 records at
    15-minute resolution over seven years and cannot be returned whole. Halving
    until each piece fits costs a few extra requests and recovers the longest
    records in the dataset -- which are the most valuable ones, since they
    carry the most open-water seasons.
    """
    try:
        j = _values_window(series_id, a, b)
        return j or []
    except Exception:
        span_days = (b - a).days if (a is not None and b is not None) else None
        if depth >= max_depth or (span_days is not None and span_days <= 31):
            raise
        mid = a + (b - a) / 2
        print(f"      split {a.date()}..{b.date()} at {mid.date()}")
        return (_fetch_recursive(series_id, a, mid, depth + 1, max_depth)
                + _fetch_recursive(series_id, mid, b, depth + 1, max_depth))


def fetch_series(series_id) -> pd.Series:
    """One series as a tz-naive UTC-indexed temperature Series.

    Tries the whole series in one request, which is fine for most, and falls
    back to recursively halved date windows for the long ones.
    """
    empty = pd.Series(dtype="float64")
    meta = {}
    try:
        meta = get_json(f"{BASE_URL}/series/{series_id}", retries=2) or {}
    except Exception:
        pass
    a = pd.to_datetime(meta.get("start_datetime"), errors="coerce", utc=True)
    b = pd.to_datetime(meta.get("end_datetime"), errors="coerce", utc=True)

    try:
        j = _values_window(series_id, None, None)
    except Exception as exc:
        if pd.isna(a) or pd.isna(b):
            print(f"      series {series_id}: {exc} and no date range to split on")
            raise
        n = meta.get("n_values")
        print(f"      series {series_id}: whole-series request failed "
              f"({type(exc).__name__}); splitting "
              f"{a.date()}..{b.date()}"
              + (f", {n:,} records" if isinstance(n, int) else ""))
        j = _fetch_recursive(series_id, a.tz_localize(None),
                             b.tz_localize(None) + pd.Timedelta(days=1))

    if not j:
        return empty
    d = pd.DataFrame(j)
    if d.empty or "datetime" not in d.columns:
        return empty
    tcol = next((c for c in ("temp_c", "value", "temperature") if c in d.columns),
                None)
    if tcol is None:
        return empty
    idx = pd.to_datetime(d.datetime, errors="coerce", utc=True)
    s = pd.Series(pd.to_numeric(d[tcol], errors="coerce").values, index=idx)
    s = s[s.index.notna()]
    s.index = s.index.tz_localize(None)        # UTC, tz-naive, as USGS files
    # Windows are inclusive at both ends, so adjacent pieces share a boundary
    # timestamp; keep one.
    s = s[~s.index.duplicated(keep="first")]
    return s.sort_index()


# ------------------------------------------------------------------ building

def to_hourly(s: pd.Series, label: str) -> tuple[pd.Series, int]:
    """Plausibility filter, then hourly mean. Returns (series, n_dropped)."""
    if s.empty:
        return s, 0
    lo, hi = PLAUSIBLE_T
    bad = s.notna() & ((s < lo) | (s > hi))
    n_bad = int(bad.sum())
    if n_bad:
        ex = np.unique(s[bad].values)[:5]
        print(f"      [{label}] DROPPING {n_bad} implausible value(s) outside "
              f"[{lo}, {hi}]: {ex}")
        s = s.mask(bad)
    s = s[~s.index.duplicated(keep="first")]
    return s.resample("1h").mean(), n_bad


def solar_peak_hour(hourly: pd.Series, lon: float) -> float:
    """Mean solar hour at which stream temperature peaks.

    Local solar time is UTC plus longitude/15, so this needs no timezone
    database and no metadata -- only the station's longitude. Physically the
    answer must land in the afternoon. A value near dawn or in the small hours
    means the timestamps are shifted, whatever the metadata says.

    Averaged as a circular quantity: the arithmetic mean of 23:00 and 01:00 is
    noon, which would quietly turn a correct station into a suspicious one.
    """
    s = hourly.dropna()
    if len(s) < 24 * 30 or not np.isfinite(lon):
        return np.nan
    day = s.index.normalize()
    n = s.groupby(day).size()
    full = n[n == 24].index
    if len(full) < 10:
        return np.nan
    s = s[day.isin(full)]
    peak_utc = s.groupby(s.index.normalize()).idxmax().dt.hour.values
    solar = (peak_utc + lon / 15.0) % 24
    z = np.exp(1j * 2 * np.pi * solar / 24).mean()
    return float(np.angle(z) * 24 / (2 * np.pi) % 24)


def build_station(station_id, series_ids, lat, lon, out_path: Path) -> dict:
    st = {"station": str(station_id), "basin": f"{ID_PREFIX}{station_id}",
          "status": "", "n_series": len(series_ids), "n_hours": 0,
          "t_valid": 0, "t_implausible": 0, "solar_peak_hour": np.nan,
          "first": "", "last": "", "error": "",
          "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    parts, n_bad, notes = [], 0, []
    for sid in series_ids:
        try:
            s = fetch_series(sid)
        except Exception as exc:
            notes.append(f"{sid}:{type(exc).__name__}")
            time.sleep(SLEEP_BETWEEN)
            continue
        if s.empty:
            notes.append(f"{sid}:empty")
        else:
            parts.append(s)
        time.sleep(SLEEP_BETWEEN)
    if not parts:
        st["status"] = "skip_no_values"
        # Name each series and why, rather than one opaque message. A series
        # that 404s does not exist; one that returns an empty list exists but
        # holds no sub-daily values, which is a different problem with a
        # different fix.
        st["error"] = "no values: " + ", ".join(notes)
        return st
    if notes:
        print(f"      note: {len(notes)} of {len(series_ids)} series "
              f"contributed nothing ({', '.join(notes)})")

    raw = pd.concat(parts).sort_index()
    hourly, n_bad = to_hourly(raw, st["basin"])
    st["t_implausible"] = n_bad
    if hourly.dropna().empty:
        st["status"] = "skip_no_temperature"
        st["error"] = "no usable temperature after QC"
        return st

    full = pd.date_range(hourly.index.min().floor("h"),
                         hourly.index.max().ceil("h"), freq="1h")
    t = hourly.reindex(full)
    st["solar_peak_hour"] = round(solar_peak_hour(t, lon), 2)

    ds = xr.Dataset(
        data_vars={VAR_T: ((TIME_COORD,), t.values.astype(OUT_DTYPE))},
        coords={TIME_COORD: full})
    ds[VAR_T].attrs = {
        "units": "degC", "source": "AKTEMP /series/{id}/values",
        "note": "full record, all hours; open-water season masked downstream",
        "plausible_range": f"[{PLAUSIBLE_T[0]}, {PLAUSIBLE_T[1]}]",
        "n_implausible_dropped": n_bad,
    }
    ds.attrs = {
        "source": "AKTEMP (aktemp.uaa.alaska.edu) public API",
        "aktemp_station_id": str(station_id),
        "aktemp_series_ids": ",".join(str(s) for s in series_ids),
        "latitude": float(lat) if np.isfinite(lat) else "",
        "longitude": float(lon) if np.isfinite(lon) else "",
        "timezone": "UTC (raw /values timestamps are UTC; the API's daily "
                    "export is binned on station-local dates)",
        "created": st["time"],
        "format": "NeuralHydrology generic; ERA5-Land forcings merged separately",
        "qc": "non-numeric -> NaN; physically implausible -> NaN (pre-resample)",
    }

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    ds.to_netcdf(tmp, encoding={VAR_T: {"dtype": OUT_DTYPE}})
    tmp.replace(out_path)

    st.update(status="ok", n_hours=int(len(full)),
              t_valid=int(np.isfinite(t.values).sum()),
              first=str(full[0]), last=str(full[-1]))
    return st


# ---------------------------------------------------------------------- main

CKPT_COLS = ["station", "basin", "status", "n_series", "n_hours", "t_valid",
             "t_implausible", "solar_peak_hour", "first", "last", "error",
             "time"]


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selected", required=True, type=Path,
                   help="aktemp_selected.csv from audit_aktemp.py")
    p.add_argument("--catalog", required=True, type=Path,
                   help="aktemp_catalog_streams_only.csv (station -> series)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--only", nargs="+", default=None, metavar="STATION_ID")
    p.add_argument("--limit", type=int, default=0,
                   help="stop after N stations (for a trial run)")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.checkpoint or (args.out_dir / ".download_aktemp_checkpoint.csv")

    sel = pd.read_csv(args.selected, dtype={"station_id": str})
    cat = pd.read_csv(args.catalog, dtype={"station_id": str, "series_id": str})
    want = set(sel.station_id.astype(str))
    if args.only:
        want &= set(args.only)
    by_station = (cat[cat.station_id.isin(want)]
                  .groupby("station_id").series_id.apply(list).to_dict())
    coords = (sel.set_index("station_id")[["lat", "lon"]]
              if {"lat", "lon"} <= set(sel.columns) else pd.DataFrame())

    stations = sorted(by_station)
    if args.limit:
        stations = stations[: args.limit]
    n_series = sum(len(v) for v in by_station.values())
    print(f"{len(stations)} stations, {n_series} series")
    print(f"out: {args.out_dir}\nckpt: {ckpt}")
    print(f"plausible T: {PLAUSIBLE_T} degC, applied before hourly resampling")
    print("-" * 70, flush=True)

    n_ok = n_skip = n_fail = 0
    for i, station in enumerate(stations, 1):
        out_path = args.out_dir / f"{ID_PREFIX}{station}.nc"
        if out_path.exists() and not args.force:
            print(f"[{i}/{len(stations)}] {station}: exists, skipping")
            n_ok += 1
            continue
        lat = lon = np.nan
        if station in coords.index:
            lat, lon = float(coords.loc[station, "lat"]), float(coords.loc[station, "lon"])
        print(f"[{i}/{len(stations)}] {station}: "
              f"{len(by_station[station])} series...", flush=True)
        try:
            st = build_station(station, by_station[station], lat, lon, out_path)
        except Exception:
            st = {c: "" for c in CKPT_COLS}
            st.update(station=str(station), basin=f"{ID_PREFIX}{station}",
                      status="exception",
                      error=traceback.format_exc().splitlines()[-1],
                      time=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            print(f"      EXCEPTION: {st['error']}")

        pd.DataFrame([st], columns=CKPT_COLS).to_csv(
            ckpt, mode="a", header=not ckpt.exists(), index=False)
        if st["status"] == "ok":
            n_ok += 1
            print(f"      OK: {st['n_hours']} hrs, {st['t_valid']} valid"
                  + (f", {st['t_implausible']} implausible dropped"
                     if st["t_implausible"] else "")
                  + (f", peak at solar {st['solar_peak_hour']:.1f} h"
                     if np.isfinite(st["solar_peak_hour"]) else ""))
        elif str(st["status"]).startswith("skip"):
            n_skip += 1
            print(f"      SKIP: {st['error']}")
        else:
            n_fail += 1

    print("-" * 70)
    print(f"DONE. ok={n_ok} skipped={n_skip} failed={n_fail}")

    if ckpt.exists():
        c = pd.read_csv(ckpt)
        sp = pd.to_numeric(c.get("solar_peak_hour"), errors="coerce").dropna()
        if len(sp):
            z = np.exp(1j * 2 * np.pi * sp / 24).mean()
            mean_h = float(np.angle(z) * 24 / (2 * np.pi) % 24)
            odd = int(((sp < 10) | (sp > 22)).sum())
            print(f"""
TIMEZONE CHECK -- solar hour of the daily temperature maximum
  mean across {len(sp)} stations: {mean_h:.1f} h solar time
  stations peaking outside 10:00-22:00 solar: {odd}

  Physically the peak must fall in the afternoon, a few hours after solar
  noon. A mean near 15-18 h confirms the timestamps are UTC and align with
  ERA5-Land. A mean near 0-6 h would mean a whole-dataset offset; a handful
  of odd stations means those providers, not the dataset.""")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())