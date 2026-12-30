"""
Download full-record instantaneous discharge (00060) and stream temperature
(00010) from USGS NWIS for the selected Alaska basins, resample to hourly mean,
and write one NetCDF per basin in NeuralHydrology *generic* format.

Output structure EXACTLY mirrors the existing CONUS netCDFs so the AK files drop
straight into a config mirroring CONUS v2:
    coords     : ['date']                 (single hourly DatetimeIndex)
    data_vars  : ['discharge', 'stream_temperature']   (float32)
ERA5-Land forcings are NOT downloaded here -- they are merged in later from the
separate ERA5 pipeline. The 14 met vars present in the CONUS files
(dewpoint_temperature_2m ... potential_evaporation) are intentionally absent.

Design decisions (locked, from project handoff):
  - FULL RECORD, ALL HOURS. We do NOT trim or flag the open-water season here;
    the season mask is applied later at NH-config time by NaN-ing the
    stream_temperature target outside open-water. (Flagged downstream.)
  - Estimated values EXCLUDED on BOTH discharge and temperature (user choice,
    symmetric): any hour whose 00060 or 00010 qualifier carries the lowercase
    'e' (estimated) token is set to NaN. Provisional 'P' and approved 'A' are
    kept. 'Ice' -> NaN is already handled by dataretrieval upstream; we also
    NaN any remaining non-numeric values. Strict match: 'e', 'P e', 'A e'
    (whitespace-token), not colon-joined forms.
  - PHYSICAL PLAUSIBILITY FILTER on both variables (see PLAUSIBLE below). USGS
    non-numeric codes become NaN via to_numeric and estimated values are handled
    by qualifier, but a NUMERIC out-of-range sentinel passes both checks. Basin
    15236900 carried a single stream_temperature of -333331.69 all the way into
    training, producing an MSE loss of ~2e5 instead of ~0.04 and a test RMSE of
    4461 C for that basin -- while corrupting the gradients of every basin
    sharing its training batches. Filtering at ingest means time_series_pre and
    everything derived from it are clean by construction.
  - Q and T are NaN'd independently, then aligned on a single continuous hourly
    'date' index spanning the full joint record.

Resumability:
  - One <basin_id>.nc per basin in the output dir == that basin is DONE.
  - A per-basin status line is appended to a checkpoint CSV so a preempted
    granite job resumes by skipping completed basins.
  - Safe-write: each basin is written to <basin_id>.nc.tmp then atomically
    renamed, so a kill mid-write never leaves a half-file that looks "done".

Usage:
    python download_ak_data.py \
        --basin-csv  alaska/data/ak_basin_audit_selected.csv \
        --out-dir    /uufs/chpc.utah.edu/common/home/johnsonrc-group2/hourly_streamtemp/nh_data_ak/time_series \
        --start      1980-01-01 \
        --end        2025-12-31

USGS dataretrieval notes (hard-won):
  - get_iv(...) returns a (DataFrame, metadata) TUPLE and REQUIRES explicit
    start/end (without them it returns only the latest observation).
  - Value columns are named '<param>_<ts_id>' (commonly '00060', '00060_<id>');
    qualifier columns are the same name + '_cd'. We resolve them robustly below.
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
import xarray as xr

try:
    from dataretrieval import nwis
except ImportError:
    print("ERROR: dataretrieval not installed. In torch310env:\n"
          "    pip install dataretrieval", file=sys.stderr)
    sys.exit(1)


# ----------------------------------------------------------------------------
# Constants -- variable names MUST match the CONUS netCDFs exactly
# ----------------------------------------------------------------------------
PARAM_Q = "00060"   # Discharge, cfs
PARAM_T = "00010"   # Water temperature, deg C

VAR_Q = "discharge"            # CONUS data_var name
VAR_T = "stream_temperature"   # CONUS data_var name
TIME_COORD = "date"            # CONUS coord name
OUT_DTYPE = "float32"          # CONUS dtype

# User choice: drop estimated values symmetrically on BOTH discharge and
# temperature (stricter than the handoff's "Q only" default).
DROP_ESTIMATED_T = True         # symmetric: estimated T also NaN'd
ESTIMATED_FLAG = "e"            # USGS lowercase 'e' = estimated

# ---- physical plausibility bounds -------------------------------------------
# Applied per OBSERVATION, before hourly resampling. Order matters: a sentinel
# folded into an hourly mean would contaminate the entire hour, whereas
# filtering first discards only the single bad reading.
#
# Out-of-range values are set to NaN, NOT clipped. A sensor reporting -333331 C
# is not reporting a very cold stream; it is reporting nothing. Clipping would
# invent an observation that was never made and would look plausible forever.
#
# Bounds are deliberately loose. Alaska open-water streams run roughly 0-25 C;
# the lower bound allows slightly sub-zero for supercooled water and sensor
# noise near freezing, and the upper bound sits far above anything physical
# here. This catches sentinels and gross sensor failure only -- it can never
# clip a real warm-season extreme, which matters because thermal maxima are
# scientifically the most interesting part of the record.
PLAUSIBLE = {
    PARAM_T: (-1.0, 35.0),      # deg C
    PARAM_Q: (0.0, None),       # cfs; negative discharge is non-physical here
}

# Side channel so build_basin_netcdf can report per-variable drop counts in the
# checkpoint without changing _to_hourly_series' return signature.
_FILTER_COUNTS: dict[str, int] = {}

# Politeness / robustness for NWIS
SLEEP_BETWEEN_BASINS = 1.0     # seconds
MAX_RETRIES = 3
RETRY_BACKOFF = 5.0            # seconds, multiplied by attempt number


# ----------------------------------------------------------------------------
# Qualifier handling
# ----------------------------------------------------------------------------
def _is_estimated(qual) -> bool:
    """True if a USGS qualifier carries the 'e' (estimated) token.

    STRICT match (user choice): we recognize the space-separated form only,
    e.g. 'e', 'P e', 'A e'. We tokenize on WHITESPACE and require an exact
    lowercase 'e' element. This deliberately does NOT match colon-joined
    forms like 'A:e', and never fires on the 'e' inside 'Ice'.
    """
    if qual is None:
        return False
    if isinstance(qual, float) and np.isnan(qual):
        return False
    s = str(qual)
    tokens = s.split()  # whitespace only -> strict 'P e' / 'A e' style
    return any(tok == ESTIMATED_FLAG for tok in tokens)


def _resolve_columns(df: pd.DataFrame, param: str):
    """Return (value_col, qualifier_col_or_None) for a given USGS param code.

    get_iv names value columns '<param>' or '<param>_<ts_id>' and qualifier
    columns '<value_col>_cd'. There can be multiple time series per param
    (different sub-locations / methods); we take the first value column that
    actually contains some non-null numeric data.
    """
    # candidate value columns: start with param, are not the _cd qualifier cols
    val_candidates = [
        c for c in df.columns
        if c == param or (c.startswith(param + "_") and not c.endswith("_cd"))
    ]
    # prefer a column with actual data
    val_col = None
    for c in val_candidates:
        if df[c].notna().any():
            val_col = c
            break
    if val_col is None and val_candidates:
        val_col = val_candidates[0]  # all-NaN but exists; downstream handles it
    if val_col is None:
        return None, None

    qual_col = val_col + "_cd"
    if qual_col not in df.columns:
        qual_col = None
    return val_col, qual_col


# ----------------------------------------------------------------------------
# NWIS fetch
# ----------------------------------------------------------------------------
def _get_iv_with_retry(site: str, param: str, start: str, end: str):
    """Call nwis.get_iv with explicit dates and retries. Returns a DataFrame
    (possibly empty) indexed by a tz-aware DatetimeIndex, or None on hard fail.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            res = nwis.get_iv(
                sites=site,
                parameterCd=param,
                start=start,
                end=end,
            )
            # get_iv returns (df, metadata)
            df = res[0] if isinstance(res, tuple) else res
            if df is None:
                return pd.DataFrame()
            return df
        except Exception as exc:  # NWIS hiccups, empty-record exceptions, etc.
            msg = str(exc)
            # An empty record for one param is normal -> treat as no data.
            if "No sites found" in msg or "No data" in msg:
                return pd.DataFrame()
            if attempt == MAX_RETRIES:
                print(f"    [{param}] FAILED after {MAX_RETRIES} attempts: {msg}")
                return None
            wait = RETRY_BACKOFF * attempt
            print(f"    [{param}] attempt {attempt} error: {msg} -- retry in {wait:.0f}s")
            time.sleep(wait)
    return None


def _to_hourly_series(df: pd.DataFrame, param: str, drop_estimated: bool,
                      label: str) -> pd.Series | None:
    """Extract one param from a get_iv DataFrame, NaN estimated and implausible
    values, and return an hourly-mean Series with a tz-naive (UTC)
    DatetimeIndex.

    Returns None if the param column is absent; empty Series if present-but-empty.
    Records the number of implausible values dropped in _FILTER_COUNTS[label].
    """
    _FILTER_COUNTS[label] = 0

    if df is None or df.empty:
        return pd.Series(dtype="float64")

    val_col, qual_col = _resolve_columns(df, param)
    if val_col is None:
        return None

    s = pd.to_numeric(df[val_col], errors="coerce")  # non-numeric (incl Ice) -> NaN

    if drop_estimated and qual_col is not None:
        est_mask = df[qual_col].map(_is_estimated)
        n_est = int(est_mask.sum())
        if n_est:
            print(f"    [{label}] NaN-ing {n_est} estimated values")
        s = s.mask(est_mask.values)
    elif drop_estimated and qual_col is None:
        print(f"    [{label}] WARNING: no qualifier column found; cannot drop estimated")

    # ---- physical plausibility, BEFORE resampling (see PLAUSIBLE above) ----
    lo, hi = PLAUSIBLE.get(param, (None, None))
    if lo is not None or hi is not None:
        implausible = pd.Series(False, index=s.index)
        if lo is not None:
            implausible |= (s < lo)
        if hi is not None:
            implausible |= (s > hi)
        implausible &= s.notna()          # NaN is not "implausible", just absent
        n_bad = int(implausible.sum())
        _FILTER_COUNTS[label] = n_bad
        if n_bad:
            examples = np.unique(s[implausible].values)[:5]
            print(f"    [{label}] DROPPING {n_bad} IMPLAUSIBLE value(s) outside "
                  f"[{lo}, {hi}]: {examples}")
            s = s.mask(implausible)

    # index -> tz-naive UTC, then hourly mean
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    s.index = idx
    s = s[~s.index.duplicated(keep="first")].sort_index()
    hourly = s.resample("1h").mean()
    return hourly


# ----------------------------------------------------------------------------
# Per-basin build
# ----------------------------------------------------------------------------
def build_basin_netcdf(site: str, start: str, end: str, out_path: Path) -> dict:
    """Download Q+T for one site, build the NH-generic netCDF, write atomically.
    Returns a status dict for the checkpoint log.
    """
    status = {
        "basin": site, "status": "", "n_hours": 0,
        "q_valid": 0, "t_valid": 0,
        "q_implausible": 0, "t_implausible": 0,
        "error": "",
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # --- discharge ---
    df_q = _get_iv_with_retry(site, PARAM_Q, start, end)
    if df_q is None:
        status["status"] = "fail_fetch_q"
        status["error"] = "Q fetch failed after retries"
        return status
    q_hourly = _to_hourly_series(df_q, PARAM_Q, drop_estimated=True, label="Q")
    status["q_implausible"] = _FILTER_COUNTS.get("Q", 0)

    # --- temperature (target) ---
    df_t = _get_iv_with_retry(site, PARAM_T, start, end)
    if df_t is None:
        status["status"] = "fail_fetch_t"
        status["error"] = "T fetch failed after retries"
        return status
    t_hourly = _to_hourly_series(df_t, PARAM_T, drop_estimated=DROP_ESTIMATED_T, label="T")
    status["t_implausible"] = _FILTER_COUNTS.get("T", 0)

    if t_hourly is None or t_hourly.dropna().empty:
        # Temperature is the target; a basin with no usable T is unusable.
        status["status"] = "skip_no_temperature"
        status["error"] = "no usable stream_temperature in record"
        return status
    if q_hourly is None:
        q_hourly = pd.Series(dtype="float64")

    # --- align on a single continuous hourly index over the joint span ---
    have = [s for s in (q_hourly, t_hourly) if s is not None and not s.empty]
    first = min(s.index.min() for s in have)
    last = max(s.index.max() for s in have)
    full_idx = pd.date_range(first.floor("h"), last.ceil("h"), freq="1h")

    q_al = q_hourly.reindex(full_idx) if not q_hourly.empty else pd.Series(np.nan, index=full_idx)
    t_al = t_hourly.reindex(full_idx)

    ds = xr.Dataset(
        data_vars={
            VAR_Q: ((TIME_COORD,), q_al.values.astype(OUT_DTYPE)),
            VAR_T: ((TIME_COORD,), t_al.values.astype(OUT_DTYPE)),
        },
        coords={TIME_COORD: full_idx},
    )
    ds[VAR_Q].attrs = {
        "units": "cubic_feet_per_second", "usgs_param": PARAM_Q,
        "note": "estimated (e-flagged) values set to NaN",
        "plausible_range": f"[{PLAUSIBLE[PARAM_Q][0]}, {PLAUSIBLE[PARAM_Q][1]}]",
        "n_implausible_dropped": status["q_implausible"],
    }
    ds[VAR_T].attrs = {
        "units": "degC", "usgs_param": PARAM_T,
        "note": "estimated (e-flagged) values set to NaN; full record, "
                "open-water season masked downstream in NH config",
        "plausible_range": f"[{PLAUSIBLE[PARAM_T][0]}, {PLAUSIBLE[PARAM_T][1]}]",
        "n_implausible_dropped": status["t_implausible"],
    }
    ds.attrs = {
        "source": "USGS NWIS instantaneous values via dataretrieval.get_iv",
        "site_no": site,
        "created": status["time"],
        "format": "NeuralHydrology generic; ERA5-Land forcings merged separately",
        "qc": "non-numeric -> NaN; e-flagged estimated -> NaN; "
              "physically implausible -> NaN (pre-resample)",
    }

    # --- atomic write ---
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    enc = {VAR_Q: {"dtype": OUT_DTYPE}, VAR_T: {"dtype": OUT_DTYPE}}
    ds.to_netcdf(tmp, encoding=enc)
    tmp.replace(out_path)

    status["status"] = "ok"
    status["n_hours"] = int(len(full_idx))
    status["q_valid"] = int(np.isfinite(q_al.values).sum())
    status["t_valid"] = int(np.isfinite(t_al.values).sum())
    return status


# ----------------------------------------------------------------------------
# Checkpoint
# ----------------------------------------------------------------------------
CKPT_COLS = ["basin", "status", "n_hours", "q_valid", "t_valid",
             "q_implausible", "t_implausible", "error", "time"]


def append_checkpoint(ckpt_path: Path, status: dict) -> None:
    header = not ckpt_path.exists()
    pd.DataFrame([status], columns=CKPT_COLS).to_csv(
        ckpt_path, mode="a", header=header, index=False
    )


def _extract_site_ids(csv_path: Path) -> list[str]:
    """Pull a clean, zero-padded list of USGS site ids from a CSV, robustly
    finding the id column. Shared by --basin-csv and --restrict-to."""
    df = pd.read_csv(csv_path, dtype=str)
    # find the basin/site id column robustly
    for cand in ("basin", "basin_id", "site_no", "site", "gauge_id", "STAID"):
        if cand in df.columns:
            col = cand
            break
    else:
        col = df.columns[0]
        print(f"WARNING ({csv_path.name}): no obvious id column; using first column '{col}'")
    sites = (
        df[col].astype(str).str.strip()
        .str.replace(r"\.0$", "", regex=True)   # guard against float-cast ids
        .str.replace(r"^[a-zA-Z]+_", "", regex=True)  # strip Caravan 'alaska_' prefix
    )
    # USGS site numbers are zero-padded; common widths are 8 (and 15 for some AK)
    sites = sites.apply(lambda s: s.zfill(8) if s.isdigit() and len(s) < 8 else s)
    return sites.dropna().unique().tolist()


def load_basin_list(csv_path: Path, restrict_to: Path | None = None) -> list[str]:
    sites = _extract_site_ids(csv_path)
    if restrict_to is not None:
        keep = set(_extract_site_ids(restrict_to))
        before = len(sites)
        sites = [s for s in sites if s in keep]
        print(f"--restrict-to {restrict_to.name}: kept {len(sites)} of {before} "
              f"basins present in the restrict list")
        dropped = before - len(sites)
        if dropped:
            print(f"  ({dropped} basins in --basin-csv are NOT in --restrict-to "
                  f"and will be skipped)")
    return sites


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin-csv", required=True, type=Path,
                   help="CSV of selected AK basins (e.g. ak_basin_audit_selected.csv)")
    p.add_argument("--out-dir", required=True, type=Path,
                   help="Output dir for per-basin <id>.nc (NH time_series dir)")
    p.add_argument("--start", default="1980-01-01", help="Record start (YYYY-MM-DD)")
    p.add_argument("--end", default="2025-12-31", help="Record end (YYYY-MM-DD)")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Checkpoint CSV (default: <out-dir>/.download_ak_checkpoint.csv)")
    p.add_argument("--force", action="store_true",
                   help="Re-download basins even if <id>.nc already exists")
    p.add_argument("--restrict-to", type=Path, default=None,
                   help="Optional CSV (e.g. attributes_ak.csv): download only "
                        "basins present in BOTH --basin-csv and this file. "
                        "Use to scope the download to the 32 Caravan-covered "
                        "basins; omit to download all basins in --basin-csv.")
    p.add_argument("--only", nargs="+", default=None, metavar="SITE",
                   help="Download only these site ids (space separated). "
                        "Use with --force to re-fetch a single basin, e.g. "
                        "--only 15236900 --force")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.checkpoint or (args.out_dir / ".download_ak_checkpoint.csv")

    sites = load_basin_list(args.basin_csv, restrict_to=args.restrict_to)
    if args.only:
        want = {s.zfill(8) if s.isdigit() and len(s) < 8 else s for s in args.only}
        before = len(sites)
        sites = [s for s in sites if s in want]
        print(f"--only: kept {len(sites)} of {before} basins {sorted(sites)}")
        missing = want - set(sites)
        if missing:
            print(f"  WARNING: requested but not in basin list: {sorted(missing)}")

    print(f"Loaded {len(sites)} basins from {args.basin_csv}"
          + (f" (restricted to {args.restrict_to.name})" if args.restrict_to else ""))
    print(f"Output dir: {args.out_dir}")
    print(f"Checkpoint: {ckpt}")
    print(f"Record window: {args.start} -> {args.end}")
    print(f"Vars: {VAR_Q!r}, {VAR_T!r}; coord {TIME_COORD!r}; dtype {OUT_DTYPE}")
    print(f"Drop estimated Q: True | Drop estimated T: {DROP_ESTIMATED_T}")
    print(f"Plausible T: {PLAUSIBLE[PARAM_T]} degC | "
          f"Plausible Q: {PLAUSIBLE[PARAM_Q]} cfs")
    print("-" * 70, flush=True)

    n_done = n_skip = n_fail = 0
    total_implausible = 0
    for i, site in enumerate(sites, 1):
        out_path = args.out_dir / f"{site}.nc"
        if out_path.exists() and not args.force:
            print(f"[{i}/{len(sites)}] {site}: exists, skipping (resume)")
            n_done += 1
            continue

        print(f"[{i}/{len(sites)}] {site}: downloading...", flush=True)
        try:
            status = build_basin_netcdf(site, args.start, args.end, out_path)
        except Exception:
            status = {
                "basin": site, "status": "exception", "n_hours": 0,
                "q_valid": 0, "t_valid": 0,
                "q_implausible": 0, "t_implausible": 0,
                "error": traceback.format_exc().splitlines()[-1],
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            print(f"    EXCEPTION: {status['error']}")

        append_checkpoint(ckpt, status)
        total_implausible += status.get("q_implausible", 0) + status.get("t_implausible", 0)
        st = status["status"]
        if st == "ok":
            n_done += 1
            msg = (f"    OK: {status['n_hours']} hrs | "
                   f"Q valid {status['q_valid']} | T valid {status['t_valid']}")
            if status["q_implausible"] or status["t_implausible"]:
                msg += (f" | IMPLAUSIBLE DROPPED Q={status['q_implausible']} "
                        f"T={status['t_implausible']}")
            print(msg)
        elif st.startswith("skip"):
            n_skip += 1
            print(f"    SKIP: {status['error']}")
        else:
            n_fail += 1

        time.sleep(SLEEP_BETWEEN_BASINS)

    print("-" * 70)
    print(f"DONE. ok/exist={n_done}  skipped={n_skip}  failed={n_fail}  "
          f"total={len(sites)}")
    if total_implausible:
        print(f"NOTE: {total_implausible} physically implausible observation(s) "
              f"dropped across all basins -- see the q_implausible / "
              f"t_implausible columns in {ckpt}")
    print(f"Checkpoint written to {ckpt}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
    