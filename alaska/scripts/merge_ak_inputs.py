"""
Merge per-basin ERA5-Land forcing files with the Q+T files into the final
NeuralHydrology input netCDFs for the Alaska stream-temperature model.

Inputs (per basin <site>):
    <era5-dir>/<site>.nc   -> ERA5 forcing vars (CONUS CF names), coord 'date'
    <qt-dir>/<site>.nc     -> 'discharge' + 'stream_temperature', coord 'date'

Output (per basin):
    <out-dir>/<site>.nc    -> all forcing vars + discharge + stream_temperature,
                              on a single shared hourly 'date' index.

Both source dirs are left intact. Only basins present in BOTH dirs (and, if
given, in --basins-csv) are merged.

Alignment: the two datasets are joined on the UNION of their 'date' indices and
reindexed onto a continuous hourly range spanning the overlap-or-union. Default
is the INTERSECTION of the two records (only hours where forcing exists), since
the LSTM needs forcings at every input step; stream_temperature/discharge may be
NaN within that span and NH handles it. Use --union to keep the full union
instead (forcing-NaN hours then exist, which NH will mask out).

Usage:
    python merge_ak_inputs.py \
        --era5-dir /uufs/.../nh_data_ak/era5_forcing \
        --qt-dir   /uufs/.../nh_data_ak/time_series \
        --out-dir  /uufs/.../nh_data_ak/merged \
        [--basins-csv /uufs/.../ak_basins_talk_25.csv] \
        [--union]
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

TIME_COORD = "date"
OUT_DTYPE = "float32"
QT_VARS = ["discharge", "stream_temperature"]


def _site_ids_from_csv(csv_path: Path) -> set[str]:
    df = pd.read_csv(csv_path, dtype=str)
    for c in ("site_no", "basin", "basin_id", "gauge_id"):
        if c in df.columns:
            col = c; break
    else:
        col = df.columns[0]
    s = (df[col].astype(str).str.strip()
         .str.replace(r"\.0$", "", regex=True)
         .str.replace(r"^[a-zA-Z]+_", "", regex=True))
    s = s.apply(lambda x: x.zfill(8) if x.isdigit() and len(x) < 8 else x)
    return set(s.dropna())


def merge_basin(site: str, era5_dir: Path, qt_dir: Path, out_dir: Path,
                use_union: bool) -> dict:
    status = {"site": site, "status": "", "n_hours": 0, "n_vars": 0,
              "q_valid": 0, "t_valid": 0, "error": "",
              "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    f_era5 = era5_dir / f"{site}.nc"
    f_qt = qt_dir / f"{site}.nc"
    if not f_era5.exists():
        status["status"] = "skip_no_era5"; return status
    if not f_qt.exists():
        status["status"] = "skip_no_qt"; return status

    ds_e = xr.open_dataset(f_era5)
    ds_q = xr.open_dataset(f_qt)

    # both use 'date'; build the target index
    ie = pd.DatetimeIndex(ds_e[TIME_COORD].values)
    iq = pd.DatetimeIndex(ds_q[TIME_COORD].values)
    if use_union:
        lo, hi = min(ie.min(), iq.min()), max(ie.max(), iq.max())
    else:
        # intersection span: forcing must exist at every step
        lo, hi = max(ie.min(), iq.min()), min(ie.max(), iq.max())
    if hi <= lo:
        status["status"] = "fail_no_overlap"
        status["error"] = f"era5 {ie.min()}..{ie.max()} vs qt {iq.min()}..{iq.max()}"
        ds_e.close(); ds_q.close(); return status

    full = pd.date_range(lo.floor("h"), hi.ceil("h"), freq="1h")

    data_vars = {}
    # forcing vars
    for v in ds_e.data_vars:
        s = pd.Series(ds_e[v].values, index=ie).reindex(full)
        data_vars[v] = ((TIME_COORD,), s.values.astype(OUT_DTYPE))
    # Q + T
    for v in QT_VARS:
        if v in ds_q.data_vars:
            s = pd.Series(ds_q[v].values, index=iq).reindex(full)
            data_vars[v] = ((TIME_COORD,), s.values.astype(OUT_DTYPE))

    ds_out = xr.Dataset(data_vars=data_vars, coords={TIME_COORD: full})
    ds_out.attrs = {
        "site_no": site,
        "created": status["time"],
        "merge_mode": "union" if use_union else "intersection",
        "note": "ERA5 forcing + USGS Q/T merged for NeuralHydrology",
    }

    out_path = out_dir / f"{site}.nc"
    tmp = out_path.with_suffix(".nc.tmp")
    ds_out.to_netcdf(tmp, encoding={v: {"dtype": OUT_DTYPE} for v in data_vars})
    tmp.replace(out_path)

    status.update(
        status="ok", n_hours=len(full), n_vars=len(data_vars),
        q_valid=int(np.isfinite(data_vars.get("discharge", ((),
                    np.array([])))[1]).sum()) if "discharge" in data_vars else 0,
        t_valid=int(np.isfinite(data_vars["stream_temperature"][1]).sum())
                    if "stream_temperature" in data_vars else 0,
    )
    ds_e.close(); ds_q.close()
    return status


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--era5-dir", required=True, type=Path)
    p.add_argument("--qt-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--basins-csv", type=Path, default=None,
                   help="optional: restrict to these basins (e.g. talk 25)")
    p.add_argument("--union", action="store_true",
                   help="keep union of date ranges (default: intersection)")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / ".merge_checkpoint.csv"

    # sites present in both source dirs
    era5_sites = {f.stem for f in args.era5_dir.glob("*.nc")}
    qt_sites = {f.stem for f in args.qt_dir.glob("*.nc")}
    sites = era5_sites & qt_sites
    if args.basins_csv:
        sites &= _site_ids_from_csv(args.basins_csv)
    sites = sorted(sites)

    print(f"ERA5 basins: {len(era5_sites)} | Q+T basins: {len(qt_sites)} "
          f"| merging: {len(sites)}")
    print(f"mode: {'union' if args.union else 'intersection'} | out: {args.out_dir}")

    n_ok = n_skip = n_fail = 0
    for i, site in enumerate(sites, 1):
        out_path = args.out_dir / f"{site}.nc"
        if out_path.exists():
            print(f"[{i}/{len(sites)}] {site}: exists, skip"); n_ok += 1; continue
        try:
            st = merge_basin(site, args.era5_dir, args.qt_dir, args.out_dir, args.union)
        except Exception:
            st = {"site": site, "status": "exception", "n_hours": 0, "n_vars": 0,
                  "q_valid": 0, "t_valid": 0,
                  "error": traceback.format_exc().splitlines()[-1],
                  "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        pd.DataFrame([st]).to_csv(ckpt, mode="a", header=not ckpt.exists(), index=False)
        s = st["status"]
        if s == "ok":
            n_ok += 1
            print(f"[{i}/{len(sites)}] {site}: OK {st['n_hours']} hrs, "
                  f"{st['n_vars']} vars | Q {st['q_valid']} | T {st['t_valid']}")
        elif s.startswith("skip"):
            n_skip += 1; print(f"[{i}/{len(sites)}] {site}: {s}")
        else:
            n_fail += 1; print(f"[{i}/{len(sites)}] {site}: {s} -- {st['error']}")

    print(f"DONE. ok={n_ok} skip={n_skip} fail={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())