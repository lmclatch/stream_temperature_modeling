"""
Aggregate raw CDS ERA5-Land gridded forcings to per-basin hourly time series for
the Alaska stream-temperature LSTM, matching the CONUS forcing schema.

PIPELINE (per basin):
  1. Load the basin's drainage polygon (USGS-delineated, AK Albers).
  2. For each ERA5-Land variable, open all monthly CDS tiles, area-weighted-mean
     the grid cells over the basin polygon -> one hourly series per variable.
  3. Concatenate months into a continuous hourly series (1980-01 .. 2023-08).
  4. Rename CDS short/long names to the CONUS CF names.
  5. De-accumulate the daily-accumulated fields (precip, net solar, net thermal,
     potential evaporation) using the SAME recipe verified on CONUS:
       per-hour increment = value(H) - value(H-1); at the 00 UTC reset the raw
       value is the increment; clip tiny negatives on non-negative fields.
  6. Write per-basin <site>.nc with coord 'date' and the CONUS variable names.

This produces ERA5 forcing files. They are MERGED with the Q+T netCDFs
(separately downloaded) in a later step to form the final NH input files.

CRS: USGS boundaries are AK Albers (EPSG:3338-like); ERA5 grid is lat/lon
(EPSG:4326). We reproject the basin polygon to the grid CRS (4326) and do the
overlap there, computing weights from each cell's fractional area inside the
basin (areas measured in an equal-area projection for correctness).

Variable map (CDS file-stem -> CONUS CF name). Vars not in this map are skipped.
Accumulated vars are de-accumulated; others are instantaneous (mean is fine).

Usage:
    python aggregate_ak_era5.py \
        --era5-dir   /uufs/.../alaska_forcing/era5_cds \
        --basins-gpkg /uufs/.../alaska_spatial/ak_basins_talk_25.gpkg \
        --out-dir    /uufs/.../hourly_streamtemp/nh_data_ak/era5_forcing \
        [--site SITE]   # optional: process one basin (for smoke test)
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
import geopandas as gpd

# ---------------------------------------------------------------------------
# CDS file-stem -> CONUS CF variable name
# (file stems are like 'era5land_total_precipitation_1980_01.nc'; we strip the
#  _YYYY_MM and match the stem prefix below)
# ---------------------------------------------------------------------------
CDS_TO_CONUS = {
    "era5land_2m_dewpoint_temperature":        "dewpoint_temperature_2m",
    "era5land_2m_temperature":                 "temperature_2m",
    "era5land_surface_net_solar_radiation":    "surface_net_solar_radiation",
    "era5land_surface_net_thermal_radiation":  "surface_net_thermal_radiation",
    "era5land_10m_u_component_of_wind":        "u_component_of_wind_10m",
    "era5land_10m_v_component_of_wind":        "v_component_of_wind_10m",
    "era5land_surface_pressure":               "surface_pressure",
    "era5land_total_precipitation":            "total_precipitation",
    "era5land_snow_depth_water_equivalent":    "snow_depth_water_equivalent",
    "era5land_potential_evaporation":          "potential_evaporation",
    # present in AK download but NOT used by the CONUS model -> aggregated but
    # easy to drop at config time; keep so they're available if wanted:
    "era5land_snow_cover":                     "snow_cover",
    "era5land_snowfall":                       "snowfall",
}

# In-file variable short names CDS uses inside each netCDF (resolved robustly,
# but this is the expected single data_var per file).
CDS_INFILE_SHORTNAME = {
    "era5land_2m_dewpoint_temperature":        "d2m",
    "era5land_2m_temperature":                 "t2m",
    "era5land_surface_net_solar_radiation":    "ssr",
    "era5land_surface_net_thermal_radiation":  "str",
    "era5land_10m_u_component_of_wind":        "u10",
    "era5land_10m_v_component_of_wind":        "v10",
    "era5land_surface_pressure":               "sp",
    "era5land_total_precipitation":            "tp",
    "era5land_snow_depth_water_equivalent":    "sd",
    "era5land_potential_evaporation":          "pev",
    "era5land_snow_cover":                     "snowc",
    "era5land_snowfall":                       "sf",
}

# Daily-accumulated ERA5-Land fields (need de-accumulation), split by sign.
ACCUM_NONNEG = {"total_precipitation", "surface_net_solar_radiation"}
ACCUM_SIGNED = {"surface_net_thermal_radiation", "potential_evaporation"}
ACCUM_ALL = ACCUM_NONNEG | ACCUM_SIGNED

TIME_COORD = "date"          # CONUS coord name
OUT_DTYPE = "float32"

# Equal-area CRS for honest area weights (Alaska Albers).
EQUAL_AREA_CRS = "EPSG:3338"
GRID_CRS = "EPSG:4326"


# ---------------------------------------------------------------------------
# De-accumulation (CONUS-verified recipe)
# ---------------------------------------------------------------------------
def deaccumulate(arr: np.ndarray, hours: np.ndarray, clip_negative: bool) -> np.ndarray:
    """value(H)-value(H-1); at 00 UTC reset the raw value IS the increment."""
    out = np.empty_like(arr, dtype="float64")
    out[0] = arr[0]
    out[1:] = np.diff(arr)
    reset = (hours[1:] == 0)            # CDS accumulates from 00 UTC; reset at 00
    out[1:][reset] = arr[1:][reset]
    if clip_negative:
        out = np.where(out < 0, 0.0, out)
    return out


# ---------------------------------------------------------------------------
# Spatial: build area weights of grid cells vs a basin polygon
# ---------------------------------------------------------------------------
def build_cell_weights(ds_grid: xr.Dataset, basin_geom_4326) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (lat_idx, lon_idx, weight) for every grid cell that overlaps the
    basin, weight = fractional area of the cell inside the basin (sums to ~1
    after normalization). Falls back to nearest-cell if no overlap (tiny basin).
    """
    lats = ds_grid["latitude"].values
    lons = ds_grid["longitude"].values
    dlat = abs(float(lats[1] - lats[0]))
    dlon = abs(float(lons[1] - lons[0]))

    # bounding box of the basin to limit cell loop
    minx, miny, maxx, maxy = basin_geom_4326.bounds
    lat_sel = np.where((lats >= miny - dlat) & (lats <= maxy + dlat))[0]
    lon_sel = np.where((lons >= minx - dlon) & (lons <= maxx + dlon))[0]

    from shapely.geometry import box
    cells = []
    for i in lat_sel:
        for j in lon_sel:
            cy, cx = float(lats[i]), float(lons[j])
            cell = box(cx - dlon / 2, cy - dlat / 2, cx + dlon / 2, cy + dlat / 2)
            inter = cell.intersection(basin_geom_4326)
            if not inter.is_empty and inter.area > 0:
                cells.append((i, j, inter))

    if not cells:
        # tiny basin: nearest cell to centroid
        c = basin_geom_4326.centroid
        i = int(np.argmin(np.abs(lats - c.y)))
        j = int(np.argmin(np.abs(lons - c.x)))
        return np.array([i]), np.array([j]), np.array([1.0])

    # area-weight in equal-area CRS for honesty
    inter_gs = gpd.GeoSeries([c[2] for c in cells], crs=GRID_CRS).to_crs(EQUAL_AREA_CRS)
    areas = inter_gs.area.values
    w = areas / areas.sum()
    li = np.array([c[0] for c in cells])
    lj = np.array([c[1] for c in cells])
    return li, lj, w


# ---------------------------------------------------------------------------
# Per-variable: open all monthly tiles, weighted-mean over basin, concat
# ---------------------------------------------------------------------------
def aggregate_variable(era5_dir: Path, stem: str, li, lj, w) -> pd.Series | None:
    files = sorted(era5_dir.glob(f"{stem}_*.nc"))
    if not files:
        return None
    pieces = []
    n_bad = 0
    for f in files:
        try:
            ds = xr.open_dataset(f)
        except Exception as e:
            # corrupt / truncated tile: skip it. The missing month becomes a gap
            # (NaN after reindex), which NH handles. Report at the end.
            n_bad += 1
            print(f"      WARN skip corrupt {f.name}: {type(e).__name__}", flush=True)
            continue
        # resolve the data var (expected single non-coord var)
        short = CDS_INFILE_SHORTNAME.get(stem)
        var = short if (short and short in ds.data_vars) else list(ds.data_vars)[0]
        da = ds[var]
        # drop singleton dims like 'number'/'expver' if present
        for d in list(da.dims):
            if d not in ("valid_time", "latitude", "longitude"):
                da = da.isel({d: 0}, drop=True)
        vals = da.values  # (time, lat, lon)
        # weighted mean over the selected cells
        sub = vals[:, li, lj]                  # (time, ncells)
        wmean = np.nansum(sub * w[None, :], axis=1) / np.nansum(w)
        t = pd.to_datetime(ds["valid_time"].values)
        pieces.append(pd.Series(wmean, index=t))
        ds.close()
    if not pieces:
        return None
    s = pd.concat(pieces).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    if n_bad:
        print(f"      ({stem}: skipped {n_bad} corrupt of {len(files)} files)", flush=True)
    return s


# ---------------------------------------------------------------------------
# Per-basin driver
# ---------------------------------------------------------------------------
def process_basin(site: str, basin_geom_4326, era5_dir: Path, out_dir: Path) -> dict:
    status = {"site": site, "status": "", "n_hours": 0, "vars": 0, "missing": "",
              "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # weights from any one variable's grid (all share the same grid).
    # Try files until one opens (the first might be corrupt).
    probe = sorted(era5_dir.glob("era5land_2m_temperature_*.nc"))
    if not probe:
        status["status"] = "fail_no_era5"; return status
    grid = None
    for pf in probe:
        try:
            grid = xr.open_dataset(pf); break
        except Exception:
            continue
    if grid is None:
        status["status"] = "fail_grid_unreadable"; return status
    li, lj, w = build_cell_weights(grid, basin_geom_4326)
    grid.close()

    series = {}
    missing = []
    for stem, cf_name in CDS_TO_CONUS.items():
        s = aggregate_variable(era5_dir, stem, li, lj, w)
        if s is None:
            missing.append(cf_name); continue
        series[cf_name] = s

    if not series:
        status["status"] = "fail_no_vars"; return status

    # align all vars on a common continuous hourly index
    first = min(s.index.min() for s in series.values())
    last = max(s.index.max() for s in series.values())
    full = pd.date_range(first.floor("h"), last.ceil("h"), freq="1h")
    hours = full.hour.values

    data_vars = {}
    for cf_name, s in series.items():
        arr = s.reindex(full).values.astype("float64")
        if cf_name in ACCUM_ALL:
            arr = deaccumulate(arr, hours, clip_negative=(cf_name in ACCUM_NONNEG))
        data_vars[cf_name] = ((TIME_COORD,), arr.astype(OUT_DTYPE))

    ds_out = xr.Dataset(data_vars=data_vars, coords={TIME_COORD: full})
    ds_out.attrs = {
        "source": "ERA5-Land (CDS) area-weighted over USGS gauge basin polygon",
        "site_no": site,
        "created": status["time"],
        "deaccumulated": ", ".join(sorted(ACCUM_ALL)),
        "note": "ERA5 forcing only; merge with Q+T netCDF downstream",
    }
    out_path = out_dir / f"{site}.nc"
    tmp = out_path.with_suffix(".nc.tmp")
    ds_out.to_netcdf(tmp, encoding={v: {"dtype": OUT_DTYPE} for v in data_vars})
    tmp.replace(out_path)

    status.update(status="ok", n_hours=len(full), vars=len(series),
                  missing=";".join(missing))
    return status


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--era5-dir", required=True, type=Path)
    p.add_argument("--basins-gpkg", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--site", default=None, help="process a single site (smoke test)")
    p.add_argument("--checkpoint", type=Path, default=None)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.checkpoint or (args.out_dir / ".aggregate_era5_checkpoint.csv")

    basins = gpd.read_file(args.basins_gpkg)
    if "site_no" not in basins.columns:
        print("ERROR: basins gpkg lacks 'site_no' column:", list(basins.columns)); return 1
    basins = basins.to_crs(GRID_CRS)  # work in lat/lon to match grid
    if args.site:
        basins = basins[basins["site_no"] == args.site]
        if basins.empty:
            print(f"site {args.site} not in gpkg"); return 1

    print(f"{len(basins)} basins | era5 {args.era5_dir} | out {args.out_dir}")
    n_ok = n_fail = 0
    for _, row in basins.iterrows():
        site = row["site_no"]
        out_path = args.out_dir / f"{site}.nc"
        if out_path.exists():
            print(f"  {site}: exists, skip"); n_ok += 1; continue
        print(f"  {site}: aggregating...", flush=True)
        try:
            st = process_basin(site, row.geometry, args.era5_dir, args.out_dir)
        except Exception:
            st = {"site": site, "status": "exception", "n_hours": 0, "vars": 0,
                  "missing": traceback.format_exc().splitlines()[-1],
                  "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            print("    EXCEPTION:", st["missing"])
        pd.DataFrame([st]).to_csv(ckpt, mode="a", header=not ckpt.exists(), index=False)
        if st["status"] == "ok":
            n_ok += 1
            print(f"    OK: {st['n_hours']} hrs, {st['vars']} vars"
                  + (f" | MISSING: {st['missing']}" if st["missing"] else ""))
        else:
            n_fail += 1
    print(f"DONE. ok={n_ok} fail={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())