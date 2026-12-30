#!/usr/bin/env python3
"""
extract_basin_hydroatlas.py -- HydroATLAS attributes for the delineated station
catchments, by area-weighted overlay on BasinATLAS lev12 units.

Derived from extract_ak_hydroatlas.py, which did the same thing for the Curran
gauge polygons. The method is unchanged and the reasoning for it still holds:
BasinATLAS lev12 units are coarse relative to many Alaska catchments, so the
unit *containing* a station can describe a completely different drainage area
(UP_AREA errors of 10-50x were observed). Averaging over the units that
intersect the actual catchment polygon is robust to that.

What changed is the input. The old script looked polygons up by USGS site
number, which cannot work for AKTEMP stations that have no site number. This
one reads the delineated catchments straight from the GeoPackage and keys on
the station identifier.

Per basin:
  - intersect the catchment with BasinATLAS lev12 units
  - intersection area in an equal-area CRS (EPSG:3338)
  - area-weighted mean for continuous attributes, NoData excluded
  - area-weighted majority for categorical *_cl_* columns
  - topology/ID columns are dropped, never averaged

Two checks run automatically. The attribute values are compared against
Caravan's for the USGS gauges that appear in both, which tests the derivation.
And the emitted basin IDs are checked against the time series directory, since
an ID mismatch between attributes and forcing is the kind of thing that fails
silently at train time rather than here.

Usage
-----
  python extract_basin_hydroatlas.py
  python extract_basin_hydroatlas.py --basins-gpkg data/basins/station_basins.gpkg \
      --out data/attributes/attributes_ak_222.csv
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

GROUP2 = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2")
BASINATLAS = GROUP2 / "alaska_spatial" / "BasinATLAS_v10_lev12_AK.gpkg"
CARAVAN_DIR = GROUP2 / "CARAVAN" / "caravan_unified" / "attributes" / "alaska"
TIMESERIES_DIRS = [
    GROUP2 / "hourly_streamtemp" / "nh_data_ak" / "time_series_aktemp",
    GROUP2 / "hourly_streamtemp" / "nh_data_ak" / "time_series",
]

EQUAL_AREA_CRS = "EPSG:3338"
NODATA_THRESHOLD = -998        # HydroATLAS NoData sentinels (-999 / -9999)

TOPO_COLS = {"HYBAS_ID", "NEXT_DOWN", "NEXT_SINK", "MAIN_BAS", "DIST_SINK",
             "DIST_MAIN", "SUB_AREA", "UP_AREA", "PFAF_ID", "ENDO", "COAST",
             "ORDER_", "SORT"}

VALIDATE_COLS = ["ele_mt_sav", "tmp_dc_syr", "pre_mm_syr", "gla_pc_sse",
                 "for_pc_sse", "slp_dg_sav", "snw_pc_syr", "gwt_cm_sav"]


# --------------------------------------------------------------------------
# identifiers
# --------------------------------------------------------------------------

def to_basin_id(station: str) -> str:
    """Station key -> the basin id the time series files use.

    `station` is "SOURCE:id" throughout the screening and delineation outputs.
    The NetCDF files are named differently: AKTEMP series carry an AKTEMP_
    prefix, USGS series are the bare site number. Getting this wrong does not
    raise -- NeuralHydrology simply finds no forcing for the basin -- so the
    mapping lives in one place and is checked against the files below.
    """
    src, _, ident = station.partition(":")
    if src.upper() == "USGS":
        return ident
    return f"{src.upper()}_{ident}"


def check_against_timeseries(basin_ids):
    """Warn if attribute ids and time series files disagree."""
    found = {}
    for d in TIMESERIES_DIRS:
        if not d.exists():
            continue
        for f in d.glob("*.nc"):
            found[f.stem] = str(d)
    if not found:
        print("\n  (no time series directory found; skipping the id check)")
        return
    ids = set(basin_ids)
    have = set(found)
    print(f"\n=== ID CHECK: {len(have)} time series files ===")
    print(f"  attributes with a matching series : {len(ids & have)} of {len(ids)}")
    missing = sorted(ids - have)
    if missing:
        print(f"  NO SERIES for {len(missing)}: {missing[:15]}"
              + (" ..." if len(missing) > 15 else ""))
        print("  -> these basins would train on nothing; check the id convention")
    extra = len(have - ids)
    if extra:
        print(f"  {extra} series files have no attribute row (screened-out stations)")


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------

def load_basin_polygons(gpkg: Path, layer: str, id_col: str):
    g = gpd.read_file(gpkg, layer=layer)
    if id_col not in g.columns:
        sys.exit(f"{gpkg}:{layer} has no `{id_col}` column; has {list(g.columns)}")
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    if "status" in g.columns:
        before = len(g)
        g = g[g.status == "ok"]
        if len(g) != before:
            print(f"  dropped {before - len(g)} rows with status != ok")
    keep = [id_col, "geometry"] + [c for c in ("source", "id", "name", "area_km2")
                                   if c in g.columns]
    return g[keep]


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basins-gpkg", type=Path,
                    default=Path("data/basins/station_basins.gpkg"))
    ap.add_argument("--layer", default="basins")
    ap.add_argument("--id-col", default="station")
    ap.add_argument("--basinatlas", type=Path, default=BASINATLAS)
    ap.add_argument("--caravan-dir", type=Path, default=CARAVAN_DIR)
    ap.add_argument("--out", type=Path,
                    default=Path("data/attributes/attributes_ak_basins.csv"))
    ap.add_argument("--schema-from", type=Path, default=None,
                    help="CSV whose columns define the attribute set to reproduce "
                         "(default: Caravan's alaska hydroatlas table)")
    args = ap.parse_args()

    poly = load_basin_polygons(args.basins_gpkg, args.layer, args.id_col)
    print(f"{len(poly)} catchment polygons from {args.basins_gpkg.name}")

    # ---- the attribute set to reproduce -------------------------------
    cav = None
    cav_path = args.caravan_dir / "attributes_hydroatlas_alaska.csv"
    if args.schema_from and args.schema_from.exists():
        schema_cols = [c for c in pd.read_csv(args.schema_from, nrows=1).columns]
        print(f"schema from {args.schema_from.name}: {len(schema_cols)} columns")
    elif cav_path.exists():
        cav = pd.read_csv(cav_path)
        cav["site_no"] = (cav["gauge_id"].astype(str).str.split("_", n=1).str[1]
                          .str.zfill(8))
        schema_cols = [c for c in cav.columns if c not in ("gauge_id", "site_no")]
        print(f"schema from Caravan: {len(schema_cols)} columns")
    else:
        schema_cols = None
        print("no schema reference found; deriving every BasinATLAS attribute")

    print("loading BasinATLAS ...")
    ba = gpd.read_file(args.basinatlas)
    print(f"  {len(ba)} lev12 units")

    pool = schema_cols if schema_cols is not None else list(ba.columns)
    attr_cols = [c for c in pool
                 if c in ba.columns and c not in TOPO_COLS and c != "geometry"]
    cat_cols = [c for c in attr_cols if "_cl_" in c]
    num_cols = [c for c in attr_cols if c not in cat_cols]
    print(f"deriving {len(num_cols)} continuous + {len(cat_cols)} categorical")

    ba = ba.to_crs(EQUAL_AREA_CRS)
    poly = poly.to_crs(EQUAL_AREA_CRS)

    print("intersecting catchments with BasinATLAS units ...")
    inter = gpd.overlay(poly[[args.id_col, "geometry"]],
                        ba[attr_cols + ["geometry"]],
                        how="intersection", keep_geom_type=True)
    inter["w_area"] = inter.geometry.area
    print(f"  {len(inter)} catchment x unit intersection pieces")

    rows = []
    for sid, grp in inter.groupby(args.id_col):
        w = grp["w_area"].values
        tot = w.sum()
        rec = {args.id_col: sid, "n_units": len(grp), "poly_area_km2": tot / 1e6}
        cov = {}
        # Continuous: area-weighted mean over cells that actually have data.
        # NoData is -999/-9999; the -998 threshold catches that family without
        # discarding legitimately negative values (air temperature, climate
        # moisture index, near-sea-level elevation).
        for c in num_cols:
            v = pd.to_numeric(grp[c], errors="coerce").values
            m = np.isfinite(v) & (v > NODATA_THRESHOLD)
            if m.any() and w[m].sum() > 0:
                rec[c] = float(np.sum(v[m] * w[m]) / w[m].sum())
                cov[c] = float(w[m].sum() / tot)
            else:
                rec[c] = np.nan
                cov[c] = 0.0
        for c in cat_cols:
            gg = grp[pd.to_numeric(grp[c], errors="coerce") > NODATA_THRESHOLD]
            s = gg.groupby(c)["w_area"].sum()
            rec[c] = s.idxmax() if len(s) else np.nan
        rec["min_attr_coverage"] = min(cov.values()) if cov else np.nan
        rows.append(rec)

    out = pd.DataFrame(rows)

    # carry the station metadata through, and emit the id the model will use
    meta = poly.drop(columns="geometry")
    out = out.merge(meta, on=args.id_col, how="left")
    out["basin_id"] = out[args.id_col].map(to_basin_id)
    front = ["basin_id", args.id_col] + [c for c in ("source", "id", "name") if c in out.columns]
    out = out[front + [c for c in out.columns if c not in front]]
    out = out.sort_values("basin_id").reset_index(drop=True)

    missing_poly = set(poly[args.id_col]) - set(out[args.id_col])
    if missing_poly:
        print(f"\nWARNING: {len(missing_poly)} catchments produced no intersection "
              f"with BasinATLAS: {sorted(missing_poly)[:10]}")

    low = out[out["min_attr_coverage"] < 0.8]
    if len(low):
        print(f"\nNOTE: {len(low)} basins have an attribute covering <80% of their area:")
        print(low[["basin_id", "poly_area_km2", "min_attr_coverage"]]
              .sort_values("min_attr_coverage").head(20).to_string(index=False))

    # ---- validation against Caravan, USGS gauges only -----------------
    if cav is not None and "source" in out.columns:
        cav_lookup = cav.set_index("site_no")
        us = out[out.source.str.upper() == "USGS"].copy()
        us["site_no"] = us["id"].astype(str).str.zfill(8)
        overlap = [s for s in us.site_no if s in cav_lookup.index]
        print(f"\n=== VALIDATION vs Caravan: {len(overlap)} gauges in both ===")
        if overlap:
            mine = us.set_index("site_no")
            print(f"{'attribute':<15} {'median |diff|':>14} {'median rel err':>16}")
            for c in VALIDATE_COLS:
                if c not in mine.columns or c not in cav_lookup.columns:
                    continue
                a = pd.to_numeric(mine.loc[overlap, c], errors="coerce")
                b = pd.to_numeric(cav_lookup.loc[overlap, c], errors="coerce")
                d = (a - b).abs()
                rel = (d / b.abs().replace(0, np.nan)).median()
                print(f"{c:<15} {d.median():>14.4g} {rel:>15.1%}")
            print("  (Caravan used Curran polygons; differences reflect both the "
                  "attribute derivation and the delineation)")

    check_against_timeseries(out.basin_id)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nWrote {args.out} ({len(out)} basins, {len(attr_cols)} attributes)")


if __name__ == "__main__":
    main()
