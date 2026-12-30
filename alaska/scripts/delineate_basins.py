#!/usr/bin/env python3
"""
delineate_stations.py -- catchment boundaries for stream temperature stations
from the USGS Reference Hydrofabric for region 19 (Alaska).

This is not DEM delineation. The fabric already ships one catchment polygon
per flowline, delineated and quality-controlled by USGS. The job is to pick
the right flowline for each station, walk the network upstream from it, and
dissolve the polygons that drain through it.

    station -> nearest flowline (comid)
            -> upstream comids via the tocomid network
            -> union of those comids' reference_catchments
            -> validate

Validation is the point of the script, not an afterthought. Every basin is
checked two ways:

  * against `totdasqkm`, the upstream area NHDPlus itself computed for the
    snapped flowline. Agreement means the traversal collected the right set
    of comids. This check works for every station, gauged or not.

  * against the published USGS drainage area, where one exists. Agreement
    means the snap landed on the right channel. This is the check that
    catches a point that snapped to the wrong side of a confluence, and it
    is the reason to trust the identical procedure on AKTEMP stations that
    have no published area to check against.

Run --snap-only first. It does the cheap part (snap + report) and tells you
how many stations are delineable before committing to the full traversal.

Usage
-----
  python delineate_stations.py --snap-only
  python delineate_stations.py --max-snap-m 300 --min-area-km2 2
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

SPATIAL = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_spatial")
FABRIC = SPATIAL / "nhm_geospatial_fabric" / "reference_19.gpkg"
GAUGES = SPATIAL / "usgs_gages_study_area.geojson"
WORK_CRS = 3338  # NAD83 / Alaska Albers -- metres, equal-area

SQMI_TO_SQKM = 2.589988


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------

def read_layer(path, layer, columns=None):
    """Read a GeoPackage layer, asking for only the columns we need when the
    installed geopandas supports it."""
    import geopandas as gpd
    if columns is not None:
        try:
            return gpd.read_file(path, layer=layer, columns=columns)
        except (TypeError, ValueError):
            pass
    return gpd.read_file(path, layer=layer)


def load_stations(csv_path: Path):
    import geopandas as gpd
    d = pd.read_csv(csv_path, dtype={"id": str})
    if "decision" not in d.columns:
        sys.exit(f"{csv_path} has no `decision` column -- run clean_stations.py first")
    k = d[d.decision == "keep"].copy()
    k["station"] = k.source.str.upper() + ":" + k.id.astype(str)
    g = gpd.GeoDataFrame(
        k, geometry=gpd.points_from_xy(k.lon, k.lat), crs=4326
    ).to_crs(WORK_CRS)
    print(f"{len(g)} stations with decision=keep")
    return g


def load_published_areas(path: Path):
    """USGS drainage areas, km2, keyed by site number."""
    if not path.exists():
        print(f"  no gauge file at {path}; skipping published-area check")
        return {}
    import geopandas as gpd
    g = gpd.read_file(path)
    col = next((c for c in ("drain_area_sqmi", "drain_area_va", "drain_area")
                if c in g.columns), None)
    if col is None:
        return {}
    site = next((c for c in ("site_no", "StationID", "site") if c in g.columns), None)
    a = pd.to_numeric(g[col], errors="coerce") * (
        SQMI_TO_SQKM if "sqmi" in col else 1.0)
    out = {str(s): v for s, v in zip(g[site].astype(str), a) if np.isfinite(v)}
    print(f"  {len(out)} published drainage areas")
    return out


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------

def build_upstream_index(fl: pd.DataFrame):
    """Map each comid to the comids that flow directly into it.

    NHDPlus encodes the network downstream (`tocomid`), so the upstream index
    is its reverse. A comid appears as several comids' tocomid at a
    confluence, which is why the values are lists.
    """
    up = defaultdict(list)
    for c, t in zip(fl["comid"].values, fl["tocomid"].values):
        if t and t > 0:
            up[int(t)].append(int(c))
    return up


def upstream_set(start_comid: int, up_index, cap=200_000):
    """Every comid draining through start_comid, inclusive.

    Breadth-first over the reversed network. `seen` guards against the cycles
    that a few NHDPlus divergences can introduce; without it a cycle would
    spin forever rather than failing.
    """
    seen = {int(start_comid)}
    q = deque([int(start_comid)])
    while q:
        c = q.popleft()
        for u in up_index.get(c, ()):
            if u not in seen:
                seen.add(u)
                q.append(u)
                if len(seen) > cap:
                    return seen, True
    return seen, False


# --------------------------------------------------------------------------
# snapping
# --------------------------------------------------------------------------

def snap(stations, fl, max_snap_m):
    """Nearest flowline per station, with the distance and that flowline's
    NHDPlus attributes carried along."""
    import geopandas as gpd
    cand = fl[["comid", "tocomid", "totdasqkm", "streamorde", "areasqkm", "geometry"]]
    j = gpd.sjoin_nearest(
        stations[["station", "source", "id", "name", "waterbody", "lat", "lon",
                  "n_years", "snap_risk", "fold_group", "geometry"]],
        cand, how="left", distance_col="snap_m", max_distance=max_snap_m * 20,
    )
    # sjoin_nearest emits one row per tie; keep the closest, then the larger
    # stream, so a tie at a confluence resolves to the mainstem rather than
    # arbitrarily.
    j = (j.sort_values(["station", "snap_m", "totdasqkm"],
                       ascending=[True, True, False])
          .drop_duplicates("station", keep="first"))
    j["snapped"] = j.snap_m.notna() & (j.snap_m <= max_snap_m)
    return j.reset_index(drop=True)


def snap_report(j, max_snap_m, min_area_km2):
    print("\n" + "=" * 72)
    print("SNAP")
    print("=" * 72)
    ok = j.snapped & (j.totdasqkm >= min_area_km2)
    print(f"within {max_snap_m:g} m of a flowline : {int(j.snapped.sum())} / {len(j)}")
    print(f"  and totdasqkm >= {min_area_km2:g}     : {int(ok.sum())}")

    d = j.loc[j.snapped, "snap_m"]
    if len(d):
        qs = d.quantile([.5, .75, .9, .95, 1.0])
        print("\nsnap distance (m) among snapped: "
              + "  ".join(f"p{int(q*100)}={v:.0f}" for q, v in qs.items()))

    print("\nupstream area at the snapped flowline (km2):")
    a = j.loc[j.snapped, "totdasqkm"]
    if len(a):
        print("  " + "  ".join(
            f"p{int(q*100)}={v:,.1f}" for q, v in a.quantile([.05,.25,.5,.75,.95]).items()))

    far = j.loc[~j.snapped].sort_values("n_years", ascending=False)
    if len(far):
        print(f"\n{len(far)} did not snap within {max_snap_m:g} m "
              f"-- channel not represented in the fabric:")
        cols = ["station", "name", "waterbody", "lat", "lon", "n_years", "snap_m"]
        print(far[[c for c in cols if c in far.columns]].to_string(index=False))

    tiny = j.loc[j.snapped & (j.totdasqkm < min_area_km2)]
    if len(tiny):
        print(f"\n{len(tiny)} snapped but below {min_area_km2:g} km2 upstream area:")
        print(tiny[["station", "name", "snap_m", "totdasqkm", "streamorde"]]
              .to_string(index=False))
    return ok


# --------------------------------------------------------------------------
# delineation
# --------------------------------------------------------------------------

def delineate(j, keep_mask, fl, published, cap, fabric):
    import geopandas as gpd
    from shapely.ops import unary_union

    print("\nreading reference_catchments ...")
    cat = read_layer(fabric, "reference_catchments", columns=["COMID", "geometry"])
    cat.columns = [c.lower() if c.lower() == "comid" else c for c in cat.columns]
    if cat.crs is None or cat.crs.to_epsg() != WORK_CRS:
        cat = cat.to_crs(WORK_CRS)
    geom_by_comid = dict(zip(cat["comid"].astype(int).values, cat.geometry.values))
    print(f"  {len(geom_by_comid)} catchment polygons")

    up_index = build_upstream_index(fl)
    totda = dict(zip(fl["comid"].astype(int).values, fl["totdasqkm"].values))

    rows, geoms = [], []
    work = j.loc[keep_mask]
    for n, (_, r) in enumerate(work.iterrows(), 1):
        start = int(r["comid"])
        comids, hit_cap = upstream_set(start, up_index, cap=cap)
        polys = [geom_by_comid[c] for c in comids if c in geom_by_comid]
        missing = len(comids) - len(polys)

        if not polys:
            rows.append(dict(station=r["station"], status="no_catchment_polygons",
                             n_comids=len(comids)))
            geoms.append(None)
            continue

        g = unary_union(polys)
        # A union can come back empty or invalid when the inputs are malformed
        # (self-intersections, a bad reprojection upstream). Reporting that as
        # a 0 km2 basin would show up as a -100% area mismatch and look like a
        # snapping error, sending you hunting in the wrong place.
        if g is None or g.is_empty or not g.is_valid:
            rows.append(dict(station=r["station"], source=r["source"], id=r["id"],
                             name=r["name"], comid=start, n_comids=len(comids),
                             n_polygons=len(polys),
                             status="invalid_union" if g is not None and not g.is_empty
                                    else "empty_union"))
            geoms.append(None)
            continue

        area = g.area / 1e6
        nhd_area = totda.get(start, np.nan)

        rec = dict(
            station=r["station"], source=r["source"], id=r["id"], name=r["name"],
            lat=r["lat"], lon=r["lon"], n_years=r.get("n_years"),
            comid=start, snap_m=round(float(r["snap_m"]), 1),
            streamorde=r.get("streamorde"), fold_group=r.get("fold_group"),
            snap_risk=r.get("snap_risk"),
            n_comids=len(comids), n_missing_polygons=missing,
            area_km2=round(area, 3), nhd_totdasqkm=round(float(nhd_area), 3)
                if np.isfinite(nhd_area) else np.nan,
            hit_cap=hit_cap, status="ok",
        )
        if np.isfinite(nhd_area) and nhd_area > 0:
            rec["pct_diff_nhd"] = round(100.0 * (area - nhd_area) / nhd_area, 2)
        pub = published.get(str(r["id"])) if r["source"].upper() == "USGS" else None
        if pub and pub > 0:
            rec["published_km2"] = round(pub, 3)
            rec["pct_diff_published"] = round(100.0 * (area - pub) / pub, 2)

        rows.append(rec)
        geoms.append(g)
        if n % 25 == 0:
            print(f"  {n}/{len(work)}")

    out = gpd.GeoDataFrame(pd.DataFrame(rows), geometry=geoms, crs=WORK_CRS)
    return out


def validate_report(b, tol_pct):
    print("\n" + "=" * 72)
    print("VALIDATION")
    print("=" * 72)
    ok = b[b.status == "ok"]
    print(f"{len(ok)} basins delineated")
    if not len(ok):
        return

    for col, label in (("pct_diff_nhd", "vs NHDPlus totdasqkm"),
                       ("pct_diff_published", "vs published USGS area")):
        if col not in ok.columns:
            continue
        v = ok[col].dropna()
        if not len(v):
            continue
        within = (v.abs() <= tol_pct).sum()
        print(f"\n{label}: n={len(v)}  within {tol_pct:g}%: {within} "
              f"({100*within/len(v):.0f}%)")
        print("  median abs diff %.2f%%   p90 %.2f%%   max %.1f%%"
              % (v.abs().median(), v.abs().quantile(.9), v.abs().max()))
        bad = ok.loc[ok[col].abs() > tol_pct]
        if len(bad):
            print(f"  {len(bad)} outside tolerance "
                  f"(a 10x or 100x miss means the snap took the wrong channel):")
            cols = ["station", "name", "snap_m", "area_km2",
                    "nhd_totdasqkm", "published_km2", col, "snap_risk"]
            print(bad[[c for c in cols if c in bad.columns]]
                  .reindex(bad[col].abs().sort_values(ascending=False).index)
                  .head(25).to_string(index=False))

    if "n_missing_polygons" in ok.columns:
        m = ok[ok.n_missing_polygons > 0]
        if len(m):
            print(f"\n{len(m)} basins had comids with no catchment polygon "
                  f"(max {int(m.n_missing_polygons.max())}) -- area is "
                  f"underestimated for these")
    if ok.hit_cap.any():
        print(f"\n{int(ok.hit_cap.sum())} hit the traversal cap -- raise --cap")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stations", type=Path,
                    default=Path("data/aktemp_audit/ak_stations_clean.csv"))
    ap.add_argument("--fabric", type=Path, default=FABRIC)
    ap.add_argument("--gauges", type=Path, default=GAUGES)
    ap.add_argument("--max-snap-m", type=float, default=500.0)
    ap.add_argument("--min-area-km2", type=float, default=1.0)
    ap.add_argument("--tol-pct", type=float, default=10.0,
                    help="area agreement counted as a match (default 10%%)")
    ap.add_argument("--cap", type=int, default=200_000,
                    help="max comids per basin; the Yukon is genuinely large")
    ap.add_argument("--snap-only", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("data/basins"))
    args = ap.parse_args()

    fabric = args.fabric
    if not fabric.exists():
        sys.exit(f"fabric not found: {fabric}")

    st = load_stations(args.stations)

    print("reading reference_flowline ...")
    fl = read_layer(fabric, "reference_flowline",
                    columns=["comid", "tocomid", "totdasqkm", "streamorde",
                             "areasqkm", "geometry"])
    if fl.crs is None or fl.crs.to_epsg() != WORK_CRS:
        fl = fl.to_crs(WORK_CRS)
    for c in ("comid", "tocomid"):
        fl[c] = pd.to_numeric(fl[c], errors="coerce").fillna(0).astype(np.int64)
    fl["totdasqkm"] = pd.to_numeric(fl["totdasqkm"], errors="coerce")
    print(f"  {len(fl)} flowlines, {int((fl.tocomid > 0).sum())} with a downstream link")

    j = snap(st, fl, args.max_snap_m)
    keep_mask = snap_report(j, args.max_snap_m, args.min_area_km2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    snap_csv = args.out_dir / "station_snap.csv"
    j.drop(columns="geometry").to_csv(snap_csv, index=False)
    print(f"\n-> {snap_csv}")

    if args.snap_only:
        print("\n--snap-only: stopping before the traversal.")
        return

    published = load_published_areas(args.gauges)
    b = delineate(j, keep_mask, fl, published, args.cap, fabric)
    validate_report(b, args.tol_pct)

    gpkg = args.out_dir / "station_basins.gpkg"
    b.to_file(gpkg, layer="basins", driver="GPKG")
    b.drop(columns="geometry").to_csv(args.out_dir / "basin_validation.csv", index=False)
    print(f"\n-> {gpkg}")
    print(f"-> {args.out_dir / 'basin_validation.csv'}")


if __name__ == "__main__":
    main()
