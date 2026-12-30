#!/usr/bin/env python3
"""
apply_polygon_rule.py -- substitute published USGS gauge-basin polygons where the
hydrofabric delineation disagrees with the published drainage area.

This is the rule used elsewhere in the group, applied unchanged so the two
studies' basins are comparable:

  1. keep the hydrofabric polygon if its area is within TOL of the NWIS
     drainage area
  2. otherwise take the USGS Alaska gauge-basin polygon -- SFR2020 first, then
     FF2016 -- if that one is within TOL
  3. otherwise flag the gauge; neither polygon can be trusted

Only gauges can be evaluated, because only gauges have a published area. AKTEMP
catchments keep their hydrofabric polygon and are untouched, which is why the
output carries a `polygon_source` column: the mixture is a fact about the
dataset and belongs in the record rather than hidden inside it.

Substituting a polygon changes every attribute derived from it, so re-run the
attribute extraction afterwards. The script says so at the end.

Usage
-----
  python apply_polygon_rule.py --dry-run
  python apply_polygon_rule.py --tol 10
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPATIAL = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/hourly_streamtemp/alaska_spatial")
CURRAN = [
    ("curran_sfr2020", SPATIAL / "boundaries_2019" / "USGS_AK_GageBasinDA_SFR2020"
                               / "USGS_AK_GageBasinDA_SFR2020.shp"),
    ("curran_ff2016", SPATIAL / "USGS_AK_GageBasinDA_FF2016"
                              / "USGS_AK_GageBasinDA_FF2016.shp"),
]
WORK_CRS = 3338


def load_curran(path: Path, crs):
    """Curran polygons keyed on zero-padded USGS site number."""
    import geopandas as gpd
    if not path.exists():
        print(f"  missing: {path}")
        return None
    g = gpd.read_file(path)
    site_col = next((c for c in g.columns
                     if c.lower().replace("_", "") in
                     ("sitenumber", "siteno", "sitenum", "gageid", "staid")), None)
    if site_col is None:
        print(f"  {path.name}: no site-number column in {list(g.columns)}")
        return None
    g["site_no"] = (g[site_col].astype(str)
                    .str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(8))
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g = g.to_crs(crs)
    # a site present twice keeps its first (and in these releases, primary) entry
    g = g[~g.site_no.duplicated(keep="first")]
    return g.set_index("site_no")["geometry"]


def main():
    import geopandas as gpd

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basins", type=Path,
                    default=Path("data/basins/station_basins.gpkg"))
    ap.add_argument("--layer", default="basins")
    ap.add_argument("--tol", type=float, default=10.0,
                    help="percent agreement with the published area (default 10)")
    ap.add_argument("--curran-dir", type=Path, default=None,
                    help="override the directory holding the two shapefiles")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None,
                    help="write here instead of updating --basins in place")
    args = ap.parse_args()

    b = gpd.read_file(args.basins, layer=args.layer)
    if "published_km2" not in b.columns:
        sys.exit("no published_km2 column -- run the delineation with --gauges first")
    b = b.to_crs(WORK_CRS)
    b["polygon_source"] = "hydrofabric"
    print(f"{len(b)} basins; {int(b.published_km2.notna().sum())} have a published area")

    sources = CURRAN
    if args.curran_dir:
        # locate each shapefile by name anywhere under the directory, since the
        # two releases are nested differently in the published distributions
        sources = []
        for name, p in CURRAN:
            hits = sorted(args.curran_dir.rglob(p.name))
            sources.append((name, hits[0] if hits else args.curran_dir / p.name))

    print("\nloading published gauge-basin polygons ...")
    curran = {}
    for name, path in sources:
        g = load_curran(path, b.crs)
        if g is not None:
            curran[name] = g
            print(f"  {name}: {len(g)} polygons")
    if not curran:
        sys.exit("no Curran polygons loaded; check --curran-dir")

    # candidates: a published area exists and the fabric polygon misses it
    has_pub = b.published_km2.notna() & (b.published_km2 > 0)
    bad = has_pub & (b.pct_diff_published.abs() > args.tol)
    print(f"\n{int(bad.sum())} gauges outside {args.tol:g}% of the published area")

    rows = []
    for i in b.index[bad]:
        r = b.loc[i]
        site = str(r["id"]).zfill(8)
        pub = float(r.published_km2)
        rec = dict(station=r.station, name=r["name"], site_no=site,
                   published_km2=round(pub, 2),
                   fabric_km2=round(float(r.area_km2), 2),
                   fabric_pct=round(float(r.pct_diff_published), 1))
        chosen = None
        for name, lut in curran.items():
            if site not in lut.index:
                rec[f"{name}_pct"] = np.nan
                continue
            geom = lut.loc[site]
            a = geom.area / 1e6
            pct = 100.0 * (a - pub) / pub
            rec[f"{name}_km2"] = round(a, 2)
            rec[f"{name}_pct"] = round(pct, 1)
            if chosen is None and abs(pct) <= args.tol:
                chosen = (name, geom, a, pct)
        if chosen:
            name, geom, a, pct = chosen
            rec["decision"] = f"use_{name}"
            if not args.dry_run:
                b.at[i, "geometry"] = geom
                b.at[i, "area_km2"] = round(a, 3)
                b.at[i, "pct_diff_published"] = round(pct, 2)
                b.at[i, "polygon_source"] = name
                b.at[i, "pct_diff_nhd"] = np.nan   # no longer the traversed polygon
        else:
            rec["decision"] = "no_polygon_within_tol"
        rows.append(rec)

    rep = pd.DataFrame(rows)
    if len(rep):
        cols = ["station", "name", "published_km2", "fabric_km2", "fabric_pct",
                "curran_sfr2020_km2", "curran_sfr2020_pct",
                "curran_ff2016_km2", "curran_ff2016_pct", "decision"]
        print("\n" + rep[[c for c in cols if c in rep.columns]].to_string(index=False))
        print("\n" + rep.decision.value_counts().to_string())

    kept = b[b.polygon_source != "hydrofabric"]
    print(f"\npolygon source across all {len(b)} basins:")
    print(b.polygon_source.value_counts().to_string())

    still_bad = b[b.published_km2.notna() &
                  (b.pct_diff_published.abs() > args.tol)]
    if len(still_bad):
        print(f"\n{len(still_bad)} gauges still outside {args.tol:g}% after the rule:")
        print(still_bad[["station", "name", "area_km2", "published_km2",
                         "pct_diff_published"]].to_string(index=False))
        print("  -> under the rule as written these are excluded; decide and mark "
              "them keep='n' if you are following it strictly")

    v = b[b.published_km2.notna()]
    if len(v):
        e = v.pct_diff_published.abs()
        print(f"\nagreement after the rule: n={len(v)}  median |diff| {e.median():.2f}%  "
              f"within {args.tol:g}%: {int((e <= args.tol).sum())}/{len(v)}")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    out = args.out or args.basins
    if out == args.basins:
        bak = args.basins.with_suffix(".gpkg.bak_prerule")
        if not bak.exists():
            shutil.copy2(args.basins, bak)
            print(f"\nbacked up original -> {bak}")
    b.to_file(out, layer=args.layer, driver="GPKG")
    rep.to_csv(args.basins.parent / "polygon_rule_report.csv", index=False)
    print(f"-> {out}")
    print(f"-> {args.basins.parent / 'polygon_rule_report.csv'}")
    print("\nAttributes were derived from the old polygons. Re-run:")
    print("  python scripts/extract_basin_hydroatlas.py "
          "--out data/attributes/attributes_ak_final.csv")


if __name__ == "__main__":
    main()
