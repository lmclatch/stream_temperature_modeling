#!/usr/bin/env python3
"""
prepare_tiles.py -- split the delineated catchments into per-tile GeoPackages
for aggregate_ak_era5.py, and record the area each tile contributes.


Usage
-----
  python prepare_tiles.py
  python prepare_tiles.py --out-dir data/basins/tiles
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# cell-centre extents read off the downloaded files
TILES = {
    "main":  dict(dir="era5_cds",       prefix="era5land",
                  bbox=(-153.0, 54.5, -129.5, 62.0)),
    "north": dict(dir="era5_cds_north", prefix="era5land",
                  bbox=(-153.0, 62.0, -129.5, 66.5)),
    "west":  dict(dir="era5_cds_west",  prefix="era5land_west",
                  bbox=(-178.0, 52.0, -153.0, 66.5)),
}
FORCING_ROOT = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_forcing"


def to_site_no(station: str) -> str:
    src, _, ident = station.partition(":")
    return ident if src.upper() == "USGS" else f"{src.upper()}_{ident}"


def main():
    import geopandas as gpd
    from shapely.geometry import box

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basins", type=Path,
                    default=Path("data/basins/station_basins.gpkg"))
    ap.add_argument("--layer", default="basins")
    ap.add_argument("--out-dir", type=Path, default=Path("data/basins/tiles"))
    ap.add_argument("--forcing-out", type=Path,
                    default=Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/"
                                 "hourly_streamtemp/nh_data_ak/era5_forcing_final"))
    ap.add_argument("--min-frac", type=float, default=0.5,
                    help="percent of basin area in a tile below which it is ignored")
    args = ap.parse_args()

    b = gpd.read_file(args.basins, layer=args.layer)
    b = b[b.geometry.notna() & ~b.geometry.is_empty].copy()
    b["site_no"] = b.station.map(to_site_no)
    print(f"{len(b)} basins")

    # Intersect in geographic coordinates and measure the pieces in an equal-area
    # projection. A tile is a lat/lon rectangle, which is exactly a rectangle in
    # EPSG:4326 but NOT in Albers -- a parallel projects to an arc, so a
    # reprojected box has straight chords that miss the real boundary by tens of
    # kilometres mid-domain. Cutting in 4326 keeps the boundary where it is.
    b4 = b.to_crs(4326)
    total = gpd.GeoSeries(b4.geometry, crs=4326).to_crs(3338).area

    frac = {}
    for k in TILES:
        piece = b4.geometry.intersection(box(*TILES[k]["bbox"]))
        a = gpd.GeoSeries(piece, crs=4326).to_crs(3338).area
        frac[k] = (a / total * 100.0)
        b[f"frac_{k}"] = frac[k].round(4)

    b["covered"] = sum(frac.values()).round(3)
    gap = b[b.covered < 99.5]
    if len(gap):
        print(f"\nWARNING: {len(gap)} basins are not fully inside the tiles; "
              f"their forcing will be a mean over the covered part only:")
        print(gap[["station", "name", "covered"]].to_string(index=False))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print()
    for k in TILES:
        sel = b[b[f"frac_{k}"] > args.min_frac]
        out = args.out_dir / f"basins_{k}.gpkg"
        if len(sel):
            sel.to_file(out, layer="basins", driver="GPKG")
        n_whole = int((sel[f"frac_{k}"] > 99.5).sum())
        print(f"{k:<6} {len(sel):>4} basins ({n_whole} wholly inside) -> {out.name}")
        for _, r in sel.iterrows():
            rows.append(dict(site_no=r.site_no, station=r.station, tile=k,
                             frac=round(float(r[f"frac_{k}"]) / 100.0, 6)))

    w = pd.DataFrame(rows)
    # renormalise so each basin's tile weights sum to one even where the
    # catchment pokes a little outside the tiles
    w["weight"] = w.frac / w.groupby("site_no").frac.transform("sum")
    wpath = args.out_dir / "tile_weights.csv"
    w.to_csv(wpath, index=False)

    multi = w.groupby("site_no").size()
    multi = multi[multi > 1]
    print(f"\n{len(multi)} basins span a boundary and are run in two tiles:")
    sub = w[w.site_no.isin(multi.index)].sort_values(["site_no", "tile"])
    print(sub.pivot(index="site_no", columns="tile", values="weight")
             .fillna(0).round(3).to_string())
    print(f"\n-> {wpath}")

    print("\n" + "=" * 72)
    print("RUN THESE, then combine_tiles.py")
    print("=" * 72)
    for k, t in TILES.items():
        if not (args.out_dir / f"basins_{k}.gpkg").exists():
            continue
        print(f"\npython scripts/aggregate_ak_era5.py \\\n"
              f"    --era5-dir {FORCING_ROOT}/{t['dir']} \\\n"
              f"    --basins-gpkg {args.out_dir / f'basins_{k}.gpkg'} \\\n"
              f"    --out-dir {args.forcing_out}_{k} \\\n"
              f"    --stem-prefix {t['prefix']}")
    print(f"\npython scripts/combine_tiles.py \\\n"
          f"    --weights {wpath} \\\n"
          f"    --in-root {args.forcing_out} \\\n"
          f"    --out-dir {args.forcing_out}")


if __name__ == "__main__":
    main()
