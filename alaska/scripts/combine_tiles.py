#!/usr/bin/env python3
"""
combine_tiles.py -- assemble one forcing directory from the per-tile runs.

A basin wholly inside one tile is copied across unchanged. A basin spanning a
boundary was aggregated separately in each tile, each run returning the mean
over the part of the catchment inside that tile; the catchment mean is the
area-weighted combination of those, with the weights in tile_weights.csv.

Weighted combination is exact here rather than approximate, because the two
parts partition the basin and each run's internal weights are already
normalised over the cells it could see. Deaccumulation does not disturb this:
differencing is linear, so averaging then differencing equals differencing then
averaging.

Where one tile has a missing value at a timestep the weights are renormalised
over the tiles that do -- the same treatment aggregate_ak_era5.py applies to
ocean-masked cells, and for the same reason: dividing by the full weight would
pull the value toward zero rather than leaving it to the data that exists.

Usage
-----
  python combine_tiles.py --weights data/basins/tiles/tile_weights.csv \
      --in-root .../era5_forcing_final --out-dir .../era5_forcing_final
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    import xarray as xr

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--in-root", type=Path, required=True,
                    help="per-tile dirs are <in-root>_main, _north, _west")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tiles", nargs="+", default=["main", "north", "west"])
    args = ap.parse_args()

    w = pd.read_csv(args.weights, dtype={"site_no": str})
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tile_dir = {t: Path(f"{args.in_root}_{t}") for t in args.tiles}
    for t, d in tile_dir.items():
        n = len(list(d.glob("*.nc"))) if d.exists() else 0
        print(f"  {t:<6} {d}  {n} files")

    n_copy = n_merge = n_fail = 0
    problems = []

    for site, g in w.groupby("site_no"):
        parts = []
        for _, r in g.iterrows():
            p = tile_dir[r.tile] / f"{site}.nc"
            if p.exists():
                parts.append((r.tile, float(r.weight), p))
        if not parts:
            problems.append((site, "no tile output"))
            n_fail += 1
            continue

        if len(parts) == 1:
            shutil.copy2(parts[0][2], args.out_dir / f"{site}.nc")
            n_copy += 1
            continue

        dss = [(t, wt, xr.open_dataset(p)) for t, wt, p in parts]
        tname = next(c for c in dss[0][2].coords)
        times = dss[0][2][tname].to_index()
        for _, _, ds in dss[1:]:
            times = times.union(ds[tname].to_index())

        wsum = sum(wt for _, wt, _ in dss)
        out = {}
        for v in dss[0][2].data_vars:
            num = np.zeros(len(times))
            den = np.zeros(len(times))
            for _, wt, ds in dss:
                if v not in ds.data_vars:
                    continue
                a = ds[v].reindex({tname: times}).values.astype("float64")
                ok = np.isfinite(a)
                num[ok] += a[ok] * wt
                den[ok] += wt
            out[v] = ((tname,), np.where(den > 0, num / np.where(den > 0, den, 1),
                                         np.nan).astype("float32"))

        ds_out = xr.Dataset(out, coords={tname: times})
        ds_out.attrs = dict(dss[0][2].attrs)
        ds_out.attrs["tile_combination"] = "; ".join(
            f"{t}={wt:.4f}" for t, wt, _ in dss)
        ds_out.attrs["note"] = ("area-weighted combination of per-tile ERA5 means; "
                                "ERA5 forcing only, merge with Q+T downstream")
        tmp = (args.out_dir / f"{site}.nc").with_suffix(".nc.tmp")
        ds_out.to_netcdf(tmp)
        tmp.replace(args.out_dir / f"{site}.nc")
        for _, _, ds in dss:
            ds.close()
        n_merge += 1
        print(f"  merged {site}: " + ", ".join(f"{t} {wt:.3f}" for t, wt, _ in parts))
        if abs(wsum - 1.0) > 0.01:
            problems.append((site, f"tile weights sum to {wsum:.3f}"))

    print(f"\ncopied {n_copy}, merged {n_merge}, missing {n_fail}")
    if problems:
        print("\nissues:")
        for s, why in problems:
            print(f"  {s}: {why}")
    print(f"-> {args.out_dir}")
    if n_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
