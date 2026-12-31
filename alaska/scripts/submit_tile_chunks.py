#!/usr/bin/env python3
"""
submit_tile_chunks.py -- finish an ERA5 tile aggregation by running its basins
in parallel chunks.

aggregate_ak_era5.py re-opens every monthly file for every variable once per
basin, so cost scales with basin count and a tile of ninety takes about a day
serially. Basins are independent, so the work splits cleanly: this writes one
GeoPackage per chunk and submits them as a SLURM array.

Basins whose output already exists are skipped, so this also serves as the
resume path after a timeout -- point it at the same tile and it picks up only
what is missing.

Usage
-----
  python submit_tile_chunks.py --tile main --chunks 8
  python submit_tile_chunks.py --tile main --chunks 8 --dry-run
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

TILES = {
    "main":  dict(dir="era5_cds",       prefix="era5land"),
    "north": dict(dir="era5_cds_north", prefix="era5land"),
    "west":  dict(dir="era5_cds_west",  prefix="era5land_west"),
}
G2 = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2")


def main():
    import geopandas as gpd

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", required=True, choices=list(TILES))
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--alaska", type=Path,
                    default=Path.home() / "hydroinformatics/stream_temperature_modeling/alaska")
    ap.add_argument("--tiledir", type=Path, default=None)
    ap.add_argument("--out-root", type=Path,
                    default=G2 / "hourly_streamtemp/nh_data_ak/era5_forcing_final")
    ap.add_argument("--forcing-src", type=Path, default=G2 / "alaska_forcing")
    ap.add_argument("--time", default="8:00:00")
    ap.add_argument("--mem", default="64G")
    ap.add_argument("--account", default="johnsonrc")
    ap.add_argument("--partition", default="granite")
    ap.add_argument("--qos", default="granite-freecycle")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t = TILES[args.tile]
    tiledir = args.tiledir or (args.alaska / "data/basins/tiles")
    src = tiledir / f"basins_{args.tile}.gpkg"
    out_dir = Path(f"{args.out_root}_{args.tile}")

    b = gpd.read_file(src)
    done = {p.stem for p in out_dir.glob("*.nc")} if out_dir.exists() else set()
    todo = b[~b.site_no.isin(done)].reset_index(drop=True)
    print(f"{args.tile}: {len(b)} basins, {len(done)} already written, "
          f"{len(todo)} to do")
    if todo.empty:
        print("nothing to do")
        return

    n = min(args.chunks, len(todo))
    per = math.ceil(len(todo) / n)
    chunk_dir = tiledir / f"chunks_{args.tile}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old in chunk_dir.glob("*.gpkg"):
        old.unlink()

    for i in range(n):
        part = todo.iloc[i * per:(i + 1) * per]
        if part.empty:
            continue
        part.to_file(chunk_dir / f"chunk_{i:02d}.gpkg", layer="basins", driver="GPKG")
    n = len(list(chunk_dir.glob("*.gpkg")))
    print(f"wrote {n} chunks of up to {per} basins -> {chunk_dir}")

    jobs = args.alaska / "jobs"
    jobs.mkdir(exist_ok=True)
    (args.alaska / "logs").mkdir(exist_ok=True)
    script = jobs / f"agg_{args.tile}_array.slurm"
    script.write_text(f"""#!/bin/bash
#SBATCH --job-name=agg_{args.tile}
#SBATCH --account={args.account}
#SBATCH --partition={args.partition}
#SBATCH --qos={args.qos}
#SBATCH --time={args.time}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem={args.mem}
#SBATCH --requeue
#SBATCH --array=0-{n - 1}
#SBATCH -o logs/agg_{args.tile}_%A_%a.out
#SBATCH -e logs/agg_{args.tile}_%A_%a.err

CONDA_BASE=$(conda info --base 2>/dev/null)
if [ -z "$CONDA_BASE" ]; then echo "FATAL: conda not found on PATH"; exit 1; fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate torch310env || {{ echo "FATAL: cannot activate torch310env"; exit 1; }}
cd {args.alaska}

IDX=$(printf "%02d" $SLURM_ARRAY_TASK_ID)
python scripts/aggregate_ak_era5.py \\
    --era5-dir {args.forcing_src / t['dir']} \\
    --basins-gpkg {chunk_dir}/chunk_$IDX.gpkg \\
    --out-dir {out_dir} \\
    --stem-prefix {t['prefix']} \\
    --checkpoint {out_dir}/.checkpoint_$IDX.csv
""")
    print(f"-> {script}")

    if args.dry_run:
        print("--dry-run: not submitted")
        return
    r = subprocess.run(["sbatch", "--parsable", str(script)],
                       capture_output=True, text=True, cwd=args.alaska)
    if r.returncode:
        print("sbatch failed:", r.stderr.strip())
        return
    jid = r.stdout.strip()
    print(f"submitted array job {jid} ({n} tasks)")
    print(f"  squeue -u $USER")
    print(f"  then: python scripts/submit_tile_chunks.py --tile {args.tile} "
          f"--chunks {args.chunks}   # re-run to catch stragglers")


if __name__ == "__main__":
    main()
