#!/usr/bin/env python
"""
Resumable ERA5-Land download for the Alaska stream-temperature forcing set.

Pulls hourly ERA5-Land from the Copernicus CDS as ONE NETCDF PER VARIABLE PER
MONTH, matching the file convention already used in
    /uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_forcing/

Handles two jobs with the same code path:
  * the missing INTERIOR box (62-66.5N, 153-129.5W) -- Tanana / upper Yukon,
    where only a partial 1980-1987 / 5-variable download exists
  * backfilling the 4 volumetric_soil_water_layer fields into the two boxes
    that are otherwise complete

RESUMABILITY
  Every (box, variable, year, month) is a separate CDS request writing a
  separate file. On startup the script inventories what already exists and
  validates it, then requests only what is missing or broken. Downloads land in
  a .tmp file and are atomically renamed on success, so a killed job can never
  leave a half-written netCDF that looks complete. Safe to cancel, requeue, or
  run repeatedly.

USAGE
  # what would it do? (no network, no downloads)
  python pull_era5_land_ak.py --box interior --vars all --dry-run

  # the interior box (Tanana / upper Yukon), everything
  python pull_era5_land_ak.py --box interior --vars all

  # soil moisture backfill into the existing complete boxes
  python pull_era5_land_ak.py --box main --vars soil
  python pull_era5_land_ak.py --box west --vars soil

  # re-open and check every existing file, not just the cached manifest
  python pull_era5_land_ak.py --box interior --vars all --verify-all

PREREQUISITES
  pip install "cdsapi>=0.7.2" xarray netcdf4
  ~/.cdsapirc containing:
      url: https://cds.climate.copernicus.eu/api
      key: <your-personal-access-token>
  You must also accept the ERA5-Land licence once, in the browser, on the
  dataset page -- requests fail with a licence error until you do.
"""

import argparse
import calendar
import json
import logging
import os
import random
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# ----------------------------------------------------------------------------
# CONFIG -- verify the three starred items against the existing directories
#          before the first real run (see --dry-run)
# ----------------------------------------------------------------------------

BASE = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/alaska_forcing")

# *** CHECK #1: directory names and file prefixes.
# The west box files carry an extra "west_" token in the stem; main and north
# appear not to. --dry-run prints sample filenames to compare against `ls`.
#
# CDS "area" is [North, West, South, East], degrees, negative west.
BOXES = {
    "main": {
        "dir": BASE / "era5_cds",
        "prefix": "era5land_",
        "area": [62.0, -153.0, 54.5, -129.5],   # SOUTHCENTRAL + SOUTHEAST
    },
    "west": {
        "dir": BASE / "era5_cds_west",
        "prefix": "era5land_west_",
        "area": [66.5, -178.0, 52.0, -153.0],   # SOUTHWEST + WEST
    },
    # NOTE: the on-disk directory is still "era5_cds_north", but the box is the
    # INTERIOR of Alaska -- Tanana / middle + upper Yukon, Fairbanks country.
    # It tops out at 66.5N, below the Arctic Circle (66.56N). No Arctic-draining
    # basins (Colville, Sag, Kuparuk) are anywhere near this extent.
    "interior": {
        "dir": BASE / "era5_cds_north",
        "prefix": "era5land_",
        "area": [66.5, -153.0, 62.0, -129.5],
    },
}

# *** CHECK #2: the filename template.
# Adjust if the existing files use e.g. "{var}_{year}{month:02d}.nc" with no
# underscore between year and month, or a different ordering.
FILENAME_TEMPLATE = "{prefix}{var}_{year}_{month:02d}.nc"

# CONFIRMED from disk: era5_cds and era5_cds_west both run 1980-01 .. 2025-12
# (552 months x 12 atmospheric vars = 6624 files). Matching this window keeps the
# training period identical across every basin.
START = (1980, 1)
END = (2025, 12)

DATASET = "reanalysis-era5-land"

# The 12 atmospheric variables already present in the complete boxes...
VARS_ATMOS = [
    "2m_dewpoint_temperature",
    "2m_temperature",
    "surface_net_solar_radiation",
    "surface_net_thermal_radiation",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "total_precipitation",
    "snow_depth_water_equivalent",
    "potential_evaporation",
    "snow_cover",
    "snowfall",
]
# ...plus the 4 that were never requested anywhere.
VARS_SOIL = [
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "volumetric_soil_water_layer_4",
]
VARS_SOILTEMP = [
    "soil_temperature_level_1",
    "soil_temperature_level_2",
    "soil_temperature_level_3",
    "soil_temperature_level_4",
    "skin_temperature",
]
VAR_SETS = {
    "all": VARS_ATMOS + VARS_SOIL + VARS_SOILTEMP,
    "atmos": VARS_ATMOS,
    "soil": VARS_SOIL,
    "soiltemp": VARS_SOILTEMP,
}

# CDS throttles per-user concurrency; 3-4 in flight is the practical sweet spot.
# More just means more requests sitting in the queue, not faster throughput.
DEFAULT_WORKERS = 3

MAX_ATTEMPTS = 5          # per file, across the whole run
MIN_BYTES = 20_000        # anything smaller is a truncated or error payload
BACKOFF_BASE = 30         # seconds, doubled each retry, plus jitter

_shutdown = threading.Event()
log = logging.getLogger("era5")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def month_range(start, end):
    """Inclusive (year, month) sequence."""
    y, m = start
    while (y, m) <= end:
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def expected_hours(year, month):
    return calendar.monthrange(year, month)[1] * 24


def target_path(box, var, year, month):
    cfg = BOXES[box]
    name = FILENAME_TEMPLATE.format(
        prefix=cfg["prefix"], var=var, year=year, month=month
    )
    return cfg["dir"] / name


def validate(path, year, month, deep=True):
    """
    Is this file a complete month of hourly data?

    Cheap checks always run. The deep check opens the file and counts the time
    axis, which is what actually catches a truncated download that happens to
    be over the size threshold.
    """
    if not path.exists():
        return False, "missing"
    if path.stat().st_size < MIN_BYTES:
        return False, f"too small ({path.stat().st_size} B)"
    if not deep:
        return True, "ok (size only)"
    try:
        import xarray as xr
    except ImportError:
        sys.exit("FATAL: xarray is not installed in this environment.\n"
                 "Without it every existing file is reported invalid and would "
                 "be re-downloaded.\n  conda activate torch310env")
    try:
        with xr.open_dataset(path) as ds:
            # new CDS delivers 'valid_time'; older files use 'time'
            tname = next(
                (t for t in ("valid_time", "time") if t in ds.dims), None
            )
            if tname is None:
                return False, "no time dimension"
            n = ds.sizes[tname]
            want = expected_hours(year, month)
            if n != want:
                return False, f"{n} timesteps, expected {want}"
            if not ds.data_vars:
                return False, "no data variables"
    except Exception as exc:
        return False, f"unreadable: {type(exc).__name__}"
    return True, "ok"


class Manifest:
    """
    Cache of files already verified good, so restarts don't re-open thousands
    of netCDFs. Keyed by filename, storing size+mtime so an externally changed
    file is re-checked.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
            except Exception:
                log.warning("manifest unreadable, starting fresh")

    def trusts(self, path):
        rec = self.data.get(path.name)
        if not rec or not path.exists():
            return False
        st = path.stat()
        return rec.get("size") == st.st_size and rec.get("mtime") == int(st.st_mtime)

    def mark(self, path):
        st = path.stat()
        with self.lock:
            self.data[path.name] = {
                "size": st.st_size,
                "mtime": int(st.st_mtime),
                "verified": datetime.utcnow().isoformat(timespec="seconds"),
            }

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=0, sort_keys=True))
            os.replace(tmp, self.path)


# ----------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------

def build_request(var, year, month, area):
    return {
        "variable": [var],
        "year": str(year),
        "month": f"{month:02d}",
        "day": [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)],
        "time": [f"{h:02d}:00" for h in range(24)],   # hourly, full day
        "area": area,                                  # [N, W, S, E]
        "grid": [0.1, 0.1],                            # native ERA5-Land
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def fetch_one(client, box, var, year, month, manifest):
    """Download a single variable-month. Returns (status, message)."""
    path = target_path(box, var, year, month)
    # Download to NODE-LOCAL disk, never straight to NFS. Writing a multi-MB
    # stream directly onto the group volume produces
    #     OSError: [Errno 116] Stale file handle
    # partway through, on essentially every file. Local write + single copy at
    # the end keeps NFS involvement to one short atomic-ish operation.
    local_dir = Path(os.environ.get("SLURM_SCRATCH")
                     or os.environ.get("TMPDIR")
                     or "/tmp") / f"era5_{os.getpid()}"
    local_dir.mkdir(parents=True, exist_ok=True)
    tmp = local_dir / f"{path.stem}.{threading.get_ident()}.tmp"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if _shutdown.is_set():
            return "aborted", "shutdown requested"
        try:
            req = build_request(var, year, month, BOXES[box]["area"])
            client.retrieve(DATASET, req).download(str(tmp))

            ok, why = validate(tmp, year, month, deep=True)
            if not ok:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"downloaded file failed validation: {why}")

            # local -> NFS. shutil.copy2 then rename on the destination side;
            # a stale handle here fails the whole file cleanly rather than
            # leaving a truncated netCDF behind.
            import shutil
            staged = path.with_suffix(path.suffix + f".{os.getpid()}.staging")
            shutil.copy2(tmp, staged)
            os.replace(staged, path)
            tmp.unlink(missing_ok=True)
            manifest.mark(path)
            return "downloaded", f"{path.name} ({path.stat().st_size/1e6:.1f} MB)"

        except Exception as exc:
            tmp.unlink(missing_ok=True)
            for leftover in (path.parent).glob(f"*.{os.getpid()}.staging"):
                leftover.unlink(missing_ok=True)
            if attempt == MAX_ATTEMPTS:
                return "failed", f"{path.name}: {type(exc).__name__}: {exc}"
            wait = BACKOFF_BASE * (2 ** (attempt - 1)) + random.uniform(0, 15)
            log.warning(
                "%s attempt %d/%d failed (%s); retrying in %.0fs",
                path.name, attempt, MAX_ATTEMPTS, type(exc).__name__, wait,
            )
            if _shutdown.wait(wait):
                return "aborted", "shutdown during backoff"

    return "failed", f"{path.name}: exhausted attempts"


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box", required=True,
                    choices=sorted(BOXES) + ["north"],
                    help="main=southcentral+southeast, west=southwest+west, "
                         "interior=Tanana/upper Yukon ('north' is a deprecated alias)")
    ap.add_argument("--vars", default="all", choices=sorted(VAR_SETS))
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--dry-run", action="store_true",
                    help="inventory only: print what is missing, download nothing")
    ap.add_argument("--verify-all", action="store_true",
                    help="ignore the manifest and re-open every existing file")
    ap.add_argument("--outdir",
                    help="write here instead of the box's default directory. "
                         "Use when the group directory is not writable. Files "
                         "keep the same names, so the two can be merged later.")
    ap.add_argument("--start", help="YYYY-MM, overrides START")
    ap.add_argument("--end", help="YYYY-MM, overrides END")
    args = ap.parse_args()

    if args.box == "north":
        print("note: --box north is now --box interior (same extent); continuing")
        args.box = "interior"

    cfg = BOXES[args.box]
    src = cfg["dir"]                       # canonical location, always READ
    outdir = Path(args.outdir) if args.outdir else src   # where we WRITE
    outdir.mkdir(parents=True, exist_ok=True)

    # Preflight: fail now, with a useful message, rather than mid-download.
    probe = outdir / f".wtest_{os.getpid()}"
    try:
        probe.touch()
        probe.unlink()
    except OSError as exc:
        print(f"ERROR: cannot write to {outdir}\n  {exc}\n\n"
              f"Either ask for group write access:\n"
              f"    chmod g+w {outdir}\n"
              f"or send output somewhere you own:\n"
              f"    --outdir ~/alaska_forcing/{src.name}\n", file=sys.stderr)
        return 2

    log_path = Path(args.outdir) if args.outdir else Path.cwd()
    log_path.mkdir(parents=True, exist_ok=True)
    log_path = log_path / f"pull_{args.box}_{args.vars}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path),
        ],
    )

    start = tuple(int(x) for x in args.start.split("-")) if args.start else START
    end = tuple(int(x) for x in args.end.split("-")) if args.end else END
    variables = VAR_SETS[args.vars]
    months = list(month_range(start, end))

    log.info("box=%s dir=%s", args.box, outdir)
    log.info("area [N,W,S,E]=%s  grid=0.1  hourly", cfg["area"])
    log.info("%d variables x %d months = %d files",
             len(variables), len(months), len(variables) * len(months))

    # clear tmp litter left by any previously killed run
    stale = [t for t in outdir.glob("*.tmp") if time.time() - t.stat().st_mtime > 3600]
    for t in stale:
        t.unlink(missing_ok=True)
    if stale:
        log.info("removed %d stale .tmp files from an earlier run", len(stale))

    manifest = Manifest(outdir / f".manifest_{args.box}.json")

    # ---- inventory -------------------------------------------------------
    todo, good, broken = [], 0, []
    for var in variables:
        for (y, m) in months:
            p = target_path(args.box, var, y, m)
            if outdir != src:
                # a file already present in the canonical dir counts as done,
                # even though new downloads land in outdir
                canonical = src / p.name
                if canonical.exists():
                    ok, _ = validate(canonical, y, m, deep=True)
                    if ok:
                        good += 1
                        continue
                p = outdir / p.name
            if manifest.trusts(p) and not args.verify_all:
                good += 1
                continue
            ok, why = validate(p, y, m, deep=True)
            if ok:
                manifest.mark(p)
                good += 1
            else:
                if why != "missing":
                    broken.append((p.name, why))
                todo.append((var, y, m))
    manifest.save()

    log.info("already complete: %d", good)
    log.info("to download:      %d", len(todo))
    if broken:
        log.warning("existing but invalid, will re-download: %d", len(broken))
        for name, why in broken[:10]:
            log.warning("   %s -- %s", name, why)
        if len(broken) > 10:
            log.warning("   ... and %d more", len(broken) - 10)

    if args.dry_run:
        log.info("--- DRY RUN, sample of filenames this would create ---")
        for var, y, m in todo[:5]:
            log.info("   %s", target_path(args.box, var, y, m).name)
        log.info("Compare these against `ls %s | head` before the real run.", outdir)
        return 0

    if not todo:
        log.info("nothing to do -- box is complete")
        return 0

    # ---- graceful shutdown (SLURM preemption / Ctrl-C) --------------------
    def _sig(signum, frame):
        log.warning("signal %d received; finishing in-flight requests", signum)
        _shutdown.set()
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    import cdsapi
    client = cdsapi.Client(quiet=True, wait_until_complete=True)

    counts = {"downloaded": 0, "failed": 0, "aborted": 0}
    failures = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(fetch_one, client, args.box, v, y, m, manifest): (v, y, m)
            for (v, y, m) in todo
        }
        for i, fut in enumerate(as_completed(futs), 1):
            status, msg = fut.result()
            counts[status] += 1
            if status == "downloaded":
                log.info("[%d/%d] %s", i, len(todo), msg)
            elif status == "failed":
                log.error("[%d/%d] FAILED %s", i, len(todo), msg)
                failures.append(msg)
            if i % 25 == 0:
                manifest.save()

    manifest.save()
    if failures:
        fp = outdir / f"failures_{args.box}_{args.vars}.txt"
        fp.write_text("\n".join(failures))
        log.error("wrote %d failures to %s", len(failures), fp)

    mins = (time.time() - t0) / 60
    log.info("done in %.1f min -- downloaded=%d failed=%d aborted=%d",
             mins, counts["downloaded"], counts["failed"], counts["aborted"])
    log.info("re-run the same command to pick up anything missing")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
