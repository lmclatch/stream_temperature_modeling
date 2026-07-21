"""
Mask the stream_temperature TARGET outside the open-water season in the merged
Alaska NeuralHydrology input files.

WHY: AK streams are ice-affected. Under ice, temperature is pinned near 0 deg C
(meaningless + trivially predictable) and discharge is uncomputed. The project
trains/evaluates on the OPEN-WATER season only. The basin selection (audit) used
a data-driven per-year open-water detection; this script applies the IDENTICAL
rule to the target so selection and training agree exactly.

WHAT IT DOES (per basin, in-place-safe via tmp+rename on the merged file):
  - reads merged <site>.nc (forcings + discharge + stream_temperature, 'date')
  - detects the open-water mask FROM the stream_temperature record using the
    audit's own detect_open_water_mask() (5-day median smooth, >1 deg C, longest
    contiguous run per year, >=30 days)
  - sets stream_temperature = NaN OUTSIDE the open-water season
  - leaves discharge and ALL forcing variables untouched (forcings must exist at
    every input hour; only the TARGET is masked)
  - NH then naturally skips timesteps with NaN target during train/eval

This imports detect_open_water_mask from audit_ak_basins.py so there is a single
source of truth for the open-water rule. If the audit's constants change, this
mask changes with it.

Usage:
    python mask_openwater.py \
        --merged-dir /uufs/.../nh_data_ak/merged \
        [--basins-csv /uufs/.../ak_basins_talk_25.csv] \
        [--dry-run]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

TIME_COORD = "date"
TARGET = "stream_temperature"

# Import the audit's open-water detector so the rule is identical (single source
# of truth). Path is resolved relative to this script's location by default.
AUDIT_PATH = Path(__file__).resolve().parent / "audit_ak_basins.py"


def _load_detector(audit_path: Path):
    spec = importlib.util.spec_from_file_location("audit_ak_basins", audit_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "detect_open_water_mask"):
        raise AttributeError(
            f"{audit_path} has no detect_open_water_mask(); cannot guarantee "
            "selection/training agreement.")
    return mod.detect_open_water_mask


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


def mask_basin(path: Path, detect_open_water_mask, dry_run: bool) -> dict:
    st = {"site": path.stem, "status": "", "t_before": 0, "t_after": 0,
          "frac_kept": 0.0, "error": "",
          "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    ds = xr.open_dataset(path)
    if TARGET not in ds.data_vars:
        st["status"] = "skip_no_target"; ds.close(); return st

    idx = pd.DatetimeIndex(ds[TIME_COORD].values)
    temp = pd.Series(ds[TARGET].values, index=idx)
    t_before = int(np.isfinite(temp.values).sum())

    # audit's exact open-water detection on the temperature record
    ow_mask = detect_open_water_mask(temp)            # True = inside open water
    ow_mask = ow_mask.reindex(idx, fill_value=False)  # align to file index

    masked = temp.where(ow_mask.values)               # NaN outside open water
    t_after = int(np.isfinite(masked.values).sum())

    st.update(t_before=t_before, t_after=t_after,
              frac_kept=round(t_after / t_before, 4) if t_before else 0.0)

    if dry_run:
        st["status"] = "dry_run"; ds.close(); return st

    ds[TARGET] = ((TIME_COORD,), masked.values.astype("float32"))
    ds[TARGET].attrs["open_water_masked"] = (
        "stream_temperature NaN outside open-water season "
        "(audit detect_open_water_mask: 5-day median smooth, >1C, longest "
        "contiguous run per year, >=30 days)")
    ds.attrs["open_water_masked_on"] = st["time"]

    tmp = path.with_suffix(".nc.tmp")
    ds.to_netcdf(tmp)
    ds.close()
    tmp.replace(path)
    st["status"] = "ok"
    return st


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merged-dir", required=True, type=Path)
    p.add_argument("--basins-csv", type=Path, default=None)
    p.add_argument("--audit-path", type=Path, default=AUDIT_PATH)
    p.add_argument("--dry-run", action="store_true",
                   help="report how much target each basin keeps, write nothing")
    args = p.parse_args()

    detect = _load_detector(args.audit_path)
    print(f"open-water detector loaded from {args.audit_path}")

    files = sorted(args.merged_dir.glob("*.nc"))
    if args.basins_csv:
        keep = _site_ids_from_csv(args.basins_csv)
        files = [f for f in files if f.stem in keep]
    print(f"{len(files)} basins | {'DRY RUN' if args.dry_run else 'WRITING'}")

    ckpt = args.merged_dir / ".mask_openwater_checkpoint.csv"
    n_ok = n_fail = 0
    for i, f in enumerate(files, 1):
        try:
            st = mask_basin(f, detect, args.dry_run)
        except Exception as e:
            import traceback
            st = {"site": f.stem, "status": "exception", "t_before": 0,
                  "t_after": 0, "frac_kept": 0.0,
                  "error": traceback.format_exc().splitlines()[-1],
                  "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if not args.dry_run:
            pd.DataFrame([st]).to_csv(ckpt, mode="a", header=not ckpt.exists(), index=False)
        s = st["status"]
        if s in ("ok", "dry_run"):
            n_ok += 1
            print(f"[{i}/{len(files)}] {f.stem}: {s} | "
                  f"T {st['t_before']} -> {st['t_after']} "
                  f"({st['frac_kept']*100:.0f}% kept open-water)")
        else:
            n_fail += 1
            print(f"[{i}/{len(files)}] {f.stem}: {s} -- {st['error']}")
    print(f"DONE. ok={n_ok} fail={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())