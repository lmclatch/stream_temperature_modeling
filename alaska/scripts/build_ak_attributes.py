"""
Build matched static-attribute tables for the AK vs CONUS stream temperature
LSTM comparison, drawn from the identical HydroATLAS + Caravan schema as
distributed in Caravan. Using one consistent attribute source for both regions
makes the cross-region attribute-importance comparison commensurable (same
definitions, same derivation) rather than confounded by differing attribute
methods (e.g. CAMELS vs HydroATLAS).

Inputs (Caravan attribute dirs, per region):
    <caravan>/attributes/alaska/attributes_hydroatlas_alaska.csv   (295 cols)
    <caravan>/attributes/alaska/attributes_caravan_alaska.csv      (climate idx)
    <caravan>/attributes/camels/attributes_hydroatlas_camels.csv
    <caravan>/attributes/camels/attributes_caravan_camels.csv

Caravan gauge_id format is "<collection>_<usgs_site>" (e.g. alaska_15008000,
camels_01013500). We strip the collection prefix to recover the bare USGS site
number, which is the join key to the selected-basin lists from the audits.

Outputs:
    <out-dir>/attributes_ak.csv      selected AK basins, merged hydroatlas+caravan
    <out-dir>/attributes_conus.csv   selected CONUS basins, same columns
    <out-dir>/attributes_common_columns.txt   the shared column set used

Usage:
    python build_attributes.py \\
        --caravan-attr-dir /uufs/.../CARAVAN/caravan_unified/attributes \\
        --ak-basins  alaska/data/ak_basin_audit_selected.csv \\
        --conus-basins conus/<your CONUS basin list>.csv \\
        --out-dir alaska/data/attributes

If --conus-basins is omitted, only the AK table is built (useful now, before
you've decided the CONUS basin list for the comparison).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def strip_prefix(gauge_id: str) -> str:
    """alaska_15008000 -> 15008000 ; camels_01013500 -> 01013500."""
    s = str(gauge_id)
    return s.split("_", 1)[1] if "_" in s else s


def load_region_attributes(attr_dir: Path, collection: str) -> pd.DataFrame:
    """Load and merge the hydroatlas + caravan attribute files for one Caravan
    collection (e.g. 'alaska', 'camels'). Returns one row per basin keyed by a
    bare USGS site number in column 'site_no'."""
    hydro_path = attr_dir / collection / f"attributes_hydroatlas_{collection}.csv"
    carav_path = attr_dir / collection / f"attributes_caravan_{collection}.csv"

    if not hydro_path.exists():
        raise FileNotFoundError(f"Missing {hydro_path}")
    hydro = pd.read_csv(hydro_path)
    merged = hydro

    # Merge Caravan-derived climate indices (frac_snow, aridity, etc.) if present
    if carav_path.exists():
        carav = pd.read_csv(carav_path)
        overlap = [c for c in carav.columns
                   if c in merged.columns and c != "gauge_id"]
        carav = carav.drop(columns=overlap)
        merged = merged.merge(carav, on="gauge_id", how="outer")
    else:
        print(f"  NOTE: no caravan-index file for {collection}; "
              f"hydroatlas only", file=sys.stderr)

    merged["site_no"] = merged["gauge_id"].map(strip_prefix)
    # Zero-pad to 8 chars to match USGS convention (AK sites are 8-digit 15xxxxxx)
    merged["site_no"] = merged["site_no"].astype(str).str.zfill(8)
    return merged


def load_selected_sites(basins_csv: Path) -> list[str]:
    """Read a selected-basin list and return zero-padded USGS site numbers.
    Tolerant of common column names (site_no, gauge_id, StationID, basin)."""
    df = pd.read_csv(basins_csv, dtype=str)
    candidates = ["site_no", "gauge_id", "StationID", "station_id",
                  "basin", "basin_id", "gage", "gage_id"]
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        raise KeyError(
            f"No recognizable site-ID column in {basins_csv}. "
            f"Columns: {list(df.columns)}")
    sites = df[col].map(strip_prefix).astype(str).str.zfill(8)
    return sorted(set(sites))


def build_table(attr_dir: Path, collection: str, selected_sites: list[str],
                region_label: str) -> pd.DataFrame:
    """Filter a region's attributes to the selected basins, reporting coverage."""
    attrs = load_region_attributes(attr_dir, collection)
    have = set(attrs["site_no"])
    want = set(selected_sites)
    matched = sorted(want & have)
    missing = sorted(want - have)

    print(f"\n[{region_label}] {len(matched)} of {len(want)} selected basins "
          f"have Caravan attributes")
    if missing:
        print(f"  {len(missing)} selected basins NOT in Caravan {collection}: "
              f"{missing[:10]}{' ...' if len(missing) > 10 else ''}")
        print(f"  (these would need attributes derived separately, or be "
              f"dropped from the attribute analysis)")

    table = attrs[attrs["site_no"].isin(matched)].copy()
    table = table.sort_values("site_no").reset_index(drop=True)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--caravan-attr-dir", type=Path, required=True,
                        help="Caravan attributes dir (contains alaska/, camels/)")
    parser.add_argument("--ak-basins", type=Path, required=True,
                        help="Selected AK basin list (from audit)")
    parser.add_argument("--ak-collection", default="alaska")
    parser.add_argument("--conus-basins", type=Path, default=None,
                        help="Selected CONUS basin list (optional)")
    parser.add_argument("--conus-collection", default="camels")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- AK ---
    ak_sites = load_selected_sites(args.ak_basins)
    ak_table = build_table(args.caravan_attr_dir, args.ak_collection,
                           ak_sites, "AK")
    ak_out = args.out_dir / "attributes_ak.csv"
    ak_table.to_csv(ak_out, index=False)
    print(f"  Wrote {ak_out} ({len(ak_table)} basins, {len(ak_table.columns)} cols)")

    conus_table = None
    if args.conus_basins:
        conus_sites = load_selected_sites(args.conus_basins)
        conus_table = build_table(args.caravan_attr_dir, args.conus_collection,
                                  conus_sites, "CONUS")
        conus_out = args.out_dir / "attributes_conus.csv"
        conus_table.to_csv(conus_out, index=False)
        print(f"  Wrote {conus_out} ({len(conus_table)} basins, "
              f"{len(conus_table.columns)} cols)")

    # --- Report the common column set (the commensurable comparison basis) ---
    if conus_table is not None:
        common = [c for c in ak_table.columns if c in conus_table.columns]
        only_ak = [c for c in ak_table.columns if c not in conus_table.columns]
        only_conus = [c for c in conus_table.columns if c not in ak_table.columns]
        print(f"\nColumn commensurability:")
        print(f"  common to both regions: {len(common)}")
        if only_ak:
            print(f"  AK-only columns: {only_ak}")
        if only_conus:
            print(f"  CONUS-only columns: {only_conus}")
        cols_path = args.out_dir / "attributes_common_columns.txt"
        cols_path.write_text("\n".join(common))
        print(f"  Wrote shared column list to {cols_path}")
        print(f"\nUse the common columns for the cross-region importance "
              f"analysis to keep it commensurable.")


if __name__ == "__main__":
    main()