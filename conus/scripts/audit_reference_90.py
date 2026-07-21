"""
Audit the 90 stream-temperature basins against GAGES-II reference classification
and dam attributes (from the CAMELSH attribute bundle).

For each basin, merges:
  - CLASS (Ref / Non-ref) and HYDRO_DISTURB_INDX from attributes_gageii_Bas_Classif.csv
  - dam count / storage from attributes_gageii_HydroMod_Dams.csv (columns auto-detected)

Classifies each basin:
  - confirmed_reference : CLASS=Ref, no upstream dams, low disturbance
  - borderline          : CLASS=Ref but has dam(s) or elevated disturbance index
  - FLAGGED_nonref      : CLASS=Non-ref (unexpected for CAMELS basins)
  - NOT_IN_GAGESII      : basin not found in GAGES-II (gauge-id mismatch to investigate)

Writes reference_audit_90basins.csv and prints a summary.

Usage:
    python audit_reference_90.py
"""

import pandas as pd
from pathlib import Path

# --- paths ---
ATTR = Path("/uufs/chpc.utah.edu/common/home/u1566670/hydroinformatics/stream_temperature_modeling/conus/data/camelsh_attributes/attributes")
BASIN_LIST = "/uufs/chpc.utah.edu/common/home/u1566670/hydroinformatics/stream_temperature_modeling/conus/camels_temperature_availability_hourly.csv"
OUT = Path("/uufs/chpc.utah.edu/common/home/u1566670/hydroinformatics/stream_temperature_modeling/conus/data/reference_audit_90basins.csv")

# --- the 90 basins (same filter as the attribute-pull script) ---
df = pd.read_csv(BASIN_LIST, dtype={"site": str})
keep = df[(df["has_temp"] == True) & (df["n_years"] >= 4.0) & (df["pct_missing"] < 10.0)]
my_basins = sorted(keep["site"].str.zfill(8).unique())
print(f"Target basins: {len(my_basins)}")

# --- GAGES-II classification ---
clf = pd.read_csv(ATTR / "attributes_gageii_Bas_Classif.csv", dtype={"STAID": str})
clf["STAID"] = clf["STAID"].str.zfill(8)
clf = clf[["STAID", "CLASS", "HYDRO_DISTURB_INDX"]].copy()

# --- GAGES-II dams (auto-detect which columns exist) ---
dams = pd.read_csv(ATTR / "attributes_gageii_HydroMod_Dams.csv", dtype={"STAID": str})
dams["STAID"] = dams["STAID"].str.zfill(8)
dam_cols_wanted = ["NDAMS_2009", "MAJ_NDAMS_2009", "STOR_NID_2009",
                   "STOR_NOR_2009", "DDENS_2009", "RAW_DIS_NEAREST_DAM"]
dam_cols = [c for c in dam_cols_wanted if c in dams.columns]
print(f"Dam columns found: {dam_cols}")
dams = dams[["STAID"] + dam_cols].copy()

# --- merge onto the 90 ---
audit = pd.DataFrame({"gauge_id": my_basins})
audit = audit.merge(clf, left_on="gauge_id", right_on="STAID", how="left")
audit = audit.merge(dams, left_on="gauge_id", right_on="STAID", how="left",
                    suffixes=("", "_dam"))
audit = audit.drop(columns=[c for c in audit.columns if c.startswith("STAID")])

# numeric coercion
for c in ["HYDRO_DISTURB_INDX"] + dam_cols:
    if c in audit.columns:
        audit[c] = pd.to_numeric(audit[c], errors="coerce")

# --- classify ---
def status(row):
    if pd.isna(row["CLASS"]):
        return "NOT_IN_GAGESII"
    if str(row["CLASS"]).strip().lower().startswith("non"):
        return "FLAGGED_nonref"
    nd = row.get("NDAMS_2009", 0)
    di = row.get("HYDRO_DISTURB_INDX", 0)
    if (pd.notna(nd) and nd > 0) or (pd.notna(di) and di >= 10):
        return "borderline"
    return "confirmed_reference"

audit["audit_status"] = audit.apply(status, axis=1)
audit = audit.sort_values(["audit_status", "HYDRO_DISTURB_INDX"], ascending=[True, False])

# --- write + summarize ---
audit.to_csv(OUT, index=False)
print(f"\nWrote {OUT}")
print("\n=== AUDIT SUMMARY ===")
print(audit["audit_status"].value_counts().to_string())
print(f"\nMedian HYDRO_DISTURB_INDX (all {len(audit)}): {audit['HYDRO_DISTURB_INDX'].median():.1f}")

flagged = audit[audit["audit_status"] != "confirmed_reference"]
if len(flagged):
    print(f"\n=== {len(flagged)} basins worth a look ===")
    show = ["gauge_id", "CLASS", "HYDRO_DISTURB_INDX"] + [c for c in dam_cols if c in audit.columns]
    print(flagged[show].to_string(index=False))
else:
    print("\nAll basins confirmed reference: CLASS=Ref, no dams, low disturbance.")