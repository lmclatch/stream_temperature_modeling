"""
Stages 1-3 of the impacted-basins discovery pipeline (CONUS GAGES-II).

From the GAGES-II gauge universe, find candidates that (a) were established,
recently-active gauges as of 2009, and (b) report BOTH sub-daily water
temperature (00010) and discharge (00060) in NWIS. Cheap discovery pass using
NWIS what_sites (availability), not full data pulls. Stage 4 (sbatch) does the
expensive per-basin IV pull + n_years/pct_missing/open-water thresholds.

Robustness: NWIS occasionally drops the TLS handshake under rapid sequential
queries (SSLError). Each per-state query retries with exponential backoff so a
transient drop does not silently zero out a state. States that still fail after
all retries are reported at the end and can be re-run.

Output: impacted_candidates.csv (small gauge-ID list, safe for the repo).
Big data starts at stage 4.

Usage:
    python discover_impacted_basins.py --out-dir <dir> [--min-recent-years 10]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

try:
    from dataretrieval import nwis
except ImportError:
    print("ERROR: dataretrieval not installed. Run: pip install dataretrieval",
          file=sys.stderr)
    sys.exit(1)

ATTR = Path("/uufs/chpc.utah.edu/common/home/u1566670/hydroinformatics/stream_temperature_modeling/conus/data/camelsh_attributes/attributes")
FLOWREC = ATTR / "attributes_gageii_FlowRec.csv"

PARAM_T = "00010"
PARAM_Q = "00060"
PER_STATE_DELAY_S = 1.0
MAX_RETRIES = 4
BACKOFF_BASE_S = 2.0

CONUS_STATES = [
    "AL","AZ","AR","CA","CO","CT","DE","DC","FL","GA","ID","IL","IN","IA","KS",
    "KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM",
    "NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT","VA",
    "WA","WV","WI","WY",
]


def load_flow_filtered_gagesii(min_recent_years: int) -> set:
    fr = pd.read_csv(FLOWREC, dtype={"STAID": str})
    fr["STAID"] = fr["STAID"].str.zfill(8)
    n_total = len(fr)
    active = fr["ACTIVE09"].astype(str).str.lower() == "yes"
    recent = pd.to_numeric(fr["FLOWYRS_1990_2009"], errors="coerce") >= min_recent_years
    kept = set(fr.loc[active & recent, "STAID"])
    print(f"Stage 1-2: {n_total} GAGES-II gauges -> {len(kept)} after FlowRec "
          f"soft filter (ACTIVE09=yes, FLOWYRS_1990_2009>={min_recent_years})")
    return kept


def sites_with_iv_param(state: str, param: str):
    """(sites, ok). Retries transient errors with backoff."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df, _ = nwis.what_sites(
                stateCd=state, parameterCd=param, siteType="ST",
                hasDataTypeCd="iv")
            if df is None or len(df) == 0 or "site_no" not in df.columns:
                return set(), True
            return set(df["site_no"].astype(str).str.zfill(8)), True
        except Exception as e:
            if attempt < MAX_RETRIES:
                wait = BACKOFF_BASE_S * (2 ** (attempt - 1))
                print(f"  {state}/{param}: {e.__class__.__name__} "
                      f"(attempt {attempt}/{MAX_RETRIES}), retrying in {wait:.0f}s",
                      file=sys.stderr)
                time.sleep(wait)
            else:
                print(f"  {state}/{param}: FAILED after {MAX_RETRIES} attempts "
                      f"({e.__class__.__name__})", file=sys.stderr)
                return set(), False
    return set(), False


def discover_sites_with_param(param: str, label: str, restrict_to=None):
    print(f"\nStage 3: querying NWIS for {label} ({param}) across "
          f"{len(CONUS_STATES)} states...")
    found = set()
    failed = []
    for i, st in enumerate(CONUS_STATES, 1):
        sids, ok = sites_with_iv_param(st, param)
        if not ok:
            failed.append(st)
        if restrict_to is not None:
            sids &= restrict_to
        found |= sids
        flag = "" if ok else "  <-- FAILED"
        print(f"  [{i}/{len(CONUS_STATES)}] {st}: {len(sids)} {label} sites "
              f"(running total {len(found)}){flag}")
        time.sleep(PER_STATE_DELAY_S)
    return found, failed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--min-recent-years", type=int, default=10)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    flow_set = load_flow_filtered_gagesii(args.min_recent_years)

    temp_sites, temp_failed = discover_sites_with_param(
        PARAM_T, "temperature", restrict_to=flow_set)
    print(f"\n{len(temp_sites)} flow-filtered gauges also have sub-daily temperature")

    q_sites, q_failed = discover_sites_with_param(
        PARAM_Q, "discharge", restrict_to=temp_sites)
    colocated = temp_sites & q_sites
    print(f"\n=== CANDIDATES: {len(colocated)} gauges with flow record + "
          f"co-located sub-daily T and Q ===")

    if temp_failed or q_failed:
        print("\n*** WARNING: some states failed all retries -- "
              "candidate count is INCOMPLETE ***")
        if temp_failed:
            print(f"  temperature-pass failures: {temp_failed}")
        if q_failed:
            print(f"  discharge-pass failures:   {q_failed}")
        print("  Re-run to pick these up (or the count is a floor, not final).")

    fr = pd.read_csv(FLOWREC, dtype={"STAID": str})
    fr["STAID"] = fr["STAID"].str.zfill(8)
    out = fr[fr["STAID"].isin(colocated)][
        ["STAID", "ACTIVE09", "FLOWYRS_1990_2009", "FLOW_PCT_EST_VALUES"]].copy()
    out = out.rename(columns={"STAID": "site_no"}).sort_values("site_no")

    out_path = args.out_dir / "impacted_candidates.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {out_path} ({len(out)} candidates)")
    if temp_failed or q_failed:
        print("NOTE: incomplete due to failed states above -- re-run before "
              "treating this as final.")
    return 0


if __name__ == "__main__":
    sys.exit(main())