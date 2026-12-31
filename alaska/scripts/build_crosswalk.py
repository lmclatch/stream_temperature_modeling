#!/usr/bin/env python
"""build_crosswalk.py -- one table mapping every spelling of every basin.

The same station appears under several identifiers across this project:

    AKTEMP_136    basin_id: the .nc filename, the attribute table, the metrics
    AKTEMP:136    station:  station_basins.gpkg
    136           id:       bare, in some exports
    15236900      USGS site numbers, sometimes zero-padded, sometimes not
    661747151065800 (KNT65)   long USGS site number with a short field name
    Kanuti River  name

A join on the wrong one returns an empty frame and raises nothing, so every
figure and diagnostic script in this project has re-solved the problem
locally. This builds the mapping once, verifies it against the files the model
actually reads, and writes it to disk so nothing has to guess again.

The ground truth is deliberately **the .nc filenames in the data directory the
config points at** -- not any metadata table. Those filenames are what
NeuralHydrology keys on, so a basin that is not a filename does not exist as
far as the model is concerned, whatever a spreadsheet says.

Usage
-----
  python build_crosswalk.py                          # defaults below
  python build_crosswalk.py --stations data/station_groups.csv
  python build_crosswalk.py --metrics results/kfold_217_seeds/kfold_ak_no_q_seed1_fixed.csv

Outputs
-------
  <out>/basin_crosswalk.csv   one row per basin, every known spelling
  <out>/crosswalk_report.txt  what matched, what did not, and any ambiguity
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

G2 = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/hourly_streamtemp")

# columns in a station table that might carry an identifier, in the order
# worth trying; the first one that resolves wins
ID_COLS = ["basin_id", "station", "id", "site_no", "site_id", "gauge_id",
           "STAID", "sitenumber", "station_id"]

# descriptive columns worth carrying into the crosswalk if present
CARRY = ["source", "name", "waterbody", "lat", "lon", "n_years", "fold_group",
         "polygon_source", "pct_diff_published", "NA_L1NAME"]


def variants(token) -> set[str]:
    """Every spelling one identifier might appear as.

    Deliberately generous: it is cheap to try an extra key and expensive to
    miss a match silently. Ambiguity introduced by the generosity is detected
    and reported rather than resolved by guessing.
    """
    t = str(token).strip()
    if not t or t.lower() in {"nan", "none", "<na>"}:
        return set()
    out = {t}

    # AKTEMP:136 / AKTEMP_136 / AKTEMP 136 / aktemp-136  ->  all three forms
    m = re.match(r"^(AKTEMP)\s*[:_\-]?\s*(\d+)$", t, re.I)
    if m:
        n = m.group(2)
        out |= {f"AKTEMP_{n}", f"AKTEMP:{n}", n, n.lstrip("0") or "0"}

    # a bare number could be an AKTEMP index or a USGS site number
    if t.isdigit():
        out |= {f"AKTEMP_{t}", f"AKTEMP:{t}", t.lstrip("0") or "0"}
        if len(t) <= 8:
            out.add(t.zfill(8))          # USGS sites are conventionally 8 wide

    # "661747151065800 (KNT65)" -- long site number with a field name attached
    m = re.match(r"^(\d+)\s*\(([^)]+)\)$", t)
    if m:
        out |= {m.group(1), m.group(2).strip(), m.group(2).strip().upper()}

    return {v for v in out if v}


def canonical_set(ts_dir: Path) -> list[str]:
    files = sorted(ts_dir.glob("*.nc"))
    if not files:
        sys.exit(f"no .nc files under {ts_dir} -- is --data-dir right?")
    return [f.stem for f in files]


def build_alias_map(canon: list[str]) -> tuple[dict[str, str], list[str]]:
    """alias -> canonical basin_id, plus any alias claimed by two basins."""
    amap: dict[str, str] = {}
    clashes: list[str] = []
    for b in canon:
        for v in variants(b):
            if v in amap and amap[v] != b:
                clashes.append(f"{v!r} claimed by both {amap[v]} and {b}")
                continue
            amap[v] = b
    return amap, clashes


def resolve(token, amap: dict[str, str]) -> str | None:
    for v in variants(token):
        if v in amap:
            return amap[v]
    return None


def read_table(p: Path) -> pd.DataFrame:
    """Read a station table from .csv or a geo format, as plain attributes."""
    if p.suffix.lower() in {".csv", ".txt", ".tsv"}:
        sep = "\t" if p.suffix.lower() == ".tsv" else ","
        return pd.read_csv(p, sep=sep, dtype=str)
    for mod, fn in (("geopandas", "read_file"), ("pyogrio", "read_dataframe")):
        try:
            m = __import__(mod)
            df = getattr(m, fn)(p)
            return pd.DataFrame(df.drop(columns=df.columns.intersection(
                ["geometry", "Shape"]))).astype(str)
        except ImportError:
            continue
    sys.exit(
        f"cannot read {p.name}: neither geopandas nor pyogrio is installed.\n"
        f"Export it to CSV once and pass that instead, e.g.\n"
        f"  python -c \"import geopandas as g; "
        f"g.read_file('{p}').drop(columns='geometry')"
        f".to_csv('station_groups.csv', index=False)\"")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path,
                    default=G2 / "nh_data_ak_217_screened",
                    help="the directory the config's data_dir points at")
    ap.add_argument("--stations", type=Path, default=None,
                    help="station_basins.gpkg or station_groups.csv")
    ap.add_argument("--attributes", type=Path, default=None,
                    help="attributes.csv (defaults to <data-dir>/attributes/)")
    ap.add_argument("--metrics", type=Path, default=None,
                    help="a per-basin metrics CSV, to prove it joins")
    ap.add_argument("--out-dir", type=Path, default=Path("results/crosswalk"))
    args = ap.parse_args()

    ts = args.data_dir / "time_series"
    canon = canonical_set(ts)
    amap, clashes = build_alias_map(canon)

    lines: list[str] = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"ground truth: {len(canon)} .nc files in {ts}")
    say(f"             {len(amap)} alias keys generated")
    if clashes:
        say(f"\n!! {len(clashes)} ambiguous alias(es) -- resolved to the first "
            f"basin seen, which may be wrong:")
        for c in clashes[:20]:
            say(f"     {c}")
    say()

    X = pd.DataFrame({"basin_id": canon})
    X["nc_file"] = [f"{b}.nc" for b in canon]
    X["kind"] = ["AKTEMP" if b.upper().startswith("AKTEMP") else "USGS"
                 for b in canon]
    say("by source: " + ", ".join(
        f"{k} {v}" for k, v in X.kind.value_counts().items()))

    # ---- attributes table ----------------------------------------------
    attr_p = args.attributes or (args.data_dir / "attributes" /
                                 "attributes.csv")
    if attr_p.exists():
        A = pd.read_csv(attr_p, dtype=str)
        key = next((c for c in ("basin", *ID_COLS) if c in A.columns), None)
        if key is None:
            say(f"\n{attr_p.name}: no identifier column in {list(A.columns)[:8]}")
        else:
            A["_canon"] = A[key].map(lambda t: resolve(t, amap))
            hit = A._canon.notna().sum()
            say(f"\n{attr_p.name}: keyed on {key!r}, "
                f"{hit}/{len(A)} rows resolved")
            miss = A.loc[A._canon.isna(), key].head(10).tolist()
            if miss:
                say(f"  unresolved: {miss}")
            X["in_attributes"] = X.basin_id.isin(A._canon.dropna())
            absent = X.loc[~X.in_attributes, "basin_id"].tolist()
            if absent:
                say(f"  !! {len(absent)} basins have NO attribute row: "
                    f"{absent[:10]}")
    else:
        say(f"\nno attributes table at {attr_p}")

    # ---- station table -------------------------------------------------
    if args.stations and args.stations.exists():
        S = read_table(args.stations)
        say(f"\n{args.stations.name}: {len(S)} rows, "
            f"columns {list(S.columns)[:14]}")
        tried = [c for c in ID_COLS if c in S.columns]
        if not tried:
            say(f"  no recognised identifier column; add one to ID_COLS")
        else:
            S["_canon"] = None
            for c in tried:
                need = S._canon.isna()
                if not need.any():
                    break
                S.loc[need, "_canon"] = S.loc[need, c].map(
                    lambda t: resolve(t, amap))
                say(f"  after {c!r}: {S._canon.notna().sum()}/{len(S)} resolved")
            dup = S.loc[S._canon.notna(), "_canon"]
            if dup.duplicated().any():
                d = dup[dup.duplicated(keep=False)].value_counts()
                say(f"  !! {len(d)} basin(s) matched by more than one row: "
                    f"{dict(list(d.items())[:6])}")
            keep = ["_canon"] + [c for c in (*ID_COLS, *CARRY)
                                 if c in S.columns]
            M = (S.loc[S._canon.notna(), keep]
                 .drop_duplicates("_canon")
                 .rename(columns={"_canon": "basin_id",
                                  "basin_id": "basin_id_src"}))
            X = X.merge(M, on="basin_id", how="left")
            unmatched = X.basin_id.isin(S._canon.dropna())
            if (~unmatched).any():
                say(f"  !! {int((~unmatched).sum())} basins absent from the "
                    f"station table: {X.loc[~unmatched, 'basin_id'].tolist()[:10]}")
    elif args.stations:
        say(f"\n--stations {args.stations} not found")

    # ---- prove a metrics CSV joins -------------------------------------
    if args.metrics and args.metrics.exists():
        Mt = pd.read_csv(args.metrics, dtype=str)
        key = next((c for c in (*ID_COLS, "Unnamed: 0") if c in Mt.columns),
                   None)
        if key:
            r = Mt[key].map(lambda t: resolve(t, amap))
            say(f"\n{args.metrics.name}: keyed on {key!r}, "
                f"{r.notna().sum()}/{len(Mt)} rows resolved")
            if r.isna().any():
                say(f"  unresolved: {Mt.loc[r.isna(), key].head(8).tolist()}")

    # ---- write ----------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # one alias column, pipe-separated, so a human can grep the table
    X["aliases"] = X.basin_id.map(
        lambda b: "|".join(sorted(variants(b) - {b})))
    out = args.out_dir / "basin_crosswalk.csv"
    X.to_csv(out, index=False)
    rep = args.out_dir / "crosswalk_report.txt"
    rep.write_text("\n".join(lines) + "\n")

    say(f"\n-> {out}  ({len(X)} rows, {len(X.columns)} columns)")
    say(f"-> {rep}")
    say("\nhow to use it:")
    say("  X = pd.read_csv('results/crosswalk/basin_crosswalk.csv',")
    say("                  dtype={'basin_id': str})")
    say("  df = df.merge(X, on='basin_id', how='left')")


if __name__ == "__main__":
    main()
