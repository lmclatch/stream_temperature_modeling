#!/usr/bin/env python3
"""
clean_stations.py -- resolve coordinate errors, lentic sites and co-located
records in the combined AKTEMP + USGS station set.

Nothing is deleted. Every station is carried through to the output with a
`decision` and a `reason` column, so any call can be audited, reversed by
editing one cell, or overridden wholesale with --respect-keep.

Decisions
---------
keep     use in the model
drop     exclude, with a reason
merge    same physical site split across records; concatenate the series
manual   cannot be resolved from the table -- needs the basemap

Co-located records are never silently thinned. Each cluster of nearby
stations gets a `cluster_id`; the winner is `keep`, the losers are `drop`
with the winner named in the reason, and -- importantly -- clusters that
survive as genuinely distinct sites keep their shared id so they can be
forced into the same CV fold instead of leaking across folds.

Usage
-----
  python clean_stations.py                      # full run, queries AWC
  python clean_stations.py --no-awc             # skip the network check
  python clean_stations.py --colocate-m 300     # tighter co-location radius
  python clean_stations.py --respect-keep       # honour a hand-filled keep column
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

AWC_SERVICE = "https://gis.adfg.alaska.gov/ags/rest/services/sf_public/AWC_2026/MapServer"

# Alaska, generously bounded. Longitudes west of -180 wrap positive in the
# far Aleutians, so the positive branch is legitimate and handled separately.
AK_LAT = (51.0, 72.0)
AK_LON = (-180.0, -129.0)
AK_LON_WRAPPED = (172.0, 180.0)

# Flowing water. USGS names abbreviate -- "MEADE R AT ATKASUK", "SLATE C AT
# COLDFOOT" -- so the single-letter tokens are not optional; without them the
# whitelist discards every USGS gauge.
LOTIC = (
    r"\briver\b|\brivers\b|\bcreek\b|\bcreeks\b|\bstream\b|\bbrook\b"
    r"|\bfork\b|\btrib\b|\btributary\b|\bheadwater"
    r"|\br\b|\bc\b|\bck\b|\bcr\b|\bfk\b|\bnf\b|\bsf\b|\bef\b|\bwf\b"
)

# Standing or marine water at the sensor. A lake *upstream* is fine and is
# already described by lak_pc_sse; it is a sensor *in* standing water that the
# static attributes cannot express.
LENTIC = r"\blake\b|\blk\b|\bpond\b|\blagoon\b|\breservoir\b|\bmarsh\b|\bwell\b|piezometer"
MARINE = r"\bbay\b|\bharbor\b|\bharbour\b|\bcove\b|\bsound\b|\bstrait\b|\bestuary\b|\binlet\b"
AMBIG = r"\bslough\b|\bspring\b|\boutlet\b|\bditch\b|\bcanal\b"

# Trailing record-split suffixes: Bwest_pt2, Bsouth_pt3, "... pt. 2"
SPLIT_SUFFIX = re.compile(r"[\s_\-]*p(?:t|art)\.?\s*_?\d+\s*$", re.I)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def haversine_matrix(lat, lon):
    """Pairwise great-circle distance in km. Diagonal is inf."""
    R = 6371.0088
    la = np.radians(np.asarray(lat, dtype=float))
    lo = np.radians(np.asarray(lon, dtype=float))
    dlat = la[:, None] - la[None, :]
    dlon = lo[:, None] - lo[None, :]
    h = (np.sin(dlat / 2.0) ** 2
         + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin(dlon / 2.0) ** 2)
    d = 2.0 * R * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    np.fill_diagonal(d, np.inf)
    return d


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def cluster_within(D, threshold_km):
    """Single-linkage clusters of points within threshold_km of each other."""
    n = D.shape[0]
    uf = UnionFind(n)
    ii, jj = np.where(D <= threshold_km)
    for a, b in zip(ii, jj):
        if a < b:
            uf.union(int(a), int(b))
    roots = {}
    labels = np.full(n, -1, dtype=int)
    for i in range(n):
        r = uf.find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels[i] = roots[r]
    return labels


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------

def load_stations(data_dir: Path, from_scratch: bool = False) -> pd.DataFrame:
    # The previous output comes first so a re-run inherits any `keep` values
    # filled in by hand. Everything else in that file is recomputed, so
    # reading it back is idempotent -- only the manual column survives.
    candidates = [
        data_dir / "aktemp_audit" / "ak_stations_clean.csv",
        data_dir / "aktemp_audit" / "ak_station_review.csv",
        data_dir / "aktemp_audit" / "ak_all_stations_for_arcgis.csv",
    ]
    if from_scratch:
        candidates = candidates[1:]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        sys.exit(
            "No station table found. Expected one of:\n  "
            + "\n  ".join(str(p) for p in candidates)
        )
    df = pd.read_csv(src, dtype={"id": str, "nearest_id": str})
    print(f"read {len(df)} rows from {src.name}")
    if "keep" in df.columns:
        n_held = int(df["keep"].fillna("").astype(str).str.strip().ne("").sum())
        if n_held:
            print(f"  carrying {n_held} hand-filled keep value(s) "
                  f"({'honoured' if '--respect-keep' in sys.argv else 'IGNORED: pass --respect-keep'})")

    # decisions are recomputed every run; stale ones would be misleading
    df = df.drop(columns=[c for c in ("decision", "reason", "cluster_id", "cluster_n",
                                      "fold_group", "cluster_kept", "fold_kept",
                                      "snap_risk", "coord_issue", "coord_outside",
                                      "coord_coarse", "coord_coincident")
                          if c in df.columns])

    for col in ("lat", "lon", "n_years", "pct_missing", "mean_dtr", "area_km2"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ("source", "id", "name", "waterbody", "provider", "resolution"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    if "keep" not in df.columns:
        df["keep"] = ""
    df["keep"] = df["keep"].fillna("").astype(str)

    if "selected" not in df.columns:
        df["selected"] = True
    df["selected"] = df["selected"].astype(str).str.lower().isin(
        ("true", "1", "yes", "y", "t")
    )

    missing_xy = df.lat.isna() | df.lon.isna()
    if missing_xy.any():
        print(f"  dropping {int(missing_xy.sum())} rows with no coordinates")
        df = df.loc[~missing_xy].copy()

    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# AWC lookup
# --------------------------------------------------------------------------

def discover_awc_layers(session):
    """Find the lake and stream layer ids by name rather than hardcoding them,
    since ADF&G renumbers layers between annual service versions."""
    r = session.get(AWC_SERVICE, params={"f": "json"}, timeout=60)
    r.raise_for_status()
    layers = r.json().get("layers", [])
    lake = stream = None
    for ly in layers:
        nm = str(ly.get("name", "")).lower()
        gt = str(ly.get("geometryType", "")).lower()
        if lake is None and "lake" in nm:
            lake = ly["id"]
        if stream is None and "stream" in nm and "polyline" in gt:
            stream = ly["id"]
    if stream is None:
        for ly in layers:
            if "polyline" in str(ly.get("geometryType", "")).lower():
                stream = ly["id"]
                break
    print(f"  AWC layers: lakes={lake} streams={stream}")
    return lake, stream


def awc_hit(session, layer, lat, lon, radius_m):
    """True if the point is within radius_m of a feature in `layer`."""
    if layer is None:
        return None
    p = {
        "geometry": json.dumps({"x": float(lon), "y": float(lat),
                                "spatialReference": {"wkid": 4326}}),
        "geometryType": "esriGeometryPoint",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "distance": str(radius_m),
        "units": "esriSRUnit_Meter",
        "outFields": "*",
        "returnGeometry": "false",
        "returnCountOnly": "true",
        "f": "json",
    }
    r = session.get(f"{AWC_SERVICE}/{layer}/query", params=p, timeout=90)
    r.raise_for_status()
    body = r.json()
    if "error" in body:
        raise RuntimeError(body["error"])
    return int(body.get("count", 0)) > 0


def add_awc_columns(df, cache_path: Path, lake_m, stream_m):
    """Annotate each station with whether it sits on an AWC lake or stream.

    Results are cached on disk keyed by rounded coordinate, so re-running the
    script after changing a threshold costs no network traffic.
    """
    try:
        import requests
    except ImportError:
        print("  requests not installed; skipping AWC check")
        df["awc_lake"] = np.nan
        df["awc_stream"] = np.nan
        return df

    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}

    session = requests.Session()
    try:
        lake_layer, stream_layer = discover_awc_layers(session)
    except Exception as exc:
        print(f"  AWC service unreachable ({exc}); skipping")
        df["awc_lake"] = np.nan
        df["awc_stream"] = np.nan
        return df

    lakes, streams = [], []
    n_query = n_fail = 0
    for lat, lon in zip(df.lat.values, df.lon.values):
        key = f"{lat:.5f},{lon:.5f}"
        if key in cache:
            lakes.append(cache[key].get("lake"))
            streams.append(cache[key].get("stream"))
            continue
        rec = {"lake": None, "stream": None}
        try:
            rec["lake"] = awc_hit(session, lake_layer, lat, lon, lake_m)
            rec["stream"] = awc_hit(session, stream_layer, lat, lon, stream_m)
            n_query += 1
        except Exception:
            n_fail += 1
        cache[key] = rec
        lakes.append(rec["lake"])
        streams.append(rec["stream"])
        if (n_query + n_fail) % 25 == 0 and (n_query + n_fail):
            print(f"    AWC {n_query + n_fail} queried ({n_fail} failed)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache))

    df["awc_lake"] = pd.Series(lakes, index=df.index, dtype="object")
    df["awc_stream"] = pd.Series(streams, index=df.index, dtype="object")
    ok = df.awc_lake.notna()
    print(f"  AWC resolved {int(ok.sum())}/{len(df)}  "
          f"on-lake={int((df.awc_lake == True).sum())}  "
          f"on-stream={int((df.awc_stream == True).sum())}")
    return df


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------

def classify_names(df):
    txt = (df.name.fillna("") + " | " + df.waterbody.fillna("")).str.lower()
    df["name_lotic"] = txt.str.contains(LOTIC, regex=True)
    df["name_lentic"] = txt.str.contains(LENTIC, regex=True)
    df["name_marine"] = txt.str.contains(MARINE, regex=True)
    df["name_ambig"] = txt.str.contains(AMBIG, regex=True)
    df["name_stem"] = (df.name.str.replace(SPLIT_SUFFIX, "", regex=True)
                       .str.strip().str.lower())
    df["is_split"] = df.name.str.contains(SPLIT_SUFFIX, regex=True)
    return df


def flag_coordinates(df, D, exact_m=50.0):
    """Coordinate problems are of two kinds and only one is recoverable.

    Two records at the same point with the same waterbody are a duplicate --
    recoverable, handled by co-location. Two records at the same point with
    *different* waterbodies mean at least one coordinate is wrong, and the
    table cannot say which, so neither is trusted automatically.
    """
    # Three independent conditions, not one label. A station can be both
    # coarsely located and coincident with another, and the coincidence is the
    # more consequential of the two -- collapsing them into a single string
    # lets whichever is tested first hide the other.
    in_ak = (df.lat.between(*AK_LAT)
             & (df.lon.between(*AK_LON) | df.lon.between(*AK_LON_WRAPPED)))
    df["coord_outside"] = ~in_ak

    # Coordinates given to two decimals or fewer are ~1 km in latitude, which
    # is too coarse to snap to a flowline: the catchment you get depends on
    # which thread of the network the point happens to land nearest.
    # np.isclose is wrong here: its default rtol=1e-5 scales the tolerance with
    # the magnitude, so at |lon| ~ 150 anything within ~0.0015 deg of a
    # two-decimal value passes and precise coordinates get flagged. Compare the
    # residual against a fixed absolute threshold instead.
    def coarse(x):
        return np.abs(x * 100.0 - np.rint(x * 100.0)) < 1e-6

    df["coord_coarse"] = coarse(df.lat.values) & coarse(df.lon.values)
    df["coord_coincident"] = False

    thresh_km = exact_m / 1000.0
    stems = df.name_stem.values
    bodies = df.waterbody.str.lower().str.strip().values
    sel = df.selected.values
    ii, jj = np.where(D <= thresh_km)
    for a, b in zip(ii, jj):
        if a >= b:
            continue
        # A clash with a station that is not in the model set is not a problem
        # for the one that is: the ambiguity disappears with the other record.
        if not (sel[a] and sel[b]):
            continue
        same_stem = stems[a] == stems[b] and stems[a] != ""
        same_body = bodies[a] == bodies[b] and bodies[a] not in ("", "unknown")
        if not (same_stem or same_body):
            df.at[df.index[a], "coord_coincident"] = True
            df.at[df.index[b], "coord_coincident"] = True

    df["coord_issue"] = np.select(
        [df.coord_outside, df.coord_coincident, df.coord_coarse],
        ["outside_alaska", "coincident_different_name", "low_precision"],
        default="",
    )
    return df


def pick_winner(sub):
    """Rank co-located records. USGS first because it carries discharge, then
    record length, then native resolution, then completeness."""
    s = sub.copy()
    s["_src"] = (s.source.str.upper() == "USGS").astype(int)
    s["_fine"] = s.resolution.str.lower().str.contains("sub").astype(int)
    s["_yrs"] = s.n_years.fillna(0.0)
    s["_cmpl"] = -s.pct_missing.fillna(100.0)
    s = s.sort_values(["_src", "_yrs", "_fine", "_cmpl", "id"],
                      ascending=[False, False, False, False, True])
    return s.index[0]


def decide(df, D, colocate_km, fold_km, respect_keep):
    df["decision"] = "keep"
    df["reason"] = ""
    df["cluster_id"] = -1
    df["cluster_n"] = 1

    def mark(mask, decision, reason):
        m = mask & (df.decision == "keep")
        df.loc[m, "decision"] = decision
        df.loc[m, "reason"] = reason
        return int(m.sum())

    # Order matters. A lake is a lake however precise its coordinate is, so
    # site type is settled before coordinate quality -- otherwise a lentic site
    # with a coarse fix reports as a precision problem and the real verdict is
    # never reached.

    # ---- not in the model set at all
    n_unsel = mark(~df.selected, "drop", "failed_audit_screening")

    # ---- coordinates that put the station nowhere usable
    n_out = mark(df.coord_outside, "drop", "coordinate_outside_alaska")

    # ---- site type
    on_lake = df.awc_lake.eq(True) if "awc_lake" in df.columns else pd.Series(False, index=df.index)
    on_stream = df.awc_stream.eq(True) if "awc_stream" in df.columns else pd.Series(False, index=df.index)

    n_awc_lake = mark(on_lake & ~on_stream, "drop", "AWC_lake_polygon_at_sensor")

    # "Lake Creek" is one of the commonest stream names in Alaska, so a lentic
    # word is only decisive when no lotic word sits beside it. Where both
    # appear the name is genuinely uninformative and a human has to look.
    n_both = mark((df.name_lentic | df.name_marine) & df.name_lotic & ~on_stream,
                  "manual", "name_mixes_lotic_and_lentic_terms")
    n_lentic = mark(df.name_lentic & ~on_stream, "drop", "name_indicates_standing_water")
    n_marine = mark(df.name_marine & ~on_stream, "drop", "name_indicates_marine_or_estuarine")

    # Anything the names cannot place and AWC did not confirm as a stream.
    # Spring brooks and clearwater sloughs are real streams, so the ambiguous
    # set goes to manual rather than drop.
    unplaced = ~df.name_lotic & ~on_stream & ~df.name_lentic & ~df.name_marine
    n_ambig = mark(df.name_ambig & ~on_stream, "manual", "ambiguous_waterbody_term")
    n_unplaced = mark(unplaced, "manual", "waterbody_unidentifiable_from_name")

    # ---- coordinate errors, once the site is known to be a stream
    n_coin = mark(df.coord_coincident, "manual",
                  "coincident_with_different_waterbody__which_is_wrong_is_undecidable")

    # Low precision does not make a record unusable -- it makes snapping to a
    # flowline unreliable, which bites at delineation rather than here. It
    # stays a flag so those basins can be checked against the network once
    # they have polygons, instead of being thrown away now.
    df["snap_risk"] = df.coord_coarse
    n_prec = int((df.snap_risk & df.decision.isin(("keep", "manual"))).sum())

    # ---- co-location, among survivors only
    alive = df.index[df.decision.isin(("keep", "manual"))]
    pos = {ix: k for k, ix in enumerate(df.index)}
    sub_idx = [pos[i] for i in alive]
    Dsub = D[np.ix_(sub_idx, sub_idx)]
    labels = cluster_within(Dsub, colocate_km)

    df.loc[alive, "cluster_id"] = labels
    sizes = pd.Series(labels, index=alive).map(
        pd.Series(labels).value_counts()
    )
    df.loc[alive, "cluster_n"] = sizes.values

    n_merge = n_dup = 0
    for cid in np.unique(labels):
        members = alive[labels == cid]
        if len(members) < 2:
            continue
        sub = df.loc[members]
        stems = set(sub.name_stem) - {""}
        # a record split in two by the provider -- concatenate, never discard
        if len(stems) == 1 and sub.is_split.any():
            keep_ix = pick_winner(sub)
            for ix in members:
                if ix == keep_ix:
                    continue
                df.at[ix, "decision"] = "merge"
                df.at[ix, "reason"] = f"split_record__concatenate_into_{df.at[keep_ix, 'id']}"
                n_merge += 1
            continue
        keep_ix = pick_winner(sub)
        for ix in members:
            if ix == keep_ix:
                continue
            if df.at[ix, "decision"] == "manual":
                continue
            w = df.loc[keep_ix]
            df.at[ix, "decision"] = "drop"
            df.at[ix, "reason"] = (
                f"colocated_within_{colocate_km*1000:.0f}m_of_"
                f"{w.source}:{w.id}__kept_that_one"
            )
            n_dup += 1

    if respect_keep and "keep" in df.columns:
        kc = df["keep"].astype(str).str.lower().str.strip()
        over_y = kc.isin(("y", "yes", "true", "1"))
        over_n = kc.isin(("n", "no", "false", "0"))
        df.loc[over_y, ["decision", "reason"]] = ["keep", "manual_override_keep"]
        df.loc[over_n, ["decision", "reason"]] = ["drop", "manual_override_drop"]
        print(f"  manual overrides applied: {int(over_y.sum())} keep, {int(over_n.sum())} drop")

    # ---- spatial CV blocking, over survivors, at a wider radius
    #
    # Co-location decides which record to keep. Fold grouping is a different
    # question: two distinct gauges a few km apart on the same stream share
    # upstream area, so scoring one while training on the other is leakage,
    # even though both are legitimate sites worth keeping.
    df["fold_group"] = -1
    survivors = df.index[df.decision.isin(("keep", "manual", "merge"))]
    if len(survivors):
        pos2 = {ix: k for k, ix in enumerate(df.index)}
        sidx = [pos2[i] for i in survivors]
        flab = cluster_within(D[np.ix_(sidx, sidx)], fold_km)
        df.loc[survivors, "fold_group"] = flab

    # keepers per cluster, for the report -- cluster_n counts original members,
    # which overstates things once the losers have been dropped
    kept = df.decision == "keep"
    df["cluster_kept"] = df.cluster_id.map(
        df.loc[kept, "cluster_id"].value_counts()
    ).fillna(0).astype(int)
    df["fold_kept"] = df.fold_group.map(
        df.loc[kept, "fold_group"].value_counts()
    ).fillna(0).astype(int)

    stats = dict(unselected=n_unsel, outside_ak=n_out, coincident=n_coin,
                 low_precision=n_prec, awc_lake=n_awc_lake, name_mixed=n_both,
                 name_lentic=n_lentic, name_marine=n_marine, ambiguous=n_ambig,
                 unplaced=n_unplaced, split_merge=n_merge, colocated=n_dup)
    return df, stats


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--colocate-m", type=float, default=500.0,
                    help="records closer than this are the same site (default 500)")
    ap.add_argument("--exact-m", type=float, default=50.0,
                    help="closer than this with different names = coordinate error")
    ap.add_argument("--fold-km", type=float, default=5.0,
                    help="survivors within this radius share a CV fold (default 5)")
    ap.add_argument("--awc-lake-m", type=float, default=75.0,
                    help="distance to an AWC lake polygon counting as on-lake")
    ap.add_argument("--awc-stream-m", type=float, default=150.0,
                    help="distance to an AWC stream line counting as on-stream")
    ap.add_argument("--no-awc", action="store_true", help="skip the AWC network check")
    ap.add_argument("--respect-keep", action="store_true",
                    help="let a hand-filled keep column override every rule")
    ap.add_argument("--from-scratch", action="store_true",
                    help="ignore a previous ak_stations_clean.csv and rebuild from the audit")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_dir = args.data_dir
    df = load_stations(data_dir, from_scratch=args.from_scratch)
    df = classify_names(df)

    if not args.no_awc:
        print("querying the Anadromous Waters Catalog ...")
        df = add_awc_columns(df, data_dir / "aktemp_audit" / "awc_cache.json",
                             args.awc_lake_m, args.awc_stream_m)
    else:
        df["awc_lake"] = np.nan
        df["awc_stream"] = np.nan

    D = haversine_matrix(df.lat.values, df.lon.values)
    df = flag_coordinates(df, D, exact_m=args.exact_m)
    df, stats = decide(df, D, args.colocate_m / 1000.0, args.fold_km, args.respect_keep)

    out = Path(args.out) if args.out else data_dir / "aktemp_audit" / "ak_stations_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["source", "id", "name", "waterbody", "provider", "lat", "lon",
            "n_years", "pct_missing", "resolution", "mean_dtr", "area_km2",
            "selected", "name_lotic", "name_lentic", "name_marine", "name_ambig",
            "awc_lake", "awc_stream", "coord_issue", "snap_risk",
            "cluster_id", "cluster_n", "fold_group", "decision", "reason", "keep"]
    cols = [c for c in cols if c in df.columns]
    df[cols].sort_values(["decision", "source", "id"]).to_csv(out, index=False)

    # ---------------- report ----------------
    print("\n" + "=" * 68)
    print("DECISIONS")
    print("=" * 68)
    print(df.decision.value_counts().to_string())

    print("\nby reason")
    r = df.loc[df.decision != "keep", "reason"].value_counts()
    print(r.to_string() if len(r) else "  (none)")

    print("\nkept, by source")
    k = df[df.decision == "keep"]
    print(k.groupby("source").size().to_string() if len(k) else "  (none)")
    if len(k):
        print(f"\nkept record length: median {k.n_years.median():.1f} y, "
              f"min {k.n_years.min():.1f}, max {k.n_years.max():.1f}")

    multi = df[(df.fold_kept > 1) & (df.decision == "keep")]
    if len(multi):
        print(f"\n{multi.fold_group.nunique()} fold groups hold >1 kept station "
              f"(within {args.fold_km:g} km) -- these must not be split across "
              f"CV folds:")
        for gid, g in multi.groupby("fold_group"):
            ids = ", ".join(f"{r.source}:{r.id}" for _, r in g.iterrows())
            print(f"  group {gid}: {ids}")

    risky = df[df.snap_risk & df.decision.isin(("keep", "manual"))]
    if len(risky):
        print(f"\n{len(risky)} survivors have coordinates given to 2 decimals or "
              f"fewer (~1 km) -- usable, but check the snap at delineation:")
        print(risky[["source", "id", "name", "lat", "lon"]].to_string(index=False))

    man = df[df.decision == "manual"]
    if len(man):
        print(f"\n{len(man)} need the basemap:")
        show = ["source", "id", "name", "waterbody", "lat", "lon", "n_years", "reason"]
        print(man[[c for c in show if c in man.columns]]
              .sort_values("n_years", ascending=False).to_string(index=False))

    mg = df[df.decision == "merge"]
    if len(mg):
        print(f"\n{len(mg)} split records to concatenate:")
        print(mg[["source", "id", "name", "reason"]].to_string(index=False))

    print(f"\n-> {out}")
    print("Edit the `keep` column (y/n) and re-run with --respect-keep to override.")


if __name__ == "__main__":
    main()
