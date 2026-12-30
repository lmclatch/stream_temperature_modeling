#!/usr/bin/env python3
"""
diagnose_folds.py -- why some basins predict well and others do not.

Joins the per-basin spatial-CV metrics to everything known about each
catchment -- the thirteen modelled attributes, record length, delineation
error, ecoregion, position -- then ranks those by how strongly they track
skill, and writes a table for ArcGIS.

The join is verified before anything is plotted. Every identifier bug in this
project has failed silently, so a metrics id that is absent from the
attribute table stops the script rather than quietly dropping a row.

NSE has no lower bound and a badly fit basin can reach -20 or worse, which
would flatten every plot. Panels therefore show NSE clipped for display, with
the number of basins below the floor stated, and the correlations are
Spearman, computed on unclipped values, so a few extreme basins cannot drive
the ranking.

Outputs
-------
  <out-dir>/fold_diagnostics.csv        one row per basin, for ArcGIS
  <out-dir>/fold_skill_overview.png     distribution, by ecoregion, by fold
  <out-dir>/fold_skill_vs_attrs.png     NSE against each candidate, ranked

Usage
-----
  python diagnose_folds.py
  python diagnose_folds.py --metrics results/kfold_217_fix/kfold_ak_no_q_best.csv
  python diagnose_folds.py --metric KGE
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

G2 = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group2/hourly_streamtemp")
ALASKA = Path.home() / "hydroinformatics/stream_temperature_modeling/alaska"

STATICS = ["gla_pc_sse", "snw_pc_syr", "ele_mt_sav", "slp_dg_sav",
           "poly_area_km2", "pre_mm_syr", "ari_ix_sav", "tmp_dc_syr",
           "prm_pc_sse", "for_pc_sse", "cly_pc_sav", "snd_pc_sav", "swc_pc_syr"]

# things that are not model inputs but might explain skill anyway
EXTRA = ["n_years", "pct_diff_published", "lat", "lon"]

PRETTY = {
    "gla_pc_sse": "Glacier %", "snw_pc_syr": "Snow cover %",
    "ele_mt_sav": "Elevation", "slp_dg_sav": "Slope",
    "poly_area_km2": "Area (log₁₀)", "pre_mm_syr": "Precipitation",
    "ari_ix_sav": "Aridity", "tmp_dc_syr": "Air temperature",
    "prm_pc_sse": "Permafrost %", "for_pc_sse": "Forest %",
    "cly_pc_sav": "Clay %", "snd_pc_sav": "Sand %",
    "swc_pc_syr": "Soil water", "n_years": "Record length (yr)",
    "pct_diff_published": "Delineation error (%)",
    "lat": "Latitude", "lon": "Longitude",
}

BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
GOLD = "#8C6D1F"
INK = "#1a1a1a"
INK_MUTED = "#6b6b6b"
GRID = "#d9d9d6"
SURFACE = "#fcfcfb"


def style(ax, spines=("left", "bottom")):
    ax.set_facecolor(SURFACE)
    for sd in ("top", "right", "left", "bottom"):
        ax.spines[sd].set_visible(sd in spines)
        ax.spines[sd].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8, length=2.5)
    ax.set_axisbelow(True)


def read_any(path: Path, keep_geometry=False):
    if path.suffix.lower() in (".gpkg", ".shp", ".geojson"):
        import geopandas as gpd
        g = gpd.read_file(path)
        if keep_geometry:
            return g
        return pd.DataFrame(g.drop(columns=g.geometry.name, errors="ignore"))
    return pd.read_csv(path, dtype={"basin": str, "basin_id": str})


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", type=Path,
                    default=Path("results/kfold_217_fix/kfold_ak_no_q_best.csv"))
    ap.add_argument("--attributes", type=Path,
                    default=G2 / "nh_data_ak_217/attributes/attributes.csv")
    ap.add_argument("--stations", type=Path, default=None,
                    help="gpkg or csv carrying lat/lon, n_years, ecoregion")
    ap.add_argument("--metric", default="NSE", choices=["NSE", "KGE", "RMSE"])
    ap.add_argument("--region-field", default="NA_L2NAME")
    ap.add_argument("--floor", type=float, default=-1.0,
                    help="display floor for NSE/KGE panels")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or args.metrics.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(args.metrics, dtype={"basin_id": str})
    m["basin_id"] = m["basin_id"].str.strip()
    if args.metric not in m.columns:
        sys.exit(f"{args.metric} not in {args.metrics}: {list(m.columns)}")
    print(f"{len(m)} basins in {args.metrics.name}")

    a = read_any(args.attributes)
    key = "basin" if "basin" in a.columns else "basin_id"
    a[key] = a[key].astype(str).str.strip()
    a = a.set_index(key)
    print(f"{len(a)} rows in {args.attributes.name}")

    # ---- verify the join before using it ------------------------------
    mi, ai = set(m.basin_id), set(a.index)
    unmatched = sorted(mi - ai)
    print(f"\njoin check: {len(mi & ai)} matched")
    if unmatched:
        print(f"  {len(unmatched)} metric ids absent from the attribute "
              f"table: {unmatched[:10]}")
        sys.exit("  identifiers do not line up -- not plotting")
    missing = sorted(ai - mi)
    if missing:
        print(f"  {len(missing)} attribute rows have no metrics "
              f"(expected, these are the basins without computable skill): "
              f"{missing[:10]}")

    have_stat = [c for c in STATICS if c in a.columns]
    df = m.join(a[have_stat], on="basin_id")

    # ---- optional extras ----------------------------------------------
    sp = args.stations
    if sp is None:
        cands = [p for p in sorted((ALASKA / "data/basins").glob("*.gpkg"))
                 if "chunk" not in p.name]
        sp = cands[0] if cands else None
    region_field = None
    if sp and Path(sp).exists():
        try:
            s = read_any(Path(sp))
            skey = next((c for c in ("basin_id", "basin", "site_no")
                         if c in s.columns), None)
            if skey:
                s[skey] = s[skey].astype(str).str.strip()
                take = [c for c in EXTRA + [args.region_field]
                        if c in s.columns]
                s = s.drop_duplicates(subset=[skey]).set_index(skey)[take]
                df = df.join(s, on="basin_id")
                if args.region_field in take:
                    region_field = args.region_field
                print(f"\njoined from {Path(sp).name}: {take}")
            else:
                print(f"\n{Path(sp).name} has no basin id column; skipping")
        except Exception as e:
            print(f"\ncould not read {sp}: {type(e).__name__}: {e}")

    y = df[args.metric].astype(float)
    cands = [c for c in have_stat + EXTRA if c in df.columns]
    for c in cands:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- rank candidates by Spearman ----------------------------------
    rows = []
    for c in cands:
        v = df[c]
        ok = v.notna() & y.notna()
        if ok.sum() < 10 or v[ok].nunique() < 3:
            continue
        rho = v[ok].corr(y[ok], method="spearman")
        rows.append((c, rho, int(ok.sum())))
    rank = pd.DataFrame(rows, columns=["attribute", "spearman", "n"])
    rank["abs"] = rank.spearman.abs()
    rank = rank.sort_values("abs", ascending=False).reset_index(drop=True)

    print(f"\nSpearman correlation with {args.metric}, strongest first")
    print(f"  (Spearman on unclipped values, so extreme basins cannot "
          f"dominate)\n")
    for _, r in rank.iterrows():
        bar = "#" * int(round(abs(r.spearman) * 30))
        print(f"  {PRETTY.get(r.attribute, r.attribute):24s} "
              f"{r.spearman:+.3f}  n={r.n:3d}  {bar}")

    n_below = int((y < args.floor).sum())
    print(f"\n{args.metric}: median {y.median():.3f}  mean {y.mean():.3f}  "
          f"min {y.min():.2f}")
    if n_below:
        worst = df.nsmallest(min(8, n_below), args.metric)[
            ["basin_id", args.metric]]
        print(f"{n_below} basins below {args.floor} (clipped in the panels):")
        print(worst.to_string(index=False))

    # ---- table for ArcGIS ---------------------------------------------
    csv = out_dir / "fold_diagnostics.csv"
    df.to_csv(csv, index=False)
    print(f"\n-> {csv}  ({len(df)} rows, {len(df.columns)} columns)")

    # ---- overview figure ----------------------------------------------
    yc = y.clip(lower=args.floor)
    nax = 3 if region_field else 2
    fig, axes = plt.subplots(1, nax, figsize=(4.2 * nax, 3.4))
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0]
    xs = np.sort(y.dropna().values)
    ax.plot(np.clip(xs, args.floor, None),
            np.arange(1, len(xs) + 1) / len(xs), color=BLUE, lw=1.8)
    ax.axvline(float(y.median()), color=VERM, lw=1.2, ls="--")
    ax.text(float(y.median()), 0.04, f" median {y.median():.2f}",
            color=VERM, fontsize=8, va="bottom")
    ax.set_xlabel(f"{args.metric} (clipped at {args.floor:g})", fontsize=9,
                  color=INK)
    ax.set_ylabel("fraction of basins", fontsize=9, color=INK)
    ax.grid(True, color=GRID, lw=0.5)
    style(ax)

    ax = axes[1]
    for i, (f, g) in enumerate(df.groupby("fold")):
        v = g[args.metric].clip(lower=args.floor)
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(
            -0.16, 0.16, len(v)), v, s=11, color=BLUE, alpha=0.55,
            linewidths=0)
        ax.plot([i - 0.28, i + 0.28], [v.median()] * 2, color=VERM, lw=2)
    ax.set_xticks(range(df.fold.nunique()))
    ax.set_xticklabels([f"fold {f}" for f in sorted(df.fold.unique())],
                       fontsize=8)
    ax.set_ylabel(args.metric, fontsize=9, color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    style(ax)

    if region_field:
        ax = axes[2]
        grp = df.dropna(subset=[region_field]).groupby(region_field)
        order = grp[args.metric].median().sort_values().index.tolist()
        for i, r in enumerate(order):
            v = df.loc[df[region_field] == r, args.metric].clip(
                lower=args.floor)
            ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(
                -0.16, 0.16, len(v)), s=11, color=BLUE, alpha=0.55,
                linewidths=0)
            ax.plot([v.median()] * 2, [i - 0.28, i + 0.28], color=VERM, lw=2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([str(r).title()[:26] for r in order], fontsize=7.5)
        ax.set_xlabel(args.metric, fontsize=9, color=INK)
        ax.grid(True, axis="x", color=GRID, lw=0.5)
        style(ax)

    fig.suptitle(f"Spatial-CV skill, {len(df)} held-out basins",
                 x=0.006, ha="left", fontsize=12, fontweight="bold",
                 color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = out_dir / "fold_skill_overview.png"
    fig.savefig(p1, dpi=200, facecolor=SURFACE)
    print(f"-> {p1}")
    plt.close(fig)

    # ---- skill against each candidate ---------------------------------
    use = rank.attribute.tolist()
    if not use:
        print("no candidate attributes to plot")
        return
    ncol = 4
    nrow = int(np.ceil(len(use) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.5 * nrow),
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for k, c in enumerate(use):
        ax = axes[k // ncol][k % ncol]
        v = pd.to_numeric(df[c], errors="coerce")
        ok = v.notna() & y.notna()
        rho = float(rank.loc[rank.attribute == c, "spearman"].iloc[0])
        col = VERM if abs(rho) >= 0.3 else BLUE
        ax.scatter(v[ok], yc[ok], s=12, color=col, alpha=0.55, linewidths=0)
        ax.axhline(0, color=GRID, lw=0.8)
        ax.set_xlabel(PRETTY.get(c, c), fontsize=8.5, color=INK)
        if k % ncol == 0:
            ax.set_ylabel(args.metric, fontsize=8.5, color=INK)
        ax.text(0.97, 0.05, f"ρ = {rho:+.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5,
                fontweight="bold" if abs(rho) >= 0.3 else "normal", color=col)
        ax.grid(True, color=GRID, lw=0.4)
        style(ax)
    for k in range(len(use), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.suptitle(f"{args.metric} against catchment properties "
                 f"(Spearman, strongest first)",
                 x=0.006, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    p2 = out_dir / "fold_skill_vs_attrs.png"
    fig.savefig(p2, dpi=200, facecolor=SURFACE)
    print(f"-> {p2}")
    plt.close(fig)


if __name__ == "__main__":
    main()
