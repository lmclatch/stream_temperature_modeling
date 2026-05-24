"""
Plotting suite for the hourly stream temperature LSTM spatial k-fold CV.

Generates the figure set for spatial generalization analysis:
    1. Per-fold NSE boxplot       -- fold-to-fold consistency check
    2. CDF of per-basin NSE       -- full distribution, both variants
    3. Paired with-Q vs no-Q      -- basin-by-basin agreement scatter
    4. CONUS map of per-basin NSE -- geographic patterns (if attrs available)
    5. NSE vs frac_snow           -- did stratification equalize? (if attrs)
    6. KGE CDF and RMSE CDF       -- companion plots for completeness

Inputs:
    - Spatial CV CSVs from aggregate_kfold.py under <summary-dir>:
        kfold_no_q_<policy>.csv, kfold_with_q_<policy>.csv
    - Optional CONUS attributes CSV with basin_id, gauge_lat, gauge_lon,
      frac_snow columns. Without it, plots 4 and 5 are skipped.

Outputs:
    PNG and PDF for each figure under <summary-dir>/figures/.

Usage (from project root, neuralhydrology env active):
    python conus/scripts/plot_kfold_results.py \\
        --summary-dir conus/results/kfold_summary \\
        --attributes conus/data/camels_attributes.csv \\
        --epoch-policy fixed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ----------------------------------------------------------------------------
# Style: seaborn whitegrid, publication-ready defaults
# ----------------------------------------------------------------------------

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
})

# Consistent palette for the two variants throughout the script.
COLOR_WITH_Q = "#1f77b4"  # blue
COLOR_NO_Q = "#d62728"    # red
VARIANT_COLORS = {"with_q": COLOR_WITH_Q, "no_q": COLOR_NO_Q}
VARIANT_LABELS = {"with_q": "with-Q", "no_q": "no-Q"}

# Temporal v2 reference numbers from the handoff notes -- used as horizontal
# reference lines on relevant plots so spatial CV is always shown in context.
TEMPORAL_REFERENCE = {
    "with_q": {"NSE": 0.9864, "KGE": 0.9694, "RMSE": 0.67},
    "no_q":   {"NSE": 0.9836, "KGE": 0.9584, "RMSE": 0.79},
}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_variant_csv(summary_dir: Path, variant: str, policy: str) -> pd.DataFrame:
    """Load one variant's combined per-basin metrics CSV."""
    path = summary_dir / f"kfold_{variant}_{policy}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing input CSV: {path}")
    df = pd.read_csv(path, dtype={"basin_id": str})
    if "basin_id" in df.columns:
        df = df.set_index("basin_id")
    return df


def load_attributes(attr_path: Path) -> pd.DataFrame | None:
    """Load static attributes if available. Returns None on failure (non-fatal)."""
    if not attr_path or not attr_path.exists():
        return None
    try:
        # CAMELS attribute files key on 'gauge_id'; we standardize to 'basin_id'.
        df = pd.read_csv(attr_path, dtype={"gauge_id": str, "basin_id": str})
        if "basin_id" not in df.columns and "gauge_id" in df.columns:
            df = df.rename(columns={"gauge_id": "basin_id"})
        # Normalize basin_id width (CAMELS uses zero-padded 8-char USGS IDs)
        df["basin_id"] = df["basin_id"].astype(str).str.zfill(8)
        df = df.set_index("basin_id")
    except Exception as e:
        print(f"  WARNING: could not load attributes from {attr_path}: {e}",
              file=sys.stderr)
        return None

    # Normalize common alternate column names
    rename_map = {}
    for src, dst in [("gauge_latitude", "gauge_lat"),
                     ("gauge_longitude", "gauge_lon"),
                     ("lat", "gauge_lat"),
                     ("lon", "gauge_lon"),
                     ("snow_frac", "frac_snow")]:
        if src in df.columns and dst not in df.columns:
            rename_map[src] = dst
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


# ----------------------------------------------------------------------------
# Figure 1 -- per-fold NSE boxplot
# ----------------------------------------------------------------------------

def plot_per_fold_boxplot(no_q: pd.DataFrame, with_q: pd.DataFrame,
                          out_dir: Path) -> None:
    """One panel per variant, five boxes per panel, overall median dashed line."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, (variant, df) in zip(axes, [("with_q", with_q), ("no_q", no_q)]):
        # Build per-fold NSE arrays
        folds = sorted(df["fold"].unique())
        data = [df.loc[df["fold"] == f, "NSE"].dropna().values for f in folds]

        # matplotlib 3.9 renamed `labels` -> `tick_labels`. Use the new name
        # and fall back if running older matplotlib.
        try:
            bp = ax.boxplot(data, tick_labels=[f"Fold {f}" for f in folds],
                            widths=0.55, patch_artist=True,
                            medianprops={"color": "black", "linewidth": 1.6},
                            flierprops={"marker": "o", "markersize": 4,
                                        "markerfacecolor": "white",
                                        "markeredgecolor": "gray", "alpha": 0.7})
        except TypeError:
            bp = ax.boxplot(data, labels=[f"Fold {f}" for f in folds],
                            widths=0.55, patch_artist=True,
                            medianprops={"color": "black", "linewidth": 1.6},
                            flierprops={"marker": "o", "markersize": 4,
                                        "markerfacecolor": "white",
                                        "markeredgecolor": "gray", "alpha": 0.7})
        for patch in bp["boxes"]:
            patch.set_facecolor(VARIANT_COLORS[variant])
            patch.set_alpha(0.55)
            patch.set_edgecolor(VARIANT_COLORS[variant])

        overall_median = df["NSE"].median()
        ax.axhline(overall_median, ls="--", color="black", lw=1.0, alpha=0.6,
                   label=f"Overall median = {overall_median:.3f}")

        # Sample sizes annotated under each box
        ymin = min(np.min(d) for d in data if len(d) > 0)
        for i, d in enumerate(data, start=1):
            ax.text(i, ymin - 0.02 * (1 - ymin), f"n={len(d)}",
                    ha="center", va="top", fontsize=9, color="gray")

        ax.set_title(f"{VARIANT_LABELS[variant]}  (spatial CV)")
        ax.set_ylabel("NSE")
        ax.legend(loc="lower right")

    fig.suptitle("Per-fold NSE distribution -- consistency check",
                 y=1.02, fontsize=13)
    save_figure(fig, out_dir / "fig1_per_fold_boxplot")


# ----------------------------------------------------------------------------
# Figure 2 -- CDF of per-basin NSE
# ----------------------------------------------------------------------------

def plot_metric_cdf(no_q: pd.DataFrame, with_q: pd.DataFrame,
                    metric: str, out_dir: Path,
                    fname_stem: str, x_label: str | None = None,
                    invert_x: bool = False) -> None:
    """Empirical CDF of a per-basin metric, both variants on one plot."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for variant, df in [("with_q", with_q), ("no_q", no_q)]:
        vals = df[metric].dropna().sort_values().values
        if invert_x:
            # For RMSE and similar, sort ascending but show as-is; lower is better
            pass
        ecdf_y = np.arange(1, len(vals) + 1) / len(vals)
        median = np.median(vals)
        ax.plot(vals, ecdf_y, color=VARIANT_COLORS[variant], lw=2,
                label=f"{VARIANT_LABELS[variant]}  (median = {median:.3f})")
        ax.axvline(median, color=VARIANT_COLORS[variant], ls=":", lw=1, alpha=0.6)

    # Reference: temporal v2 medians as vertical lines if metric in reference
    if metric in TEMPORAL_REFERENCE["with_q"]:
        for variant in ["with_q", "no_q"]:
            ref = TEMPORAL_REFERENCE[variant][metric]
            ax.axvline(ref, color=VARIANT_COLORS[variant], ls="--", lw=1, alpha=0.4)
        # Annotate the reference style once
        ax.plot([], [], color="gray", ls="--", lw=1, alpha=0.6,
                label="Temporal v2 median (reference)")

    ax.set_xlabel(x_label or metric)
    ax.set_ylabel("Cumulative fraction of basins")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Per-basin {metric} -- empirical CDF (spatial CV)")
    ax.legend(loc="lower right" if not invert_x else "upper right")

    save_figure(fig, out_dir / fname_stem)


# ----------------------------------------------------------------------------
# Figure 3 -- paired with-Q vs no-Q scatter on shared basins
# ----------------------------------------------------------------------------

def plot_paired_scatter(no_q: pd.DataFrame, with_q: pd.DataFrame,
                        out_dir: Path) -> None:
    """One point per shared basin: x = with-Q NSE, y = no-Q NSE."""
    shared = with_q.index.intersection(no_q.index)
    if len(shared) == 0:
        print("  WARNING: no shared basins between variants -- skipping paired scatter",
              file=sys.stderr)
        return

    x = with_q.loc[shared, "NSE"].values
    y = no_q.loc[shared, "NSE"].values
    delta = y - x  # no_q - with_q. Negative means with_q is better.

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))

    # Left panel: paired NSE scatter
    ax = axes[0]
    ax.scatter(x, y, s=30, alpha=0.65, color="gray", edgecolor="white", lw=0.5)
    lo = float(min(np.min(x), np.min(y)))
    hi = float(max(np.max(x), np.max(y)))
    pad = 0.02 * (hi - lo)
    span = [lo - pad, hi + pad]
    ax.plot(span, span, "k--", lw=1, alpha=0.7, label="1:1 line")
    ax.set_xlim(span); ax.set_ylim(span)
    ax.set_aspect("equal")
    ax.set_xlabel("with-Q NSE")
    ax.set_ylabel("no-Q NSE")
    ax.set_title(f"Paired per-basin NSE (n={len(shared)})")
    ax.legend(loc="lower right")

    # Right panel: histogram of delta (no_q - with_q) on shared basins
    ax = axes[1]
    ax.hist(delta, bins=30, color="gray", edgecolor="white", alpha=0.8)
    median_delta = float(np.median(delta))
    mean_delta = float(np.mean(delta))
    ax.axvline(0, color="black", lw=1)
    ax.axvline(median_delta, color=COLOR_NO_Q, lw=1.5,
               label=f"median Δ = {median_delta:+.4f}")
    ax.axvline(mean_delta, color=COLOR_WITH_Q, lw=1.5, ls=":",
               label=f"mean Δ = {mean_delta:+.4f}")
    ax.set_xlabel("ΔNSE  (no-Q − with-Q)")
    ax.set_ylabel("Number of basins")
    ax.set_title("Per-basin Q-input effect distribution")
    ax.legend(loc="upper right")

    fig.suptitle("With-Q vs no-Q on shared basins", y=1.02, fontsize=13)
    save_figure(fig, out_dir / "fig3_paired_with_q_vs_no_q")

    # Print summary diagnostics to stdout
    n_with_q_better = int(np.sum(delta < 0))
    n_no_q_better = int(np.sum(delta > 0))
    n_tied = int(np.sum(delta == 0))
    print(f"\n  Paired comparison on {len(shared)} shared basins:")
    print(f"    with-Q better on {n_with_q_better} basins")
    print(f"    no-Q  better on {n_no_q_better} basins")
    print(f"    tied on {n_tied} basins")
    print(f"    median ΔNSE (no_q - with_q) = {median_delta:+.4f}")
    print(f"    IQR of ΔNSE: [{np.quantile(delta, 0.25):+.4f}, "
          f"{np.quantile(delta, 0.75):+.4f}]")


# ----------------------------------------------------------------------------
# Figure 4 -- CONUS map of per-basin NSE
# ----------------------------------------------------------------------------

def plot_conus_map(no_q: pd.DataFrame, with_q: pd.DataFrame,
                   attrs: pd.DataFrame, out_dir: Path) -> None:
    """Two-panel CONUS scatter of basin locations colored by spatial-CV NSE."""
    if not {"gauge_lat", "gauge_lon"}.issubset(attrs.columns):
        print("  WARNING: attributes missing gauge_lat/gauge_lon -- skipping map",
              file=sys.stderr)
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2),
                             gridspec_kw={"wspace": 0.15})
    # Common color scale across both panels for fair comparison
    all_nse = pd.concat([with_q["NSE"], no_q["NSE"]]).dropna()
    vmin = float(np.quantile(all_nse, 0.05))
    vmax = float(np.quantile(all_nse, 0.99))

    for ax, (variant, df) in zip(axes, [("with_q", with_q), ("no_q", no_q)]):
        merged = df.join(attrs[["gauge_lat", "gauge_lon"]], how="inner")
        if len(merged) == 0:
            print(f"  WARNING: no basin overlap with attributes for {variant}",
                  file=sys.stderr)
            continue
        sc = ax.scatter(merged["gauge_lon"], merged["gauge_lat"],
                        c=merged["NSE"], s=50, cmap="RdYlBu",
                        vmin=vmin, vmax=vmax,
                        edgecolor="black", linewidth=0.4)
        ax.set_title(f"{VARIANT_LABELS[variant]}  "
                     f"(n={len(merged)}, median NSE = {merged['NSE'].median():.3f})")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal", adjustable="datalim")

    cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02, label="NSE")
    fig.suptitle("Spatial CV per-basin NSE across CONUS", y=1.02, fontsize=13)
    save_figure(fig, out_dir / "fig4_conus_map")


# ----------------------------------------------------------------------------
# Figure 5 -- NSE vs frac_snow scatter
# ----------------------------------------------------------------------------

def plot_nse_vs_frac_snow(no_q: pd.DataFrame, with_q: pd.DataFrame,
                          attrs: pd.DataFrame, out_dir: Path) -> None:
    """Check whether spatial-CV NSE depends on frac_snow (the stratification var)."""
    if "frac_snow" not in attrs.columns:
        print("  WARNING: attributes missing frac_snow -- skipping stratification plot",
              file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for variant, df in [("with_q", with_q), ("no_q", no_q)]:
        merged = df.join(attrs[["frac_snow"]], how="inner")
        if len(merged) == 0:
            continue
        ax.scatter(merged["frac_snow"], merged["NSE"],
                   color=VARIANT_COLORS[variant], alpha=0.55, s=35,
                   edgecolor="white", lw=0.5,
                   label=VARIANT_LABELS[variant])

        # Loess-style trend via simple binned median
        bins = np.linspace(merged["frac_snow"].min(),
                           merged["frac_snow"].max(), 6)
        idx = np.digitize(merged["frac_snow"], bins)
        bin_x = [merged["frac_snow"][idx == i].mean()
                 for i in range(1, len(bins)) if (idx == i).sum() >= 3]
        bin_y = [merged["NSE"][idx == i].median()
                 for i in range(1, len(bins)) if (idx == i).sum() >= 3]
        ax.plot(bin_x, bin_y, color=VARIANT_COLORS[variant], lw=2, alpha=0.85)

    ax.set_xlabel("Fraction of precipitation as snow (frac_snow)")
    ax.set_ylabel("Spatial CV NSE")
    ax.set_title("NSE vs hydroclimate (stratification check)")
    ax.legend(loc="lower left")
    save_figure(fig, out_dir / "fig5_nse_vs_frac_snow")


# ----------------------------------------------------------------------------
# Saving helper
# ----------------------------------------------------------------------------

def save_figure(fig, stem: Path) -> None:
    """Save PNG and PDF, print path."""
    for ext in ("png", "pdf"):
        path = stem.with_suffix(f".{ext}")
        fig.savefig(path)
    plt.close(fig)
    print(f"  Wrote {stem.with_suffix('.png')} and .pdf")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-dir", type=Path, required=True,
                        help="Directory containing kfold_*_{policy}.csv files")
    parser.add_argument("--attributes", type=Path, default=None,
                        help="Optional CSV with basin_id, gauge_lat, gauge_lon, frac_snow")
    parser.add_argument("--epoch-policy", choices=["fixed", "best"], default="fixed",
                        help="Which CSV variant to plot")
    parser.add_argument("--out-subdir", default="figures",
                        help="Subdir under summary-dir for output figures")
    args = parser.parse_args()

    out_dir = args.summary_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading spatial CV CSVs (policy: {args.epoch_policy})...")
    with_q = load_variant_csv(args.summary_dir, "with_q", args.epoch_policy)
    no_q = load_variant_csv(args.summary_dir, "no_q", args.epoch_policy)
    print(f"  with-Q: {len(with_q)} basins")
    print(f"  no-Q:   {len(no_q)} basins")

    attrs = load_attributes(args.attributes) if args.attributes else None
    if attrs is not None:
        print(f"  attributes: {len(attrs)} basins, columns: {list(attrs.columns)}")
    else:
        print("  attributes: not loaded (maps and frac_snow plot will be skipped)")

    print("\nGenerating figures...")

    print("\n[1/6] Per-fold NSE boxplot")
    plot_per_fold_boxplot(no_q, with_q, out_dir)

    print("\n[2/6] NSE CDF")
    plot_metric_cdf(no_q, with_q, "NSE", out_dir,
                    fname_stem="fig2a_cdf_nse", x_label="NSE")

    print("\n[3/6] KGE CDF")
    plot_metric_cdf(no_q, with_q, "KGE", out_dir,
                    fname_stem="fig2b_cdf_kge", x_label="KGE")

    print("\n[4/6] RMSE CDF")
    if "RMSE" in with_q.columns:
        plot_metric_cdf(no_q, with_q, "RMSE", out_dir,
                        fname_stem="fig2c_cdf_rmse",
                        x_label="RMSE (°C)", invert_x=True)
    else:
        print("  RMSE column missing -- skipping")

    print("\n[5/6] Paired with-Q vs no-Q scatter")
    plot_paired_scatter(no_q, with_q, out_dir)

    if attrs is not None:
        print("\n[6a/6] CONUS map of per-basin NSE")
        plot_conus_map(no_q, with_q, attrs, out_dir)

        print("\n[6b/6] NSE vs frac_snow")
        plot_nse_vs_frac_snow(no_q, with_q, attrs, out_dir)
    else:
        print("\n[6/6] Skipping map and frac_snow plots (no attributes loaded)")

    print(f"\nDone. All figures written to {out_dir}")


if __name__ == "__main__":
    main()