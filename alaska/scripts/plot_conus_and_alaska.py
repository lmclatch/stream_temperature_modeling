"""
2x2 cross-region / streamflow-ablation comparison figure for the lightning talk.

Reads the per-basin validation metrics from four temporal NeuralHydrology runs:
    CONUS no-Q, CONUS with-Q, AK no-Q, AK with-Q
and produces a single grouped boxplot of per-basin NSE (and companion KGE/RMSE),
so the two stories are visible at a glance:
    - region gap   (CONUS vs AK)
    - ablation gap (with-Q vs no-Q), per region

All four cells must be the SAME split (validation here) for comparability.

Usage (edit the four run dirs below, or pass via --*-dir):
    python plot_2x2_comparison.py \
        --conus-noq  <run_dir> --conus-q  <run_dir> \
        --ak-noq     <run_dir> --ak-q     <run_dir> \
        [--epoch N]  [--out figures/2x2_comparison.png]
"""

import argparse
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def latest_metrics_csv(run_dir: Path, epoch: int | None, period: str = "validation") -> pd.DataFrame:
    """Load per-basin metrics CSV for a given epoch (or the last epoch present)."""
    base = run_dir / period
    if epoch is not None:
        f = base / f"model_epoch{epoch:03d}" / f"{period}_metrics.csv"
    else:
        cands = sorted(glob.glob(str(base / "model_epoch*" / f"{period}_metrics.csv")))
        if not cands:
            raise FileNotFoundError(f"no {period}_metrics.csv under {base}")
        f = Path(cands[-1])  # highest epoch number
    df = pd.read_csv(f)
    df["__src"] = str(f)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conus-noq", type=Path, required=True)
    p.add_argument("--conus-q", type=Path, required=True)
    p.add_argument("--ak-noq", type=Path, required=True)
    p.add_argument("--ak-q", type=Path, required=True)
    p.add_argument("--epoch", type=int, default=None,
                   help="epoch to read for all runs (default: last epoch in each)")
    p.add_argument("--period", default="validation", choices=["validation", "test"],
                   help="which split to read — MUST be the same for all four")
    p.add_argument("--out", type=Path, default=Path("2x2_comparison.png"))
    args = p.parse_args()

    cells = [
        ("CONUS\nno-Q", args.conus_noq, "#4C72B0"),
        ("CONUS\nwith-Q", args.conus_q, "#2E5090"),
        ("AK\nno-Q", args.ak_noq, "#DD8452"),
        ("AK\nwith-Q", args.ak_q, "#B5651D"),
    ]

    data = {}
    summary = []
    for label, rd, color in cells:
        df = latest_metrics_csv(rd, args.epoch, args.period)
        nse = pd.to_numeric(df["NSE"], errors="coerce").dropna()
        data[label] = (nse, color, df)
        summary.append((label.replace("\n", " "), nse.median(),
                        pd.to_numeric(df.get("KGE"), errors="coerce").median(),
                        pd.to_numeric(df.get("RMSE"), errors="coerce").median(),
                        len(nse)))

    # ---- figure: NSE boxplot (main) + KGE + RMSE ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    labels = list(data.keys())
    colors = [data[l][1] for l in labels]

    for ax, metric, ylab, clip in [
        (axes[0], "NSE", "NSE", True),
        (axes[1], "KGE", "KGE", True),
        (axes[2], "RMSE", "RMSE (°C)", False),
    ]:
        series = []
        medians = []
        for l in labels:
            _, _, df = data[l]
            s_full = pd.to_numeric(df[metric], errors="coerce").dropna()
            medians.append(s_full.median())          # median from UNCLIPPED data
            if metric in ("NSE", "KGE"):
                s = s_full.clip(lower=-0.5)           # tame negative outliers for display
            else:
                # RMSE: drop physically-impossible sensor-pathology outliers from the
                # PLOT only (e.g. RMSE >> a few deg C). Median above is still full-data.
                s = s_full[s_full < 10.0]
            series.append(s.values)
        bp = ax.boxplot(series, patch_artist=True, labels=labels, showmeans=True,
                        medianprops=dict(color="black", linewidth=2))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        # cap axes to sane viewing ranges
        if metric == "RMSE":
            top = max(3.0, float(np.nanmax([np.nanmax(s) if len(s) else 0 for s in series])) * 1.15)
            ax.set_ylim(0, top)
        # annotate medians ABOVE each box, clear of the data
        ymin, ymax = ax.get_ylim()
        for i, med in enumerate(medians, 1):
            ax.annotate(f"{med:.3f}", (i, med),
                        textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
        ax.set_ylabel(ylab)
        ax.set_title(f"Per-basin {metric} ({args.period})")
        ax.grid(alpha=0.3, axis="y")
        # divider between CONUS and AK
        ax.axvline(2.5, color="gray", linestyle=":", alpha=0.6)

    fig.suptitle(
        f"Hourly stream-temperature LSTM: temporal split, {args.period} "
        "— region × streamflow ablation", y=1.02, fontsize=13)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")

    # ---- printed summary table ----
    print("\n" + "=" * 64)
    print(f"{'cell':16s} {'med NSE':>9s} {'med KGE':>9s} {'med RMSE':>9s} {'n':>5s}")
    print("-" * 64)
    for lab, nse, kge, rmse, n in summary:
        print(f"{lab:16s} {nse:9.3f} {kge:9.3f} {rmse:9.3f} {n:5d}")
    print("=" * 64)
    # the two headline gaps
    d = {lab: nse for lab, nse, *_ in summary}
    if "CONUS with-Q" in d and "CONUS no-Q" in d:
        print(f"CONUS streamflow gain (with-Q − no-Q): {d['CONUS with-Q']-d['CONUS no-Q']:+.3f} NSE")
    if "AK with-Q" in d and "AK no-Q" in d:
        print(f"AK    streamflow gain (with-Q − no-Q): {d['AK with-Q']-d['AK no-Q']:+.3f} NSE")


if __name__ == "__main__":
    main()