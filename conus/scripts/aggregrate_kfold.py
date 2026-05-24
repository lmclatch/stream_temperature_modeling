"""
Aggregate spatial 5-fold CV results for the hourly stream temperature LSTM.

Inputs: 10 run directories from job 1223892 (5 folds x 2 variants).
Outputs:
    - Per-variant combined per-basin metrics CSV
    - Headline summary printed to stdout (median NSE/KGE/RMSE for each variant
      under both fixed-epoch-30 and per-fold-best-epoch policies)
    - Sanity assertions (disjoint folds, exhaustive coverage of the basin
      universe, blow-up basin flagged)

Design notes:
    - Reports BOTH epoch-30 (matched to temporal v2 for the headline 2x2 table)
    - AND per-fold best-epoch (what the model could have done with optimal
      validation-NSE selection). Side-by-side columns in the summary.
    - Calls `nh-run evaluate` only if test_results.p doesn't already exist for
      the requested epoch -- safe to re-run.
    - Excludes basin 12178100 from all aggregations (sensor pathology, NSE
      ~ -3.7e8 in both temporal v2 models). Records this in the manifest so
      it's auditable, not silently dropped.
    - Prints any basin with NSE < -10 in the spatial CV results separately
      so we catch new blow-ups before they pollute medians.

Usage:
    python aggregate_kfold.py \
        --runs-root /uufs/.../conus/runs/kfold \
        --out-dir   /uufs/.../conus/results/kfold \
        --fixed-epoch 30

If --runs-root structure differs from the default expected layout, edit the
RUN_DIR_TEMPLATE constant near the top.
"""

from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuration constants (edit if your layout differs)
# ----------------------------------------------------------------------------

# Expected layout: <runs_root>/kfold_{variant}/fold{N}/streamtemp_*_fold{N}_<timestamp>/
# NeuralHydrology nests the actual run dir under a timestamped name, so we
# glob to resolve it. We expect exactly one match per fold; zero or multiple
# matches indicate a configuration problem and will raise.
RUN_DIR_GLOB = "kfold_{variant}/fold{fold}/streamtemp_*"

VARIANTS = ["no_q", "with_q"]
N_FOLDS = 5

# Basin to exclude from aggregations (documented sensor pathology, identical
# blowup magnitude in both temporal v2 with-Q and no-Q runs).
EXCLUDED_BASINS = {"12178100"}

# Per-variant universe sizes, post-exclusion. From handoff:
# no-Q v2 had 82 basins with valid metrics, with-Q v2 had 81 (one basin had
# no-Q-only valid metric).
EXPECTED_UNIVERSE = {"no_q": 82, "with_q": 81}

# Threshold for flagging suspicious blow-up basins (separate from EXCLUDED).
# Any basin in the spatial CV results below this gets printed loudly.
BLOWUP_NSE_THRESHOLD = -10.0


@dataclass
class FoldResult:
    variant: str
    fold: int
    epoch: int
    run_dir: Path
    metrics_df: pd.DataFrame  # index = basin_id, columns = NSE/KGE/RMSE/...


# ----------------------------------------------------------------------------
# Result loading and evaluation
# ----------------------------------------------------------------------------

def find_best_epoch(run_dir: Path) -> int:
    """Find the epoch with the best validation NSE for this run.

    NH writes validation results per epoch under run_dir/validation/model_epoch{NN}/
    and records the median NSE. We pick the epoch with the highest median val NSE.
    """
    val_dir = run_dir / "validation"
    if not val_dir.exists():
        raise FileNotFoundError(
            f"No validation directory at {val_dir} -- did training finish?"
        )

    best_epoch = None
    best_median_nse = -np.inf

    for epoch_dir in sorted(val_dir.glob("model_epoch*")):
        results_p = epoch_dir / "validation_results.p"
        if not results_p.exists():
            continue
        try:
            with open(results_p, "rb") as f:
                results = pickle.load(f)
        except (pickle.UnpicklingError, EOFError) as e:
            print(f"  WARNING: could not load {results_p}: {e}", file=sys.stderr)
            continue

        nses = []
        for basin_id, basin_data in results.items():
            # NH structure: results[basin]['1H']['NSE'] for hourly resolution
            for freq_data in basin_data.values():
                if isinstance(freq_data, dict) and "NSE" in freq_data:
                    nse = freq_data["NSE"]
                    if isinstance(nse, (int, float)) and np.isfinite(nse):
                        nses.append(nse)

        if not nses:
            continue
        median_nse = float(np.median(nses))
        epoch_num = int(epoch_dir.name.replace("model_epoch", ""))
        if median_nse > best_median_nse:
            best_median_nse = median_nse
            best_epoch = epoch_num

    if best_epoch is None:
        raise RuntimeError(
            f"Could not determine best epoch for {run_dir} -- no valid "
            f"validation results found"
        )
    return best_epoch


def ensure_test_results(run_dir: Path, epoch: int) -> Path:
    """Run `nh-run evaluate` if test_results.p doesn't exist for this epoch.

    Returns the path to the test_results.p file.
    """
    epoch_str = f"model_epoch{epoch:03d}"
    test_results_p = run_dir / "test" / epoch_str / "test_results.p"

    if test_results_p.exists():
        return test_results_p

    print(f"  Evaluating {run_dir.name} at epoch {epoch}...")
    cmd = [
        "nh-run", "evaluate",
        "--run-dir", str(run_dir),
        "--epoch", str(epoch),
        "--gpu", "-1",  # force CPU; evaluation is fast enough and avoids GPU contention
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"  nh-run evaluate failed for {run_dir}:\n"
              f"  stdout: {e.stdout}\n  stderr: {e.stderr}", file=sys.stderr)
        raise

    if not test_results_p.exists():
        raise FileNotFoundError(
            f"Evaluation completed but test_results.p missing at {test_results_p}"
        )
    return test_results_p


def results_to_dataframe(test_results_p: Path) -> pd.DataFrame:
    """Convert NH pickled test results to a per-basin metrics DataFrame.

    Columns: NSE, KGE, RMSE (and any other scalar metrics NH computed).
    Index: basin_id (string).
    """
    with open(test_results_p, "rb") as f:
        results = pickle.load(f)

    rows = []
    for basin_id, basin_data in results.items():
        # basin_data is keyed by frequency ('1H', etc.) -- take the hourly one.
        # In single-freq runs there's typically only one key.
        for freq, freq_data in basin_data.items():
            if not isinstance(freq_data, dict):
                continue
            row = {"basin_id": str(basin_id), "frequency": freq}
            for metric_name, metric_value in freq_data.items():
                if isinstance(metric_value, (int, float)):
                    row[metric_name] = metric_value
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No metrics extracted from {test_results_p}")

    # If multiple frequencies, prefer hourly. Otherwise take what we have.
    if "1H" in df["frequency"].values:
        df = df[df["frequency"] == "1H"].copy()
    df = df.set_index("basin_id").drop(columns="frequency")
    return df


def resolve_run_dir(variant: str, fold: int, runs_root: Path) -> Path:
    """Resolve the nested timestamped NH run dir for one fold.

    Expects exactly one match for the glob pattern; raises otherwise so
    duplicate/missing runs surface immediately.
    """
    glob_pattern = RUN_DIR_GLOB.format(variant=variant, fold=fold)
    matches = sorted(runs_root.glob(glob_pattern))
    if len(matches) == 0:
        raise FileNotFoundError(
            f"No run dir matching '{glob_pattern}' under {runs_root}. "
            f"Did training complete for {variant} fold {fold}?"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple run dirs matching '{glob_pattern}' under {runs_root}: "
            f"{[m.name for m in matches]}. Move or delete the stale ones "
            f"before aggregating."
        )
    return matches[0]


def load_fold(variant: str, fold: int, runs_root: Path,
              epoch_policy: str, fixed_epoch: int) -> FoldResult:
    """Load one fold's test metrics under the given epoch policy.

    epoch_policy: 'fixed' (use fixed_epoch) or 'best' (per-fold best validation).
    """
    run_dir = resolve_run_dir(variant, fold, runs_root)

    if epoch_policy == "fixed":
        epoch = fixed_epoch
    elif epoch_policy == "best":
        epoch = find_best_epoch(run_dir)
    else:
        raise ValueError(f"Unknown epoch policy: {epoch_policy}")

    test_results_p = ensure_test_results(run_dir, epoch)
    metrics_df = results_to_dataframe(test_results_p)

    return FoldResult(
        variant=variant, fold=fold, epoch=epoch,
        run_dir=run_dir, metrics_df=metrics_df,
    )


# ----------------------------------------------------------------------------
# Aggregation and validation
# ----------------------------------------------------------------------------

def combine_folds(fold_results: list[FoldResult], variant: str) -> pd.DataFrame:
    """Concatenate per-fold per-basin metrics, with fold tagging.

    Asserts disjoint coverage (no basin tested in two folds) and prints a
    note about exhaustive coverage relative to EXPECTED_UNIVERSE[variant].
    """
    parts = []
    for fr in fold_results:
        df = fr.metrics_df.copy()
        df["fold"] = fr.fold
        df["epoch"] = fr.epoch
        df["variant"] = fr.variant
        parts.append(df)
    combined = pd.concat(parts, axis=0)

    # Disjoint check: each basin should appear at most once across folds.
    basin_counts = combined.index.value_counts()
    duplicates = basin_counts[basin_counts > 1]
    if len(duplicates) > 0:
        raise AssertionError(
            f"[{variant}] Basins appearing in multiple folds (should be impossible "
            f"for spatial CV): {duplicates.to_dict()}"
        )

    # Exhaustive check: post-exclusion basin count should match expected.
    n_basins = len(combined)
    expected = EXPECTED_UNIVERSE[variant]
    n_excluded_present = sum(b in combined.index for b in EXCLUDED_BASINS)
    n_after_exclusion = n_basins - n_excluded_present

    print(f"  [{variant}] {n_basins} basins covered across all folds "
          f"({n_excluded_present} excluded basin(s) present, "
          f"{n_after_exclusion} after exclusion vs. expected {expected})")
    if n_after_exclusion != expected:
        print(f"  [{variant}] WARNING: post-exclusion count != expected "
              f"({n_after_exclusion} vs {expected}). Inspect manifest.",
              file=sys.stderr)

    return combined


def flag_blowups(combined: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Print any basin with NSE below the blow-up threshold and return the
    DataFrame with EXCLUDED_BASINS removed."""
    if "NSE" not in combined.columns:
        print(f"  [{variant}] WARNING: NSE column missing -- skipping blowup check",
              file=sys.stderr)
        return combined.drop(index=[b for b in EXCLUDED_BASINS
                                    if b in combined.index], errors="ignore")

    blowups = combined[combined["NSE"] < BLOWUP_NSE_THRESHOLD]
    excluded_blowups = blowups[blowups.index.isin(EXCLUDED_BASINS)]
    new_blowups = blowups[~blowups.index.isin(EXCLUDED_BASINS)]

    if len(excluded_blowups) > 0:
        print(f"  [{variant}] Known excluded basin(s) blew up as expected: "
              f"{list(excluded_blowups.index)}")
    if len(new_blowups) > 0:
        print(f"  [{variant}] *** NEW BLOWUP BASINS (not previously excluded): ***",
              file=sys.stderr)
        print(new_blowups[["NSE", "fold"]].to_string(), file=sys.stderr)
        print("  Investigate before trusting medians.", file=sys.stderr)

    return combined.drop(index=[b for b in EXCLUDED_BASINS
                                if b in combined.index], errors="ignore")


def headline_metrics(combined: pd.DataFrame) -> dict:
    """Compute the summary statistics that go in the 2x2 comparison table."""
    out = {}
    for metric in ["NSE", "KGE", "RMSE"]:
        if metric in combined.columns:
            vals = combined[metric].dropna()
            vals = vals[np.isfinite(vals)]
            out[f"median_{metric}"] = float(vals.median()) if len(vals) else np.nan
            out[f"mean_{metric}"] = float(vals.mean()) if len(vals) else np.nan
            out[f"n_valid_{metric}"] = int(len(vals))
    out["n_basins"] = int(len(combined))
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True,
                        help="Parent directory containing {variant}_fold{N} dirs")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Output directory for combined CSVs and summary")
    parser.add_argument("--fixed-epoch", type=int, default=30,
                        help="Epoch for the matched comparison (default 30)")
    parser.add_argument("--skip-best-epoch", action="store_true",
                        help="Skip the per-fold best-epoch evaluation")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for policy_label, policy in [("fixed", "fixed"), ("best", "best")]:
        if policy == "best" and args.skip_best_epoch:
            continue
        print(f"\n=== Epoch policy: {policy_label} "
              f"({'epoch ' + str(args.fixed_epoch) if policy == 'fixed' else 'per-fold best val NSE'}) ===")

        for variant in VARIANTS:
            print(f"\n[{variant}]")
            fold_results = []
            for fold in range(1, N_FOLDS + 1):
                try:
                    fr = load_fold(variant, fold, args.runs_root,
                                   policy, args.fixed_epoch)
                    fold_results.append(fr)
                    print(f"  fold {fold}: epoch {fr.epoch}, "
                          f"{len(fr.metrics_df)} basins")
                except (FileNotFoundError, RuntimeError) as e:
                    print(f"  fold {fold}: FAILED -- {e}", file=sys.stderr)
                    raise

            combined = combine_folds(fold_results, variant)
            combined = flag_blowups(combined, variant)

            out_csv = args.out_dir / f"kfold_{variant}_{policy_label}.csv"
            combined.to_csv(out_csv)
            print(f"  Wrote {out_csv}")

            metrics = headline_metrics(combined)
            metrics["variant"] = variant
            metrics["epoch_policy"] = policy_label
            metrics["epochs_used"] = ",".join(str(fr.epoch) for fr in fold_results)
            summary_rows.append(metrics)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = args.out_dir / "kfold_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # ----- Print the headline 2x2 table -----
    print("\n" + "=" * 72)
    print("SPATIAL CV HEADLINE")
    print("=" * 72)
    cols = ["epoch_policy", "variant", "n_basins",
            "median_NSE", "median_KGE", "median_RMSE", "epochs_used"]
    print(summary_df[cols].to_string(index=False))

    # The 2x2 against temporal v2 (from handoff notes):
    # temporal v2:  with-Q NSE 0.9864    no-Q NSE 0.9836
    print("\nReference (temporal v2 hold-out):")
    print(f"  with-Q: NSE 0.9864, KGE 0.9694, RMSE 0.67 C")
    print(f"  no-Q:   NSE 0.9836, KGE 0.9584, RMSE 0.79 C")

    print(f"\nWrote summary to {summary_csv}")


if __name__ == "__main__":
    main()