#!/usr/bin/env python3
"""
make_ak_folds_217.py -- spatial k-fold CV for the 217-basin Alaska model.

Adapted from make_ak_folds.py with one substantive change: folds respect
catchment nesting.

The old version stratified on regime and dealt basins round-robin. With 39
largely independent gauges that was fine. With 217 stations, many sit on the
same river -- OSM_Aniak contains ten other stations outright, and a chain of
five on the Aniak are each entirely inside the next. Dealing those to different
folds trains on a downstream catchment and tests on an upstream one that shares
most of its area, which is leakage dressed as an ungauged prediction.

So basins whose catchments overlap by at least `--overlap` of the smaller are
treated as one indivisible unit and always land in the same fold.

Stratification survives: groups are ordered by regime score (glacier fraction
dominant, permafrost second, elevation as tiebreak) and then assigned in that
order to whichever fold currently holds the fewest basins. The ordering spreads
the regime gradient across folds; the count rule stops one fold inheriting a
seventeen-basin group and ballooning.

Writes
    data/folds_ak_217/fold{N}_train.txt
    data/folds_ak_217/fold{N}_test.txt
    data/folds_ak_217/fold_assignment.csv
    config/folds_ak_217/{variant}_fold{N}.yml
    scripts/submit_kfold_ak_217.sh

Usage
-----
  python make_ak_folds_217.py
  python make_ak_folds_217.py --n-folds 5 --overlap 0.25 --hidden-size 128
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path("/uufs/chpc.utah.edu/common/home/u1566670")
ALASKA = HOME / "hydroinformatics/stream_temperature_modeling/alaska"
RESULTS = HOME / "civil-group1/McLatchy/results"
DATA_DIR = "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/hourly_streamtemp/nh_data_ak_217"

STATICS = ["gla_pc_sse", "snw_pc_syr", "ele_mt_sav", "slp_dg_sav",
           "poly_area_km2", "pre_mm_syr", "ari_ix_sav", "tmp_dc_syr",
           "prm_pc_sse", "for_pc_sse", "cly_pc_sav", "snd_pc_sav", "swc_pc_syr"]

DYNAMIC = ["temperature_2m", "dewpoint_temperature_2m", "surface_pressure",
           "surface_net_solar_radiation", "surface_net_thermal_radiation",
           "u_component_of_wind_10m", "v_component_of_wind_10m",
           "total_precipitation", "snow_depth_water_equivalent",
           "potential_evaporation"]

TRAIN = ("01/01/1995", "31/12/2022")
VALID = ("01/01/2023", "31/12/2025")
TEST = ("01/01/1995", "31/12/2025")


# --------------------------------------------------------------------------
# nesting
# --------------------------------------------------------------------------

def overlap_groups(basins_gpkg: Path, layer: str, thresh: float):
    """Group basins whose catchments overlap by >= thresh of the smaller one.

    Single-linkage, so a chain A-in-B-in-C becomes one group even where A and C
    are only indirectly related -- which is correct here, since if B is in
    training then neither A nor C can be a clean test basin.
    """
    import geopandas as gpd

    g = gpd.read_file(basins_gpkg, layer=layer)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
    g["basin"] = [i if s.upper() == "USGS" else f"{s.upper()}_{i}"
                  for s, i in zip(g.source, g.id.astype(str))]

    n = len(g)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sidx = g.sindex
    for i, gi in enumerate(g.geometry):
        for j in sidx.query(gi, predicate="intersects"):
            j = int(j)
            if j <= i:
                continue
            gj = g.geometry.iloc[j]
            inter = gi.intersection(gj).area
            if inter / min(gi.area, gj.area) >= thresh:
                union(i, j)

    lab, out = {}, []
    for i in range(n):
        r = find(i)
        out.append(lab.setdefault(r, len(lab)))
    g["group"] = out
    return g[["basin", "group", "area_km2"]].set_index("basin")


# --------------------------------------------------------------------------
# assignment
# --------------------------------------------------------------------------

def assign_folds(attrs: pd.DataFrame, groups: pd.Series, n_folds: int, seed: int):
    a = attrs.copy()
    for c in ("gla_pc_sse", "prm_pc_sse", "ele_mt_sav"):
        if c not in a.columns:
            a[c] = 0.0
    r = a[["gla_pc_sse", "prm_pc_sse", "ele_mt_sav"]].rank(pct=True)
    a["score"] = 0.5 * r.gla_pc_sse + 0.3 * r.prm_pc_sse + 0.2 * r.ele_mt_sav
    a["group"] = groups.reindex(a.index).values

    ungrouped = a.group.isna()
    if ungrouped.any():
        # a basin with no polygon still has to go somewhere; give it its own group
        start = int(np.nanmax(a.group.values)) + 1 if a.group.notna().any() else 0
        a.loc[ungrouped, "group"] = range(start, start + int(ungrouped.sum()))
    a["group"] = a.group.astype(int)

    rng = np.random.default_rng(seed)
    gstat = (a.groupby("group")
              .agg(score=("score", "mean"), n=("score", "size"))
              .reset_index())
    gstat["jitter"] = rng.random(len(gstat)) * 1e-9
    gstat = gstat.sort_values(["score", "jitter"]).reset_index(drop=True)

    folds = {i: [] for i in range(1, n_folds + 1)}
    counts = {i: 0 for i in range(1, n_folds + 1)}
    for _, row in gstat.iterrows():
        f = min(counts, key=lambda k: (counts[k], k))
        members = a.index[a.group == row.group].tolist()
        folds[f] += members
        counts[f] += len(members)
    return folds, a


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

def write_config(path, variant, fold, train_f, test_f, cfg_dir, hidden, epochs):
    dyn = DYNAMIC + (["discharge"] if variant == "with_q" else [])
    lines = [
        f"experiment_name: ak217_kfold_{variant}_fold{fold}",
        f"run_dir: {RESULTS}/kfold_ak217_{variant}/fold{fold}",
        "",
        f"train_basin_file: {train_f}",
        f"validation_basin_file: {train_f}",
        f"test_basin_file: {test_f}",
        "",
        "# Held-out basins were never trained on, so the full record is",
        "# legitimate test data -- no temporal restriction needed.",
        "# Nested catchments share a fold, so an upstream test basin cannot",
        "# have had its downstream neighbour in training.",
        f"train_start_date: '{TRAIN[0]}'",
        f"train_end_date: '{TRAIN[1]}'",
        f"validation_start_date: '{VALID[0]}'",
        f"validation_end_date: '{VALID[1]}'",
        f"test_start_date: '{TEST[0]}'",
        f"test_end_date: '{TEST[1]}'",
        "",
        "dataset: generic",
        f"data_dir: {DATA_DIR}",
        "",
        "model: cudalstm",
        "head: regression",
        "output_activation: linear",
        f"hidden_size: {hidden}",
        "initial_forget_bias: 3",
        "output_dropout: 0.4",
        "",
        "optimizer: Adam",
        "loss: MSE",
        "learning_rate:",
        "  0: 1e-3",
        "  10: 5e-4",
        "  20: 1e-4",
        "batch_size: 256",
        f"epochs: {epochs}",
        "clip_gradient_norm: 1",
        "validate_every: 1",
        "validate_n_random_basins: 0",
        "metrics:",
        "  - NSE",
        "  - KGE",
        "  - RMSE",
        "",
        "use_frequencies:",
        "  - 1H",
        "seq_length:",
        "  1H: 168",
        "predict_last_n:",
        "  1H: 1",
        "target_variables:",
        "  - stream_temperature",
        "",
        "dynamic_inputs:",
    ]
    lines += [f"  - {v}" for v in dyn]
    lines += ["", "static_attributes:"] + [f"  - {s}" for s in STATICS]
    lines += ["", "device: cuda:0", "num_workers: 4", "seed: 42",
              "log_interval: 10", "log_tensorboard: True",
              "save_validation_results: True", ""]
    path.write_text("\n".join(lines))


def write_temporal_config(path, variant, basin_file, hidden, epochs):
    dyn = DYNAMIC + (["discharge"] if variant == "with_q" else [])
    lines = [
        f"experiment_name: ak217_temporal_{variant}",
        f"run_dir: {RESULTS}/ak217_temporal_{variant}",
        "",
        f"train_basin_file: {basin_file}",
        f"validation_basin_file: {basin_file}",
        f"test_basin_file: {basin_file}",
        "",
        "# All basins seen in training; the split is in time. This is the",
        "# gauged reference the ungauged k-fold result is read against.",
        "train_start_date: '01/01/1995'",
        "train_end_date: '31/12/2020'",
        "validation_start_date: '01/01/2021'",
        "validation_end_date: '31/12/2022'",
        "test_start_date: '01/01/2023'",
        "test_end_date: '31/12/2025'",
        "",
        "dataset: generic",
        f"data_dir: {DATA_DIR}",
        "",
        "model: cudalstm",
        "head: regression",
        "output_activation: linear",
        f"hidden_size: {hidden}",
        "initial_forget_bias: 3",
        "output_dropout: 0.4",
        "",
        "optimizer: Adam",
        "loss: MSE",
        "learning_rate:",
        "  0: 1e-3",
        "  10: 5e-4",
        "  20: 1e-4",
        "batch_size: 256",
        f"epochs: {epochs}",
        "clip_gradient_norm: 1",
        "validate_every: 1",
        "validate_n_random_basins: 0",
        "metrics:",
        "  - NSE",
        "  - KGE",
        "  - RMSE",
        "",
        "use_frequencies:",
        "  - 1H",
        "seq_length:",
        "  1H: 168",
        "predict_last_n:",
        "  1H: 1",
        "target_variables:",
        "  - stream_temperature",
        "",
        "dynamic_inputs:",
    ]
    lines += [f"  - {v}" for v in dyn]
    lines += ["", "static_attributes:"] + [f"  - {s}" for s in STATICS]
    lines += ["", "device: cuda:0", "num_workers: 4", "seed: 42",
              "log_interval: 10", "log_tensorboard: True",
              "save_validation_results: True", ""]
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overlap", type=float, default=0.25,
                    help="catchment overlap, as a fraction of the smaller basin, "
                         "at which two stations must share a fold")
    ap.add_argument("--hidden-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--variants", nargs="+", default=["no_q"])
    ap.add_argument("--alaska", type=Path, default=ALASKA)
    ap.add_argument("--basins-gpkg", type=Path, default=None)
    ap.add_argument("--attributes", type=Path, default=None)
    ap.add_argument("--basin-list", type=Path, default=None)
    args = ap.parse_args()

    AK = args.alaska
    gpkg = args.basins_gpkg or AK / "data/basins/station_basins.gpkg"
    attrs_csv = args.attributes or Path(
        "/uufs/chpc.utah.edu/common/home/johnsonrc-group2/hourly_streamtemp/"
        "nh_data_ak_217/attributes/attributes.csv")
    basin_list = args.basin_list or AK / "data/ak_basins_217.txt"

    fold_dir = AK / "data/folds_ak_217"
    cfg_dir = AK / "config/folds_ak_217"
    fold_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    basins = [b.strip() for b in basin_list.read_text().split() if b.strip()]
    attrs = pd.read_csv(attrs_csv, dtype={"basin": str}).set_index("basin")
    missing = [b for b in basins if b not in attrs.index]
    if missing:
        raise SystemExit(f"no attribute row for: {missing[:10]}")
    attrs = attrs.loc[basins]

    print(f"{len(basins)} basins")
    grp = overlap_groups(gpkg, "basins", args.overlap)
    gseries = grp.group.reindex(basins)
    sizes = gseries.value_counts()
    print(f"{gseries.nunique()} nesting groups at >= {args.overlap:.0%} overlap; "
          f"largest holds {int(sizes.max())} basins")
    for gid in sizes[sizes > 2].index[:8]:
        print(f"  group {gid}: {sorted(gseries[gseries == gid].index)}")

    folds, scored = assign_folds(attrs, gseries, args.n_folds, args.seed)

    print()
    rows = []
    for f, test_b in folds.items():
        train_b = [b for b in basins if b not in set(test_b)]
        (fold_dir / f"fold{f}_train.txt").write_text("\n".join(sorted(train_b)) + "\n")
        (fold_dir / f"fold{f}_test.txt").write_text("\n".join(sorted(test_b)) + "\n")
        s = scored.loc[test_b]
        print(f"fold {f}: {len(train_b)} train / {len(test_b)} test   "
              f"glacier {s.gla_pc_sse.min():.1f}-{s.gla_pc_sse.max():.1f}%   "
              f"permafrost {s.prm_pc_sse.min():.1f}-{s.prm_pc_sse.max():.1f}%   "
              f"elev {s.ele_mt_sav.min():.0f}-{s.ele_mt_sav.max():.0f} m")
        for b in test_b:
            rows.append(dict(basin=b, fold=f, group=int(scored.at[b, "group"])))
        for variant in args.variants:
            write_config(cfg_dir / f"{variant}_fold{f}.yml", variant, f,
                         fold_dir / f"fold{f}_train.txt",
                         fold_dir / f"fold{f}_test.txt",
                         cfg_dir, args.hidden_size, args.epochs)

    pd.DataFrame(rows).sort_values(["fold", "basin"]).to_csv(
        fold_dir / "fold_assignment.csv", index=False)

    allocated = sorted(b for v in folds.values() for b in v)
    assert allocated == sorted(basins), "folds are not a partition"
    # no group may straddle two folds, or the leakage this exists to stop is back
    fa = pd.DataFrame(rows)
    straddle = fa.groupby("group").fold.nunique()
    straddle = straddle[straddle > 1]
    assert straddle.empty, f"groups split across folds: {straddle.to_dict()}"
    print(f"\npartition OK: {len(allocated)} basins, no overlap, "
          f"no nesting group split across folds")

    for variant in args.variants:
        write_temporal_config(cfg_dir / f"{variant}_temporal.yml", variant,
                              basin_list, args.hidden_size, args.epochs)

    n_jobs = len(args.variants) * args.n_folds
    sb = AK / "scripts/submit_kfold_ak_217.sh"
    var_case = "\n".join(
        f'    {i+1}) VARIANT="{v}";;' for i, v in enumerate(args.variants))
    sb.write_text(f"""#!/bin/bash
#SBATCH --job-name=ak217_kfold
#SBATCH --account=johnsonrc
#SBATCH --partition=johnsonrc-gpu-grn
#SBATCH --qos=johnsonrc-gpu-grn
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=1-{n_jobs}
#SBATCH --output=logs/ak217_kfold_%A_%a.out
#SBATCH --error=logs/ak217_kfold_%A_%a.err

set -uo pipefail
mkdir -p logs

TASK=${{SLURM_ARRAY_TASK_ID}}
NF={args.n_folds}
VI=$(( (TASK - 1) / NF + 1 ))
FOLD=$(( (TASK - 1) % NF + 1 ))
case $VI in
{var_case}
    *) echo "FATAL: bad variant index $VI"; exit 1;;
esac
CONFIG={cfg_dir}/${{VARIANT}}_fold${{FOLD}}.yml

echo "=== task $TASK -> $VARIANT fold $FOLD ==="
echo "config: $CONFIG"
echo "started $(date) on $(hostname)"
[ -f "$CONFIG" ] || {{ echo "FATAL: no config at $CONFIG"; exit 1; }}

ml miniconda3/25.9.1
source activate neuralhydrology
python -c "import neuralhydrology" || {{ echo "FATAL: NH import failed"; exit 1; }}
ls {DATA_DIR}/attributes/ >/dev/null || {{ echo "FATAL: data dir not visible"; exit 1; }}

nh-run train --config-file "$CONFIG"
echo "=== finished $(date) rc=$? ==="
""")
    sb.chmod(0o755)

    tb = AK / "scripts/submit_temporal_ak_217.sh"
    tb.write_text(f"""#!/bin/bash
#SBATCH --job-name=ak217_temporal
#SBATCH --account=johnsonrc
#SBATCH --partition=johnsonrc-gpu-grn
#SBATCH --qos=johnsonrc-gpu-grn
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ak217_temporal_%j.out
#SBATCH --error=logs/ak217_temporal_%j.err

set -uo pipefail
mkdir -p logs
ml miniconda3/25.9.1
source activate neuralhydrology
nh-run train --config-file {cfg_dir}/{args.variants[0]}_temporal.yml
""")
    tb.chmod(0o755)

    print(f"\nwrote configs  -> {cfg_dir}")
    print(f"wrote folds    -> {fold_dir}")
    print(f"wrote {sb}")
    print(f"wrote {tb}")
    print(f"\nsubmit:\n  cd {AK} && sbatch scripts/submit_temporal_ak_217.sh"
          f"\n  cd {AK} && sbatch scripts/submit_kfold_ak_217.sh")


if __name__ == "__main__":
    main()
