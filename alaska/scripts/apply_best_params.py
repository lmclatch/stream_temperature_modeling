#!/usr/bin/env python3
"""
apply_best_params.py -- write tuned hyperparameters into the five fold
configs, identically, and leave the originals untouched.

The tuned configs go to a NEW directory rather than overwriting the existing
ones, so the pre-tuning run stays reproducible and the two can be compared.
Each fold gets a fresh run_dir too: NeuralHydrology writes a timestamped
subdirectory under run_dir, and a second run in the same place leaves two,
which is what made the fold aggregation refuse to pick one.

Every searched parameter is applied from the study's own best_params, so the
five folds cannot drift from each other or from what was actually tuned. The
learning-rate schedule is rebuilt the same way the tuner built it.

Usage
-----
  python apply_best_params.py --dry-run
  python apply_best_params.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("ERROR: pip install pyyaml")

HOME = Path("/uufs/chpc.utah.edu/common/home/u1566670")
ALASKA = HOME / "hydroinformatics/stream_temperature_modeling/alaska"
RESULTS = HOME / "civil-group1/McLatchy/results"
BEST = RESULTS / "optuna_217/ak217_noq_ungauged_best.json"

SCALARS = ["hidden_size", "batch_size", "epochs", "initial_forget_bias",
           "output_dropout"]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best", type=Path, default=BEST)
    ap.add_argument("--src-dir", type=Path,
                    default=ALASKA / "config/folds_ak_217")
    ap.add_argument("--out-dir", type=Path,
                    default=ALASKA / "config/folds_ak_217_tuned")
    ap.add_argument("--run-root", type=Path,
                    default=RESULTS / "kfold_ak217_no_q_tuned")
    ap.add_argument("--pattern", default="no_q_fold*.yml")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the tuned epoch count, e.g. 8 to let the "
                         "best-epoch selection have more room")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.best.exists():
        sys.exit(f"no best params at {args.best}")
    best = json.loads(args.best.read_text())
    print(f"tuned parameters from {args.best.name}:")
    for k, v in best.items():
        print(f"  {k:22s} {v}")

    srcs = sorted(args.src_dir.glob(args.pattern))
    srcs = [s for s in srcs if "temporal" not in s.name]
    if not srcs:
        sys.exit(f"no configs matching {args.pattern} in {args.src_dir}")
    print(f"\n{len(srcs)} fold configs in {args.src_dir.name}")

    epochs = args.epochs or int(best["epochs"])
    lr0 = float(best["learning_rate"])
    schedule = {0: lr0,
                max(1, epochs // 3): lr0 / 2,
                max(2, 2 * epochs // 3): lr0 / 10}

    for src in srcs:
        c = yaml.safe_load(src.read_text())
        before = {k: c.get(k) for k in SCALARS + ["seq_length"]}

        for k in SCALARS:
            if k in best:
                c[k] = int(best[k]) if k in ("hidden_size", "batch_size") \
                    else best[k]
        c["epochs"] = epochs
        c["learning_rate"] = schedule

        if isinstance(c.get("seq_length"), dict):
            freq = next(iter(c["seq_length"]))
            c["seq_length"] = {freq: int(best["seq_length"])}
        else:
            c["seq_length"] = int(best["seq_length"])

        # a fresh run_dir per fold, so no directory ends up with two runs
        fold = "".join(ch for ch in src.stem.split("fold")[-1] if ch.isdigit())
        c["run_dir"] = str(args.run_root / f"fold{fold}")
        c["experiment_name"] = f"ak217_tuned_no_q_fold{fold}"

        dst = args.out_dir / src.name
        print(f"\n{src.name} -> {dst}")
        for k in SCALARS + ["seq_length"]:
            if before.get(k) != c.get(k):
                print(f"    {k:22s} {before.get(k)}  ->  {c.get(k)}")
        print(f"    {'run_dir':22s} {c['run_dir']}")

        if not args.dry_run:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            dst.write_text(yaml.safe_dump(c, sort_keys=False,
                                          default_flow_style=False))

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return
    print(f"\nwrote {len(srcs)} configs to {args.out_dir}")
    print(f"originals untouched in {args.src_dir}")
    print(f"\nsubmit with:  sbatch jobs/kfold_ak217_tuned.slurm")


if __name__ == "__main__":
    main()
