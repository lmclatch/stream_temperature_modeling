#!/usr/bin/env python3
"""
tune_optuna_217.py -- hyperparameter search for the 217-basin Alaska hourly
stream-temperature LSTM, scored on held-out basins.

WHAT CHANGED FROM THE 39-BASIN VERSION

The base configuration is no longer rebuilt from constants in this file. It is
loaded from a production fold config and only the searched parameters are
overridden, so the tuned model and the reported model cannot drift apart --
dates, dynamic inputs, statics and data_dir are whatever the real config says.

The epoch range is 3-25 rather than 15-40. The five-fold run peaked at epochs
4, 5, 6, 7 and 16 out of 30, so this model overfits the spatial task almost
immediately and a search starting at 15 would spend every trial past the
optimum.

Validation is drawn from each fold's TRAINING basins rather than its test
basins. Tuning against fold{N}_test.txt means folds used for tuning are no
longer clean held-out sets in the reported cross-validation. Holding out a
slice of the training basins instead keeps every fold's test set unseen, so
the final five-fold numbers stay reportable. The split is by fold_group where
groups are available, because co-located basins in train and validation would
leak the same way they would across folds. Pass --val-on-test for the old
behaviour.

OBJECTIVE

KGE rather than NSE, because KGE decomposes into correlation, variability and
bias, and so penalises variance compression directly -- the dominant failure
mode here. Optimising NSE can reward a model that hedges toward the mean.

Two folds are averaged by default: one is cheap but noisy, five is the real
thing at five times the cost. Confirm the winner on all five folds before
reporting it.

RESUMABILITY AND PRUNING

The study is SQLite-backed, so a preempted job resumes into the same study
and keeps completed trials. A trial below the running median at the same step
is stopped early.

Usage
-----
  python tune_optuna_217.py --n-trials 40 --folds 1 2
  python tune_optuna_217.py --report-only
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    sys.exit("ERROR: pip install pyyaml")

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
except ImportError:
    sys.exit("ERROR: pip install optuna")

HOME = Path("/uufs/chpc.utah.edu/common/home/u1566670")
ALASKA = HOME / "hydroinformatics/stream_temperature_modeling/alaska"
RESULTS = HOME / "civil-group1/McLatchy/results"
TUNE_ROOT = RESULTS / "optuna_217"
BASE_CONFIG = ALASKA / "config/folds_ak_217/no_q_fold1.yml"
FOLD_DIR = ALASKA / "data/folds_ak_217"
GROUPS = ALASKA / "data/basins/station_basins.gpkg"

METRIC_RE = re.compile(
    r"Epoch (\d+) average validation loss.*?NSE: ([-\d.eE]+), KGE: ([-\d.eE]+), "
    r"RMSE: ([-\d.eE]+)")


# ----------------------------------------------------------------- groups
def load_groups(path: Path, basins: list[str]) -> dict[str, str] | None:
    """basin -> fold_group, so a split never separates co-located basins."""
    if not path or not Path(path).exists():
        return None
    try:
        if Path(path).suffix.lower() in (".gpkg", ".shp", ".geojson"):
            import geopandas as gpd
            df = pd.DataFrame(gpd.read_file(path).drop(columns="geometry",
                                                       errors="ignore"))
        else:
            df = pd.read_csv(path, dtype=str)
    except Exception as e:
        print(f"  could not read groups from {path}: {type(e).__name__}: {e}")
        return None
    key = next((c for c in ("basin_id", "basin", "site_no") if c in df.columns),
               None)
    gcol = next((c for c in ("fold_group", "group") if c in df.columns), None)
    if not (key and gcol):
        return None
    df[key] = df[key].astype(str).str.strip()
    m = dict(zip(df[key], df[gcol].astype(str)))
    hit = sum(1 for b in basins if b in m)
    print(f"  groups: {hit}/{len(basins)} basins matched in {Path(path).name}")
    return m if hit >= 0.9 * len(basins) else None


def split_train(basins: list[str], groups: dict[str, str] | None,
                frac: float, seed: int = 42) -> tuple[list[str], list[str]]:
    """Carve a validation slice off the training basins, whole groups first."""
    rng = np.random.default_rng(seed)
    if groups:
        keys = sorted({groups.get(b, f"__solo_{b}") for b in basins})
        rng.shuffle(keys)
        want, val_keys, n = int(round(frac * len(basins))), set(), 0
        for k in keys:
            members = [b for b in basins if groups.get(b, f"__solo_{b}") == k]
            if n >= want:
                break
            val_keys.add(k)
            n += len(members)
        val = [b for b in basins if groups.get(b, f"__solo_{b}") in val_keys]
    else:
        idx = rng.permutation(len(basins))
        cut = int(round(frac * len(basins)))
        val = [basins[i] for i in idx[:cut]]
    val_set = set(val)
    train = [b for b in basins if b not in val_set]
    return train, val


# ----------------------------------------------------------------- config
def cache_key(c: dict, train_basins: list[str]) -> str:
    """Identify a cached xarray by everything it depends on.

    The cache is the loaded xarray dataset, built before any sequence
    indexing, so seq_length does not enter it -- one cache serves every
    trial. It does depend on the basin list, the training window and the
    variables, so those are hashed in: a changed window must not silently
    reuse a stale pickle.
    """
    import hashlib
    parts = [",".join(sorted(train_basins)),
             str(c.get("train_start_date")), str(c.get("train_end_date")),
             ",".join(c.get("dynamic_inputs", [])),
             ",".join(c.get("target_variables", [])),
             str(c.get("data_dir"))]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def build_config(base: dict, p: dict, fold: int, run_dir: Path,
                 train_file: Path, val_file: Path, test_file: Path) -> dict:
    """The production config with only the searched parameters replaced."""
    c = dict(base)
    c["experiment_name"] = f"opt_f{fold}"
    c["run_dir"] = str(run_dir)
    c["train_basin_file"] = str(train_file)
    c["validation_basin_file"] = str(val_file)
    c["test_basin_file"] = str(test_file)

    lr0 = p["learning_rate"]
    c["learning_rate"] = {0: float(f"{lr0:.6g}"),
                          max(1, p["epochs"] // 3): float(f"{lr0 / 2:.6g}"),
                          max(2, 2 * p["epochs"] // 3): float(f"{lr0 / 10:.6g}")}
    c["hidden_size"] = p["hidden_size"]
    c["batch_size"] = p["batch_size"]
    c["epochs"] = p["epochs"]
    c["initial_forget_bias"] = p["initial_forget_bias"]
    c["output_dropout"] = p["output_dropout"]

    freq = "1H"
    if isinstance(base.get("seq_length"), dict):
        freq = next(iter(base["seq_length"]))
        c["seq_length"] = {freq: p["seq_length"]}
    else:
        c["seq_length"] = p["seq_length"]

    # Validation cost dominates tuning. The production config validates over
    # the whole record, which is the right thing for a final evaluation and
    # badly wrong to repeat after every epoch: a 19-year inference pass times
    # 25 epochs times 2 folds times 40 trials. A few years is ample for
    # ranking hyperparameters, and the winner is confirmed on the full record
    # by the five-fold rerun anyway.
    if p.get("_val_start"):
        c["validation_start_date"] = p["_val_start"]
    if p.get("_val_end"):
        c["validation_end_date"] = p["_val_end"]

    # The training window matters even more than the validation one, because
    # NH loads the whole configured span for every basin before it builds the
    # lookup table of valid samples. With a window starting in 1995 and a
    # median record starting in 2012, most of that read is forcing whose
    # target is NaN throughout: it costs load time and yields no samples.
    if p.get("_train_start"):
        c["train_start_date"] = p["_train_start"]
    if p.get("_train_end"):
        c["train_end_date"] = p["_train_end"]

    # needed for per-epoch parsing, and trial runs should not write results
    c["validate_every"] = 1
    c["validate_n_random_basins"] = 0
    c["save_validation_results"] = False
    c["log_tensorboard"] = False
    for m in ("NSE", "KGE", "RMSE"):
        c.setdefault("metrics", [])
        if m not in c["metrics"]:
            c["metrics"].append(m)
    return c


def parse_log(log: Path) -> pd.DataFrame:
    if not log.exists():
        return pd.DataFrame()
    rows = [dict(epoch=int(m.group(1)), NSE=float(m.group(2)),
                 KGE=float(m.group(3)), RMSE=float(m.group(4)))
            for m in METRIC_RE.finditer(log.read_text())]
    return pd.DataFrame(rows).set_index("epoch") if rows else pd.DataFrame()


def run_fold(base: dict, p: dict, fold: int, work: Path, args,
             trial=None, fold_idx: int = 0) -> pd.DataFrame:
    """Train one fold, reporting each epoch so a bad trial dies early.

    The training runs as a subprocess and its output.log is polled, rather
    than waiting for the process to exit. Reporting only once per fold means
    the pruner cannot act until an entire fold has finished -- hours of GPU
    spent on a configuration that was clearly bad by epoch three.
    """
    work.mkdir(parents=True, exist_ok=True)
    train_src = Path(args.fold_dir) / f"fold{fold}_train.txt"
    test_src = Path(args.fold_dir) / f"fold{fold}_test.txt"
    if not train_src.exists():
        print(f"      fold {fold}: {train_src} missing")
        return pd.DataFrame()

    all_train = [b.strip() for b in train_src.read_text().split() if b.strip()]
    if args.val_on_test:
        train_file, val_file = train_src, test_src
        train_basins = all_train
    else:
        tr, va = split_train(all_train, args._groups, args.val_frac)
        train_file = work / f"fold{fold}_train_sub.txt"
        val_file = work / f"fold{fold}_val.txt"
        train_file.write_text("\n".join(tr) + "\n")
        val_file.write_text("\n".join(va) + "\n")
        train_basins = tr
        print(f"      fold {fold}: {len(tr)} train / {len(va)} val "
              f"(test set untouched)")

    run_dir = work / f"fold{fold}_run"
    cfg = work / f"fold{fold}.yml"
    c = build_config(base, p, fold, run_dir, train_file, val_file, test_src)

    # Reuse the loaded xarray across trials. Loading 139 basins from NFS took
    # over 90 minutes with the GPU idle the whole time, and the cache is the
    # pre-sequencing xarray, so one copy serves every trial whatever
    # seq_length is.
    cache = None
    if args.cache_dir:
        cache = Path(args.cache_dir) / \
            f"fold{fold}_{cache_key(c, train_basins)}.p"
        if cache.exists():
            c["train_data_file"] = str(cache)
            print(f"      fold {fold}: reusing cached dataset "
                  f"({cache.stat().st_size / 1e9:.1f} GB)")
        else:
            c["save_train_data"] = True
            print(f"      fold {fold}: no cache yet, this run builds one "
                  f"(expect a slow start)")

    cfg.write_text(yaml.safe_dump(c, sort_keys=False, default_flow_style=False))

    # stdout and stderr go to a FILE, never to a pipe. NeuralHydrology writes
    # progress bars to stdout, and with stdout=PIPE and nobody reading it the
    # 64 KB pipe buffer fills within seconds and the child blocks on write
    # forever -- it looks exactly like a hang during data loading.
    nh_out = work / f"fold{fold}_nh.out"
    fh = nh_out.open("w")
    proc = subprocess.Popen(["nh-run", "train", "--config-file", str(cfg)],
                            stdout=fh, stderr=subprocess.STDOUT, text=True)
    t0, seen = time.time(), 0
    pruned = False
    try:
        while proc.poll() is None:
            time.sleep(args.poll)
            if time.time() - t0 > args.timeout:
                print(f"      fold {fold}: TIMEOUT after {args.timeout}s")
                proc.kill()
                break
            if trial is None:
                continue
            logs = sorted(run_dir.glob("*/output.log"))
            if not logs:
                continue
            df = parse_log(logs[-1])
            if df.empty or args.metric not in df:
                continue
            for ep in sorted(e for e in df.index if e > seen):
                seen = ep
                running_best = float(df.loc[:ep, args.metric].max())
                trial.report(running_best, fold_idx * args.max_epochs + ep)
                print(f"        epoch {ep:>2}  {args.metric} "
                      f"{float(df.loc[ep, args.metric]):+.4f}  "
                      f"best {running_best:+.4f}  "
                      f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
                if trial.should_prune():
                    print(f"      fold {fold}: pruned at epoch {ep}")
                    proc.kill()
                    pruned = True
                    break
            if pruned:
                break
    finally:
        try:
            proc.wait(timeout=60)
        except Exception:
            proc.kill()
        fh.close()

    if pruned:
        raise optuna.TrialPruned()
    if proc.returncode not in (0, None):
        try:
            tail = nh_out.read_text().strip().splitlines()[-4:]
        except Exception:
            tail = []
        print(f"      fold {fold} exited {proc.returncode}")
        for line in tail:
            print(f"        | {line[:200]}")
    # keep the dataset this run built, before the trial directory is deleted
    if cache is not None and not cache.exists():
        made = sorted(run_dir.glob("*/train_data/*.p"))
        if made:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".p.partial")
            shutil.copy2(made[-1], tmp)
            tmp.replace(cache)          # atomic, so a killed job cannot
            print(f"      cached dataset -> {cache.name} "    # leave a stub
                  f"({cache.stat().st_size / 1e9:.1f} GB)")
        else:
            print(f"      no train_data written; trials will keep reloading")

    logs = sorted(run_dir.glob("*/output.log"))
    return parse_log(logs[-1]) if logs else pd.DataFrame()


def make_objective(base: dict, args):
    def objective(trial: optuna.Trial) -> float:
        p = dict(
            learning_rate=trial.suggest_float("learning_rate", 1e-4, 5e-3,
                                              log=True),
            hidden_size=trial.suggest_categorical("hidden_size",
                                                  [32, 64, 96, 128, 192, 256]),
            batch_size=trial.suggest_categorical("batch_size", [128, 256, 512]),
            # 3-25, not 15-40: the five-fold run peaked at epochs 4-7
            epochs=trial.suggest_int("epochs", args.min_epochs,
                                     args.max_epochs),
            initial_forget_bias=trial.suggest_float("initial_forget_bias",
                                                    0.0, 5.0),
            seq_length=trial.suggest_categorical("seq_length",
                                                 [72, 168, 336, 504]),
            output_dropout=trial.suggest_float("output_dropout", 0.0, 0.5),
        )
        p["_val_start"], p["_val_end"] = args.val_start, args.val_end
        p["_train_start"], p["_train_end"] = args.train_start, args.train_end
        print(f"\n[trial {trial.number}] {p}", flush=True)
        work = TUNE_ROOT / args.study / f"trial{trial.number:04d}"

        scores, t0 = [], time.time()
        for k, fold in enumerate(args.folds):
            try:
                df = run_fold(base, p, fold, work, args, trial=trial,
                              fold_idx=k)
            except optuna.TrialPruned:
                if not args.keep_runs:
                    shutil.rmtree(work, ignore_errors=True)
                raise
            if df.empty or args.metric not in df:
                print(f"      fold {fold}: no metrics")
                if not args.keep_runs:
                    shutil.rmtree(work, ignore_errors=True)
                raise optuna.TrialPruned()
            best = float(df[args.metric].max())
            scores.append(best)
            print(f"      fold {fold}: best {args.metric} {best:.4f} "
                  f"@ epoch {int(df[args.metric].idxmax())}")
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                print("      pruned")
                if not args.keep_runs:
                    shutil.rmtree(work, ignore_errors=True)
                raise optuna.TrialPruned()

        val = float(np.mean(scores))
        mins = round((time.time() - t0) / 60, 1)
        print(f"[trial {trial.number}] mean {args.metric} {val:.4f} "
              f"({mins} min)", flush=True)
        trial.set_user_attr("fold_scores", scores)
        trial.set_user_attr("minutes", mins)
        if not args.keep_runs:
            shutil.rmtree(work, ignore_errors=True)
        return val
    return objective


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default="ak217_noq_ungauged")
    ap.add_argument("--base-config", type=Path, default=BASE_CONFIG)
    ap.add_argument("--fold-dir", type=Path, default=FOLD_DIR)
    ap.add_argument("--groups", type=Path, default=GROUPS)
    ap.add_argument("--n-trials", type=int, default=40)
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--metric", default="KGE", choices=["KGE", "NSE"])
    ap.add_argument("--min-epochs", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=25)
    ap.add_argument("--val-frac", type=float, default=0.2,
                    help="share of training basins held out for validation")
    ap.add_argument("--val-on-test", action="store_true",
                    help="validate on fold{N}_test.txt instead; faster to set "
                         "up but makes those folds unreportable")
    ap.add_argument("--timeout", type=int, default=7200,
                    help="seconds per fold before a trial is abandoned")
    ap.add_argument("--cache-dir", default=str(TUNE_ROOT / "cache"),
                    help="where the loaded xarray dataset is kept between "
                         "trials; '' disables caching")
    ap.add_argument("--train-start", default=None,
                    help="shorten the training window during tuning, e.g. "
                         "01/01/2008; this is the largest cost lever, since "
                         "NH loads the whole span before training begins")
    ap.add_argument("--train-end", default=None)
    ap.add_argument("--val-start", default=None,
                    help="shorten the validation window during tuning, "
                         "e.g. 01/01/2018; this is the main cost lever")
    ap.add_argument("--val-end", default=None, help="e.g. 31/12/2022")
    ap.add_argument("--poll", type=float, default=30.0,
                    help="seconds between checks of the training log")
    ap.add_argument("--wall-seconds", type=int, default=None,
                    help="stop starting new trials after this long, so the "
                         "job ends cleanly inside its SLURM limit; completed "
                         "trials are already in the study database")
    ap.add_argument("--keep-runs", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    if not args.base_config.exists():
        sys.exit(f"base config not found: {args.base_config}")
    base = yaml.safe_load(args.base_config.read_text())
    print(f"base config  {args.base_config}")
    print(f"  data_dir   {base.get('data_dir')}")
    print(f"  train      {base.get('train_start_date')} to "
          f"{base.get('train_end_date')}")
    print(f"  inputs     {len(base.get('dynamic_inputs', []))} dynamic, "
          f"{len(base.get('static_attributes', []))} static")
    if "_217" not in str(base.get("data_dir", "")):
        print(f"  WARNING: data_dir does not look like the 217-basin set")

    # one group map, reused by every trial
    first = Path(args.fold_dir) / f"fold{args.folds[0]}_train.txt"
    allb = [b.strip() for b in first.read_text().split() if b.strip()] \
        if first.exists() else []
    args._groups = None if args.val_on_test else load_groups(args.groups, allb)
    if not args.val_on_test and args._groups is None:
        print("  no fold_group column found; splitting train basins at random")

    TUNE_ROOT.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{TUNE_ROOT / (args.study + '.db')}"
    study = optuna.create_study(
        study_name=args.study, storage=storage, direction="maximize",
        load_if_exists=True,
        sampler=TPESampler(seed=42, n_startup_trials=10),
        # warmup of 2 steps: epoch-1 KGE is noise, so do not prune on it
        pruner=MedianPruner(n_startup_trials=8, n_warmup_steps=2))

    done = [t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"\nstudy '{args.study}': {len(done)} completed, "
          f"{len(study.trials)} total")

    if not args.report_only:
        remaining = max(0, args.n_trials - len(done))
        print(f"running {remaining} more trial(s) on folds {args.folds}, "
              f"objective = held-out-basin {args.metric}, "
              f"epochs {args.min_epochs}-{args.max_epochs}")
        if args.wall_seconds:
            print(f"will stop starting new trials after "
                  f"{args.wall_seconds / 3600:.1f} h")
        if remaining:
            study.optimize(make_objective(base, args), n_trials=remaining,
                           timeout=args.wall_seconds, gc_after_trial=True)

    done = [t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        print("no completed trials yet")
        return

    print("\n" + "=" * 70)
    print(f"BEST: {args.metric} = {study.best_value:.4f}  "
          f"(trial {study.best_trial.number})")
    print("=" * 70)
    for k, v in study.best_params.items():
        print(f"  {k:22s} {v}")
    print(f"  fold scores: {study.best_trial.user_attrs.get('fold_scores')}")

    rows = [{**t.params, "value": t.value, "trial": t.number,
             "minutes": t.user_attrs.get("minutes")} for t in done]
    d = pd.DataFrame(rows).sort_values("value", ascending=False)
    out = TUNE_ROOT / f"{args.study}_trials.csv"
    d.to_csv(out, index=False)
    print(f"\ntop 5:\n{d.head().to_string(index=False)}")

    try:
        imp = optuna.importance.get_param_importances(study)
        print("\nparameter importance:")
        for k, v in imp.items():
            print(f"  {k:22s} {v:.3f}")
    except Exception:
        pass

    (TUNE_ROOT / f"{args.study}_best.json").write_text(
        json.dumps(study.best_params, indent=2))
    print(f"\nwrote {out} and {args.study}_best.json")
    print("\nNext: write these into the five fold configs and rerun the full "
          "CV before reporting -- two folds is a noisy estimate.")


if __name__ == "__main__":
    main()
