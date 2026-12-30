# Hourly stream temperature prediction in ungauged Alaskan basins

Code for an hourly LSTM of river water temperature across 217
Alaskan catchments, evaluated by spatial cross-validation so that every basin is
scored as ungauged. The model uses meteorological forcings and static catchment
attributes only.

## Repository layout

```
alaska/
  config/
    folds_ak_217_screened/   reported experiment, seed 42
    folds_ak_217_seed1..3/   seed replicates
    folds_ak_217_ealstm/     entity-aware LSTM arm
    folds_ak_217_seq168/     7-day sequence length arm
  data/
    ak_basins_217.txt        the modelled basin list
    attributes/              basin to BasinATLAS attribute table
  scripts/                   preprocessing and evaluation code
environment.yml
```

## Pipeline

| Stage | Script | Produces |
|---|---|---|
| AKTEMP download | `download_aktemp_raw.py` | raw station series |
| USGS download | `download_ak_data.py` | raw gauge series |
| Station audit | `audit_aktemp.py`, `audit_ak_basins.py` | coverage and record-length tables |
| Station cleaning | `clean_stations.py` | deduplicated station list |
| QC screening | `screen_sensor_exposure.py` | day-level exposure flags |
| Delineation | `delineate_basins.py`, `apply_polygon_rule.py` | catchment polygons, snapping record |
| Static attributes | `extract_basin_hydroatlas.py`, `build_ak_attributes.py` | attribute table |
| Forcing download | `pull_era5_ak.py` | ERA5-Land tiles (resumable) |
| Forcing aggregation | `aggregate_ak_era5.py`, `combine_tiles.py` | per-basin hourly series |
| Open-water masking | `mask_openwater.py` | masked series |
| Input merge | `merge_ak_inputs.py` | model-ready NetCDF |
| Fold construction | `make_ak_folds_217.py` | group-aware spatial folds |
| Hyperparameter search | `tune_optuna_217.py` | Optuna study |
| Config generation | `apply_best_params.py` | fold configurations |
| Metric aggregation | `aggregate_kfold_ak217_screened.py`, `aggregate_kfold_ak217_seeds.py` | per-basin and per-seed metrics |
| Benchmarks | `benchmark_ak.py` | naive benchmark metrics |
| Diel metrics | `dtr_evaluate.py` | diel range ratio, bias, correlation |
| Resolution comparison | `daily_aggregate_eval.py` | daily-aggregated skill, threshold exceedance |
| Error decomposition | `bias_diagnostics.py` | MSE decomposition, conditional bias |
| Seed comparison | `compare_seeds.py` | seed spread, failure stability |
| Attribute diagnostics | `diagnose_folds.py` | skill against catchment attributes |

## Environment

Training and evaluation use
[neuralhydrology](https://github.com/neuralhydrology/neuralhydrology) v1.13.0
(commit `65c96c1`). See `environment.yml`.

Model training and evaluation are run through `nh-run` against the fold
configurations in `alaska/config/`; submission scripts are specific to the
cluster used and are not included.
