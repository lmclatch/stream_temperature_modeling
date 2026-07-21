"""
Stage 4a: Pull hourly stream temperature (00010) from NWIS for the impacted
candidate basins (from discover_impacted_basins.py).

Matches the reference-basin temperature pipeline EXACTLY so impacted and
reference data are processed identically (required for a valid comparison):
  - first temperature sensor column (00010*)
  - tz-naive local time
  - hourly mean (resample('1h').mean())
  - drop all _cd qualifier columns

Resumable: skips any basin whose output CSV already exists.

Usage:
    python download_impacted_temp.py
"""
import pandas as pd
import dataretrieval.nwis as nwis
import os
import time

CANDIDATES = "/uufs/chpc.utah.edu/common/home/u1566670/hydroinformatics/stream_temperature_modeling/conus/data/impacted_candidates.csv"
OUTPUT_DIR = "/uufs/chpc.utah.edu/common/home/johnsonrc-group1/hourly_streamtemp/impacted/stream_temperature"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PARAMS = ['00010']
START = '1980-01-01'
END = '2025-12-31'

cand = pd.read_csv(CANDIDATES, dtype={'site_no': str})
SITE_IDS = cand['site_no'].str.zfill(8).tolist()
print(f"Impacted candidate basins: {len(SITE_IDS)}", flush=True)


def download_site(site_id):
    out_path = os.path.join(OUTPUT_DIR, f'{site_id}.csv')
    if os.path.exists(out_path):
        print(f'  {site_id} already exists, skipping')
        return
    print(f'Downloading {site_id}...', flush=True)
    try:
        df_raw, meta = nwis.get_iv(sites=site_id, parameterCd=PARAMS,
                                   start=START, end=END)
        if len(df_raw) == 0:
            print(f'  No data for {site_id}')
            # write empty marker so we don't re-pull a genuinely empty site
            pd.Series(dtype='float32', name='temperature_C').to_csv(out_path)
            return
        df_raw.index = pd.to_datetime(df_raw.index, errors='coerce')
        df_raw.index = df_raw.index.tz_localize(None)
        df_raw.drop(columns=[c for c in df_raw.columns if c.endswith('_cd')],
                    inplace=True, errors='ignore')
        temp_cols = [c for c in df_raw.columns if c.startswith('00010')]
        if not temp_cols:
            print(f'  No 00010 column for {site_id}: {df_raw.columns.tolist()}')
            return
        temp_col = temp_cols[0]
        df_raw[temp_col] = pd.to_numeric(df_raw[temp_col], errors='coerce')
        df_hourly = df_raw[temp_col].resample('1h').mean()
        df_hourly.name = 'temperature_C'
        df_hourly.to_csv(out_path)
        print(f'  Saved {len(df_hourly)} hourly ({df_hourly.notna().sum()} non-null) -> {site_id}.csv',
              flush=True)
    except Exception as e:
        print(f'  FAILED {site_id}: {e}', flush=True)


if __name__ == '__main__':
    for i, site in enumerate(SITE_IDS, 1):
        print(f'[{i}/{len(SITE_IDS)}]', end=' ')
        download_site(site)
        time.sleep(0.3)
    print('Temperature download done.', flush=True)
    