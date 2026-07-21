"""
Stage 4b: Pull hourly discharge (00060) from NWIS for the impacted candidate
basins. Run after download_impacted_temp.py.

Matches the reference-basin discharge pipeline EXACTLY:
  - first discharge column (00060*)
  - tz-naive local time
  - hourly mean (resample('1h').mean())
  - drop all _cd qualifier columns (NO e-flag exclusion, matching reference;
    open-water masking handles ice season downstream, identically to reference)

Resumable: skips any basin whose output CSV already exists.

Usage:
    python download_impacted_q.py
"""
import pandas as pd
import dataretrieval.nwis as nwis
from pathlib import Path
import time

CANDIDATES = "/uufs/chpc.utah.edu/common/home/u1566670/hydroinformatics/stream_temperature_modeling/conus/data/impacted_candidates.csv"
OUTPUT_DIR = Path("/uufs/chpc.utah.edu/common/home/johnsonrc-group1/hourly_streamtemp/impacted/streamflow")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START = '1980-01-01'
END = '2025-12-31'

cand = pd.read_csv(CANDIDATES, dtype={'site_no': str})
SITE_IDS = cand['site_no'].str.zfill(8).tolist()
print(f"Impacted candidate basins: {len(SITE_IDS)}", flush=True)


def download_site(site_id):
    out_path = OUTPUT_DIR / f'{site_id}.csv'
    if out_path.exists():
        print(f'  {site_id} already exists, skipping.')
        return
    print(f'Downloading {site_id}...', flush=True)
    try:
        df_raw, meta = nwis.get_iv(sites=site_id, parameterCd='00060',
                                   start=START, end=END)
        if len(df_raw) == 0:
            print(f'  No Q data for {site_id}')
            pd.Series(dtype='float32', name='discharge_cfs').to_csv(out_path)
            return
        df_raw.index = pd.to_datetime(df_raw.index, errors='coerce')
        df_raw.index = df_raw.index.tz_localize(None)
        df_raw.drop(columns=[c for c in df_raw.columns if c.endswith('_cd')],
                    inplace=True, errors='ignore')
        q_cols = [c for c in df_raw.columns if c.startswith('00060')]
        if not q_cols:
            print(f'  No 00060 column for {site_id}: {df_raw.columns.tolist()}')
            return
        q = pd.to_numeric(df_raw[q_cols[0]], errors='coerce')
        q_hourly = q.resample('1h').mean()
        q_hourly.name = 'discharge_cfs'
        q_hourly.to_csv(out_path)
        print(f'  Saved {len(q_hourly)} hourly ({q_hourly.notna().sum()} non-null) -> {out_path.name}',
              flush=True)
    except Exception as e:
        print(f'  FAILED {site_id}: {e}', flush=True)


if __name__ == '__main__':
    for i, site in enumerate(SITE_IDS, 1):
        print(f'[{i}/{len(SITE_IDS)}]', end=' ')
        download_site(site)
        time.sleep(0.3)
    print('Discharge download done.', flush=True)