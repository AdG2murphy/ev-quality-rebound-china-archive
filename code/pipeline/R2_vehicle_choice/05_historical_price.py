import pandas as pd, numpy as np
from pathlib import Path

MOD = Path(__file__).resolve().parents[1]; ROOT = MOD.parent
KM   = ROOT/"cohort_fleet_model"/"raw"/"vehicle_library.csv"
TH   = ROOT/"cohort_fleet_model"/"raw"/"segment_wheelbase_threshold.csv"
CPI  = MOD/"raw"/"NationalCPI_2020-2025.csv"
OUT  = MOD/"intermediate"/"historical_segment_price.csv"
ENC  = 'utf-8-sig'
CLS  = ['A00', 'A0', 'A', 'B', 'C', 'D']

km = pd.read_csv(KM, encoding=ENC)
th = pd.read_csv(TH, encoding=ENC)
cpi = pd.read_csv(CPI, encoding=ENC).set_index('year')['deflator_to_2025'].to_dict()

ups = th.set_index('segment')['wheelbase_max_mm'].to_dict()
cuts = [0] + [ups[c] for c in ['A00', 'A0', 'A', 'B', 'C']] + [1e9]
km['model_year'] = pd.to_numeric(km['model_year'].astype(str).str.extract(r'(\d{4})')[0], errors='coerce')
km['segment'] = pd.cut(km['body-wheelbasemm'], bins=cuts, labels=CLS, right=True).astype(str)

km.loc[(km['model_year'] <= 2022) & (km['segment'] == 'D'), 'segment'] = 'C'

rows = []
for yr in range(2020, 2026):
    g = km[km['model_year'] == yr]
    for c in CLS:
        gc = g[g['segment'] == c]['basic-msrp_10kcny'].dropna()
        if len(gc) == 0:
            continue
        nom = float(gc.median())
        rows.append({'model_year': yr, 'segment': c, 'msrp_median_nominal_10kcny': round(nom, 4),
                     'n_models': int(len(gc)), 'CPIconversion_factor': cpi.get(yr, 1.0),
                     'msrp_median_202510kcny': round(nom * cpi.get(yr, 1.0), 4)})
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False, encoding=ENC)

vt = pd.read_csv(MOD/"params"/"vehicle_price_trajectory.csv", encoding=ENC)
vt = vt[vt['k'] == 1.0]
v25 = vt[vt['year'] == 2025].set_index('segment')['purchase_price_10kcny']
o25 = out[out['model_year'] == 2025].set_index('segment')['msrp_median_202510kcny']
chk = pd.concat([o25.rename('recompute'), v25.rename('vehicle_price_trajectory')], axis=1).reindex(CLS)
chk['diff'] = (chk['recompute'] - chk['vehicle_price_trajectory']).abs()
print('QC 2025 vsvehicle_price_trajectory(diff_should~0):'); print(chk.to_string())
print(f'\nmax_diff {chk["diff"].max():.4f}')
print(f'\n[output] {OUT}  ({len(out)}rows)')
print('\nhistorical_price(2025real_10kcny) pivot:')
print(out.pivot(index='model_year', columns='segment', values='msrp_median_202510kcny').reindex(columns=CLS).round(2).to_string())
