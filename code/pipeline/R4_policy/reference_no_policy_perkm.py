from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[3]
R4 = BASE/'output_2'/'R4'; R3F = BASE/'output_2'/'R3'/'forward'; R2 = BASE/'output_2'/'R2'; SKP = BASE/'data_2'/'cohort_fleet_model'/'params'
ENC = 'utf-8-sig'; CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']; JIDX = {c: i for i, c in enumerate(CLS)}
REG = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']
YEARS = list(range(2025, 2061)); NY = len(YEARS); SSPS = ['SSP2', 'SSP5', 'SSP3']

sv3 = pd.read_csv(R3F/'per_vehicle_perkm_by_segment_year.csv', encoding=ENC)
CARB = sorted(set(zip(sv3['ef_scenario'], sv3['s_rec_tier'], sv3['phi_tier'])))
def sv_arr(df):
    out = {}
    for reg in REG:
        g = df[df.region == reg]; A = np.full((NY, len(CARB), 6), np.nan)
        for _, x in g.iterrows():
            yi = int(x['year'])-2025
            if 0 <= yi < NY: A[yi, CARB.index((x['ef_scenario'], x['s_rec_tier'], x['phi_tier'])), JIDX[x['segment']]] = x['per_vehicle_perkm']
        out[reg] = A
    return out
SV_FULL = sv_arr(sv3)

tr = pd.read_parquet(R2/'exp1_share_trace.parquet'); tr = tr[(tr.k == 1.0) & (tr['beta_tier'] == 'central') & (tr.region.isin(REG))]
SH = {}
for (sc, ssp, reg), g in tr.groupby(['scenario', 'SSP', 'region']):
    A = np.zeros((NY, 6))
    for _, x in g.iterrows():
        yi = int(x['year'])-2025
        if 0 <= yi < NY: A[yi, JIDX[x['segment']]] = x['share']
    SH[(sc, ssp, reg)] = A
sk = pd.read_csv(SKP/'skeleton.csv', encoding=ENC); new25 = sk[(sk['obs_year'].astype(str) == '2025') & (sk['vintage'].astype(str) == '2025')]
OBS25 = {reg: np.array([float((new25[new25['region'] == reg].groupby('segment')['stock_vehicles'].sum()
                             / new25[new25['region'] == reg]['stock_vehicles'].sum()).get(c, 0.0)) for c in CLS]) for reg in REG}

rows = []
def emit(sc_short, reg, y, ssp_lbl, share_vec, sv_yi):
    pcs = np.einsum('c,kc->k', share_vec, sv_yi)
    for k, (ef, sr, phi) in enumerate(CARB):
        if not np.isnan(pcs[k]):
            rows.append([sc_short, reg, y, ssp_lbl, ef, sr, phi, round(float(pcs[k]), 4)])
for sc in ['X00_neither', 'X01_cost_only', 'X10_income_only', 'X11_both']:
    ssplist = SSPS if sc in ('X10_income_only', 'X11_both') else ['SSP2']
    for reg in REG:
        for yi, y in enumerate(YEARS):
            for ssp in ssplist:
                emit(sc, reg, y, (ssp if len(ssplist) > 1 else '-'), SH[(sc, ssp, reg)][yi], SV_FULL[reg][yi])
for reg in REG:
    for yi, y in enumerate(YEARS):
        emit('hard_frozen', reg, y, '-', OBS25[reg], SV_FULL[reg][yi])
out = pd.DataFrame(rows, columns=['scenario', 'region', 'year', 'SSP', 'EF_scenario', 's_rec_tier', 'phi_tier', 'perkm'])
(R4/'reference').mkdir(parents=True, exist_ok=True)
out.to_csv(R4/'reference'/'no_policy_perkm_by_combo_year.csv', index=False, encoding=ENC)
