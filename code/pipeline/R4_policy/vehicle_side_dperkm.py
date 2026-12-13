from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]; R4 = ROOT/'output_2'/'R4'; R3F = ROOT/'output_2'/'R3'/'forward'; ENC = 'utf-8-sig'
REG7 = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']
CARB_C = ('S1', 'mid', 'mid'); CARBK = ['ef_scenario', 's_rec_tier', 'phi_tier']; SC = 'X11_both'

FULL = pd.read_csv(R3F/'per_vehicle_perkm_by_segment_year.csv', encoding=ENC)[['region', 'year', *CARBK, 'segment', 'per_vehicle_perkm']]
CUT = pd.read_parquet(R4/'capacity_standard'/'cut_per_vehicle_perkm_trace.parquet')[['baseline', 'm', 'region', 'year', *CARBK, 'segment', 'per_vehicle_perkm']]
nop = pd.read_csv(R4/'reference'/'no_policy_perkm_by_combo_year.csv', encoding=ENC).rename(columns={'EF_scenario': 'ef_scenario'})
nop = nop[nop['scenario'] == SC][['SSP', *CARBK, 'region', 'year', 'perkm']].rename(columns={'perkm': 'perkm_nop'})

shB = pd.read_parquet(R4/'capacity_standard'/'coupled'/'capacity_standard_share_trace.parquet')
shA = pd.read_parquet(R4/'weight_tax'/'coupled'/'weight_tax_share_trace.parquet')
shF = pd.read_parquet(R4/'fixed_tax'/'coupled'/'fixed_tax_share_trace.parquet')
shAB = pd.read_parquet(R4/'combined'/'coupled'/'combined_share_trace.parquet')

def policy_fleet(shares, single):
    m = shares.merge(single, on=['region', 'year', 'segment']); m['x'] = m['share']*m['per_vehicle_perkm']
    return m.groupby(['SSP', *CARBK, 'region', 'year'], as_index=False)['x'].sum().rename(columns={'x': 'perkm_pol'})
def sB(m): return shB[(shB['scenario'] == SC) & (shB['baseline'] == 'B3') & (np.isclose(shB['m'], m))][['SSP', 'region', 'year', 'segment', 'share']]
def cB(m): return CUT[(CUT['baseline'] == 'B3') & (np.isclose(CUT['m'], m))][['region', 'year', *CARBK, 'segment', 'per_vehicle_perkm']]
def sA(t): return shA[(shA['scenario'] == SC) & (shA['version'] == 'strong') & (np.isclose(shA['tau'], t))][['SSP', 'region', 'year', 'segment', 'share']]
def sF(k): return shF[(shF['scenario'] == SC) & (np.isclose(shF['kappa_2026'], k))][['SSP', 'region', 'year', 'segment', 'share']]
def sAB(m, t): return shAB[(shAB['scenario'] == SC) & (shAB['baseline'] == 'B3') & (np.isclose(shAB['m'], m)) & (np.isclose(shAB['tau'], t))][['SSP', 'region', 'year', 'segment', 'share']]

POLICIES = [
    ('weight_progressive_tax', [('Lax', lambda: policy_fleet(sA(3), FULL)), ('Moderate', lambda: policy_fleet(sA(6), FULL)), ('Strict', lambda: policy_fleet(sA(10), FULL))]),
    ('fixed_amount_tax', [('Lax', lambda: policy_fleet(sF(10), FULL)), ('Moderate', lambda: policy_fleet(sF(40), FULL)), ('Strict', lambda: policy_fleet(sF(80), FULL))]),
    ('capacity_standard', [('Lax', lambda: policy_fleet(sB(0.5), cB(0.5))), ('Moderate', lambda: policy_fleet(sB(0.25), cB(0.25))), ('Strict', lambda: policy_fleet(sB(0.0), cB(0.0)))]),
    ('combined', [('Lax', lambda: policy_fleet(sAB(0.5, 3), cB(0.5))), ('Moderate', lambda: policy_fleet(sAB(0.25, 6), cB(0.25))), ('Strict', lambda: policy_fleet(sAB(0.0, 10), cB(0.0)))]),
]

rows = []
for pol, tiers in POLICIES:
    for tname, fn in tiers:
        pf = fn()
        d = pf.merge(nop, on=['SSP', *CARBK, 'region', 'year']); d['delta'] = d['perkm_nop'] - d['perkm_pol']
        gm = d[d['region'].isin(REG7)].groupby(['SSP', *CARBK, 'year'], as_index=False)['delta'].mean()
        for yr, g in gm.groupby('year'):
            cen = g[(g['SSP'] == 'SSP2') & (g['ef_scenario'] == CARB_C[0]) & (g['s_rec_tier'] == CARB_C[1]) & (g['phi_tier'] == CARB_C[2])]['delta']
            rows.append([pol, tname, int(yr), round(float(cen.iloc[0]) if len(cen) else np.nan, 4),
                         round(float(g['delta'].mean()), 4), round(float(g['delta'].min()), 4), round(float(g['delta'].max()), 4), len(g)])
pd.DataFrame(rows, columns=['policy', 'tier', 'year', 'dperkm_central', 'dperkm_81mean', 'dperkm_81min', 'dperkm_81max', 'n_combos']).to_csv(R4/'vehicle_side_dperkm_by_year.csv', index=False, encoding=ENC)
