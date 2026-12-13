import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[3]; R4 = BASE/'output_2'/'R4'; R3F = BASE/'output_2'/'R3'/'forward'; R2 = BASE/'output_2'/'R2'; SKP = BASE/'data_2'/'cohort_fleet_model'/'params'
ENC = 'utf-8-sig'; CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']; JIDX = {c: i for i, c in enumerate(CLS)}
REG = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']; YEARS = list(range(2025, 2061)); NY = len(YEARS)
SSPS = ['SSP2', 'SSP5', 'SSP3']; ZS = [20, 23, 25, 28, 30]; FAM = sys.argv[1] if len(sys.argv) > 1 else 'all'
BASELINES = ['B1', 'B2', 'B3', 'B4']
MGRID = [float(x) for x in str(pd.read_csv(BASE/'data_2'/'policy_response'/'params'/'b_scan_config.csv', encoding=ENC).set_index('key')['value']['m_grid']).split(',')]

sv3 = pd.read_csv(R3F/'per_vehicle_perkm_by_segment_year.csv', encoding=ENC); CARB = sorted(set(zip(sv3['ef_scenario'], sv3['s_rec_tier'], sv3['phi_tier'])))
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
def cov_row(percombo_list):
    v = np.concatenate(percombo_list); v = v[~np.isnan(v)]
    return [round(100*np.mean(v <= z), 1) for z in ZS]

def run_nopol():
    tr = pd.read_parquet(R2/'exp1_share_trace.parquet'); tr = tr[(tr.k == 1.0) & (tr['beta_tier'] == 'central') & (tr.region.isin(REG))]
    sk = pd.read_csv(SKP/'skeleton.csv', encoding=ENC); new25 = sk[(sk['obs_year'].astype(str) == '2025') & (sk['vintage'].astype(str) == '2025')]
    OBS25 = {reg: np.array([float((new25[new25['region'] == reg].groupby('segment')['stock_vehicles'].sum()/new25[new25['region'] == reg]['stock_vehicles'].sum()).get(c, 0.0)) for c in CLS]) for reg in REG}
    rows = []; SH = {}
    for (sc, ssp, reg), g in tr.groupby(['scenario', 'SSP', 'region']):
        A = np.zeros((NY, 6))
        for _, x in g.iterrows():
            yi = int(x['year'])-2025
            if 0 <= yi < NY: A[yi, JIDX[x['segment']]] = x['share']
        SH[(sc, ssp, reg)] = A
    for sc in ['X00_neither', 'X01_cost_only', 'X10_income_only', 'X11_both']:
        ssplist = SSPS if sc in ('X10_income_only', 'X11_both') else ['SSP2']
        for reg in REG:
            for yi, y in enumerate(YEARS):
                pcs = [np.einsum('c,kc->k', SH[(sc, ssp, reg)][yi], SV_FULL[reg][yi]) for ssp in ssplist]
                rows.append([sc, reg, y]+cov_row(pcs))
    for reg in REG:
        for yi, y in enumerate(YEARS):
            rows.append(['hard_frozen', reg, y]+cov_row([np.einsum('c,kc->k', OBS25[reg], SV_FULL[reg][yi])]))
    df = pd.DataFrame(rows, columns=['category', 'region', 'year']+[f'coverage_z{z}' for z in ZS])
    (R4/'reference').mkdir(parents=True, exist_ok=True); df.to_csv(R4/'reference'/'coverage_no_policy_by_year.csv', index=False, encoding=ENC)

def run_pol(fam, outdir, kcols, svmode, filt=None):
    SHL = pd.read_parquet(outdir/'coupled'/f'{fam}_share_trace.parquet')
    if filt: SHL = SHL[filt(SHL)]
    SVB = {}
    if svmode == 'B':
        b2 = pd.read_parquet(R4/'capacity_standard'/'cut_per_vehicle_perkm_trace.parquet')
        for bl in BASELINES:
            for m in MGRID: SVB[(bl, round(m, 3))] = sv_arr(b2[(b2.baseline == bl) & (np.isclose(b2.m, m))])
    rows = []; gcols = ['scenario']+kcols+['region']
    for keys, g in SHL.groupby(gcols):
        d = dict(zip(gcols, keys)); sc = d['scenario']; reg = d['region']
        ssplist = SSPS if sc in ('X10_income_only', 'X11_both') else ['SSP2']
        sv = SV_FULL if svmode == 'A' else SVB[(d['baseline'], round(d['m'], 3))]
        polsh = {}
        for ssp in ssplist:
            A = np.zeros((NY, 6)); gs = g[g.SSP == ssp]
            for _, x in gs.iterrows():
                yi = int(x['year'])-2025
                if 0 <= yi < NY: A[yi, JIDX[x['segment']]] = x['share']
            polsh[ssp] = A
        for yi, y in enumerate(YEARS):
            pcs = [np.einsum('c,kc->k', polsh[ssp][yi], sv[reg][yi]) for ssp in ssplist]
            rows.append([d[c] for c in gcols]+[y]+cov_row(pcs))
    df = pd.DataFrame(rows, columns=gcols+['year']+[f'coverage_z{z}' for z in ZS]); df.to_csv(outdir/'coverage_by_year.csv', index=False, encoding=ENC)

if FAM in ('nopol', 'all'): run_nopol()
if FAM in ('weight_tax', 'all'): run_pol('weight_tax', R4/'weight_tax', ['version', 'tau'], 'A', filt=lambda d: d.version == 'strong')
if FAM in ('fixed_tax', 'all'): run_pol('fixed_tax', R4/'fixed_tax', ['kappa_2026'], 'A')
if FAM in ('capacity_standard', 'all'): run_pol('capacity_standard', R4/'capacity_standard', ['baseline', 'm'], 'B')
if FAM in ('combined', 'all'): run_pol('combined', R4/'combined', ['baseline', 'm', 'tau'], 'B')
