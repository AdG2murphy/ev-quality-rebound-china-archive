from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[3]; R4 = BASE/'output_2'/'R4'; R3F = BASE/'output_2'/'R3'/'forward'; R2 = BASE/'output_2'/'R2'
ENC = 'utf-8-sig'; CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']; JIDX = {c: i for i, c in enumerate(CLS)}
REG = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']; YEARS = list(range(2025, 2061)); NY = len(YEARS)
SSPS = ['SSP2', 'SSP5', 'SSP3']; FUEL = 241.9; LAG = 7; L = 150000.0; CASES = ['forgo', 'old_ev', 'petrol']
BASELINES = ['B1', 'B2', 'B3', 'B4']
MGRID = [float(x) for x in str(pd.read_csv(BASE/'data_2'/'policy_response'/'params'/'b_scan_config.csv', encoding=ENC).set_index('key')['value']['m_grid']).split(',')]

sv3 = pd.read_csv(R3F/'per_vehicle_perkm_by_segment_year.csv', encoding=ENC); CARB = sorted(set(zip(sv3['ef_scenario'], sv3['s_rec_tier'], sv3['phi_tier']))); CTR = CARB.index(('S1', 'mid', 'mid'))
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
_b2 = pd.read_parquet(R4/'capacity_standard'/'cut_per_vehicle_perkm_trace.parquet')
SVB = {round(m, 3): sv_arr(_b2[(_b2.baseline == 'B3') & (np.isclose(_b2.m, m))]) for m in MGRID}

tr = pd.read_parquet(R2/'exp1_share_trace.parquet'); tr = tr[(tr.k == 1.0) & (tr['beta_tier'] == 'central') & (tr.region.isin(REG))]
NOPOL_SH = {}
for (sc, ssp, reg), g in tr.groupby(['scenario', 'SSP', 'region']):
    A = np.zeros((NY, 6))
    for _, x in g.iterrows():
        yi = int(x['year'])-2025
        if 0 <= yi < NY: A[yi, JIDX[x['segment']]] = x['share']
    NOPOL_SH[(sc, ssp, reg)] = A
def nopol_pc(sc, ssp, reg): return np.einsum('yc,ykc->yk', NOPOL_SH[(sc, ssp, reg)], SV_FULL[reg])
def pol_pc_from(A, sv, reg): return np.einsum('yc,ykc->yk', A, sv[reg])

def share_arr(g, ssp):
    A = np.zeros((NY, 6)); gs = g[g.SSP == ssp]
    for _, x in gs.iterrows():
        yi = int(x['year'])-2025
        if 0 <= yi < NY: A[yi, JIDX[x['segment']]] = x['share']
    return A
def loss_map(df, kcols):
    L2 = {}
    for keys, g in df.groupby(['scenario']+kcols+['region', 'SSP']):
        A = np.zeros(NY)
        for _, x in g.iterrows():
            yi = int(x['year'])-2025
            if 0 <= yi < NY: A[yi] = x['adoption_loss_pct']/100.0
        L2[keys] = A
    return L2

def run_perkm(fam, outdir, kcols, svmode, filt=None):
    SHL = pd.read_parquet(outdir/'coupled'/f'{fam}_share_trace.parquet')
    if filt: SHL = SHL[filt(SHL)]
    LOSS = loss_map(pd.read_csv(outdir/'adoption_loss_by_year.csv', encoding=ENC), kcols)
    SVc = {}
    if svmode == 'B':
        for (bl, m), _ in SHL.groupby(['baseline', 'm']): SVc[(bl, round(m, 3))] = SVB[round(m, 3)]
    rows = []; gcols = ['scenario']+kcols+['region']
    for keys, g in SHL.groupby(gcols):
        d = dict(zip(gcols, keys)); sc = d['scenario']; reg = d['region']
        ssplist = SSPS if sc in ('X10_income_only', 'X11_both') else ['SSP2']
        sv = SV_FULL if svmode == 'A' else SVc[(d['baseline'], round(d['m'], 3))]
        polpc = {ssp: pol_pc_from(share_arr(g, ssp), sv, reg) for ssp in ssplist}
        lk = tuple([sc]+[d[k] for k in kcols]+[reg])
        for yi, y in enumerate(YEARS):
            nets = {c: [] for c in CASES}; ctr = {}
            for ssp in ssplist:
                loss = LOSS.get(lk+(ssp,), np.zeros(NY))[yi]; pol = polpc[ssp][yi]; nop = nopol_pc(sc, ssp, reg)[yi]; pol_old = polpc[ssp][max(0, yi-LAG)]
                nb = (1-loss)*pol-nop
                nets['forgo'].append(nb); nets['old_ev'].append(nb+loss*pol_old); nets['petrol'].append(nb+loss*FUEL)
                if ssp == 'SSP2': ctr = {'forgo': nb[CTR], 'old_ev': (nb+loss*pol_old)[CTR], 'petrol': (nb+loss*FUEL)[CTR]}
            row = dict(d); row['year'] = y
            for case in CASES:
                v = np.concatenate(nets[case])
                row[f'{case}_mean'] = round(float(np.nanmean(v)), 3); row[f'{case}_low'] = round(float(np.nanmin(v)), 3)
                row[f'{case}_hi'] = round(float(np.nanmax(v)), 3); row[f'{case}_central'] = round(float(ctr[case]), 3)
            rows.append(row)
    pd.DataFrame(rows).to_csv(outdir/'net_perkm_by_year.csv', index=False, encoding=ENC)

run_perkm('weight_tax', R4/'weight_tax', ['version', 'tau'], 'A', filt=lambda d: d.version == 'strong')
run_perkm('fixed_tax', R4/'fixed_tax', ['kappa_2026'], 'A')
run_perkm('capacity_standard', R4/'capacity_standard', ['baseline', 'm'], 'B')
run_perkm('combined', R4/'combined', ['baseline', 'm', 'tau'], 'B')

SC = 'X11_both'
sa = pd.read_csv(BASE/'data_2'/'future_sales'/'params'/'seven_city_ev_sales_by_year.csv', encoding=ENC); sa = sa[sa.scenario == 'enhanced']
NARR = {reg: np.array([float(sa[(sa.region == reg) & (sa.year == y)]['ev_sales_10k'].iloc[0])*1e4 if len(sa[(sa.region == reg) & (sa.year == y)]) else 0.0 for y in YEARS]) for reg in REG}
shA = pd.read_parquet(R4/'weight_tax'/'coupled'/'weight_tax_share_trace.parquet')
shF = pd.read_parquet(R4/'fixed_tax'/'coupled'/'fixed_tax_share_trace.parquet')
shB = pd.read_parquet(R4/'capacity_standard'/'coupled'/'capacity_standard_share_trace.parquet')
shAB = pd.read_parquet(R4/'combined'/'coupled'/'combined_share_trace.parquet')
lossA = pd.read_csv(R4/'weight_tax'/'adoption_loss_by_year.csv', encoding=ENC)
lossF = pd.read_csv(R4/'fixed_tax'/'adoption_loss_by_year.csv', encoding=ENC)
lossB = pd.read_csv(R4/'capacity_standard'/'adoption_loss_by_year.csv', encoding=ENC)
lossAB = pd.read_csv(R4/'combined'/'adoption_loss_by_year.csv', encoding=ENC)
TIERS = [
    ('weight_progressive_tax', 'Lax', shA[(shA.scenario == SC) & (shA.version == 'strong') & (np.isclose(shA['tau'], 3))], lossA[(lossA.version == 'strong') & (np.isclose(lossA['tau'], 3))], SV_FULL),
    ('weight_progressive_tax', 'Moderate', shA[(shA.scenario == SC) & (shA.version == 'strong') & (np.isclose(shA['tau'], 6))], lossA[(lossA.version == 'strong') & (np.isclose(lossA['tau'], 6))], SV_FULL),
    ('weight_progressive_tax', 'Strict', shA[(shA.scenario == SC) & (shA.version == 'strong') & (np.isclose(shA['tau'], 10))], lossA[(lossA.version == 'strong') & (np.isclose(lossA['tau'], 10))], SV_FULL),
    ('fixed_amount_tax', 'Lax', shF[(shF.scenario == SC) & (np.isclose(shF['kappa_2026'], 10))], lossF[np.isclose(lossF['kappa_2026'], 10)], SV_FULL),
    ('fixed_amount_tax', 'Moderate', shF[(shF.scenario == SC) & (np.isclose(shF['kappa_2026'], 40))], lossF[np.isclose(lossF['kappa_2026'], 40)], SV_FULL),
    ('fixed_amount_tax', 'Strict', shF[(shF.scenario == SC) & (np.isclose(shF['kappa_2026'], 80))], lossF[np.isclose(lossF['kappa_2026'], 80)], SV_FULL),
    ('capacity_standard', 'Lax', shB[(shB.scenario == SC) & (shB.baseline == 'B3') & (np.isclose(shB.m, 0.5))], lossB[(lossB.baseline == 'B3') & (np.isclose(lossB.m, 0.5))], SVB[0.5]),
    ('capacity_standard', 'Moderate', shB[(shB.scenario == SC) & (shB.baseline == 'B3') & (np.isclose(shB.m, 0.25))], lossB[(lossB.baseline == 'B3') & (np.isclose(lossB.m, 0.25))], SVB[0.25]),
    ('capacity_standard', 'Strict', shB[(shB.scenario == SC) & (shB.baseline == 'B3') & (np.isclose(shB.m, 0.0))], lossB[(lossB.baseline == 'B3') & (np.isclose(lossB.m, 0.0))], SVB[0.0]),
    ('combined', 'Lax', shAB[(shAB.scenario == SC) & (shAB.baseline == 'B3') & (np.isclose(shAB.m, 0.5)) & (np.isclose(shAB['tau'], 3))], lossAB[(lossAB.baseline == 'B3') & (np.isclose(lossAB.m, 0.5)) & (np.isclose(lossAB['tau'], 3))], SVB[0.5]),
    ('combined', 'Moderate', shAB[(shAB.scenario == SC) & (shAB.baseline == 'B3') & (np.isclose(shAB.m, 0.25)) & (np.isclose(shAB['tau'], 6))], lossAB[(lossAB.baseline == 'B3') & (np.isclose(lossAB.m, 0.25)) & (np.isclose(lossAB['tau'], 6))], SVB[0.25]),
    ('combined', 'Strict', shAB[(shAB.scenario == SC) & (shAB.baseline == 'B3') & (np.isclose(shAB.m, 0.0)) & (np.isclose(shAB['tau'], 10))], lossAB[(lossAB.baseline == 'B3') & (np.isclose(lossAB.m, 0.0)) & (np.isclose(lossAB['tau'], 10))], SVB[0.0]),
]
def loss_by_ssp_reg(dl):
    out = {}
    for (ssp, reg), g in dl[dl.scenario == SC].groupby(['SSP', 'region']):
        A = np.zeros(NY)
        for _, x in g.iterrows():
            yi = int(x['year'])-2025
            if 0 <= yi < NY: A[yi] = x['adoption_loss_pct']/100.0
        out[(ssp, reg)] = A
    return out
NOP = {(ssp, reg): nopol_pc(SC, ssp, reg) for ssp in SSPS for reg in REG}
out = []
for pol, tname, shdf, ldf, sv in TIERS:
    LS = loss_by_ssp_reg(ldf)
    POL = {(ssp, reg): pol_pc_from(share_arr(g, ssp), sv, reg) for (ssp, reg), g in shdf.groupby(['SSP', 'region'])}
    cumMt = {case: {} for case in CASES}
    for ssp in SSPS:
        for reg in REG:
            pol_a = POL[(ssp, reg)]; nop_a = NOP[(ssp, reg)]; loss = LS.get((ssp, reg), np.zeros(NY)); N = NARR[reg]
            for yi, y in enumerate(YEARS):
                if y < 2026: continue
                nb = (1-loss[yi])*pol_a[yi] - nop_a[yi]; old = pol_a[max(0, yi-LAG)]
                nets = {'forgo': nb, 'old_ev': nb+loss[yi]*old, 'petrol': nb+loss[yi]*FUEL}
                for case in CASES:
                    for ci in range(len(CARB)):
                        cumMt[case][(ci, ssp)] = cumMt[case].get((ci, ssp), 0.0) + N[yi]*L*nets[case][ci]
    for case in CASES:
        vals = np.array([-v/1e12 for v in cumMt[case].values()]); cen = -cumMt[case][(CTR, 'SSP2')]/1e12
        out.append([pol, tname, case, round(cen, 2), round(vals.min(), 2), round(vals.max(), 2)])
pd.DataFrame(out, columns=['policy', 'tier', 'substitute', 'net_cumulative_Mt_central', 'net_cumulative_Mt_min', 'net_cumulative_Mt_max']).to_csv(R4/'policy_net_cumulative_Mt_by_substitute.csv', index=False, encoding=ENC)
