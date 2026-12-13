from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]; R4 = ROOT/'output_2'/'R4'; R3F = ROOT/'output_2'/'R3'/'forward'; ENC = 'utf-8-sig'
REG7 = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']
CARBK = ['ef_scenario', 's_rec_tier', 'phi_tier']; CEN = ('S1', 'mid', 'mid'); SC = 'X11_both'; YMIN = 2026

FULL = pd.read_csv(R3F/'per_vehicle_perkm_by_segment_year.csv', encoding=ENC)[['region', 'year', *CARBK, 'segment', 'per_vehicle_perkm']]
CUT = pd.read_parquet(R4/'capacity_standard'/'cut_per_vehicle_perkm_trace.parquet')[['baseline', 'm', 'region', 'year', *CARBK, 'segment', 'per_vehicle_perkm']]
NOP = pd.read_csv(R4/'reference'/'no_policy_perkm_by_combo_year.csv', encoding=ENC).rename(columns={'EF_scenario': 'ef_scenario'})
NOP = NOP[NOP['scenario'] == SC][['SSP', *CARBK, 'region', 'year', 'perkm']].rename(columns={'perkm': 'perkm_nop'})
SALES = pd.read_csv(ROOT/'data_2'/'future_sales'/'params'/'seven_city_ev_sales_by_year.csv', encoding=ENC)
NW = SALES[SALES['scenario'] == 'enhanced'][['year', 'region', 'ev_sales_10k']].rename(columns={'ev_sales_10k': 'N'})

shB = pd.read_parquet(R4/'capacity_standard'/'coupled'/'capacity_standard_share_trace.parquet')
shA = pd.read_parquet(R4/'weight_tax'/'coupled'/'weight_tax_share_trace.parquet')
shF = pd.read_parquet(R4/'fixed_tax'/'coupled'/'fixed_tax_share_trace.parquet')
shAB = pd.read_parquet(R4/'combined'/'coupled'/'combined_share_trace.parquet')

def pfleet(shares, single):
    m = shares.merge(single, on=['region', 'year', 'segment']); m['x'] = m['share']*m['per_vehicle_perkm']
    return m.groupby(['SSP', *CARBK, 'region', 'year'], as_index=False)['x'].sum().rename(columns={'x': 'perkm_pol'})
def sB(m): return shB[(shB['scenario'] == SC) & (shB['baseline'] == 'B3') & (np.isclose(shB['m'], m))][['SSP', 'region', 'year', 'segment', 'share']]
def cB(m): return CUT[(CUT['baseline'] == 'B3') & (np.isclose(CUT['m'], m))][['region', 'year', *CARBK, 'segment', 'per_vehicle_perkm']]
def sA(t): return shA[(shA['scenario'] == SC) & (shA['version'] == 'strong') & (np.isclose(shA['tau'], t))][['SSP', 'region', 'year', 'segment', 'share']]
def sF(k): return shF[(shF['scenario'] == SC) & (np.isclose(shF['kappa_2026'], k))][['SSP', 'region', 'year', 'segment', 'share']]
def sAB(m, t): return shAB[(shAB['scenario'] == SC) & (shAB['baseline'] == 'B3') & (np.isclose(shAB['m'], m)) & (np.isclose(shAB['tau'], t))][['SSP', 'region', 'year', 'segment', 'share']]

POL = [
    ('weight_progressive_tax', 'weight_tax', [(f'tau={int(t)}', nm, t) for t, nm in [(3, 'Lax'), (4, None), (6, 'Moderate'), (8, None), (10, 'Strict')]], lambda key: pfleet(sA(key), FULL)),
    ('fixed_amount_tax', 'fixed_tax', [(f'kappa={int(k)}', nm, k) for k, nm in [(10, 'Lax'), (20, None), (40, 'Moderate'), (60, None), (80, 'Strict')]], lambda key: pfleet(sF(key), FULL)),
    ('capacity_standard', 'capacity_standard', [(f'm={m:g}', nm, m) for m, nm in [(0.5, 'Lax'), (0.375, None), (0.25, 'Moderate'), (0.125, None), (0.0, 'Strict')]], lambda key: pfleet(sB(key), cB(key))),
    ('combined', 'combined', [(f'm={m:g}.tau={int(t)}', nm, (m, t)) for m, t, nm in [(0.5, 3, 'Lax'), (0.375, 4, None), (0.25, 6, 'Moderate'), (0.125, 8, None), (0.0, 10, 'Strict')]], lambda key: pfleet(sAB(key[0], key[1]), cB(key[0]))),
]
def load_loss(mechdir): d = pd.read_csv(R4/mechdir/'adoption_loss_by_year.csv', encoding=ENC); return d[d['scenario'] == SC]
def loss_knob(d, polval, key):
    if polval == 'weight_progressive_tax': d = d[(d['version'] == 'strong') & (np.isclose(d['tau'], key))]
    elif polval == 'fixed_amount_tax': d = d[np.isclose(d['kappa_2026'], key)]
    elif polval == 'capacity_standard': d = d[(d['baseline'] == 'B3') & (np.isclose(d['m'], key))]
    else: d = d[(d['baseline'] == 'B3') & (np.isclose(d['m'], key[0])) & (np.isclose(d['tau'], key[1]))]
    return d[['SSP', 'region', 'year', 'adoption_loss_pct']]

frontier, percity = [], []
for polval, mechdir, tiers, fleetfn in POL:
    dloss_all = load_loss(mechdir)
    for lab, tname, key in tiers:
        pf = fleetfn(key)
        dd = pf.merge(NOP, on=['SSP', *CARBK, 'region', 'year']); dd['delta'] = dd['perkm_nop'] - dd['perkm_pol']
        dd = dd[dd['year'] >= YMIN]
        ls = loss_knob(dloss_all, polval, key).merge(NW, on=['year', 'region']); ls = ls[ls['year'] >= YMIN]; ls['retainedN'] = ls['N']*(1-ls['adoption_loss_pct']/100)
        dd = dd.merge(ls[['SSP', 'region', 'year', 'retainedN']], on=['SSP', 'region', 'year'])
        gcombo = dd.groupby(['SSP', *CARBK]).apply(lambda g: (g['retainedN']*g['delta']).sum()/g['retainedN'].sum(), include_groups=False).rename('dcum')
        glossS = ls.groupby('SSP').apply(lambda g: 100*(g['N']*g['adoption_loss_pct']/100).sum()/g['N'].sum(), include_groups=False).rename('losscum')
        comb = gcombo.reset_index().merge(glossS.reset_index(), on='SSP')
        cen = comb[(comb.SSP == 'SSP2') & (comb.ef_scenario == CEN[0]) & (comb.s_rec_tier == CEN[1]) & (comb['phi_tier'] == CEN[2])].iloc[0]
        frontier.append([polval, lab, round(comb['losscum'].min(), 3), round(cen['losscum'], 3), round(comb['losscum'].max(), 3),
                         round(comb['dcum'].min(), 3), round(cen['dcum'], 3), round(comb['dcum'].max(), 3)])
        if tname is not None:
            for reg in REG7:
                lr = ls[ls['region'] == reg]
                lcum_ssp = lr.groupby('SSP').apply(lambda g: 100*(g['N']*g['adoption_loss_pct']/100).sum()/g['N'].sum(), include_groups=False)
                dr = dd[dd['region'] == reg]
                dcombo_r = dr.groupby(['SSP', *CARBK]).apply(lambda g: (g['retainedN']*g['delta']).sum()/g['retainedN'].sum(), include_groups=False).rename('dcum').reset_index()
                dcombo_r = dcombo_r.merge(lcum_ssp.rename('lc').reset_index(), on='SSP')
                eff = dcombo_r['dcum']/dcombo_r['lc']; eff = eff[dcombo_r['lc'] > 0.05]
                cen_ssp = lcum_ssp.get('SSP2', np.nan)
                ec = dcombo_r[(dcombo_r.SSP == 'SSP2') & (dcombo_r.ef_scenario == CEN[0]) & (dcombo_r.s_rec_tier == CEN[1]) & (dcombo_r['phi_tier'] == CEN[2])]
                ecen = (ec['dcum'].iloc[0]/cen_ssp) if len(ec) and cen_ssp > 0.05 else np.nan
                percity.append([polval, tname, reg, round(cen_ssp, 3), round(lcum_ssp.min(), 3), round(lcum_ssp.max(), 3),
                                round(ecen, 3) if np.isfinite(ecen) else '', round(eff.min(), 3), round(eff.max(), 3)])
pd.DataFrame(frontier, columns=['policy', 'tier', 'adoption_loss_min', 'adoption_loss_central', 'adoption_loss_max', 'dperkm_min', 'dperkm_central', 'dperkm_max']).to_csv(R4/'policy_cost_benefit_frontier.csv', index=False, encoding=ENC)
pd.DataFrame(percity, columns=['policy', 'tier', 'city', 'adoption_loss_central', 'adoption_loss_SSPmin', 'adoption_loss_SSPmax', 'efficiency_central', 'efficiency_81min', 'efficiency_81max']).to_csv(R4/'policy_by_city.csv', index=False, encoding=ENC)
