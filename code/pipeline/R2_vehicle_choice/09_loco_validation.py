import pandas as pd, numpy as np
from pathlib import Path
from scipy.optimize import minimize

MOD = Path(__file__).resolve().parents[1]; ROOT = MOD.parent
MID = MOD/'intermediate'; PAR = MOD/'params'
INCH = r'..\..\data\external\economic_params\income\params\income_distribution_trajectory_actual2025price_2020-2050.csv'
ENC = 'utf-8-sig'
CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']; ASCK = ['A0', 'A', 'B', 'C', 'D']; JIDX = {c: i for i, c in enumerate(CLS)}
REG = ['National', 'Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']
CITIES = REG[1:]; CALYRS = (2024, 2025)

tcoH = pd.read_csv(MID/'annualized_tco_historical.csv', encoding=ENC).set_index(['year', 'segment'])['annualized_tco_10kcny'].to_dict()
wdf = pd.read_csv(PAR/'cfps_purchase_propensity.csv', encoding=ENC)
incH = pd.read_csv(INCH, encoding=ENC)
gx = np.arange(0.5, 250, 1.0); PB = np.interp(gx, wdf['income_10kcny_2025disposable'], wdf['P_has_vehicle'])
strip = lambda r: r

ALPHA, WTP = 0.6, 2.5
_pbc = np.clip(PB, 1e-6, 1 - 1e-6); _logitPB = np.log(_pbc / (1 - _pbc))
_ecrH = pd.read_csv(MID/'annualized_tco_historical.csv', encoding=ENC).set_index(['year', 'segment'])['ECR_kWh100km'].to_dict()
_capdf = pd.read_csv(ROOT/'cohort_fleet_model'/'params'/'capacity_by_segment_year.csv', encoding=ENC).set_index('vintage')
def _G(c, y): return float(_capdf.loc[str(y), c]) / _ecrH[(y, c)]
def _tco_tilde(c, y): return tcoH[(y, c)] + WTP * (_G(c, 2022) - _G(c, y)) / 15.0
def _iv(ASC, br, y):
    av = [c for c in CLS if (y, c) in tcoH]
    U = np.array([ASC[c] + br * _tco_tilde(c, y) / gx for c in av])
    return np.log(np.exp(U - U.max(0)).sum(0)) + U.max(0)
def Py(ASC, br, y):
    return 1.0 / (1.0 + np.exp(-(_logitPB - ALPHA * (_iv(ASC, br, 2022) - _iv(ASC, br, y)))))

sk = pd.read_csv(ROOT/'cohort_fleet_model'/'params'/'skeleton.csv', encoding=ENC)
new = sk[sk['vintage'].astype(str) == sk['obs_year'].astype(str)]
rows = []
for (reg, yr), g in new.groupby(['region', 'obs_year']):
    tot = g['stock_vehicles'].sum()
    if tot <= 0 or yr not in range(2020, 2026): continue
    sh = g.groupby('segment')['stock_vehicles'].sum() / tot
    for c in CLS: rows.append({'region': reg, 'year': yr, 'segment': c, 'share': float(sh.get(c, 0.0))})
t = pd.DataFrame(rows)

def fden(a, b, p):
    e = np.append(gx - 0.5, gx[-1] + 0.5)
    with np.errstate(divide='ignore'):
        F = np.where(e <= 0, 0, (1 + (e * 1e4 / b) ** (-a)) ** (-p))
    F[-1] = 1.0; return np.diff(F)
def wpool(reg, yr, ASC, br):
    ro = incH[(incH.region_cn == strip(reg)) & (incH.year == yr)].iloc[0]
    w = fden(ro.dagum_a, ro.dagum_b, ro.dagum_p) * Py(ASC, br, yr); return w / w.sum()
def predf(w, P, av, ASC, br):
    V = (np.array([ASC[c] for c in av])[:, None] + br * np.array(P)[:, None] / gx[None, :])
    V -= V.max(0); e = np.exp(V); r = ((e / e.sum(0)) * w[None, :]).sum(1); return r / r.sum()
def obs_shares(reg, yr, av):
    g = t[(t['region'] == reg) & (t['year'] == yr)].set_index('segment')['share']
    return np.array([g.get(c, 0.0) for c in av])
unpack = lambda th: ({'A00': 0.0, **dict(zip(ASCK, th[:5]))}, th[5])
def fit(exclude=None):
    M = []
    for (reg, yr), g in t.groupby(['region', 'year']):
        if yr not in CALYRS or reg == exclude: continue
        if len(incH[(incH.region_cn == strip(reg)) & (incH.year == yr)]) == 0: continue
        av = [c for c in CLS if (yr, c) in tcoH]; ob = obs_shares(reg, yr, av)
        if ob.sum() > 0: M.append((reg, yr, av, ob))
    def loss(th):
        ASC, br = unpack(th)
        s = 0.0
        for reg, yr, av, ob in M:
            w = wpool(reg, yr, ASC, br)
            s += np.sum((predf(w, [tcoH[(yr, c)] for c in av], av, ASC, br) - ob) ** 2)
        return s
    r = minimize(loss, [-3, -1, .3, 1, -.5, -9], method='Nelder-Mead', options={'maxiter': 40000, 'fatol': 1e-10, 'xatol': 1e-6})
    return unpack(r.x)

ASC_full, BR_full = fit(None)
print(f'full_data beta_ratio = {BR_full:.3f}')
loco_rows = []; betas = {'full_data': BR_full}
for city in CITIES:
    ASC_f, BR_f = fit(exclude=city); betas[city] = BR_f
    for yr in CALYRS:
        av = [c for c in CLS if (yr, c) in tcoH]; w = wpool(city, yr, ASC_f, BR_f)
        pred = predf(w, [tcoH[(yr, c)] for c in av], av, ASC_f, BR_f); ob = obs_shares(city, yr, av)
        for c, o, p in zip(av, ob, pred):
            loco_rows.append({'held_out_city': city, 'year': yr, 'segment': c, 'observed': o * 100, 'pred_LOCO': p * 100})
    print(f'  held_out {strip(city):4}: beta_fold = {BR_f:.3f}')
L = pd.DataFrame(loco_rows); L.to_csv(MID/'segment_choice_loco_obs_vs_pred.csv', index=False, encoding=ENC)
pd.DataFrame([{'held_out_city': ('full_data' if k == 'full_data' else strip(k)), 'beta': v} for k, v in betas.items()]).to_csv(MID/'segment_choice_loco_beta.csv', index=False, encoding=ENC)
R = np.corrcoef(L['observed'], L['pred_LOCO'])[0, 1]; MAE = (L['observed'] - L['pred_LOCO']).abs().mean(); bvals = [betas[c] for c in CITIES]
print(f'\n* LOCO held_out_pred: R={R:.3f}  MAE={MAE:.2f}pp  n={len(L)}')
print(f'* beta stability: full_data{BR_full:.2f} . 7discount[{min(bvals):.2f},{max(bvals):.2f}] . std{np.std(bvals):.3f}')

sp = pd.read_csv(PAR/'segment_choice_params.csv', encoding=ENC)
sp = sp[~sp['params'].isin(['beta_ratio_low', 'beta_ratio_high'])]
add = pd.DataFrame([
    {'params': 'beta_ratio_low',  'value': round(min(bvals), 4), 'source': f'LOCO 7discount_min(held_out{strip([c for c in CITIES if betas[c]==min(bvals)][0])});cost_sensitivity_robust_lower'},
    {'params': 'beta_ratio_high', 'value': round(max(bvals), 4), 'source': f'LOCO 7discount_max(held_out{strip([c for c in CITIES if betas[c]==max(bvals)][0])});cost_sensitivity_robust_upper'},
])
pd.concat([sp, add], ignore_index=True).to_csv(PAR/'segment_choice_params.csv', index=False, encoding=ENC)
print(f'-> written_back segment_choice_params.csv: beta_ratio_low={min(bvals):.4f} / high={max(bvals):.4f}')
