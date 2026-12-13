import pandas as pd, numpy as np
from pathlib import Path
from scipy.optimize import minimize, minimize_scalar
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

MOD = Path(__file__).resolve().parents[1]; ROOT = MOD.parent
PAR = MOD/'params'; MID = MOD/'intermediate'
INCH = r'..\..\data\external\economic_params\income\params\income_distribution_trajectory_actual2025price_2020-2050.csv'
ENC = 'utf-8-sig'
CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']; ASCK = ['A0', 'A', 'B', 'C', 'D']
JIDX = {c: i for i, c in enumerate(CLS)}
REG = ['National', 'Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']
CALYRS = (2024, 2025)

tcoH = pd.read_csv(MID/'annualized_tco_historical.csv', encoding=ENC).set_index(['year', 'segment'])['annualized_tco_10kcny'].to_dict()
_tcoF = pd.read_csv(PAR/'annualized_tco_by_year.csv', encoding=ENC); _tcoF = _tcoF[_tcoF['k'] == 1.0]
tcoF = _tcoF.set_index(['year', 'segment'])['annualized_tco_10kcny'].to_dict()
wdf = pd.read_csv(PAR/'cfps_purchase_propensity.csv', encoding=ENC)
incH = pd.read_csv(INCH, encoding=ENC)
incF = pd.read_csv(PAR/'income_trajectory_ssp.csv', encoding=ENC)
gx = np.arange(0.5, 250, 1.0)
PB = np.interp(gx, wdf['income_10kcny_2025disposable'], wdf['P_has_vehicle'])
strip = lambda r: r

ALPHA, WTP = 0.6, 2.5
_pbc = np.clip(PB, 1e-6, 1 - 1e-6); _logitPB = np.log(_pbc / (1 - _pbc))
_ecrH = pd.read_csv(MID/'annualized_tco_historical.csv', encoding=ENC).set_index(['year', 'segment'])['ECR_kWh100km'].to_dict()
_ecrF = _tcoF.set_index(['year', 'segment'])['ECR_kWh100km'].to_dict()
_capdf = pd.read_csv(ROOT/'cohort_fleet_model'/'params'/'capacity_by_segment_year.csv', encoding=ENC).set_index('vintage')
def _ecr(c, y): return _ecrH.get((y, c)) if y <= 2025 else _ecrF.get((y, c))
def _capy(c, y): return float(_capdf.loc[str(y if y <= 2025 else 2025), c])
def _G(c, y): return _capy(c, y) / _ecr(c, y)
def _tco_tilde(tco_dict, c, y): return tco_dict[(y, c)] + WTP * (_G(c, 2022) - _G(c, y)) / 15.0
def _iv(ASC, br, tco_dict, y):
    av = [c for c in CLS if (y, c) in tco_dict]
    U = np.array([ASC[c] + br * _tco_tilde(tco_dict, c, y) / gx for c in av])
    return np.log(np.exp(U - U.max(0)).sum(0)) + U.max(0)
def Py(ASC, br, tco_dict, y):
    dIV = _iv(ASC, br, tcoH, 2022) - _iv(ASC, br, tco_dict, y)
    return 1.0 / (1.0 + np.exp(-(_logitPB - ALPHA * dIV)))

sk = pd.read_csv(ROOT/'cohort_fleet_model'/'params'/'skeleton.csv', encoding=ENC)
new = sk[sk['vintage'].astype(str) == sk['obs_year'].astype(str)]
rows = []
for (reg, yr), g in new.groupby(['region', 'obs_year']):
    tot = g['stock_vehicles'].sum()
    if tot <= 0 or yr not in range(2020, 2026): continue
    sh = g.groupby('segment')['stock_vehicles'].sum() / tot
    ro = incH[(incH.region_cn == strip(reg)) & (incH.year == yr)]
    mi = float(ro['median_hh_cny'].iloc[0]) / 1e4 if len(ro) else np.nan
    for c in CLS:
        rows.append({'region': reg, 'year': yr, 'segment': c, 'share': float(sh.get(c, 0.0)),
                     'annualized_tco_10kcny': tcoH.get((yr, c), np.nan), 'income_median_10kcny': mi})
t = pd.DataFrame(rows)
t[t['region'] != 'National'].to_csv(MID/'segment_choice_estimation_table.csv', index=False, encoding=ENC)

def fden(a, b, p):
    e = np.append(gx - 0.5, gx[-1] + 0.5)
    with np.errstate(divide='ignore'):
        F = np.where(e <= 0, 0, (1 + (e * 1e4 / b) ** (-a)) ** (-p))
    F[-1] = 1.0; return np.diff(F)
def wpool(inc_df, reg, yr, ASC, br, tco_dict, scen=None):
    m = (inc_df.region_cn == strip(reg)) & (inc_df.year == yr)
    if scen: m &= (inc_df.scenario == scen)
    ro = inc_df[m].iloc[0]
    w = fden(ro.dagum_a, ro.dagum_b, ro.dagum_p) * Py(ASC, br, tco_dict, yr); return w / w.sum()
def predf(w, P, avail, ASC, br, gamma=0.0):
    V = (np.array([ASC[c] for c in avail])[:, None]
         + br * np.array(P)[:, None] / gx[None, :]
         + gamma * np.array([JIDX[c] for c in avail])[:, None])
    V -= V.max(0); e = np.exp(V)
    r = ((e / e.sum(0)) * w[None, :]).sum(1); return r / r.sum()
def obs_shares(reg, yr, av):
    g = t[(t['region'] == reg) & (t['year'] == yr)].set_index('segment')['share']
    return np.array([g.get(c, 0.0) for c in av])

M = []
for (reg, yr), g in t.groupby(['region', 'year']):
    if yr not in CALYRS: continue
    if len(incH[(incH.region_cn == strip(reg)) & (incH.year == yr)]) == 0: continue
    av = [c for c in CLS if (yr, c) in tcoH]
    ob = obs_shares(reg, yr, av)
    if ob.sum() > 0: M.append((reg, yr, av, ob))
unpack = lambda th: ({'A00': 0.0, **dict(zip(ASCK, th[:5]))}, th[5])
def loss(th):
    ASC, br = unpack(th)
    s = 0.0
    for reg, yr, av, ob in M:
        w = wpool(incH, reg, yr, ASC, br, tcoH)
        s += np.sum((predf(w, [tcoH[(yr, c)] for c in av], av, ASC, br) - ob) ** 2)
    return s
res = minimize(loss, [-3, -1, .3, 1, -.5, -9], method='Nelder-Mead',
               options={'maxiter': 40000, 'fatol': 1e-10, 'xatol': 1e-6})
ASC, BR = unpack(res.x)
pd.DataFrame([{'params': f'ASC_{c}', 'value': round(ASC[c], 4)} for c in CLS] +
             [{'params': 'beta_ratio', 'value': round(BR, 4)}]).assign(
    source='least-squares joint two-layer fit (P_y self-consistent) to 2024-25 observed shares; price=annualized_tco(06); reference=A00')\
    .to_csv(PAR/'segment_choice_params.csv', index=False, encoding=ENC)
print('[no1step estimated]ASC:', {c: round(ASC[c], 2) for c in CLS}, f'beta_ratio={BR:.3f}  loss={res.fun:.5f}')

def model_shares(reg, yr, gamma, inc_df, tco, scen=None):
    w = wpool(inc_df, reg, yr, ASC, BR, tco, scen)
    av = [c for c in CLS if (yr, c) in tco]
    return av, predf(w, [tco[(yr, c)] for c in av], av, ASC, BR, gamma)

GAM, rows = {}, []
for reg in REG:
    def sse(gm):
        return sum(float(np.sum((model_shares(reg, yr, gm, incH, tcoH)[1]
                                 - obs_shares(reg, yr, CLS)) ** 2)) for yr in CALYRS)
    r = minimize_scalar(sse, bounds=(-1.5, 1.5), method='bounded', options={'xatol': 1e-7})
    GAM[reg] = float(r.x)
    assert abs(GAM[reg]) < 1.45, f'{reg} gammahit_bound'
    av, p0 = model_shares(reg, 2025, 0.0, incH, tcoH)
    _, p1 = model_shares(reg, 2025, GAM[reg], incH, tcoH)
    ob = obs_shares(reg, 2025, av)
    cd = lambda s: sum(s[av.index(c)] for c in ['C', 'D'])
    rows.append({'region': reg, 'gamma': round(GAM[reg], 4), 'SSE_joint_gamma0': round(sse(0.0), 5),
                 'SSE_joint_gamma': round(r.fun, 5), 'CD25_observed': round(cd(ob), 4),
                 'CD25_gamma0': round(cd(p0), 4), 'CD25_gamma': round(cd(p1), 4)})
gdf = pd.DataFrame(rows).assign(
    source='two_step_no2step:gammacalibrate_mature2024-25joint(LSQtwoyearx6level),size=segment_index,forward_frozen;single_year2025version_because2024held_out_worse_drop;Case3use_anchor_splice')
gdf[gdf['region'] != 'National'].to_csv(PAR/'city_gamma.csv', index=False, encoding=ENC)
print('\n[no2step calibrated gamma]'); print(gdf.drop(columns='source').to_string(index=False))

pts = []
for (reg, yr), g in t.groupby(['region', 'year']):
    if len(incH[(incH.region_cn == strip(reg)) & (incH.year == yr)]) == 0: continue
    av, p0 = model_shares(reg, yr, 0.0, incH, tcoH)
    _, p1 = model_shares(reg, yr, GAM[reg], incH, tcoH)
    ob = obs_shares(reg, yr, av)
    if ob.sum() <= 0: continue
    for c, o, a, b in zip(av, ob, p0, p1):
        pts.append({'region': reg, 'year': yr, 'segment': c, 'observed': o * 100, 'pred_no_gamma': a * 100, 'pred_with_gamma': b * 100})
d = pd.DataFrame(pts)
d['group'] = np.where(d['year'].isin(CALYRS), 'in', 'out')
d = d[d['region'] != 'National'].reset_index(drop=True)
d.to_csv(MID/'segment_choice_backtest_obs_vs_pred.csv', index=False, encoding=ENC)
print('\n[backtest MAE(pp) pred_no_gamma->pred_with_gamma]')
for yrs, lab in [([2020, 2021, 2022], '2020-22'), ([2023], '2023'), ([2024], '2024window'), ([2025], '2025window')]:
    g = d[d['year'].isin(yrs)]
    print(f'  {lab}: {(g["observed"]-g["pred_no_gamma"]).abs().mean():.2f}->{(g["observed"]-g["pred_with_gamma"]).abs().mean():.2f}')

rall = np.corrcoef(d['observed'], d['pred_with_gamma'])[0, 1]
print(f'  population R(observed,pred_with_gamma)={rall:.4f}  MAE={np.abs(d["observed"]-d["pred_with_gamma"]).mean():.2f}pp')

rows = []
for reg in REG:
    for yr in range(2025, 2061):
        av, sh = model_shares(reg, yr, GAM[reg], incF, tcoF, scen='SSP2')
        s = dict(zip(av, sh))
        for c in CLS:
            rows.append({'region': reg, 'year': yr, 'segment': c, 'share': round(s.get(c, 0.0), 5)})
fwd = pd.DataFrame(rows)
fwd[fwd['region'] != 'National'].to_csv(MID/'segment_share_ssp2_preview.csv', index=False, encoding=ENC)
cdf = lambda reg, yr: fwd[(fwd['region'] == reg) & (fwd['year'] == yr) & fwd['segment'].isin(['C', 'D'])]['share'].sum()
print('\n[headline(pred_with_gamma,SSP2preview) large_carC+D]([warn]official_share=pipelineanchor_splice)')
for reg in REG:
    print(f'  {strip(reg):>4}: 2025={cdf(reg,2025)*100:.1f}%  2050={cdf(reg,2050)*100:.1f}%  2060={cdf(reg,2060)*100:.1f}%')
print('\n[output] params/{segment_choice_params,city_gamma}.csv . intermediate/{segment_choice_estimation_table,segment_choice_backtest_obs_vs_pred,segment_share_ssp2_preview}.csv')
