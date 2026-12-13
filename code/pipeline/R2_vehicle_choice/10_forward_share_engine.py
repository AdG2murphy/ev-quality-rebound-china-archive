import pandas as pd, numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
ECON = BASE/'data_2'/'economic_model'/'params'
SKP  = BASE/'data_2'/'cohort_fleet_model'/'params'
OUT  = BASE/'output_2'/'R2'; OUT.mkdir(parents=True, exist_ok=True)
ENC  = 'utf-8-sig'
CLS  = ['A00', 'A0', 'A', 'B', 'C', 'D']; JIDX = {c: i for i, c in enumerate(CLS)}
REG  = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']
SSP  = ['SSP2', 'SSP5', 'SSP3']
YEARS = list(range(2025, 2101))
strip = lambda r: r

sp  = pd.read_csv(ECON/'segment_choice_params.csv', encoding=ENC).set_index('params')['value']
ASC = {c: float(sp.get(f'ASC_{c}', 0.0)) for c in CLS}; BR = float(sp['beta_ratio'])
GAM = pd.read_csv(ECON/'city_gamma.csv', encoding=ENC).set_index('region')['gamma'].to_dict()
wdf = pd.read_csv(ECON/'cfps_purchase_propensity.csv', encoding=ENC)
gx  = np.arange(0.5, 250, 1.0)
PB  = np.interp(gx, wdf['income_10kcny_2025disposable'], wdf['P_has_vehicle'])

def fden(a, b, p):
    e = np.append(gx - 0.5, gx[-1] + 0.5)
    with np.errstate(divide='ignore'):
        F = np.where(e <= 0, 0, (1 + (e * 1e4 / b) ** (-a)) ** (-p))
    F[-1] = 1.0; return np.diff(F)
def wpool(inc_df, reg, yr, tco_dict, scen):
    ro = inc_df[(inc_df.region == strip(reg)) & (inc_df.year == yr) & (inc_df.scenario == scen)].iloc[0]
    w = fden(ro.dagum_a, ro.dagum_b, ro.dagum_p) * Py(tco_dict, yr); return w / w.sum()
def predf(w, P, gamma):
    V = (np.array([ASC[c] for c in CLS])[:, None] + BR * np.array(P)[:, None] / gx[None, :]
         + gamma * np.array([JIDX[c] for c in CLS])[:, None])
    V -= V.max(0); e = np.exp(V)
    r = ((e / e.sum(0)) * w[None, :]).sum(1); return r / r.sum()
def model_shares(inc_df, tco, reg, yr, scen):
    return predf(wpool(inc_df, reg, yr, tco, scen), [tco[(yr, c)] for c in CLS], GAM.get(reg, 0.0))

sk = pd.read_csv(SKP/'skeleton.csv', encoding=ENC)
new25 = sk[(sk['obs_year'].astype(str) == '2025') & (sk['vintage'].astype(str) == '2025')]
OBS25 = {}
for reg in REG:
    g = new25[new25['region'] == reg]; tot = g['stock_vehicles'].sum()
    sh = g.groupby('segment')['stock_vehicles'].sum() / tot
    OBS25[reg] = np.array([float(sh.get(c, 0.0)) for c in CLS])

def attr25(name):
    df = pd.read_csv(SKP/f'{name}.csv', encoding=ENC)
    df['vintage'] = df['vintage'].astype(str)
    row = df[df['vintage'] == '2025'].iloc[0]
    return {c: float(row[c]) for c in CLS}
CURB25 = attr25('curb_mass_by_segment_year'); CAP25 = attr25('capacity_by_segment_year')

def build_shares(inc_df, tco_dict):
    rows = []; clip_cnt = 0
    for scen in SSP:
        for reg in REG:
            m25 = model_shares(inc_df, tco_dict, reg, 2025, scen)
            for yr in YEARS:
                s = OBS25[reg] + (model_shares(inc_df, tco_dict, reg, yr, scen) - m25)
                clip_cnt += int((s < 0).sum())
                s = np.clip(s, 0, None); s = s / s.sum()
                for i, c in enumerate(CLS):
                    rows.append((scen, reg, yr, c, round(float(s[i]), 6)))
    return pd.DataFrame(rows, columns=['SSPscenario', 'region', 'year', 'segment', 'share']), clip_cnt

def aggregate(df):
    rows = []
    for (scen, reg, yr), g in df.groupby(['SSPscenario', 'region', 'year']):
        sh = g.set_index('segment')['share']
        avg_m = sum(sh[c] * CURB25[c] for c in CLS)
        avg_c = sum(sh[c] * CAP25[c] for c in CLS)
        cd = sh.get('C', 0.0) + sh.get('D', 0.0)
        rows.append((scen, reg, yr, round(avg_m, 2), round(avg_c, 3), round(cd, 5)))
    return pd.DataFrame(rows, columns=['SSPscenario', 'region', 'year', 'mean_curb_mass_kg', 'mean_battery_capacity_kWh', 'CDshare'])

incF = pd.read_csv(ECON/'income_trajectory_ssp.csv', encoding=ENC)
_tcoF = pd.read_csv(ECON/'annualized_tco_by_year.csv', encoding=ENC); _tcoF = _tcoF[_tcoF['k'] == 1.0]
tcoF = _tcoF.set_index(['year', 'segment'])['annualized_tco_10kcny'].to_dict()

ALPHA, WTP = 0.6, 2.5
_pbc = np.clip(PB, 1e-6, 1 - 1e-6); _logitPB = np.log(_pbc / (1 - _pbc))
_hist = pd.read_csv(ECON/'annualized_tco_historical.csv', encoding=ENC).set_index(['year', 'segment'])
tcoH = _hist['annualized_tco_10kcny'].to_dict(); _ecrH = _hist['ECR_kWh100km'].to_dict()
_ecrF = _tcoF.set_index(['year', 'segment'])['ECR_kWh100km'].to_dict()
_capdf = pd.read_csv(SKP/'capacity_by_segment_year.csv', encoding=ENC).set_index('vintage')
def _ecr(c, y): return _ecrH.get((y, c)) if y <= 2025 else _ecrF.get((y, c))
def _capy(c, y): return float(_capdf.loc[str(y if y <= 2025 else 2025), c])
def _G(c, y): return _capy(c, y) / _ecr(c, y)
def _tco_tilde(tco_dict, c, y): return tco_dict[(y, c)] + WTP * (_G(c, 2022) - _G(c, y)) / 15.0
def _iv(tco_dict, y):
    av = [c for c in CLS if (y, c) in tco_dict]
    U = np.array([ASC[c] + BR * _tco_tilde(tco_dict, c, y) / gx for c in av])
    return np.log(np.exp(U - U.max(0)).sum(0)) + U.max(0)
def Py(tco_dict, y):
    return 1.0 / (1.0 + np.exp(-(_logitPB - ALPHA * (_iv(tcoH, 2022) - _iv(tco_dict, y)))))

x11, clip = build_shares(incF, tcoF)
x11.to_csv(OUT/'share_X11.csv', index=False, encoding=ENC)
agg = aggregate(x11); agg.to_csv(OUT/'aggregate_X11.csv', index=False, encoding=ENC)

print(f'=== X11 forward_share_engine ===  anchor_clip0count={clip}')
chk = x11.groupby(['SSPscenario', 'region', 'year'])['share'].sum()
print(f'share_sum min/max = {chk.min():.5f}/{chk.max():.5f}(should=1)')
cd = lambda s, reg, yr: x11[(x11.SSPscenario == s) & (x11.region == reg) & (x11.year == yr) & x11.segment.isin(['C', 'D'])]['share'].sum()
cd_obs = OBS25['Shanghai'][JIDX['C']] + OBS25['Shanghai'][JIDX['D']]
print(f'anchor_check Shanghai2025 C+D: observed={cd_obs*100:.1f}% vs X11-SSP2={cd("SSP2","Shanghai",2025)*100:.1f}%(should_equal)')
print('\nX11 Shanghai large_carC+D%(anchor_splice) cols=SSP2mid/SSP5fast/SSP3slow:')
print(f"{'year':<6}" + ''.join(f'{s:>9}' for s in SSP))
for yr in [2025, 2030, 2040, 2050, 2060]:
    print(f"{yr:<6}" + ''.join(f'{cd(s,"Shanghai",yr)*100:>9.1f}' for s in SSP))
print('\nShanghai mean_curb_mass/battery_capacity node(SSP2):')
a2 = agg[(agg.SSPscenario == 'SSP2') & (agg.region == 'Shanghai')].set_index('year')
for yr in [2025, 2040, 2060]:
    print(f'  {yr}: curb_mass={a2.loc[yr,"mean_curb_mass_kg"]:.0f}kg  capacity={a2.loc[yr,"mean_battery_capacity_kWh"]:.1f}kWh  CD={a2.loc[yr,"CDshare"]*100:.1f}%')
print(f'\n[output] share_X11.csv({len(x11)}rows) . aggregate_X11.csv({len(agg)}rows) -> {OUT}')
