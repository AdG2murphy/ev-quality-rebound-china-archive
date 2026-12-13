import pandas as pd, numpy as np
from pathlib import Path
import pyreadstat
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']; matplotlib.rcParams['axes.unicode_minus'] = False

CFPS = r'..\..\data\external\cfps2022famecon_202410.dta'
MOD  = Path(__file__).resolve().parents[1]
PAR  = MOD/'params'; MID = MOD/'intermediate'; MID.mkdir(exist_ok=True)
INC_SSP = PAR/'income_trajectory_ssp.csv'
ENC = 'utf-8-sig'

def wmedian(x, w):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w); return np.interp(0.5 * c[-1], c, x)

df, _ = pyreadstat.read_dta(CFPS)
d = df[['fincome1', 'fp5070n', 'fswt_natcs22n']].copy()
d.columns = ['inc', 'car', 'wt']
d = d[d['car'].isin([1, 5])]
d['own'] = (d['car'] == 1).astype(int)
d = d[d['inc'].notna() & (d['inc'] >= 0)]
d['wt'] = d['wt'].fillna(0.0)
d = d[d['wt'] > 0]
n_cfps = len(d)

inc = pd.read_csv(INC_SSP, encoding=ENC)
med_2025 = float(inc[(inc['region_cn'] == 'National') & (inc['year'] == 2025) &
                     (inc['scenario'] == 'SSP2')]['median_hh_cny'].iloc[0])
med_cfps = wmedian(d['inc'].values, d['wt'].values)
scale = med_2025 / med_cfps
d['inc_aligned_wan'] = d['inc'] * scale / 1e4
print(f'CFPSweighted_median={med_cfps/1e4:.2f}10k  this_project2025national_median={med_2025/1e4:.2f}10k  -> scalex{scale:.3f}')
print(f'national_weighted_ownership={np.average(d["own"],weights=d["wt"]):.1%}  samplen={n_cfps}')

x = d['inc_aligned_wan'].values; own = d['own'].values; w = d['wt'].values
NB = 25
edges = np.quantile(x, np.linspace(0, 1, NB + 1)); edges[-1] += 1
bins = np.clip(np.digitize(x, edges) - 1, 0, NB - 1)
bx, by, bw = [], [], []
for b in range(NB):
    m = bins == b
    if w[m].sum() > 0:
        bx.append(np.average(x[m], weights=w[m]))
        by.append(np.average(own[m], weights=w[m]))
        bw.append(w[m].sum())
bx, by, bw = map(np.array, (bx, by, bw))

def logi(x, L, k, x0):
    z = np.clip(-k * (x - x0), -500, 500); return L / (1 + np.exp(z))
popt, _ = curve_fit(logi, bx, by, p0=[0.85, 0.15, 10], sigma=1/np.sqrt(bw),
                    bounds=([0.5, 0.02, -20], [1.0, 1.0, 60]), maxfev=40000)
L, k, x0 = popt
print(f'fit: upperL={L:.3f}  steepnessk={k:.3f}  half_saturationx0={x0:.1f}10k')

grid = np.round(np.arange(0, 300.01, 0.5), 2)
pd.DataFrame({'income_10kcny_2025disposable': grid, 'P_has_vehicle': logi(grid, *popt)}).to_csv(
    PAR/'cfps_purchase_propensity.csv', index=False, encoding=ENC)
pd.DataFrame([{'Lupper': L, 'ksteepness': k, 'x0half_saturation_10kcny': x0, 'scalescale': scale,
              'CFPSmedian_10k': med_cfps/1e4, 'project2025median_10k': med_2025/1e4,
              'samplen': n_cfps, 'source': 'CFPS2022 famecon fp5070nhas_vehiclexfincome1pureincome, weightedfswt_natcs22n; median_align2025disposable'}]
             ).to_csv(MID/'cfps_purchase_propensity_params.csv', index=False, encoding=ENC)

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(bx, by*100, 'o', color='#3C5488', ms=5, alpha=0.6, label='CFPSbinned_ownership')
xx = np.linspace(0, 80, 300); ax.plot(xx, logi(xx, *popt)*100, '-', color='#E64B35', lw=2.5, label='fitted_propensity_curve')
ax.set_xlabel('household_income(10kcny, 2025disposable)'); ax.set_ylabel('ownership_rate %')
ax.set_title(f'CFPS2022 purchase_propensity_curve P(has_vehicle|income)  n={n_cfps}'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); pp = MID/'purchase_propensity_CFPS_preview.png'; plt.savefig(pp, dpi=130)
print(f'\n[output] cfps_purchase_propensity.csv / cfps_purchase_propensity_params.csv / {pp.name}')
