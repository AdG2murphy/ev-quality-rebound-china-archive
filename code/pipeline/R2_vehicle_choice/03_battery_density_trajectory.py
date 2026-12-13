import pandas as pd, numpy as np, matplotlib
from pathlib import Path
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']; plt.rcParams['axes.unicode_minus'] = False

MOD = Path(__file__).resolve().parents[1]
PAR = MOD/"params"; MID = MOD/"intermediate"; PAR.mkdir(exist_ok=True); MID.mkdir(exist_ok=True)

SYS = {
    'LFP': dict(r0=139.03, rmax=200.0, g_new=0.21, g_net=0.030, y0=2025, anchor='LFP cell 240-275@2035(inclLMFP)->packlevel~2035near_cap', c='#C03D3E'),
    'NMC': dict(r0=177.46, rmax=270.0, g_new=0.14, g_net=0.0165, y0=2025, anchor='NMC cell 360-410@2035(high_nickel+silicon_anode)->packlevel~2040near_cap', c='#4878CF'),

}
def rho(p, y, g):
    y = np.asarray(y, float)
    return np.where(y < p['y0'], np.nan, p['rmax'] - (p['rmax'] - p['r0']) * (1 - g) ** (y - p['y0']))

OUT = PAR/'battery_density_trajectory_params.csv'
rows = []
for k, p in SYS.items():
    rr = lambda y: round(float(rho(p, y, p['g_new'])), 1)
    rows.append({'chemistry': k, 'rho_2025_packlevel': p['r0'], 'rho_max': p['rmax'], 'gevolution_rate': p['g_new'],
                 'start_year': p['y0'], 'rho2030': rr(2030), 'rho2035': rr(2035), 'rho2040': rr(2040),
                 'rho2050': rr(2050), 'rho2060': rr(2060), 'unit': 'Wh/kg(packlevel)',
                 'shape': 'concave_saturation(2params,no_kinkyear)', 'external_anchor': p['anchor'],
                 'source': 'rho_max/roadmap=Battery Design cell density roadmap+Wikipedia LFP+NMCliterature(literature#20);form=clean_versionsame'})
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False, encoding='utf-8-sig')
print('write', OUT); print(df[['chemistry', 'rho_2025_packlevel', 'rho_max', 'gevolution_rate', 'rho2030', 'rho2035', 'rho2040', 'rho2050', 'rho2060']].to_string(index=False))

yrs = np.arange(2025, 2061)
fig, ax = plt.subplots(figsize=(8.5, 5.2))
for k, p in SYS.items():
    ax.plot(yrs, rho(p, yrs, p['g_new']), color=p['c'], lw=2.6, label=f'{k} concave(g={p["g_new"]},~{"2035" if k=="LFP" else "2040"}near_cap)')
    ax.plot(yrs, rho(p, yrs, p['g_net']), color=p['c'], lw=1.5, ls='--', alpha=0.7, label=f'{k} clean_versionslowspeed(g={p["g_net"]},2060below_cap)')
    ax.axhline(p['rmax'], color=p['c'], ls=':', lw=0.8, alpha=0.5)
    ax.text(2025.3, p['rmax'] + 2, f'{k} cap {p["rmax"]:.0f}', fontsize=8, color=p['c'])
ax.set_xlabel('year'); ax.set_ylabel('pack_energy_density (Wh/kg, packlevel)'); ax.set_ylim(120, 290)
ax.set_title('battery_density_trajectory: clean_versionslowspeed(dummy, 2060below_cap) vs concave(actual, 2035/40near_cap)')
ax.legend(fontsize=8.5, loc='lower right'); ax.grid(alpha=0.25)
pth = MID/'_tmp_pack_density_clean_versionvsconcave.png'
plt.tight_layout(); plt.savefig(pth, dpi=130); print('\nsaved', pth)
