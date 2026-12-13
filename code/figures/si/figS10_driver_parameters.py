import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
SI   = ROOT/'data'/'processed'/'si'
FIG3 = ROOT/'data'/'processed'/'fig3'
FIG1 = ROOT/'data'/'processed'/'fig1'
OUT  = HERE.parent/'_out'
ENC  = 'utf-8-sig'
MM   = 1/25.4

plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75; plt.rcParams['xtick.major.width'] = 0.6; plt.rcParams['ytick.major.width'] = 0.6
FS = {'panel': 9, 'label': 6.5, 'legend': 5.6, 'tick': 5.5, 'annot': 5.0, 'title': 7}

ef   = pd.read_csv(FIG3/'grid_emission_factor_by_year.csv', encoding=ENC)
rate = pd.read_csv(SI/'diag_battery_rate.csv', encoding=ENC)
srec = pd.read_csv(SI/'diag_srec.csv', encoding=ENC)
phys = pd.read_csv(SI/'physical_by_segment_year.csv', encoding=ENC)
a1   = pd.read_csv(SI/'intensity_battery_Is.csv', encoding=ENC)
a2   = pd.read_csv(SI/'intensity_material_Imat.csv', encoding=ENC)
bp   = pd.read_csv(SI/'battery_mfg_carbon_trajectory_params.csv', encoding=ENC).set_index('symbol')
gl   = pd.read_csv(SI/'glider_carbon_intensity_params.csv', encoding=ENC).set_index('material')
gdp  = pd.read_csv(FIG1/'city_per_capita_gdp.csv', encoding=ENC).sort_values('pcgdp_cny', ascending=False)

CHEM = ['LFP', 'NMC']; TIERS = ['slow', 'mid', 'fast']
T_EN = {'slow': 'Slow', 'mid': 'Central', 'fast': 'Fast'}
LS   = {'slow': ':', 'mid': '-', 'fast': '--'}
I0   = {c: float(bp.loc['I0', c]) for c in CHEM}
PE   = {c: float(bp.loc['p_e', c]) for c in CHEM}
CFL  = {c: float(bp.loc['c_floor', c]) for c in CHEM}
RS   = {c: float(bp.loc['r_s', c]) for c in CHEM}
R0   = {c: (1-PE[c])*I0[c]-CFL[c] for c in CHEM}
MULT = {'slow': float(bp.loc['mult_slow', 'LFP']), 'mid': float(bp.loc['mult_mid', 'LFP']), 'fast': float(bp.loc['mult_fast', 'LFP'])}

def _fail(msg): print('[validation failed]', msg); sys.exit(1)
TOL = 5e-4
for c in CHEM:
    for t in TIERS:
        g = rate[(rate['chemistry'] == c) & (rate['phi_tier'] == t)].set_index('year')['electrification_rate']
        if abs(g[2025]-PE[c]) > 1e-6: _fail(f'V1 {c}{t} rate(2025)!=p_e')
        if abs(g[2050]-PE[c]*MULT[t]) > 1e-6: _fail(f'V1 {c}{t} rate(2050)!=p_e*{MULT[t]}')
_r = rate.copy(); _r['phi_recalc'] = (_r['electrification_rate']-_r['chemistry'].map(PE))*_r['chemistry'].map(I0)/_r['chemistry'].map(R0)
if (dv := (_r['phi_recalc']-_r['phi_retrofit_progress']).abs().max()) > 1e-5: _fail(f'V2 phi check max|d|={dv:.2e}')
efn = ef[ef.region == 'National'].set_index(['scenario', 'year'])['EF']
EFr = lambda y, s: efn[(s, min(int(y), 2060))]/efn[(s, 2025)]
rk  = rate.set_index(['chemistry', 'phi_tier', 'year'])
m3 = 0.0
for _, row in a1.iterrows():
    c, y, scn, t = row['chemistry'], int(row['year']), row['ef_scenario'], row['phi_tier']
    r_, p_ = rk.loc[(c, t, y), 'electrification_rate'], rk.loc[(c, t, y), 'phi_retrofit_progress']
    v = r_*I0[c]*EFr(y, scn) + CFL[c] + (1-p_)*R0[c]*(1-RS[c])**(y-2025)
    m3 = max(m3, abs(v-row['I_s_kgCO2perkWh']))
if m3 > TOL: _fail(f'V3 I_s recompose max|d|={m3:.2e}')
AK = {'slow': 'penetration_2050_anchor_slow', 'mid': 'penetration_2050_anchor_mid', 'fast': 'penetration_2050_anchor_fast'}
for m in ['steel', 'aluminum']:
    for t in TIERS:
        g = srec[(srec['material'] == m) & (srec['s_rec_tier'] == t)].set_index('year')['s_rec_penetration']
        if abs(g[2025]-float(gl.loc[m, 'penetration_2025'])) > 1e-6: _fail(f'V4 {m}{t} s(2025)')
        if abs(g[2050]-float(gl.loc[m, AK[t]])) > 1e-6: _fail(f'V4 {m}{t} s(2050)!=anchor')
sk = srec.set_index(['material', 's_rec_tier', 'year'])
m5 = 0.0
for _, row in a2[a2['material'].isin(['steel', 'aluminum'])].iterrows():
    m, y, scn, t = row['material'], int(row['year']), row['ef_scenario'], row['s_rec_tier']
    s_, nf = sk.loc[(m, t, y), 's_rec_penetration'], sk.loc[(m, t, y), 'non_power_factor']
    prim, sec = float(gl.loc[m, 'primary_carbon_intensity']), float(gl.loc[m, 'secondary_carbon_intensity'])
    pep, pes = float(gl.loc[m, 'primary_power_share']), float(gl.loc[m, 'secondary_power_share'])
    v = (1-s_)*prim*(pep*EFr(y, scn)+(1-pep)*nf) + s_*sec*(pes*EFr(y, scn)+(1-pes)*nf)
    m5 = max(m5, abs(v-row['I_mat_kgCO2perkg']))
if m5 > TOL: _fail(f'V5 I_mat recompose max|d|={m5:.2e}')
_p = phys.copy()
_p['mass_recalc'] = _p['capacity_kwh']*1000*(_p['lfp_share']/_p['rho_LFP']+(1-_p['lfp_share'])/_p['rho_NMC'])
if (dv := (_p['mass_recalc']-_p['battery_mass_kg']).abs().max()) > 0.02: _fail(f'V6 battery mass check max|d|={dv:.3f}kg')
print(f'[check passed] V1-V6 ok: V3 I_s {len(a1)} rows max|d|={m3:.1e}; V5 I_mat max|d|={m5:.1e}')

DISP = {'National': 'China', 'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Guangzhou': 'Guangzhou',
        'Shenzhen': 'Shenzhen', 'Nanjing': 'Nanjing', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing'}
CITY_ORD = list(gdp['city'])
GCOL = dict(zip(CITY_ORD, ['#1B5E43', '#2E7D54', '#3F9163', '#55A26E', '#6FB37E', '#8CC39A', '#ABD3B4']))
C_LFP, C_NMC = '#B5495B', '#3E6B9B'
C_STEEL, C_AL = '#4A4A4A', '#B08968'

FIG_W, FIG_H = 180*MM, 88*MM
fig, axes = plt.subplots(2, 3, figsize=(FIG_W, FIG_H), dpi=300)
fig.subplots_adjust(left=0.068, right=0.988, top=0.945, bottom=0.145, wspace=0.34, hspace=0.46)

def nospine(ax):
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=FS['tick'], length=2)
    ax.grid(ls='--', lw=0.35, alpha=0.25); ax.set_axisbelow(True)

EF_P = [('S4', 'Slow'), ('S1', 'Central'), ('S5', 'Fast')]
for i, (scn, tt) in enumerate(EF_P):
    ax = axes[0, i]
    for reg in CITY_ORD:
        d = ef[(ef.region == reg) & (ef.scenario == scn)].sort_values('year')
        ax.plot(d.year, d.EF, color=GCOL[reg], lw=0.9, label=DISP[reg])
    dn = ef[(ef.region == 'National') & (ef.scenario == scn)].sort_values('year')
    ax.plot(dn.year, dn.EF, color='black', lw=1.5, label='China')
    ax.set_title(tt, fontsize=FS['title'], fontweight='normal', pad=3)
    ax.set_xlim(2020, 2060); ax.set_ylim(0, 0.85)
    ax.set_xticks([2020, 2040, 2060]); nospine(ax)
    if i == 0: ax.set_ylabel('Grid emission factor\n(kgCO$_2$ kWh$^{-1}$)', fontsize=FS['label'], labelpad=2)

hCity = [Line2D([], [], color='black', lw=1.5, label='China')] + \
        [Line2D([], [], color=GCOL[r], lw=1.1, label=DISP[r]) for r in CITY_ORD]
axes[0, 0].legend(handles=hCity, loc='upper right', fontsize=FS['legend'], frameon=False,
                  handlelength=1.1, handletextpad=0.35, labelspacing=0.28, borderaxespad=0.3)

ax = axes[1, 0]
for c, col in [('LFP', C_LFP), ('NMC', C_NMC)]:
    for t in TIERS:
        g = rate[(rate['chemistry'] == c) & (rate['phi_tier'] == t) & (rate['year'] <= 2060)].sort_values('year')
        ax.plot(g['year'], g['electrification_rate']*100, color=col, ls=LS[t], lw=1.0)
for c, col in [('LFP', C_LFP), ('NMC', C_NMC)]:
    emx = (I0[c]-CFL[c])/I0[c]*100
    ax.axhline(emx, color=col, lw=0.6, ls='-', alpha=0.35)
    ax.text(2026, emx+1, f'{c} theoretical ceiling ({emx:.0f}%)', fontsize=FS['annot'], color=col)
ax.set_xlim(2025, 2060); ax.set_ylim(15, 95); ax.set_xticks([2025, 2040, 2060])
ax.set_ylabel('Supply-chain electrification\nrate (% of mfg. carbon)', fontsize=FS['label'], labelpad=2); nospine(ax)

ax = axes[1, 1]
for m, col in [('steel', C_STEEL), ('aluminum', C_AL)]:
    for t in TIERS:
        g = srec[(srec['material'] == m) & (srec['s_rec_tier'] == t) & (srec['year'] <= 2060)].sort_values('year')
        ax.plot(g['year'], g['s_rec_penetration']*100, color=col, ls=LS[t], lw=1.0)
    cap = float(gl.loc[m, 'penetration_cap'])*100
    ax.axhline(cap, color=col, lw=0.6, alpha=0.35)
    ax.text(2026, cap+1.2, f'{"Steel" if m == "steel" else "Aluminium"} supply ceiling ({cap:.0f}%)',
            fontsize=FS['annot'], color=col)
ax.set_xlim(2025, 2060); ax.set_ylim(15, 100); ax.set_xticks([2025, 2040, 2060]); ax.set_yticks([25, 50, 75, 100])
ax.set_ylabel('Secondary-material\npenetration (%)', fontsize=FS['label'], labelpad=2); nospine(ax)

ax = axes[1, 2]
pr = phys[(phys['segment'] == 'A00') & (phys['year'] <= 2060)].sort_values('year')
for key, col, rmax in [('rho_LFP', C_LFP, 200.0), ('rho_NMC', C_NMC, 270.0)]:
    ax.plot(pr['year'], pr[key], color=col, lw=1.2)
    ax.axhline(rmax, color=col, lw=0.6, ls=':', alpha=0.5)
ax.text(2027, 203, 'LFP roadmap ceiling (200)', fontsize=FS['annot'], color=C_LFP, va='bottom')
ax.text(2027, 273, 'NMC roadmap ceiling (270)', fontsize=FS['annot'], color=C_NMC, va='bottom')
ax.set_xlim(2025, 2060); ax.set_ylim(120, 290); ax.set_xticks([2025, 2040, 2060])
ax.set_ylabel('Pack energy density\n(Wh kg$^{-1}$)', fontsize=FS['label'], labelpad=2); nospine(ax)

for ax in axes[0]: ax.set_xlabel('Year', fontsize=FS['label'], labelpad=2)
for ax in axes[1]: ax.set_xlabel('Year', fontsize=FS['label'], labelpad=2)

hBot = [Line2D([], [], color=C_LFP, lw=1.4, label='LFP'), Line2D([], [], color=C_NMC, lw=1.4, label='NMC'),
        Line2D([], [], color=C_STEEL, lw=1.4, label='Steel'), Line2D([], [], color=C_AL, lw=1.4, label='Aluminium'),
        Line2D([], [], color='none', label='Scenario pace (d,e):')] + \
       [Line2D([], [], color='#555', ls=LS[t], lw=1.1, label=f'{T_EN[t]}') for t in TIERS]
fig.legend(handles=hBot, loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=8, frameon=False,
           fontsize=FS['legend'], handlelength=1.4, handletextpad=0.4, columnspacing=1.2)

for i, lab in enumerate('abc'):
    fig.text(0.013+i*0.333, 0.965, lab, fontsize=FS['panel'], fontweight='bold')
for i, lab in enumerate('def'):
    fig.text(0.013+i*0.333, 0.49, lab, fontsize=FS['panel'], fontweight='bold')

for sub in ('png', 'pdf', 'svg'):
    (OUT/sub).mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'png'/'drivers.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'pdf'/'drivers.pdf', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'svg'/'drivers.svg', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved drivers (png/pdf/svg) ->', OUT)
