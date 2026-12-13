import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
SI   = ROOT/'data'/'processed'/'si'
PERKM = SI/'per_vehicle_perkm_by_segment_year.csv'
OUT  = HERE.parent/'_out'
ENC  = 'utf-8-sig'
MM   = 1/25.4

plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75; plt.rcParams['xtick.major.width'] = 0.6; plt.rcParams['ytick.major.width'] = 0.6
FS = {'panel': 9, 'label': 6.5, 'legend': 5.6, 'tick': 5.5, 'annot': 5.0}

Is   = pd.read_csv(SI/'intensity_battery_Is.csv', encoding=ENC)
Imat = pd.read_csv(SI/'intensity_material_Imat.csv', encoding=ENC)
phys = pd.read_csv(SI/'physical_by_segment_year.csv', encoding=ENC)
pk   = pd.read_csv(PERKM, encoding=ENC)
bp   = pd.read_csv(SI/'battery_mfg_carbon_trajectory_params.csv', encoding=ENC).set_index('symbol')
km   = pd.read_csv(SI/'annual_mileage.csv', encoding=ENC)

CHEM  = ['LFP', 'NMC']
TIERS = ['slow', 'mid', 'fast']
EF_SC = ['S4', 'S1', 'S5']
CLASSES = ['A00', 'A0', 'A', 'B', 'C', 'D']
CFL  = {c: float(bp.loc['c_floor', c]) for c in CHEM}
KM_YR = float(km[km['obs_year'] == 2025]['mileage_km_per_year'].iloc[0])
FU = KM_YR*15
YMAX = 2060

YEARS = np.array([y for y in sorted(Is['year'].unique()) if y <= YMAX])
Ik = Is.set_index(['chemistry', 'ef_scenario', 'phi_tier', 'year'])['I_s_kgCO2perkWh']
Imk = Imat.set_index(['material', 'ef_scenario', 's_rec_tier', 'year'])['I_mat_kgCO2perkg']
CAP = {c: float(phys[phys['segment'] == c]['capacity_kwh'].iloc[0]) for c in CLASSES}
SLF = {c: float(phys[phys['segment'] == c]['lfp_share'].iloc[0]) for c in CLASSES}
REG0 = pk['region'].iloc[0]

def Is_grid(chem):
    cols = [(ef, ph) for ef in EF_SC for ph in TIERS]
    M = np.array([[Ik.loc[(chem, ef, ph, y)] for (ef, ph) in cols] for y in YEARS])
    return M, cols

def Imat_grid(mat):
    cols = [(ef, sr) for ef in EF_SC for sr in TIERS]
    M = np.array([[Imk.loc[(mat, ef, sr, y)] for (ef, sr) in cols] for y in YEARS])
    return M, cols

def veh_env(col, collapse_col, collapse_val):
    sub = pk[(pk['region'] == REG0) & (pk[collapse_col] == collapse_val) & (pk['year'] <= YMAX)]
    out = {}
    for cls in CLASSES:
        g = sub[sub['segment'] == cls].groupby('year')[col].agg(['min', 'max']).sort_index()
        out[cls] = (g.index.values, g['min'].values*FU/1e6, g['max'].values*FU/1e6)
    return out

def _fail(msg): print('[validation failed]', msg); sys.exit(1)

for chem in CHEM:
    M, cols = Is_grid(chem)
    if not np.allclose(M.min(axis=1), M[:, cols.index(('S5', 'fast'))], atol=1e-9): _fail(f'V1 {chem} min!=(S5,fast)')
    if not np.allclose(M.max(axis=1), M[:, cols.index(('S4', 'slow'))], atol=1e-9): _fail(f'V1 {chem} max!=(S4,slow)')

for mat in ['steel', 'aluminum']:
    M, cols = Imat_grid(mat)
    if not np.allclose(M.min(axis=1), M[:, cols.index(('S5', 'fast'))], atol=1e-9): _fail(f'V2 {mat} min!=(S5,fast)')
    if not np.allclose(M.max(axis=1), M[:, cols.index(('S4', 'slow'))], atol=1e-9): _fail(f'V2 {mat} max!=(S4,slow)')

batt = veh_env('per_vehicle_battery', 's_rec_tier', 'mid')
m3 = 0.0
for cls in CLASSES:
    yrs, lo, hi = batt[cls]
    ML, cols = Is_grid('LFP'); MN, _ = Is_grid('NMC')
    V = CAP[cls]*(SLF[cls]*ML + (1-SLF[cls])*MN)/1000
    V_t = CAP[cls]*(SLF[cls]*ML + (1-SLF[cls])*MN)/1000
    yi = [list(YEARS).index(y) for y in yrs]
    m3 = max(m3, np.abs(V_t[yi].min(axis=1)-lo).max(), np.abs(V_t[yi].max(axis=1)-hi).max())
if m3 > 0.01: _fail(f'V3 per-vehicle battery carbon vs cap*I_s max|d|={m3:.4f} t/veh')

_p = phys.copy()
_p['dens_direct'] = _p['capacity_kwh']/_p['battery_mass_kg']*1000
_p['dens_harmonic'] = 1/(_p['lfp_share']/_p['rho_LFP'] + (1-_p['lfp_share'])/_p['rho_NMC'])
if (dv := (_p['dens_direct']-_p['dens_harmonic']).abs().max()) > 0.02: _fail(f'V4 effective density max|d|={dv:.2e}')
print(f'[check passed] V1-V4 ok: V1/V2 corners=envelope; V3 per-vehicle battery carbon max|d|={m3:.4f}t/veh(FU={FU:.0f}km); V4 density max|d|={dv:.1e}')

C_LFP, C_NMC = '#B5495B', '#3E6B9B'
C_STEEL, C_AL, C_OTHER = '#4A4A4A', '#B08968', '#7BA7A0'
CLS_COL = {'A00': '#C9C9C9', 'A0': '#F0D29A', 'A': '#E8B877', 'B': '#E0995E', 'C': '#C9703F', 'D': '#9E4B2E'}

FIG_W, FIG_H = 150*MM, 148*MM
fig, axes = plt.subplots(3, 2, figsize=(FIG_W, FIG_H), dpi=300)
fig.subplots_adjust(left=0.105, right=0.975, top=0.985, bottom=0.075, wspace=0.30, hspace=0.16)
XT = list(range(2025, 2061, 5))

def nospine(ax):
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=FS['tick'], length=2)
    ax.grid(ls='--', lw=0.35, alpha=0.25); ax.set_axisbelow(True)
    ax.set_xlim(2025, 2060); ax.set_xticks(XT)

def plab(ax, lab):
    ax.text(-0.20, 1.03, lab, transform=ax.transAxes, fontsize=FS['panel'], fontweight='bold', va='bottom')

ax = axes[0, 0]
for chem, col in [('LFP', C_LFP), ('NMC', C_NMC)]:
    M, _ = Is_grid(chem); lo, hi = M.min(axis=1), M.max(axis=1)
    ax.fill_between(YEARS, lo, hi, color=col, alpha=0.14, lw=0)
    ax.plot(YEARS, lo, color=col, ls='--', lw=1.0); ax.plot(YEARS, hi, color=col, ls='--', lw=1.0)
    ax.axhline(CFL[chem], color=col, lw=0.6, ls=':', alpha=0.5)
    ax.text(2026, CFL[chem]+1.5, f'{chem} chemistry floor ({CFL[chem]:.0f})', fontsize=FS['annot'], color=col, ha='left', va='bottom')
ax.set_ylim(0, 110); nospine(ax); plab(ax, 'a')
ax.set_ylabel('Battery mfg. carbon intensity\n(kgCO$_2$ kWh$^{-1}$)', fontsize=FS['label'], labelpad=2)
hA = [Line2D([], [], color=C_LFP, lw=1.3, label='LFP'), Line2D([], [], color=C_NMC, lw=1.3, label='NMC'),
      Line2D([], [], color='#777', ls='--', lw=1.0, label='Slow–fast bounds')]
ax.legend(handles=hA, loc='upper right', fontsize=FS['legend'], frameon=False, handlelength=1.3,
          handletextpad=0.35, labelspacing=0.28, borderaxespad=0.3)

ax = axes[0, 1]
for cls in CLASSES:
    yrs, lo, hi = batt[cls]; col = CLS_COL[cls]
    ax.fill_between(yrs, lo, hi, color=col, alpha=0.13, lw=0)
    ax.plot(yrs, lo, color=col, ls='--', lw=0.9); ax.plot(yrs, hi, color=col, ls='--', lw=0.9)
ax.set_ylim(0, 10.5); nospine(ax); plab(ax, 'b')
ax.set_ylabel('Per-vehicle battery carbon\n(t CO$_2$ veh$^{-1}$)', fontsize=FS['label'], labelpad=2)

ax = axes[1, 0]
for mat, col, en in [('steel', C_STEEL, 'Steel'), ('aluminum', C_AL, 'Aluminium')]:
    M, _ = Imat_grid(mat); lo, hi = M.min(axis=1), M.max(axis=1)
    ax.fill_between(YEARS, lo, hi, color=col, alpha=0.14, lw=0)
    ax.plot(YEARS, lo, color=col, ls='--', lw=1.0); ax.plot(YEARS, hi, color=col, ls='--', lw=1.0)
oth = np.array([Imk.loc[('other', 'S1', 'mid', y)] for y in YEARS])
ax.plot(YEARS, oth, color=C_OTHER, ls='-', lw=1.1)
ax.set_ylim(0, 18); nospine(ax); plab(ax, 'c')
ax.set_ylabel('Body material carbon intensity\n(kgCO$_2$ kg$^{-1}$)', fontsize=FS['label'], labelpad=2)
hC = [Line2D([], [], color=C_STEEL, lw=1.3, label='Steel'), Line2D([], [], color=C_AL, lw=1.3, label='Aluminium'),
      Line2D([], [], color=C_OTHER, lw=1.3, label='Other')]
ax.legend(handles=hC, loc='upper right', fontsize=FS['legend'], frameon=False, handlelength=1.3,
          handletextpad=0.35, labelspacing=0.28, borderaxespad=0.3)

ax = axes[1, 1]
body = veh_env('per_vehicle_body', 'phi_tier', 'mid')
for cls in CLASSES:
    yrs, lo, hi = body[cls]; col = CLS_COL[cls]
    ax.fill_between(yrs, lo, hi, color=col, alpha=0.13, lw=0)
    ax.plot(yrs, lo, color=col, ls='--', lw=0.9); ax.plot(yrs, hi, color=col, ls='--', lw=0.9)
ax.set_ylim(0, 12); nospine(ax); plab(ax, 'd')
ax.set_ylabel('Per-vehicle body carbon\n(t CO$_2$ veh$^{-1}$)', fontsize=FS['label'], labelpad=2)

ax = axes[2, 0]
for cls in CLASSES:
    d = phys[(phys['segment'] == cls) & (phys['year'] <= YMAX)].sort_values('year')
    ax.plot(d['year'], d['capacity_kwh']/d['battery_mass_kg']*1000, color=CLS_COL[cls], lw=1.1)
ax.set_ylim(130, 260); nospine(ax); plab(ax, 'e')
ax.set_ylabel('Effective pack energy density\n(Wh kg$^{-1}$)', fontsize=FS['label'], labelpad=2)
hSeg = [Line2D([], [], color=CLS_COL[c], lw=1.3, label=c) for c in CLASSES]
ax.legend(handles=hSeg, loc='lower right', fontsize=FS['legend'], frameon=False, ncol=2,
          handlelength=1.1, handletextpad=0.35, labelspacing=0.25, columnspacing=0.9, borderaxespad=0.3)

ax = axes[2, 1]
for cls in CLASSES:
    d = phys[(phys['segment'] == cls) & (phys['year'] <= YMAX)].sort_values('year')
    ax.plot(d['year'], d['ECR_kWh100km'], color=CLS_COL[cls], lw=1.1)
ax.set_ylim(8, 19); nospine(ax); plab(ax, 'f')
ax.set_ylabel('Energy consumption rate\n(kWh per 100 km)', fontsize=FS['label'], labelpad=2)

for ax in axes[:2].flat:
    ax.set_xticklabels([])
for ax in axes[2]:
    ax.set_xticklabels(XT, rotation=45, ha='right', fontsize=FS['tick'])
    ax.set_xlabel('Year', fontsize=FS['label'], labelpad=1)

for sub in ('png', 'pdf', 'svg'):
    (OUT/sub).mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'png'/'mfg-carbon.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'pdf'/'mfg-carbon.pdf', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'svg'/'mfg-carbon.svg', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved mfg-carbon (png/pdf/svg) ->', OUT)
