import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "processed" / "fig3"
HIS = D
DATA = D
FIG = Path(__file__).resolve().parent / "_out"
ENC = "utf-8-sig"
MM = 1 / 25.4

plt.rcParams['font.sans-serif'] = ['Arial', 'Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
CJK = 'Microsoft YaHei'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75
plt.rcParams['xtick.major.width'] = 0.6
plt.rcParams['ytick.major.width'] = 0.6
plt.rcParams['hatch.linewidth'] = 0.5

FS = {'label': 7, 'legend': 6, 'annot': 5.5, 'tick': 5.5, 'title': 7, 'panel': 9}
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
MAIN_BASE = 'B3'
LAM = 0.5
WT2MT = 1 / 100.0
CN2EN = {'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Guangzhou': 'Guangzhou', 'Shenzhen': 'Shenzhen',
         'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing', 'Nanjing': 'Nanjing'}
C_PHYS, C_BAT, C_BODY, C_INS_REDU = '#D9D9D9', '#5B8CA8', '#E0995E', '#8C8C8C'
PHASES = [("mfg", "Mfg."), ("use", "Use"), ("eol", "EoL")]
DEV_D = [("seats", "Multifunction seating", '#D99AAE'), ("space", "Body & cargo", '#E7A889'),
         ("awd", "AWD (dual motor)", '#5B4A7A'), ("air_suspension", "Air/active suspension", '#8577A8'),
         ("wheels", "Large wheels", '#B0A7C9'), ("adas", "ADAS (lidar)", '#5C6FB1'),
         ("screens", "Infotainment screens", '#8FA2D6'), ("audio", "Audio system", '#BAC6E9'),
         ("fridge", "Refrigerator", '#7DAF93'), ("sunroof", "Sunroof", '#A9CBB8'), ("misc", "Others", '#BEBEBE')]
C_MIX, C_SBODY, C_SBAT, C_LFP = '#9D4A52', '#D9A296', '#A6BCCF', '#3E5C76'

A = pd.read_csv(HIS / "fleet_annual_carbon_by_city_year.csv", encoding=ENC)
A = A[(A.baseline == MAIN_BASE) & (np.abs(A["lambda"] - LAM) < 1e-9) & (A.year.isin(YEARS))]
_gf = pd.read_csv(DATA / "grid_emission_factor_by_year.csv", encoding=ENC)
_gf = _gf[_gf.scenario == "S1"].set_index(["region", "year"])["EF"]
_gdp = pd.read_csv(DATA / "city_per_capita_gdp.csv", encoding=ENC)
_gdp = _gdp.sort_values("pcgdp_cny", ascending=False)
ORD = [c for c in _gdp["city"] if c in set(A.region)]

GDPV = {c: float(_gdp[_gdp.city == c]["pcgdp_cny"].iloc[0]) for c in _gdp["city"] if c in set(A.region)}
_gc = LinearSegmentedColormap.from_list('gdp', ['#9FD182', '#6FBE6A', '#3FA55F', '#227E52', '#0F6248'])
_gn = Normalize(min(GDPV.values()), max(GDPV.values()))
GCOL = {cn: _gc(0.34 + 0.66 * _gn(GDPV[cn])) for cn in GDPV}
CMP = pd.read_csv(HIS / "per_vehicle_embodied_composition.csv", encoding=ENC)
CMP = CMP[(CMP.baseline == MAIN_BASE) & (CMP.region == "seven_city_mean")].set_index("year").reindex(YEARS)
DECF = pd.read_csv(HIS / "four_factor_decomposition.csv", encoding=ENC)
DECF = DECF[(DECF.baseline == MAIN_BASE) & (DECF.region == "seven_city_mean")].set_index("year").reindex(YEARS)

def nospine(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

def fmt_mt(v):
    if v < 0.005:
        return "$\\approx$0"
    if v < 0.1:
        return f"{v:.2f}"
    return f"{v:.1f}"

def comp3(reg):
    d = A[A.region == reg].set_index("year").reindex(YEARS)
    return (d["need_mean"].values * WT2MT, d["redundant_battery_mean"].values * WT2MT, d["redundant_body_mean"].values * WT2MT,
            d["need_lo"].values * WT2MT, d["need_hi"].values * WT2MT, d["vehicle_total_mean"].values * WT2MT)

def inset_vals(reg):
    d = A[A.region == reg].set_index("year").reindex(YEARS)
    tot = np.array([(d["battery_mfg_mean"] + d["body_mfg_mean"]).sum(), d["use_mean"].sum(), d["battery_eol_mean"].sum()]) * WT2MT
    need = np.array([d["need_mfg_mean"].sum(), d["need_use_mean"].sum(), d["need_eol_mean"].sum()]) * WT2MT
    nlo = np.array([d["need_mfg_lo"].sum(), d["need_use_lo"].sum(), d["need_eol_lo"].sum()]) * WT2MT
    nhi = np.array([d["need_mfg_hi"].sum(), d["need_use_hi"].sum(), d["need_eol_hi"].sum()]) * WT2MT
    return tot, tot - need, need, nlo, nhi

CITY_TOP = max(comp3(r)[5].max() for r in ORD) * 1.06
INS_TOP = max(inset_vals(r)[0].max() for r in ORD) * 1.30

def draw_a(ax, reg, show_x):
    phys, bat, body, p_lo, p_hi, tot = comp3(reg)
    x = np.arange(len(YEARS))
    ax.bar(x, phys, 0.62, color=C_PHYS, edgecolor='white', lw=0.3)
    ax.bar(x, bat, 0.62, bottom=phys, color=C_BAT, edgecolor='white', lw=0.3)
    ax.bar(x, body, 0.62, bottom=phys + bat, color=C_BODY, edgecolor='white', lw=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in YEARS] if show_x else [], fontsize=FS['tick'], rotation=45, ha='right')
    ax.tick_params(labelsize=FS['tick'], length=2)
    ax.set_title(CN2EN[reg], fontsize=FS['title'], fontweight='bold', pad=2)
    ax.set_ylim(0, CITY_TOP)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.grid(axis='y', ls='--', lw=0.4, alpha=0.25); ax.set_axisbelow(True); nospine(ax)
    e0, e1 = float(_gf.loc[(reg, 2020)]), float(_gf.loc[(reg, 2025)])
    ax.text(0.02, 0.995, f'EF {e0:.2f}$\\to${e1:.2f}', transform=ax.transAxes,
            fontsize=FS['annot'], ha='left', va='top')
    tv, rv, nv, nlo, nhi = inset_vals(reg); pv = tv - rv
    ia = ax.inset_axes([0.07, 0.55, 0.40, 0.37]); xi = np.arange(len(PHASES))
    ia.patch.set_facecolor('white'); ia.patch.set_alpha(0.55)
    ia.bar(xi, pv, 0.62, color=C_PHYS, edgecolor='white', lw=0.3)
    ia.bar(xi, rv, 0.62, bottom=pv, color=C_INS_REDU, edgecolor='white', lw=0.3)

    for i, v in enumerate(tv):
        ia.text(i, v + INS_TOP * 0.03, fmt_mt(v), ha='center', va='bottom', fontsize=FS['annot'] - 0.5, color='black')
    ia.set_xlim(-0.6, len(PHASES) - 0.4); ia.set_ylim(0, INS_TOP); ia.set_xticks(xi)
    ia.set_xticklabels([lb for _, lb in PHASES], fontsize=FS['annot'] - 0.5, rotation=0)
    ia.set_yticks([]); ia.tick_params(length=0, pad=1)
    for s in ia.spines.values():
        s.set_visible(False)
    ia.plot([-0.6, len(PHASES) - 0.4], [0, 0], color='#3A3A3A', lw=0.4, clip_on=False)

def legend_a(ax):
    ax.axis('off')
    labs = [('Physical need', C_PHYS), ('Redundant battery', C_BAT),
            ('Redundant body\n& equipment', C_BODY), ('Redundant, all\nsources (inset)', C_INS_REDU)]
    h = [Patch(fc=c, ec='white', label=lab) for lab, c in labs]
    ax.legend(handles=h, loc='center left', bbox_to_anchor=(-0.03, 0.5), frameon=False,
              fontsize=FS['legend'], handlelength=1.1, handleheight=1.2, handletextpad=0.5, labelspacing=0.55)

COMP_TOP = float(CMP["vehicle_embodied_kg"].max()) * 1.06
_s_top = float((DECF['mix'] + DECF['body']).max())
_s_bot = float((DECF['battery'] + DECF['lfp']).min())
_net = DECF['net'].values
S_YTOP = max(_s_top, np.nanmax(_net)) * 1.10
S_YBOT = min(_s_bot, np.nanmin(_net)) * 1.15

def draw_compose(ax):
    x = np.arange(len(YEARS))
    phys = CMP["need_kg"].values; bv = CMP["behav_kg"].values
    ax.bar(x, phys, 0.64, color=C_PHYS, edgecolor='white', lw=0.25, hatch='////')
    ax.bar(x, bv, 0.64, bottom=phys, color=C_SBAT, edgecolor='white', lw=0.25, hatch='////')
    bot = phys + bv
    for cn, _, col in DEV_D:
        v = CMP["device_" + cn].values
        ax.bar(x, v, 0.64, bottom=bot, color=col, edgecolor='white', lw=0.25); bot += v

    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in YEARS], fontsize=FS['tick'], rotation=45, ha='right')
    ax.set_ylim(0, COMP_TOP); ax.tick_params(labelsize=FS['tick'], length=2)
    ax.set_ylabel("Embodied carbon\n(kgCO$_2$ veh$^{-1}$)", fontsize=FS['label'], labelpad=2)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True); nospine(ax)

def draw_scissors(ax):
    mix = DECF['mix'].values; bod = DECF['body'].values
    bat = DECF['battery'].values; lfp = DECF['lfp'].values; net = DECF['net'].values
    x = np.array(YEARS)
    ax.fill_between(x, 0, mix, color=C_MIX, zorder=2); ax.fill_between(x, mix, mix + bod, color=C_SBODY, zorder=2)
    ax.fill_between(x, 0, bat, color=C_SBAT, zorder=2); ax.fill_between(x, bat, bat + lfp, color=C_LFP, zorder=2)
    ax.plot(x, net, '-o', color='#111', ms=2.2, lw=1.1, zorder=5, clip_on=False)
    ax.axhline(0, color='#333', lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in YEARS], fontsize=FS['tick'], rotation=45, ha='right')
    ax.set_xlim(2020, 2025); ax.set_ylim(S_YBOT, S_YTOP); ax.tick_params(labelsize=FS['tick'], length=2)
    ax.set_ylabel("Embodied carbon,\nchange since 2020\n(kgCO$_2$ veh$^{-1}$)", fontsize=FS['label'], labelpad=2)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True); nospine(ax)

def legend_bc(sf, x0, y_comp, y_grow):

    hC = [Patch(fc=C_PHYS, ec='white', lw=0, hatch='////', label='Physical need'),
          Patch(fc=C_SBAT, ec='white', lw=0, hatch='////', label='Behavioural redundancy')] + \
         [Patch(fc=col, label=en) for _, en, col in DEV_D]
    legC = sf.legend(handles=hC, loc='upper left', bbox_to_anchor=(x0, y_comp), ncol=2, frameon=False,
                     fontsize=FS['legend'], handlelength=1.0, handletextpad=0.4, columnspacing=0.9, labelspacing=0.34,
                     title='Vehicle composition (left bar)', title_fontsize=FS['legend'], alignment='left')
    sf.add_artist(legC)
    sf.add_artist(Line2D([x0, 0.99], [y_grow - 0.01, y_grow - 0.01], color='#BBB', lw=0.6,
                         transform=sf.transSubfigure, clip_on=False))
    hG = [Patch(fc=C_MIX, label='Segment upsizing'), Patch(fc=C_SBODY, label='Body & equip. mass'),
          Patch(fc=C_SBAT, label='Battery capacity'), Patch(fc=C_LFP, label='Cleaner chem. (LFP)'),
          Line2D([], [], color='#111', marker='o', ms=2.5, lw=1.0, label='Net change')]
    sf.legend(handles=hG, loc='upper left', bbox_to_anchor=(x0, y_grow), ncol=2, frameon=False,
              fontsize=FS['legend'], handlelength=1.1, handletextpad=0.4, columnspacing=0.9, labelspacing=0.34,
              title='Decomposition of change (right)', title_fontsize=FS['legend'], alignment='left')

FWD = D
CITIES7 = ['Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
YRP = list(range(2025, 2061))
PK = pd.read_csv(FWD / "perkm_by_scenario_year.csv", encoding=ENC); PK = PK[PK.region.isin(CITIES7)]
COMBO = ['EF_scenario', 's_rec_tier', 'phi_tier', 'SSP']
COLP = {'A': '#8C8C8C', 'B': '#3B6B9A', 'C': '#E0995E', 'x11': '#B4472F'}
NAMEP = {'A': 'A · no tech', 'B': 'B · tech, fixed choice', 'C': 'C · tech + rebound', 'x11': 'x11 · + income'}
KWP = {'A': 'A_no_tech', 'B': 'B_', 'C': 'C_', 'x11': 'x11'}
CENP = {'A': {'EF_scenario': 'S1'}, 'B': {'EF_scenario': 'S1', 's_rec_tier': 'mid', 'phi_tier': 'mid'},
        'C': {'EF_scenario': 'S1', 's_rec_tier': 'mid', 'phi_tier': 'mid'}, 'x11': {'EF_scenario': 'S1', 's_rec_tier': 'mid', 'phi_tier': 'mid', 'SSP': 'SSP2'}}
DIM = dict(arrowstyle='|-|,widthA=2.2,widthB=2.2', color='#222', lw=0.8, shrinkA=0, shrinkB=0)

def envp(k):
    s = PK[PK['scenario'].str.contains(KWP[k])]
    m = s.groupby(COMBO + ['year'], as_index=False)['perkm'].mean()
    band = m.groupby('year')['perkm'].agg(lo='min', hi='max').reset_index()
    cen = m.copy()
    for col, v in CENP[k].items():
        cen = cen[cen[col] == v]
    cen = cen.groupby('year')['perkm'].mean().reset_index(name='mid')
    return band.merge(cen, on='year').set_index('year').reindex(YRP)

EP = {k: envp(k) for k in COLP}
VP = {k: (float(EP[k].loc[2060, 'lo']), float(EP[k].loc[2060, 'mid']), float(EP[k].loc[2060, 'hi'])) for k in COLP}

WCOL = {'A': COLP['A'], 'G': COLP['B'], 'I': COLP['C'], 'inc': COLP['x11'], 'x11': '#6F2B1E'}

_cMt = pd.read_csv(FWD / 'cumulative_Mt_by_city.csv', encoding=ENC)
_cMt = _cMt[_cMt['stage'] == 'total'].set_index('region')
_xMt = pd.read_csv(FWD / 'cumulative_Mt_by_city_income.csv', encoding=ENC).set_index('region')
VWF = {reg: {'A': float(_cMt.loc[reg, 'E_A_Mt']), 'B': float(_cMt.loc[reg, 'E_B_Mt']),
             'C': float(_cMt.loc[reg, 'E_C_Mt']), 'x11': float(_xMt.loc[reg, 'E_x11_total'])} for reg in ORD}

def fbarp(ax, x, k, w=0.46, wl=0.7):
    lo, mid, hi = VP[k]
    if hi > lo + 1e-6:
        ax.add_patch(Rectangle((x - w / 2, lo), w, hi - lo, facecolor=COLP[k], alpha=0.85, edgecolor='none', zorder=3))
    ax.plot([x - w / 2, x + w / 2], [mid, mid], color='white', lw=wl, zorder=5, solid_capstyle='butt')

SEMP = {'A': 'No technology', 'B': 'Technology, fixed vehicle choice', 'C': '+ Quality rebound', 'x11': '+ Income growth'}

def draw_p1(sf, fig):
    vA, vB, vC, vX = VP['A'][1], VP['B'][1], VP['C'][1], VP['x11'][1]
    ax = sf.add_axes([0.085, 0.16, 0.235, 0.71])
    for k in COLP:
        d = EP[k]
        ax.fill_between(YRP, d['lo'], d['hi'], color=COLP[k], alpha=0.42 if k == 'A' else 0.18, lw=0)
        ax.plot(YRP, d['lo'], ls=(0, (4, 2)), color=COLP[k], lw=0.6); ax.plot(YRP, d['hi'], ls=(0, (4, 2)), color=COLP[k], lw=0.6)
    ax.set_xlim(2025, 2060); ax.set_ylim(0, 145); ax.set_xticks([2030, 2040, 2050, 2060])
    ax.set_ylabel("New-car per-km life-cycle carbon\n(gCO$_2$ km$^{-1}$)", fontsize=FS['label'], labelpad=2); ax.tick_params(labelsize=FS['tick'])
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True)
    ax.text(0.055, 0.075, '7-city mean', transform=ax.transAxes, fontsize=FS['annot'], va='bottom', ha='left', color='black')
    leg = [Patch(fc=COLP[k], alpha=0.5 if k == 'A' else 0.28, ec=COLP[k], ls='--', lw=0.6, label=SEMP[k]) for k in COLP]
    sf.legend(handles=leg, loc='upper left', bbox_to_anchor=(0.085, 1.0), ncol=2, frameon=False, fontsize=FS['legend'],
              handlelength=1.2, columnspacing=1.0, labelspacing=0.3, handletextpad=0.4)

    axb = sf.add_axes([0.345, 0.16, 0.06, 0.71], sharey=ax)
    for i, k in enumerate(['x11', 'C', 'B', 'A']):
        fbarp(axb, i, k, w=0.72, wl=0.6)
    axb.set_xlim(-0.7, 5.5); axb.set_xticks([])
    axb.text(1.3, vA + 9, '2060', fontsize=FS['annot'], ha='center', va='bottom')
    for sp in ['top', 'right', 'left']:
        axb.spines[sp].set_visible(False)
    axb.tick_params(axis='x', length=0); plt.setp(axb.get_yticklabels(), visible=False)
    GX = 3.9
    axb.plot([3.23, GX], [vA, vA], color='black', lw=0.7); axb.plot([2.23, GX], [vB, vB], color='black', lw=0.7); axb.plot([GX, GX], [vB, vA], color='black', lw=0.7)
    axb.text(GX + 0.2, (vA + vB) / 2, 'Technology\ndividend', fontsize=FS['annot'] - 0.5, va='center', ha='left', linespacing=1.1)
    axb.add_patch(Rectangle((-0.5, 23.5), 2.9, 11, fill=False, edgecolor='black', lw=0.6, ls=(0, (3, 2)), zorder=6))

    axi = sf.add_axes([0.19, 0.63, 0.135, 0.20])
    BX = {'x11': 0.0, 'C': 1.5, 'B': 3.0}
    for k in ['x11', 'C', 'B']:
        fbarp(axi, BX[k], k, w=0.55)
    axi.set_xlim(-0.7, 10.3); axi.set_ylim(27, 31.8); axi.set_xticks([])
    for s in axi.spines.values():
        s.set_visible(True); s.set_edgecolor('black'); s.set_linewidth(0.6)
    axi.tick_params(axis='y', labelsize=FS['tick'], length=1.5)
    DX = 4.0
    for xc, cy in [(BX['x11'], vX), (BX['C'], vC), (BX['B'], vB)]:
        axi.plot([xc + 0.28, DX], [cy, cy], color='black', lw=0.5)
    axi.plot([DX, DX], [vB, vX], color='black', lw=0.7)
    for cy in [vB, vC, vX]:
        axi.plot([DX - 0.14, DX + 0.14], [cy, cy], color='black', lw=0.7)
    axi.text(DX + 0.45, (vC + vX) / 2, 'Income-driven\nquality upgrade', fontsize=FS['annot'] - 0.5, va='center', ha='left', linespacing=1.0)
    axi.text(DX + 0.45, (vB + vC) / 2, 'Quality\nrebound', fontsize=FS['annot'] - 0.5, va='center', ha='left', linespacing=1.0)

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    p_box = inv.transform(axb.transData.transform((-0.5, 34.5)))
    p_ins = inv.transform(axi.transAxes.transform((0.75, 0.0)))
    fig.add_artist(FancyArrowPatch(posA=p_box, posB=p_ins, arrowstyle='-|>', mutation_scale=6, color='black', lw=0.6, shrinkA=2, shrinkB=2, connectionstyle='arc3,rad=-0.45'))
    sf.text(0.012, 0.995, 'c', fontsize=FS['panel'], fontweight='bold', va='top')

GIR = pd.read_csv(FWD / "rebound_GIR_by_year.csv", encoding=ENC); GIR = GIR[GIR.region.isin(CITIES7)]
CITY_COL = {'Beijing': '#B4472F', 'Shanghai': '#D98E48', 'Shenzhen': '#C9B037', 'Nanjing': '#5B9951',
            'Guangzhou': '#3C8DAD', 'Chengdu': '#4F6DAE', 'Chongqing': '#8A5CA8'}
STAGES_P2 = [('R_total', 'Total'), ('R_mfg', 'Manufacturing'), ('R_use', 'Use'), ('R_eol', 'End-of-life')]

def pie_shares():

    m = pd.read_csv(FWD / 'cumulative_Mt_sevencity.csv', encoding=ENC)
    m = m[m['carbon_scenario'].str.contains('central')].set_index('stage')
    return np.array([m.loc['manufacturing', 'dE_R_Mt'], m.loc['use', 'dE_R_Mt'], m.loc['eol', 'dE_R_Mt']])

STK = [('Manufacturing', '#5B4E8E'), ('Use', '#9A8CC2'), ('End-of-life', '#CFC8E4')]

def draw_stackbar(ax, sh):
    frac = sh / sh.sum() * 100
    w, xr = 0.6, 0.72
    bot = 0.0
    ax.plot([xr, xr], [0, 100], color='black', lw=0.9, zorder=6)
    ax.plot([-0.05, xr + 0.12], [0, 0], color='black', lw=0.7, zorder=6)
    LY = {'Manufacturing': None, 'Use': 94.5, 'End-of-life': 101.5}
    for (lab, col), f in zip(STK, frac):
        ax.add_patch(Rectangle((0, bot), w, f, facecolor=col, edgecolor='white', lw=0.3, zorder=3))
        ax.plot([-0.05, xr + 0.12], [bot + f, bot + f], color='black', lw=0.7, zorder=6)
        if f > 12:
            ax.text(xr + 0.22, bot + f / 2, f'{lab} {f:.1f}%', ha='left', va='center', fontsize=FS['annot'] - 0.5, zorder=7)
        else:
            ly = LY[lab]
            ax.plot([xr + 0.12, xr + 0.2], [bot + f / 2, ly], color='black', lw=0.4, zorder=6)
            ax.text(xr + 0.22, ly, f'{lab} {f:.1f}%', ha='left', va='center', fontsize=FS['annot'] - 0.5, zorder=7)
        bot += f
    ax.set_xlim(-0.1, 3.4); ax.set_ylim(-4, 118); ax.axis('off')
    ax.text(w / 2, 108, 'Rebound by stage', ha='center', va='bottom', fontsize=FS['legend'])

def draw_p2(sf):
    pos = {0: [0.50, 0.565, 0.15, 0.305], 1: [0.69, 0.565, 0.15, 0.305], 2: [0.50, 0.16, 0.15, 0.345], 3: [0.69, 0.16, 0.15, 0.345]}
    ax0 = None
    for i, (col, title) in enumerate(STAGES_P2):
        ax = sf.add_axes(pos[i]); ax0 = ax if i == 0 else ax0
        hi = 0
        for reg in ORD:
            s = GIR[GIR.region == reg]
            cen = s[(s.EF_scenario == 'S1') & (s['s_rec_tier'] == 'mid') & (s['phi_tier'] == 'mid')].set_index('year')[col].reindex(YRP) * 100
            band = s.groupby('year')[col].agg(lo='min', hi='max').reindex(YRP) * 100
            ax.fill_between(YRP, band['lo'], band['hi'], color=GCOL[reg], alpha=0.10, lw=0)
            ax.plot(YRP, cen, color=GCOL[reg], lw=1.05, label=CN2EN[reg]); hi = max(hi, np.nanmax(band['hi']))
        ax.set_xlim(2025, 2060); ax.set_ylim(0, hi * 1.10)
        ax.text(0.04, 0.96, title, transform=ax.transAxes, fontsize=FS['annot'], va='top', ha='left')
        ax.tick_params(labelsize=FS['tick'], length=2)
        if i in (0, 1):
            ax.set_xticklabels([])
        if i in (0, 2):
            ax.set_ylabel('Quality rebound\nrate (%)', fontsize=FS['label'], labelpad=2)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True)
    draw_stackbar(sf.add_axes([0.865, 0.22, 0.095, 0.60]), pie_shares())
    h, l = ax0.get_legend_handles_labels()
    sf.legend(h, l, loc='upper center', bbox_to_anchor=(0.675, 1.0), ncol=4, frameon=False, fontsize=FS['legend'],
              handlelength=0.9, columnspacing=0.8, handletextpad=0.3, labelspacing=0.25)
    sf.text(0.46, 0.995, 'd', fontsize=FS['panel'], fontweight='bold', va='top')

WW = 0.62; WYB = 0; WYT = max(v['A'] for v in VWF.values()) * 1.14; OFF = WYT * 0.012

def draw_wf(ax, reg, show_y):
    v = VWF[reg]; A, B, C, X = v['A'], v['B'], v['C'], v['x11']
    G = A - B; I = C - B; inc = X - C
    ax.add_patch(Rectangle((0 - WW / 2, WYB), WW, A - WYB, fc=WCOL['A'], ec='white', lw=0.3, zorder=3))
    ax.add_patch(Rectangle((1 - WW / 2, B), WW, G, fc=WCOL['G'], ec='white', lw=0.3, zorder=3))
    ax.add_patch(Rectangle((2 - WW / 2, B), WW, I, fc=WCOL['I'], ec='white', lw=0.3, zorder=3))
    ax.add_patch(Rectangle((3 - WW / 2, C), WW, inc, fc=WCOL['inc'], ec='white', lw=0.3, zorder=3))
    ax.add_patch(Rectangle((4 - WW / 2, WYB), WW, X - WYB, fc=WCOL['x11'], ec='white', lw=0.3, zorder=3))
    conn = dict(color='#888', lw=0.5, ls=(0, (3, 2)), zorder=2)
    ax.plot([0 + WW / 2, 1 - WW / 2], [A, A], **conn); ax.plot([1 + WW / 2, 2 - WW / 2], [B, B], **conn)
    ax.plot([2 + WW / 2, 3 - WW / 2], [C, C], **conn); ax.plot([3 + WW / 2, 4 - WW / 2], [X, X], **conn)
    ax.text(0, A + OFF, f'{A:.0f}', ha='center', va='bottom', fontsize=FS['annot'] - 0.5, color='#333')
    ax.text(4, X + OFF, f'{X:.0f}', ha='center', va='bottom', fontsize=FS['annot'] - 0.5, color=WCOL['inc'])
    ax.text(1, B - OFF, f'−{G:.0f}', ha='center', va='top', fontsize=FS['annot'] - 0.5, color=WCOL['G'], zorder=5)
    ax.text(2, C + OFF, f'+{I:.1f}', ha='center', va='bottom', fontsize=FS['annot'] - 1, color=WCOL['I'])
    ax.text(3, X + OFF, f'+{inc:.1f}', ha='center', va='bottom', fontsize=FS['annot'] - 1, color=WCOL['inc'])
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(WYB, WYT); ax.set_xticks([])
    ax.set_title(CN2EN[reg], fontsize=FS['title'], fontweight='bold', pad=1.5)
    ax.tick_params(labelsize=FS['tick'], length=2)
    if not show_y:
        ax.set_yticklabels([])
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.22); ax.set_axisbelow(True)

def draw_e(sf):
    gse = sf.add_gridspec(1, 7, left=0.085, right=0.99, top=0.84, bottom=0.12, wspace=0.18)
    for i, reg in enumerate(ORD):
        draw_wf(sf.add_subplot(gse[0, i]), reg, show_y=(i == 0))
    sf.supylabel('2025–2060 cumulative\n(Mt CO$_2$)', fontsize=FS['label'], x=0.016, ma='center')
    hE = [Patch(fc=WCOL['A'], label='No technology'), Patch(fc=WCOL['G'], label='− Technology dividend'),
          Patch(fc=WCOL['I'], label='+ Quality rebound'), Patch(fc=WCOL['inc'], label='+ Income growth'),
          Patch(fc=WCOL['x11'], label='= Net (with upsizing)')]
    sf.legend(handles=hE, loc='upper center', bbox_to_anchor=(0.54, 1.05), ncol=5, frameon=False,
              fontsize=FS['legend'], handlelength=1.1, columnspacing=1.0, handletextpad=0.4)
    sf.text(0.012, 1.0, 'e', fontsize=FS['panel'], fontweight='bold', va='top')

FIG_W = 183
H_A, H_B, H_C, H_D = 64, 44, 58, 44
FIG_H = H_A + H_B + H_C + H_D

def build():
    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM), dpi=300)
    sfA, sfB, sfC, sfD = fig.subfigures(4, 1, height_ratios=[H_A, H_B, H_C, H_D], hspace=0.0)

    gsA = sfA.add_gridspec(2, 4, left=0.085, right=0.99, top=0.91, bottom=0.145, wspace=0.30, hspace=0.34)
    for idx, reg in enumerate(ORD):
        ax = sfA.add_subplot(gsA[idx // 4, idx % 4])
        draw_a(ax, reg, show_x=(idx // 4 == 1 or idx >= 3))
    legend_a(sfA.add_subplot(gsA[1, 3]))
    sfA.supylabel('Annual fleet carbon (Mt CO$_2$)', fontsize=FS['label'], x=0.02)
    sfA.text(0.012, 0.97, 'a', fontsize=FS['panel'], fontweight='bold', va='top')

    axb = sfB.add_axes([0.085, 0.275, 0.235, 0.655]); draw_compose(axb)
    axc = sfB.add_axes([0.435, 0.275, 0.235, 0.655]); draw_scissors(axc)
    legend_bc(sfB, x0=0.70, y_comp=0.95, y_grow=0.42)
    sfB.text(0.012, 0.98, 'b', fontsize=FS['panel'], fontweight='bold', va='top')

    fig.canvas.draw()
    p0 = axb.get_position(); p1 = axc.get_position()
    xb0 = (p0.x0 + p0.x1) / 2; xb1 = (p1.x0 + p1.x1) / 2; yb = max(p0.y1, p1.y1) + 0.02
    for seg in (([xb0, xb1], [yb, yb]), ([xb0, xb0], [yb, yb - 0.012]), ([xb1, xb1], [yb, yb - 0.012])):
        sfB.add_artist(Line2D(seg[0], seg[1], color='#555', lw=0.7, transform=sfB.transSubfigure, clip_on=False))
    sfB.text((xb0 + xb1) / 2, yb + 0.006, '7-city mean', ha='center', va='bottom',
             fontsize=FS['title'], fontweight='bold', transform=sfB.transSubfigure)

    draw_p1(sfC, fig)
    draw_p2(sfC)

    draw_e(sfD)
    return fig

if __name__ == "__main__":
    fig = build()
    for sub in ('png', 'pdf', 'svg', 'temp'):
        (FIG / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "temp" / "combine_03_draft.png", dpi=200)
    fig.savefig(FIG / "png" / "combine_03.png", dpi=300)
    fig.savefig(FIG / "pdf" / "combine_03.pdf")
    fig.savefig(FIG / "svg" / "combine_03.svg")
    print(f"saved fig3 (png/pdf/svg). basis={MAIN_BASE} lambda={LAM}; city_order={[CN2EN[r] for r in ORD]}")
