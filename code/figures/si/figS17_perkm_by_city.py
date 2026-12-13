import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
FIG3 = ROOT/'data'/'processed'/'fig3'
FIG1 = ROOT/'data'/'processed'/'fig1'
OUT  = HERE.parent/'_out'
ENC  = 'utf-8-sig'
MM   = 1/25.4

plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75; plt.rcParams['xtick.major.width'] = 0.6; plt.rcParams['ytick.major.width'] = 0.6
FS = {'label': 6.5, 'legend': 6, 'annot': 5.0, 'tick': 5.5, 'title': 7.5}

YRP = list(range(2025, 2061))
DISP = {'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Guangzhou': 'Guangzhou', 'Shenzhen': 'Shenzhen',
        'Nanjing': 'Nanjing', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing'}
COMBO = ['EF_scenario', 's_rec_tier', 'phi_tier', 'SSP']
COLP = {'A': '#8C8C8C', 'B': '#3B6B9A', 'C': '#E0995E', 'x11': '#B4472F'}
KWP  = {'A': 'A_no_tech', 'B': 'B_', 'C': 'C_', 'x11': 'x11'}
SEMP = {'A': 'No technology', 'B': 'Technology, fixed vehicle choice',
        'C': '+ Quality rebound', 'x11': '+ Income growth'}
CENP = {'A': {'EF_scenario': 'S1'}, 'B': {'EF_scenario': 'S1', 's_rec_tier': 'mid', 'phi_tier': 'mid'},
        'C': {'EF_scenario': 'S1', 's_rec_tier': 'mid', 'phi_tier': 'mid'},
        'x11': {'EF_scenario': 'S1', 's_rec_tier': 'mid', 'phi_tier': 'mid', 'SSP': 'SSP2'}}
ORDER = ['A', 'B', 'C', 'x11']

gdp = pd.read_csv(FIG1/'city_per_capita_gdp.csv', encoding=ENC).sort_values('pcgdp_cny', ascending=False)
ORD = list(gdp['city'])
PK = pd.read_csv(FIG3/'perkm_by_scenario_year.csv', encoding=ENC); PK = PK[PK['region'].isin(ORD)]

def envp(reg, k):
    s = PK[(PK['region'] == reg) & (PK['scenario'].str.contains(KWP[k]))]
    m = s.groupby(COMBO + ['year'], as_index=False)['perkm'].mean()
    band = m.groupby('year')['perkm'].agg(lo='min', hi='max')
    cen = m.copy()
    for col, v in CENP[k].items(): cen = cen[cen[col] == v]
    mid = cen.groupby('year')['perkm'].mean().rename('mid')
    return band.join(mid).reindex(YRP)

EP = {reg: {k: envp(reg, k) for k in COLP} for reg in ORD}
YMAX = max(EP[reg][k]['hi'].max() for reg in ORD for k in COLP)*1.05
V60 = {reg: {k: (float(EP[reg][k].loc[2060, 'lo']), float(EP[reg][k].loc[2060, 'mid']),
                 float(EP[reg][k].loc[2060, 'hi'])) for k in COLP} for reg in ORD}

FIG_W, FIG_H = 183*MM, 88*MM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
NC, NR = 4, 2
L, R, T, Bm = 0.055, 0.992, 0.925, 0.115
GX, GY = 0.024, 0.085
CW = (R-L - (NC-1)*GX)/NC
CH = (T-Bm - (NR-1)*GY)/NR
XT = [2030, 2040, 2050, 2060]
show_x = {3, 4, 5, 6}

def cell(i):
    r, c = i//4, i % 4
    x0 = L + c*(CW+GX); y0 = T - CH - r*(CH+GY)
    return x0, y0

def fbar(ax, x, lmh, col, w=0.72):
    lo, mid, hi = lmh
    if hi > lo+1e-6:
        ax.add_patch(Rectangle((x-w/2, lo), w, hi-lo, facecolor=col, alpha=0.85, edgecolor='none'))
    ax.plot([x-w/2, x+w/2], [mid, mid], color='white', lw=0.6, solid_capstyle='butt', zorder=5)

for i, reg in enumerate(ORD):
    x0, y0 = cell(i)
    trajw = CW*0.73; barw = CW*0.12
    axt = fig.add_axes([x0, y0, trajw, CH])
    for k in ORDER:
        d = EP[reg][k]
        axt.fill_between(YRP, d['lo'], d['hi'], color=COLP[k], alpha=0.42 if k == 'A' else 0.18, lw=0)
        axt.plot(YRP, d['lo'], ls=(0, (4, 2)), color=COLP[k], lw=0.6)
        axt.plot(YRP, d['hi'], ls=(0, (4, 2)), color=COLP[k], lw=0.6)
    axt.set_xlim(2025, 2060); axt.set_ylim(0, YMAX); axt.set_xticks(XT)
    for sp in ['top', 'right']: axt.spines[sp].set_visible(False)
    axt.grid(axis='y', ls='--', lw=0.3, alpha=0.25); axt.set_axisbelow(True)
    axt.tick_params(labelsize=FS['tick'], length=2)
    axt.set_title(DISP[reg], fontsize=FS['title'], fontweight='bold', pad=2, loc='left')
    if i % 4 == 0:
        axt.set_ylabel('New-car per-km\n(gCO$_2$ km$^{-1}$)', fontsize=FS['label'], labelpad=2)
    else:
        axt.set_yticklabels([])
    if i in show_x:
        axt.set_xticklabels(XT, rotation=45, ha='right'); axt.set_xlabel('Year', fontsize=FS['label'], labelpad=2)
    else:
        axt.set_xticklabels([])

    axb = fig.add_axes([x0+trajw+CW*0.045, y0, barw, CH], sharey=axt)
    for j, k in enumerate(['x11', 'C', 'B', 'A']):
        fbar(axb, j, V60[reg][k], COLP[k])
    axb.set_xlim(-0.7, 3.7); axb.set_xticks([])
    for sp in ['top', 'right', 'left']: axb.spines[sp].set_visible(False)
    axb.tick_params(axis='x', length=0); axb.tick_params(axis='y', length=0)
    plt.setp(axb.get_yticklabels(), visible=False)
    axb.text(1.5, -YMAX*0.045, '2060', fontsize=FS['annot'], ha='center', va='top')

    mids = [V60[reg][k] for k in ('x11', 'C', 'B')]
    ylo = min(m[0] for m in mids); yhi = max(m[2] for m in mids); pad = max((yhi-ylo)*0.18, 1.0)
    axi = fig.add_axes([x0+trajw*0.40, y0+CH*0.60, trajw*0.56, CH*0.34])
    for j, k in enumerate(['x11', 'C', 'B']):
        fbar(axi, j*1.5, V60[reg][k], COLP[k], w=0.9)
    axi.set_xlim(-0.8, 3.8); axi.set_ylim(ylo-pad, yhi+pad); axi.set_xticks([])
    axi.tick_params(axis='y', labelsize=FS['annot'], length=1.5, pad=1)
    for s in axi.spines.values():
        s.set_visible(True); s.set_edgecolor('#555'); s.set_linewidth(0.5)

xl, yl = cell(7)
axl = fig.add_axes([xl, yl, CW, CH]); axl.axis('off')
hL = [Patch(fc=COLP[k], alpha=0.5 if k == 'A' else 0.28, ec=COLP[k], ls='--', lw=0.7, label=SEMP[k]) for k in ORDER]
axl.legend(handles=hL, loc='center left', bbox_to_anchor=(0.0, 0.6), frameon=False, fontsize=FS['legend'],
           handlelength=1.5, handleheight=1.3, handletextpad=0.5, labelspacing=0.6,
           title='Forward trajectory\n(shaded = scenario range;\nright bar = 2060, inset = zoom)',
           title_fontsize=FS['legend'], alignment='left')

for sub in ('png', 'pdf', 'svg'):
    (OUT/sub).mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'png'/'r3-perkm-city.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'pdf'/'r3-perkm-city.pdf', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'svg'/'r3-perkm-city.svg', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved r3-perkm-city (png/pdf/svg) ->', OUT)
