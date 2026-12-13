import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
FIG3 = ROOT/'data'/'processed'/'fig3'
FIG1 = ROOT/'data'/'processed'/'fig1'
OUT  = HERE.parent/'_out'
ENC  = 'utf-8-sig'
MM   = 1/25.4
BASE = 'B3'

plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75; plt.rcParams['xtick.major.width'] = 0.6; plt.rcParams['ytick.major.width'] = 0.6
plt.rcParams['hatch.linewidth'] = 0.5
FS = {'label': 6.5, 'legend': 6, 'annot': 5.5, 'tick': 5.5, 'title': 7.5}

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
DISP = {'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Guangzhou': 'Guangzhou', 'Shenzhen': 'Shenzhen',
        'Nanjing': 'Nanjing', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing'}

C_PHYS = '#D9D9D9'
DEV_D = [('seats', 'Multifunction seating', '#D99AAE'), ('space', 'Body & cargo', '#E7A889'),
         ('awd', 'AWD (dual motor)', '#5B4A7A'), ('air_suspension', 'Air/active suspension', '#8577A8'),
         ('wheels', 'Large wheels', '#B0A7C9'), ('adas', 'ADAS (lidar)', '#5C6FB1'),
         ('screens', 'Infotainment screens', '#8FA2D6'), ('audio', 'Audio system', '#BAC6E9'),
         ('fridge', 'Refrigerator', '#7DAF93'), ('sunroof', 'Sunroof', '#A9CBB8'), ('misc', 'Others', '#BEBEBE')]
C_MIX, C_SBODY, C_SBAT, C_LFP = '#9D4A52', '#D9A296', '#A6BCCF', '#3E5C76'

CMP = pd.read_csv(FIG3/'per_vehicle_embodied_composition.csv', encoding=ENC)
DEC = pd.read_csv(FIG3/'four_factor_decomposition.csv', encoding=ENC)
CMP = CMP[CMP.baseline == BASE]; DEC = DEC[DEC.baseline == BASE]
gdp = pd.read_csv(FIG1/'city_per_capita_gdp.csv', encoding=ENC).sort_values('pcgdp_cny', ascending=False)
ORD = list(gdp['city'])

def cmp_reg(reg):
    return CMP[CMP.region == reg].set_index('year').reindex(YEARS)

def dec_reg(reg):
    return DEC[DEC.region == reg].set_index('year').reindex(YEARS)

COMP_TOP = max(cmp_reg(r)['vehicle_embodied_kg'].max() for r in ORD)*1.06
_s_top = max((dec_reg(r)['mix']+dec_reg(r)['body']).max() for r in ORD)
_s_bot = min((dec_reg(r)['battery']+dec_reg(r)['lfp']).min() for r in ORD)
_net_hi = max(dec_reg(r)['net'].max() for r in ORD)
_net_lo = min(dec_reg(r)['net'].min() for r in ORD)
S_YTOP = max(_s_top, _net_hi)*1.10
S_YBOT = min(_s_bot, _net_lo)*1.15
DEVLAB = 'Embodied carbon\n(kgCO$_2$ veh$^{-1}$)'
SCILAB = 'Embodied carbon,\nchange since 2020\n(kgCO$_2$ veh$^{-1}$)'

def nospine(ax):
    for s in ['top', 'right']: ax.spines[s].set_visible(False)

def draw_compose(ax, reg, show_x):
    d = cmp_reg(reg); x = np.arange(len(YEARS))
    phys = d['need_kg'].values; bv = d['behav_kg'].values
    ax.bar(x, phys, 0.64, color=C_PHYS, edgecolor='white', lw=0.25, hatch='////')
    ax.bar(x, bv, 0.64, bottom=phys, color=C_SBAT, edgecolor='white', lw=0.25, hatch='////')
    bot = phys + bv
    for cn, _, col in DEV_D:
        v = d['device_'+cn].values; ax.bar(x, v, 0.64, bottom=bot, color=col, edgecolor='white', lw=0.25); bot += v

    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in YEARS] if show_x else [], fontsize=FS['tick'], rotation=45, ha='right')
    ax.set_ylim(0, COMP_TOP); ax.tick_params(labelsize=FS['tick'], length=2)
    ax.set_ylabel(DEVLAB, fontsize=FS['label'], labelpad=1.5)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True); nospine(ax)

def draw_scissors(ax, reg, show_x):
    d = dec_reg(reg)
    mix = d['mix'].values; bod = d['body'].values; bat = d['battery'].values; lfp = d['lfp'].values; net = d['net'].values
    x = np.array(YEARS)
    ax.fill_between(x, 0, mix, color=C_MIX, zorder=2); ax.fill_between(x, mix, mix+bod, color=C_SBODY, zorder=2)
    ax.fill_between(x, 0, bat, color=C_SBAT, zorder=2); ax.fill_between(x, bat, bat+lfp, color=C_LFP, zorder=2)
    ax.plot(x, net, '-o', color='#111', ms=2.0, lw=1.0, zorder=5, clip_on=False)
    ax.axhline(0, color='#333', lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in YEARS] if show_x else [], fontsize=FS['tick'], rotation=45, ha='right')
    ax.set_xlim(2020, 2025); ax.set_ylim(S_YBOT, S_YTOP); ax.tick_params(labelsize=FS['tick'], length=2)
    ax.set_ylabel(SCILAB, fontsize=FS['label'], labelpad=1.5)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True); nospine(ax)

FIG_W, FIG_H = 183*MM, 185*MM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
gs = fig.add_gridspec(4, 4, left=0.075, right=0.988, top=0.955, bottom=0.065, wspace=0.52, hspace=0.42)
botrow = {0: 3, 1: 2}
pairs = []
for i, reg in enumerate(ORD):
    row = i//2; c0 = (i % 2)*2; show_x = (row == botrow[i % 2])
    axc = fig.add_subplot(gs[row, c0]); draw_compose(axc, reg, show_x)
    axs = fig.add_subplot(gs[row, c0+1]); draw_scissors(axs, reg, show_x)
    if show_x:
        axc.set_xlabel('Year', fontsize=FS['label'], labelpad=3); axs.set_xlabel('Year', fontsize=FS['label'], labelpad=3)
    pairs.append((reg, axc, axs))

fig.canvas.draw()
for reg, axc, axs in pairs:
    p0 = axc.get_position(); p1 = axs.get_position()
    xb0 = (p0.x0+p0.x1)/2; xb1 = (p1.x0+p1.x1)/2; yb = p0.y1+0.006; tk = 0.005
    for sx, sy in (([xb0, xb1], [yb, yb]), ([xb0, xb0], [yb, yb-tk]), ([xb1, xb1], [yb, yb-tk])):
        fig.add_artist(Line2D(sx, sy, color='#555', lw=0.7, transform=fig.transFigure, clip_on=False))
    fig.text((xb0+xb1)/2, yb+0.003, DISP[reg], ha='center', va='bottom', fontsize=FS['title'], fontweight='bold')

axleg = fig.add_subplot(gs[3, 2:4]); axleg.axis('off')
pos = axleg.get_position()
hC = [Patch(fc=C_PHYS, ec='white', lw=0, hatch='////', label='Physical need'),
      Patch(fc=C_SBAT, ec='white', lw=0, hatch='////', label='Behavioural redundancy')] + \
     [Patch(fc=col, label=en) for _, en, col in DEV_D]
legC = fig.legend(handles=hC, loc='upper left', bbox_to_anchor=(pos.x0, pos.y1), ncol=2, frameon=False,
                  fontsize=FS['legend'], handlelength=1.0, handletextpad=0.4, columnspacing=0.9, labelspacing=0.32,
                  title='Vehicle composition (left bar)', title_fontsize=FS['legend'], alignment='left')
fig.add_artist(legC)

fig.canvas.draw()
_inv = fig.transFigure.inverted()
_bb = legC.get_window_extent()
leg_bot = _inv.transform((_bb.x0, _bb.y0))[1]
sep_y = leg_bot - 0.014
fig.add_artist(Line2D([pos.x0, 0.985], [sep_y, sep_y], color='#BBB', lw=0.6, transform=fig.transFigure, clip_on=False))
hG = [Patch(fc=C_MIX, label='Segment upsizing'), Patch(fc=C_SBODY, label='Body & equip. mass'),
      Patch(fc=C_SBAT, label='Battery capacity'), Patch(fc=C_LFP, label='Cleaner chem. (LFP)'),
      Line2D([], [], color='#111', marker='o', ms=2.5, lw=1.0, label='Net change')]
fig.legend(handles=hG, loc='upper left', bbox_to_anchor=(pos.x0, sep_y-0.012), ncol=2, frameon=False,
           fontsize=FS['legend'], handlelength=1.1, handletextpad=0.4, columnspacing=0.9, labelspacing=0.32,
           title='Decomposition of change (right)', title_fontsize=FS['legend'], alignment='left')

for sub in ('png', 'pdf', 'svg'):
    (OUT/sub).mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'png'/'r3-newcar-city.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'pdf'/'r3-newcar-city.pdf', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'svg'/'r3-newcar-city.svg', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved r3-newcar-city (png/pdf/svg) ->', OUT)
