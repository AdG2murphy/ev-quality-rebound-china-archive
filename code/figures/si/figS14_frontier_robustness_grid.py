import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
OUT = HERE.parent / '_out'
ENC = 'utf-8-sig'
MM = 1/25.4

plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.7
plt.rcParams['xtick.major.width'] = 0.5; plt.rcParams['ytick.major.width'] = 0.5
FS = {'panel': 9, 'lab': 6.5, 'leg': 6.0, 'tick': 5.6, 'an': 5.6}

POL_NAME = {'A': 'weight_progressive_tax', 'F': 'fixed_amount_tax', 'B': 'capacity_standard', 'AB': 'combined'}
POL = [('Progressive tax', 'A', '#3C5488',
        [(3, 'Lax'), (4, None), (6, 'Moderate'), (8, None), (10, 'Strict')]),
       ('Fixed-amount tax', 'F', '#2E8B8B',
        [(10, 'Lax'), (20, None), (40, 'Moderate'), (60, None), (80, 'Strict')]),
       ('Right-sizing standard', 'B', '#E0995E',
        [(0.5, 'Lax'), (0.375, None), (0.25, 'Moderate'), (0.125, None), (0.0, 'Strict')]),
       ('Combined', 'AB', '#B4472F',
        [((0.5, 3), 'Lax'), ((0.375, 4), None), ((0.25, 6), 'Moderate'),
         ((0.125, 8), None), ((0.0, 10), 'Strict')])]
SHP = {'Lax': '^', 'Moderate': 's', 'Strict': 'D'}

def _label(code, key):
    if code == 'A': return f'τ={int(key)}'
    if code == 'F': return f'κ={int(key)}'
    if code == 'B': return f'm={key:g}'
    return f'm={key[0]:g}·τ={int(key[1])}'

def point(FRONT, code, key):
    r = FRONT[(FRONT['policy'] == POL_NAME[code]) & (FRONT['tier'] == _label(code, key))].iloc[0]
    return (r['adoption_loss_central'], r['adoption_loss_min'], r['adoption_loss_max'],
            r['dperkm_central'], r['dperkm_min'], r['dperkm_max'])

AL = [0.3, 0.6, 1.0]
WT = [1.5, 2.5, 3.5]
GRIDF = ROOT/'data'/'processed'/'si_grid'/'frontier_grid.csv'
FIG5F = ROOT/'data'/'processed'/'fig5'/'policy_cost_benefit_frontier.csv'
GRIDALL = pd.read_csv(GRIDF, encoding=ENC)
FIG5 = pd.read_csv(FIG5F, encoding=ENC)

def cell_df(al, wt):
    if al == 0.6 and wt == 2.5:
        return FIG5
    return GRIDALL[(GRIDALL['alpha'] == al) & (GRIDALL['wtp'] == wt)]

DATA = {(r, c): cell_df(AL[r], WT[c]) for r in range(3) for c in range(3)}
XMAX = max(DATA[k]['adoption_loss_max'].max() for k in DATA)*1.06
YMAX = max(DATA[k]['dperkm_max'].max() for k in DATA)*1.06

fig, axes = plt.subplots(3, 3, figsize=(185*MM, 178*MM), dpi=300, sharex=True, sharey=True)
L, R, TOP, BOT = 0.150, 0.985, 0.905, 0.085
fig.subplots_adjust(left=L, right=R, top=TOP, bottom=BOT, wspace=0.09, hspace=0.11)

def draw_cell(ax, FRONT):
    for pn, code, col, tiers in POL:
        xs, ys, exl, exh, eyl, eyh, nm = [], [], [], [], [], [], []
        for key, name in tiers:
            lm, lmn, lmx, dm, dmn, dmx = point(FRONT, code, key)
            xs.append(lm); ys.append(dm); nm.append(name)
            exl.append(lm-lmn); exh.append(lmx-lm); eyl.append(dm-dmn); eyh.append(dmx-dm)
        ax.plot(xs, ys, '-', color=col, lw=1.0, zorder=3)
        ax.errorbar(xs, ys, xerr=[exl, exh], yerr=[eyl, eyh], fmt='none', ecolor=col,
                    elinewidth=0.35, capsize=0.8, alpha=0.55, zorder=2)
        for x, y, name in zip(xs, ys, nm):
            if name:
                ax.scatter(x, y, marker=SHP[name], s=22, color=col, edgecolors='white', linewidths=0.4, zorder=5)
            else:
                ax.scatter(x, y, marker='o', s=6, color=col, edgecolors='white', linewidths=0.25, zorder=4)

YLAB = 'Carbon benefit vs fleet upsizing\n(cumulative $\\Delta$ per-km, gCO$_2$ km$^{-1}$)'
for r in range(3):
    for c in range(3):
        ax = axes[r, c]
        ax.grid(True, ls='--', lw=0.3, alpha=0.3); ax.set_axisbelow(True)
        draw_cell(ax, DATA[(r, c)])
        ax.tick_params(labelsize=FS['tick'], length=2)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        ax.set_xlim(0, XMAX); ax.set_ylim(0, YMAX)
        if c == 0: ax.set_ylabel(YLAB, fontsize=FS['lab'], labelpad=3)
        if r == 2: ax.set_xlabel('Cumulative EV sales loss (%)', fontsize=FS['lab'], labelpad=3)

for c in range(3):
    p = axes[0, c].get_position(); taby = TOP + 0.012
    fig.add_artist(Rectangle((p.x0, taby), p.width, 0.0022, color='black', transform=fig.transFigure, clip_on=False))
    fig.text((p.x0+p.x1)/2, taby+0.007, f'WTP = {WT[c]:g}', va='bottom', ha='center', fontsize=FS['lab'], fontweight='bold')
for r in range(3):
    p = axes[r, 0].get_position(); tabx = L - 0.082
    fig.add_artist(Rectangle((tabx, p.y0), 0.0035, p.height, color='black', transform=fig.transFigure, clip_on=False))
    fig.text(tabx-0.013, (p.y0+p.y1)/2, f'$\\alpha$ = {AL[r]}', rotation=90, va='center', ha='center', fontsize=FS['lab'], fontweight='bold')

_hp = [Line2D([], [], color=c, lw=1.3, label=n) for n, _, c, _ in POL]
_hs = [Line2D([], [], color='#555', marker=SHP[s], ls='none', ms=4.5, mec='white', mew=0.4, label={'Lax': 'Len.', 'Moderate': 'Mod.', 'Strict': 'Strict'}[s]) for s in ['Lax', 'Moderate', 'Strict']] \
    + [Line2D([], [], color='#555', marker='o', ls='none', ms=3, label='intermediate')]
axes[0, 0].legend(handles=_hp+_hs, loc='upper right', fontsize=FS['leg']-0.3, frameon=False,
                  handlelength=1.1, labelspacing=0.16, handletextpad=0.35, borderaxespad=0.3)

for sub in ('png', 'pdf', 'svg'):
    (OUT/sub).mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'png'/'sens-frontier-grid.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'pdf'/'sens-frontier-grid.pdf', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'svg'/'sens-frontier-grid.svg', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved sens-frontier-grid (png/pdf/svg) ->', OUT)
