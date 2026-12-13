import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (PARM, ENC, MM, FS, savefig3)

sys.stdout.reconfigure(encoding='utf-8')

g = pd.read_csv(PARM / "cohort_skeleton.csv", encoding=ENC)
g['vintage'] = g['vintage'].astype(str)
YEARS = list(range(2020, 2026))
VINT = ['vhist', '2020', '2021', '2022', '2023', '2024', '2025']
VINT_LAB = {'vhist': 'Pre-2020', **{str(y): str(y) for y in YEARS}}
VINT_COL = {'vhist': '#9E9E9E', '2020': '#CFE3EC', '2021': '#9CC6DC', '2022': '#6BA3C9',
            '2023': '#4A7FB0', '2024': '#345E92', '2025': '#1F3C66'}
ROWS = ['National', 'Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
DISP = {'National': 'China', 'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Shenzhen': 'Shenzhen',
        'Nanjing': 'Nanjing', 'Guangzhou': 'Guangzhou', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing'}

def share(reg, val):
    d = g[g['region'] == reg]
    p = d.pivot_table(index='obs_year', columns='vintage', values=val, aggfunc='sum').fillna(0)
    p = p.reindex(index=YEARS).reindex(columns=VINT).fillna(0)
    tot = p.sum(1).replace(0, np.nan)
    return (p.div(tot, axis=0) * 100).fillna(0)

FIG_W, FIG_H = 183 * MM, 168 * MM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
ML, MR, MT, MB = 0.062, 0.988, 0.935, 0.108
NR, NPAIR = 4, 2
PAIR_GAP, INNER_GAP, ROW_GAP = 0.052, 0.012, 0.050
colW = (MR - ML - PAIR_GAP) / NPAIR
panelW = (colW - INNER_GAP) / 2
rowH = (MT - MB - (NR - 1) * ROW_GAP) / NR
x = np.array(YEARS)

def draw_panel(ax, S, show_x, show_y):
    bottom = np.zeros(len(YEARS))
    for v in VINT:
        vals = S[v].values
        ax.bar(x, vals, 0.80, bottom=bottom, color=VINT_COL[v], edgecolor='white', lw=0.25, zorder=3)
        bottom += vals
    ax.set_xlim(YEARS[0] - 0.6, YEARS[-1] + 0.6); ax.set_ylim(0, 100)
    ax.set_xticks(YEARS)
    if show_x:
        ax.set_xticklabels([str(y) for y in YEARS], fontsize=5, rotation=45, ha='right', rotation_mode='anchor')
        ax.set_xlabel('Year', fontsize=6.5, labelpad=1.5)
    else:
        ax.set_xticklabels([])
    ax.set_yticks([0, 50, 100])
    if show_y:
        ax.set_yticklabels(['0', '50', '100'], fontsize=5)
        ax.set_ylabel('Vintage share (%)', fontsize=6, labelpad=1.5)
    else:
        ax.set_yticklabels([])
    ax.tick_params(length=1.8, pad=1)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

for i, reg in enumerate(ROWS):
    r, cpair = divmod(i, NPAIR)
    x0 = ML + cpair * (colW + PAIR_GAP)
    y0 = MT - rowH - r * (rowH + ROW_GAP)
    bottom_row = (r == NR - 1)
    axS = fig.add_axes([x0, y0, panelW, rowH])
    axR = fig.add_axes([x0 + panelW + INNER_GAP, y0, panelW, rowH])
    draw_panel(axS, share(reg, 'stock_vehicles'), bottom_row, True)
    draw_panel(axR, share(reg, 'retired_vehicles'), bottom_row, False)

    yb = y0 + rowH + 0.016
    x1 = x0 + colW
    fig.add_artist(Line2D([x0, x1], [yb, yb], color='#333333', lw=0.8, transform=fig.transFigure))
    for xe in (x0, x1):
        fig.add_artist(Line2D([xe, xe], [yb, yb - 0.006], color='#333333', lw=0.8, transform=fig.transFigure))
    fig.text((x0 + x1) / 2, yb + 0.004, DISP[reg], ha='center', va='bottom', fontsize=8, fontweight='bold')

handles = [Patch(fc=VINT_COL[v], ec='white', label=VINT_LAB[v]) for v in VINT]
fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.012), ncol=7,
           frameon=False, fontsize=7, handlelength=1.1, handletextpad=0.4, columnspacing=1.4,
           title='Vintage year', title_fontsize=7)

savefig3(fig, 'cohort-dim')
