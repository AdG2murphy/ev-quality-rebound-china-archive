import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (PARM, ENC, MM, FS, SEGMENTS, SEG_COL, FLOW_COL, savefig3)

sys.stdout.reconfigure(encoding='utf-8')

g = pd.read_csv(PARM / "cohort_skeleton.csv", encoding=ENC)
g['vintage_s'] = g['vintage'].astype(str)
YEARS = list(range(2020, 2026))
ROWS = ['National', 'Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
DISP = {'National': 'China', 'Shanghai': 'Shanghai', 'Beijing': 'Beijing', 'Guangzhou': 'Guangzhou',
        'Chengdu': 'Chengdu', 'Shenzhen': 'Shenzhen', 'Chongqing': 'Chongqing', 'Nanjing': 'Nanjing'}
COLS = ['Fleet', 'Stock', 'Sales', 'Retirements']

def agg(reg):
    stock, new, retire = [], [], []
    seg_stock = {c: [] for c in SEGMENTS}
    seg_new = {c: [] for c in SEGMENTS}
    seg_ret = {c: [] for c in SEGMENTS}
    for t in YEARS:
        d = g[(g['region'] == reg) & (g['obs_year'] == t)]
        dn = d[d['vintage_s'] == str(t)]
        stock.append(d['stock_vehicles'].sum() / 1e4)
        new.append(dn['stock_vehicles'].sum() / 1e4)
        retire.append(d['retired_vehicles'].sum() / 1e4)
        for c in SEGMENTS:
            seg_stock[c].append(d[d['segment'] == c]['stock_vehicles'].sum())
            seg_new[c].append(dn[dn['segment'] == c]['stock_vehicles'].sum())
            seg_ret[c].append(d[d['segment'] == c]['retired_vehicles'].sum())
    stock, new, retire = np.array(stock), np.array(new), np.array(retire)
    hist = stock - new

    def to_pct(dic):
        M = np.array([dic[c] for c in SEGMENTS], dtype=float)
        tot = M.sum(0); tot[tot == 0] = np.nan
        return M / tot * 100
    return dict(stock=stock, new=new, hist=hist, retire=retire,
                pct_stock=to_pct(seg_stock), pct_new=to_pct(seg_new), pct_ret=to_pct(seg_ret))

DATA = {r: agg(r) for r in ROWS}

NAT_MAX = DATA['National']['stock'].max() * 1.17
CITY_MAX = max(DATA[r]['stock'].max() for r in ROWS if r != 'National') * 1.19

FIG_W, FIG_H = 183 * MM, 206 * MM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
L, R, TOP, BOT = 0.085, 0.988, 0.945, 0.088
gs = GridSpec(8, 4, figure=fig, left=L, right=R, top=TOP, bottom=BOT,
              wspace=0.18, hspace=0.22)
x = np.arange(len(YEARS))
FSS = {'tick': 5.5, 'name': 7.5, 'word': 7.5, 'leg': 7.5}

def style_cell(ax, bottom_row):
    ax.set_xlim(-0.6, len(YEARS) - 0.4)
    ax.set_xticks(x)
    if bottom_row:
        ax.set_xticklabels([str(y) for y in YEARS], fontsize=FSS['tick'], rotation=45,
                           ha='right', rotation_mode='anchor')
        ax.set_xlabel('Year', fontsize=6.5, labelpad=2)
    else:
        ax.set_xticklabels([])
    ax.tick_params(labelsize=FSS['tick'], length=1.8, pad=1)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.4, alpha=0.22, zorder=0)
    ax.set_axisbelow(True)

NEST = [('stock', 'total', 0.72), ('hist', 'hist', 0.54), ('new', 'new', 0.36), ('retire', 'retire', 0.20)]

for i, reg in enumerate(ROWS):
    dd = DATA[reg]
    bottom_row = (i == len(ROWS) - 1)

    ax = fig.add_subplot(gs[i, 0])
    for zi, (dkey, ckey, w) in enumerate(NEST):
        ax.bar(x, dd[dkey], w, color=FLOW_COL[ckey], edgecolor='white', lw=0.3, zorder=3 + zi)
    for xi, sv in zip(x, dd['stock']):
        ax.text(xi, sv, f'{sv:.0f}', ha='center', va='bottom', fontsize=4.8, color='black', zorder=10)
    ymax = NAT_MAX if reg == 'National' else CITY_MAX
    ax.set_ylim(0, ymax)
    yt = [0, round(ymax / 2 / 50) * 50, round(ymax / 50) * 50] if reg == 'National' \
        else [0, round(ymax / 2 / 10) * 10, round(ymax / 10) * 10]
    ax.set_yticks(yt)
    style_cell(ax, bottom_row)
    if reg == 'National':
        ax.set_ylabel('Vehicles (10$^4$)', fontsize=6.5, color='black', labelpad=2)

    for j, pctkey in enumerate([('pct_stock'), ('pct_new'), ('pct_ret')], start=1):
        ax = fig.add_subplot(gs[i, j])
        M = dd[pctkey]
        bottom = np.zeros(len(YEARS))
        for ci, c in enumerate(SEGMENTS):
            ax.bar(x, M[ci], 0.78, bottom=bottom, color=SEG_COL[c], edgecolor='white', lw=0.25, zorder=3)
            bottom += np.nan_to_num(M[ci])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        style_cell(ax, bottom_row)
        if j == 1:
            ax.set_yticklabels(['0', '50', '100'], fontsize=FSS['tick'])
            if reg == 'National':
                ax.set_ylabel('Share (%)', fontsize=6.5, color='black', labelpad=2)
        else:
            ax.set_yticklabels([])

for i, reg in enumerate(ROWS):
    axp = fig.axes[i * 4].get_position()
    yc = (axp.y0 + axp.y1) / 2
    tabx = L - 0.062
    fig.add_artist(Rectangle((tabx, axp.y0), 0.0035, axp.height, color='black',
                             transform=fig.transFigure, clip_on=False))
    fig.text(tabx - 0.011, yc, DISP[reg], rotation=90, va='center', ha='center',
             fontsize=FSS['name'], fontweight='bold')

for j, word in enumerate(COLS):
    axp = fig.axes[j].get_position()
    xc = (axp.x0 + axp.x1) / 2
    taby = TOP + 0.012
    fig.add_artist(Rectangle((axp.x0, taby), axp.width, 0.0022, color='black',
                             transform=fig.transFigure, clip_on=False))
    fig.text(xc, taby + 0.006, word, va='bottom', ha='center',
             fontsize=FSS['word'], fontweight='bold')

flow_h = [Patch(fc=FLOW_COL['total'], ec='#999999', lw=0.3, label='In-service stock'),
          Patch(fc=FLOW_COL['hist'], ec='white', label='Carried-over stock'),
          Patch(fc=FLOW_COL['new'], ec='white', label='New additions'),
          Patch(fc=FLOW_COL['retire'], ec='white', label='Retirements')]
seg_h = [Patch(fc=SEG_COL[c], ec='white', label=c) for c in SEGMENTS]
leg1 = fig.legend(handles=flow_h, loc='lower left', bbox_to_anchor=(L, 0.006), ncol=4,
                  frameon=False, fontsize=FSS['leg'], handlelength=1.0, handletextpad=0.4,
                  columnspacing=1.0, title='Fleet (col 1)', title_fontsize=FSS['leg'])
leg1._legend_box.align = 'left'
leg2 = fig.legend(handles=seg_h, loc='lower right', bbox_to_anchor=(R, 0.006), ncol=6,
                  frameon=False, fontsize=FSS['leg'], handlelength=1.0, handletextpad=0.4,
                  columnspacing=1.0, title='Segment (cols 2-4, % share)', title_fontsize=FSS['leg'])
leg2._legend_box.align = 'right'

savefig3(fig, 'obs-overview')
