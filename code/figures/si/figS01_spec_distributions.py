import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (RAW, PARM, ENC, MM, FS, YEARS, YEAR_COL, SEGMENTS, clean, savefig3)

sys.stdout.reconfigure(encoding='utf-8')

CAP, MASS = 'cap', 'mass'
SUM = pd.read_csv(PARM / "spec_dist_summary.csv", encoding=ENC).set_index(['segment', 'year'])

_sk = pd.read_csv(PARM / "cohort_skeleton_full.csv", encoding=ENC)
_sk['vintage'] = _sk['vintage'].astype(str)
ALLOWED = {c: {int(y) for y in _sk[(_sk['segment'] == c) & (_sk['stock_vehicles'] > 0)]['vintage'].unique()
               if y.isdigit()} for c in SEGMENTS}

def dist_vals(col, cls, y):
    key = (cls, y)
    if key not in SUM.index:
        return None
    r = SUM.loc[key]
    n = int(r[f'{col}_n'])
    if n == 0:
        return None
    return dict(mean=float(r[f'{col}_mean']), min=float(r[f'{col}_min']),
                median=float(r[f'{col}_median']), max=float(r[f'{col}_max']), n=n)

def lfp_share(cls, y):
    key = (cls, y)
    if key not in SUM.index:
        return np.nan, 0
    r = SUM.loc[key]
    n = int(r['lfp_n'])
    if n == 0:
        return np.nan, 0
    return float(r['lfp_share_pct']), n

BW = 0.122
SEP_COL, HEAD_COL = '#D9D9DE', '#B5B5BD'

def grid_panel(ax, kind, col=None, *, ymax, head_y, cap, yticks, ylabel, n_y,
               show_range_key=False, key_pos=None):
    def whisker(x, lo, med, hi):
        ax.plot([x, x], [lo, min(hi, cap)], color='#585858', lw=0.7, zorder=6)
        ax.plot([x - 0.026, x + 0.026], [lo, lo], color='#585858', lw=0.7, zorder=6)
        if hi <= cap:
            ax.plot([x - 0.026, x + 0.026], [hi, hi], color='#585858', lw=0.7, zorder=6)
        else:
            ax.annotate('', xy=(x, min(cap + ymax * 0.02, head_y - ymax * 0.006)),
                        xytext=(x, cap - ymax * 0.006),
                        arrowprops=dict(arrowstyle='-|>', color='#585858', lw=0.7))
            ax.text(x - 0.05, cap + ymax * 0.004, f'{hi:.0f}', fontsize=4.6,
                    color='black', va='center', ha='right')
        ax.plot([x - 0.05, x + 0.05], [med, med], color='black', lw=1.2, zorder=7)

    for i, cls in enumerate(SEGMENTS):
        yrs = [y for y in YEARS if y in ALLOWED[cls]]
        if kind == 'dist':
            data = {y: dist_vals(col, cls, y) for y in yrs}
            valid = [y for y in yrs if data[y] is not None]
            heights = [data[y]['mean'] for y in valid]
            ns = [data[y]['n'] for y in valid]
        else:
            data = {y: lfp_share(cls, y) for y in yrs}
            valid = [y for y in yrs if data[y][1] > 0]
            heights = [data[y][0] for y in valid]
            ns = [data[y][1] for y in valid]
        k = len(valid)
        if k == 0:
            continue
        xs = i + (np.arange(k) - (k - 1) / 2) * (BW * 1.05)
        for y, x, h, nn in zip(valid, xs, heights, ns):
            ax.bar(x, h, BW, color=YEAR_COL[y], edgecolor='white', linewidth=0.3, zorder=3)
            if kind == 'dist':
                whisker(x, data[y]['min'], data[y]['median'], data[y]['max'])
            ax.text(x, n_y, f'{nn}', ha='center', va='bottom', fontsize=4.3, color='black',
                    zorder=8, path_effects=[pe.withStroke(linewidth=1.3, foreground='white')])
        ax.plot(xs, heights, color='#6E6E78', lw=0.7, marker='o', ms=1.8,
                markerfacecolor='white', markeredgewidth=0.5, zorder=4)
        ax.text(i, (head_y + ymax) / 2, cls, ha='center', va='center',
                fontsize=FS['label'], fontweight='bold', zorder=6)

    if show_range_key:
        kx, (lo_k, med_k, hi_k) = key_pos
        ax.plot([kx, kx], [lo_k, hi_k], color='#585858', lw=0.7, zorder=6)
        ax.plot([kx - 0.026, kx + 0.026], [hi_k, hi_k], color='#585858', lw=0.7, zorder=6)
        ax.plot([kx - 0.026, kx + 0.026], [lo_k, lo_k], color='#585858', lw=0.7, zorder=6)
        ax.plot([kx - 0.05, kx + 0.05], [med_k, med_k], color='black', lw=1.2, zorder=7)
        for yy, tt in [(hi_k, 'Max'), (med_k, 'Median'), (lo_k, 'Min')]:
            ax.text(kx + 0.10, yy, tt, fontsize=5, va='center', ha='left', color='black')
        ax.text(kx - 0.02, hi_k + ymax * 0.05, 'Model range', fontsize=5, ha='center', color='black')
        ax.text(kx, lo_k - ymax * 0.09, 'n = no. of models', fontsize=5, ha='center', color='black')

    for i in range(1, 6):
        ax.axvline(i - 0.5, color=SEP_COL, lw=0.6, zorder=1)
    ax.plot([-0.5, 5.5], [head_y, head_y], color=HEAD_COL, lw=0.7, zorder=2)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(0, ymax)
    ax.set_xticks([])
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel, fontsize=FS['label'])
    ax.yaxis.set_label_coords(-0.052, 0.5)
    ax.grid(axis='y', linestyle='--', alpha=0.25, linewidth=0.5, zorder=0)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(True)
    ax.spines['bottom'].set_zorder(10)
    ax.spines['left'].set_zorder(10)
    ax.tick_params(labelsize=FS['tick'], direction='out')

FIG_W, FIG_H = 183 * MM, 132 * MM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
gs = GridSpec(3, 1, figure=fig, left=0.085, right=0.975, top=0.925, bottom=0.05,
              hspace=0.16)
axA, axB, axC = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

grid_panel(axA, 'dist', CAP, ymax=162, head_y=140, cap=135,
           yticks=[0, 40, 80, 120], ylabel='Battery capacity (kWh)', n_y=3.0,
           show_range_key=True, key_pos=(0.0, (78, 96, 114)))
grid_panel(axB, 'dist', MASS, ymax=3700, head_y=3200, cap=3100,
           yticks=[0, 1000, 2000, 3000], ylabel='Curb mass (kg)', n_y=70)
grid_panel(axC, 'share', ymax=118, head_y=104, cap=100,
           yticks=[0, 25, 50, 75, 100], ylabel='LFP share (%)', n_y=2.5)

yr_handles = [Patch(fc=YEAR_COL[y], ec='white', lw=0.3, label=str(y)) for y in YEARS]
axA.legend(handles=yr_handles, fontsize=FS['legend'], ncol=6, frameon=False,
           loc='lower center', bbox_to_anchor=(0.5, 1.03), columnspacing=1.2,
           handlelength=1.0, handletextpad=0.4)

for ax, lab in [(axA, 'a'), (axB, 'b'), (axC, 'c')]:
    pos = ax.get_position()
    fig.text(pos.x0 - 0.055, pos.y1 + 0.008, lab, fontsize=FS['panel'], fontweight='bold',
             ha='left', va='bottom')

savefig3(fig, 'spec-dist')
