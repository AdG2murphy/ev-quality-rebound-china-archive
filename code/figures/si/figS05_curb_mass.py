import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (PARM, ENC, MM, FS, SEGMENTS, SEG_COL, clean, savefig3)

sys.stdout.reconfigure(encoding='utf-8')
VYR = {'vhist': 2019, **{str(y): y for y in range(2020, 2026)}}

m = pd.read_csv(PARM / "curb_mass_by_segment_year.csv", encoding=ENC).set_index('vintage')
m.loc[[r for r in ['vhist', '2020', '2021', '2022'] if r in m.index], 'D'] = np.nan

FIG_W, FIG_H = 95 * MM, 76 * MM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
ax = fig.add_axes([0.145, 0.135, 0.82, 0.83])
MS = 3.5
MK = dict(marker='o', ms=MS, lw=1.2, markerfacecolor='white', markeredgewidth=0.7)

mt = m.T
for c in SEGMENTS:
    s = mt.loc[c].dropna()
    ax.plot([VYR[k] for k in s.index], s.values, color=SEG_COL[c], markeredgecolor=SEG_COL[c], **MK)

ax.set_xticks(range(2019, 2026, 2)); ax.set_xticklabels([str(y) for y in range(2019, 2026, 2)], fontsize=FS['tick'])
ax.set_ylim(700, 2800); ax.set_yticks([800, 1200, 1600, 2000, 2400, 2800])
ax.set_xlabel('Year', fontsize=FS['label'], labelpad=2)
ax.set_ylabel('Curb mass (kg)', fontsize=FS['label'], labelpad=2)
ax.tick_params(labelsize=FS['tick'], length=2); ax.grid(ls='--', lw=0.4, alpha=0.25); ax.set_axisbelow(True); clean(ax)

seg_h = [Line2D([], [], color=SEG_COL[c], marker='o', ms=MS, lw=1.2, markerfacecolor='white',
                markeredgecolor=SEG_COL[c], markeredgewidth=0.7, label=c) for c in SEGMENTS]
ax.legend(handles=seg_h, loc='upper left', ncol=3, frameon=False, fontsize=FS['legend'] - 1,
          handlelength=1.1, handletextpad=0.4, columnspacing=1.0, labelspacing=0.3)

savefig3(fig, 'attr-mass')
