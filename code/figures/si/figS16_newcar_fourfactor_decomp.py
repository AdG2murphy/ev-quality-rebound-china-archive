import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
SI = ROOT/'data'/'processed'/'si'
FIG1 = ROOT/'data'/'processed'/'fig1'
OUT = HERE.parent/'_out'
ENC = 'utf-8-sig'
MM = 1/25.4

plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75; plt.rcParams['xtick.major.width'] = 0.6; plt.rcParams['ytick.major.width'] = 0.6
FS = {'label': 7, 'legend': 6.5, 'tick': 6, 'title': 8}

CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
FACT = [('mix', 'Segment upsizing', '#9D4A52'), ('body', 'Body & equip. mass', '#D9A296'),
        ('battery', 'Battery capacity', '#A6BCCF'), ('lfp', 'Cleaner chem. (LFP)', '#3E5C76')]
FKEY = [f[0] for f in FACT]; FCOL = {f[0]: f[2] for f in FACT}
DISP = {'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Guangzhou': 'Guangzhou', 'Shenzhen': 'Shenzhen',
        'Nanjing': 'Nanjing', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing'}

d = pd.read_csv(SI/'four_way_decomp_segment_city.csv', encoding=ENC)
gdp = pd.read_csv(FIG1/'city_per_capita_gdp.csv', encoding=ENC).sort_values('pcgdp_cny', ascending=False)
ORD = list(gdp['city'])

def nospine(ax):
    for s in ['top', 'right']: ax.spines[s].set_visible(False)

def stacks(reg):
    g = d[d.region == reg].set_index('segment').reindex(CLS)
    return (g[FKEY].clip(lower=0).sum(axis=1).max(), g[FKEY].clip(upper=0).sum(axis=1).min(),
            g['net_hi'].max(), g['net_lo'].min())

_P = [stacks(r) for r in ORD]
YTOP = max(max(p[0], p[2]) for p in _P)*1.08
YBOT = min(min(p[1], p[3]) for p in _P)*1.10

def div_stack(ax, x, vals, cols, width=0.68):
    pb = nb = 0.0
    for v, col in zip(vals, cols):
        if v >= 0:
            ax.bar(x, v, width, bottom=pb, color=col, edgecolor='white', lw=0.3); pb += v
        else:
            ax.bar(x, v, width, bottom=nb, color=col, edgecolor='white', lw=0.3); nb += v

def draw(ax, reg, show_x, show_y):
    g = d[d.region == reg].set_index('segment').reindex(CLS); x = np.arange(len(CLS))
    for i, k in enumerate(CLS):
        div_stack(ax, i, [g.loc[k, f] for f in FKEY], [FCOL[f] for f in FKEY])
    netv = g['net'].values
    ax.errorbar(x, netv, yerr=[netv-g['net_lo'].values, g['net_hi'].values-netv], fmt='D',
                color='#111', ms=2, elinewidth=0.7, capsize=1.6, capthick=0.6, zorder=6, ls='none')
    ax.axhline(0, color='#333', lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(CLS, fontsize=FS['tick'], rotation=45, ha='right')
    ax.set_ylim(YBOT, YTOP); ax.tick_params(labelsize=FS['tick'], length=2)
    if not show_y: ax.set_yticklabels([])
    if show_x: ax.set_xlabel('Vehicle segment', fontsize=FS['label'], labelpad=2)
    ax.set_title(DISP[reg], fontsize=FS['title'], fontweight='bold', pad=2)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True); nospine(ax)

fig = plt.figure(figsize=(183*MM, 97*MM), dpi=300)
gs = fig.add_gridspec(2, 4, left=0.075, right=0.995, top=0.945, bottom=0.115, wspace=0.12, hspace=0.32)
show_x = {3, 4, 5, 6}
for i, reg in enumerate(ORD):
    r, c = i//4, i % 4
    draw(fig.add_subplot(gs[r, c]), reg, show_x=(i in show_x), show_y=(c == 0))
fig.supylabel('Contribution to embodied carbon change, 2020$\\to$2025 (kgCO$_2$ veh$^{-1}$)',
              fontsize=FS['label'], x=0.014)

axl = fig.add_subplot(gs[1, 3]); axl.axis('off')
h = [Patch(fc=c, label=l) for _, l, c in FACT] + \
    [Line2D([], [], marker='D', color='#111', ls='none', ms=3.5, label='Net change')]
axl.legend(handles=h, loc='center', bbox_to_anchor=(0.5, 0.55), frameon=False, fontsize=FS['legend'],
           handlelength=1.1, handleheight=1.3, handletextpad=0.5, labelspacing=0.7,
           title='Four-factor decomposition\n(Shapley; sums to net)', title_fontsize=FS['legend'], alignment='left')

for sub in ('png', 'pdf', 'svg'):
    (OUT/sub).mkdir(parents=True, exist_ok=True)
fig.savefig(OUT/'png'/'r3-class-decomp.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'pdf'/'r3-class-decomp.pdf', dpi=300, bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT/'svg'/'r3-class-decomp.svg', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved r3-class-decomp (png/pdf/svg) ->', OUT)
