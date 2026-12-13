import os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[3]; ENC = 'utf-8-sig'; MM = 1/25.4
_TAG = ''
D = ROOT/'data'/'processed'/'fig5'
plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.7
plt.rcParams['xtick.major.width'] = 0.5; plt.rcParams['ytick.major.width'] = 0.5
FS = {'panel': 9, 'lab': 6.5, 'leg': 6.0, 'tick': 5.6, 'an': 5.6}

REG = ['Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
EN = {r_: r_ for r_ in REG}

FRONT = pd.read_csv(D/'policy_cost_benefit_frontier.csv', encoding=ENC)
PERCITY = pd.read_csv(D/'policy_by_city.csv', encoding=ENC)
POL_NAME = {'A': 'weight_progressive_tax', 'F': 'fixed_amount_tax', 'B': 'capacity_standard', 'AB': 'combined'}
def _label(code, key):
    if code == 'A': return f'τ={int(key)}'
    if code == 'F': return f'κ={int(key)}'
    if code == 'B': return f'm={key:g}'
    return f'm={key[0]:g}·τ={int(key[1])}'

def point(code, key):
    r = FRONT[(FRONT['policy'] == POL_NAME[code]) & (FRONT['tier'] == _label(code, key))].iloc[0]
    return (r['adoption_loss_central'], r['adoption_loss_min'], r['adoption_loss_max'], r['dperkm_central'], r['dperkm_min'], r['dperkm_max'])

def loss_city(code, tname, reg):
    r = PERCITY[(PERCITY['policy'] == POL_NAME[code]) & (PERCITY['tier'] == tname) & (PERCITY['city'] == reg)].iloc[0]
    return r['adoption_loss_central'], r['adoption_loss_SSPmin'], r['adoption_loss_SSPmax']

def eff_city(code, tname, reg):
    r = PERCITY[(PERCITY['policy'] == POL_NAME[code]) & (PERCITY['tier'] == tname) & (PERCITY['city'] == reg)].iloc[0]
    return r['efficiency_central'], r['efficiency_81min'], r['efficiency_81max']

PANELC = pd.read_csv(D/'policy_net_cumulative_Mt_by_substitute.csv', encoding=ENC)
SUBS = [('forgo', 'Forgo purchase'), ('old_ev', 'Keep old EV'), ('petrol', 'Buy petrol car')]
def pc_cell(code, tname, zh):
    r = PANELC[(PANELC['policy'] == POL_NAME[code]) & (PANELC['tier'] == tname) & (PANELC['substitute'] == zh)].iloc[0]
    return r['net_cumulative_Mt_central'], r['net_cumulative_Mt_min'], r['net_cumulative_Mt_max']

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
TIER3 = ['Lax', 'Moderate', 'Strict']
TDISP = {'Lax': 'Len.', 'Moderate': 'Mod.', 'Strict': 'Strict'}

fig = plt.figure(figsize=(193*MM, 175*MM)); fig.patch.set_facecolor('white')

axE = fig.add_axes([0.055, 0.625, 0.25, 0.345])
for pn, code, col, tiers in POL:
    xs, ys, exl, exh, eyl, eyh, nm = [], [], [], [], [], [], []
    for key, name in tiers:
        lm, lmn, lmx, dm, dmn, dmx = point(code, key)
        xs.append(lm); ys.append(dm); nm.append(name)
        exl.append(lm-lmn); exh.append(lmx-lm); eyl.append(dm-dmn); eyh.append(dmx-dm)
    axE.plot(xs, ys, '-', color=col, lw=1.0, zorder=3)
    axE.errorbar(xs, ys, xerr=[exl, exh], yerr=[eyl, eyh], fmt='none', ecolor=col,
                 elinewidth=0.35, capsize=0.8, alpha=0.55, zorder=2)
    for x, y, name in zip(xs, ys, nm):
        if name: axE.scatter(x, y, marker=SHP[name], s=22, color=col, edgecolors='white', linewidths=0.4, zorder=5)
        else: axE.scatter(x, y, marker='o', s=6, color=col, edgecolors='white', linewidths=0.25, zorder=4)
axE.set_xlabel('Cumulative EV sales loss (%)', fontsize=FS['lab'], labelpad=2)
axE.set_ylabel('Cumulative per-km carbon benefit\nvs upsizing (gCO$_2$ km$^{-1}$)', fontsize=FS['lab'], labelpad=3)
axE.tick_params(labelsize=FS['tick'], length=2); axE.set_xlim(0, None); axE.set_ylim(0, None)
for s in ['top', 'right']: axE.spines[s].set_visible(False)
_hp = [Line2D([], [], color=c, lw=1.3, label=n) for n, _, c, _ in POL]
_hs = [Line2D([], [], color='#555', marker=SHP[s], ls='none', ms=4.5, mec='white', mew=0.4, label=TDISP[s]) for s in ['Lax', 'Moderate', 'Strict']] \
    + [Line2D([], [], color='#555', marker='o', ls='none', ms=3, label='intermediate')]
axE.legend(handles=_hp+_hs, loc='upper right', fontsize=FS['leg'], frameon=False,
           handlelength=1.1, labelspacing=0.18, handletextpad=0.4, borderaxespad=0.3)

TIER_SH = ['#BBD3E6', '#5B9BD5', '#1F4E79']
FXs = [0.385, 0.540, 0.695, 0.850]; FW = 0.125
FY = {'loss': 0.805, 'eff': 0.625}; FH = 0.165
xc = np.arange(len(REG))

def _frow(kind, getter, ylab, show_title, show_xlab, insets=False):
    axs = []; ymax = 0.0; store = {}
    for pi, (pn, code, col, tiers) in enumerate(POL):
        ax = fig.add_axes([FXs[pi], FY[kind], FW, FH]); axs.append(ax)
        series = []
        for ti, nm in enumerate(TIER3):
            cen, lo, hi = [], [], []
            for reg in REG:
                m0, mn, mx = getter(code, nm, reg); cen.append(m0); lo.append(mn); hi.append(mx)
            cen = np.array(cen); lo = np.array(lo); hi = np.array(hi); ymax = max(ymax, np.nanmax(hi))
            ax.plot(xc, cen, '-', color=TIER_SH[ti], lw=0.9, zorder=3)
            ax.errorbar(xc, cen, yerr=[cen-lo, hi-cen], fmt='o', ms=2.2,
                        color=TIER_SH[ti], ecolor=TIER_SH[ti], elinewidth=0.6, capsize=1.0, zorder=4)
            series.append((ti, cen, lo, hi))
        store[pi] = (code, series)
        if show_title: ax.set_title(pn, fontsize=FS['leg'], pad=2.5)
        ax.set_xlim(-0.5, len(REG)-0.5); ax.set_xticks(xc)
        ax.tick_params(labelsize=FS['tick'], length=2)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        ax.set_xticklabels([EN[r_] for r_ in REG] if show_xlab else [], fontsize=FS['tick'], rotation=35, ha='right')
        if pi == 0: ax.set_ylabel(ylab, fontsize=FS['lab'], labelpad=2)
    for ax in axs: ax.set_ylim(0, ymax*1.08)
    if insets:
        for pi, ax in enumerate(axs):
            code, series = store[pi]
            if code not in ('A', 'F'): continue
            axin = ax.inset_axes([0.33, 0.30, 0.63, 0.56])
            tmax = 0.0
            for ti, cen, lo, hi in series:
                axin.plot(xc, cen, '-', color=TIER_SH[ti], lw=0.7, zorder=3)
                axin.errorbar(xc, cen, yerr=[cen-lo, hi-cen], fmt='o', ms=1.3,
                              color=TIER_SH[ti], ecolor=TIER_SH[ti], elinewidth=0.45, capsize=0.6, zorder=4)
                tmax = max(tmax, np.nanmax(hi))
            axin.set_xlim(-0.5, len(REG)-0.5); axin.set_ylim(0, tmax*1.15)
            axin.set_xticks(xc); axin.set_xticklabels([])
            axin.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            axin.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f'))
            axin.tick_params(labelsize=FS['tick']-1.4, length=1.2, pad=1)
            for s in axin.spines.values(): s.set_edgecolor('#999'); s.set_linewidth(0.4)
            axin.set_facecolor('white'); axin.patch.set_alpha(0.95)
            ax.annotate('', xy=(0.52, 0.29), xytext=(0.52, 0.12), xycoords='axes fraction',
                        textcoords='axes fraction', arrowprops=dict(arrowstyle='-|>', color='black', lw=0.8))
    return axs

loss_axes = _frow('loss', loss_city, 'Cumulative EV sales loss (%)', True, False)
_frow('eff', eff_city, 'Carbon benefit per 1% sales loss\n(gCO$_2$ km$^{-1}$)', False, True, insets=True)
loss_axes[0].legend(handles=[Line2D([], [], color=TIER_SH[i], lw=1.2, marker='o', ms=3.0, label=TDISP[l])
                             for i, l in enumerate(['Lax', 'Moderate', 'Strict'])],
                    loc='upper left', fontsize=FS['leg'], frameon=False, handlelength=1.1,
                    labelspacing=0.18, handletextpad=0.4, borderaxespad=0.2)

fig.text(0.012, 0.978, 'a', fontsize=FS['panel'], fontweight='bold', va='top')
fig.text(0.335, 0.978, 'b', fontsize=FS['panel'], fontweight='bold', va='top')

FX6 = [0.055, 0.214, 0.373, 0.532, 0.691, 0.850]; CW = 0.125
CY = [0.368, 0.165]; CH = 0.150
c_axes = []; TIERX = np.arange(3); TLAB3 = ['Len.', 'Mod.', 'Strict']
grp_ax = {0: [], 1: [], 2: []}; grp_rng = {0: [0.0, 0.0], 1: [0.0, 0.0], 2: [0.0, 0.0]}
for pi, (pn, code, col, tiers) in enumerate(POL):
    grow, gcol = pi // 2, pi % 2
    for sj, (zh, en) in enumerate(SUBS):
        cc = gcol*3 + sj
        ax = fig.add_axes([FX6[cc], CY[grow], CW, CH]); c_axes.append(ax)
        cen, lo, hi = [], [], []
        for nm in TIER3:
            m0, mn, mx = pc_cell(code, nm, zh); cen.append(m0); lo.append(mn); hi.append(mx)
        cen, lo, hi = np.array(cen), np.array(lo), np.array(hi)
        grp_ax[sj].append(ax); grp_rng[sj][0] = min(grp_rng[sj][0], float(lo.min())); grp_rng[sj][1] = max(grp_rng[sj][1], float(hi.max()))
        ax.bar(TIERX, cen, width=0.66, color=[TIER_SH[i] for i in range(3)], edgecolor='#333', linewidth=0.3, zorder=3)
        ax.errorbar(TIERX, cen, yerr=[cen-lo, hi-cen], fmt='none', ecolor='#333', elinewidth=0.6, capsize=1.6, zorder=5)
        ax.axhline(0, color='#888', lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(-0.6, 2.6); ax.set_xticks(TIERX)
        ax.set_xticklabels(TLAB3 if grow == 1 else [], fontsize=FS['tick'])
        ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.tick_params(labelsize=FS['tick'], length=2)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        if cc == 0: ax.set_ylabel('Net cumulative carbon\nreduction, 7-city (Mt CO$_2$)', fontsize=FS['lab'], labelpad=2)
for sj in (0, 1, 2):
    lo_, hi_ = grp_rng[sj]; pad = (hi_-lo_)*0.05
    for ax in grp_ax[sj]: ax.set_ylim(lo_-pad, hi_+pad)

for grow in (0, 1):
    st = CY[grow] + CH
    for gi in range(2):
        pn = POL[grow*2+gi][0]; cL, cR = FX6[gi*3], FX6[gi*3+2]+CW
        fig.add_artist(Line2D([cL+0.006, cR-0.006], [st+0.026, st+0.026], transform=fig.transFigure,
                              color='black', lw=2.0, solid_capstyle='butt', clip_on=False))
        fig.text((cL+cR)/2, st+0.030, pn, ha='center', va='bottom', fontsize=FS['leg'], fontweight='bold')
        for sj, (zh, en) in enumerate(SUBS):
            cc = gi*3+sj
            fig.add_artist(Line2D([FX6[cc]+0.006, FX6[cc]+CW-0.006], [st+0.005, st+0.005], transform=fig.transFigure,
                                  color='black', lw=0.8, solid_capstyle='butt', clip_on=False))
            fig.text(FX6[cc]+CW/2, st+0.009, en, ha='center', va='bottom', fontsize=FS['leg'])
c_axes[0].legend(handles=[Line2D([], [], color=TIER_SH[i], lw=1.2, marker='o', ms=3.0, label=TDISP[l])
                          for i, l in enumerate(['Lax', 'Moderate', 'Strict'])],
                 loc='upper left', fontsize=FS['leg'], frameon=False, handlelength=1.1,
                 labelspacing=0.18, handletextpad=0.4, borderaxespad=0.2)
fig.text(0.012, 0.570, 'c', fontsize=FS['panel'], fontweight='bold', va='top')

FIG = Path(__file__).resolve().parent/'_out'; TIGHT = dict(bbox_inches='tight', pad_inches=0.03, facecolor='white')
for sub in ('png', 'pdf', 'svg', 'temp'): (FIG/sub).mkdir(parents=True, exist_ok=True)
fig.savefig(FIG/'temp'/f'_temp_combine_05{_TAG}.png', dpi=200, **TIGHT)
if __name__ == '__main__':
    fig.savefig(FIG/'png'/f'combine_05{_TAG}.png', dpi=300, **TIGHT)
    fig.savefig(FIG/'pdf'/f'combine_05{_TAG}.pdf', **TIGHT)
    fig.savefig(FIG/'svg'/f'combine_05{_TAG}.svg', **TIGHT)
    print(f'saved combine_05{_TAG} → {FIG}')
