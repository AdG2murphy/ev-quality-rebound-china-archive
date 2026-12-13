import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "processed" / "fig2"
FIG = Path(__file__).resolve().parent / "_out"
LAYOUT_F = Path(__file__).resolve().parent / "panelF_layout.json"
ENC = "utf-8-sig"
MM = 1 / 25.4

def load_F():
    d = {'class': [0.480, 0.205], 'direction': [0.480, 0.135]}
    if LAYOUT_F.exists():
        try:
            d.update(json.loads(LAYOUT_F.read_text(encoding='utf-8')))
        except Exception:
            pass
    return d

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75
plt.rcParams['xtick.major.width'] = 0.75
plt.rcParams['ytick.major.width'] = 0.75
FS = {'label': 7, 'legend': 7, 'annot': 7, 'tick': 7, 'city': 8, 'panel': 9, 'scen': 7}

CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
JI = {c: i for i, c in enumerate(CLS)}
CLS_COL = {'A00': '#BEBEBE', 'A0': '#F0D29A', 'A': '#E8B877', 'B': '#E0995E', 'C': '#C9703F', 'D': '#9E4B2E'}
SCEN = ['X01', 'X10', 'X11']
DIR_INC, DIR_FLAT, DIR_DEC = '#F3CFCF', '#DDE2F0', '#CDE8C5'
DIRTH = 1.0
FULL = {'X00': 'X00_neither', 'X01': 'X01_cost_only', 'X10': 'X10_income_only', 'X11': 'X11_both'}
SCEN_COL = {'X00': '#BDBDBD', 'X01': '#D9805E', 'X10': '#8FA2D6', 'X11': '#5B608C'}
SCEN_LAB = {'X00': 'Baseline', 'X01': 'Cost decline only', 'X10': 'Income growth only', 'X11': 'Both'}
SCEN_DISP = {'X01': 'Cost decline', 'X10': 'Income growth', 'X11': 'Both'}
DEC_COL = {'income': '#8FA2D6', 'tech': '#D9805E', 'inter': '#BDBDBD', 'tax': '#CFE3E6'}
C_BBAND = '#C3C8DE'
BL_COL = {'B1': '#C7CEE6', 'B2': '#95A1CF', 'B3': '#6670A2', 'B4': '#434970'}
CITY = ['Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
EN = {c: c for c in CITY}

AGG = pd.read_csv(D / "counterfactual_scenario_aggregate.csv", encoding=ENC)
RD = pd.read_csv(D / "counterfactual_scenario_redundancy.csv", encoding=ENC)
DEC = pd.read_csv(D / "counterfactual_decomposition.csv", encoding=ENC)
DEC['baseline'] = DEC['baseline'].fillna('NA')
BT = pd.read_csv(D / "choice_backtest_obs_vs_pred.csv", encoding=ENC)
LO = pd.read_csv(D / "choice_loco_obs_vs_pred.csv", encoding=ENC)
_sp = pd.read_csv(D / "choice_model_parameters.csv", encoding=ENC).set_index('parameter')['value']
ASC = {c: float(_sp.get(f'ASC_{c}', 0.0)) for c in CLS}
GAM = pd.read_csv(D / "city_gamma_effects.csv", encoding=ENC).set_index('region')['gamma'].to_dict()

def cen(df):
    return df[(df['k'] == 1.0) & (df['beta_tier'] == 'central') & (df['SSP'] == 'SSP2')]

def nospine(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

def ebar_v(ax, x, cv, lo, hi, cap=1.8):
    if hi - lo > 1e-9:
        ax.errorbar(x, cv, yerr=[[cv - lo], [hi - cv]], fmt='none', ecolor='black',
                    elinewidth=0.5, capsize=cap, capthick=0.5, zorder=4)

def ebar_h(ax, cv, y, lo, hi, cap=1.8):
    if hi - lo > 1e-9:
        ax.errorbar(cv, y, xerr=[[cv - lo], [hi - cv]], fmt='none', ecolor='black',
                    elinewidth=0.5, capsize=cap, capthick=0.5, zorder=4)

def ptag(sf, x, y, t):
    sf.text(x, y, t, fontsize=FS['panel'], fontweight='bold', ha='left', va='top')

def draw_scatter(ax, df, ocol, pcol, note, group_col=None):
    allo, allp = [], []
    for c in CLS:
        d = df[df['segment'] == c]
        if group_col:
            for grp, fc in [('in', True), ('out', False)]:
                dd = d[d[group_col] == grp]
                ax.scatter(dd[ocol], dd[pcol], s=7, facecolors=CLS_COL[c] if fc else 'none',
                           edgecolors=CLS_COL[c], linewidths=0.5, zorder=3)
        else:
            ax.scatter(d[ocol], d[pcol], s=7, facecolors=CLS_COL[c], edgecolors='none', zorder=3)
        allo += list(d[ocol].dropna()); allp += list(d[pcol].dropna())
    R = np.corrcoef(allo, allp)[0, 1]
    mx = 60
    ax.plot([0, mx], [0, mx], color='#555', lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_xticks([0, 30, 60]); ax.set_yticks([0, 30, 60])
    ax.tick_params(labelsize=FS['tick'], length=2, colors='black')
    ax.set_xlabel('Observed share (%)', fontsize=FS['label'], labelpad=1)
    ax.set_ylabel('Predicted share (%)', fontsize=FS['label'], labelpad=1)
    ax.text(0.05, 0.96, f'$R$ = {R:.2f}', transform=ax.transAxes, fontsize=FS['label'], va='top', color='black')
    ax.text(0.05, 0.88, note, transform=ax.transAxes, fontsize=FS['label'], va='top', color='black')
    if group_col:
        hf = [Line2D([], [], marker='o', mfc='#555', mec='#555', ls='None', ms=5, label='In-sample (2024–25)'),
              Line2D([], [], marker='o', mfc='none', mec='#555', mew=0.8, ls='None', ms=5, label='Backtest (2020–23)')]
        lf = ax.legend(handles=hf, loc='lower right', frameon=False, fontsize=FS['legend'],
                       handletextpad=0.3, borderpad=0.2, labelcolor='black')
        ax.add_artist(lf)
    nospine(ax)

def draw_asc(ax):
    disp = {c: ASC[c] - ASC['A00'] for c in CLS}
    ax.axhline(0, color='black', lw=0.6)
    for i, c in enumerate(CLS):
        ax.bar(i, disp[c], 0.66, color=CLS_COL[c], edgecolor='#555', lw=0.4)
    ax.text(0, 0.12, 'ref.', ha='center', va='bottom', fontsize=FS['annot'], color='black')
    ax.set_xticks(range(6)); ax.set_xticklabels(CLS, fontsize=FS['tick'])
    ax.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(ax)

def draw_gamma(ax):
    for i, reg in enumerate(CITY):
        v = GAM[reg]
        ax.bar(i, v, 0.66, color='#B4472F' if v >= 0 else '#4F7CA6', edgecolor='#555', lw=0.4)
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(range(7)); ax.set_xticklabels([EN[r] for r in CITY], fontsize=FS['tick'], rotation=30, ha='right')
    ax.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(ax)
    ax.text(0.97, 0.95, 'Positive: prefers\nlarger cars', transform=ax.transAxes, fontsize=FS['annot'],
            va='top', ha='right', color='black', linespacing=1.2)

X0_60 = AGG[(AGG['scenario'] == FULL['X00']) & (AGG['year'] == 2060)]

def dumbbell_data(scen, reg, c):
    g25 = cen(AGG[(AGG['scenario'] == FULL[scen]) & (AGG['year'] == 2025) & (AGG['region'] == reg)])
    g60 = AGG[(AGG['scenario'] == FULL[scen]) & (AGG['year'] == 2060) & (AGG['region'] == reg)]
    s25 = float(g25[c].iloc[0]) * 100
    s60c = float(cen(g60)[c].iloc[0]) * 100
    return s25, s60c, float(g60[c].min()) * 100, float(g60[c].max()) * 100

OFFS = np.linspace(-0.33, 0.33, 6)
_MIDS = [(OFFS[k] + OFFS[k + 1]) / 2 for k in range(5)]
EDGES = [-0.47] + _MIDS + [0.47]

def draw_dumbbell(ax, scen, show_x):
    for ci, reg in enumerate(CITY):
        for k, c in enumerate(CLS):
            s25, s60, lo, hi = dumbbell_data(scen, reg, c)
            d = s60 - s25
            bg = DIR_INC if d > DIRTH else (DIR_DEC if d < -DIRTH else DIR_FLAT)
            ax.axvspan(ci + EDGES[k], ci + EDGES[k + 1], color=bg, lw=0, zorder=0)
            xx = ci + OFFS[k]
            ax.plot([xx, xx], [s25, s60], color=CLS_COL[c], lw=0.8, zorder=3, solid_capstyle='round')
            if scen != 'X00' and hi - lo > 0.05:
                ax.plot([xx, xx], [lo, hi], color=CLS_COL[c], lw=0.5, alpha=0.65, zorder=4.5)
            ax.scatter([xx], [s25], s=6, facecolors='white', edgecolors=CLS_COL[c], linewidths=0.6, zorder=4)
            ax.scatter([xx], [s60], s=7, facecolors=CLS_COL[c], edgecolors=CLS_COL[c], linewidths=0.3, zorder=5)
    for ci in range(len(CITY) - 1):
        ax.axvline(ci + 0.5, color='black', lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(-0.5, len(CITY) - 0.5); ax.set_ylim(0, 50)
    ax.set_xticks(range(len(CITY)))
    ax.set_xticklabels([EN[r] for r in CITY] if show_x else [], fontsize=FS['tick'], rotation=30, ha='right')
    ax.set_yticks([0, 20, 40]); ax.tick_params(labelsize=FS['tick'], length=2, colors='black')
    ax.set_ylabel('Share (%)', fontsize=FS['label'], labelpad=1); nospine(ax)

def classbar_data(scen, c):
    S60 = AGG[(AGG['scenario'] == FULL[scen]) & (AGG['year'] == 2060)]
    vals = {}
    for key, g in S60.groupby(['k', 'beta_tier', 'SSP']):
        x0 = X0_60[(X0_60['k'] == key[0]) & (X0_60['beta_tier'] == key[1]) & (X0_60['SSP'] == key[2])].set_index('region')[c]
        d = ((g.set_index('region')[c].reindex(CITY) - x0.reindex(CITY)) * 100).mean()
        vals[key] = d
    return vals[(1.0, 'central', 'SSP2')], min(vals.values()), max(vals.values())

def draw_classbar(ax, scen, show_x):
    for k, c in enumerate(CLS):
        v, lo, hi = classbar_data(scen, c)
        ax.barh(k, v, 0.66, color=CLS_COL[c], edgecolor='#555', lw=0.3, zorder=2)
        ebar_h(ax, v, k, lo, hi)
    ax.axvline(0, color='black', lw=0.6)
    ax.set_ylim(-0.6, 5.6); ax.set_xlim(-8, 11)
    ax.set_yticks(range(6)); ax.set_yticklabels(CLS, fontsize=FS['tick'])
    ax.set_xticks([-5, 0, 5, 10])
    ax.set_xticklabels(['-5', '0', '5', '10'] if show_x else [], fontsize=FS['tick'])
    ax.tick_params(length=2, colors='black')
    if show_x:
        ax.set_xlabel('Δ share vs baseline (%)', fontsize=FS['label'], labelpad=1, color='black')
    nospine(ax)

def draw_decomp_inset(ax):
    d = DEC[(DEC['metric'] == 'CD_share') & (DEC['baseline'] == 'NA') & (DEC['year'] == 2060)
            & (DEC['k'] == 1.0) & (DEC['beta_tier'] == 'central') & (DEC['SSP'] == 'SSP2') & (DEC['income_tier'] == 'mid')]
    segs = [('income', 'Income', d['income_dY'].mean() * 100), ('tech', 'Cost declines', d['tech_dK'].mean() * 100),
            ('inter', 'Inter.', d['interaction_dYK'].mean() * 100), ('tax', 'Tax', d['tax'].mean() * 100)]
    lp, ln = 0.0, 0.0
    info = []
    for key, name, v in segs:
        left = lp if v >= 0 else ln
        ax.barh(0, v, 0.66, left=left, color=DEC_COL[key], edgecolor='white', lw=0.5, zorder=2)
        mid = left + v / 2
        ax.text(mid, 0, f'{v:+.1f}', ha='center', va='center', fontsize=FS['label'], color='black', zorder=5)
        info.append((name, mid)); lp, ln = (lp + v, ln) if v >= 0 else (lp, ln + v)
    LX = {'Income': None, 'Cost declines': None, 'Inter.': 0.7, 'Tax': None}
    for name, mid in info:
        lx = LX[name] if LX[name] is not None else mid
        ax.plot([mid, lx], [0.36, 0.58], color='black', lw=0.4, zorder=3)
        ax.text(lx, 0.62, name, ha='center', va='bottom', fontsize=FS['label'], color='black', zorder=5)
    ax.plot([0, 0], [-0.33, 0.33], color='black', lw=0.7, zorder=6)
    ax.set_xlim(-4, 15); ax.set_ylim(-0.5, 1.25); ax.set_yticks([])
    ax.set_xticks([0, 5, 10]); ax.tick_params(labelsize=FS['tick'], length=2, colors='black')
    cd25 = cen(AGG[(AGG['scenario'] == FULL['X11']) & (AGG['year'] == 2025)])['CD_share'].mean() * 100
    cd60 = cen(AGG[(AGG['scenario'] == FULL['X11']) & (AGG['year'] == 2060)])['CD_share'].mean() * 100
    ax.set_xlabel(f'Contribution to Δ(C+D) share, 2025→2060  (%, 7-city mean; C+D {cd25:.0f}→{cd60:.0f}%)',
                  fontsize=FS['legend'], labelpad=1, color='black')
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)

def draw_row2_legend(ax, sf):
    ax.axis('off')
    P = load_F()
    hCls = [Line2D([], [], marker='o', mfc=CLS_COL[c], mec='none', ls='None', ms=5, label=c) for c in CLS]
    lc = ax.legend(handles=hCls, loc='upper left', bbox_to_anchor=tuple(P['class']), bbox_transform=sf.transSubfigure,
                   ncol=6, frameon=False, fontsize=FS['legend'], handletextpad=0.25, columnspacing=0.8, labelcolor='black',
                   title='Vehicle segment', title_fontsize=FS['legend'])
    lc.get_title().set_color('black'); lc.get_title().set_ha('left'); ax.add_artist(lc)
    hDir = [Patch(fc=DIR_INC, label='Increase'), Patch(fc=DIR_FLAT, label='≈ Unchanged'), Patch(fc=DIR_DEC, label='Decrease')]
    ld = ax.legend(handles=hDir, loc='upper left', bbox_to_anchor=tuple(P['direction']), bbox_transform=sf.transSubfigure,
                   ncol=3, frameon=False, fontsize=FS['legend'], handletextpad=0.3, columnspacing=0.8, labelcolor='black',
                   title='2025→2060 share change', title_fontsize=FS['legend'])
    ld.get_title().set_color('black'); ld.get_title().set_ha('left'); ax.add_artist(ld)

    lx = 0.84
    ax.plot([lx, lx], [0.04, 0.50], color='black', lw=0.9, transform=ax.transAxes, clip_on=False, zorder=3, solid_capstyle='round')
    ax.plot([lx], [0.50], marker='o', mfc='black', mec='black', ms=5.5, transform=ax.transAxes, clip_on=False, zorder=4)
    ax.plot([lx], [0.04], marker='o', mfc='white', mec='black', mew=0.8, ms=5.5, transform=ax.transAxes, clip_on=False, zorder=4)
    ax.text(lx + 0.05, 0.50, '2060', ha='left', va='center', fontsize=FS['legend'], color='black', transform=ax.transAxes)
    ax.text(lx + 0.05, 0.04, '2025', ha='left', va='center', fontsize=FS['legend'], color='black', transform=ax.transAxes)
    return lc, ld

def metric_delta(scen, col, src, baseline=None):
    df = src if baseline is None else src[src['baseline'] == baseline]
    S60 = df[(df['scenario'] == FULL[scen]) & (df['year'] == 2060)]
    X060 = df[(df['scenario'] == FULL['X00']) & (df['year'] == 2060)]
    vals = {}
    for key, g in S60.groupby(['k', 'beta_tier', 'SSP']):
        x0 = X060[(X060['k'] == key[0]) & (X060['beta_tier'] == key[1]) & (X060['SSP'] == key[2])].set_index('region')[col]
        d = (g.set_index('region')[col].reindex(CITY) - x0.reindex(CITY)).mean()
        vals[key] = d
    return vals[(1.0, 'central', 'SSP2')], min(vals.values()), max(vals.values())

def draw_metric(ax, col, src, title, unit, by_baseline=False):
    xs = ['X01', 'X10', 'X11']
    if not by_baseline:
        for i, s in enumerate(xs):
            cv, lo, hi = metric_delta(s, col, src)
            ax.bar(i, cv, 0.5, color=SCEN_COL[s], edgecolor='#555', lw=0.4, zorder=2)
            ebar_v(ax, i, cv, lo, hi)
    else:
        BLS = ['B1', 'B2', 'B3', 'B4']; w = 0.2
        for gi, s in enumerate(xs):
            for bi, B in enumerate(BLS):
                cv, lo, hi = metric_delta(s, col, src, baseline=B)
                x = gi + (bi - 1.5) * w
                ax.bar(x, cv, w, color=BL_COL[B], edgecolor='#555', lw=0.25, zorder=2)
                ebar_v(ax, x, cv, lo, hi, cap=1.2)
    ax.axhline(0, color='black', lw=0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([SCEN_DISP[s] for s in xs], fontsize=FS['tick'])
    ax.set_ylabel(f'{title}\n({unit})', fontsize=FS['label'], labelpad=1, color='black')
    ax.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(ax)

H1, H2, H3 = 48, 94, 50
FIG_W, FIG_H = 183, H1 + H2 + H3

def build():
    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM), dpi=300)
    sf1, sf2, sf3 = fig.subfigures(3, 1, height_ratios=[H1, H2, H3], hspace=0.0)

    axa = sf1.add_axes([0.065, 0.12, 0.245, 0.78]); draw_scatter(axa, BT, 'observed', 'pred_with_gamma', 'historical fit 2020–25', group_col='group')
    axb = sf1.add_axes([0.395, 0.12, 0.245, 0.78]); draw_scatter(axb, LO, 'observed', 'pred_loco', 'leave-one-city-out')
    axc = sf1.add_axes([0.745, 0.55, 0.240, 0.35]); draw_asc(axc)
    axd = sf1.add_axes([0.745, 0.11, 0.240, 0.35]); draw_gamma(axd)
    sf1.text(0.700, 0.725, 'Net segment\npreference (ASC)', rotation=90, va='center', ha='center', fontsize=FS['label'], color='black', linespacing=1.0)
    sf1.text(0.700, 0.285, 'Net city-size\npreference (γ$_r$)', rotation=90, va='center', ha='center', fontsize=FS['label'], color='black', linespacing=1.0)
    ptag(sf1, 0.012, 0.97, 'a'); ptag(sf1, 0.345, 0.97, 'b'); ptag(sf1, 0.658, 0.97, 'c'); ptag(sf1, 0.658, 0.50, 'd')

    X_BAR, W_BAR = 0.105, 0.145
    X_DMB, W_DMB = 0.330, 0.655
    TOP, BOT, GAP = 0.935, 0.305, 0.024
    RH = (TOP - BOT - 2 * GAP) / 3
    BOTS = [TOP - RH - i * (RH + GAP) for i in range(3)]
    for ri, scen in enumerate(SCEN):
        b = BOTS[ri]; show_x = (ri == 2)
        axL = sf2.add_axes([X_BAR, b, W_BAR, RH]); draw_classbar(axL, scen, show_x)
        axR = sf2.add_axes([X_DMB, b, W_DMB, RH]); draw_dumbbell(axR, scen, show_x)
        sf2.add_artist(Rectangle((0.050, b + RH * 0.04), 0.005, RH * 0.92, transform=sf2.transSubfigure,
                       facecolor=SCEN_COL[scen], edgecolor='none', clip_on=False))
        sf2.text(0.030, b + RH / 2, SCEN_LAB[scen], rotation=90, va='center', ha='center', fontsize=FS['scen'])

    axI = sf2.add_axes([0.065, 0.110, 0.385, 0.100]); draw_decomp_inset(axI)

    arrF = FancyArrowPatch((0.0525, BOTS[2] + RH * 0.04 - 0.004), (0.098, 0.162),
                           transform=sf2.transSubfigure, connectionstyle='angle,angleA=-90,angleB=0,rad=0',
                           arrowstyle='-|>', mutation_scale=8, lw=0.8, color='black', clip_on=False, zorder=10)
    sf2.add_artist(arrF)
    axLeg = sf2.add_axes([0.48, 0.062, 0.50, 0.135]); lc, ld = draw_row2_legend(axLeg, sf2)
    ptag(sf2, 0.012, 0.985, 'e'); ptag(sf2, 0.300, 0.985, 'f')

    gs = sf3.add_gridspec(2, 2, left=0.085, right=0.975, top=0.955, bottom=0.115, wspace=0.34, hspace=0.58)
    draw_metric(sf3.add_subplot(gs[0, 0]), 'mean_curb_mass_kg', AGG, 'Δ Curb mass', 'kg')
    draw_metric(sf3.add_subplot(gs[0, 1]), 'mean_battery_capacity_kwh', AGG, 'Δ Battery capacity', 'kWh')
    axi = sf3.add_subplot(gs[1, 0]); draw_metric(axi, 'mean_redundant_mass_kg', RD, 'Δ Redundant mass', 'kg', by_baseline=True)
    draw_metric(sf3.add_subplot(gs[1, 1]), 'mean_redundant_battery_kwh', RD, 'Δ Redundant battery', 'kWh', by_baseline=True)

    hBL = [Patch(fc=BL_COL[B], label=B) for B in ['B1', 'B2', 'B3', 'B4']]
    axi.legend(handles=hBL, loc='upper left', bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False,
               fontsize=FS['legend'], handletextpad=0.3, columnspacing=0.8, labelcolor='black')
    for t, x in [('g', 0.012), ('h', 0.505)]:
        ptag(sf3, x, 0.99, t)
    for t, x in [('i', 0.012), ('j', 0.505)]:
        sf3.text(x, 0.515, t, fontsize=FS['panel'], fontweight='bold', ha='left', va='top')
    return fig, {'sf2': sf2, 'lc': lc, 'ld': ld}

if __name__ == "__main__":
    fig, _ = build()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig2_quality_rebound.pdf", dpi=300)
    fig.savefig(FIG / "fig2_quality_rebound.png", dpi=300)
    print(f'exported fig2 -> {FIG}')
