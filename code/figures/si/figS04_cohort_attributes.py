import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (DATA, PARM, RAW, ENC, MM, FS, SEGMENTS, SEG_COL, clean, savefig3)

sys.stdout.reconfigure(encoding='utf-8')
LV = SEGMENTS
VINT = ['vhist'] + [str(y) for y in range(2020, 2026)]
VYR = {'vhist': 2019, **{str(y): y for y in range(2020, 2026)}}
XS = [VYR[v] for v in VINT]
logit = lambda p: np.log(p / (1 - p)); sig = lambda z: 1 / (1 + np.exp(-z))

Ccls = pd.read_csv(PARM / "capacity_by_segment_year.csv", encoding=ENC).set_index('vintage')
fLFP = pd.read_csv(PARM / "lfp_share_by_segment_year.csv", encoding=ENC).set_index('vintage')
rho = pd.read_csv(PARM / "battery_density_by_segment_year.csv", encoding=ENC).set_index('vintage')

sk = pd.read_csv(PARM / "cohort_skeleton.csv", encoding=ENC); sk['vintage'] = sk['vintage'].astype(str)
Cl = Ccls.reset_index().melt(id_vars='vintage', var_name='segment', value_name='Cc').dropna()
nat = sk[sk['region'] == 'National'].merge(Cl, on=['vintage', 'segment']); nat['NC'] = nat['stock_vehicles'] * nat['Cc']
Wnew = {}
for _, r in nat[nat['vintage'] == nat['obs_year'].astype(str)].iterrows():
    Wnew[(r['vintage'], r['segment'])] = r['NC']
for _, r in nat[(nat['vintage'] == 'vhist') & (nat['obs_year'] == 2019)].iterrows():
    Wnew[('vhist', r['segment'])] = r['NC']

anchorC = pd.read_csv(PARM / "anchor_capacity_by_year.csv", encoding=ENC).set_index('year')['mean_kwh']
nu = pd.read_csv(PARM / "capacity_alpha_calibration.csv", encoding=ENC).set_index('vintage')['alpha']
cap_fleet, cap_new = {}, {}
for v in VINT:
    t = VYR[v]
    d = nat[nat['obs_year'] == t]
    cap_fleet[v] = (d['stock_vehicles'] * d['Cc']).sum() / d['stock_vehicles'].sum()
    dn = d[d['vintage'] == str(t)]
    cap_new[v] = (dn['stock_vehicles'] * dn['Cc']).sum() / dn['stock_vehicles'].sum() if len(dn) else np.nan
capA = {v: float(anchorC[VYR[v]]) for v in VINT}
nuF = {v: float(nu[v]) for v in VINT}

_inst = pd.read_csv(PARM / "lfp_install_share_by_year.csv", encoding=ENC).set_index('year')['lfp_install_share']
TGT = {v: float(_inst[VYR[v]]) for v in VINT}
_smk = pd.read_csv(PARM / "modellib_lfp_by_year_segment.csv", encoding=ENC)
SMK = {(int(r.year), r.segment): (r.k + 0.5) / (r.n + 1) for r in _smk.itertuples()}

def solve_lam(sh, w, tg):
    L = np.array([logit(s) for s in sh]); w = np.array(w) / np.sum(w); lo, hi = -15.0, 15.0
    for _ in range(200):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if float((w * sig(L + m)).sum()) < tg else (lo, m)
    return (lo + hi) / 2

delta, lfp_model = {}, {}
for v in VINT:
    ys = 2020 if v == 'vhist' else VYR[v]
    av = [c for c in LV if (v, c) in Wnew and (ys, c) in SMK]
    delta[v] = solve_lam([SMK[(ys, c)] for c in av], [Wnew[(v, c)] for c in av], TGT[v])
    ws = sum(Wnew[(v, c)] for c in av)
    lfp_model[v] = sum(Wnew[(v, c)] * float(fLFP.loc[v, c]) for c in av) / ws

_den = pd.read_csv(PARM / "density_anchor_by_year.csv", encoding=ENC).set_index('year')['mean_density_whkg']
ROBS = {int(y): float(_den[y]) for y in _den.index}; ROBS['vhist'] = ROBS[2020]
_rl = pd.read_csv(PARM / "modellib_density_level_by_chem_year.csv", encoding=ENC)
RHOc = {}
for ch in ['LFP', 'NCM']:
    sub = _rl[_rl['chemistry'] == ch]
    RHOc[ch] = {(k if k == 'vhist' else int(k)): float(l) for k, l in zip(sub['key'], sub['level'])}
mu, dens_model = {}, {}
for v in VINT:
    key = v if v == 'vhist' else VYR[v]
    rL, rN = RHOc['LFP'][key], RHOc['NCM'][key]
    av = [c for c in LV if (v, c) in Wnew and pd.notna(fLFP.loc[v, c])]
    ws = sum(Wnew[(v, c)] for c in av); w = {c: Wnew[(v, c)] / ws for c in av}
    recon = {c: 1.0 / (float(fLFP.loc[v, c]) / rL + (1 - float(fLFP.loc[v, c])) / rN) for c in av}
    mu[v] = ROBS[key] * sum(w[c] / recon[c] for c in av)
    dens_model[v] = 1.0 / sum(w[c] / float(rho.loc[v, c]) for c in av)
densA = {v: ROBS[v if v == 'vhist' else VYR[v]] for v in VINT}

FIG_W, FIG_H = 183 * MM, 168 * MM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
gs = GridSpec(3, 2, figure=fig, left=0.078, right=0.908, top=0.975, bottom=0.058, wspace=0.30, hspace=0.12)
MS = 3.5; NU_COL = '#2D6A4F'; BLUE = '#5B608C'; WARM = '#C0694E'
MK = dict(marker='o', ms=MS, lw=1.2, markerfacecolor='white', markeredgewidth=0.7)

def seg_lines(ax, df, scale=1.0):
    dft = df.T
    for c in LV:
        if c in dft.index:
            s = dft.loc[c]
            ax.plot([VYR[k] for k in s.index], s.values * scale, color=SEG_COL[c], markeredgecolor=SEG_COL[c], **MK)

LX = -0.135

def base(ax, ylab, ylim, show_x, yt=None):
    ax.set_xticks(range(2019, 2026, 2)); ax.set_ylim(*ylim)
    if yt is not None:
        ax.set_yticks(yt)
    ax.set_xticklabels([str(y) for y in range(2019, 2026, 2)] if show_x else [], fontsize=FS['tick'])
    if show_x:
        ax.set_xlabel('Year', fontsize=FS['label'], labelpad=2)
    ax.set_ylabel(ylab, fontsize=FS['label'], labelpad=2); ax.yaxis.set_label_coords(LX, 0.5)
    ax.tick_params(labelsize=FS['tick'], length=2); ax.grid(ls='--', lw=0.4, alpha=0.25); ax.set_axisbelow(True); clean(ax)

def valid(ax, model, anchor, fac, ylab, faclab, fref, fylim, fticks, ylim, show_x, yt=None, newc=None):
    ax.plot(XS, [model[v] for v in VINT], color=BLUE, lw=1.4, zorder=3, label='Model (reconstructed)')
    if newc is not None:
        ax.plot(XS, [newc[v] for v in VINT], color=WARM, marker='s', ms=MS, lw=1.2, markerfacecolor='white',
                markeredgecolor=WARM, markeredgewidth=0.7, zorder=4, label='New-car mean')
    ax.plot(XS, [anchor[v] for v in VINT], ls='none', marker='o', ms=MS, markerfacecolor='white',
            markeredgecolor='black', markeredgewidth=0.9, zorder=6, label='Industry anchor')
    base(ax, ylab, ylim, show_x, yt=yt)
    ax2 = ax.twinx()
    ax2.plot(XS, [fac[v] for v in VINT], color=NU_COL, ls='--', marker='^', ms=MS, lw=1.2,
             markerfacecolor='white', markeredgecolor=NU_COL, markeredgewidth=0.7, label=faclab)
    if fref is not None:
        ax2.axhline(fref, color='#BBBBBB', lw=0.5, ls=':', zorder=0)
    ax2.set_ylim(*fylim); ax2.set_yticks(fticks); ax2.set_ylabel(faclab, fontsize=FS['label'], labelpad=2)
    ax2.tick_params(labelsize=FS['tick'], length=2); ax2.spines['top'].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=FS['legend'] - 1, frameon=False, loc='lower right',
              handlelength=1.2, handletextpad=0.35, labelspacing=0.25)

axL = fig.add_subplot(gs[0, 0]); seg_lines(axL, Ccls); base(axL, 'Battery capacity (kWh)', (0, 120), False)
seg_h = [Line2D([], [], color=SEG_COL[c], marker='o', ms=MS, lw=1.2, markerfacecolor='white',
                markeredgecolor=SEG_COL[c], markeredgewidth=0.7, label=c) for c in LV]
axL.legend(handles=seg_h, loc='lower right', ncol=3, frameon=False, fontsize=FS['legend'] - 1,
           handlelength=1.1, handletextpad=0.4, columnspacing=1.0, labelspacing=0.3)
valid(fig.add_subplot(gs[0, 1]), cap_fleet, capA, nuF, 'Battery capacity (kWh)', 'Scale factor ν',
      1.0, (0.4, 1.6), [0.5, 1.0, 1.5], (40, 68), False, yt=[40, 45, 50, 55, 60, 65], newc=cap_new)

axL = fig.add_subplot(gs[1, 0]); seg_lines(axL, fLFP, 100); base(axL, 'LFP share (%)', (0, 100), False)
valid(fig.add_subplot(gs[1, 1]), {v: lfp_model[v] * 100 for v in VINT}, {v: TGT[v] * 100 for v in VINT}, delta,
      'LFP share (%)', 'Log-odds offset δ', None, (-0.5, 2.5), [0, 1, 2], (0, 100), False, yt=[0, 20, 40, 60, 80, 100])

axL = fig.add_subplot(gs[2, 0]); seg_lines(axL, rho); base(axL, 'Pack density (Wh kg$^{-1}$)', (120, 180), True)
valid(fig.add_subplot(gs[2, 1]), dens_model, densA, mu, 'Pack density (Wh kg$^{-1}$)', 'Scale factor μ',
      1.0, (0.4, 1.6), [0.5, 1.0, 1.5], (135, 155), True, yt=[135, 140, 145, 150, 155])

main_idx = [0, 1, 3, 4, 6, 7]
for k, lab in zip(main_idx, ['a', 'b', 'c', 'd', 'e', 'f']):
    p = fig.axes[k].get_position()
    fig.text(p.x0 - 0.062, p.y1 + 0.010, lab, fontsize=FS['panel'], fontweight='bold', ha='left', va='top')

savefig3(fig, 'attr-combined')
print('cap ν:', {k: round(v, 2) for k, v in nuF.items()})
print('δ:', {k: round(v, 2) for k, v in delta.items()}, '| μ:', {k: round(v, 3) for k, v in mu.items()})
