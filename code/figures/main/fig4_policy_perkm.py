from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Rectangle, Circle
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parents[3]/'data'/'processed'/'fig4'; ENC = 'utf-8-sig'; MM = 1/25.4
_TAG = ''
plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.7; plt.rcParams['hatch.linewidth'] = 0.45
plt.rcParams['xtick.major.width'] = 0.5; plt.rcParams['ytick.major.width'] = 0.5
FS = {'panel': 9, 'title': 7.0, 'lab': 6.2, 'leg': 5.7, 'tick': 5.2, 'an': 5.6}

Z = [20, 23, 25, 28, 30]
ZCOL = [f'coverage_z{z}' for z in Z]
MAIN = 25; MI = Z.index(MAIN)
REG = ['Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
EN = {r: r for r in REG}
C_UP, C_FRZ = '#B4472F', '#3B6B9A'
C_INC, C_TEC, C_INT = '#8FA2D6', '#D9805E', '#BDBDBD'
C_X11 = '#2E8B57'; C_HATCH = '#9AA0A6'; C_REF = '#C8893A'
YLO, YHI = -20, 100
LAB_X00, LAB_X11 = 'Fixed vehicle choice', 'Fleet upsizing'

df = pd.read_csv(D/'reference_coverage_no_policy_by_year.csv', encoding=ENC)
df = df[df['year'] == 2060]
def cov(cat, reg): return df[(df['category'] == cat) & (df['region'] == reg)][ZCOL].iloc[0].to_numpy(float)

fleet = pd.read_csv(D/'reference_perkm_no_policy_by_combo_year.csv', encoding=ENC)
fleet = fleet[fleet['year'] == 2060]
def pk(sc, reg): return fleet[(fleet['scenario'] == sc) & (fleet['region'] == reg)]['perkm'].values

_FCOL = list(fleet.columns)
def pkctr(sc, reg):
    s = fleet[(fleet['scenario'] == sc) & (fleet['region'] == reg) &
              (fleet[_FCOL[4]] == 'S1') & (fleet[_FCOL[5]] == 'mid') & (fleet[_FCOL[6]] == 'mid') &
              (fleet['SSP'] == ('SSP2' if sc != 'X00_neither' else '-'))]['perkm'].values
    return float(s[0]) if len(s) else np.nan

fig = plt.figure(figsize=(178*MM, 232*MM)); fig.patch.set_facecolor('white')
FIGW_MM, FIGH_MM = 178.0, 232.0; RATIO = FIGH_MM/FIGW_MM
Ty = lambda y: 0.615 + 0.385*y; Th = lambda h: 0.385*h
BX0, BX1 = 0.355, 0.985; bcw = (BX1-BX0)/4
ROWY = [0.545, 0.150]; rh = 0.330
AX_BOT, AX_TOP = ROWY[1], ROWY[0]+rh

axA = fig.add_axes([0.065, Ty(AX_BOT), 0.205, Th(AX_TOP-AX_BOT)])
xb = np.arange(len(REG)); bw = 0.34
for i, (sc, col) in enumerate([('X00_neither', C_FRZ), ('X11_both', C_UP)]):
    pos = xb+(i-0.5)*bw
    axA.boxplot([pk(sc, r) for r in REG], positions=pos, widths=bw*0.8,
                patch_artist=True, showfliers=False, showmeans=False, medianprops=dict(color='black', lw=0.5),
                whiskerprops=dict(color=col, lw=0.45), capprops=dict(color=col, lw=0.45),
                boxprops=dict(facecolor=col, alpha=0.78, edgecolor=col, lw=0.45))
    axA.scatter(pos, [pkctr(sc, r) for r in REG], marker='o', facecolor='white',
                edgecolor='#222', linewidth=0.4, s=7, zorder=5)
axA.axhline(MAIN, color=C_REF, lw=0.8, ls='--')
axA.text(-0.5, MAIN-1.5, 'Main reference line', fontsize=FS['an'], color=C_REF, ha='left', va='top')
axA.set_xlim(-0.6, len(REG)-0.4); axA.set_ylim(15, 52)
axA.set_xticks(xb); axA.set_xticklabels([EN[r] for r in REG], fontsize=FS['tick'], rotation=35, ha='right')
axA.set_yticks([20, 30, 40, 50]); axA.tick_params(labelsize=FS['tick'], length=2)
axA.set_ylabel('Fleet per-km carbon (gCO$_2$ km$^{-1}$)', fontsize=FS['lab'])
for s in ['top', 'right']: axA.spines[s].set_visible(False)
axA.legend(handles=[Patch(fc=C_FRZ, alpha=0.78, label=LAB_X00), Patch(fc=C_UP, alpha=0.78, label=LAB_X11),
                    Line2D([], [], color='black', lw=0.8, label='Median'),
                    Line2D([], [], marker='o', mfc='white', mec='#222', mew=0.4, ls='none', ms=2.6, label='Central')],
           loc='lower right', fontsize=FS['leg'], frameon=False, handlelength=1.0, handletextpad=0.4,
           labelspacing=0.3, borderaxespad=0.4)

xs = np.arange(len(Z))
for i, reg in enumerate(REG):
    r, c = divmod(i, 4)
    ax = fig.add_axes([BX0+bcw*c+0.016, Ty(ROWY[r]), bcw-0.028, Th(rh)])
    x00, x10, x01, x11 = cov('X00_neither', reg), cov('X10_income_only', reg), cov('X01_cost_only', reg), cov('X11_both', reg)
    drop = x00 - x11; inc = x00 - x10; tec = x00 - x01; inter = drop - inc - tec
    ax.bar(xs, x00, 0.90, color='none', edgecolor=C_HATCH, lw=0.45, hatch='////', zorder=0)
    pos = np.zeros(len(Z)); neg = np.zeros(len(Z))
    for val, col in [(inc, C_INC), (tec, C_TEC), (inter, C_INT)]:
        base = np.where(val >= 0, pos, neg)
        ax.bar(xs, val, 0.58, bottom=base, color=col, edgecolor='white', lw=0.3, zorder=2)
        pos = pos + np.where(val >= 0, val, 0); neg = neg + np.where(val < 0, val, 0)
    ax.plot([MI, MI], [YLO, 96], color=C_REF, lw=0.8, ls='--', zorder=1)
    ax.plot(xs-0.14, drop, '-', color='#2b2b2b', lw=0.8, marker='o', ms=2.0, zorder=5)
    ax.plot(xs+0.14, x11, '--', color=C_X11, lw=0.8, marker='D', ms=2.2, zorder=5)
    ax.axhline(0, color='#888', lw=0.5, zorder=1)
    ax.set_title(EN[reg], fontsize=FS['title'], pad=3.5, fontweight='bold')
    ax.set_xlim(-0.6, len(Z)-0.4); ax.set_ylim(YLO, YHI)
    ax.set_xticks(xs); ax.set_xticklabels(Z if r == 1 else [], fontsize=FS['tick'])
    ax.set_yticks([0, 50, 100]); ax.tick_params(labelsize=FS['tick'], length=2)
    if c != 0: ax.set_yticklabels([])
    else: ax.set_ylabel('Scenario coverage\n& its drop (%)', fontsize=FS['lab'], linespacing=0.95)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
fig.text(BX0+bcw*1.5, Ty(0.075), 'Life-cycle carbon reference line (gCO$_2$ km$^{-1}$)',
         fontsize=FS['lab'], ha='center', va='bottom')

axL = fig.add_axes([BX0+bcw*3+0.016, Ty(ROWY[1]), bcw-0.005, Th(rh)]); axL.set_xlim(0, 1); axL.set_ylim(0, 1); axL.axis('off')
GW = 0.14; TX = 0.19
def g_box(x, y, fc, hatch=None):
    axL.add_patch(Rectangle((x, y-0.017), GW, 0.034, facecolor=('none' if hatch else fc),
                            edgecolor=(C_HATCH if hatch else 'white'), lw=0.4, hatch=hatch, clip_on=False))
def g_line(x, y, color, ls, mk):
    axL.plot([x, x+GW], [y, y], color=color, ls=ls, lw=0.9, clip_on=False)
    if mk: axL.plot([x+GW/2], [y], marker=mk, color=color, ms=2.3, clip_on=False)
def g_txt(x, y, s, bold=False):
    axL.text(x, y, s, ha='left', va='center', fontsize=FS['leg'], clip_on=False,
             fontweight=('bold' if bold else 'normal'))
def g_sym(x, y, s): axL.text(x, y, s, ha='center', va='center', fontsize=FS['leg'], clip_on=False)

g_txt(0.00, 0.975, 'Coverage', bold=True)
g_box(0.00, 0.905, 'none', hatch='////'); g_txt(TX, 0.905, 'Fixed vehicle choice')
g_line(0.00, 0.840, C_X11, (0, (2.0, 1.6)), 'D'); g_txt(TX, 0.840, 'Fleet upsizing')
axL.plot([0.0, 0.96], [0.795, 0.795], color='#888', lw=0.5, clip_on=False)

g_txt(0.00, 0.745, 'Coverage drop', bold=True)
g_box(0.00, 0.675, C_INC); g_txt(TX, 0.675, 'Income-growth effect')
g_box(0.00, 0.610, C_TEC); g_txt(TX, 0.610, 'Cost-decline effect')
g_box(0.00, 0.545, C_INT); g_txt(TX, 0.545, 'Interaction effect')
g_line(0.00, 0.480, '#2b2b2b', '-', 'o'); g_txt(TX, 0.480, 'Total coverage drop')

g_line(0.00, 0.405, C_REF, '--', None); g_txt(TX, 0.405, 'Main reference line')

axL.plot([0.0, 0.96], [0.345, 0.345], color='#ccc', lw=0.4, clip_on=False)
yr1 = 0.255
g_box(0.00, yr1, C_INC); g_sym(0.195, yr1, '+'); g_box(0.25, yr1, C_TEC); g_sym(0.445, yr1, '+')
g_box(0.50, yr1, C_INT); g_sym(0.695, yr1, '='); g_line(0.75, yr1, '#2b2b2b', '-', 'o')
yr2 = 0.14
g_box(0.00, yr2, 'none', hatch='////'); g_sym(0.195, yr2, '−'); g_line(0.25, yr2, '#2b2b2b', '-', 'o')
g_sym(0.47, yr2, '='); g_line(0.53, yr2, C_X11, (0, (2.0, 1.6)), 'D')

fig.text(0.026, Ty(AX_TOP+0.05), 'a', fontsize=FS['panel'], fontweight='bold', va='top')
fig.text(0.335, Ty(AX_TOP+0.05), 'b', fontsize=FS['panel'], fontweight='bold', va='top')

import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch
Zc = [20, 23, 25, 28, 30]; ZCc = [f'coverage_z{z}' for z in Zc]; MIc = Zc.index(25)
cnp = pd.read_csv(D/'reference_coverage_no_policy_by_year.csv', encoding=ENC); cnp = cnp[cnp['year'] == 2060]
def cnprow(cat, reg): return cnp[(cnp['category'] == cat) & (cnp['region'] == reg)][ZCc].iloc[0].to_numpy(float)

GROUPS = [('No policy', [('Fixed', ('np', 'X00_neither')), ('Upsizing', ('np', 'X11_both'))]),
          ('Progressive tax', [('Len.', ('A', 3.)), ('Mod.', ('A', 6.)), ('Strict', ('A', 10.))]),
          ('Fixed-amount tax', [('Len.', ('F', 10.)), ('Mod.', ('F', 40.)), ('Strict', ('F', 80.))]),
          ('Right-sizing standard', [('Len.', ('B', 0.5)), ('Mod.', ('B', 0.25)), ('Strict', ('B', 0.))]),
          ('Combined', [('Len.', ('AB', 0.5, 3.)), ('Mod.', ('AB', 0.25, 6.)), ('Strict', ('AB', 0., 10.))])]
PITCH, BG = 1.0, 1.5
cols = []; spans = []; _x = 0.0
for gname, tiers in GROUPS:
    xs0 = []
    for tl, ky in tiers: cols.append((_x, tl, ky)); xs0.append(_x); _x += PITCH
    spans.append((gname, xs0[0], xs0[-1])); _x = xs0[-1]+BG
centers = [(a+b)/2 for _, a, b in spans]; seps = [(spans[i][2]+spans[i+1][1])/2 for i in range(len(spans)-1)]
nrow = len(REG); FL = cols[0][0]-0.5; FR = cols[-1][0]+0.5
FTOP = nrow-0.5
yTB, hTB = FTOP+0.10, 0.05
yTL = FTOP+0.33
yGB, hGB = FTOP+0.52, 0.075
yGL = FTOP+0.80
HDR_FS = FS['leg']
cYLO, cYHI = -0.85, FTOP+1.05
XLO, XHI = FL, FR+0.1

HBX0, HH, HY = 0.065, 0.235, 0.390
ylim_h = cYHI-cYLO; xlim_w = XHI-XLO
ux = HH*RATIO/ylim_h; uy = HH/ylim_h
Wbox = xlim_w*ux
def fx(dx): return HBX0 + (dx-XLO)*ux
def fy(dy): return HY + (dy-cYLO)*uy
FRM_R = fx(FR)

axD = fig.add_axes([HBX0, HY, Wbox, HH]); axD.set_aspect('equal', adjustable='box', anchor='W')
axD.set_xlim(XLO, XHI); axD.set_ylim(cYLO, cYHI)
axD.add_patch(Rectangle((FL, -0.5), FR-FL, nrow, fill=False, edgecolor='black', lw=1.0, zorder=1))
for sx in seps: axD.plot([sx, sx], [-0.5, nrow-0.5], color='#555', lw=0.7, ls=(0, (3, 2)), zorder=1.5)
bounds = [FL]+seps+[FR]
for (gn, x0, x1), cc, bl, br in zip(spans, centers, bounds[:-1], bounds[1:]):
    axD.add_patch(Rectangle((bl+0.09, yGB), (br-bl)-0.18, hGB, facecolor='black', edgecolor='none', zorder=3))
    axD.text(cc, yGL, gn, ha='center', va='center', fontsize=HDR_FS)
for xc, tl, ky in cols:
    axD.add_patch(Rectangle((xc-0.40, yTB), 0.80, hTB, facecolor='#333', edgecolor='none', zorder=3))
    axD.text(xc, yTL, tl, ha='center', va='center', fontsize=HDR_FS)

Apk = pd.read_csv(D/'weight_tax_perkm_by_year.csv', encoding=ENC)
Fpk = pd.read_csv(D/'fixed_tax_perkm_by_year.csv', encoding=ENC)
Bpk = pd.read_csv(D/'capacity_standard_perkm_by_year.csv', encoding=ENC)
ABpk = pd.read_csv(D/'combined_perkm_by_year.csv', encoding=ENC)
def _p1(dfp, reg, **q):
    s = dfp[(dfp['region'] == reg) & (dfp['year'] == 2060) & (dfp['scenario'] == 'X11_both')]
    for k, v in q.items(): s = s[s[k] == v]
    r = s.iloc[0]; return float(r['perkm_min']), float(r['central']), float(r['perkm_max']), float(r['meet_rate_25'])
def cellval(reg, ky):
    if ky[0] == 'np':
        a = pk(ky[1], reg); return float(a.min()), pkctr(ky[1], reg), float(a.max()), 100*float(np.mean(a <= 25))
    if ky[0] == 'A':  return _p1(Apk, reg, version='strong', tau=ky[1])
    if ky[0] == 'F':  return _p1(Fpk, reg, kappa_2026=ky[1])
    if ky[0] == 'B':  return _p1(Bpk, reg, baseline='B3', m=ky[1])
    return _p1(ABpk, reg, baseline='B3', m=ky[1], tau=ky[2])
_allmax = max(cellval(reg, ky)[2] for reg in REG for _, _, ky in cols)
def rpk(v): return v/_allmax*0.42
cmapG = plt.cm.Greens
for ri_, reg in enumerate(REG):
    y = nrow-1-ri_
    for xc, tl, ky in cols:
        mn, me, mx, cvr = cellval(reg, ky)
        axD.add_patch(FancyBboxPatch((xc-0.42, y-0.42), 0.84, 0.84, boxstyle='round,pad=0,rounding_size=0.16',
                                     facecolor=cmapG(cvr/100.0), edgecolor='#b0b0b0', lw=0.3, zorder=1.8))
        for val, ls, lw in [(mx, (0, (2.5, 1.3)), 0.55), (me, '-', 0.85), (mn, (0, (1, 1.1)), 0.55)]:
            axD.add_patch(Circle((xc, y), rpk(val), fill=False, edgecolor='black', lw=lw, ls=ls, zorder=3))
axD.set_yticks(range(nrow)); axD.set_yticklabels([EN[r] for r in REG][::-1], fontsize=FS['tick'])
axD.set_xticks([]); axD.tick_params(length=0)
for s in axD.spines.values(): s.set_visible(False)

CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
CLS_COL = {'A00': '#BBBBBB', 'A0': '#F0D29A', 'A': '#E8B877', 'B': '#E0995E', 'C': '#C9703F', 'D': '#9E4B2E'}
Arate = pd.read_csv(D/'weight_tax_rate_by_year.csv', encoding=ENC); Arate = Arate[(Arate['version'] == 'strong') & (Arate['year'] == 2060)]
Frate = pd.read_csv(D/'fixed_tax_rate_by_year.csv', encoding=ENC); Frate = Frate[(Frate['scenario'] == 'X11_both') & (Frate['year'] == 2060)]
Bcut = pd.read_csv(D/'capacity_standard_by_segment_m.csv', encoding=ENC); Bcut = Bcut[(Bcut['baseline'] == 'B3') & (Bcut['year'] == 2060)]
ABd = pd.read_csv(D/'combined_by_segment_m_tau.csv', encoding=ENC); ABd = ABd[(ABd['baseline'] == 'B3') & (ABd['year'] == 2060)]
_capbase = {c: float(Bcut[(Bcut['m'] == 2.0) & (Bcut['segment'] == c)]['capacity_B'].iloc[0]) for c in CLS}

_AHAS = 'effective_taxable_price_pct' in Arate.columns; _ACOL = 'effective_taxable_price_pct' if _AHAS else 'effective_price_pct'; _AMUL = 1.0 if _AHAS else 1.13
_FHAS = 'share_of_taxable_price_pct' in Frate.columns; _FCOL = 'share_of_taxable_price_pct' if _FHAS else 'share_of_price_pct'; _FMUL = 1.0 if _FHAS else 1.13
def _Atax(c): return [float(Arate[(Arate['tau'] == t) & (Arate['segment'] == c)][_ACOL].iloc[0])*_AMUL for t in (3., 6., 10.)]
def _Ftax(c): return [float(Frate[(Frate['kappa_2026'] == k) & (Frate['segment'] == c)][_FCOL].iloc[0])*_FMUL for k in (10., 40., 80.)]
def _Bcut(c): return [_capbase[c]-float(Bcut[(Bcut['m'] == m) & (Bcut['segment'] == c)]['capacity_B'].iloc[0]) for m in (0.5, 0.25, 0.)]
def _ABtax(c): return [float(ABd[(ABd['m'] == m) & (ABd['tau'] == t) & (ABd['segment'] == c)]['effective_taxable_price_pct'].iloc[0]) for m, t in ((0.5, 3.), (0.25, 6.), (0., 10.))]
def _ABcut(c): return [_capbase[c]-float(ABd[(ABd['m'] == m) & (ABd['tau'] == t) & (ABd['segment'] == c)]['capacity_B'].iloc[0]) for m, t in ((0.5, 3.), (0.25, 6.), (0., 10.))]
TIER3 = ['Lax', 'Mod.', 'Strict']
def _dots(ax, getter, mk, ylim, yticks, dx=0.0):
    for c in CLS:
        ax.scatter([0+dx, 1+dx, 2+dx], getter(c), s=9, marker=mk, color=CLS_COL[c], edgecolors='#333', linewidths=0.22, zorder=3, clip_on=False)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(*ylim); ax.set_yticks(yticks)
    ax.tick_params(labelsize=FS['tick'], length=1.6)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)

NAN_R = BX0+bcw*4-0.012
FRM_B = fy(-0.5); GBAR_TOP = fy(yGB+hGB)
SPW = 0.112; SPX = [NAN_R-2*SPW-0.022, NAN_R-SPW]; _GR = 0.032
SPH = (GBAR_TOP-FRM_B-_GR)/2
SPY = [FRM_B+SPH+_GR, FRM_B]

PD = pd.read_csv(D/'vehicle_side_dperkm_by_year.csv', encoding=ENC)
PD = PD[PD['year'] >= 2026]
DPOL = [('Progressive tax', 'weight_progressive_tax', '#3C5488'),
        ('Fixed-amount tax', 'fixed_amount_tax', '#2E8B8B'),
        ('Right-sizing standard', 'capacity_standard', '#E0995E'),
        ('Combined', 'combined', '#B4472F')]
def _shade(col, f): rgb = np.array(mcolors.to_rgb(col)); return tuple(rgb*f + (1-f))
TIERS_D = ['Lax', 'Moderate', 'Strict']; TSHADE = {'Lax': 0.42, 'Moderate': 0.70, 'Strict': 1.0}
TLAB = {'Lax': 'Len.', 'Moderate': 'Mod.', 'Strict': 'Strict'}
GYMAX = float(PD['dperkm_81max'].max()) * 1.05
for si, (pn, pol, col) in enumerate(DPOL):
    r, c = divmod(si, 2)
    ax = fig.add_axes([SPX[c], SPY[r], SPW, SPH])
    d = PD[PD['policy'] == pol]; ymax = 0.0
    for t in TIERS_D:
        s = d[d['tier'] == t].sort_values('year'); sc = _shade(col, TSHADE[t])
        ax.fill_between(s['year'], s['dperkm_81min'], s['dperkm_81max'], color=sc, alpha=0.16, lw=0, zorder=2)
        ax.plot(s['year'], s['dperkm_central'], '-', color=sc, lw=1.1, zorder=4)
        ymax = max(ymax, float(s['dperkm_81max'].max()))
    ax.set_xlim(2025, 2060); ax.set_ylim(0, GYMAX)
    ax.set_xticks([2030, 2045, 2060]); ax.set_xticklabels(['2030', '2045', '2060'] if r == 1 else [], fontsize=FS['tick'])
    ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.tick_params(labelsize=FS['tick'], length=1.6, labelleft=(c == 0))
    ax.set_title(pn, fontsize=FS['leg']-0.2, pad=3.0)
    for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
    ax.grid(axis='y', ls='--', lw=0.3, alpha=0.25); ax.set_axisbelow(True)
    if si == 0:
        for ti, t in enumerate(TIERS_D):
            yy = 0.93 - ti*0.135; sc = _shade(col, TSHADE[t])
            ax.plot([0.60, 0.70], [yy, yy], transform=ax.transAxes, color=sc, lw=1.4, clip_on=True, zorder=8)
            ax.text(0.74, yy, TLAB[t], transform=ax.transAxes, fontsize=FS['leg'], va='center', zorder=8)
fig.text(SPX[0]-0.040, (SPY[1]+SPY[0]+SPH)/2, 'Per-km carbon reduction vs no policy\n(gCO$_2$ km$^{-1}$)',
         fontsize=FS['leg'], rotation=90, va='center', ha='center')
for _xc in [SPX[0]+SPW/2, SPX[1]+SPW/2]:
    fig.text(_xc, SPY[1]-0.028, 'Year', fontsize=FS['leg'], ha='center', va='top')

_ppd = HH*(FIGH_MM/25.4*72)/(cYHI-cYLO)
def _sleg(v): return np.pi*(rpk(v)*_ppd)**2
YNUM = 0.358

axRS = fig.add_axes([0.0691, 0.3543, 0.2150, 0.0340]); axRS.set_xlim(0, 1); axRS.set_ylim(0, 1); axRS.axis('off')
_num_iy = (YNUM-0.3543)/0.0340
for xx, vv in zip([0.12, 0.50, 0.88], [20, 30, 40]):
    axRS.scatter(xx, 0.56, s=_sleg(vv), facecolors='none', edgecolors='black', lw=0.7)
    axRS.text(xx, _num_iy, f'{vv}', ha='center', va='center', fontsize=FS['leg'])
_t_carbon = fig.text(0.0849, 0.3867, 'Fleet life-cycle carbon (gCO$_2$ km$^{-1}$)', fontsize=FS['leg'], ha='left', va='center')

axLS = fig.add_axes([0.3107, 0.3576, 0.1000, 0.0340]); axLS.set_xlim(0, 1); axLS.set_ylim(0, 1); axLS.axis('off')
for iy, ls, lw, lab in [(0.18, (0, (1, 1.1)), 0.55, 'Min'), (0.50, (0, (2.5, 1.3)), 0.55, 'Max'), (0.82, '-', 0.85, 'Central')]:
    axLS.plot([0.0, 0.40], [iy, iy], color='black', ls=ls, lw=lw)
    axLS.text(0.47, iy, lab, ha='left', va='center', fontsize=FS['leg'])

cbx_ = fig.add_axes([0.4114, 0.3810, 0.2050, 0.0090])
mpl.colorbar.ColorbarBase(cbx_, cmap=cmapG, norm=mpl.colors.Normalize(0, 100), orientation='horizontal').set_ticks([0, 50, 100])
cbx_.tick_params(labelsize=FS['leg']-1.0, length=1.5)
_t_cbar = fig.text(0.5154, YNUM, 'Coverage below main reference line (%)', fontsize=FS['leg'], ha='center', va='center')

cA = pd.read_csv(D/'weight_tax_coverage_by_year.csv', encoding=ENC)
cF = pd.read_csv(D/'fixed_tax_coverage_by_year.csv', encoding=ENC)
cB = pd.read_csv(D/'capacity_standard_coverage_by_year.csv', encoding=ENC)
cAB = pd.read_csv(D/'combined_coverage_by_year.csv', encoding=ENC)
def prow(dfp, reg, **q):
    s = dfp[(dfp['region'] == reg) & (dfp['year'] == 2060) & (dfp['scenario'] == 'X11_both')]
    for k, v in q.items(): s = s[s[k] == v]
    return s[ZCc].iloc[0].to_numpy(float)
def tiersA(reg): return [prow(cA, reg, version='strong', tau=t) for t in (3., 6., 10.)]
def tiersF(reg): return [prow(cF, reg, kappa_2026=k) for k in (10., 40., 80.)]
def tiersB(reg): return [prow(cB, reg, baseline='B3', m=m) for m in (0.5, 0.25, 0.)]
def tiersAB(reg): return [prow(cAB, reg, baseline='B3', m=m, tau=t) for m, t in ((0.5, 3.), (0.25, 6.), (0., 10.))]
POLC = [('Progressive tax', '#3C5488', tiersA), ('Fixed-amount tax', '#2E8B8B', tiersF),
        ('Right-sizing standard', '#E0995E', tiersB), ('Combined', '#B4472F', tiersAB)]
CPT = {'X00': '#8A8F96', 'X11': '#222'}
def _shade(col, t):
    rgb = np.array(mcolors.to_rgb(col)); return tuple(1-(1-rgb)*t)
ETIER_T = [0.40, 0.68, 1.0]

DX0, DX1 = 0.065, 0.64; DTB = 0.313; dh = 0.026; dg = 0.006
nz = len(Zc)
GLN = 6
gspan = 0.76
gx = np.linspace(-gspan/2, gspan/2, GLN)
CAPW = (gx[1]-gx[0])*0.28
for i, reg in enumerate(REG):
    sy = DTB - i*(dh+dg)
    ax = fig.add_axes([DX0, sy, DX1-DX0, dh])
    TT = [gf(reg) for _, _, gf in POLC]; x00 = cnprow('X00_neither', reg); x11 = cnprow('X11_both', reg)
    ax.axhline(0, color='#bbb', lw=0.4, zorder=0.5)
    for zi in range(nz):
        if zi < nz-1: ax.plot([zi+0.5, zi+0.5], [-14, 106], color='#333', lw=0.5, ls=(0, (2.2, 1.8)), zorder=0.5)
        ax.plot(zi+gx[0], x00[zi], marker='o', ms=2.3, color=CPT['X00'], zorder=11, clip_on=False)
        ax.plot(zi+gx[1], x11[zi], marker='D', ms=2.2, color=CPT['X11'], zorder=10, clip_on=False)
        for pi, (pn, col, gf) in enumerate(POLC):
            vals = [TT[pi][0][zi], TT[pi][1][zi], TT[pi][2][zi]]
            xc = zi+gx[2+pi]
            ax.plot([xc, xc], [min(vals), max(vals)], color=col, lw=0.55, alpha=0.55, zorder=2)
            for v, t in zip(vals, ETIER_T):
                ax.plot([xc-CAPW, xc+CAPW], [v, v], color=_shade(col, t), lw=0.9, zorder=3, solid_capstyle='butt')
    ax.set_xlim(-0.6, nz-0.4); ax.set_ylim(-14, 106)
    ax.set_yticks([0, 100]); ax.set_yticklabels(['0', '100'], fontsize=FS['tick'])
    ax.tick_params(labelsize=FS['tick'], length=1.3)
    ax.set_xticks(range(nz)); ax.set_xticklabels(Zc if i == nrow-1 else [], fontsize=FS['tick'])
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    ax.text(0.015, 0.95, EN[reg], transform=ax.transAxes, ha='left', va='top', fontsize=FS['tick'])
fig.text((DX0+DX1)/2, DTB-7*(dh+dg)+0.002, 'Life-cycle carbon reference line (gCO$_2$ km$^{-1}$)', fontsize=FS['lab'], ha='center', va='bottom')
fig.text(0.030, DTB-3.5*(dh+dg)+dh/2, 'Scenario coverage (%)', rotation=90, ha='center', va='center', fontsize=FS['lab'])

axLe = fig.add_axes([DX0, 0.035, DX1-DX0, 0.054]); axLe.set_xlim(0, 1); axLe.set_ylim(0, 1); axLe.axis('off')

_bx, _cw = 0.035, 0.018
axLe.plot([_bx, _bx], [0.30, 0.80], color='#999', lw=0.55)
for yy, t in zip([0.30, 0.55, 0.80], ETIER_T):
    axLe.plot([_bx-_cw, _bx+_cw], [yy, yy], color=_shade('#555', t), lw=1.0)
axLe.text(_bx, 0.95, 'Strict', ha='center', va='center', fontsize=FS['leg'])
axLe.text(_bx+_cw+0.012, 0.55, 'Mod.', ha='left', va='center', fontsize=FS['leg'])
axLe.text(_bx, 0.15, 'Len.', ha='center', va='center', fontsize=FS['leg'])

for (pn, col, _), sn, _px in zip(POLC, ['Progressive tax', 'Fixed-amount tax', 'Right-sizing standard', 'Combined'], [0.18, 0.37, 0.59, 0.84]):
    axLe.plot([_px, _px+0.035], [0.70, 0.70], color=col, lw=1.8)
    axLe.text(_px+0.046, 0.70, sn, fontsize=FS['leg'], va='center')

axLe.scatter(0.20, 0.33, marker='o', s=12, color=CPT['X00']); axLe.text(0.225, 0.33, 'Fixed vehicle choice', fontsize=FS['leg'], va='center')
axLe.scatter(0.57, 0.33, marker='D', s=12, color=CPT['X11']); axLe.text(0.595, 0.33, 'Fleet upsizing', fontsize=FS['leg'], va='center')

from matplotlib.patches import Wedge
Bdon = pd.read_csv(D/'capacity_standard_perkm_by_year.csv', encoding=ENC)
Bdon = Bdon[(Bdon['baseline'] == 'B3') & (Bdon['year'] == 2060)]
def _pmd(sc, m, reg): return float(Bdon[(Bdon['scenario'] == sc) & (Bdon['m'] == m) & (Bdon['region'] == reg)]['perkm_mean'].iloc[0])
def _exf(reg, m):
    F = _pmd('X00_neither', 2.0, reg); U = _pmd('X11_both', 2.0, reg)
    ex = F-_pmd('X00_neither', m, reg); tot = U-_pmd('X11_both', m, reg)
    return ex/tot if tot > 1e-6 else np.nan
C_EXIST, C_NEW = '#3E6D94', '#E3A06A'
DON_RINGS = [(0.5, 0.45, 0.19), (0.25, 0.70, 0.19), (0.0, 0.95, 0.19)]
def draw_nested(ax, exfs, lab=True):
    for (m, r_out, w), exf in zip(DON_RINGS, exfs):
        a = (0.5 if np.isnan(exf) else exf)*360
        ax.add_patch(Wedge((0, 0), r_out, 90-a, 90, width=w, facecolor=C_EXIST, edgecolor='white', lw=0.4, zorder=3))
        ax.add_patch(Wedge((0, 0), r_out, 90, 90+(360-a), width=w, facecolor=C_NEW, edgecolor='white', lw=0.4, zorder=3))
        if lab and not np.isnan(exf):
            import matplotlib.patheffects as _pe
            th = np.radians(90-a/2); rr = r_out-w/2
            ax.text(rr*np.cos(th), rr*np.sin(th), f'{exf*100:.0f}', ha='center', va='center',
                    fontsize=6.2, color='black', fontweight='bold', zorder=5,
                    path_effects=[_pe.withStroke(linewidth=1.4, foreground='white')])
    ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06); ax.set_aspect('equal'); ax.axis('off')

FX0, FX1, FY0, FY1 = 0.655, 0.998, 0.015, 0.335
_cw, _ch = (FX1-FX0)/3, (FY1-FY0)/3; _dw, _dh = 0.100, 0.078
for i, reg in enumerate(REG):
    r, c = divmod(i, 3)
    cx = FX0+_cw*(c+0.5); cy = FY1-_ch*(r+0.5)
    axdo = fig.add_axes([cx-_dw/2, cy-_dh/2, _dw, _dh])
    draw_nested(axdo, [_exf(reg, m) for m, _, _ in DON_RINGS])
    fig.text(cx, cy+_dh/2+0.000, EN[reg], ha='center', va='bottom', fontsize=6.4)

cxs = FX0+_cw*1.5; cys = FY1-_ch*2.5
axsm = fig.add_axes([cxs-_dw/2, cys-_dh/2, _dw, _dh])
draw_nested(axsm, [0.45, 0.45, 0.45], lab=False)
for (m, r_out, w), tl in zip(DON_RINGS, ['Len.', 'Mod.', 'Strict']):
    rr = r_out-w/2
    axsm.annotate(tl, xy=(rr, 0.0), xytext=(1.25, {0.5: -0.62, 0.25: 0.02, 0.0: 0.66}[m]),
                  ha='left', va='center', fontsize=FS['leg'],
                  arrowprops=dict(arrowstyle='-', lw=0.4, color='#888', shrinkA=0, shrinkB=1))
axsm.set_xlim(-1.06, 2.5)
fig.text(cxs, cys+0.036, 'Policy tier', ha='center', va='bottom', fontsize=FS['leg'])
cxc = FX0+_cw*2.5
axcl = fig.add_axes([cxc-_cw*0.48, FY0+0.018, _cw*0.96, _ch*0.9]); axcl.set_xlim(0, 1); axcl.set_ylim(0, 1); axcl.axis('off')
axcl.add_patch(Rectangle((0.02, 0.60), 0.15, 0.16, facecolor=C_EXIST, edgecolor='none'))
axcl.text(0.22, 0.68, 'Existing redundancy', fontsize=FS['leg'], ha='left', va='center')
axcl.add_patch(Rectangle((0.02, 0.30), 0.15, 0.16, facecolor=C_NEW, edgecolor='none'))
axcl.text(0.22, 0.38, 'New redundancy', fontsize=FS['leg'], ha='left', va='center')

fig.text(0.026, fy(yGL)+0.020, 'c', fontsize=FS['panel'], fontweight='bold', va='top')
fig.text(SPX[0]-0.022, GBAR_TOP+0.022, 'd', fontsize=FS['panel'], fontweight='bold', va='top')
_EFY = DTB+dh+0.012
fig.text(0.026, _EFY, 'e', fontsize=FS['panel'], fontweight='bold', va='top')
fig.text(FX0-0.006, _EFY, 'f', fontsize=FS['panel'], fontweight='bold', va='top')

FIG = Path(__file__).resolve().parent/'_out'; TIGHT = dict(bbox_inches='tight', pad_inches=0.03, facecolor='white')
(FIG/'temp').mkdir(parents=True, exist_ok=True)
fig.savefig(FIG/'temp'/f'_temp_combine_04{_TAG}.png', dpi=200, **TIGHT)
if __name__ == '__main__':
    for sub in ('png', 'pdf', 'svg'):
        (FIG/sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG/'png'/f'combine_04{_TAG}.png', dpi=300, **TIGHT)
    fig.savefig(FIG/'pdf'/f'combine_04{_TAG}.pdf', **TIGHT)
    fig.savefig(FIG/'svg'/f'combine_04{_TAG}.svg', **TIGHT)
    print(f'saved combine_04{_TAG} → _out/{{png,pdf,svg}}')
