import os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "_out"
ENC = "utf-8-sig"; FU = 150000.0; MM = 1/25.4
CITIES = ["Shanghai", "Beijing", "Nanjing", "Shenzhen", "Guangzhou", "Chengdu", "Chongqing"]
TOTAL = "Seven-city total"
ORDER = CITIES + [TOTAL]
EN = {c: c for c in ORDER}
TIER_SH = ['#BBD3E6', '#5B9BD5', '#1F4E79']; TDISP = ['Lenient', 'Moderate', 'Strict']; SSPS = ['SSP2', 'SSP5', 'SSP3']
AL = [0.3, 0.6, 1.0]; WT = [1.5, 2.5, 3.5]
SUBS = {"petrol": ("net_petrol", "petrol substitution"), "forgo": ("net_forgo", "forgo purchase"), "old_ev": ("net_old_ev", "keep old EV")}
POLICIES = {
 "capacity_standard": dict(title="Capacity right-sizing standard", mech="capacity_standard", knob_cols=["baseline", "m"],
    tiers=[("B3", 0.5), ("B3", 0.25), ("B3", 0.0)]),
 "weight_tax": dict(title="Weight-progressive tax", mech="weight_progressive_tax", knob_cols=["tau"],
    tiers=[(3.0,), (6.0,), (10.0,)]),
 "flat_tax": dict(title="Fixed-amount weight tax", mech="fixed_amount_tax", knob_cols=["kappa_2026"],
    tiers=[(10.0,), (40.0,), (80.0,)]),
 "combined": dict(title="Weight tax + capacity standard", mech="combined", knob_cols=["baseline", "m", "tau"],
    tiers=[("B3", 0.5, 3.0), ("B3", 0.25, 6.0), ("B3", 0.0, 10.0)]),
}
SUBALL = pd.read_csv(ROOT/"data/processed/si_grid/substitute_mobility_grid.csv", encoding=ENC)
ADOALL = pd.read_csv(ROOT/"data/processed/si_grid/adoption_loss_grid.csv", encoding=ENC)
traj = pd.read_csv(ROOT/"data/processed/si/seven_city_ev_sales_trajectory.csv", encoding=ENC)
traj = traj[traj.scenario == "intensified"]
N_city = {(r.region, int(r.year)): r.ev_sales_10k for _, r in traj.iterrows()}
YRS = np.arange(2026, 2061)

def match(df, cols, vals):
    m = np.ones(len(df), bool)
    for c, v in zip(cols, vals):
        m &= (df[c].astype(str) == v) if isinstance(v, str) else np.isclose(df[c].astype(float), v)
    return df[m]

def series(pol, reg, ti, subcol, sub_cell, los_cell):
    cfg = POLICIES[pol]
    sub = sub_cell[sub_cell.mechanism == cfg['mech']]
    sub = match(sub, cfg["knob_cols"], cfg["tiers"][ti]); sub = sub[sub.region == reg].set_index("year")
    los = los_cell[los_cell.mechanism == cfg['mech']]
    los = match(los, cfg["knob_cols"], cfg["tiers"][ti]); los = los[los.region == reg]
    Nf = {y: N_city.get((reg, y), np.nan) for y in range(2025, 2061)}
    bc = sub.loc[YRS, f"{subcol}_central"].values; blo = sub.loc[YRS, f"{subcol}_low"].values; bhi = sub.loc[YRS, f"{subcol}_hi"].values
    lsp = los.pivot_table(index="year", columns="SSP", values="adoption_loss_pct")
    lc = lsp.loc[YRS, "SSP2"].values; llo = lsp.loc[YRS, SSPS].min(1).values; lhi = lsp.loc[YRS, SSPS].max(1).values
    Nv = np.array([Nf.get(y, np.nan) for y in YRS])*1e4
    return dict(lc=lc, llo=llo, lhi=lhi, bc=bc, blo=blo, bhi=bhi, dc=Nv*FU*bc/1e12, dlo=Nv*FU*blo/1e12, dhi=Nv*FU*bhi/1e12)

plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['pdf.fonttype'] = 42
FS = {'lab': 7, 'tick': 6, 'row': 7.5, 'col': 8.5}
COLT = ["Adoption loss  $\\ell$ (%)", "Net per-km term  (gCO$_2$/km)", "Annual net emissions  $\\Delta E^{\\rm sub}$ (Mt yr$^{-1}$)"]

def agg7(pol, ti, subcol, sub_cell, los_cell):
    acc = {k: np.zeros(len(YRS)) for k in ['lc', 'llo', 'lhi', 'bc', 'blo', 'bhi', 'dc', 'dlo', 'dhi']}; w = np.zeros(len(YRS))
    for reg in CITIES:
        try: s = series(pol, reg, ti, subcol, sub_cell, los_cell)
        except Exception: continue
        N = np.array([N_city.get((reg, y), 0.0) for y in YRS], float); w += N
        for k in ['lc', 'llo', 'lhi', 'bc', 'blo', 'bhi']: acc[k] += s[k]*N
        for k in ['dc', 'dlo', 'dhi']: acc[k] += s[k]
    out = {k: acc[k] for k in ['dc', 'dlo', 'dhi']}
    for k in ['lc', 'llo', 'lhi', 'bc', 'blo', 'bhi']: out[k] = acc[k]/np.where(w > 0, w, np.nan)
    return out

ACODE = {0.3: '03', 0.6: '06', 1.0: '10'}; WCODE = {1.5: '15', 2.5: '25', 3.5: '35'}

def make(pol, sub_key, al, wt):
    cfg = POLICIES[pol]; subcol, subname = SUBS[sub_key]
    sub_cell = SUBALL[(SUBALL['alpha'] == al) & (SUBALL['wtp'] == wt)]
    los_cell = ADOALL[(ADOALL['alpha'] == al) & (ADOALL['wtp'] == wt)]
    fig, axes = plt.subplots(8, 3, figsize=(178*MM, 215*MM), dpi=170, sharex=True)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.895, bottom=0.055, hspace=0.18, wspace=0.34)
    for i, reg in enumerate(ORDER):
        for ti in range(3):
            try: s = agg7(pol, ti, subcol, sub_cell, los_cell) if reg == TOTAL else series(pol, reg, ti, subcol, sub_cell, los_cell)
            except Exception: s = None
            if s is None: continue
            col = TIER_SH[ti]
            for j, (c, lo, hi) in enumerate([(s['lc'], s['llo'], s['lhi']), (s['bc'], s['blo'], s['bhi']), (s['dc'], s['dlo'], s['dhi'])]):
                ax = axes[i, j]
                ax.fill_between(YRS, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
                ax.plot(YRS, lo, ls=(0, (4, 2)), color=col, lw=0.5, zorder=3); ax.plot(YRS, hi, ls=(0, (4, 2)), color=col, lw=0.5, zorder=3)
                ax.plot(YRS, c, '-', color=col, lw=1.2, zorder=4)
        for j in range(3):
            ax = axes[i, j]
            if j > 0: ax.axhline(0, color='#333', lw=0.6, ls='--', zorder=1)
            for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=FS['tick'], length=2); ax.margins(x=0.02)
    for j in range(3): axes[7, j].set_xlabel("Year", fontsize=FS['lab'])
    for i, reg in enumerate(ORDER):
        axp = axes[i, 0].get_position(); yc = (axp.y0+axp.y1)/2; bx = axp.x0-0.050
        fig.add_artist(Rectangle((bx, axp.y0), 0.0035, axp.height, color='black', transform=fig.transFigure, clip_on=False))
        fig.text(bx-0.010, yc, EN[reg], rotation=90, va='center', ha='center', fontsize=FS['row'], fontweight='bold')
    for j in range(3):
        axp = axes[0, j].get_position(); xc = (axp.x0+axp.x1)/2; by = axp.y1+0.010
        fig.add_artist(Rectangle((axp.x0, by), axp.width, 0.0022, color='black', transform=fig.transFigure, clip_on=False))
        fig.text(xc, by+0.006, COLT[j], va='bottom', ha='center', fontsize=FS['col'], fontweight='bold')
    hl = [Line2D([], [], color=TIER_SH[k], lw=1.8, label=TDISP[k]) for k in range(3)]+[Patch(fc='#999', alpha=0.16, ec='#666', ls=(0, (4, 2)), lw=0.6, label='scenario envelope')]
    fig.suptitle(f"{cfg['title']}, {subname} — annual 2025–2060 "+r"$\mathbf{(\alpha{=}%s,\ WTP{=}%s)}$" % (al, wt), fontsize=9, y=0.970)
    fig.legend(handles=hl, loc='upper center', ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 0.950))
    name = f"polbound_a{ACODE[al]}w{WCODE[wt]}_{pol}_{sub_key}"
    for sub in ('png', 'pdf'):
        (OUT/sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/'png'/f"{name}.png", dpi=170, bbox_inches='tight')
    fig.savefig(OUT/'pdf'/f"{name}.pdf", bbox_inches='tight'); plt.close(fig)

if __name__ == "__main__":
    n = 0
    for al in AL:
        for wt in WT:
            for pol in POLICIES:
                for sk in SUBS:
                    make(pol, sk, al, wt); n += 1
            print(f"[OK] a{al}_w{wt} done 12 figures  (cum {n})", flush=True)
    print(f"=== policy outcome bounds all {n} figures done ===")
