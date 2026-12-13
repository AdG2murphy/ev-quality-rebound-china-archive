import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "_out"
ENC = "utf-8-sig"; MM = 1/25.4
PCODE = {'A': 'weight_progressive_tax', 'F': 'fixed_amount_tax', 'B': 'capacity_standard', 'AB': 'combined'}
POL = [('Progressive tax', 'A'), ('Fixed-amount tax', 'F'), ('Right-sizing standard', 'B'), ('Weight tax + standard', 'AB')]
SUBS = [('forgo', 'Forgo purchase'), ('old_ev', 'Keep old EV'), ('petrol', 'Buy petrol car')]
TIER3 = ['Lax', 'Moderate', 'Strict']; TDISP = {'Lax': 'Len.', 'Moderate': 'Mod.', 'Strict': 'Strict'}
TIER_SH = ['#BBD3E6', '#5B9BD5', '#1F4E79']
AL = [0.3, 0.6, 1.0]; WT = [1.5, 2.5, 3.5]; CENTER = (0.6, 2.5)
plt.rcParams['font.sans-serif'] = ['Arial']; plt.rcParams['axes.unicode_minus'] = False; plt.rcParams['pdf.fonttype'] = 42
FS = {'lab': 7, 'tick': 6.5, 'row': 8, 'col': 8.5, 'title': 9.5, 'leg': 7}

FX6 = [0.055, 0.214, 0.373, 0.532, 0.691, 0.850]; CW = 0.125; CH = 0.300; CY = [0.550, 0.120]
ACODE = {0.3: '03', 0.6: '06', 1.0: '10'}; WCODE = {1.5: '15', 2.5: '25', 3.5: '35'}
NETALL = pd.read_csv(ROOT/"data/processed/si_grid/netcarbon_grid.csv", encoding=ENC)

def make(al, wt):
    pc = NETALL[(NETALL['alpha'] == al) & (NETALL['wtp'] == wt)]

    def cellv(code, tn, sub_en):
        r = pc[(pc.policy == PCODE[code]) & (pc.tier == tn) & (pc.substitute == sub_en)]
        return (r['net_cumulative_Mt_central'].iloc[0], r['net_cumulative_Mt_min'].iloc[0], r['net_cumulative_Mt_max'].iloc[0]) if len(r) else (0, 0, 0)
    fig = plt.figure(figsize=(185*MM, 84*MM), dpi=200); fig.patch.set_facecolor('white')
    TIERX = np.arange(3); c_axes = []; grp_ax = {0: [], 1: [], 2: []}; grp_rng = {0: [0.0, 0.0], 1: [0.0, 0.0], 2: [0.0, 0.0]}
    for pi, (pn, code) in enumerate(POL):
        grow, gcol = pi//2, pi % 2
        for sj, (sub_en, en) in enumerate(SUBS):
            cc = gcol*3+sj
            ax = fig.add_axes([FX6[cc], CY[grow], CW, CH]); c_axes.append(ax)
            cen = []; lo = []; hi = []
            for nm in TIER3:
                m0, mn, mx = cellv(code, nm, sub_en); cen.append(m0); lo.append(mn); hi.append(mx)
            cen, lo, hi = np.array(cen), np.array(lo), np.array(hi)
            grp_ax[sj].append(ax); grp_rng[sj][0] = min(grp_rng[sj][0], float(lo.min())); grp_rng[sj][1] = max(grp_rng[sj][1], float(hi.max()))
            ax.bar(TIERX, cen, 0.66, color=TIER_SH, edgecolor='#333', linewidth=0.3, zorder=3)
            ax.errorbar(TIERX, cen, yerr=[cen-lo, hi-cen], fmt='none', ecolor='#333', elinewidth=0.6, capsize=1.6, zorder=5)
            ax.axhline(0, color='#888', lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.set_xlim(-0.6, 2.6); ax.set_xticks(TIERX)
            ax.set_xticklabels([TDISP[t] for t in TIER3] if grow == 1 else [], fontsize=FS['tick'])
            ax.yaxis.set_major_locator(plt.MaxNLocator(4)); ax.tick_params(labelsize=FS['tick'], length=2)
            for s in ['top', 'right']: ax.spines[s].set_visible(False)
            if cc == 0: ax.set_ylabel('Net cumulative carbon\nreduction, 7-city (Mt CO$_2$)', fontsize=FS['lab'], labelpad=2)
    for sj in (0, 1, 2):
        lo_, hi_ = grp_rng[sj]; pad = (hi_-lo_)*0.05
        for ax in grp_ax[sj]: ax.set_ylim(lo_-pad, hi_+pad)
    for grow in (0, 1):
        st = CY[grow]+CH
        for gi in range(2):
            pn = POL[grow*2+gi][0]; cL, cR = FX6[gi*3], FX6[gi*3+2]+CW
            fig.add_artist(Line2D([cL+0.006, cR-0.006], [st+0.055, st+0.055], transform=fig.transFigure, color='black', lw=2.0, solid_capstyle='butt', clip_on=False))
            fig.text((cL+cR)/2, st+0.061, pn, ha='center', va='bottom', fontsize=FS['leg'], fontweight='bold')
            for sj, (sub_en, en) in enumerate(SUBS):
                cc = gi*3+sj
                fig.add_artist(Line2D([FX6[cc]+0.006, FX6[cc]+CW-0.006], [st+0.010, st+0.010], transform=fig.transFigure, color='black', lw=0.8, solid_capstyle='butt', clip_on=False))
                fig.text(FX6[cc]+CW/2, st+0.016, en, ha='center', va='bottom', fontsize=FS['leg'])
    c_axes[0].legend(handles=[Line2D([], [], color=TIER_SH[i], lw=1.2, marker='o', ms=3.0, label=['Lenient', 'Moderate', 'Strict'][i]) for i in range(3)],
                     loc='upper left', fontsize=FS['leg'], frameon=False, handlelength=1.1, labelspacing=0.18, handletextpad=0.4, borderaxespad=0.2)
    fig.suptitle("Net cumulative carbon reduction by policy, tier and substitution — 7-city 2025–2060 "+r"$\mathbf{(\alpha{=}%s,\ WTP{=}%s)}$" % (al, wt), fontsize=8.5, y=0.975)
    for sub in ('png', 'pdf'):
        (OUT/sub).mkdir(parents=True, exist_ok=True)
    name = f"panelC_a{ACODE[al]}w{WCODE[wt]}"
    fig.savefig(OUT/'png'/f"{name}.png", dpi=200, bbox_inches='tight'); fig.savefig(OUT/'pdf'/f"{name}.pdf", bbox_inches='tight'); plt.close(fig)

if __name__ == "__main__":
    n = 0
    for al in AL:
        for wt in WT:
            if (al, wt) == CENTER:
                continue
            make(al, wt); n += 1; print(f"[OK] panelC a{al}_w{wt}  ({n}/8)")
    print(f"=== {n} panelC figures done -> {OUT} ===")
