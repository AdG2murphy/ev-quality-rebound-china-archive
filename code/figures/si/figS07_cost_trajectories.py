import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
BT_F = ROOT / "data" / "processed" / "si" / "battery_cost_trajectory.csv"
CV_F = ROOT / "data" / "processed" / "si" / "vehicle_price_trajectory.csv"
OUT = Path(__file__).resolve().parent / "_out"
ENC = "utf-8-sig"
MM = 1 / 25.4

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.linewidth'] = 0.75
plt.rcParams['xtick.major.width'] = 0.75
plt.rcParams['ytick.major.width'] = 0.75
FS = {'label': 7, 'legend': 7, 'annot': 7, 'tick': 7, 'panel': 9}

CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
CLS_COL = {'A00': '#BEBEBE', 'A0': '#F0D29A', 'A': '#E8B877', 'B': '#E0995E', 'C': '#C9703F', 'D': '#9E4B2E'}

CHEM_COL = {'LFP': '#B5495B', 'NCM': '#3E6B9B'}
CHEM_LAB = {'LFP': 'LFP', 'NCM': 'NMC'}
Y0, Y1 = 2025, 2060
XT = [2030, 2040, 2050, 2060]
FX = 7.1429

def nospine(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

def draw_endlabels(ax, items, x, gap):
    order = sorted(range(len(items)), key=lambda i: items[i][0])
    adj = {i: items[i][0] for i in range(len(items))}
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if adj[b] - adj[a] < gap:
            adj[b] = adj[a] + gap
    for i, (y, text, color) in enumerate(items):
        ax.text(x + 0.6, adj[i], text, color=color, fontsize=FS['annot'],
                va='center', ha='left', clip_on=False)

bt = pd.read_csv(BT_F, encoding=ENC)
bt = bt[(bt['year'] >= Y0) & (bt['year'] <= Y1)]
cv = pd.read_csv(CV_F, encoding=ENC)
cv = cv[(cv['year'] >= Y0) & (cv['year'] <= Y1)]
YR = np.arange(Y0, Y1 + 1)

def build():
    fig = plt.figure(figsize=(183 * MM, 56 * MM), dpi=300)
    axA = fig.add_axes([0.070, 0.195, 0.250, 0.70])
    axB = fig.add_axes([0.400, 0.195, 0.250, 0.70])
    axC = fig.add_axes([0.730, 0.195, 0.250, 0.70])
    XPAD = 3

    for chem in ['LFP', 'NCM']:
        s = bt[bt['chemistry'] == chem].set_index('year')['cost_usd_per_kwh'].reindex(YR) * FX
        axA.plot(YR, s.values, color=CHEM_COL[chem], lw=1.5, zorder=3,
                 label=CHEM_LAB[chem])
        axA.axhline(s.min(), color=CHEM_COL[chem], lw=0.6, ls=(0, (3, 2)), alpha=0.6, zorder=2)
    axA.set_xlim(Y0, Y1); axA.set_ylim(0, 1000)
    axA.set_xticks(XT); axA.set_yticks([0, 300, 600, 900])
    axA.set_xlabel('Year', fontsize=FS['label'], labelpad=XPAD)
    axA.set_ylabel('Battery pack cost (CNY kWh$^{-1}$)', fontsize=FS['label'], labelpad=2)
    axA.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(axA)
    axA.legend(loc='upper right', frameon=False, fontsize=FS['legend'],
               handlelength=1.3, handletextpad=0.5, labelspacing=0.3, borderpad=0.2)

    b1 = cv[cv['k'] == 1.0]
    for c in CLS:
        s = b1[b1['segment'] == c].set_index('year')['non_battery_price_10kcny'].reindex(YR)
        axB.plot(YR, s.values, color=CLS_COL[c], lw=1.3, zorder=3, label=c)
    axB.set_xlim(Y0, Y1); axB.set_ylim(0, 45)
    axB.set_xticks(XT); axB.set_yticks([0, 15, 30, 45])
    axB.set_xlabel('Year', fontsize=FS['label'], labelpad=XPAD)
    axB.set_ylabel('Non-battery price (10$^4$ CNY)', fontsize=FS['label'], labelpad=2)
    axB.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(axB)

    axB.legend(loc='upper right', ncol=3, frameon=False, fontsize=FS['legend'],
               handlelength=1.1, handletextpad=0.4, columnspacing=0.9,
               labelspacing=0.3, borderpad=0.2)

    for c in CLS:
        p = cv[(cv['k'] == 1.0) & (cv['segment'] == c)].set_index('year')['purchase_price_10kcny'].reindex(YR)
        axC.plot(YR, p.values, color=CLS_COL[c], lw=1.3, zorder=3, label=c)
    axC.set_xlim(Y0, Y1); axC.set_ylim(0, 60)
    axC.set_xticks(XT); axC.set_yticks([0, 20, 40, 60])
    axC.set_xlabel('Year', fontsize=FS['label'], labelpad=XPAD)
    axC.set_ylabel('Whole-vehicle price (10$^4$ CNY)', fontsize=FS['label'], labelpad=2)
    axC.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(axC)
    axC.legend(loc='upper right', ncol=3, frameon=False, fontsize=FS['legend'],
               handlelength=1.1, handletextpad=0.4, columnspacing=0.9,
               labelspacing=0.3, borderpad=0.2)

    for ax, t in [(axA, 'a'), (axB, 'b'), (axC, 'c')]:
        ax.text(-0.19, 1.06, t, transform=ax.transAxes, fontsize=FS['panel'],
                fontweight='bold', ha='left', va='top')
    return fig

if __name__ == "__main__":
    fig = build()
    for sub in ('png', 'pdf', 'svg'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "png" / "cost-traj.png", dpi=300)
    fig.savefig(OUT / "pdf" / "cost-traj.pdf", dpi=300)
    fig.savefig(OUT / "svg" / "cost-traj.svg", dpi=300)
    print('exported cost-traj → {png,pdf,svg}/ ; 183x56 mm')
