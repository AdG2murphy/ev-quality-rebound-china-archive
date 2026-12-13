import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
N_F = ROOT / "data" / "processed" / "si" / "national_ev_sales_trajectory.csv"
C_F = ROOT / "data" / "processed" / "si" / "seven_city_ev_sales_trajectory.csv"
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

Y0, Y1 = 2020, 2060
XT = [2020, 2030, 2040, 2050, 2060]
SCEN = 'intensified'
OBS_END = 2025

CITY = ['Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
EN = {'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Shenzhen': 'Shenzhen', 'Nanjing': 'Nanjing',
      'Guangzhou': 'Guangzhou', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing'}
_gc = LinearSegmentedColormap.from_list('gdp', ['#9FD182', '#6FBE6A', '#3FA55F', '#227E52', '#0F6248'])
_pos = np.linspace(0.97, 0.30, len(CITY))
GCOL = {c: _gc(_pos[i]) for i, c in enumerate(CITY)}

C_TOTAL = '#9B9B9B'
C_EV = '#3E6B9B'
C_SHARE = '#D98E48'

def nospine(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

N = pd.read_csv(N_F, encoding=ENC)
N = N[N['scenario'] == SCEN].set_index('year').sort_index()
C = pd.read_csv(C_F, encoding=ENC)
C = C[C['scenario'] == SCEN]
YR = np.arange(Y0, Y1 + 1)

def build():
    fig = plt.figure(figsize=(168 * MM, 56 * MM), dpi=300)
    axA = fig.add_axes([0.088, 0.175, 0.370, 0.745])
    axB = fig.add_axes([0.600, 0.175, 0.370, 0.745])

    tot = N['total_pv_sales_10k'].reindex(YR)
    ev = N['ev_sales_10k'].reindex(YR)
    shr = (N['ev_share'] * 100).reindex(YR)
    axA.plot(YR, tot.values, color=C_TOTAL, lw=1.3, zorder=3)
    axA.fill_between(YR, 0, ev.values, color=C_EV, alpha=0.20, lw=0, zorder=2)
    axA.plot(YR, ev.values, color=C_EV, lw=1.5, zorder=4)
    axA.axvline(OBS_END, color='black', lw=0.7, ls=(0, (3, 2)), zorder=1)
    axA.set_xlim(Y0, Y1); axA.set_ylim(0, 4000)
    axA.set_xticks(XT); axA.set_yticks([0, 1000, 2000, 3000, 4000])
    axA.set_xlabel('Year', fontsize=FS['label'], labelpad=2)
    axA.set_ylabel('Sales (10$^4$ vehicles)', fontsize=FS['label'], labelpad=2)
    axA.tick_params(labelsize=FS['tick'], length=2, colors='black')
    axA2 = axA.twinx()
    axA2.plot(YR, shr.values, color=C_SHARE, lw=1.5, zorder=4)
    axA2.set_ylim(0, 100); axA2.set_yticks([0, 25, 50, 75, 100])
    axA2.set_ylabel('EV sales share (%)', fontsize=FS['label'], labelpad=3)
    axA2.tick_params(labelsize=FS['tick'], length=2, colors='black')
    axA2.spines['top'].set_visible(False)
    axA.spines['top'].set_visible(False)
    axA.text(OBS_END - 0.6, 4000 * 0.98, 'Obs.', ha='right', va='top', fontsize=FS['annot'], color='black')
    axA.text(OBS_END + 0.6, 4000 * 0.98, 'Projected', ha='left', va='top', fontsize=FS['annot'], color='black')
    hA = [Line2D([], [], color=C_TOTAL, lw=1.3, label='Passenger-car sales'),
          Line2D([], [], color=C_EV, lw=1.6, label='EV sales'),
          Line2D([], [], color=C_SHARE, lw=1.6, label='EV sales share')]
    axA.legend(handles=hA, loc='lower right', bbox_to_anchor=(0.99, 0.02), frameon=False,
               fontsize=FS['legend'], handlelength=1.4, handletextpad=0.5,
               labelspacing=0.3, borderpad=0.2)

    for c in CITY:
        s = C[C['region'] == c].set_index('year')['ev_sales_10k'].reindex(YR)
        axB.plot(YR, s.values, color=GCOL[c], lw=1.3, zorder=3)
    axB.axvline(OBS_END, color='black', lw=0.7, ls=(0, (3, 2)), zorder=1)
    axB.set_xlim(Y0, Y1); axB.set_ylim(0, 120)
    axB.set_xticks(XT); axB.set_yticks([0, 30, 60, 90, 120])
    axB.set_xlabel('Year', fontsize=FS['label'], labelpad=2)
    axB.set_ylabel('EV sales (10$^4$ vehicles)', fontsize=FS['label'], labelpad=2)
    axB.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(axB)
    axB.text(OBS_END - 0.6, 120 * 0.98, 'Obs.', ha='right', va='top', fontsize=FS['annot'], color='black')
    axB.text(OBS_END + 0.6, 120 * 0.98, 'Projected', ha='left', va='top', fontsize=FS['annot'], color='black')

    hC = [Line2D([], [], color=GCOL[c], lw=2.0, label=EN[c]) for c in CITY]
    axB.legend(handles=hC, loc='lower right', bbox_to_anchor=(0.99, 0.02), ncol=2,
               frameon=False, fontsize=FS['legend'], handlelength=1.3,
               handletextpad=0.4, columnspacing=0.9, labelspacing=0.3, borderpad=0.2)

    for ax, t in [(axA, 'a'), (axB, 'b')]:
        ax.text(-0.155, 1.05, t, transform=ax.transAxes, fontsize=FS['panel'],
                fontweight='bold', ha='left', va='top')
    return fig

if __name__ == "__main__":
    fig = build()
    for sub in ('png', 'pdf', 'svg'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "png" / "evsales.png", dpi=300)
    fig.savefig(OUT / "pdf" / "evsales.pdf", dpi=300)
    fig.savefig(OUT / "svg" / "evsales.svg", dpi=300)
    print('exported evsales → {png,pdf,svg}/ ; 168x56 mm')
