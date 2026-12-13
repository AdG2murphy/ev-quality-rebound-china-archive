import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data" / "processed" / "si" / "income_trajectory_ssp.csv"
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

REG = ['National', 'Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
EN = {'National': 'Nation', 'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Shenzhen': 'Shenzhen',
      'Nanjing': 'Nanjing', 'Guangzhou': 'Guangzhou', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing'}

CITY_GDP_DESC = ['Beijing', 'Shanghai', 'Shenzhen', 'Nanjing', 'Guangzhou', 'Chengdu', 'Chongqing']
_gc = LinearSegmentedColormap.from_list('gdp', ['#9FD182', '#6FBE6A', '#3FA55F', '#227E52', '#0F6248'])
_pos = np.linspace(0.97, 0.30, len(CITY_GDP_DESC))
REG_COL = {'National': '#1A1A1A', **{c: _gc(_pos[i]) for i, c in enumerate(CITY_GDP_DESC)}}

Y0, Y1 = 2025, 2060
XT = [2030, 2040, 2050, 2060]
YMAX_B = 75

SSP_CFG = [('SSP2', 'SSP2 (central)'),
           ('SSP3', 'SSP3 (slow)'),
           ('SSP5', 'SSP5 (fast)')]

def nospine(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

def dagum_pdf(x, a, b, p):
    z = (x / b) ** a
    return (a * p / x) * z ** p / (z + 1) ** (p + 1)

df = pd.read_csv(SRC, encoding=ENC)
YR = np.arange(Y0, Y1 + 1)

def build():
    fig = plt.figure(figsize=(165 * MM, 60 * MM), dpi=300)
    axA = fig.add_axes([0.072, 0.155, 0.388, 0.775])
    axB = fig.add_axes([0.578, 0.155, 0.388, 0.775])

    d25 = df[(df['year'] == Y0) & (df['scenario'] == 'SSP2')].set_index('region')
    xg = np.linspace(0.3, 60, 600)
    for r in REG:
        a, b, p = d25.loc[r, 'dagum_a'], d25.loc[r, 'dagum_b'] / 1e4, d25.loc[r, 'dagum_p']
        axA.plot(xg, dagum_pdf(xg, a, b, p), color=REG_COL[r],
                 lw=1.6 if r == 'National' else 1.1, zorder=4 if r == 'National' else 3)
    axA.set_xlim(0, 60); axA.set_ylim(0, 0.08)
    axA.set_xticks([0, 20, 40, 60]); axA.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    axA.set_xlabel('Household income (10$^4$ CNY)', fontsize=FS['label'], labelpad=2)
    axA.set_ylabel('Density', fontsize=FS['label'], labelpad=2)
    axA.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(axA)
    axA.text(0.05, 1.01, '2025 distribution', transform=axA.transAxes, va='top',
             ha='left', fontsize=FS['annot'], color='black')

    hReg = [Line2D([], [], color=REG_COL[r], lw=2.0, label=EN[r]) for r in REG]
    axA.legend(handles=hReg, loc='upper right', ncol=1, frameon=False,
               fontsize=FS['legend'], handlelength=1.3, handletextpad=0.4,
               labelspacing=0.28, borderpad=0.2)

    for r in REG:
        s2 = df[(df['region'] == r) & (df['scenario'] == 'SSP2')].set_index('year')['mean_hh_cny'].reindex(YR) / 1e4
        s3 = df[(df['region'] == r) & (df['scenario'] == 'SSP3')].set_index('year')['mean_hh_cny'].reindex(YR) / 1e4
        s5 = df[(df['region'] == r) & (df['scenario'] == 'SSP5')].set_index('year')['mean_hh_cny'].reindex(YR) / 1e4
        axB.fill_between(YR, s3.values, s5.values, color=REG_COL[r], alpha=0.16, lw=0, zorder=2)
        axB.plot(YR, s2.values, color=REG_COL[r], lw=1.3, zorder=4 if r == 'National' else 3)
    axB.set_xlim(Y0, Y1); axB.set_ylim(0, YMAX_B)
    axB.set_xticks(XT); axB.set_yticks([0, 25, 50, 75])
    axB.set_xlabel('Year', fontsize=FS['label'], labelpad=2)
    axB.set_ylabel('Mean household income (10$^4$ CNY)', fontsize=FS['label'], labelpad=2)
    axB.tick_params(labelsize=FS['tick'], length=2, colors='black'); nospine(axB)
    axB.text(0.05, 0.96, 'Line: SSP2 (central)\nBand: SSP3–SSP5 (slow–fast)',
             transform=axB.transAxes, va='top', ha='left', fontsize=FS['annot'],
             color='black', linespacing=1.25)

    for ax, t in [(axA, 'a'), (axB, 'b')]:
        ax.text(-0.155, 1.04, t, transform=ax.transAxes, fontsize=FS['panel'],
                fontweight='bold', ha='left', va='top')
    return fig

if __name__ == "__main__":
    fig = build()
    for sub in ('png', 'pdf', 'svg'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "png" / "income.png", dpi=300)
    fig.savefig(OUT / "pdf" / "income.pdf", dpi=300)
    fig.savefig(OUT / "svg" / "income.svg", dpi=300)
    print('exported income → {png,pdf,svg}/ ; 165x60 mm')
