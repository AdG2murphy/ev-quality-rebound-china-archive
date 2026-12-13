import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
A_F = ROOT / "data" / "processed" / "fig4" / "weight_tax_rate_by_year.csv"
B_F = ROOT / "data" / "processed" / "fig4" / "fixed_tax_rate_by_year.csv"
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
FS = {'label': 7, 'legend': 7, 'annot': 7, 'tick': 7, 'panel': 9, 'title': 7.5}

CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
Y0, Y1 = 2025, 2060
YRS = np.arange(Y0, Y1 + 1)
CMAP = 'YlGnBu'
VMAX = 170
VAT = 1.13
TIER_TITLES = ['Len.', 'Mod.', 'Strict']

A = pd.read_csv(A_F, encoding=ENC)
B = pd.read_csv(B_F, encoding=ENC)

def matrix(df, col, filt):
    d = df[filt]
    M = d.pivot_table(index='segment', columns='year', values=col).reindex(CLS)[YRS].values.astype(float)
    return M * VAT

def draw_hm(ax, M, show_y, show_x):
    im = ax.imshow(M, aspect='auto', origin='lower', cmap=CMAP, vmin=0, vmax=VMAX,
                   extent=[Y0 - 0.5, Y1 + 0.5, -0.5, len(CLS) - 0.5])
    ax.set_yticks(range(len(CLS)))
    ax.set_yticklabels(CLS if show_y else [], fontsize=FS['tick'])
    ax.set_xticks([2030, 2045, 2060])
    ax.set_xticklabels(['2030', '2045', '2060'] if show_x else [], fontsize=FS['tick'])
    if show_x:
        ax.set_xlabel('Year', fontsize=FS['label'], labelpad=1)
    ax.tick_params(length=2, colors='black')
    return im

def build():
    fig = plt.figure(figsize=(172 * MM, 84 * MM), dpi=300)
    W, Hh = 0.235, 0.345
    LX = [0.140, 0.387, 0.634]
    B_top, B_bot = 0.545, 0.130

    fa = (A['version'] == 'strong') & (A['tech'] == 'on')
    fb = (B['scenario'] == 'X11_both')

    rows = [(B_top, A, 'effective_price_pct', fa, 'tau', [3.0, 6.0, 10.0], 'Weight-progressive\npurchase tax', 'a'),
            (B_bot, B, 'share_of_price_pct', fb, 'kappa_2026', [10.0, 40.0, 80.0], 'Fixed-amount\nweight tax', 'b')]
    im = None
    for by, df, col, fbase, setcol, tiers, rlab, plet in rows:
        show_x = (by == B_bot)
        for i, tv in enumerate(tiers):
            ax = fig.add_axes([LX[i], by, W, Hh])
            im = draw_hm(ax, matrix(df, col, fbase & (df[setcol] == tv)), show_y=(i == 0), show_x=show_x)

        fig.text(0.012, by + Hh + 0.006, plet, fontsize=FS['panel'], fontweight='bold', va='bottom')
        fig.text(0.034, by + Hh / 2, rlab, rotation=90, va='center', ha='center',
                 fontsize=FS['label'], linespacing=1.05)
        fig.add_artist(Rectangle((0.058, by), 0.004, Hh, color='black', transform=fig.transFigure))
        fig.text(0.090, by + Hh / 2, 'Vehicle segment', rotation=90, va='center', ha='center',
                 fontsize=FS['label'])

    for i, name in enumerate(TIER_TITLES):
        fig.text(LX[i] + W / 2, 0.910, name, ha='center', va='bottom', fontsize=FS['title'])
        fig.add_artist(Rectangle((LX[i], 0.898), W, 0.006, color='black', transform=fig.transFigure))

    cax = fig.add_axes([LX[2] + W + 0.018, B_bot, 0.015, B_top + Hh - B_bot])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Effective tax rate (% of taxable price)', fontsize=FS['label'], labelpad=3)
    cb.set_ticks([0, 50, 100, 150]); cb.ax.tick_params(labelsize=FS['tick'], length=2)
    return fig

if __name__ == "__main__":
    fig = build()
    for sub in ('png', 'pdf', 'svg'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "png" / "tax.png", dpi=300)
    fig.savefig(OUT / "pdf" / "tax.pdf", dpi=300)
    fig.savefig(OUT / "svg" / "tax.svg", dpi=300)
    print('exported tax → {png,pdf,svg}/ ; 172x84 mm')
