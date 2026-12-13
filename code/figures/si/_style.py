from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

ROOT_dep = Path(__file__).resolve().parents[3]
DATA = ROOT_dep / "data" / "processed" / "si"
RAW = DATA
PARM = DATA
FIGDIR = Path(__file__).resolve().parent / "_out"
ENC = "utf-8-sig"
MM = 1 / 25.4

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['mathtext.default'] = 'regular'
plt.rcParams['axes.linewidth'] = 0.75
plt.rcParams['xtick.major.width'] = 0.75
plt.rcParams['ytick.major.width'] = 0.75
plt.rcParams['lines.linewidth'] = 1.0

FS = {'panel': 9, 'label': 8, 'legend': 7, 'annot': 7, 'tick': 7}

LAV_DUSK, CORAL_BL, CORAL_PC = '#6A5C95', '#D99AAE', '#E7A889'
SEAFOAM, PALE_AQUA, PERIWINK, SLATE_VIO = '#A9CBB8', '#CFE3E6', '#8FA2D6', '#5B608C'

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
YEAR_COL = {2020: PALE_AQUA, 2021: SEAFOAM, 2022: PERIWINK,
            2023: LAV_DUSK, 2024: CORAL_PC, 2025: CORAL_BL}

SEGMENTS = ['A00', 'A0', 'A', 'B', 'C', 'D']
SEG_COL = {'A00': '#BEBEBE', 'A0': '#F0D29A', 'A': '#E8B877',
           'B': '#E0995E', 'C': '#C9703F', 'D': '#9E4B2E'}

FLOW_COL = {'total': '#C9E0E8', 'hist': '#8CC0A6', 'new': '#5B8DBF', 'retire': '#2F4858'}

def txt_on(color):
    r, g, b = to_rgb(color)
    return 'white' if (0.299 * r + 0.587 * g + 0.114 * b) < 0.58 else '#333333'

def clean(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=FS['tick'], direction='out')

def savefig3(fig, name):
    for sub in ('png', 'pdf', 'svg'):
        (FIGDIR / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "png" / f"{name}.png", dpi=300)
    fig.savefig(FIGDIR / "pdf" / f"{name}.pdf", dpi=300)
    fig.savefig(FIGDIR / "svg" / f"{name}.svg", dpi=300)
    print(f'saved {name} -> png/pdf/svg')
