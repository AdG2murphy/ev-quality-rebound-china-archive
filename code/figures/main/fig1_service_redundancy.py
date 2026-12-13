import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Patch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.patheffects as pe
import geopandas as gpd
from shapely.geometry import Point

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "processed" / "fig1"
FIG = Path(__file__).resolve().parent / "_out"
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

FS = {'label': 7, 'legend': 7, 'annot': 6, 'tick': 6, 'city': 8, 'panel': 9}

C_PHYS, C_BEHAV, C_CONFIG = '#5B608C', '#8FA2D6', '#D99AAE'

C_BASE, C_BODY, C_EQUIP = '#D9D9D9', '#E7A889', '#A9CBB8'
C_TXT = 'black'
FILL, EDGE, NINE, LEAD = '#EEEEEE', '#9AA0A6', '#5A6068', '#4A5570'
C_DOT = '#44506E'

CN2EN = {'Beijing': 'Beijing', 'Shanghai': 'Shanghai', 'Guangzhou': 'Guangzhou',
         'Shenzhen': 'Shenzhen', 'Chengdu': 'Chengdu', 'Chongqing': 'Chongqing', 'Nanjing': 'Nanjing'}
EN2CN = {v: k for k, v in CN2EN.items()}
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
BASELINES = ['B1', 'B2', 'B3', 'B4']
MAIN_BASE = 'B3'
LAM = 0.5

agg = pd.read_csv(D / "redundancy_by_city_year.csv", encoding=ENC)
b3 = agg[(agg['baseline'] == MAIN_BASE) & (agg['lambda'] == LAM)].copy()

ek = pd.read_csv(D / "city_climate_coefficients.csv", encoding=ENC).set_index('city')
KCLI = {cn: float(ek.loc[en, 'k_climate']) for cn, en in CN2EN.items()}
ETAC = {cn: float(ek.loc[en, 'eta_city']) for cn, en in CN2EN.items()}
TEMP = {cn: float(ek.loc[en, 'coldest_month_meanT_C']) for cn, en in CN2EN.items()}
try:
    from matplotlib import colormaps as _cmaps; _bl = _cmaps['Blues']
except Exception:
    import matplotlib.cm as _mcm; _bl = _mcm.get_cmap('Blues')
TCMAP = LinearSegmentedColormap.from_list('tempseq', [_bl(x) for x in np.linspace(0.35, 1.0, 256)])
TN = Normalize(min(TEMP.values()), max(TEMP.values()))
TCOL = {cn: TCMAP(TN(TEMP[cn])) for cn in CN2EN}

LONLAT = {'Beijing': (116.41, 39.90), 'Shanghai': (121.47, 31.23), 'Guangzhou': (113.26, 23.13),
          'Shenzhen': (114.06, 22.55), 'Chengdu': (104.07, 30.57), 'Chongqing': (106.55, 29.56),
          'Nanjing': (118.80, 32.06)}
ALBERS = '+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs'
gdf = gpd.read_file(D / "china_map.json")
prov = gdf[gdf['adcode'] != '100000_JD'].to_crs(ALBERS)
jd = gdf[gdf['adcode'] == '100000_JD'].to_crs(ALBERS)
cpt = {cn: gpd.GeoSeries([Point(*LONLAT[en])], crs='EPSG:4326').to_crs(ALBERS).iloc[0] for cn, en in CN2EN.items()}
_clean = prov.geometry.buffer(0)
try:
    _merged = _clean.union_all()
except AttributeError:
    _merged = _clean.unary_union
OUTLINE = gpd.GeoSeries([_merged], crs=prov.crs)
PB = prov.total_bounds

def tri_legend():
    return [Patch(fc=C_PHYS, ec='white', label='Physical need'),
            Patch(fc=C_BEHAV, ec='white', label='Behavioural redundancy'),
            Patch(fc=C_CONFIG, ec='white', label='Configuration redundancy')]

def nospine(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

MASS_ORDER = ['Beijing', 'Shanghai', 'Guangzhou', 'Shenzhen', 'Chengdu', 'Chongqing', 'Nanjing']

YMAXC_MASS = (b3[b3['year'] >= 2020]['curb_mass_t_mean'] / 1e6).max() * 1.12

def _mass_city_bar(ax, reg, show_x=False, show_y=False):
    d = b3[(b3['region'] == reg) & (b3['year'] >= 2020)].sort_values('year')
    x = np.arange(len(d))
    base = (d['curb_mass_t_mean'] - d['frame_residual_t_mean'] - d['device_mass_t_mean']).values / 1e6
    body = d['frame_residual_t_mean'].values / 1e6
    equip = d['device_mass_t_mean'].values / 1e6
    ax.bar(x, base, 0.78, color=C_BASE, edgecolor='white', lw=0.3)
    ax.bar(x, body, 0.78, bottom=base, color=C_BODY, edgecolor='white', lw=0.3)
    ax.bar(x, equip, 0.78, bottom=base + body, color=C_EQUIP, edgecolor='white', lw=0.3)
    ax.set_ylim(0, YMAXC_MASS); ax.set_xlim(-0.7, len(d) - 0.3)
    if show_x:
        ax.set_xticks(x); ax.set_xticklabels([str(int(y)) for y in d.year], fontsize=FS['tick'],
                                             rotation=45, ha='right', rotation_mode='anchor')
    else:
        ax.set_xticks(x[::2]); ax.set_xticklabels([])
    ax.tick_params(labelsize=FS['tick'], length=2, pad=1)
    ax.grid(axis='y', ls='--', lw=0.4, alpha=0.25); ax.set_axisbelow(True); nospine(ax)
    if show_y:
        ax.set_ylabel('Fleet mass (Mt)', fontsize=FS['label'], labelpad=1.5)
    else:
        ax.set_yticklabels([])
    ax.set_title(DISP.get(reg, reg), fontsize=FS['city'], fontweight='bold', pad=2)

def mass_legend(ax):
    ax.axis('off')
    labs = [('Baseline\n(incl. full battery)', C_BASE), ('Redundant\nbody mass', C_BODY),
            ('Redundant\nequipment mass', C_EQUIP)]
    ax.legend(handles=[Patch(fc=c, ec='white', label=lab) for lab, c in labs],
              loc='center left', bbox_to_anchor=(-0.02, 0.30), frameon=False, fontsize=FS['legend'],
              handlelength=1.0, handletextpad=0.5, labelspacing=0.9)

REFSYM = ['A00', 'A00*', 'A0*', 'A*']

def draw_f(ax, la=None):
    if la is None:
        la = load_a()
    bat_lo, bat_hi, bat_mu = [], [], []
    mas_lo, mas_hi, mas_mu = [], [], []
    for bl in BASELINES:
        d = agg[(agg['baseline'] == bl) & (agg['lambda'] == LAM) & (agg['year'] == 2025)]
        bp, mp = d['battery_redund_share'].values * 100, d['mass_redund_share'].values * 100
        bat_lo.append(bp.min()); bat_hi.append(bp.max()); bat_mu.append(bp.mean())
        mas_lo.append(mp.min()); mas_hi.append(mp.max()); mas_mu.append(mp.mean())
    x = np.arange(len(BASELINES))

    j = BASELINES.index(MAIN_BASE)
    ax.axvspan(j - 0.42, j + 0.42, color='#F3EFE2', zorder=0)
    ax.text(j, 102, 'main basis', fontsize=FS['city'], ha='center', va='bottom', color='black')

    ax.plot(x, bat_mu, '-o', ms=3, lw=1.2, color=C_PHYS, zorder=3, label='Fleet battery redundancy')

    ax.plot(x, mas_mu, '-s', ms=3, lw=1.2, color='#B5643C', zorder=3, label='Fleet mass redundancy')

    annb = ax.annotate('set by how travel\ndemand is defined', xy=(0.5, (bat_mu[0] + bat_mu[1]) / 2),
                       xytext=tuple(la['blue_xytext']), fontsize=FS['annot'], color=C_PHYS, ha='left', va='center',
                       arrowprops=dict(arrowstyle='-', lw=0.6, color=C_PHYS, connectionstyle='arc3,rad=-0.2'))
    anno = ax.annotate('set by reference\nvehicle (A00→A0→A)', xy=(2.5, (mas_mu[2] + mas_mu[3]) / 2),
                       xytext=tuple(la['orange_xytext']), fontsize=FS['annot'], color='#B5643C', ha='left', va='center',
                       arrowprops=dict(arrowstyle='-', lw=0.6, color='#B5643C', connectionstyle='arc3,rad=0.2'))
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(x); ax.set_xticklabels(['B1', 'B2', 'B3', 'B4'], fontsize=FS['tick'])

    for xi, sy in zip(x, REFSYM):
        ax.text(xi, 2.5, sy, fontsize=FS['city'], fontweight='bold', ha='center', va='bottom', color='#222222')
    ax.set_ylabel('Share of fleet quantity (%)', fontsize=FS['label'], labelpad=1.5)
    ax.set_xlabel('Demand-matching basis', fontsize=FS['label'], labelpad=1.5)
    ax.tick_params(labelsize=FS['tick'], length=2)
    ax.grid(axis='y', ls='--', lw=0.5, alpha=0.3); ax.set_axisbelow(True); nospine(ax)
    leg = ax.legend(loc='lower left', bbox_to_anchor=tuple(la.get('legend_anchor', [0.02, 0.10])),
                    frameon=False, fontsize=FS['legend'], handlelength=1.1, handletextpad=0.4, labelspacing=0.3)
    return {'blue': annb, 'orange': anno, 'legend': leg, 'ax': ax}

DISP = {cn: en for cn, en in CN2EN.items()}

BW, BH = 0.225, 0.222
BOX = {'Chengdu': ([0.052, 0.650, BW, BH], 'L', -0.12), 'Chongqing': ([0.052, 0.368, BW, BH], 'L', 0.10),
       'Guangzhou': ([0.052, 0.086, BW, BH], 'L', 0.16), 'Beijing': ([0.723, 0.650, BW, BH], 'R', 0.16),
       'Nanjing': ([0.723, 0.368, BW, BH], 'R', -0.10), 'Shanghai': ([0.723, 0.086, BW, BH], 'R', -0.18),
       'Shenzhen': ([0.3875, 0.086, BW, BH], 'B', 0.05)}
LABEL_YEARS = {'Guangzhou', 'Shanghai', 'Shenzhen'}
MAP_RECT = [0.293, 0.31, 0.42, 0.58]
INSET_RECT = [0.663, 0.409, 0.084, 0.215]
CBAR_RECT = [0.085, 0.945, 0.095, 0.011]
YMAXC = b3[b3['year'] >= 2020].assign(
    tot=lambda g: g.phys_gwh_mean + g.behav_gwh_mean + g.config_gwh_mean)['tot'].max() * 1.12

LAYOUT_F = Path(__file__).resolve().parent / "panelB_layout.json"
DEFAULT_PB = {'map': MAP_RECT, 'inset': INSET_RECT, 'cbar': CBAR_RECT, 'map_xlim': None, 'map_ylim': None,
              'legend': [0.54, 0.965], 'theta': [0.54, 0.925], 'eta': [0.54, 0.908]}

def load_pb():
    pb = dict(DEFAULT_PB)
    if LAYOUT_F.exists():
        pb.update(json.loads(LAYOUT_F.read_text(encoding='utf-8')))
    return pb

LAYOUT_A = Path(__file__).resolve().parent / "panelA_layout.json"
DEFAULT_A = {'blue_xytext': [1.15, 72], 'orange_xytext': [2.05, 60], 'legend_anchor': [0.02, 0.10]}
LAYOUT_EF = Path(__file__).resolve().parent / "panelEF_layout.json"

DEFAULT_EF = {'cbar': [0.748, 0.935, 0.105, 0.012], 'arrow': [[0.748, 0.912], [0.853, 0.912]],
              'higher': [0.857, 0.912], 'legend': [0.80, 0.865]}

def load_a():
    a = dict(DEFAULT_A)
    if LAYOUT_A.exists():
        a.update(json.loads(LAYOUT_A.read_text(encoding='utf-8')))
    return a

def load_ef():
    e = dict(DEFAULT_EF)
    if LAYOUT_EF.exists():
        e.update(json.loads(LAYOUT_EF.read_text(encoding='utf-8')))
    return e

def _city_bar(ax, reg, show_x=True):
    d = b3[(b3['region'] == reg) & (b3['year'] >= 2020)].sort_values('year')
    x = np.arange(len(d))
    ph, be, cf = d.phys_gwh_mean.values, d.behav_gwh_mean.values, d.config_gwh_mean.values
    ax.bar(x, ph, 0.78, color=C_PHYS, edgecolor='white', lw=0.3)
    ax.bar(x, be, 0.78, bottom=ph, color=C_BEHAV, edgecolor='white', lw=0.3)
    ax.bar(x, cf, 0.78, bottom=ph + be, color=C_CONFIG, edgecolor='white', lw=0.3)

    ax.set_ylim(0, YMAXC); ax.set_xlim(-0.7, len(d) - 0.3)
    if show_x:
        ax.set_xticks(x); ax.set_xticklabels([str(int(y)) for y in d.year], fontsize=FS['tick'],
                                             rotation=45, ha='right', rotation_mode='anchor')
    else:
        ax.set_xticks(x[::2]); ax.set_xticklabels([])
    ax.tick_params(labelsize=FS['tick'], length=2, pad=1)
    ax.grid(axis='y', ls='--', lw=0.4, alpha=0.25); ax.set_axisbelow(True); nospine(ax)
    ax.set_ylabel('Battery (GWh)', fontsize=FS['label'], labelpad=1.5)
    ax.set_title(DISP[reg], fontsize=FS['city'], fontweight='bold', pad=2)
    ax.text(0.97, 0.965, f'χ = {KCLI[reg]:.3f}\nη = {ETAC[reg]:.3f}', transform=ax.transAxes,
            fontsize=FS['annot'], va='top', ha='right')
    r25 = d[d.year == 2025].iloc[0]
    pin = ax.inset_axes([0.0, 0.40, 0.55, 0.55])
    _, _, at = pin.pie([r25.phys_gwh_mean, r25.behav_gwh_mean, r25.config_gwh_mean],
                       colors=[C_PHYS, C_BEHAV, C_CONFIG], startangle=90, counterclock=False,
                       autopct='%.0f%%', pctdistance=0.58, wedgeprops=dict(edgecolor='white', linewidth=0.3))
    for i, a in enumerate(at):
        a.set_fontsize(FS['annot']); a.set_color('white' if i < 2 else '#3A3A3A'); a.set_fontweight('bold')
    pin.set_aspect('equal')
    ax.text(0.275, 0.40, '2025', transform=ax.transAxes, fontsize=FS['annot'], ha='center', va='top', color='black')

def draw_b(sf, pb=None):
    if pb is None:
        pb = load_pb()
    axm = sf.add_axes(pb['map'])
    prov.plot(ax=axm, facecolor=FILL, edgecolor=EDGE, linewidth=0.3, zorder=1)
    OUTLINE.boundary.plot(ax=axm, color='#4A5056', linewidth=2.0, zorder=3)
    axm.set_xlim(*(pb.get('map_xlim') or (PB[0], PB[2])))
    axm.set_ylim(*(pb.get('map_ylim') or (1.83e6, PB[3])))
    axm.axis('off')
    axi = sf.add_axes(pb['inset'])
    prov.plot(ax=axi, facecolor=FILL, edgecolor=EDGE, linewidth=0.1)
    jd.boundary.plot(ax=axi, color=NINE, linewidth=0.4)
    jb = jd.total_bounds
    axi.set_xlim(jb[0], jb[2]); axi.set_ylim(jb[1], jb[3]); axi.set_xticks([]); axi.set_yticks([])
    for s in axi.spines.values():
        s.set_linewidth(0.3); s.set_edgecolor('#888888')
    for reg, (rect, side, rad) in BOX.items():
        axb = sf.add_axes(rect); _city_bar(axb, reg, show_x=(reg in LABEL_YEARS))
        if side == 'L':
            anchor = (rect[0] + BW, rect[1] + BH / 2)
        elif side == 'R':
            anchor = (rect[0] - 0.006, rect[1] + BH / 2)
        else:
            anchor = (rect[0] + BW / 2, rect[1] + BH + 0.03)
        con = ConnectionPatch(xyA=(cpt[reg].x, cpt[reg].y), coordsA=axm.transData, xyB=anchor,
                              coordsB=sf.transSubfigure, arrowstyle='-', connectionstyle=f'arc3,rad={rad}',
                              color='#4A5570', lw=0.7, zorder=2)
        con.set_clip_on(False); sf.add_artist(con)
    for cn, pt in cpt.items():
        axm.plot(pt.x, pt.y, 'o', ms=4, color=TCOL[cn], zorder=20,
                 path_effects=[pe.withStroke(linewidth=1.3, foreground='white')])

    sm = ScalarMappable(norm=TN, cmap=TCMAP); sm.set_array([])
    cax = sf.add_axes(pb['cbar'])
    cb = sf.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_ticks([TN.vmin, TN.vmax]); cb.set_ticklabels(['Low', 'High'])
    cb.ax.tick_params(labelsize=FS['annot'], length=0, pad=1)
    cax.set_title('Coldest-month temperature', fontsize=FS['annot'], pad=2); cb.outline.set_linewidth(0.4)

    leg = sf.legend(handles=[Patch(fc=C_PHYS, label='Physical need'), Patch(fc=C_BEHAV, label='Behavioural redundancy'),
                             Patch(fc=C_CONFIG, label='Configuration redundancy')], ncol=3, loc='center',
                    bbox_to_anchor=tuple(pb['legend']), frameon=False, fontsize=FS['legend'], handlelength=0.85,
                    handletextpad=0.3, columnspacing=0.9, title='Battery capacity', title_fontsize=FS['legend'])
    t_th = sf.text(pb['theta'][0], pb['theta'][1], 'χ, climate-driven energy-amplification factor',
                   fontsize=FS['legend'], ha='center', va='center')
    t_et = sf.text(pb['eta'][0], pb['eta'][1], 'η, usable fraction of nameplate capacity',
                   fontsize=FS['legend'], ha='center', va='center')
    sf.text(0.012, 0.945, 'c', fontsize=FS['panel'], fontweight='bold', va='top')
    return {'map': axm, 'inset': axi, 'cbar': cax, 'legend': leg, 'theta': t_th, 'eta': t_et}

DEV_D = [('seats', 'Multifunction seating', '#D99AAE'), ('space', 'Body & cargo space', '#E7A889'),
         ('awd', 'AWD (dual motor)', '#5B4A7A'), ('air_suspension', 'Air/active suspension', '#8577A8'),
         ('wheels', 'Large wheels', '#B0A7C9'), ('adas', 'ADAS (lidar)', '#5C6FB1'),
         ('screens', 'Infotainment screens', '#8FA2D6'), ('audio', 'Audio system', '#BAC6E9'),
         ('fridge', 'Refrigerator', '#7DAF93'), ('sunroof', 'Sunroof', '#A9CBB8'), ('misc', 'Others', '#BEBEBE')]
CLS_BAT = ['A00', 'A0', 'A', 'B', 'C', 'D']
CLS_MASS = ['A', 'B', 'C', 'D']
_spl = pd.read_csv(D / "config_redundancy_device_split.csv", encoding=ENC); _spl['vintage'] = _spl['vintage'].astype(str)
_cls_all = pd.read_csv(D / "redundancy_by_segment_year.csv", encoding=ENC)
_clsb3 = _cls_all[(_cls_all.baseline == MAIN_BASE) & (_cls_all['lambda'] == LAM)
                  & (_cls_all.year == 2025)].set_index('cls')
_body = pd.read_csv(D / "body_redundancy_by_segment.csv", encoding=ENC); _body['vintage'] = _body['vintage'].astype(str)

def _mkmk(ax, tots, segs, labels, xlab, lift=0, thr=1e18):
    disp = [(lift + t) if t < thr else t for t in tots]
    x0 = 0.0; centers = []
    for i in range(len(labels)):
        w = disp[i]; cx = x0 + w / 2; centers.append(cx); bottom = 0.0
        for vals, col, ht in segs:
            sh = vals[i] / tots[i] * 100
            ax.bar(cx, sh, width=w, bottom=bottom, color=col, edgecolor='white', lw=0.3, hatch=ht); bottom += sh
        x0 += w
    ax.set_xlim(0, sum(disp)); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(centers); ax.set_xticklabels(labels, fontsize=FS['tick'])
    ax.set_xlabel(xlab, fontsize=FS['label'], labelpad=0)
    ax.xaxis.label.set_linespacing(1.0)
    ax.tick_params(labelsize=FS['tick'], length=2); nospine(ax)
    for cx, t in zip(centers, tots):
        ax.plot([cx, cx], [100, 102], color='black', lw=0.75, clip_on=False, zorder=6)
        ax.text(cx, 103, f'{t:.0f}', ha='center', va='bottom', fontsize=FS['annot'])

def draw_device(ax_bat, ax_mass):

    sp = _spl[(_spl['baseline'] == 'A0') & (_spl['vintage'] == '2025')].set_index('segment')
    cfg = sp['delta_C_kwh'].reindex(CLS_BAT).fillna(0).values
    bpv = (_clsb3['behav_gwh_mean'] * 1e6 / _clsb3['N']).reindex(CLS_BAT).values
    segb = [(cfg * sp[f'share_{k}'].reindex(CLS_BAT).fillna(0).values, col, None) for k, _, col in DEV_D] \
        + [(bpv, C_BEHAV, '//////')]
    _mkmk(ax_bat, cfg + bpv, segb, CLS_BAT, 'Vehicle segment\n(width = kWh veh$^{-1}$)', lift=11, thr=15)
    ax_bat.set_ylabel('Share of service redundancy (%)', fontsize=FS['label'], labelpad=1.5)
    ax_bat.set_title('Battery', fontsize=FS['city'], fontweight='bold', pad=14)

    bd = _body[(_body['baseline'] == 'A0') & (_body['vintage'] == '2025')].set_index('segment').reindex(CLS_MASS)
    eq, fr = bd['device_mass_kg'].values, bd['frame_residual_kg'].values
    def _col(pref, k): return bd[f'{pref}{k}'].values if f'{pref}{k}' in bd.columns else np.zeros(len(CLS_MASS))
    segm = [(eq * _col('devmass_share_', k) + fr * _col('frame_share_', k), col, None) for k, _, col in DEV_D]
    _mkmk(ax_mass, eq + fr, segm, CLS_MASS, 'Vehicle segment\n(width = kg veh$^{-1}$)')
    ax_mass.set_yticklabels([]); ax_mass.set_title('Mass', fontsize=FS['city'], fontweight='bold', pad=14)

    h = [Patch(fc=col, label=en) for _, en, col in DEV_D] + \
        [Patch(fc=C_BEHAV, ec='white', lw=0, hatch='//////', label='Behavioural\n(not device-attributable)')]
    ax_mass.legend(handles=h, loc='center left', bbox_to_anchor=(1.0, 0.5), ncol=1, frameon=False,
                   fontsize=FS['legend'] - 0.5, handlelength=0.9, handletextpad=0.35, labelspacing=0.3)

_gdp = pd.read_csv(D / "city_per_capita_gdp.csv", encoding=ENC).set_index('city')
GDPV = {cn: float(_gdp.loc[en, 'pcgdp_cny']) for cn, en in CN2EN.items()}
GDP_ORDER = sorted(CN2EN, key=lambda c: -GDPV[c])
_gc = LinearSegmentedColormap.from_list('gdp', ['#9FD182', '#6FBE6A', '#3FA55F', '#227E52', '#0F6248'])
_gn = Normalize(min(GDPV.values()), max(GDPV.values()))
GCOL = {cn: _gc(_gn(GDPV[cn])) for cn in CN2EN}

def _line_panel(ax, kind, show_x, show_leg):
    for i, cn in enumerate(GDP_ORDER):
        d = b3[(b3['region'] == cn) & (b3['year'] >= 2020)].sort_values('year')
        n = d['N'].values; yr = d['year'].values
        if kind == 'kwh':
            mu, lo, hi = (d['redund_total_gwh_mean'].values * 1e6 / n, d['redund_total_gwh_lo'].values * 1e6 / n,
                          d['redund_total_gwh_hi'].values * 1e6 / n)
        else:
            mu, lo, hi = (d['metal_redund_t_mean'].values * 1000 / n, d['metal_redund_t_lo'].values * 1000 / n,
                          d['metal_redund_t_hi'].values * 1000 / n)

        ax.plot(yr, mu, '-o', ms=2.2, lw=1.0, color=GCOL[cn], label=DISP[cn], zorder=3 + (len(GDP_ORDER) - i))
    ax.set_xticks(YEARS)
    if show_x:
        ax.set_xticklabels([str(y) for y in YEARS], fontsize=FS['tick'], rotation=45, ha='right', rotation_mode='anchor')
    else:
        ax.set_xticklabels([])
    ax.set_ylabel('Battery redund.\n(kWh veh$^{-1}$)' if kind == 'kwh' else 'Mass redund.\n(kg veh$^{-1}$)',
                  fontsize=FS['label'], labelpad=1.5)
    ax.yaxis.set_label_coords(-0.105, 0.5)
    ax.tick_params(labelsize=FS['tick'], length=2)
    ax.grid(ls='--', lw=0.4, alpha=0.25); ax.set_axisbelow(True); nospine(ax)
def draw_lines(ax_kwh, ax_kg):
    _line_panel(ax_kwh, 'kwh', show_x=False, show_leg=False)
    _line_panel(ax_kg, 'kg', show_x=True, show_leg=False)

def draw_gdp_legend(sf, ef=None):
    if ef is None:
        ef = load_ef()
    handles = [Line2D([0], [0], color=GCOL[cn], marker='o', ms=3, lw=1.0, label=DISP[cn]) for cn in GDP_ORDER]
    leg = sf.legend(handles=handles, loc='center', bbox_to_anchor=tuple(ef['legend']), ncol=4, frameon=False,
                    fontsize=FS['legend'] - 0.5, handlelength=0.9, handletextpad=0.3, columnspacing=0.8, labelspacing=0.3)
    cax = sf.add_axes(ef['cbar'])
    sm = ScalarMappable(norm=_gn, cmap=_gc); sm.set_array([])
    cb = sf.colorbar(sm, cax=cax, orientation='horizontal'); cb.set_ticks([]); cb.outline.set_linewidth(0.4)
    cax.set_title('Per-capita GDP', fontsize=FS['legend'] - 0.5, pad=1.5)
    a = ef['arrow']
    arr = FancyArrowPatch(tuple(a[0]), tuple(a[1]), transform=sf.transSubfigure,
                          arrowstyle='-|>', mutation_scale=7, lw=0.9, color='black')
    arr.set_clip_on(False); sf.add_artist(arr)
    htext = sf.text(ef['higher'][0], ef['higher'][1], 'Higher', ha='left', va='center', fontsize=FS['legend'] - 0.5)
    return {'sf': sf, 'cbar': cax, 'arrow': arr, 'higher': htext, 'leg': leg}

H_ROW1, H_ROW2, H_ROW3 = 51, 96, 62
FIG_W, FIG_H = 183, H_ROW1 + H_ROW2 + H_ROW3
MASS_CELLS = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4)]
MASS_BOTTOM = {'Chengdu', 'Chongqing', 'Nanjing', 'Shenzhen'}

def build():
    fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM), dpi=300)
    sf1, sfB, sfC = fig.subfigures(3, 1, height_ratios=[H_ROW1, H_ROW2, H_ROW3], hspace=0.0)

    gsTop = sf1.add_gridspec(2, 6, left=0.052, right=0.948, top=0.86, bottom=0.12, wspace=0.34, hspace=0.46)

    ha = draw_f(sf1.add_subplot(gsTop[:, 0:2]), load_a())

    for reg, (r, c) in zip(MASS_ORDER, MASS_CELLS):
        _mass_city_bar(sf1.add_subplot(gsTop[r, c]), reg, show_x=(reg in MASS_BOTTOM), show_y=(c == 2))
    mass_legend(sf1.add_subplot(gsTop[1, 5]))
    sf1.text(0.012, 0.975, 'a', fontsize=FS['panel'], fontweight='bold', ha='left', va='top')
    sf1.text(0.345, 0.975, 'b', fontsize=FS['panel'], fontweight='bold', ha='left', va='top')
    draw_b(sfB, load_pb())

    draw_device(sfC.add_axes([0.052, 0.15, 0.22, 0.67]), sfC.add_axes([0.29, 0.15, 0.135, 0.67]))
    draw_lines(sfC.add_axes([0.655, 0.52, 0.293, 0.30]), sfC.add_axes([0.655, 0.15, 0.293, 0.30]))
    hef = draw_gdp_legend(sfC, load_ef())
    sfC.text(0.012, 0.98, 'd', fontsize=FS['panel'], fontweight='bold', ha='left', va='top')
    sfC.text(0.605, 0.98, 'e', fontsize=FS['panel'], fontweight='bold', ha='left', va='top')
    return fig, ha, hef

if __name__ == "__main__":
    fig, _, _ = build()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig1_service_redundancy.pdf", dpi=300)
    fig.savefig(FIG / "fig1_service_redundancy.png", dpi=300)
    print(f'exported fig1 -> {FIG}')
