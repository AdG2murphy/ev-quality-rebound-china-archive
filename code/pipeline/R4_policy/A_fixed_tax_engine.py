from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[3]
ECON = BASE/'data_2'/'economic_model'; EPAR = ECON/'params'; ERAW = ECON/'raw'; EMID = ECON/'intermediate'
SKP = BASE/'data_2'/'cohort_fleet_model'/'params'; POL = BASE/'data_2'/'policy_response'/'params'
RHO = r'..\..\data\external\economic_params\battery_trajectory\params\density_extrapolation_params.csv'
OUT = BASE/'output_2'/'R4'/'fixed_tax'; OUT.mkdir(parents=True, exist_ok=True)
ENC = 'utf-8-sig'; CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
REG = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']; YEARS = list(range(2025, 2061)); FX = 7.1429
strip = lambda r: r

def attr25(n):
    df = pd.read_csv(SKP/f'{n}.csv', encoding=ENC); df['vintage'] = df['vintage'].astype(str); r = df[df['vintage'] == '2025'].iloc[0]; return {c: float(r[c]) for c in CLS}
CURB25 = attr25('curb_mass_by_segment_year'); CAP25 = attr25('capacity_by_segment_year'); SLFP25 = attr25('lfp_share_by_segment_year')
sc_sclr = pd.read_csv(ERAW/'tco_scalar_params.csv', encoding=ENC).set_index('key')['value'].astype(float)
HOLD = int(sc_sclr['hold_years']); Rd = sc_sclr['discount_rate']; VAT = sc_sclr['vat_rate']; ELEC = sc_sclr['elec_price_cny_per_kwh']
KMd = sc_sclr['mileage_km_yr']; INS_FIX = sc_sclr['insurance_fixed']; INS_RATE = sc_sclr['insurance_rate']
MAINT = sc_sclr['maintenance']; PARK = sc_sclr['parking']; VTAX = sc_sclr['vehicle_tax']; MK = sc_sclr['markup_m']
ANNU = sum((1+Rd)**-t for t in range(1, HOLD+1)); DISC_END = (1+Rd)**-HOLD
rvt = pd.read_csv(ERAW/'residual_recovery_price.csv', encoding=ENC); P_BODY = float(rvt[rvt['item'] == 'body_scrap']['price_cny_per_kg'].iloc[0])
P_LFP = float(rvt[(rvt['item'] == 'battery_recycle') & (rvt['chemistry'] == 'LFP')]['price_cny_per_kg'].iloc[0]); P_NCM = float(rvt[(rvt['item'] == 'battery_recycle') & (rvt['chemistry'] == 'NCM')]['price_cny_per_kg'].iloc[0])
rules = pd.read_csv(ERAW/'purchase_tax_rules.csv', encoding=ENC)
def ptax(P, yr):
    m = rules[(rules['start_year'] <= yr) & (rules['end_year'] >= yr)]; r = m.iloc[0] if len(m) else rules.iloc[-1]; base = P/(1+VAT)
    return 0.0 if r['treatment'] == 'full_exempt' else (max(0.0, base*0.1-r['cap_10k']) if r['treatment'] == 'exempt' else (base*0.1-min(base*0.1/2, r['cap_10k']) if r['treatment'] == 'half' else base*0.1))
ECR25 = {c: float(v) for c, v in pd.read_csv(SKP/'ecr_by_segment.csv', encoding=ENC).set_index('segment')['ecr_kwh_100km'].items()}
bt = pd.read_csv(EMID/'battery_cost_trajectory_by_year.csv', encoding=ENC); LFPc = bt[bt['chemistry'] == 'LFP'].set_index('year')['cost_usd_per_kwh'].to_dict(); NCMc = bt[bt['chemistry'] == 'NCM'].set_index('year')['cost_usd_per_kwh'].to_dict()
nbp = pd.read_csv(ERAW/'non_battery_price_params.csv', encoding=ENC).set_index('key')['value']; R_NB = float(nbp['nb_annual_decline']); FLOOR_NB = float(nbp['nb_floor_x2025']); DISCn = float(nbp['msrp_discount'])
lib = pd.read_csv(BASE/'data_2'/'cohort_fleet_model'/'raw'/'vehicle_library.csv', encoding=ENC); lib['model_year'] = lib['model_year'].astype(str).str.extract(r'(\d{4})')[0]
wb = pd.to_numeric(lib['wheelbase_mm'], errors='coerce'); prc = pd.to_numeric(lib['msrp_10k'], errors='coerce'); lib['cls'] = pd.cut(wb, bins=[0, 2450, 2680, 2780, 2900, 3100, 99999], labels=CLS, right=True)
s25l = lib[(lib['model_year'] == '2025') & prc.notna()].copy(); s25l['p'] = prc[s25l.index]; MSRP = {c: float(s25l[s25l['cls'] == c]['p'].median()) for c in CLS}
dens = pd.read_csv(EPAR/'battery_density_trajectory_params.csv', encoding=ENC).set_index('chemistry'); B_MASS = float(pd.read_csv(BASE/'data_2'/'service_redundancy'/'raw'/'forward_model_coefficients.csv', encoding=ENC).query("coef=='b_mass'")['value'].iloc[0])
rhoN = pd.read_csv(RHO, encoding=ENC).set_index('chemistry')['rho_2025_fit']; RHO_LFP = float(rhoN['LFP']); RHO_NCM = float(rhoN['NCM'])
def bprice(c, y): uc = SLFP25[c]*LFPc[int(y)] + (1-SLFP25[c])*NCMc[int(y)]; return uc*FX*(1+MK)*CAP25[c]/1e4
BP25 = {c: bprice(c, 2025) for c in CLS}; NB25 = {c: MSRP[c]*DISCn-BP25[c] for c in CLS}
def rtr(s, y): r0 = float(dens.loc[s, 'rho_2025_pack']); rm = float(dens.loc[s, 'rho_max']); g = float(dens.loc[s, 'g_rate']); return rm-(rm-r0)*(1-g)**(y-2025)
def mb(c, y): s = SLFP25[c]; return CAP25[c]*1000*(s/rtr('LFP', y)+(1-s)/rtr('NCM', y))
BODY25 = {c: CURB25[c]-mb(c, 2025) for c in CLS}
RVN = {c: ((CAP25[c]*1000*SLFP25[c]/RHO_LFP*P_LFP+CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM*P_NCM)/1e4+(CURB25[c]-CAP25[c]*1000*SLFP25[c]/RHO_LFP-CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM)*P_BODY/1e4)*DISC_END for c in CLS}
def specs(fb, fo, fe, k=1.0):
    o = {}
    for c in CLS:
        for y in YEARS:
            bp = BP25[c] if fb else BP25[c]-k*(BP25[c]-bprice(c, y)); nb = NB25[c] if fo else NB25[c]-k*(NB25[c]-NB25[c]*max(FLOOR_NB, (1-R_NB)**(y-2025)))
            P = bp+nb; Mc = CURB25[c] if fb else BODY25[c]+mb(c, y)
            o[(y, c)] = dict(P=P, Mc=Mc)
    return o
SP_OFF = specs(True, True, True); SP_ON1 = specs(False, False, False, 1.0)

gx = np.arange(0.5, 250, 1.0)
incF = pd.read_csv(EPAR/'income_trajectory_ssp.csv', encoding=ENC)
def fden(a, b, p):
    e = np.append(gx-0.5, gx[-1]+0.5)
    with np.errstate(divide='ignore'): F = np.where(e <= 0, 0, (1+(e*1e4/b)**(-a))**(-p))
    F[-1] = 1.0; return np.diff(F)
fp = pd.read_csv(POL/'fixed_tax_params.csv', encoding=ENC).set_index('key')['value']
M0 = float(fp['M0_kg']); BASEYR = int(fp['index_base_year']); KGRID = [float(x) for x in str(fp['kappa_2026_grid']).split(',')]
SSPS = ['SSP2', 'SSP5', 'SSP3']
def inc_level(reg, yr, scen): ro = incF[(incF.region == strip(reg)) & (incF.year == yr) & (incF.scenario == scen)].iloc[0]; return float(np.sum(gx*fden(ro.dagum_a, ro.dagum_b, ro.dagum_p)))
INC_IDX = {}
for ssp in SSPS:
    b = np.mean([inc_level(r, BASEYR, ssp) for r in REG])
    for yr in YEARS: INC_IDX[(ssp, yr)] = np.mean([inc_level(r, yr, ssp) for r in REG])/b

tax_rows = []
for kap in KGRID:
    for sc, (tech, income_on) in [('X11_both', ('on', True)), ('X00_neither', ('off', False))]:
        sd = SP_ON1 if tech == 'on' else SP_OFF
        for c in CLS:
            for y in YEARS:
                v = sd[(y, c)]; ky = kap*(INC_IDX[('SSP2', y)] if income_on else 1.0); tax = ky*max(v['Mc']-M0, 0)/1e4
                tax_rows.append((round(kap, 1), sc, c, y, round(v['Mc'], 1), round(max(v['Mc']-M0, 0), 1), round(ky, 1), round(tax, 4), round(tax/v['P']*100, 2) if v['P'] > 0 else 0))
pd.DataFrame(tax_rows, columns=['kappa_2026', 'scenario', 'segment', 'year', 'curb_mass_kg', 'excess_mass_kg', 'kappa_effective_cny_per_kg', 'fixed_tax_10k_cny', 'share_of_price_pct']).to_csv(OUT/'fixed_tax_rate_by_year.csv', index=False, encoding=ENC)
