from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[3]
ECON = BASE/'data_2'/'economic_model'; EPAR = ECON/'params'; ERAW = ECON/'raw'; EMID = ECON/'intermediate'
SKP = BASE/'data_2'/'cohort_fleet_model'/'params'
POL = BASE/'data_2'/'policy_response'/'params'
RHO = r'..\..\data\external\economic_params\battery_trajectory\params\density_extrapolation_params.csv'
OUT = BASE/'output_2'/'R4'/'capacity_standard'; OUT.mkdir(parents=True, exist_ok=True)
ENC = 'utf-8-sig'
CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
YEARS = list(range(2025, 2061)); FX = 7.1429
BASELINES = ['B1', 'B2', 'B3', 'B4']

def attr25(name):
    df = pd.read_csv(SKP/f'{name}.csv', encoding=ENC); df['vintage'] = df['vintage'].astype(str)
    row = df[df['vintage'] == '2025'].iloc[0]; return {c: float(row[c]) for c in CLS}
CURB25 = attr25('curb_mass_by_segment_year'); CAP25 = attr25('capacity_by_segment_year'); SLFP25 = attr25('lfp_share_by_segment_year')

sc_sclr = pd.read_csv(ERAW/'tco_scalar_params.csv', encoding=ENC).set_index('key')['value'].astype(float)
HOLD = int(sc_sclr['hold_years']); Rd = sc_sclr['discount_rate']; VAT = sc_sclr['vat_rate']; ELEC = sc_sclr['elec_price_cny_per_kwh']
KMd = sc_sclr['mileage_km_yr']; INS_FIX = sc_sclr['insurance_fixed']; INS_RATE = sc_sclr['insurance_rate']
MAINT = sc_sclr['maintenance']; PARK = sc_sclr['parking']; VTAX = sc_sclr['vehicle_tax']; MK = sc_sclr['markup_m']
ANNU = sum((1+Rd)**-t for t in range(1, HOLD+1)); DISC_END = (1+Rd)**-HOLD
rvt = pd.read_csv(ERAW/'residual_recovery_price.csv', encoding=ENC); P_BODY = float(rvt[rvt['item'] == 'body_scrap']['price_cny_per_kg'].iloc[0])
P_LFP = float(rvt[(rvt['item'] == 'battery_recycle') & (rvt['chemistry'] == 'LFP')]['price_cny_per_kg'].iloc[0])
P_NCM = float(rvt[(rvt['item'] == 'battery_recycle') & (rvt['chemistry'] == 'NCM')]['price_cny_per_kg'].iloc[0])
rules = pd.read_csv(ERAW/'purchase_tax_rules.csv', encoding=ENC)
def ptax(P, yr):
    m = rules[(rules['start_year'] <= yr) & (rules['end_year'] >= yr)]; r = m.iloc[0] if len(m) else rules.iloc[-1]; b = P/(1+VAT)
    return 0.0 if r['treatment'] == 'full_exempt' else (max(0.0, b*0.1-r['cap_10k']) if r['treatment'] == 'exempt' else (b*0.1-min(b*0.1/2, r['cap_10k']) if r['treatment'] == 'half' else b*0.1))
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
RVN_BAT = {c: (CAP25[c]*1000*SLFP25[c]/RHO_LFP*P_LFP+CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM*P_NCM)/1e4*DISC_END for c in CLS}
RVN_BODY = {c: (CURB25[c]-CAP25[c]*1000*SLFP25[c]/RHO_LFP-CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM)*P_BODY/1e4*DISC_END for c in CLS}

def tco_cut(c, y, tech, k, r):
    bp_full = BP25[c] if tech == 'off' else BP25[c]-k*(BP25[c]-bprice(c, y))
    nb = NB25[c] if tech == 'off' else NB25[c]-k*(NB25[c]-NB25[c]*max(FLOOR_NB, (1-R_NB)**(y-2025)))
    mbat_full = mb(c, 2025) if tech == 'off' else mb(c, y)
    curb_full = CURB25[c] if tech == 'off' else BODY25[c]+mb(c, y)
    ecr_full = ECR25[c] if tech == 'off' else ECR25[c]+B_MASS*(curb_full-CURB25[c])/100
    P_full = bp_full+nb
    def TCO(bp_bat, ecr, rvn_bat):
        P = bp_bat+nb; opex = ELEC*ecr/100*KMd+INS_FIX+P/(1+VAT)*INS_RATE*1e4+MAINT+PARK+VTAX
        return (P+ptax(P, y)+opex*ANNU/1e4-(rvn_bat+RVN_BODY[c]))/HOLD, P
    TCO_full, _ = TCO(bp_full, ecr_full, RVN_BAT[c])
    bp_bat_B = bp_full*r
    curb_B = BODY25[c]+mbat_full*r
    ecr_B = ecr_full + B_MASS*(mbat_full*(r-1))/100
    TCO_B, P_B = TCO(bp_bat_B, ecr_B, RVN_BAT[c]*r)
    d_price = (bp_bat_B-bp_full)/HOLD
    d_tax = (ptax(P_B, y)-ptax(P_full, y))/HOLD
    d_opex = ((ELEC*(ecr_B-ecr_full)/100*KMd + (P_B-P_full)/(1+VAT)*INS_RATE*1e4)*ANNU/1e4)/HOLD
    d_resid = (-(RVN_BAT[c]*r-RVN_BAT[c]))/HOLD
    return dict(TCO_full=TCO_full, TCO_B=TCO_B, curb_B=curb_B, mbat_B=mbat_full*r, ecr_full=ecr_full, ecr_B=ecr_B,
                d_price=d_price, d_tax=d_tax, d_opex=d_opex, d_resid=d_resid)

need = pd.read_csv(POL/'need_capacity.csv', encoding=ENC)
NEED = {(r['baseline'], r['segment']): float(r['need_capacity_kwh']) for _, r in need.iterrows()}
MGRID = [float(x) for x in str(pd.read_csv(POL/'b_scan_config.csv', encoding=ENC).set_index('key')['value']['m_grid']).split(',')]
gbp = pd.read_csv(POL/'gb36980_limit.csv', encoding=ENC).set_index('key')['value']
def gb_limit(cm):
    lo = float(gbp['lower_kwh100km']); hi = float(gbp['upper_kwh100km']); sl = float(gbp['slope_per_kg']); anc = float(gbp['mass_anchor_kg']); itc = float(gbp['intercept_kwh100km'])
    dn = float(gbp['lower_knee_kg']); up = float(gbp['upper_knee_kg']); sf = float(gbp['special_factor'])
    return (lo if cm <= dn else (hi if cm > up else sl*(cm-anc)+itc))*sf
def r_of(bl, c, m): cap_B = min(CAP25[c], NEED[(bl, c)]*(1+m)); return cap_B/CAP25[c]
def r_y(bl, c, m, y): return 1.0 if y <= 2025 else r_of(bl, c, m)

t1_rows = []
for bl in BASELINES:
    for m in MGRID:
        for c in CLS:
            for y in YEARS:
                r = r_y(bl, c, m, y)
                s = tco_cut(c, y, 'on', 1.0, r)
                ecr_B = s['ecr_B']; cm_B = s['curb_B']; gblim = gb_limit(cm_B)
                t1_rows.append((bl, round(m, 3), c, y, round(r, 4), round((1-r)*100, 2),
                                round(CAP25[c]*r, 3), round(s['mbat_B'], 2), round(cm_B, 2), round(ecr_B, 4),
                                round((s['ecr_full']-ecr_B), 4), round(gblim, 3), round(gblim-ecr_B, 3),
                                round(s['TCO_full'], 4), round(s['TCO_B'], 4),
                                round(s['d_price'], 4), round(s['d_tax'], 4), round(s['d_opex'], 4), round(s['d_resid'], 4)))
T1 = pd.DataFrame(t1_rows, columns=['baseline', 'm', 'segment', 'year', 'r', 'f_reflow_pct', 'capacity_B', 'battery_mass_B', 'curb_B', 'ECR_B',
                                    'ECR_improvement', 'implied_GB_limit', 'GB_margin', 'TCO_full', 'TCO_B',
                                    'd_purchase_price', 'd_purchase_tax', 'd_opex', 'd_residual_value'])
T1.to_csv(OUT/'capacity_standard_by_segment_m.csv', index=False, encoding=ENC)
