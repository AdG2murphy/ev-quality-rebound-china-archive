from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parents[3]
ECON = BASE/'data_2'/'economic_model'; EPAR = ECON/'params'; ERAW = ECON/'raw'; EMID = ECON/'intermediate'
SKP = BASE/'data_2'/'cohort_fleet_model'/'params'; POL = BASE/'data_2'/'policy_response'/'params'
RHO = r'..\..\data\external\economic_params\battery_trajectory\params\density_extrapolation_params.csv'
OUT = BASE/'output_2'/'R4'/'combined'; OUT.mkdir(parents=True, exist_ok=True); ENC = 'utf-8-sig'
CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
YEARS = list(range(2025, 2061)); FX = 7.1429
BASELINES = ['B1', 'B2', 'B3', 'B4']

def a25(n):
    df = pd.read_csv(SKP/f'{n}.csv', encoding=ENC); df['vintage'] = df['vintage'].astype(str); r = df[df['vintage'] == '2025'].iloc[0]; return {c: float(r[c]) for c in CLS}
CURB25 = a25('curb_mass_by_segment_year'); CAP25 = a25('capacity_by_segment_year'); SLFP25 = a25('lfp_share_by_segment_year')
sc_s = pd.read_csv(ERAW/'tco_scalar_params.csv', encoding=ENC).set_index('key')['value'].astype(float)
HOLD = int(sc_s['hold_years']); Rd = sc_s['discount_rate']; VAT = sc_s['vat_rate']; ELEC = sc_s['elec_price_cny_per_kwh']; KMd = sc_s['mileage_km_yr']
INS_FIX = sc_s['insurance_fixed']; INS_RATE = sc_s['insurance_rate']; MAINT = sc_s['maintenance']; PARK = sc_s['parking']; VTAX = sc_s['vehicle_tax']; MK = sc_s['markup_m']
ANNU = sum((1+Rd)**-t for t in range(1, HOLD+1)); DISC_END = (1+Rd)**-HOLD
rvt = pd.read_csv(ERAW/'residual_recovery_price.csv', encoding=ENC); P_BODY = float(rvt[rvt['item'] == 'body_scrap']['price_cny_per_kg'].iloc[0])
P_LFP = float(rvt[(rvt['item'] == 'battery_recycle') & (rvt['chemistry'] == 'LFP')]['price_cny_per_kg'].iloc[0]); P_NCM = float(rvt[(rvt['item'] == 'battery_recycle') & (rvt['chemistry'] == 'NCM')]['price_cny_per_kg'].iloc[0])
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
M_A00 = CURB25['A00']; M_BAR = float(np.mean([CURB25[c] for c in CLS]))

apar = pd.read_csv(POL/'a_policy_params.csv', encoding=ENC).set_index('version'); DMIN, DMAX = float(apar.loc['strong', 'd_min']), float(apar.loc['strong', 'd_max'])
TAUS = [float(x) for x in str(pd.read_csv(POL/'a_scan_config.csv', encoding=ENC).set_index('key')['value']['tau_grid']).split(',')]
need = pd.read_csv(POL/'need_capacity.csv', encoding=ENC); NEED = {(x['baseline'], x['segment']): float(x['need_capacity_kwh']) for _, x in need.iterrows()}
MGRID = [float(x) for x in str(pd.read_csv(POL/'b_scan_config.csv', encoding=ENC).set_index('key')['value']['m_grid']).split(',')]
def r_of(bl, c, m): return min(CAP25[c], NEED[(bl, c)]*(1+m))/CAP25[c]

def ab_row(c, y, r, tau):
    bp_full = BP25[c]-(BP25[c]-bprice(c, y)); nb = NB25[c]-(NB25[c]-NB25[c]*max(FLOOR_NB, (1-R_NB)**(y-2025)))
    mbat_full = mb(c, y); ecr_full = ECR25[c]+B_MASS*((BODY25[c]+mb(c, y))-CURB25[c])/100
    bp_bat_B = bp_full*r; curb_B = BODY25[c]+mbat_full*r; ecr_B = ecr_full+B_MASS*(mbat_full*(r-1))/100; P_B = bp_bat_B+nb
    opex = ELEC*ecr_B/100*KMd+INS_FIX+P_B/(1+VAT)*INS_RATE*1e4+MAINT+PARK+VTAX
    tco_B = (P_B+ptax(P_B, y)+opex*ANNU/1e4-(RVN_BAT[c]*r+RVN_BODY[c]))/HOLD
    u = (curb_B-M_A00)/M_BAR; d = min(max(1-tau*u, DMIN), DMAX); Tc_B = P_B/(1+VAT)*0.10
    A_tax = 0.0 if y <= 2025 else (1-d)*Tc_B
    tco_AB = tco_B if y <= 2025 else tco_B + (A_tax-ptax(P_B, y))/HOLD
    return dict(r=r, capacity_B=CAP25[c]*r, curb_B=curb_B, ECR_B=ecr_B, u_B=u, rebate_d=d, price_B=P_B,
                full_tax_Tc_B=Tc_B, A_tax=A_tax, effective_rate_pct=(A_tax/P_B*100 if P_B > 0 else 0),
                TCO_B=tco_B, TCO_AB=tco_AB, effective_taxable_price_pct=(A_tax/(P_B/(1+VAT))*100 if P_B > 0 else 0))

rows = []
for bl in BASELINES:
    for m in MGRID:
        for tau in TAUS:
            for c in CLS:
                for y in YEARS:
                    r = 1.0 if y <= 2025 else r_of(bl, c, m)
                    d = ab_row(c, y, r, 0.0 if y <= 2025 else tau)
                    rows.append((bl, round(m, 3), round(tau, 1), c, y, round(d['r'], 4), round(d['capacity_B'], 3), round(d['curb_B'], 2),
                                 round(d['ECR_B'], 4), round(d['u_B'], 4), round(d['rebate_d'], 4), round(d['price_B'], 3),
                                 round(d['full_tax_Tc_B'], 4), round(d['A_tax'], 4), round(d['effective_rate_pct'], 2),
                                 round(d['TCO_B'], 4), round(d['TCO_AB'], 4), round(d['effective_taxable_price_pct'], 2)))
T = pd.DataFrame(rows, columns=['baseline', 'm', 'tau', 'segment', 'year', 'r', 'capacity_B', 'curb_B', 'ECR_B', 'u_B', 'rebate_d',
                                'price_B', 'full_tax_Tc_B', 'A_tax', 'effective_rate_pct', 'TCO_B', 'TCO_AB', 'effective_taxable_price_pct'])
T.to_csv(OUT/'combined_by_segment_m_tau.csv', index=False, encoding=ENC)
