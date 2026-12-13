import pandas as pd, numpy as np
from pathlib import Path

MOD = Path(__file__).resolve().parents[1]; ROOT = MOD.parent
RAW = MOD/"raw"; PAR = MOD/"params"; MID = MOD/"intermediate"
SKP = ROOT/"cohort_fleet_model"/"params"
RHO = r'..\..\data\external\economic_params\battery_trajectory\params\density_extrapolation_params.csv'
ENC = 'utf-8-sig'
CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']

sc = pd.read_csv(RAW/'TCO_scalar_params.csv', encoding=ENC).set_index('params')['value'].astype(float)
HOLD = int(sc['holding_years_year']); R = sc['discount_rate_actual']; VAT = sc['vat_rate']
ELEC = sc['electricity_price_mix_CNYpkWh']; KM = sc['mileage_kmyr']
INS_FIX = sc['insurance_fixed_cny_peryear']; INS_RATE = sc['insurance_price_rate']
MAINT = sc['maintenance_cny_peryear']; PARK = sc['parking_cny_peryear']; VTAX = sc['vehicle_vessel_tax_cny_peryear']
ANNU = sum((1 + R) ** -t for t in range(1, HOLD + 1))
DISC_END = (1 + R) ** -HOLD

rv = pd.read_csv(RAW/'TCO_residual_recovery_unit_price.csv', encoding=ENC)
P_BODY = float(rv[rv['term'] == 'body_scrap_steel']['unit_price_cny_perkg'].iloc[0])
P_LFP  = float(rv[(rv['term'] == 'battery_recycling') & (rv['chemistry'] == 'LFP')]['unit_price_cny_perkg'].iloc[0])
P_NCM  = float(rv[(rv['term'] == 'battery_recycling') & (rv['chemistry'] == 'NCM')]['unit_price_cny_perkg'].iloc[0])

rules = pd.read_csv(RAW/'TCO_purchase_tax_rules.csv', encoding=ENC)
TAX_RATE = 0.10
def purchase_tax(P_wan, yr):
    m = rules[(rules['start_year'] <= yr) & (rules['end_year'] >= yr)]
    r = m.iloc[0] if len(m) else rules.iloc[-1]
    base = P_wan / (1 + VAT)
    if r['process'] == 'full_exempt':
        return 0.0
    if r['process'] == 'exempt':
        return max(0.0, base * TAX_RATE - r['rebate_cap_10kcny'])
    if r['process'] == 'halved':
        return base * TAX_RATE - min(base * TAX_RATE / 2, r['rebate_cap_10kcny'])
    return base * TAX_RATE

def attr(name):
    df = pd.read_csv(SKP/f'{name}.csv', encoding=ENC)
    df = df[df['vintage'].astype(str).str.isdigit()].copy()
    df['vintage'] = df['vintage'].astype(int)
    return df.set_index('vintage')
cap, mass, lfp = attr('capacity_by_segment_year'), attr('curb_mass_by_segment_year'), attr('lfp_share_by_segment_year')
ecr = pd.read_csv(SKP/'ecr_by_segment.csv', encoding=ENC).set_index('segment')['ecr_kWh_100km']
rho = pd.read_csv(RHO, encoding=ENC).set_index('chemistry')['rho_2025_fit']
RHO_LFP, RHO_NCM = float(rho['LFP']), float(rho['NCM'])

dens = pd.read_csv(PAR/'battery_density_trajectory_params.csv', encoding=ENC).set_index('chemistry')
coef = pd.read_csv(ROOT/'redundancy_params'/'raw'/'coef_forward_model.csv', encoding=ENC)
B_MASS = float(coef[coef['coef'] == 'b_mass']['value'].iloc[0])
def rho_traj(sys, y):
    r0 = float(dens.loc[sys, 'rho_2025_packlevel']); rmax = float(dens.loc[sys, 'rho_max']); g = float(dens.loc[sys, 'gevolution_rate'])
    return rmax - (rmax - r0) * (1 - g) ** (y - 2025)
CAP25  = {c: float(cap.loc[2025, c]) for c in CLS}
S25    = {c: float(lfp.loc[2025, c]) for c in CLS}
CURB25 = {c: float(mass.loc[2025, c]) for c in CLS}
ECR25  = {c: float(ecr[c]) for c in CLS}
def m_batt_traj(c, y):
    s = S25[c]; return CAP25[c] * 1000 * (s / rho_traj('LFP', y) + (1 - s) / rho_traj('NMC', y))
BODY25 = {c: CURB25[c] - m_batt_traj(c, 2025) for c in CLS}
def ecr_fwd(c, y):
    curb_y = BODY25[c] + m_batt_traj(c, y)
    return ECR25[c] + B_MASS * (curb_y - CURB25[c]) / 100

def tco_row(cls, yr, P_wan, attr_yr, ecr_val):
    C = cap.loc[attr_yr, cls]; M = mass.loc[attr_yr, cls]; s = lfp.loc[attr_yr, cls]
    if pd.isna(C) or pd.isna(P_wan):
        return None
    tax = purchase_tax(P_wan, yr)
    opex = (ELEC * ecr_val / 100 * KM
            + INS_FIX + P_wan / (1 + VAT) * INS_RATE * 1e4
            + MAINT + PARK + VTAX)
    opex_npv = opex * ANNU / 1e4
    m_lfp = C * 1000 * s / RHO_LFP; m_ncm = C * 1000 * (1 - s) / RHO_NCM
    rv_batt = (m_lfp * P_LFP + m_ncm * P_NCM) / 1e4
    rv_body = (M - m_lfp - m_ncm) * P_BODY / 1e4
    rv_npv = (rv_batt + rv_body) * DISC_END
    tco = (P_wan + tax + opex_npv - rv_npv) / HOLD
    return {'segment': cls, 'purchase_price_10kcny': round(P_wan, 4), 'purchase_tax_10kcny': round(tax, 4),
            'operation_npv_10kcny': round(opex_npv, 4), 'resale_npv_10kcny': round(rv_npv, 4),
            'battery_resale_undiscounted_10kcny': round(rv_batt, 4), 'ECR_kWh100km': round(ecr_val, 4),
            'annualized_tco_10kcny': round(tco, 4)}

priceH = pd.read_csv(MID/'historical_segment_price.csv', encoding=ENC)
rowsH = []
for _, pr in priceH.iterrows():
    yr, cls = int(pr['model_year']), pr['segment']
    r = tco_row(cls, yr, pr['msrp_median_202510kcny'], attr_yr=yr, ecr_val=float(ecr[cls]))
    if r: rowsH.append({'year': yr, **r})
outH = pd.DataFrame(rowsH); outH.to_csv(MID/'annualized_tco_historical.csv', index=False, encoding=ENC)

vt = pd.read_csv(PAR/'vehicle_price_trajectory.csv', encoding=ENC)
rowsF = []
for _, pr in vt.iterrows():
    y = int(pr['year']); cls = pr['segment']
    r = tco_row(cls, y, pr['purchase_price_10kcny'], attr_yr=2025, ecr_val=ecr_fwd(cls, y))
    if r: rowsF.append({'k': float(pr['k']), 'year': y, **r})
outF = pd.DataFrame(rowsF); outF.to_csv(PAR/'annualized_tco_by_year.csv', index=False, encoding=ENC)
