from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logsumexp, expit, logit as _logit

BASE = Path(__file__).resolve().parents[3]
ECON = BASE/'data_2'/'economic_model'; EPAR = ECON/'params'; ERAW = ECON/'raw'; EMID = ECON/'intermediate'
SKP = BASE/'data_2'/'cohort_fleet_model'/'params'; POL = BASE/'data_2'/'policy_response'/'params'; R3F = BASE/'output_2'/'R3'/'forward'
R4 = BASE/'output_2'/'R4'; RHO = r'..\..\data\external\economic_params\battery_trajectory\params\density_extrapolation_params.csv'
ENC = 'utf-8-sig'; CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']; JIDX = {c: i for i, c in enumerate(CLS)}
REG = ['Shanghai', 'Beijing', 'Guangzhou', 'Shenzhen', 'Nanjing', 'Chengdu', 'Chongqing']; YEARS = list(range(2025, 2061)); FX = 7.1429
SSPS = ['SSP2', 'SSP5', 'SSP3']; BASELINES = ['B1', 'B2', 'B3', 'B4']; TARGETS = [23, 25]
ALPHA, WTP = 0.6, 2.5
strip = lambda r: r

sp = pd.read_csv(EPAR/'segment_choice_params.csv', encoding=ENC).set_index('params')['value']; ASC = {c: float(sp.get(f'ASC_{c}', 0.0)) for c in CLS}; BETA = float(sp['beta_ratio'])
GAM = pd.read_csv(EPAR/'city_gamma.csv', encoding=ENC).set_index('region')['gamma'].to_dict()
wdf = pd.read_csv(EPAR/'cfps_purchase_propensity.csv', encoding=ENC); gx = np.arange(0.5, 250, 1.0); PB = np.interp(gx, wdf['income_10kcny_2025disposable'], wdf['P_has_vehicle']); LOGIT_CFPS = _logit(np.clip(PB, 1e-6, 1-1e-6))
incF = pd.read_csv(EPAR/'income_trajectory_ssp.csv', encoding=ENC)
def a25(n): df = pd.read_csv(SKP/f'{n}.csv', encoding=ENC); df['vintage'] = df['vintage'].astype(str); r = df[df['vintage'] == '2025'].iloc[0]; return {c: float(r[c]) for c in CLS}
CURB25 = a25('curb_mass_by_segment_year'); CAP25 = a25('capacity_by_segment_year'); SLFP25 = a25('lfp_share_by_segment_year')
sc = pd.read_csv(ERAW/'tco_scalar_params.csv', encoding=ENC).set_index('key')['value'].astype(float)
HOLD = int(sc['hold_years']); Rd = sc['discount_rate']; VAT = sc['vat_rate']; ELEC = sc['elec_price_cny_per_kwh']; KMd = sc['mileage_km_yr']
INS_FIX = sc['insurance_fixed']; INS_RATE = sc['insurance_rate']; MAINT = sc['maintenance']; PARK = sc['parking']; VTAX = sc['vehicle_tax']; MK = sc['markup_m']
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
s25 = lib[(lib['model_year'] == '2025') & prc.notna()].copy(); s25['p'] = prc[s25.index]; MSRP = {c: float(s25[s25['cls'] == c]['p'].median()) for c in CLS}
dens = pd.read_csv(EPAR/'battery_density_trajectory_params.csv', encoding=ENC).set_index('chemistry'); B_MASS = float(pd.read_csv(BASE/'data_2'/'service_redundancy'/'raw'/'forward_model_coefficients.csv', encoding=ENC).query("coef=='b_mass'")['value'].iloc[0])
rhoN = pd.read_csv(RHO, encoding=ENC).set_index('chemistry')['rho_2025_fit']; RHO_LFP = float(rhoN['LFP']); RHO_NCM = float(rhoN['NCM'])
def bprice(c, y): uc = SLFP25[c]*LFPc[int(y)] + (1-SLFP25[c])*NCMc[int(y)]; return uc*FX*(1+MK)*CAP25[c]/1e4
BP25 = {c: bprice(c, 2025) for c in CLS}; NB25 = {c: MSRP[c]*DISCn-BP25[c] for c in CLS}
def rtr(s, y): r0 = float(dens.loc[s, 'rho_2025_pack']); rm = float(dens.loc[s, 'rho_max']); g = float(dens.loc[s, 'g_rate']); return rm-(rm-r0)*(1-g)**(y-2025)
def mb(c, y): s = SLFP25[c]; return CAP25[c]*1000*(s/rtr('LFP', y)+(1-s)/rtr('NCM', y))
BODY25 = {c: CURB25[c]-mb(c, 2025) for c in CLS}
RVN_full = {c: ((CAP25[c]*1000*SLFP25[c]/RHO_LFP*P_LFP+CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM*P_NCM)/1e4+(CURB25[c]-CAP25[c]*1000*SLFP25[c]/RHO_LFP-CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM)*P_BODY/1e4)*DISC_END for c in CLS}
RVN_BAT = {c: (CAP25[c]*1000*SLFP25[c]/RHO_LFP*P_LFP+CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM*P_NCM)/1e4*DISC_END for c in CLS}
RVN_BODY = {c: (CURB25[c]-CAP25[c]*1000*SLFP25[c]/RHO_LFP-CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM)*P_BODY/1e4*DISC_END for c in CLS}
M_A00 = CURB25['A00']; M_BAR = float(np.mean([CURB25[c] for c in CLS]))
apar = pd.read_csv(POL/'a_policy_params.csv', encoding=ENC).set_index('version'); DH = (float(apar.loc['strong', 'd_min']), float(apar.loc['strong', 'd_max'])); DM = (float(apar.loc['mild', 'd_min']), float(apar.loc['mild', 'd_max']))
TAUS = [float(x) for x in str(pd.read_csv(POL/'a_scan_config.csv', encoding=ENC).set_index('key')['value']['tau_grid']).split(',')]
NEED = {(x['baseline'], x['segment']): float(x['need_capacity_kwh']) for _, x in pd.read_csv(POL/'need_capacity.csv', encoding=ENC).iterrows()}
MGRID = [float(x) for x in str(pd.read_csv(POL/'b_scan_config.csv', encoding=ENC).set_index('key')['value']['m_grid']).split(',')]
fp = pd.read_csv(POL/'fixed_tax_params.csv', encoding=ENC).set_index('key')['value']; M0F = float(fp['M0_kg']); KGRID = [float(x) for x in str(fp['kappa_2026_grid']).split(',')]
def r_of(bl, c, m): return min(CAP25[c], NEED[(bl, c)]*(1+m))/CAP25[c]

def specs(tech):
    o = {}
    for c in CLS:
        for y in YEARS:
            if tech == 'off': bp = BP25[c]; nb = NB25[c]; mbat = mb(c, 2025); ecr = ECR25[c]; Mc = CURB25[c]
            else: bp = BP25[c]-(BP25[c]-bprice(c, y)); nb = NB25[c]-(NB25[c]-NB25[c]*max(FLOOR_NB, (1-R_NB)**(y-2025))); mbat = mb(c, y); ecr = ECR25[c]+B_MASS*((BODY25[c]+mbat)-CURB25[c])/100; Mc = BODY25[c]+mbat
            P = bp+nb; opex = ELEC*ecr/100*KMd+INS_FIX+P/(1+VAT)*INS_RATE*1e4+MAINT+PARK+VTAX
            o[(y, c)] = dict(bp=bp, nb=nb, mbat=mbat, ecr_full=ecr, Mc=Mc, P=P, TCO=(P+ptax(P, y)+opex*ANNU/1e4-RVN_full[c])/HOLD)
    return o
SP = {'off': specs('off'), 'on': specs('on')}
def cut(spc, c, y, r):
    v = spc[(y, c)]; P = v['bp']*r+v['nb']; curb = BODY25[c]+v['mbat']*r; ecr = v['ecr_full']+B_MASS*(v['mbat']*(r-1))/100
    opex = ELEC*ecr/100*KMd+INS_FIX+P/(1+VAT)*INS_RATE*1e4+MAINT+PARK+VTAX
    return dict(tco=(P+ptax(P, y)+opex*ANNU/1e4-(RVN_BAT[c]*r+RVN_BODY[c]))/HOLD, ecr=ecr, cap=CAP25[c]*r, curb=curb, P=P)
def a_tax(curb, P, tau, dd): u = (curb-M_A00)/M_BAR; d = min(max(1-tau*u, dd[0]), dd[1]); return (1-d)*P/(1+VAT)*0.10

def fden(a, b, p):
    e = np.append(gx-0.5, gx[-1]+0.5)
    with np.errstate(divide='ignore'): F = np.where(e <= 0, 0, (1+(e*1e4/b)**(-a))**(-p))
    F[-1] = 1.0; return np.diff(F)
DENS = {(reg, yr, ssp): fden(*incF[(incF.region == strip(reg)) & (incF.year == yr) & (incF.scenario == ssp)].iloc[0][['dagum_a', 'dagum_b', 'dagum_p']]) for reg in REG for yr in YEARS for ssp in SSPS}
INC_IDX = {}
for ssp in SSPS:
    b = np.mean([np.sum(gx*DENS[(r, 2026, ssp)]) for r in REG])
    for yr in YEARS: INC_IDX[(ssp, yr)] = np.mean([np.sum(gx*DENS[(r, yr, ssp)]) for r in REG])/b

_h = pd.read_csv(EMID/'annualized_tco_historical.csv', encoding=ENC)
TCO22 = {r['segment']: float(r['annualized_tco_10kcny']) for _, r in _h[_h['year'] == 2022].iterrows()}
ECR22 = {r['segment']: float(r['ECR_kWh100km']) for _, r in _h[_h['year'] == 2022].iterrows()}
_cap = pd.read_csv(SKP/'capacity_by_segment_year.csv', encoding=ENC).set_index('vintage')
def _cap22(c):
    v = _cap.loc['2022', c]; return float(v) if pd.notna(v) else None
G22 = {c: (_cap22(c)/ECR22[c] if (c in ECR22 and _cap22(c) is not None and ECR22[c]) else None) for c in CLS}
_av22 = [c for c in CLS if c in TCO22]
IV2022 = logsumexp(np.array([ASC[c] + BETA*TCO22[c]/gx for c in _av22]), axis=0)

def iv_y(tco_dict, Gfn, y):
    U = []
    for c in CLS:
        gap = (G22[c]-Gfn(c, y)) if G22[c] is not None else 0.0
        tt = tco_dict[(y, c)] + WTP*gap/15.0
        U.append(ASC[c] + BETA*tt/gx)
    return logsumexp(np.array(U), axis=0)
def Py(tco_dict, Gfn):
    return {y: (PB if y <= 2025 else expit(LOGIT_CFPS - ALPHA*(IV2022 - iv_y(tco_dict, Gfn, y)))) for y in YEARS}

def predf(w, P, gam):
    V = np.array([ASC[c] for c in CLS])[:, None] + BETA*np.array(P)[:, None]/gx[None, :] + gam*np.array([JIDX[c] for c in CLS])[:, None]
    V -= V.max(0); e = np.exp(V); r = ((e/e.sum(0))*w[None, :]).sum(1); return r/r.sum()
sk = pd.read_csv(SKP/'skeleton.csv', encoding=ENC); new25 = sk[(sk['obs_year'].astype(str) == '2025') & (sk['vintage'].astype(str) == '2025')]
OBS25 = {reg: np.array([float((new25[new25['region'] == reg].groupby('segment')['stock_vehicles'].sum()/new25[new25['region'] == reg]['stock_vehicles'].sum()).get(c, 0.0)) for c in CLS]) for reg in REG}
def build(tco, Pad, income_on, ssp):
    out = {}
    for reg in REG:
        gam = GAM.get(reg, 0.0); w25 = DENS[(reg, 2025, ssp)]*PB; w25 /= w25.sum(); m25 = predf(w25, [tco[(2025, c)] for c in CLS], gam); yrs = {}
        for yr in YEARS:
            yi = yr if income_on else 2025; w = DENS[(reg, yi, ssp)]*Pad[yr]; w /= w.sum()
            m = predf(w, [tco[(yr, c)] for c in CLS], gam); s = OBS25[reg]+(m-m25); s = np.clip(s, 0, None); yrs[yr] = s/s.sum()
        out[reg] = yrs
    return out

sv3 = pd.read_csv(R3F/'per_vehicle_perkm_by_segment_year.csv', encoding=ENC); CARB = sorted(set(zip(sv3['ef_scenario'], sv3['s_rec_tier'], sv3['phi_tier'])))
def sv_arr(df):
    out = {}
    for reg in REG:
        g = df[df.region == reg]; A = np.full((len(YEARS), len(CARB), 6), np.nan)
        for _, x in g.iterrows():
            yi = int(x['year'])-2025
            if 0 <= yi < len(YEARS): A[yi, CARB.index((x['ef_scenario'], x['s_rec_tier'], x['phi_tier'])), JIDX[x['segment']]] = x['per_vehicle_perkm']
        out[reg] = A
    return out
SV_A = sv_arr(sv3)
_b2 = pd.read_parquet(R4/'capacity_standard'/'cut_per_vehicle_perkm_trace.parquet')
SV_B = {(bl, round(m, 3)): sv_arr(_b2[(_b2.baseline == bl) & (np.isclose(_b2.m, m))].rename(columns={'per_vehicle_perkm': 'per_vehicle_perkm'})) for bl in BASELINES for m in MGRID}

def Gnopol(spc): return lambda c, y: CAP25[c]/spc[(y, c)]['ecr_full']
def Gpol_from_capecr(capecr): return lambda c, y: capecr[(y, c)][0]/capecr[(y, c)][1]
def loss_pct(Pnopol, Ppol, reg, yr, ssp):
    d = DENS[(reg, yr, ssp)]; return 100*np.sum(d*(Pnopol[yr]-Ppol[yr]))/np.sum(d*Pnopol[yr])
def fleet_agg(res, sv, ssplist):
    pk = []; cb = []
    for reg in REG:
        for yr in YEARS:
            yi = yr-2025; vals = []; cbs = []
            for ssp in ssplist:
                s = res[ssp][reg][yr]; p = (sv[reg][yi]*s[None, :]).sum(1); vals.append(p)
                if yr == 2060: cbs.append((ssp, p))
            v = np.concatenate(vals); row = [reg, yr, len(v), round(float(np.nanmean(v)), 3), round(float(np.nanmin(v)), 3), round(float(np.nanmax(v)), 3)]
            for t in TARGETS: row.append(round(100*np.nanmean(v <= t), 1))
            ctr = float(vals[ssplist.index('SSP2')][CARB.index(('S1', 'mid', 'mid'))]); row.append(round(ctr, 3))
            pk.append(row)
            for ssp, p in cbs:
                for ci, (ef, sr, ph) in enumerate(CARB): cb.append([reg, ssp, ef, sr, ph, round(float(p[ci]), 3)])
    return pk, cb

SC_DEF = {'X00_neither': ('off', False), 'X10_income_only': ('off', True), 'X01_cost_only': ('on', False), 'X11_both': ('on', True)}

def run_family(fam_name, outdir, knobs, tagcols):
    (outdir/'coupled').mkdir(parents=True, exist_ok=True)
    LR = []; PK = []; CB = []; SH = []
    for sc, (tech, income_on) in SC_DEF.items():
        spc = SP[tech]; ssplist = SSPS if income_on else ['SSP2']
        tco_nopol = {k2: v['TCO'] for k2, v in spc.items()}; Pnopol = Py(tco_nopol, Gnopol(spc))
        for tagvals, tco_fn, capecr_fn, svkey in knobs:
            capecr = capecr_fn(spc) if capecr_fn else None; sv = SV_A if svkey is None else SV_B[svkey]
            Gfn_pol = Gpol_from_capecr(capecr) if capecr else Gnopol(spc)
            res = {}
            for ssp in ssplist:
                tco = tco_fn(spc, ssp, income_on); Ppol = Py(tco, Gfn_pol)
                for reg in REG:
                    for yr in YEARS: LR.append([sc, *tagvals, reg, yr, ssp, round(loss_pct(Pnopol, Ppol, reg, yr, ssp), 4)])
                res[ssp] = build(tco, Ppol, income_on, ssp)
            pk, cb = fleet_agg(res, sv, ssplist)
            for r in pk: PK.append([sc, *tagvals]+r)
            for r in cb: CB.append([sc, *tagvals]+r)
            for ssp in ssplist:
                for reg in REG:
                    for yr in YEARS:
                        s = res[ssp][reg][yr]
                        for i, c in enumerate(CLS): SH.append([sc, *tagvals, ssp, reg, yr, c, round(float(s[i]), 6)])
    pd.DataFrame(LR, columns=['scenario']+tagcols+['region', 'year', 'SSP', 'adoption_loss_pct']).to_csv(outdir/'adoption_loss_by_year.csv', index=False, encoding=ENC)
    pd.DataFrame(PK, columns=['scenario']+tagcols+['region', 'year', 'n_combos', 'perkm_mean', 'perkm_min', 'perkm_max', 'meet_rate_23', 'meet_rate_25', 'central']).to_csv(outdir/'coupled'/f'{fam_name}_perkm_by_year.csv', index=False, encoding=ENC)
    pd.DataFrame(CB, columns=['scenario']+tagcols+['region', 'SSP', 'ef_scenario', 's_rec_tier', 'phi_tier', 'fleet_perkm']).to_csv(outdir/'coupled'/f'{fam_name}_fleet_combo_2060.csv', index=False, encoding=ENC)
    pd.DataFrame(SH, columns=['scenario']+tagcols+['SSP', 'region', 'year', 'segment', 'share']).to_parquet(outdir/'coupled'/f'{fam_name}_share_trace.parquet', index=False)

A_knobs = []
for ver, dd in [('strong', DH), ('mild', DM)]:
    for tau in TAUS:
        A_knobs.append(([ver, round(tau, 1)], (lambda spc, ssp, io, dd=dd, tau=tau: {(y, c): (spc[(y, c)]['TCO'] if y <= 2025 else spc[(y, c)]['TCO']+(a_tax(spc[(y, c)]['Mc'], spc[(y, c)]['P'], tau, dd)-ptax(spc[(y, c)]['P'], y))/HOLD) for c in CLS for y in YEARS}), None, None))
run_family('weight_tax', R4/'weight_tax', A_knobs, ['version', 'tau'])
F_knobs = [([round(kap, 1)], (lambda spc, ssp, io, kap=kap: {(y, c): (spc[(y, c)]['TCO'] if y <= 2025 else spc[(y, c)]['TCO']+(kap*(INC_IDX[(ssp, y)] if io else 1.0))*max(spc[(y, c)]['Mc']-M0F, 0)/1e4/HOLD) for c in CLS for y in YEARS}), None, None) for kap in KGRID]
run_family('fixed_tax', R4/'fixed_tax', F_knobs, ['kappa_2026'])
def B_tco_fn(bl, m): return lambda spc, ssp, io: {(y, c): cut(spc, c, y, (1.0 if y <= 2025 else r_of(bl, c, m)))['tco'] for c in CLS for y in YEARS}
def B_cap_fn(bl, m): return lambda spc: {(y, c): (lambda cu: (cu['cap'], cu['ecr']))(cut(spc, c, y, (1.0 if y <= 2025 else r_of(bl, c, m)))) for c in CLS for y in YEARS}
B_knobs = [([bl, round(m, 3)], B_tco_fn(bl, m), B_cap_fn(bl, m), (bl, round(m, 3))) for bl in BASELINES for m in MGRID]
run_family('capacity_standard', R4/'capacity_standard', B_knobs, ['baseline', 'm'])
def AB_tco_fn(bl, m, tau):
    def f(spc, ssp, io):
        o = {}
        for c in CLS:
            for y in YEARS:
                r = 1.0 if y <= 2025 else r_of(bl, c, m); cu = cut(spc, c, y, r)
                o[(y, c)] = cu['tco'] if y <= 2025 else cu['tco']+(a_tax(cu['curb'], cu['P'], tau, DH)-ptax(cu['P'], y))/HOLD
        return o
    return f
AB_knobs = [([bl, round(m, 3), round(tau, 1)], AB_tco_fn(bl, m, tau), B_cap_fn(bl, m), (bl, round(m, 3))) for bl in BASELINES for m in MGRID for tau in TAUS]
run_family('combined', R4/'combined', AB_knobs, ['baseline', 'm', 'tau'])
