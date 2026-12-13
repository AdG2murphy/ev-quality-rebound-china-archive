import pandas as pd, numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
ECON = BASE/'data_2'/'economic_model'; EPAR = ECON/'params'; ERAW = ECON/'raw'; EMID = ECON/'intermediate'
SKP  = BASE/'data_2'/'cohort_fleet_model'/'params'
RHO  = r'..\..\data\external\economic_params\battery_trajectory\params\density_extrapolation_params.csv'
OUT  = BASE/'output_2'/'R2'; OUT.mkdir(parents=True, exist_ok=True)
ENC  = 'utf-8-sig'
CLS  = ['A00','A0','A','B','C','D']; JIDX = {c: i for i, c in enumerate(CLS)}
REG  = ['Shanghai','Beijing','Guangzhou','Shenzhen','Nanjing','Chengdu','Chongqing']
YEARS= list(range(2025, 2061)); FX = 7.1429; SCEN = 'SSP2'; BASELINES = ['B1','B2','B3','B4']; PRIMARY = 'B3'
strip = lambda r: r

sp  = pd.read_csv(EPAR/'segment_choice_params.csv', encoding=ENC).set_index('params')['value']
ASC = {c: float(sp.get(f'ASC_{c}', 0.0)) for c in CLS}
BETA = {'central': float(sp['beta_ratio']), 'low': float(sp['beta_ratio_low']), 'high': float(sp['beta_ratio_high'])}
GAM = pd.read_csv(EPAR/'city_gamma.csv', encoding=ENC).set_index('region')['gamma'].to_dict()
wdf = pd.read_csv(EPAR/'cfps_purchase_propensity.csv', encoding=ENC)
gx  = np.arange(0.5, 250, 1.0); PB = np.interp(gx, wdf['income_10kcny_2025disposable'], wdf['P_has_vehicle'])
incF = pd.read_csv(EPAR/'income_trajectory_ssp.csv', encoding=ENC)

def attr25(name):
    df = pd.read_csv(SKP/f'{name}.csv', encoding=ENC); df['vintage'] = df['vintage'].astype(str)
    row = df[df['vintage']=='2025'].iloc[0]; return {c: float(row[c]) for c in CLS}
CURB25 = attr25('curb_mass_by_segment_year'); CAP25 = attr25('capacity_by_segment_year')

_fa = pd.read_csv(BASE/'output_2'/'R1'/'newcar_redundancy_mass_baseline_segment_year.csv', encoding=ENC)
_fa = _fa[_fa['vintage'].astype(str)=='2025']
REDU_MASS = {(r['baseline'], r['cls']): float(r['metal_redundancy_kg']) for _, r in _fa.iterrows()}
_fb = pd.read_csv(BASE/'output_2'/'R1'/'newcar_redundancy_battery_baseline_city_segment_year.csv', encoding=ENC)
_fb = _fb[_fb['vintage'].astype(str)=='2025']
REDU_BAT = {(r['baseline'], r['region'], r['cls']): float(r['redundant_battery_kWh_mean']) for _, r in _fb.iterrows()}
def _rb(B, reg, c): return REDU_BAT.get((B, reg, c), 0.0)
def _rm(B, c): return REDU_MASS.get((B, c), 0.0)

sc_sclr = pd.read_csv(ERAW/'TCO_scalar_params.csv', encoding=ENC).set_index('params')['value'].astype(float)
HOLD=int(sc_sclr['holding_years_year']); Rd=sc_sclr['discount_rate_actual']; VAT=sc_sclr['vat_rate']; ELEC=sc_sclr['electricity_price_mix_CNYpkWh']
KMd=sc_sclr['mileage_kmyr']; INS_FIX=sc_sclr['insurance_fixed_cny_peryear']; INS_RATE=sc_sclr['insurance_price_rate']
MAINT=sc_sclr['maintenance_cny_peryear']; PARK=sc_sclr['parking_cny_peryear']; VTAX=sc_sclr['vehicle_vessel_tax_cny_peryear']; MK=sc_sclr['margin_m']
ANNU=sum((1+Rd)**-t for t in range(1,HOLD+1)); DISC_END=(1+Rd)**-HOLD
rvt=pd.read_csv(ERAW/'TCO_residual_recovery_unit_price.csv',encoding=ENC); P_BODY=float(rvt[rvt['term']=='body_scrap_steel']['unit_price_cny_perkg'].iloc[0])
P_LFP=float(rvt[(rvt['term']=='battery_recycling')&(rvt['chemistry']=='LFP')]['unit_price_cny_perkg'].iloc[0]); P_NCM=float(rvt[(rvt['term']=='battery_recycling')&(rvt['chemistry']=='NCM')]['unit_price_cny_perkg'].iloc[0])
rules=pd.read_csv(ERAW/'TCO_purchase_tax_rules.csv',encoding=ENC)
def ptax(P,yr):
    m=rules[(rules['start_year']<=yr)&(rules['end_year']>=yr)]; r=m.iloc[0] if len(m) else rules.iloc[-1]; base=P/(1+VAT)
    if r['process']=='full_exempt': return 0.0
    if r['process']=='exempt': return max(0.0,base*0.1-r['rebate_cap_10kcny'])
    if r['process']=='halved': return base*0.1-min(base*0.1/2,r['rebate_cap_10kcny'])
    return base*0.1
SLFP25=attr25('lfp_share_by_segment_year'); ECR25={c:float(v) for c,v in pd.read_csv(SKP/'ecr_by_segment.csv',encoding=ENC).set_index('segment')['ecr_kWh_100km'].items()}
bt=pd.read_csv(EMID/'battery_cost_trajectory.csv',encoding=ENC); LFPc=bt[bt['chemistry']=='LFP'].set_index('year')['cost_usd_per_kwh'].to_dict(); NCMc=bt[bt['chemistry']=='NCM'].set_index('year')['cost_usd_per_kwh'].to_dict()
nbp=pd.read_csv(ERAW/'purchase_price_non_battery_price_params.csv',encoding=ENC).set_index('params')['value']; R_NB=float(nbp['non_battery_price_annual_decline_rate']); FLOOR_NB=float(nbp['non_battery_price_floor_x2025']); DISCn=float(nbp['MSRP_transaction_discount'])
lib=pd.read_csv(BASE/'data_2'/'cohort_fleet_model'/'raw'/'vehicle_library.csv',encoding=ENC); lib['model_year']=lib['model_year'].astype(str).str.extract(r'(\d{4})')[0]
wb=pd.to_numeric(lib['body-wheelbasemm'],errors='coerce'); prc=pd.to_numeric(lib['basic-msrp_10kcny'],errors='coerce'); lib['cls']=pd.cut(wb,bins=[0,2450,2680,2780,2900,3100,99999],labels=CLS,right=True)
s25l=lib[(lib['model_year']=='2025')&prc.notna()].copy(); s25l['p']=prc[s25l.index]; MSRP={c:float(s25l[s25l['cls']==c]['p'].median()) for c in CLS}
dens=pd.read_csv(EPAR/'battery_density_trajectory_params.csv',encoding=ENC).set_index('chemistry'); B_MASS=float(pd.read_csv(BASE/'data_2'/'redundancy_params'/'raw'/'coef_forward_model.csv',encoding=ENC).query("coef=='b_mass'")['value'].iloc[0])
rhoN=pd.read_csv(RHO,encoding=ENC).set_index('chemistry')['rho_2025_fit']; RHO_LFP=float(rhoN['LFP']); RHO_NCM=float(rhoN['NCM'])
def bprice(c,y): uc=SLFP25[c]*LFPc[int(y)]+(1-SLFP25[c])*NCMc[int(y)]; return uc*FX*(1+MK)*CAP25[c]/1e4
BP25={c:bprice(c,2025) for c in CLS}; NB25={c:MSRP[c]*DISCn-BP25[c] for c in CLS}
def rtr(s,y): r0=float(dens.loc[s,'rho_2025_packlevel']);rm=float(dens.loc[s,'rho_max']);g=float(dens.loc[s,'gevolution_rate']);return rm-(rm-r0)*(1-g)**(y-2025)
def mb(c,y): s=SLFP25[c]; return CAP25[c]*1000*(s/rtr('LFP',y)+(1-s)/rtr('NMC',y))
BODY25={c:CURB25[c]-mb(c,2025) for c in CLS}
RVN={c:((CAP25[c]*1000*SLFP25[c]/RHO_LFP*P_LFP+CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM*P_NCM)/1e4+(CURB25[c]-CAP25[c]*1000*SLFP25[c]/RHO_LFP-CAP25[c]*1000*(1-SLFP25[c])/RHO_NCM)*P_BODY/1e4)*DISC_END for c in CLS}
def tco_traj(fb,fo,fe,k=1.0):
    o={}
    for c in CLS:
        for y in YEARS:
            bp = BP25[c] if fb else BP25[c]-k*(BP25[c]-bprice(c,y))
            nb = NB25[c] if fo else NB25[c]-k*(NB25[c]-NB25[c]*max(FLOOR_NB,(1-R_NB)**(y-2025)))
            P=bp+nb; ecr=ECR25[c] if fe else ECR25[c]+B_MASS*((BODY25[c]+mb(c,y))-CURB25[c])/100
            opex=ELEC*ecr/100*KMd+INS_FIX+P/(1+VAT)*INS_RATE*1e4+MAINT+PARK+VTAX
            o[(y,c)]=(P+ptax(P,y)+opex*ANNU/1e4-RVN[c])/HOLD
    return o

K_LIST=[0.5,0.75,1.0]
TCO_OFF = tco_traj(True,True,True)
TCO_ON  = {k: tco_traj(False,False,False,k) for k in K_LIST}

_t06 = pd.read_csv(EPAR/'annualized_tco_by_year.csv',encoding=ENC); _t06=_t06[_t06.k==1.0].set_index(['year','segment'])['annualized_tco_10kcny'].to_dict()
_dmax=max(abs(TCO_ON[1.0][(y,c)]-_t06[(y,c)]) for y in YEARS for c in CLS)
print(f'[consistency] tco_traj(allon,k1) vs 06 TCO k1: max_diff={_dmax:.6f}', '(should~0)' if _dmax<1e-3 else '[warn]slightly_high')

def ecr_traj(fe):
    return {(y, c): (ECR25[c] if fe else ECR25[c] + B_MASS * ((BODY25[c] + mb(c, y)) - CURB25[c]) / 100)
            for y in YEARS for c in CLS}
ECR_OFF = ecr_traj(True); ECR_ON = ecr_traj(False)
_pbc = np.clip(PB, 1e-6, 1 - 1e-6); _logitPB = np.log(_pbc / (1 - _pbc)); WTP, ALPHA = 2.5, 0.6
_tco2022 = pd.read_csv(EMID/'annualized_tco_historical.csv', encoding=ENC).set_index(['year', 'segment'])['annualized_tco_10kcny'].to_dict()
_cap2022 = pd.read_csv(SKP/'capacity_by_segment_year.csv', encoding=ENC).set_index('vintage').loc['2022']
_G2022 = {c: float(_cap2022[c]) / ECR25[c] for c in CLS}
def Py(tco_dict, ecr_dict, yr, beta):
    avb = [c for c in CLS if (2022, c) in _tco2022]
    Ub = np.array([ASC[c] + beta * _tco2022[(2022, c)] / gx for c in avb])
    iv2022 = np.log(np.exp(Ub - Ub.max(0)).sum(0)) + Ub.max(0)
    tt = [tco_dict[(yr, c)] + WTP * (_G2022[c] - CAP25[c] / ecr_dict[(yr, c)]) / 15.0 for c in CLS]
    Uy = np.array([ASC[c] + beta * tt[i] / gx for i, c in enumerate(CLS)])
    ivy = np.log(np.exp(Uy - Uy.max(0)).sum(0)) + Uy.max(0)
    return 1.0 / (1.0 + np.exp(-(_logitPB - ALPHA * (iv2022 - ivy))))

def fden(a, b, p):
    e = np.append(gx-0.5, gx[-1]+0.5)
    with np.errstate(divide='ignore'): F = np.where(e<=0, 0, (1+(e*1e4/b)**(-a))**(-p))
    F[-1] = 1.0; return np.diff(F)
def wpool(reg, iyr, ayr, ecr_dict, tco_dict, beta, scen):
    ro = incF[(incF.region==strip(reg))&(incF.year==iyr)&(incF.scenario==scen)].iloc[0]
    w = fden(ro.dagum_a, ro.dagum_b, ro.dagum_p)*Py(tco_dict, ecr_dict, ayr, beta); return w/w.sum()
def predf(w, P, gamma, beta):
    V = (np.array([ASC[c] for c in CLS])[:,None] + beta*np.array(P)[:,None]/gx[None,:] + gamma*np.array([JIDX[c] for c in CLS])[:,None])
    V -= V.max(0); e = np.exp(V); r = ((e/e.sum(0))*w[None,:]).sum(1); return r/r.sum()
sk = pd.read_csv(SKP/'skeleton.csv', encoding=ENC); new25 = sk[(sk['obs_year'].astype(str)=='2025')&(sk['vintage'].astype(str)=='2025')]
OBS25 = {}
for reg in REG:
    g = new25[new25['region']==reg]; shh = g.groupby('segment')['stock_vehicles'].sum()/g['stock_vehicles'].sum()
    OBS25[reg] = np.array([float(shh.get(c,0.0)) for c in CLS])
def build_one(tco, ecr_dict, freeze_income, beta, scen):
    out = {}
    for reg in REG:
        gam = GAM.get(reg,0.0); m25 = predf(wpool(reg,2025,2025,ecr_dict,tco,beta,scen), [tco[(2025,c)] for c in CLS], gam, beta); yrs = {}
        for yr in YEARS:
            yi = 2025 if freeze_income else yr
            m = predf(wpool(reg,yi,yr,ecr_dict,tco,beta,scen), [tco[(yr,c)] for c in CLS], gam, beta)
            s = OBS25[reg]+(m-m25); s = np.clip(s,0,None); s = s/s.sum(); yrs[yr] = s
        out[reg] = yrs
    return out

rows = []
SC_DEF = {'X00_neither':('off',True), 'X10_income_only':('off',False), 'X01_cost_only':('on',True), 'X11_both':('on',False)}
SSPS = {'SSP2':'mid', 'SSP5':'high', 'SSP3':'low'}
cache = {}
for k in K_LIST:
    for bl, beta in BETA.items():
        for ssp in SSPS:
            for sc, (tech, fi) in SC_DEF.items():
                tco = TCO_OFF if tech=='off' else TCO_ON[k]
                ecr_dict = ECR_OFF if tech=='off' else ECR_ON
                res = build_one(tco, ecr_dict, fi, beta, ssp)
                for reg in REG:
                    for yr in YEARS:
                        s = res[reg][yr]; cache[(sc,k,bl,ssp,reg,yr)] = s
                        for i,c in enumerate(CLS): rows.append((sc,k,bl,ssp,reg,yr,c,round(float(s[i]),6)))
sh_trace = pd.DataFrame(rows, columns=['scenario','k','beta_tier','SSP','region','year','segment','share'])
sh_trace.to_parquet(OUT/'exp1_share_trace.parquet', index=False)

def agg_metrics(s, reg):
    return {'CDshare': float(s[JIDX['C']]+s[JIDX['D']]),
            'mean_curb_mass_kg': float(sum(s[JIDX[c]]*CURB25[c] for c in CLS)),
            'mean_battery_capacity_kWh': float(sum(s[JIDX[c]]*CAP25[c] for c in CLS))}
agg_rows = []
for (sc,k,bl,ssp,reg,yr),s in cache.items():
    m = agg_metrics(s,reg)
    agg_rows.append((sc,k,bl,ssp,reg,yr, *[round(float(s[JIDX[c]]),6) for c in CLS],
                     round(m['CDshare'],5), round(m['mean_curb_mass_kg'],2), round(m['mean_battery_capacity_kWh'],3)))
agg_trace = pd.DataFrame(agg_rows, columns=['scenario','k','beta_tier','SSP','region','year']+CLS+['CDshare','mean_curb_mass_kg','mean_battery_capacity_kWh'])
agg_trace.rename(columns={'beta_tier':'beta_tier','CDshare':'CD_share','mean_battery_capacity_kWh':'mean_battery_capacity_kwh'}).to_csv(OUT/'counterfactual_scenario_aggregate.csv', index=False, encoding=ENC)

redu_rows = []
for (sc,k,bl,ssp,reg,yr),s in cache.items():
    for B in BASELINES:
        rb = sum(s[JIDX[c]]*_rb(B,reg,c) for c in CLS); rm = sum(s[JIDX[c]]*_rm(B,c) for c in CLS)
        redu_rows.append((sc,k,bl,ssp,B,reg,yr, round(rb,3), round(rm,2)))
redu_trace = pd.DataFrame(redu_rows, columns=['scenario','k','beta_tier','SSP','baseline','region','year','mean_redundant_battery_kWh','mean_redundant_mass_kg'])
redu_trace.rename(columns={'beta_tier':'beta_tier','mean_redundant_battery_kWh':'mean_redundant_battery_kwh'}).to_csv(OUT/'counterfactual_scenario_redundancy.csv', index=False, encoding=ENC)

def obs_metric(reg, metric, B=None):
    s = OBS25[reg]
    if metric=='CDshare': return float(s[JIDX['C']]+s[JIDX['D']])
    if metric=='mean_curb_mass_kg': return float(sum(s[JIDX[c]]*CURB25[c] for c in CLS))
    if metric=='mean_battery_capacity_kWh': return float(sum(s[JIDX[c]]*CAP25[c] for c in CLS))
    if metric=='mean_redundant_battery_kWh': return float(sum(s[JIDX[c]]*_rb(B,reg,c) for c in CLS))
    if metric=='mean_redundant_mass_kg': return float(sum(s[JIDX[c]]*_rm(B,c) for c in CLS))

def val(sc,k,bl,ssp,reg,yr,metric,B=None):
    s = cache[(sc,k,bl,ssp,reg,yr)]
    if B: return sum(s[JIDX[c]]*(_rb(B,reg,c) if 'battery' in metric else _rm(B,c)) for c in CLS)
    return agg_metrics(s,reg)[metric]
dec_rows = []
SHARE_METRICS = ['CDshare','mean_curb_mass_kg','mean_battery_capacity_kWh']; REDU_METRICS = ['mean_redundant_battery_kWh','mean_redundant_mass_kg']
for k in K_LIST:
    for bl in BETA:
        for ssp,slab in SSPS.items():
            for reg in REG:
                for yr in YEARS:
                    for metric in SHARE_METRICS + REDU_METRICS:
                        Bs = BASELINES if metric in REDU_METRICS else [None]
                        for B in Bs:
                            x00=val('X00_neither',k,bl,ssp,reg,yr,metric,B); x10=val('X10_income_only',k,bl,ssp,reg,yr,metric,B)
                            x01=val('X01_cost_only',k,bl,ssp,reg,yr,metric,B); x11=val('X11_both',k,bl,ssp,reg,yr,metric,B)
                            dK=x01-x00; dY=x10-x00; dYK=x11-x10-x01+x00; tax=x00-obs_metric(reg,metric,B)
                            dec_rows.append((metric, B if B else 'NA', k, bl, ssp, slab, reg, yr, round(x11,4),
                                             round(dY,4), round(dK,4), round(dYK,4), round(tax,4),
                                             round(dY+0.5*dYK,4), round(dK+0.5*dYK,4)))
dec = pd.DataFrame(dec_rows, columns=['metric','baseline','k','beta_tier','SSP','income_tier','region','year','X11','income_dY','tech_dK','interaction_dYK','tax','income_shapley','tech_shapley'])
dec.rename(columns={'beta_tier':'beta_tier','income_dY':'income_dY','tech_dK':'tech_dK','interaction_dYK':'interaction_dYK'}).to_csv(OUT/'counterfactual_decomposition.csv', index=False, encoding=ENC)

BC = float(sp['beta_ratio'])
sub_tco = {'battery':tco_traj(False,True,True), 'body':tco_traj(True,False,True), 'efficiency':tco_traj(True,True,False)}
X00c = build_one(TCO_OFF, True, BC, 'SSP2')
sub_rows = []
for ch,tco in sub_tco.items():
    res = build_one(tco, True, BC, 'SSP2')
    for reg in REG:
        for yr in YEARS:
            for metric in SHARE_METRICS:
                v = agg_metrics(res[reg][yr],reg)[metric] - agg_metrics(X00c[reg][yr],reg)[metric]
                sub_rows.append((ch,metric,reg,yr,round(v,4)))
            for B in BASELINES:
                for metric in REDU_METRICS:
                    cf = (lambda c: _rb(B,reg,c)) if 'battery' in metric else (lambda c: _rm(B,c))
                    v = sum(res[reg][yr][JIDX[c]]*cf(c) for c in CLS)-sum(X00c[reg][yr][JIDX[c]]*cf(c) for c in CLS)
                    sub_rows.append((ch,f'{metric}|{B}',reg,yr,round(v,4)))
subdf = pd.DataFrame(sub_rows, columns=['subchannel','metric','region','year','d_vs_X00'])
subdf.to_csv(OUT/'exp1_subchannel_central.csv', index=False, encoding=ENC)

fig_rows = []
for reg in REG:
    for yr in [2060]:
        for metric in SHARE_METRICS + [f'{m}|{PRIMARY}' for m in REDU_METRICS]:
            base_m = metric.split('|')[0]; B = metric.split('|')[1] if '|' in metric else None
            ctr = dec[(dec.metric==base_m)&(dec.baseline==(B if B else 'NA'))&(dec.k==1.0)&(dec['beta_tier']=='central')&(dec.SSP=='SSP2')&(dec.region==reg)&(dec.year==yr)]['tech_dK'].iloc[0]
            if base_m in REDU_METRICS:
                allv = dec[(dec.metric==base_m)&(dec.SSP=='SSP2')&(dec.region==reg)&(dec.year==yr)]['tech_dK']
            else:
                allv = dec[(dec.metric==base_m)&(dec.baseline=='NA')&(dec.SSP=='SSP2')&(dec.region==reg)&(dec.year==yr)]['tech_dK']
            fig_rows.append((reg,yr,metric,round(ctr,4),round(allv.min(),4),round(allv.max(),4)))
fig2c = pd.DataFrame(fig_rows, columns=['region','year','metric','central_tech_dK','interval_min','interval_max'])
fig2c.to_csv(OUT/'exp1_Fig2csummary.csv', index=False, encoding=ENC)

print('=== exp1 trace self_check ===')
x11_01 = pd.read_csv(OUT/'share_X11.csv',encoding=ENC); x11_01 = x11_01[(x11_01.SSPscenario=='SSP2')&(x11_01.year<=2060)&(x11_01.region.isin(REG))].sort_values(['region','year','segment']).reset_index(drop=True)
x11_my = sh_trace[(sh_trace.scenario=='X11_both')&(sh_trace.k==1.0)&(sh_trace['beta_tier']=='central')&(sh_trace.SSP=='SSP2')].sort_values(['region','year','segment']).reset_index(drop=True)
print(f"V1 X11(k1,betac,SSP2) vs 01engine: max_diff={np.abs(x11_01['share'].values-x11_my['share'].values).max()*100:.4f}pp ->", 'PASS' if np.abs(x11_01['share'].values-x11_my['share'].values).max()<2e-4 else 'CHECK')
x00_25 = sh_trace[(sh_trace.scenario=='X00_neither')&(sh_trace.k==1.0)&(sh_trace['beta_tier']=='central')&(sh_trace.SSP=='SSP2')&(sh_trace.year==2025)]
d0 = max(np.abs(x00_25[x00_25.region==reg].sort_values('segment').set_index('segment')['share'].reindex(CLS).values - OBS25[reg]).max() for reg in REG)
print(f'V2 X00@2025 vs observed2025: max_diff={d0*100:.5f}pp ->', 'PASS' if d0<1e-6 else 'CHECK')

tk = dec[(dec.metric=='CDshare')&(dec.k==1.0)&(dec['beta_tier']=='central')&(dec.region=='Shanghai')&(dec.year==2060)]
print(f'V3b tech_dKacrossSSP(should_equal): {tk.groupby("SSP")["tech_dK"].first().round(4).to_dict()} range_spread={tk["tech_dK"].max()-tk["tech_dK"].min():.2e}')
dec['closure'] = np.abs(dec['tech_dK']+dec['income_dY']+dec['interaction_dYK']-(dec['X11']-dec.apply(lambda r:obs_metric(r['region'],r['metric'],None if r['baseline']=='NA' else r['baseline'])+r['tax'],axis=1)))
print(f'V3 fourway_closure: maxresidual={dec["closure"].max():.2e} ->', 'PASS' if dec['closure'].max()<2e-3 else 'CHECK')

print('\n=== income_three_tiers(SSP2mid/SSP5high/SSP3low)large_carC+D decomposition(Shanghai2060,k1betac)===')
for ssp,slab in SSPS.items():
    r=dec[(dec.metric=='CDshare')&(dec.k==1.0)&(dec['beta_tier']=='central')&(dec.SSP==ssp)&(dec.region=='Shanghai')&(dec.year==2060)].iloc[0]
    print(f'  {slab}({ssp}): X11={r.X11*100:.1f}% = income{r.income_dY*100:+.2f} tech{r.tech_dK*100:+.2f} interaction{r.interaction_dYK*100:+.2f} tax{r.tax*100:+.2f}')
print('\n=== Fig2c headline(cost_only,2060,k1/betac/B3)===')
for reg in ['Shanghai','Chengdu','Chongqing']:
    r_cd=fig2c[(fig2c.region==reg)&(fig2c.metric=='CDshare')].iloc[0]; r_rb=fig2c[(fig2c.region==reg)&(fig2c.metric==f'mean_redundant_battery_kWh|{PRIMARY}')].iloc[0]
    print(f'  {strip(reg)}: deltaC+D={r_cd.central_tech_dK*100:+.2f}pp[{r_cd.interval_min*100:+.1f},{r_cd.interval_max*100:+.1f}]  deltaredundant_battery={r_rb.central_tech_dK:+.2f}kWh')
print(f'\n[output] share_trace.parquet({len(sh_trace)}rows) + aggregate/redundancy/decomposition_trace.csv(+SSP) + subchannel_central + Fig2csummary -> {OUT}')
