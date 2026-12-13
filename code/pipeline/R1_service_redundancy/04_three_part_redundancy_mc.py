import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
MOD = ROOT/"data_2"/"redundancy_params"; COHORT = ROOT/"data_2"/"cohort_fleet_model"
OUT = ROOT/"output_2"/"R1"; OUT.mkdir(parents=True, exist_ok=True); ENC="utf-8-sig"
M = 100; SEED = 20261016
CLS = ["A00","A0","A","B","C","D"]; CLS_IDX = {c:i for i,c in enumerate(CLS)}
CN2EN = {"Beijing":"Beijing","Shanghai":"Shanghai","Guangzhou":"Guangzhou","Shenzhen":"Shenzhen",
         "Nanjing":"Nanjing","Chengdu":"Chengdu","Chongqing":"Chongqing"}
CITIES = list(CN2EN)

BASELINES = [
    dict(name="B1",        demand="demand_net_tau1_p50",  eta="one",  base="A00", out=True),
    dict(name="B2",        demand="demand_net_tauobs_p95", eta="city", base="A00", out=True),
    dict(name="B3",        demand="demand_net_tauobs_p95", eta="city", base="A0",  out=True),
    dict(name="B4",        demand="demand_net_tauobs_p95", eta="city", base="A",   out=True),
]

sk  = pd.read_csv(COHORT/"params"/"skeleton_full.csv", encoding=ENC)
dcp = pd.read_csv(MOD/"params"/"config_redundancy_device_split.csv", encoding=ENC); dcp["vintage"]=dcp["vintage"].astype(str)
body= pd.read_csv(MOD/"params"/"body_redundancy_by_segment.csv", encoding=ENC); body["vintage"]=body["vintage"].astype(str)
ek  = pd.read_csv(MOD/"params"/"city_climate_coefficients.csv", encoding=ENC).set_index("city")
samp= pd.read_csv(MOD/"params"/"bev_redundancy_90w.csv", encoding=ENC)
edges_df = pd.read_csv(MOD/"params"/"capacity_cutpoints.csv", encoding=ENC)
mcp = pd.read_csv(MOD/"params"/"mc_uncertainty_params.csv", encoding=ENC).set_index("params")
sk["vintage"]=sk["vintage"].astype(str); sk["obs_year"]=sk["obs_year"].astype(int)

_curb = pd.read_csv(COHORT/"params"/"curb_mass_by_segment_year.csv", encoding=ENC); _curb["vintage"]=_curb["vintage"].astype(str)
CURB = {(c, str(r["vintage"])): float(r[c]) for _,r in _curb.iterrows()
        for c in ["A00","A0","A","B","C","D"] if c in _curb.columns and pd.notna(r[c])}

DEV_COLS = [c for c in dcp.columns if c.startswith("share_")]; DEVICES = [c[len("share_"):] for c in DEV_COLS]
DEV_OUT = [f"config_{d}_gwh" for d in DEVICES]

def dicts_for_base(b):
    d = dcp[dcp["baseline"]==b]; bd = body[body["baseline"]==b]
    DC = {(r["segment"],r["vintage"]): float(r["delta_C_kwh"]) for _,r in d.iterrows()}
    SHARE = {(r["segment"],r["vintage"]): {dv:(float(r[f"share_{dv}"]) if pd.notna(r[f"share_{dv}"]) else 0.0) for dv in DEVICES}
             for _,r in d.iterrows()}
    BODY = {(r["segment"],r["vintage"]): (float(r["frame_residual_kg"]),float(r["device_mass_kg"]),float(r["delta_battery_mass_kg"]),float(r["curb_mass_kg"]))
            for _,r in bd.iterrows()}
    return DC, SHARE, BODY
ETA_CITY = {c: float(ek.loc[CN2EN[c],"eta_city"]) for c in CITIES}
KCLI = {c: float(ek.loc[CN2EN[c],"k_climate"]) for c in CITIES}
edges_df = edges_df.set_index("segment")
CLS_EDGES = [0.0] + [float(edges_df.loc[c,"capacity_upperkWh"]) if str(edges_df.loc[c,"capacity_upperkWh"])!="inf" else np.inf for c in CLS]
lam_row = mcp.loc["lambda"]; LAMBDAS = [float(lam_row["lower"]), float(lam_row["central"]), float(lam_row["upper"])]
YEARS = sorted(sk["obs_year"].unique().tolist()); YR_IDX={y:i for i,y in enumerate(YEARS)}
sk_city = sk[sk["region"].isin(CITIES)].copy()

def build_D_cls_mat(D_s,C_s,lam):
    D0=float(np.median(D_s)); proxy=np.asarray(pd.cut(C_s,bins=CLS_EDGES,labels=CLS))
    mat=np.empty((len(CLS),len(D_s)))
    for i,cl in enumerate(CLS):
        sub=D_s[proxy==cl]; med=float(np.median(sub)) if sub.size else D0
        mat[i]=np.clip(D_s+lam*(med-D0),0.0,None)
    return mat

def run_baseline(cfg):
    DC, SHARE, BODY = dicts_for_base(cfg["base"])

    city_combo, cidx = [], {}; cb_city, clsidx_city, cityn_city = [], [], []
    for _,r in sk_city.iterrows():
        key=(r["region"],r["segment"],r["vintage"])
        if key in cidx: continue
        cls,v=r["segment"],r["vintage"]; dC=DC.get((cls,v),0.0); cbase=float(r["C_cls_kWh"])-dC
        cidx[key]=len(city_combo); city_combo.append(key)
        cb_city.append(cbase); clsidx_city.append(CLS_IDX[cls]); cityn_city.append(r["region"])
    cb_city=np.array(cb_city); clsidx_city=np.array(clsidx_city)
    assert (cb_city>0).all(), f"{cfg['name']} C_base<=0"
    th_vec = np.array([KCLI[c] for c in cityn_city])
    eta_vec = np.ones(len(cityn_city)) if cfg["eta"]=="one" else np.array([ETA_CITY[c] for c in cityn_city])

    rows={k:[] for k in ["region","year","cohort","cls","combo"]}
    S_N=[];S_Nret=[];S_Ccls=[];S_dC=[];S_cbase=[];S_rho=[]
    S_frame_t=[];S_equip_t=[];S_dbatt_t=[];S_dCbatt_t=[];S_curb_t=[];S_dev=[]
    for _,r in sk_city.iterrows():
        if float(r["stock_vehicles"])<=0: continue
        cls,v,t=r["segment"],r["vintage"],int(r["obs_year"]); N=float(r["stock_vehicles"]); rho=float(r["pack_density_Whkg"])
        dC=DC.get((cls,v),0.0); Ccls=float(r["C_cls_kWh"])
        rows["region"].append(r["region"]);rows["year"].append(t);rows["cohort"].append(v);rows["cls"].append(cls)
        rows["combo"].append(cidx[(r["region"],cls,v)])
        S_N.append(N);S_Nret.append(float(r["retired_vehicles"]));S_Ccls.append(Ccls);S_dC.append(dC);S_cbase.append(Ccls-dC);S_rho.append(rho)
        fr,eq,db,curb = BODY.get((cls,v),(0.0,0.0,0.0, CURB.get((cls,v),0.0))); dCbatt = dC*1000.0/rho if rho>0 else 0.0
        S_frame_t.append(N*fr/1e3);S_equip_t.append(N*eq/1e3);S_dbatt_t.append(N*db/1e3)
        S_dCbatt_t.append(N*dCbatt/1e3);S_curb_t.append(N*curb/1e3)
        sh=SHARE.get((cls,v),{}); cfg_gwh=N*dC/1e6; S_dev.append([cfg_gwh*sh.get(d,0.0) for d in DEVICES])
    ST=pd.DataFrame({k:rows[k] for k in ["region","year","cohort","cls"]}); CMB=np.array(rows["combo"])
    A=lambda x:np.array(x,float)
    S_N,S_Nret,S_Ccls,S_dC,S_cbase,S_rho=map(A,[S_N,S_Nret,S_Ccls,S_dC,S_cbase,S_rho])
    S_frame_t,S_equip_t,S_dbatt_t,S_dCbatt_t,S_curb_t=map(A,[S_frame_t,S_equip_t,S_dbatt_t,S_dCbatt_t,S_curb_t])
    S_dev=np.array(S_dev); clsrow=np.array([CLS_IDX[c] for c in ST["cls"]]); R=len(ST)
    config_share_s=S_dC/S_Ccls; ratio_s=S_cbase/S_Ccls
    total_gwh_s=S_N*S_Ccls/1e6; config_gwh_s=S_N*S_dC/1e6; scrap_total_s=S_Nret*S_Ccls/1e6
    metal_t=S_frame_t+S_equip_t; luxmass_t=S_frame_t+S_equip_t+S_dCbatt_t
    retire_metal_t=S_Nret*np.array([sum(BODY.get((c,v),(0,0,0,0))[:2]) for c,v in zip(ST["cls"],ST["cohort"])])/1e3

    s2=samp.dropna(subset=[cfg["demand"],"C_real"])
    CITY_POOL={cn:(g[cfg["demand"]].to_numpy(float), g["C_real"].to_numpy(float)) for cn,g in s2.groupby("city")}
    N_SAMPLE=len(s2)
    coef=th_vec/(eta_vec*cb_city)
    cityn_arr=np.asarray(cityn_city)
    CITY_CIDX={cn:np.where(cityn_arr==cn)[0] for cn in np.unique(cityn_arr)}
    def phi_city(Dmat,cls_c,coef_c):
        n=Dmat.shape[1]; res=np.empty(len(cls_c)); pre={}
        for ci in np.unique(cls_c):
            ds=np.sort(Dmat[ci]); pre[ci]=(ds,np.concatenate([[0.0],np.cumsum(ds)]))
        for j,(cl,cf) in enumerate(zip(cls_c,coef_c)):
            ds,cs=pre[cl]; k=np.searchsorted(ds,1.0/cf,side='right'); res[j]=(k-cf*cs[k])/n
        return res

    rng=np.random.default_rng(SEED); out=[]
    for m in range(M):
        PHI={lam:np.empty(len(city_combo)) for lam in LAMBDAS}
        DMED={lam:np.empty(len(city_combo)) for lam in LAMBDAS}
        for cn,cidxs in CITY_CIDX.items():
            Dc,Cc=CITY_POOL[cn]; nc=len(Dc)
            bi=rng.integers(0,nc,nc); D_s,C_s=Dc[bi],Cc[bi]
            cls_c=clsidx_city[cidxs]; coef_c=coef[cidxs]
            for lam in LAMBDAS:
                Dmat=build_D_cls_mat(D_s,C_s,lam)
                PHI[lam][cidxs]=phi_city(Dmat,cls_c,coef_c)
                DMED[lam][cidxs]=np.median(Dmat,axis=1)[cls_c]
        for lam in LAMBDAS:
            phi=PHI[lam][CMB]
            behav_share=ratio_s*phi; phys_share=ratio_s*(1.0-phi)
            behav_gwh=total_gwh_s*behav_share; phys_gwh=total_gwh_s*phys_share
            scrap_recov=scrap_total_s*(behav_share+config_share_s)
            df=ST.copy(); df.insert(0,"lambda",lam); df.insert(0,"mc_iter",m); df.insert(0,"baseline",cfg["name"])
            df["N"]=S_N.astype(int);df["N_ret"]=S_Nret.astype(int);df["C_cls"]=S_Ccls;df["dC"]=S_dC
            df["C_base"]=S_cbase;df["density"]=S_rho;df["Phi"]=phi
            df["config_share"]=config_share_s;df["behav_share"]=behav_share;df["phys_share"]=phys_share
            df["total_gwh"]=total_gwh_s;df["config_gwh"]=config_gwh_s;df["behav_gwh"]=behav_gwh;df["phys_gwh"]=phys_gwh
            df["curb_mass_t"]=S_curb_t;df["base_mass_t"]=S_curb_t-luxmass_t
            df["frame_residual_t"]=S_frame_t;df["equipment_mass_t"]=S_equip_t;df["delta_battery_mass_t"]=S_dbatt_t
            df["config_battery_mass_t"]=S_dCbatt_t;df["luxury_mass_t"]=luxmass_t;df["metal_redund_t"]=metal_t
            df["scrap_total_gwh"]=scrap_total_s;df["scrap_recov_gwh"]=scrap_recov;df["retired_metal_redund_t"]=retire_metal_t
            df["D_cls_p50"]=DMED[lam][CMB]
            for j,d in enumerate(DEVICES): df[f"config_{d}_gwh"]=S_dev[:,j]
            out.append(df)
    COLS=(["baseline","mc_iter","lambda","region","year","cohort","cls","N","N_ret","C_cls","dC","C_base","density",
       "Phi","config_share","behav_share","phys_share","total_gwh","config_gwh","behav_gwh","phys_gwh",
       "curb_mass_t","base_mass_t","frame_residual_t","equipment_mass_t","delta_battery_mass_t","config_battery_mass_t","luxury_mass_t","metal_redund_t",
       "scrap_total_gwh","scrap_recov_gwh","retired_metal_redund_t","D_cls_p50"]+DEV_OUT)
    res=pd.concat(out,ignore_index=True)[COLS]
    return res

for cfg in BASELINES:
    res=run_baseline(cfg)
    fn = OUT/"_verify_B0_trace.parquet" if not cfg["out"] else OUT/f"redundancy_trace_{cfg['name']}.parquet"
    res.to_parquet(fn, index=False)
    del res
