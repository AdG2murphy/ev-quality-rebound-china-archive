import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"output_2"/"R1"; ENC="utf-8-sig"
VAL=["config_gwh","behav_gwh","phys_gwh","total_gwh","metal_redund_t","luxury_mass_t",
     "delta_battery_mass_t","config_battery_mass_t","curb_mass_t","base_mass_t","frame_residual_t","equipment_mass_t","N","scrap_recov_gwh"]
CI_COLS=["config_gwh","behav_gwh","phys_gwh","redund_total_gwh","total_gwh",
         "metal_redund_t","luxury_mass_t","delta_battery_mass_t","config_battery_mass_t",
         "curb_mass_t","base_mass_t","frame_residual_t","equipment_mass_t","scrap_recov_gwh"]

def summarize(df, keys):
    per=df.groupby(["mc_iter","lambda"]+keys,observed=True)[VAL].sum().reset_index()
    per["redund_total_gwh"]=per["config_gwh"]+per["behav_gwh"]
    recs=[]
    for gk,g in per.groupby(["lambda"]+keys,observed=True):
        gk=gk if isinstance(gk,tuple) else (gk,)
        d=dict(zip(["lambda"]+keys,gk))
        for c in CI_COLS:
            d[c+"_mean"]=g[c].mean(); d[c+"_lo"]=np.percentile(g[c],2.5); d[c+"_hi"]=np.percentile(g[c],97.5)
        d["N"]=g["N"].mean()
        d["per_vehicle_redund_kwh"]=d["redund_total_gwh_mean"]*1e6/d["N"] if d["N"]>0 else np.nan

        d["battery_redund_share"]=d["redund_total_gwh_mean"]/d["total_gwh_mean"] if d["total_gwh_mean"]>0 else np.nan
        d["mass_redund_share"]=d["metal_redund_t_mean"]/d["curb_mass_t_mean"] if d["curb_mass_t_mean"]>0 else np.nan
        recs.append(d)
    return pd.DataFrame(recs)

city_all, cls_all = [], []
for f in sorted(glob.glob(str(OUT/"redundancy_trace_B*.parquet"))):
    name=Path(f).stem.split("_")[-1]
    df=pd.read_parquet(f, columns=["mc_iter","lambda","region","year","cls"]+VAL)
    print(f"[{name}] {len(df):,} rows")
    c=summarize(df,["region","year"]); c.insert(0,"baseline",name); city_all.append(c)
    k=summarize(df,["cls","year"]);    k.insert(0,"baseline",name); cls_all.append(k)
    del df

city=pd.concat(city_all,ignore_index=True); cls=pd.concat(cls_all,ignore_index=True)
REN={f"equipment_mass_t_{s}":f"device_mass_t_{s}" for s in ["mean","lo","hi"]}
city=city.rename(columns=REN); cls=cls.rename(columns=REN)
city.to_csv(OUT/"redundancy_by_city_year.csv",index=False,encoding=ENC)
cls.to_csv(OUT/"redundancy_by_segment_year.csv",index=False,encoding=ENC)
