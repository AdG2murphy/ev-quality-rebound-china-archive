import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
MID = Path(__file__).resolve().parents[1]/"intermediate"; MID.mkdir(exist_ok=True); ENC = "utf-8-sig"

BNEF_PATH = {2025:97.34,2026:90.89,2027:85.37,2028:80.72,2029:76.69,2030:73.30,
             2031:70.27,2032:67.55,2033:65.08,2034:62.85,2035:60.84}
SRC_LN = ("BNEF 2025 Li-Ion Battery Price Survey:2025anchorFig13-18(LFP81/NCM128);floor LFP50(maxlowobserved+material)/"
          "NCM75(materialbottom-up Fig20x42);16%passenger_learning_rateFig53path2025-35;2035postCminasymptoticfloor;Cminmechanism=Wang(IRENA->BNEF)")
chem = [("LFP",81.0,50.0,"BNEFabsolute"), ("NCM",128.0,75.0,"BNEFabsolute")]
rows=[]
for c,a,f,how in chem:
    rows.append(dict(chemistry=c, pricing_method=how, c_2025_USDpkWh=a, floor_USDpkWh=f,
                     Cmin_ratio=round(f/a,4), learning_rate_LR=0.16, seed_year=None, source=SRC_LN))
pd.DataFrame(rows).to_csv(MID/"battery_cost_params.csv", index=False, encoding=ENC)

YEARS=np.arange(2025,2101)
def cost_ln(a,f,y):
    if y<=2035: return max(f, a*BNEF_PATH[int(y)]/BNEF_PATH[2025])
    if y>=2050: return f
    c35=max(f,a*BNEF_PATH[2035]/BNEF_PATH[2025]); return c35+(f-c35)*(y-2035)/15
traj=[]
for y in YEARS:
    for c,a,f,_ in chem:
        v=round(cost_ln(a,f,int(y)),2); traj.append(dict(year=int(y),chemistry=c,cost_usd_per_kwh=v))
pd.DataFrame(traj).to_csv(MID/"battery_cost_trajectory.csv", index=False, encoding=ENC)

print("=== battery_cost_params(LFP/NCMabsolute)===")
print(pd.DataFrame(rows)[["chemistry","pricing_method","c_2025_USDpkWh","floor_USDpkWh","Cmin_ratio","learning_rate_LR"]].to_string(index=False))
print("\n=== trajectory cost(USD/kWh,to2100)===")
piv=pd.DataFrame(traj).pivot_table(index="chemistry",columns="year",values="cost_usd_per_kwh")
cols=[2025,2030,2035,2040,2050,2070,2100]
print(f"{'chemistry':<9}"+"".join(f"{y:>7}" for y in cols))
for c in ["LFP","NCM"]:
    v=piv.loc[c]; print(f"{c:<9}"+"".join(f"{v.get(y,float('nan')):>7.0f}" for y in cols))
print(f"\n[output] battery_cost_params.csv + battery_cost_trajectory.csv({len(traj)}rows,to2100)")
