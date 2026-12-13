import math, numpy as np, pandas as pd
from scipy.optimize import minimize
BASE=r"..\..\data\cohort_fleet_model\raw"
VB=2016; YEARS=list(range(2020,2026))

parc=pd.read_excel(BASE+r"\ev_stock_2019_2025.xlsx",sheet_name="BEVcount")
parc.columns=["region"]+list(parc.columns[1:]); parc=parc.set_index("region")
P2019=float(parc.loc["National",2019])
real={int(y):float(parc.loc["National",y]) for y in YEARS}

s=pd.read_excel(BASE+r"\national_ev_sales_by_segment.xlsx",header=None)
sales={}
for i in range(s.shape[0]):
    try: yr=int(float(s.iloc[i,0]))
    except (ValueError,TypeError): continue
    if yr in YEARS:
        sales[yr]=float(np.nansum(pd.to_numeric(s.iloc[i,1:],errors="coerce")))*1e4

print("2019stock(vhiststart)=%d, equivalent vintage=%d"%(P2019,VB))
print("national annual sales(veh):",{t:int(sales[t]) for t in YEARS})
print("national annual stock(observed):",{t:int(real[t]) for t in YEARS})

def model_stock(lam,beta):
    S=lambda a: math.exp(-(a/lam)**beta) if a>0 else 1.0
    out={}
    for t in YEARS:
        v=P2019*S(t-VB)+sum(sales[x]*S(t-x) for x in YEARS if x<=t)
        out[t]=v
    return out

def loss(p):
    lam,beta=p
    if lam<=0 or beta<=0: return 1e18
    m=model_stock(lam,beta)
    return sum(((m[t]-real[t])/real[t])**2 for t in YEARS)

res=minimize(loss,[15,3],method="Nelder-Mead",options={"xatol":1e-4,"fatol":1e-12})
lam,beta=res.x; mean=lam*math.gamma(1+1/beta)
m=model_stock(lam,beta)
rmse=math.sqrt(sum(((m[t]-real[t])/real[t])**2 for t in YEARS)/len(YEARS))*100
print("\n[reference] free two-parameter fit: lambda=%.3f, beta=%.4f -> mean lifetime=%.2f year, relative RMSE=%.2f%%"%(lam,beta,mean,rmse))

from scipy.optimize import minimize_scalar
par=pd.read_csv(r"..\..\data\cohort_fleet_model\raw\lifetime_params.csv",
                encoding="utf-8-sig").set_index("parameter")["value"]
MEAN=float(par["mean_lifetime_year"])
def loss_beta(b):
    if b<=0.2: return 1e18
    return loss((MEAN/math.gamma(1+1/b), b))
rb=minimize_scalar(loss_beta,bounds=(0.3,10),method="bounded",options={"xatol":1e-6})
beta=rb.x; lam=MEAN/math.gamma(1+1/beta)
m=model_stock(lam,beta)
rmse=math.sqrt(sum(((m[t]-real[t])/real[t])**2 for t in YEARS)/len(YEARS))*100
print("\nfixed mean lifetime=%.1fyear, fit onlybeta: beta=%.4f (lambda=%.3f), relative RMSE=%.2f%%"%(MEAN,beta,lam,rmse))
print("year | model | observed | deviation%")
for t in YEARS: print("  %d | %11d | %11d | %+5.2f%%"%(t,int(m[t]),int(real[t]),(m[t]-real[t])/real[t]*100))

print("\nbetaprofile: " + "  ".join("beta=%.1f->%.2f%%"%(b,math.sqrt(loss_beta(b)/len(YEARS))*100) for b in [1.0,1.5,2.0,2.45,3.0,4.0,6.0]))
