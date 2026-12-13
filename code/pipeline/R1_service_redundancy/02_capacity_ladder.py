import re, numpy as np, pandas as pd
from pathlib import Path
MOD = Path(r"..\..\data\redundancy_params")
COHORT = Path(r"..\..\data\cohort_fleet_model")
LEVELS = ["A00","A0","A","B","C","D"]; FORMS = ["sedan","tall"]; YEARS = list(range(2020,2026))
BASES = ["A00","A0","A"]
N_MIN = 5; ALPHA = 1.033

def smart_num(s):
    def one(v):
        if pd.isna(v): return np.nan
        try: return float(v)
        except (TypeError,ValueError):
            n=re.findall(r"\d+\.?\d*",str(v)); return max(map(float,n)) if n else np.nan
    return s.map(one)

df = pd.read_csv(COHORT/"raw"/"vehicle_library.csv", encoding="utf-8-sig")
df["year"] = pd.to_numeric(df["model_year"],errors="coerce")
df["cap"] = smart_num(df["battery-energykWh"])
cltc = smart_num(df["basic-CLTCrangekm"]); nedc = smart_num(df["basic-NEDCrangekm"])
df["rng"] = cltc.fillna(nedc*ALPHA)
df["form"] = np.where(df["segment"]=="A00","A00", np.where(df["basic-body_form"]=="sedan","sedan","tall"))
df["e"] = df["cap"]*100/df["rng"]
df = df.dropna(subset=["cap","rng","e","year"])

def rows_of(cls, form):
    return df[df["segment"]=="A00"] if cls=="A00" else df[(df["segment"]==cls)&(df["form"]==form)]

def est(lo, hi, win):
    L, H = lo[lo["rng"].between(*win)], hi[hi["rng"].between(*win)]
    if len(L)<N_MIN or len(H)<N_MIN: return None
    d = pd.concat([L.assign(hi=0.), H.assign(hi=1.)])
    X = np.column_stack([np.ones(len(d)), d["rng"].values, d["hi"].values])
    be,*_ = np.linalg.lstsq(X, d["e"].values, rcond=None)
    return float(be[2])

pairs = list(zip(LEVELS[:-1], LEVELS[1:]))

mix = {}
for lo,hi in pairs:
    a=df[df["segment"]==lo]["rng"].dropna(); b=df[df["segment"]==hi]["rng"].dropna()
    win=(max(a.min(),b.min()), min(a.max(),b.max())) if len(a)and len(b) else (0,0)
    dl = est(df[df["segment"]==lo], df[df["segment"]==hi], win)
    mix[(lo,hi)] = max(0., dl) if dl is not None else 0.

step={}
for form in FORMS:
    for lo,hi in pairs:
        La,Ha = rows_of(lo,form), rows_of(hi,form)
        a,b = La["rng"].dropna(), Ha["rng"].dropna()
        win=(max(a.min(),b.min()), min(a.max(),b.max())) if len(a)and len(b) else (0,0)
        dlp = est(La, Ha, win)
        fp = max(0.,dlp) if dlp is not None else mix[(lo,hi)]
        for v in YEARS:
            dly = est(La[La.year==v], Ha[Ha.year==v], win)
            step[(hi,form,v)] = max(0.,dly) if dly is not None else fp

lst = pd.read_csv(MOD/"processed"/"configuration_inventory.csv", encoding="utf-8-sig")
num = lst[lst["form"].isin(FORMS) & lst["model_year"].astype(str).str.isdigit()]
R = {(r["segment"],int(r["model_year"]),r["form"]): r["rangekm"] for _,r in num.iterrows()}
W = {(r["segment"],int(r["model_year"]),r["form"]): r["nmodel"] for _,r in num.iterrows()}
Rpool = df[df["segment"]!="A00"].groupby(["segment","form"])["rng"].mean().to_dict()

def R_of(cls, form, v):
    return R.get((cls,v,form)) or Rpool.get((cls,form)) or df[df["segment"]==cls]["rng"].mean()

rows=[]
for form in FORMS:
    for v in YEARS:
        accd={"A00":0.}; acc=0.
        for i in range(1,len(LEVELS)):
            hi=LEVELS[i]; acc+=step[(hi,form,v)]; accd[hi]=acc
        for base in BASES:
            for cls in LEVELS:
                dc = max(0., accd[cls]-accd[base]) * R_of(cls,form,v)/100
                rows.append(dict(baseline=base,segment=cls,vintage=str(v),form=form,full_price=dc))
pf = pd.DataFrame(rows)

pf["w"] = pf.apply(lambda r: W.get((r["segment"],int(r["vintage"]),r["form"]),0), axis=1)
g = pf.groupby(["baseline","segment","vintage"]).apply(lambda d: pd.Series({
    "full_price_delta_c_kwh": np.average(d["full_price"], weights=d["w"]) if d["w"].sum()>0 else d["full_price"].mean(),
}), include_groups=False).reset_index()

gv = g[g["vintage"]=="2020"].copy(); gv["vintage"]="vhist"
g = pd.concat([g, gv], ignore_index=True)
lv=pd.CategoricalDtype(LEVELS,ordered=True); g["segment"]=g["segment"].astype(lv)
bv=pd.CategoricalDtype(BASES,ordered=True); g["baseline"]=g["baseline"].astype(bv)
g=g.sort_values(["baseline","segment","vintage"]).reset_index(drop=True)

(MOD/"processed").mkdir(exist_ok=True)
pf.round(3).to_csv(MOD/"processed"/"config_delta_c_ladder_by_form.csv", index=False, encoding="utf-8-sig")
g.round(3).to_csv(MOD/"processed"/"config_delta_c_ladder.csv", index=False, encoding="utf-8-sig")
