import numpy as np, pandas as pd
BASE = r"..\..\data\cohort_fleet_model"
LV = ["A00", "A0", "A", "B", "C", "D"]
YEARS_REG = list(range(2021, 2026))
TYPE = {"LFP": "LFP", "LFP": "LFP", "NMC": "NCM", "NMC": "NCM"}
CENTERS = np.array([115.0, 132.5, 150.0, 170.0])

mk = pd.read_csv(BASE + r"\raw\vehicle_library.csv", encoding="utf-8-sig")
mk["chemistry"] = mk["battery-type"].map(TYPE)
df = mk.dropna(subset=["chemistry", "battery-energy_density_whkg", "segment"])
def reg_levels(chem):
    sub = df[(df["chemistry"] == chem) & df["model_year"].isin(YEARS_REG)]
    ycols = [y for y in YEARS_REG if y != 2021]; ccols = [c for c in LV if c in set(sub["segment"]) and c != "A"]
    X = [np.ones(len(sub))] + [(sub["model_year"] == y).values.astype(float) for y in ycols] \
        + [(sub["segment"] == c).values.astype(float) for c in ccols]
    X = np.column_stack(X); beta, *_ = np.linalg.lstsq(X, sub["battery-energy_density_whkg"].values.astype(float), rcond=None)
    xbar = X.mean(axis=0); lv = {}
    for t in YEARS_REG:
        xr = xbar.copy(); xr[0] = 1.0
        for i, yy in enumerate(ycols): xr[1 + i] = 1.0 if yy == t else 0.0
        lv[t] = float(beta @ xr)
    return lv
RHO = {}
for chem in ["LFP", "NCM"]:
    lv = reg_levels(chem)
    yy = np.array(YEARS_REG, float); a, b = np.polyfit(yy, [lv[t] for t in YEARS_REG], 1)
    lv[2020] = float(a * 2020 + b); lv["vhist"] = lv[2020]
    RHO[chem] = lv

zc = pd.read_excel(BASE + r"\raw\pack_density_distribution.xlsx", header=0)
zc.columns = ["month", "b1", "b2", "b3", "b4"]
zc["year"] = pd.to_datetime(zc["month"]).dt.year
prod = zc.groupby("year")[["b1", "b2", "b3", "b4"]].sum()
RHO_OBS = {int(y): float((prod.loc[y].values * CENTERS).sum() / prod.loc[y].values.sum()) for y in prod.index}
RHO_OBS["vhist"] = RHO_OBS[2020]

f = pd.read_csv(BASE + r"\parameter\lfp_share_by_segment_year.csv", encoding="utf-8-sig").set_index("vintage")
sk = pd.read_csv(BASE + r"\parameter\skeleton.csv", encoding="utf-8-sig")
sk["vintage"] = sk["vintage"].astype(str)
C = pd.read_csv(BASE + r"\parameter\capacity_by_segment_year.csv", encoding="utf-8-sig")
C["vintage"] = C["vintage"].astype(str)
Clong = C.melt(id_vars="vintage", var_name="segment", value_name="C_cls_kWh").dropna(subset=["C_cls_kWh"])
sk = sk[sk["region"] == "National"].merge(Clong, on=["vintage", "segment"], how="left")
sk["in_service_energy_kwh"] = sk["stock_vehicles"] * sk["C_cls_kWh"]
natnew = sk[sk["vintage"] == sk["obs_year"].astype(str)]
W = {(r["vintage"], r["segment"]): float(r["in_service_energy_kwh"]) for _, r in natnew.iterrows()}
wv = sk[(sk["vintage"] == "vhist") & (sk["obs_year"] == 2019)]
for _, r in wv.iterrows(): W[("vhist", r["segment"])] = float(r["in_service_energy_kwh"])

ROWS = ["vhist"] + [str(y) for y in range(2020, 2026)]
out = {c: {} for c in LV}; mu_log = {}
for v in ROWS:
    rl, rn = RHO["LFP"][v if v == "vhist" else int(v)], RHO["NCM"][v if v == "vhist" else int(v)]
    av = [c for c in LV if c in f.columns and pd.notna(f.loc[v, c]) and (v, c) in W]
    recon = {}
    for c in av:
        p = float(f.loc[v, c]); recon[c] = 1.0 / (p / rl + (1 - p) / rn)
    wsum = sum(W[(v, c)] for c in av)
    w = {c: W[(v, c)] / wsum for c in av}
    mu = RHO_OBS[v if v == "vhist" else int(v)] * sum(w[c] / recon[c] for c in av)
    mu_log[v] = mu
    for c in av: out[c][v] = mu * recon[c]

res = pd.DataFrame({c: [out[c].get(r, np.nan) for r in ROWS] for c in LV}, index=ROWS)
res.index.name = "vintage"
res.round(2).to_csv(BASE + r"\parameter\battery_density_by_segment_year.csv", encoding="utf-8-sig")
