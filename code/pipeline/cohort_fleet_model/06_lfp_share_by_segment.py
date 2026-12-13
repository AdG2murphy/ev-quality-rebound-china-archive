import numpy as np, pandas as pd
BASE = r"..\..\data\cohort_fleet_model"
LV = ["A00", "A0", "A", "B", "C", "D"]
YEARS = list(range(2020, 2026))
logit = lambda p: np.log(p / (1 - p))
sig = lambda x: 1 / (1 + np.exp(-x))

mk = pd.read_csv(BASE + r"\raw\vehicle_library.csv", encoding="utf-8-sig").dropna(subset=["battery-type"]).copy()
is_lfp = mk["battery-type"].astype(str).str.contains("LFP|LFP|LFP")
is_ncm = mk["battery-type"].astype(str).str.contains("NMC|NMC|NCM|NCA")
other = mk[~is_lfp & ~is_ncm]["battery-type"].value_counts()
if len(other): print("drop other battery types(not in either chemistry):", dict(other))
mk = mk[is_lfp | is_ncm].copy(); mk["is_lfp"] = is_lfp[is_lfp | is_ncm]
g = mk[mk["model_year"].isin(YEARS)].groupby(["model_year", "segment"])["is_lfp"].agg(k="sum", n="count")
g["s"] = (g["k"] + 0.5) / (g["n"] + 1)
SMK = {(int(y), c): float(g.loc[(y, c), "s"]) for (y, c) in g.index}

zc = pd.read_excel(BASE + r"\raw\annual_battery_installations_by_type.xlsx", sheet_name="Sheet1", header=0)
zc = zc.set_index(zc.columns[0])
zc.columns = [int(str(c).replace("year", "")) for c in zc.columns]
lfp_row = [i for i in zc.index if "LFP" in str(i)][0]
ncm_row = [i for i in zc.index if "NMC" in str(i)][0]
TGT = {y: float(zc.loc[lfp_row, y]) / (float(zc.loc[lfp_row, y]) + float(zc.loc[ncm_row, y])) for y in zc.columns}

sk = pd.read_csv(BASE + r"\parameter\skeleton.csv", encoding="utf-8-sig")
sk["vintage"] = sk["vintage"].astype(str)
C = pd.read_csv(BASE + r"\parameter\capacity_by_segment_year.csv", encoding="utf-8-sig")
C["vintage"] = C["vintage"].astype(str)
Clong = C.melt(id_vars="vintage", var_name="segment", value_name="C_cls_kWh").dropna(subset=["C_cls_kWh"])
nat = sk[sk["region"] == "National"].merge(Clong, on=["vintage", "segment"], how="left")
nat["in_service_energy_kwh"] = nat["stock_vehicles"] * nat["C_cls_kWh"]

def solve_lambda(shape_s, weight, s_tgt):
    L = np.array([logit(s) for s in shape_s]); w = np.array(weight); w = w / w.sum()
    lo, hi = -15.0, 15.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if float((w * sig(L + mid)).sum()) < s_tgt: lo = mid
        else: hi = mid
    lam = (lo + hi) / 2
    return lam, sig(L + lam)

out = {c: {} for c in LV}; lam_log = {}; chk = 0.0

wv = nat[(nat["vintage"] == "vhist") & (nat["obs_year"] == 2019)].set_index("segment")["in_service_energy_kwh"]
av = [c for c in LV if c in wv.index and (2020, c) in SMK]
lam_v, s_v = solve_lambda([SMK[(2020, c)] for c in av], [wv[c] for c in av], TGT[2019])
lam_log["vhist"] = lam_v
for c, s in zip(av, s_v): out[c]["vhist"] = s
chk = max(chk, abs(sum((wv[c] / wv[av].sum()) * out[c]["vhist"] for c in av) - TGT[2019]))

for t in YEARS:
    wt = nat[(nat["vintage"] == str(t)) & (nat["obs_year"] == t)].set_index("segment")["in_service_energy_kwh"]
    av = [c for c in LV if c in wt.index and (t, c) in SMK]
    lam_t, s_t = solve_lambda([SMK[(t, c)] for c in av], [wt[c] for c in av], TGT[t])
    lam_log[str(t)] = lam_t
    for c, s in zip(av, s_t): out[c][str(t)] = s
    chk = max(chk, abs(sum((wt[c] / wt[av].sum()) * out[c][str(t)] for c in av) - TGT[t]))

rows = ["vhist"] + [str(y) for y in YEARS]
res = pd.DataFrame({c: [out[c].get(r, np.nan) for r in rows] for c in LV}, index=rows)
res.index.name = "vintage"
res.round(4).to_csv(BASE + r"\parameter\lfp_share_by_segment_year.csv", encoding="utf-8-sig")
