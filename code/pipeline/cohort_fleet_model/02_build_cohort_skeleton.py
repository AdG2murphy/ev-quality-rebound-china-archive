import math, numpy as np, pandas as pd, os

BASE = r"..\..\data\cohort_fleet_model"
YEARS_OUT = list(range(2019, 2026))
YEARS_SALE = list(range(2020, 2026))

par = pd.read_csv(BASE + r"\raw\lifetime_params.csv", encoding="utf-8-sig").set_index("parameter")["value"]
MEAN = float(par["mean_lifetime_year"]); BETA = float(par["weibull_beta"]); VB = int(float(par["vhistequivalent vintage"]))
LAM = MEAN / math.gamma(1 + 1 / BETA)
S = lambda a: math.exp(-(a / LAM) ** BETA) if a > 0 else 1.0
S_VH2019 = S(2019 - VB)
print("lifetimeparameter: meanvalue=%.1fyear beta=%.2f -> lambda=%.3f; vhistequivalent vintage=%d (2019age%d, S=%.3f)"
      % (MEAN, BETA, LAM, VB, 2019 - VB, S_VH2019))

parc = pd.read_excel(BASE + r"\raw\ev_stock_2019_2025.xlsx", sheet_name="BEVcount")
parc.columns = ["region"] + list(parc.columns[1:])
parc = parc.set_index("region")
P2019 = parc[2019].astype(float)
print("\n2019stock(veh):"); print(P2019.to_string())

nat = pd.read_excel(BASE + r"\raw\national_ev_sales_by_segment.xlsx", header=1)
nat = nat.rename(columns={nat.columns[0]: "year"}).set_index("year")
nat = (nat.apply(pd.to_numeric, errors="coerce").fillna(0.0) * 1e4).loc[YEARS_SALE]
CLASSES = list(nat.columns)
print("\nsegment:", CLASSES)
print("national sales by segment(veh):"); print(nat.round(0).astype(np.int64).to_string())

city_raw = pd.read_excel(BASE + r"\raw\2020-2025seven_city_sales_by_segment.xlsx", sheet_name="data source", header=0)
city_raw.columns = [str(c).strip() for c in city_raw.columns]
assert set(["year", "city", "fuel_type", "segment", "wheelbase"]).issubset(city_raw.columns), city_raw.columns
qty_col = [c for c in city_raw.columns if "count" in c][0]
city_raw = city_raw[city_raw["fuel_type"] == "BEV"].copy()
city_raw["wheelbase"] = pd.to_numeric(city_raw["wheelbase"], errors="coerce")

thr = pd.read_csv(BASE + r"\raw\segment_wheelbase_threshold.csv", encoding="utf-8-sig")
assert list(thr["segment"]) == CLASSES, "threshold segment order must match national table: %s" % list(thr["segment"])
cuts = [-np.inf] + [float(x) for x in thr["wheelbase_max_mm"][:-1]] + [np.inf]
print("\nwheelbase cutpoint(right-closed, mm):", cuts[1:-1], "(autohome measured, follows sub-cohort version)")

n0 = len(city_raw)
city_raw = city_raw[(city_raw[qty_col] > 0) & city_raw["wheelbase"].notna()]
drop = n0 - len(city_raw)
if drop: print("drop count<=0 or wheelbase missing rows: %d" % drop)
city_raw["segment"] = pd.cut(city_raw["wheelbase"], bins=cuts, labels=CLASSES, right=True).astype("object")
city_raw.loc[(city_raw["year"] <= 2022) & (city_raw["segment"] == "D"), "segment"] = "C"
print("relabelled segment share(sales-weighted): " + ", ".join(
    "%s=%.1f%%" % (k, v / city_raw[qty_col].sum() * 100)
    for k, v in city_raw.groupby("segment")[qty_col].sum().items()))

city = (city_raw.groupby(["city", "year", "segment"])[qty_col].sum()
        .unstack("segment").fillna(0.0))
ALL_CLASSES = CLASSES

regions = {}
regions["National"] = nat.reindex(columns=ALL_CLASSES).fillna(0.0)
for ct in sorted(city.index.get_level_values("city").unique()):
    df = city.loc[ct].reindex(index=YEARS_SALE, columns=ALL_CLASSES).fillna(0.0)
    regions[ct] = df

p_idx = [str(i).strip() for i in P2019.index]
for r in regions:
    if r not in p_idx:
        print("[warn] region name mismatch: sales table[%s] not in stock table %s" % (r, p_idx))

def surv(t, v):
    if v == VB:
        return S(t - VB) / S_VH2019 if t >= 2019 else 1.0
    return S(t - v)

vh = pd.read_csv(BASE + r"\raw\vhist_split_2019_share.csv", encoding="utf-8-sig").set_index("region")
rows = []
for reg, sal in regions.items():
    p0 = float(P2019[reg])
    sh2019 = vh.loc[reg].reindex(ALL_CLASSES).astype(float).fillna(0.0)
    assert abs(sh2019.sum() - 1.0) < 1e-6, "vhistshare not normalized: %s=%.6f" % (reg, sh2019.sum())
    n = {VB: p0 * sh2019}
    for y in YEARS_SALE:
        n[y] = sal.loc[y]
    for t in YEARS_OUT:

        for v in [b for b in n if b <= t]:
            stock_v = n[v] * surv(t, v)
            ret_v = n[v] * (surv(t - 1, v) - surv(t, v)) if t > 2019 else pd.Series(0.0, index=ALL_CLASSES)
            for cls in ALL_CLASSES:
                if stock_v[cls] > 0 or ret_v[cls] > 0:
                    rows.append({"region": reg, "obs_year": t, "vintage": "vhist" if v == VB else v,
                                 "segment": cls, "stock_vehicles": float(stock_v[cls]), "retired_vehicles": float(ret_v[cls])})

out = pd.DataFrame(rows)
os.makedirs(BASE + r"\parameter", exist_ok=True)
out.to_csv(BASE + r"\parameter\skeleton.csv", index=False, encoding="utf-8-sig")
