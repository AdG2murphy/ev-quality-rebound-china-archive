import numpy as np, pandas as pd
BASE = r"..\..\data\cohort_fleet_model"
LV = ["A00", "A0", "A", "B", "C", "D"]
VINTAGES = list(range(2020, 2026))

sk = pd.read_csv(BASE + r"\parameter\skeleton.csv", encoding="utf-8-sig")
nat = sk[sk["region"] == "National"].copy()
nat["vintage"] = nat["vintage"].astype(str)

shape = pd.read_csv(BASE + r"\raw\segment_mean_capacity_trend.csv", index_col=0, encoding="utf-8-sig")
shape.columns = [int(c) for c in shape.columns]
SH = {(cls, y): (float(shape.loc[cls, y]) if (cls in shape.index and not pd.isna(shape.loc[cls, y])) else np.nan)
      for cls in LV for y in VINTAGES}

cb = pd.read_csv(BASE + r"\raw\mean_capacity_per_vehicle.csv", encoding="utf-8-sig")
Cbar = {int(r["year"]): float(r["mean_kwh"]) for _, r in cb.iterrows()}

N = {(int(r["obs_year"]), str(r["vintage"]), r["segment"]): float(r["stock_vehicles"]) for _, r in nat.iterrows()}
def Ncls(t, v):
    return pd.Series({cls: N.get((int(t), str(v), cls), 0.0) for cls in LV})

Ccls = {}
alpha, chk = {}, {}

nv = Ncls(2019, "vhist")
sh_vh = pd.Series({cls: SH[(cls, 2020)] for cls in LV})
mask = nv.gt(0) & sh_vh.notna()
alpha["vhist"] = Cbar[2019] * nv[mask].sum() / (nv[mask] * sh_vh[mask]).sum()
for cls in LV:
    if mask[cls]:
        Ccls[("vhist", cls)] = alpha["vhist"] * sh_vh[cls]
chk["vhist"] = (Cbar[2019], (nv[mask] * sh_vh[mask] * alpha["vhist"]).sum() / nv[mask].sum())

for t in VINTAGES:

    known_E, total_N, unknown_coef = 0.0, 0.0, 0.0
    for v in (["vhist"] + list(range(2020, t + 1))):
        nvt = Ncls(t, str(v))
        total_N += nvt.sum()
        if v == t:
            for cls in LV:
                if nvt[cls] > 0 and not np.isnan(SH[(cls, t)]):
                    unknown_coef += nvt[cls] * SH[(cls, t)]
        else:
            for cls in LV:
                if nvt[cls] > 0:
                    known_E += nvt[cls] * Ccls[(str(v), cls)]
    alpha[t] = (Cbar[t] * total_N - known_E) / unknown_coef
    for cls in LV:
        if not np.isnan(SH[(cls, t)]) and Ncls(t, t)[cls] > 0:
            Ccls[(str(t), cls)] = alpha[t] * SH[(cls, t)]

    E = sum(Ncls(t, str(v))[cls] * Ccls.get((str(v), cls), 0.0)
            for v in (["vhist"] + list(range(2020, t + 1))) for cls in LV
            if (str(v), cls) in Ccls)
    chk[t] = (Cbar[t], E / total_N)

rows = ["vhist"] + VINTAGES
out = pd.DataFrame({cls: [Ccls.get((str(v), cls), np.nan) for v in rows] for cls in LV},
                   index=[str(v) for v in rows])
out.index.name = "vintage"
out.round(2).to_csv(BASE + r"\parameter\capacity_by_segment_year.csv", encoding="utf-8-sig")

adf = pd.DataFrame({
    "vintage": [str(v) for v in rows],
    "alpha": [round(alpha[v], 4) for v in rows],
    "target_mean_capacity_kwh": [round(chk[v][0], 2) for v in rows],
    "model_stock_mean_capacity_kwh": [round(chk[v][1], 2) for v in rows],
    "deviation": [round(chk[v][1] - chk[v][0], 4) for v in rows],
})
adf.to_csv(BASE + r"\parameter\capacity_alpha_calibration.csv", index=False, encoding="utf-8-sig")
