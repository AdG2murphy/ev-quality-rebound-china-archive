from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[3]
FWD = ROOT/"output_2"/"R3"/"forward"; DATA = ROOT/"data_2"; R2 = ROOT/"output_2"/"R2"; ENC = "utf-8-sig"
REG = ["Shanghai", "Beijing", "Guangzhou", "Shenzhen", "Nanjing", "Chengdu", "Chongqing"]
CLS = ["A00", "A0", "A", "B", "C", "D"]
VCOMP = ["per_vehicle_perkm", "per_vehicle_battery", "per_vehicle_body", "per_vehicle_use", "per_vehicle_eol"]
ECOMP = ["perkm", "battery", "body", "use", "eol"]
CARBKEY = ["EF_scenario", "s_rec_tier", "phi_tier"]
YEARS = list(range(2025, 2061))
KM_YR, LIFE, FU = 10000.0, 15, 150000.0
ETA_CH = 0.90
TARGETS = [23, 25]
STAGES = {"total": ["perkm"], "mfg": ["battery", "body"], "use": ["use"], "eol": ["eol"]}

det = pd.read_csv(FWD/"per_vehicle_perkm_by_segment_year.csv", encoding=ENC).rename(columns={"ef_scenario": "EF_scenario"})
det = det[det.year.isin(YEARS)].copy()
det25 = det[det.year == 2025]
frz = det25[(det25.EF_scenario == "S1") & (det25.s_rec_tier == "mid") & (det25.phi_tier == "mid")][["region", "segment", "per_vehicle_battery", "per_vehicle_body", "per_vehicle_eol"]].copy()
efdf = pd.read_csv(DATA/"carbon_accounting"/"raw"/"forward"/"grid_emission_factor_by_year.csv", encoding=ENC)
EF2025 = {r: float(efdf[(efdf.region == r) & (efdf.scenario == "S1") & (efdf.year == 2025)]["EF"].iloc[0]) for r in REG}
phys = pd.read_csv(FWD/"trajectory_base"/"physical_by_segment_year.csv", encoding=ENC)
ECR25 = {c: float(phys[(phys.segment == c) & (phys.year == 2025)]["ECR_kWh100km"].iloc[0]) for c in CLS}
frz["per_vehicle_use"] = frz.apply(lambda x: ECR25[x.segment] / 100 * KM_YR / ETA_CH * (LIFE * EF2025[x.region]) * 1000 / FU, axis=1)
frz["per_vehicle_perkm"] = frz["per_vehicle_battery"] + frz["per_vehicle_body"] + frz["per_vehicle_use"] + frz["per_vehicle_eol"]

tr = pd.read_parquet(R2/"exp1_share_trace.parquet")
tr = tr[(tr.k == 1.0) & (tr["beta_tier"] == "central") & (tr.region.isin(REG)) & (tr.year.isin(YEARS))]
s00 = tr[(tr.scenario == "X00_neither") & (tr.SSP == "SSP2")][["region", "year", "segment", "share"]]
s01 = tr[(tr.scenario == "X01_cost_only") & (tr.SSP == "SSP2")][["region", "year", "segment", "share"]]
s10 = tr[tr.scenario == "X10_income_only"][["region", "SSP", "year", "segment", "share"]]
s11 = tr[tr.scenario == "X11_both"][["region", "SSP", "year", "segment", "share"]]
x11f = pd.read_csv(R2/"share_X11.csv", encoding=ENC)
obs0 = x11f[(x11f.year == 2025) & (x11f.region.isin(REG)) & (x11f.SSPscenario == "SSP2")][["region", "segment", "share"]].drop_duplicates(["region", "segment"])
obs = obs0.merge(pd.DataFrame({"year": YEARS}), how="cross")


def fleet(share, veh, extra):
    on = ["region", "year", "segment"] if "year" in veh.columns else ["region", "segment"]
    m = share.merge(veh, on=on)
    for vc, ec in zip(VCOMP, ECOMP): m[ec] = m["share"] * m[vc]
    return m.groupby(["region", "year"] + extra, as_index=False)[ECOMP].sum()


detA = pd.read_csv(FWD/"per_vehicle_perkm_notech_by_segment_year.csv", encoding=ENC).rename(columns={"ef_scenario": "EF_scenario"})
detA = detA[detA.year.isin(YEARS)].copy()
E_A = fleet(s00, detA, ["EF_scenario"])
E_A_old = fleet(s00, frz, [])
E_B = fleet(s00, det, CARBKEY)
E_C = fleet(s01, det, CARBKEY)
E_x10 = fleet(s10, det, CARBKEY + ["SSP"])
E_x11 = fleet(s11, det, CARBKEY + ["SSP"])
E_obs = fleet(obs, det, CARBKEY)


def tag(df, name, basis):
    d = df.copy(); d.insert(0, "scenario", name); d["carbon_basis"] = basis
    for k in CARBKEY + ["SSP"]:
        if k not in d.columns: d[k] = "-"
    return d[["scenario", "carbon_basis", "region", "year"] + CARBKEY + ["SSP"] + ECOMP]


allper = pd.concat([tag(E_A, "A_no_tech", "tech_frozen_grid_down"), tag(E_A_old, "A_fully_frozen", "frozen_2025"),
                    tag(E_B, "B_tech_fixed_choice", "annual"),
                    tag(E_C, "C_tech_responsive", "annual"), tag(E_x10, "x10_income_only", "annual"),
                    tag(E_x11, "x11_both_upsizing", "annual"), tag(E_obs, "observed_frozen", "annual")], ignore_index=True)
for c in ECOMP: allper[c] = allper[c].round(4)
allper.to_csv(FWD/"perkm_by_scenario_year.csv", index=False, encoding=ENC)

rn = lambda df, suf: df.rename(columns={c: c + suf for c in ECOMP})
gir = rn(E_B, "_B").merge(rn(E_C, "_C"), on=["region", "year"] + CARBKEY).merge(rn(E_A, "_A"), on=["region", "year", "EF_scenario"])
out = gir[["region", "year"] + CARBKEY].copy()
for st, comps in STAGES.items():
    A = sum(gir[c + "_A"] for c in comps); B = sum(gir[c + "_B"] for c in comps); C = sum(gir[c + "_C"] for c in comps)
    G = A - B; I = C - B
    out[f"E_A_{st}"] = A.round(3); out[f"E_B_{st}"] = B.round(3); out[f"E_C_{st}"] = C.round(3)
    out[f"G_{st}"] = G.round(3); out[f"I_{st}"] = I.round(3)
    out[f"R_{st}"] = np.where(G > 1e-6, (I / G), np.nan).round(5)
out.to_csv(FWD/"rebound_GIR_by_year.csv", index=False, encoding=ENC)

inc = rn(E_x11, "_11").merge(rn(E_C, "_01"), on=["region", "year"] + CARBKEY)
ic = inc[["region", "SSP", "year"] + CARBKEY].copy()
for st, comps in STAGES.items():
    ic[f"income_add_{st}"] = (sum(inc[c + "_11"] for c in comps) - sum(inc[c + "_01"] for c in comps)).round(3)
ic.to_csv(FWD/"income_add_by_year.csv", index=False, encoding=ENC)

rows = []
p60 = allper[allper.year == 2060]
for name, g in p60.groupby("scenario"):
    for reg in REG:
        v = g[g.region == reg]["perkm"].to_numpy(float)
        for tgt in TARGETS:
            rows.append((name, reg, tgt, len(v), round(v.mean(), 2), round(v.min(), 2), round(v.max(), 2), round(100 * (v <= tgt).mean(), 1)))
pd.DataFrame(rows, columns=["scenario", "region", "target", "n_combos", "perkm_mean", "min", "max", "meet_rate_pct"]).to_csv(FWD/"attainment_by_scenario_2060.csv", index=False, encoding=ENC)
