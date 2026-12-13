from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[3]; ENC = "utf-8-sig"
FWD = ROOT/"output_2"/"R3"/"forward"
GIR = FWD/"rebound_GIR_by_year.csv"
SALES = ROOT/"data_2"/"future_sales"/"params"/"seven_city_ev_sales_by_year.csv"
MILE = ROOT/"data_2"/"carbon_accounting"/"params"/"mileage_by_year.csv"
OUT = FWD

ADOPT = "enhanced"
CENTRAL = ("S1", "mid", "mid")
CARBKEY = ["EF_scenario", "s_rec_tier", "phi_tier"]
ENDS = ["total", "mfg", "use", "eol"]
STAGE_OUT = {"total": "total", "mfg": "manufacturing", "use": "use", "eol": "eol"}
LIFE = 15

km_yr = float(pd.read_csv(MILE, encoding=ENC)["mileage_km_per_year"].iloc[-1])
L = km_yr * LIFE

sa = pd.read_csv(SALES, encoding=ENC)
sa = sa[(sa["scenario"] == ADOPT) & (sa["year"] >= 2025) & (sa["year"] <= 2060)].copy()
sa["N_veh"] = sa["ev_sales_10k"] * 1e4
N = sa.set_index(["year", "region"])["N_veh"]

g = pd.read_csv(GIR, encoding=ENC)
cols = {e: [f"E_A_{e}", f"E_B_{e}", f"E_C_{e}"] for e in ENDS}


def agg_one_combo(gc, per_city=False):
    m = gc.merge(N.rename("N_veh"), left_on=["year", "region"], right_index=True, how="left")
    w = m["N_veh"] * L / 1e12
    for e in ENDS:
        for s, col in zip("ABC", cols[e]):
            m[f"_{s}_{e}"] = m[col] * w
    if per_city:
        return m.groupby("region")[[f"_{s}_{e}" for e in ENDS for s in "ABC"]].sum().reset_index()
    return {f"{s}_{e}": m[f"_{s}_{e}"].sum() for e in ENDS for s in "ABC"}


def to_record(d, carbon_label):
    recs = []
    for e in ENDS:
        EA, EB, EC = d[f"A_{e}"], d[f"B_{e}"], d[f"C_{e}"]
        tech = EA - EB; dER = EC - EB
        recs.append({"adoption_scenario": ADOPT, "carbon_scenario": carbon_label, "stage": STAGE_OUT[e],
                     "E_A_Mt": EA, "E_B_Mt": EB, "E_C_Mt": EC,
                     "tech_benefit_Mt": tech, "dE_R_Mt": dER,
                     "true_ratio_pct": 100 * dER / tech if tech != 0 else np.nan})
    return recs


combos = list(g.groupby(CARBKEY))
per_combo_tot = {key: agg_one_combo(gc, per_city=False) for key, gc in combos}

main = to_record(per_combo_tot[CENTRAL], "central_S1_mid_mid")
dfc = pd.DataFrame([{"combo": k, **to_record(v, k)[i]} for k, v in per_combo_tot.items() for i in range(len(ENDS))])
for e in ENDS:
    sub = dfc[dfc["stage"] == STAGE_OUT[e]]
    for lab, fn in [("min_27combos", "min"), ("max_27combos", "max")]:
        main.append({"adoption_scenario": ADOPT, "carbon_scenario": lab, "stage": STAGE_OUT[e],
                     "E_A_Mt": getattr(sub["E_A_Mt"], fn)(), "E_B_Mt": getattr(sub["E_B_Mt"], fn)(),
                     "E_C_Mt": getattr(sub["E_C_Mt"], fn)(),
                     "tech_benefit_Mt": getattr(sub["tech_benefit_Mt"], fn)(),
                     "dE_R_Mt": getattr(sub["dE_R_Mt"], fn)(),
                     "true_ratio_pct": getattr(sub["true_ratio_pct"], fn)()})
pd.DataFrame(main).round(4).to_csv(OUT/"cumulative_Mt_sevencity.csv", index=False, encoding=ENC)

gc_central = [gc for key, gc in combos if key == CENTRAL][0]
city = agg_one_combo(gc_central, per_city=True)
crecs = []
for _, r in city.iterrows():
    for e in ENDS:
        EA, EB, EC = r[f"_A_{e}"], r[f"_B_{e}"], r[f"_C_{e}"]
        crecs.append({"region": r["region"], "adoption_scenario": ADOPT, "carbon_scenario": "central_S1_mid_mid", "stage": STAGE_OUT[e],
                      "E_A_Mt": EA, "E_B_Mt": EB, "E_C_Mt": EC,
                      "tech_benefit_Mt": EA - EB, "dE_R_Mt": EC - EB,
                      "true_ratio_pct": 100 * (EC - EB) / (EA - EB) if EA != EB else np.nan})
pd.DataFrame(crecs).round(4).to_csv(OUT/"cumulative_Mt_by_city.csv", index=False, encoding=ENC)

P = pd.read_csv(OUT/"perkm_by_scenario_year.csv", encoding=ENC)
_YRS = N.index.get_level_values("year").unique(); _REGS = N.index.get_level_values("region").unique()
P = P[P.year.isin(_YRS) & P.region.isin(_REGS)].copy()
P["mfg"] = P["battery"] + P["body"]
SEND = {"mfg": "mfg", "use": "use", "eol": "eol", "total": "perkm"}


def agg_scn(df, keys):
    m = df.merge(N.rename("N_veh"), left_on=["year", "region"], right_index=True, how="left")
    w = m["N_veh"] * L / 1e12
    for e, col in SEND.items(): m[f"_{e}"] = m[col] * w
    return m.groupby(keys)[[f"_{e}" for e in SEND]].sum()


GX = agg_scn(P[P.scenario == "x11_both_upsizing"], CARBKEY + ["SSP"])
GC = agg_scn(P[P.scenario == "C_tech_responsive"], CARBKEY)
irecs = []
for (ef, sr, phi, ssp), rx in GX.iterrows():
    rc = GC.loc[(ef, sr, phi)]
    for e in SEND:
        irecs.append({"carbon_combo": f"{ef}/{sr}/{phi}", "EF_scenario": ef, "s_rec_tier": sr, "phi_tier": phi, "SSP": ssp, "stage": e,
                      "E_C_Mt": rc[f"_{e}"], "E_x11_Mt": rx[f"_{e}"], "income_add_Mt": rx[f"_{e}"] - rc[f"_{e}"]})
pd.DataFrame(irecs)[["carbon_combo", "SSP", "stage", "E_C_Mt", "E_x11_Mt", "income_add_Mt"]].round(4).to_csv(OUT/"cumulative_Mt_x11_income.csv", index=False, encoding=ENC)

Pc = P[(P.scenario == "x11_both_upsizing") & (P.EF_scenario == "S1") & (P.s_rec_tier == "mid") & (P.phi_tier == "mid") & (P.SSP == "SSP2")]
mxc = Pc.merge(N.rename("N_veh"), left_on=["year", "region"], right_index=True)
xrows = []
for cty, sub in mxc.groupby("region"):
    w2 = sub["N_veh"] * L / 1e12
    xrows.append({"region": cty, **{f"E_x11_{e}": float((sub[col] * w2).sum()) for e, col in SEND.items()}})
pd.DataFrame(xrows).round(4).to_csv(OUT/"cumulative_Mt_by_city_income.csv", index=False, encoding=ENC)
