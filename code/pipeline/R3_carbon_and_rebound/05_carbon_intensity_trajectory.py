from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[3]
FWD = ROOT/"data_2"/"carbon_accounting"/"raw"/"forward"
OUT = ROOT/"output_2"/"R3"/"forward"/"trajectory_base"; OUT.mkdir(parents=True, exist_ok=True)
ENC = "utf-8-sig"
YEARS = list(range(2025, 2101))
EF_SCN = ["S1", "S4", "S5"]
PHI_T = {"slow": "mult_slow", "mid": "mult_mid", "fast": "mult_fast"}
SREC_T = {"slow": "srec_2050_slow", "mid": "srec_2050_mid", "fast": "srec_2050_fast"}
CHEM = ["LFP", "NMC"]; MAT = ["steel", "aluminium", "other"]

efdf = pd.read_csv(FWD/"grid_emission_factor_by_year.csv", encoding=ENC)
EFn = {s: efdf[(efdf["region"] == "National") & (efdf["scenario"] == s)].set_index("year")["EF"].to_dict() for s in EF_SCN}
EFr = lambda y, s: EFn[s][min(int(y), 2060)] / EFn[s][2025]

bp = pd.read_csv(FWD/"battery_mfg_carbon_trajectory_params.csv", encoding=ENC).set_index("symbol")
par = lambda sym, c: float(bp.loc[sym, c])
I0 = {c: par("I0", c) for c in CHEM}
PE = {c: par("p_e", c) for c in CHEM}
CFL = {c: par("c_floor", c) for c in CHEM}
RS = {c: par("r_s", c) for c in CHEM}
R0 = {c: (1 - PE[c]) * I0[c] - CFL[c] for c in CHEM}
EMX = {c: (I0[c] - CFL[c]) / I0[c] for c in CHEM}
MULT = {t: par(sym, "LFP") for t, sym in PHI_T.items()}


def rate(c, y, mult):
    r2050 = PE[c] * mult
    k = 1 - ((EMX[c] - r2050) / (EMX[c] - PE[c])) ** (1 / 25)
    return EMX[c] - (EMX[c] - PE[c]) * (1 - k) ** (y - 2025)


def I_s(c, y, scn, mult):
    r = rate(c, y, mult); phi = (r - PE[c]) * I0[c] / R0[c]
    return r * I0[c] * EFr(y, scn) + CFL[c] + (1 - phi) * R0[c] * (1 - RS[c]) ** (y - 2025)


gl = pd.read_csv(FWD/"glider_material_intensity_params.csv", encoding=ENC).set_index("material")


def s_rec(m, y, tier):
    if gl.loc[m, "srec_shape"] == "none": return 0.0
    s0 = float(gl.loc[m, "srec_2025"]); cap = float(gl.loc[m, "srec_ceiling"]); s50 = float(gl.loc[m, SREC_T[tier]])
    lam = 1 - ((cap - s50) / (cap - s0)) ** (1 / 25)
    return cap - (cap - s0) * (1 - lam) ** (y - 2025)


def nonelec(m, y):
    drop = float(gl.loc[m, "nonelec_drop"]); ty = float(gl.loc[m, "nonelec_floor_year"])
    return 1 - drop * min(1.0, max(0.0, (y - 2025) / (ty - 2025)))


def I_mat(m, y, scn, tier):
    efr = EFr(y, scn); nf = nonelec(m, y)
    prim = float(gl.loc[m, "primary_intensity"]); sec = float(gl.loc[m, "secondary_intensity"])
    pep = float(gl.loc[m, "primary_elec_share"]); pes = float(gl.loc[m, "secondary_elec_share"])
    Ip = prim * (pep * efr + (1 - pep) * nf); Is = sec * (pes * efr + (1 - pes) * nf)
    s = s_rec(m, y, tier)
    return (1 - s) * Ip + s * Is


a1 = pd.DataFrame([(c, y, scn, t, round(I_s(c, y, scn, m), 4))
                   for c in CHEM for scn in EF_SCN for t, m in MULT.items() for y in YEARS],
                  columns=["chemistry", "year", "ef_scenario", "phi_tier", "I_s_kgCO2perkWh"])
a1.to_csv(OUT/"intensity_battery_Is.csv", index=False, encoding=ENC)
a2 = pd.DataFrame([(m, y, scn, t, round(I_mat(m, y, scn, t), 4))
                   for m in MAT for scn in EF_SCN for t in SREC_T for y in YEARS],
                  columns=["material", "year", "ef_scenario", "s_rec_tier", "I_mat_kgCO2perkg"])
a2.to_csv(OUT/"intensity_material_Imat.csv", index=False, encoding=ENC)
a3b = pd.DataFrame([(c, t, y, round(rate(c, y, MULT[t]), 6), round((rate(c, y, MULT[t]) - PE[c]) * I0[c] / R0[c], 6))
                    for c in CHEM for t in MULT for y in YEARS], columns=["chemistry", "phi_tier", "year", "electrification_rate", "phi_retrofit_progress"])
a3g = pd.DataFrame([(m, t, y, round(s_rec(m, y, t), 6), round(nonelec(m, y), 6))
                    for m in ["steel", "aluminium"] for t in SREC_T for y in YEARS], columns=["material", "s_rec_tier", "year", "s_rec_penetration", "non_power_factor"])
a3b.to_csv(OUT/"diag_battery_rate.csv", index=False, encoding=ENC)
a3g.to_csv(OUT/"diag_srec.csv", index=False, encoding=ENC)

FREEZE_SREC = True


def I_s_A(c, y, scn):
    return PE[c] * I0[c] * EFr(y, scn) + CFL[c] + R0[c]


def I_mat_A(m, y, scn):
    efr = EFr(y, scn)
    prim = float(gl.loc[m, "primary_intensity"]); sec = float(gl.loc[m, "secondary_intensity"])
    pep = float(gl.loc[m, "primary_elec_share"]); pes = float(gl.loc[m, "secondary_elec_share"])
    Ip = prim * (pep * efr + (1 - pep))
    Is = sec * (pes * efr + (1 - pes))
    s = float(gl.loc[m, "srec_2025"]) if FREEZE_SREC else s_rec(m, y, "mid")
    return (1 - s) * Ip + s * Is


a1A = pd.DataFrame([(c, y, scn, round(I_s_A(c, y, scn), 4)) for c in CHEM for scn in EF_SCN for y in YEARS],
                   columns=["chemistry", "year", "ef_scenario", "I_s_A_kgCO2perkWh"])
a1A.to_csv(OUT/"intensity_battery_Is_notech.csv", index=False, encoding=ENC)
a2A = pd.DataFrame([(m, y, scn, round(I_mat_A(m, y, scn), 4)) for m in MAT for scn in EF_SCN for y in YEARS],
                   columns=["material", "year", "ef_scenario", "I_mat_A_kgCO2perkg"])
a2A.to_csv(OUT/"intensity_material_Imat_notech.csv", index=False, encoding=ENC)
