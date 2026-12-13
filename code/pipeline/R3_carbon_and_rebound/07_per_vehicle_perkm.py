from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/"data_2"; BASE = ROOT/"output_2"/"R3"/"forward"/"trajectory_base"
OUT = ROOT/"output_2"/"R3"/"forward"; OUT.mkdir(parents=True, exist_ok=True)
ENC = "utf-8-sig"
CLS = ["A00", "A0", "A", "B", "C", "D"]
REG = ["Shanghai", "Beijing", "Guangzhou", "Shenzhen", "Nanjing", "Chengdu", "Chongqing"]
EF_SCN = ["S1", "S4", "S5"]; SREC_T = ["slow", "mid", "fast"]; PHI_T = ["slow", "mid", "fast"]
YEARS = np.arange(2025, 2101); NY = len(YEARS)
KM_YR, LIFE, FU = 10000.0, 15, 150000.0
ETA_CH = 0.90
W = np.array([0.5] + [1.0] * 14 + [0.5])
rd = lambda p: pd.read_csv(p, encoding=ENC)

a1 = rd(BASE/"intensity_battery_Is.csv"); a2 = rd(BASE/"intensity_material_Imat.csv")
def yarr(df, kcols, vcol):
    return {k: g.sort_values("year")[vcol].to_numpy(float) for k, g in df.groupby(kcols)}
IS = yarr(a1, ["chemistry", "ef_scenario", "phi_tier"], "I_s_kgCO2perkWh")
IM = yarr(a2, ["material", "ef_scenario", "s_rec_tier"], "I_mat_kgCO2perkg")

c1 = rd(BASE/"physical_by_segment_year.csv")
phys = {c: c1[c1.segment == c].sort_values("year") for c in CLS}
CAP = {c: float(phys[c]["capacity_kwh"].iloc[0]) for c in CLS}
LFPs = {c: float(phys[c]["lfp_share"].iloc[0]) for c in CLS}
MBAT = {c: phys[c]["battery_mass_kg"].to_numpy(float) for c in CLS}
MBODY = {c: float(phys[c]["body_mass_kg"].iloc[0]) for c in CLS}
ECRF = {c: phys[c]["ECR_kWh100km"].to_numpy(float) for c in CLS}

occ = rd(DATA/"carbon_accounting"/"params"/"body_material_intensity_by_segment.csv").set_index("segment")
OCC = {c: (float(occ.loc[c, "steel_share"]), float(occ.loc[c, "aluminium_share"]), float(occ.loc[c, "other_share"])) for c in CLS}

efdf = rd(DATA/"carbon_accounting"/"raw"/"forward"/"grid_emission_factor_by_year.csv")
EFSUM = {}
for r in REG:
    for e in EF_SCN:
        ef = efdf[(efdf.region == r) & (efdf.scenario == e)].set_index("year")["EF"].to_dict()
        efv = lambda y: ef[min(int(y), 2060)]
        EFSUM[(r, e)] = np.array([sum(W[k] * efv(y + k) for k in range(len(W))) for y in YEARS])

eol = rd(DATA/"carbon_accounting"/"params"/"disposal_params_by_year.csv").set_index("retirement_year")
mx = int(eol.index.max())
PNR = np.array([float(eol.loc[min(int(y) + LIFE, mx), "p_nonrec"]) for y in YEARS])
DISP = np.array([float(eol.loc[min(int(y) + LIFE, mx), "disposal_penalty_kgco2pkg"]) for y in YEARS])


def perkm_veh(c, reg, ef, srec, phi):
    Imfg = LFPs[c] * IS[("LFP", ef, phi)] + (1 - LFPs[c]) * IS[("NMC", ef, phi)]
    st, al, ot = OCC[c]
    Ibody = st * IM[("steel", ef, srec)] + al * IM[("aluminium", ef, srec)] + ot * IM[("other", ef, srec)]
    bat = CAP[c] * Imfg
    bod = MBODY[c] * Ibody
    use = ECRF[c] / 100 * KM_YR / ETA_CH * EFSUM[(reg, ef)]
    scr = MBAT[c] * PNR * DISP
    pk = (bat + bod + use + scr) * 1000 / FU
    return pk, bat * 1000 / FU, bod * 1000 / FU, use * 1000 / FU, scr * 1000 / FU


rows = []
for reg in REG:
    for ef in EF_SCN:
        for srec in SREC_T:
            for phi in PHI_T:
                for c in CLS:
                    pk, bt, bd, us, sc = perkm_veh(c, reg, ef, srec, phi)
                    for i, y in enumerate(YEARS):
                        rows.append((reg, ef, srec, phi, c, int(y), round(float(pk[i]), 4),
                                     round(float(bt[i]), 4), round(float(bd[i]), 4), round(float(us[i]), 4), round(float(sc[i]), 5)))
det = pd.DataFrame(rows, columns=["region", "ef_scenario", "s_rec_tier", "phi_tier", "segment", "year",
                                  "per_vehicle_perkm", "per_vehicle_battery", "per_vehicle_body", "per_vehicle_use", "per_vehicle_eol"])
det.to_csv(OUT/"per_vehicle_perkm_by_segment_year.csv", index=False, encoding=ENC)

a1A = rd(BASE/"intensity_battery_Is_notech.csv"); a2A = rd(BASE/"intensity_material_Imat_notech.csv")
IS_A = yarr(a1A, ["chemistry", "ef_scenario"], "I_s_A_kgCO2perkWh")
IM_A = yarr(a2A, ["material", "ef_scenario"], "I_mat_A_kgCO2perkg")


def perkm_veh_A(c, reg, ef):
    Imfg = LFPs[c] * IS_A[("LFP", ef)] + (1 - LFPs[c]) * IS_A[("NMC", ef)]
    st, al, ot = OCC[c]
    Ibody = st * IM_A[("steel", ef)] + al * IM_A[("aluminium", ef)] + ot * IM_A[("other", ef)]
    bat = CAP[c] * Imfg; bod = MBODY[c] * Ibody
    use = ECRF[c][0] / 100 * KM_YR / ETA_CH * EFSUM[(reg, ef)]
    scr = MBAT[c][0] * PNR * DISP
    pk = (bat + bod + use + scr) * 1000 / FU
    return pk, bat * 1000 / FU, bod * 1000 / FU, use * 1000 / FU, scr * 1000 / FU


rowsA = []
for reg in REG:
    for ef in EF_SCN:
        for c in CLS:
            pk, bt, bd, us, sc = perkm_veh_A(c, reg, ef)
            for i, y in enumerate(YEARS):
                rowsA.append((reg, ef, c, int(y), round(float(pk[i]), 4), round(float(bt[i]), 4),
                              round(float(bd[i]), 4), round(float(us[i]), 4), round(float(sc[i]), 5)))
detA = pd.DataFrame(rowsA, columns=["region", "ef_scenario", "segment", "year", "per_vehicle_perkm", "per_vehicle_battery", "per_vehicle_body", "per_vehicle_use", "per_vehicle_eol"])
detA.to_csv(OUT/"per_vehicle_perkm_notech_by_segment_year.csv", index=False, encoding=ENC)
