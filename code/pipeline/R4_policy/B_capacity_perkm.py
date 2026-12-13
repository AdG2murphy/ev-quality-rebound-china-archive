from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/"data_2"; R3B = ROOT/"output_2"/"R3"/"forward"/"trajectory_base"
POL = DATA/"policy_response"/"params"; OUT = ROOT/"output_2"/"R4"/"capacity_standard"; OUT.mkdir(parents=True, exist_ok=True)
ENC = "utf-8-sig"
CLS = ["A00", "A0", "A", "B", "C", "D"]; JIDX = {c: i for i, c in enumerate(CLS)}
REG = ["Shanghai", "Beijing", "Guangzhou", "Shenzhen", "Nanjing", "Chengdu", "Chongqing"]
EF_SCN = ["S1", "S4", "S5"]; SREC_T = ["slow", "mid", "fast"]; PHI_T = ["slow", "mid", "fast"]
YEARS = np.arange(2025, 2061); NY = len(YEARS)
KM_YR, LIFE, FU = 10000.0, 15, 150000.0; W = np.array([0.5] + [1.0]*14 + [0.5])
ETA_CH = 0.90
BASELINES = ["B1", "B2", "B3", "B4"]
rd = lambda p: pd.read_csv(p, encoding=ENC)

a1 = rd(R3B/"intensity_battery_Is.csv"); a2 = rd(R3B/"intensity_material_Imat.csv")
def yarr(df, kcols, vcol): return {k: g.sort_values("year")[vcol].to_numpy(float)[:NY] for k, g in df.groupby(kcols)}
IS = yarr(a1, ["chemistry", "ef_scenario", "phi_tier"], "I_s_kgCO2perkWh")
IM = yarr(a2, ["material", "ef_scenario", "s_rec_tier"], "I_mat_kgCO2perkg")
c1 = rd(R3B/"physical_by_segment_year.csv"); phys = {c: c1[c1.segment == c].sort_values("year") for c in CLS}
CAP = {c: float(phys[c]["capacity_kwh"].iloc[0]) for c in CLS}
LFPs = {c: float(phys[c]["lfp_share"].iloc[0]) for c in CLS}
MBAT = {c: phys[c]["battery_mass_kg"].to_numpy(float)[:NY] for c in CLS}
MBODY = {c: float(phys[c]["body_mass_kg"].iloc[0]) for c in CLS}
ECRF = {c: phys[c]["ECR_kWh100km"].to_numpy(float)[:NY] for c in CLS}
occ = rd(DATA/"carbon_accounting"/"params"/"body_material_intensity_by_segment.csv").set_index("segment")
OCC = {c: (float(occ.loc[c, "steel_share"]), float(occ.loc[c, "aluminium_share"]), float(occ.loc[c, "other_share"])) for c in CLS}
efdf = rd(DATA/"carbon_accounting"/"raw"/"forward"/"grid_emission_factor_by_year.csv"); EFSUM = {}
for r in REG:
    for e in EF_SCN:
        ef = efdf[(efdf.region == r) & (efdf.scenario == e)].set_index("year")["EF"].to_dict(); efv = lambda y: ef[min(int(y), 2060)]
        EFSUM[(r, e)] = np.array([sum(W[k]*efv(y+k) for k in range(len(W))) for y in YEARS])
eol = rd(DATA/"carbon_accounting"/"params"/"disposal_params_by_year.csv").set_index("retirement_year"); mxe = int(eol.index.max())
PNR = np.array([float(eol.loc[min(int(y)+LIFE, mxe), "p_nonrec"]) for y in YEARS])
DISP = np.array([float(eol.loc[min(int(y)+LIFE, mxe), "disposal_penalty_kgco2pkg"]) for y in YEARS])
B_MASS = float(rd(DATA/"service_redundancy"/"raw"/"forward_model_coefficients.csv").query("coef=='b_mass'")['value'].iloc[0])

need = rd(POL/"need_capacity.csv"); NEED = {(x['baseline'], x['segment']): float(x['need_capacity_kwh']) for _, x in need.iterrows()}
MGRID = [float(x) for x in str(rd(POL/"b_scan_config.csv").set_index("key")['value']['m_grid']).split(",")]
def r_vec(bl, c, m):
    r = min(CAP[c], NEED[(bl, c)]*(1+m))/CAP[c]
    return np.array([1.0 if int(y) <= 2025 else r for y in YEARS])

def perkm_veh_cut(c, reg, ef, srec, phi, rv):
    Imfg = LFPs[c]*IS[("LFP", ef, phi)] + (1-LFPs[c])*IS[("NMC", ef, phi)]
    st, al, ot = OCC[c]; Ibody = st*IM[("steel", ef, srec)] + al*IM[("aluminium", ef, srec)] + ot*IM[("other", ef, srec)]
    cap_B = CAP[c]*rv; mbat_B = MBAT[c]*rv
    ecr_B = ECRF[c] + B_MASS*(MBAT[c]*(rv-1))/100
    bat = cap_B*Imfg; bod = MBODY[c]*Ibody; use = ecr_B/100*KM_YR/ETA_CH*EFSUM[(reg, ef)]; scr = mbat_B*PNR*DISP
    pk = (bat+bod+use+scr)*1000/FU
    return pk, bat*1000/FU, bod*1000/FU, use*1000/FU, scr*1000/FU

rows = []
for bl in BASELINES:
    for m in MGRID:
        for c in CLS:
            rv = r_vec(bl, c, m)
            for reg in REG:
                for ef in EF_SCN:
                    for srec in SREC_T:
                        for phi in PHI_T:
                            pk, bt, bd, us, sc = perkm_veh_cut(c, reg, ef, srec, phi, rv)
                            for i, y in enumerate(YEARS):
                                rows.append((bl, round(m, 3), reg, ef, srec, phi, c, int(y), round(float(pk[i]), 4),
                                             round(float(bt[i]), 4), round(float(bd[i]), 4), round(float(us[i]), 4), round(float(sc[i]), 5)))
det = pd.DataFrame(rows, columns=["baseline", "m", "region", "ef_scenario", "s_rec_tier", "phi_tier", "segment", "year",
                                  "per_vehicle_perkm", "per_vehicle_battery", "per_vehicle_body", "per_vehicle_use", "per_vehicle_eol"])
det.to_parquet(OUT/"cut_per_vehicle_perkm_trace.parquet", index=False)
