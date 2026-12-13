import gc
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/"data_2"
COHORT = DATA/"cohort_fleet_model"; MOD = DATA/"service_redundancy"; CARB = DATA/"carbon_accounting"
R1DIR = ROOT/"output_2"/"R1"; OUT = ROOT/"output_2"/"R3"/"historical"; OUT.mkdir(parents=True, exist_ok=True)
ENC = "utf-8-sig"; SCEN = "S1"
ETA_CH = 0.90
BASES = ["B1", "B2", "B3", "B4"]
SRC = {b: R1DIR/f"redundancy_trace_{b}.parquet" for b in BASES}

I_BODY = pd.read_csv(CARB/"params"/"body_material_intensity_by_segment.csv", encoding=ENC).set_index("segment")["body_material_intensity_kgco2pkg"].to_dict()
bat = pd.read_csv(CARB/"params"/"battery_mfg_carbon_by_year.csv", encoding=ENC); bat["vintage"] = bat["vintage"].astype(str)
I_LFP = {r["vintage"]: float(r["I_LFP"]) for _, r in bat.iterrows()}
I_NMC = {r["vintage"]: float(r["I_NMC"]) for _, r in bat.iterrows()}
ef = pd.read_csv(CARB/"raw"/"forward"/"grid_emission_factor_by_year.csv", encoding=ENC); ef = ef[ef["scenario"] == SCEN]
EF = {(r["region"], int(r["year"])): float(r["EF"]) for _, r in ef.iterrows()}
ECR = pd.read_csv(COHORT/"params"/"ecr_by_segment.csv", encoding=ENC).set_index("segment")["ecr_kwh_100km"].to_dict()
KM = pd.read_csv(CARB/"params"/"mileage_by_year.csv", encoding=ENC).set_index("obs_year")["mileage_km_per_year"].to_dict()
eol = pd.read_csv(CARB/"params"/"disposal_params_by_year.csv", encoding=ENC).set_index("retirement_year")
P_NONREC = {int(y): float(eol.loc[y, "p_nonrec"]) for y in eol.index}
DISP = {int(y): float(eol.loc[y, "disposal_penalty_kgco2pkg"]) for y in eol.index}
coef = pd.read_csv(MOD/"raw"/"forward_model_coefficients.csv", encoding=ENC)
B_MASS = float(coef[coef["coef"] == "b_mass"]["value"].iloc[0])
sk = pd.read_csv(COHORT/"params"/"skeleton_full.csv", encoding=ENC)
sk["vintage"] = sk["vintage"].astype(str); sk["obs_year"] = sk["obs_year"].astype(int)
LFP = {(r["region"], int(r["obs_year"]), str(r["vintage"]), r["segment"]): float(r["lfp_share"]) for _, r in sk.iterrows()}

USE = ["mc_iter", "lambda", "region", "year", "cohort", "cls", "N", "N_ret", "total_gwh",
       "phys_gwh", "behav_gwh", "config_gwh", "phys_share", "behav_share", "config_share",
       "scrap_total_gwh", "density", "curb_mass_t", "frame_residual_t", "equipment_mass_t"]
OUT_COLS = ["mc_iter", "lambda", "region", "year", "cohort", "cls", "N", "N_ret", "total_gwh",
    "phys_gwh", "behav_gwh", "config_gwh", "scrap_total_gwh", "density", "frame_residual_t", "equipment_mass_t", "body_mass_t", "base_body_t",
    "lfp_share", "I_mfg", "I_body", "EF", "ECR", "mileage", "half", "p_nonrec", "disposal_penalty",
    "mfg_bat_phys", "mfg_bat_behav", "mfg_bat_config", "mfg_body_base", "mfg_body_frame", "mfg_body_equip",
    "use_total", "use_base", "use_bat_behav", "use_bat_config", "use_body_frame", "use_body_equip",
    "eol_bat_phys", "eol_bat_behav", "eol_bat_config"]


def carbon_block(ch):
    ch = ch[ch["year"].astype(int) >= 2020].copy()
    if len(ch) == 0:
        return None
    yr = ch["year"].to_numpy(int); coh = ch["cohort"].to_numpy(str); cls = ch["cls"].to_numpy(str); reg = ch["region"].to_numpy(str)
    rho = ch["density"].to_numpy(float); N = ch["N"].to_numpy(float)
    total = ch["total_gwh"].to_numpy(float)
    g_phys = ch["phys_gwh"].to_numpy(float); g_beh = ch["behav_gwh"].to_numpy(float); g_cfg = ch["config_gwh"].to_numpy(float)
    s_phys = ch["phys_share"].to_numpy(float); s_beh = ch["behav_share"].to_numpy(float); s_cfg = ch["config_share"].to_numpy(float)
    scrap = ch["scrap_total_gwh"].to_numpy(float)
    curb = ch["curb_mass_t"].to_numpy(float); frame = ch["frame_residual_t"].to_numpy(float); equip = ch["equipment_mass_t"].to_numpy(float)
    metal = frame + equip
    lfp = np.array([LFP.get((r, y, c, cl), np.nan) for r, y, c, cl in zip(reg, yr, coh, cls)])
    I_mfg = lfp * np.array([I_LFP[c] for c in coh]) + (1 - lfp) * np.array([I_NMC[c] for c in coh])
    I_bd = np.array([I_BODY[cl] for cl in cls])
    ef_v = np.array([EF[(r, y)] for r, y in zip(reg, yr)]); ecr_v = np.array([ECR[cl] for cl in cls])
    km_v = np.array([KM[y] for y in yr]); pnr = np.array([P_NONREC[y] for y in yr]); disp = np.array([DISP[y] for y in yr])
    is_birth = (coh == yr.astype(str)); half = np.where(is_birth, 0.5, 1.0)
    batt_t = total * 1e6 / rho; body_t = curb - batt_t; base_t = body_t - metal
    mfg_bat_phys = np.where(is_birth, g_phys * 1e6 * I_mfg, 0.0); mfg_bat_beh = np.where(is_birth, g_beh * 1e6 * I_mfg, 0.0); mfg_bat_cfg = np.where(is_birth, g_cfg * 1e6 * I_mfg, 0.0)
    mfg_body_base = np.where(is_birth, base_t * 1000 * I_bd, 0.0); mfg_body_frame = np.where(is_birth, frame * 1000 * I_bd, 0.0); mfg_body_equip = np.where(is_birth, equip * 1000 * I_bd, 0.0)
    use_total = N * km_v / 100 * ecr_v / ETA_CH * ef_v * half
    dw = lambda m_kg: m_kg / 100 * B_MASS * km_v / 100 / ETA_CH * ef_v * half
    use_bat_beh = dw(g_beh * 1e9 / rho); use_bat_cfg = dw(g_cfg * 1e9 / rho)
    use_body_frame = dw(frame * 1000); use_body_equip = dw(equip * 1000)
    use_base = use_total - use_bat_beh - use_bat_cfg - use_body_frame - use_body_equip
    eol_f = lambda sh: scrap * sh * 1e9 / rho * pnr * disp
    eol_phys = eol_f(s_phys); eol_beh = eol_f(s_beh); eol_cfg = eol_f(s_cfg)
    return pd.DataFrame({"mc_iter": ch["mc_iter"].to_numpy(), "lambda": ch["lambda"].to_numpy(), "region": reg, "year": yr,
        "cohort": coh, "cls": cls, "N": N.astype(int), "N_ret": ch["N_ret"].to_numpy(int), "total_gwh": total,
        "phys_gwh": g_phys, "behav_gwh": g_beh, "config_gwh": g_cfg, "scrap_total_gwh": scrap, "density": rho,
        "frame_residual_t": frame, "equipment_mass_t": equip, "body_mass_t": body_t, "base_body_t": base_t, "lfp_share": lfp, "I_mfg": I_mfg, "I_body": I_bd,
        "EF": ef_v, "ECR": ecr_v, "mileage": km_v, "half": half, "p_nonrec": pnr, "disposal_penalty": disp,
        "mfg_bat_phys": mfg_bat_phys, "mfg_bat_behav": mfg_bat_beh, "mfg_bat_config": mfg_bat_cfg,
        "mfg_body_base": mfg_body_base, "mfg_body_frame": mfg_body_frame, "mfg_body_equip": mfg_body_equip,
        "use_total": use_total, "use_base": use_base, "use_bat_behav": use_bat_beh, "use_bat_config": use_bat_cfg,
        "use_body_frame": use_body_frame, "use_body_equip": use_body_equip,
        "eol_bat_phys": eol_phys, "eol_bat_behav": eol_beh, "eol_bat_config": eol_cfg})[OUT_COLS]


for b in BASES:
    ch = pd.read_parquet(SRC[b], columns=USE)
    out = carbon_block(ch)
    del ch; gc.collect()
    out.to_parquet(OUT/f"carbon_trace_{b}.parquet", index=False)
    del out; gc.collect()
