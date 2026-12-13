from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/"data_2"; SKP = DATA/"cohort_fleet_model"/"params"
OUT = ROOT/"output_2"/"R3"/"forward"/"trajectory_base"; OUT.mkdir(parents=True, exist_ok=True)
ENC = "utf-8-sig"
CLS = ["A00", "A0", "A", "B", "C", "D"]
YEARS = list(range(2025, 2101))
rd = lambda p: pd.read_csv(p, encoding=ENC)

cap = rd(SKP/"capacity_by_segment_year.csv").set_index("vintage").loc["2025"]
curb = rd(SKP/"curb_mass_by_segment_year.csv").set_index("vintage").loc["2025"]
lfp = rd(SKP/"lfp_share_by_segment_year.csv").set_index("vintage").loc["2025"]
ecr0 = rd(SKP/"ecr_by_segment.csv").set_index("segment")["ecr_kwh_100km"]
dens = rd(DATA/"economic_model"/"params"/"battery_density_trajectory_params.csv").set_index("chemistry")
coef = rd(DATA/"service_redundancy"/"raw"/"forward_model_coefficients.csv")
B_MASS = float(coef[coef["coef"] == "b_mass"]["value"].iloc[0])


def rho(sys, y):
    r0 = float(dens.loc[sys, "rho_2025_pack"]); rmax = float(dens.loc[sys, "rho_max"]); g = float(dens.loc[sys, "g_rate"])
    return rmax - (rmax - r0) * (1 - g) ** (y - 2025)


def m_batt(c, y):
    s = float(lfp[c])
    return float(cap[c]) * 1000 * (s / rho("LFP", y) + (1 - s) / rho("NMC", y))


CAP = {c: float(cap[c]) for c in CLS}; S = {c: float(lfp[c]) for c in CLS}
CURB25 = {c: float(curb[c]) for c in CLS}; MBAT25 = {c: m_batt(c, 2025) for c in CLS}
BODY = {c: CURB25[c] - MBAT25[c] for c in CLS}; ECR25 = {c: float(ecr0[c]) for c in CLS}

rows = []
for c in CLS:
    for y in YEARS:
        mb = m_batt(c, y); curb_y = BODY[c] + mb
        ecr_y = ECR25[c] + B_MASS * (curb_y - CURB25[c]) / 100
        rows.append((c, y, round(CAP[c], 4), round(S[c], 4), round(rho("LFP", y), 3), round(rho("NMC", y), 3),
                     round(mb, 2), round(BODY[c], 2), round(curb_y, 2), round(ecr_y, 4)))
c1 = pd.DataFrame(rows, columns=["segment", "year", "capacity_kwh", "lfp_share", "rho_LFP", "rho_NMC",
                                 "battery_mass_kg", "body_mass_kg", "curb_mass_kg", "ECR_kWh100km"])
c1.to_csv(OUT/"physical_by_segment_year.csv", index=False, encoding=ENC)
