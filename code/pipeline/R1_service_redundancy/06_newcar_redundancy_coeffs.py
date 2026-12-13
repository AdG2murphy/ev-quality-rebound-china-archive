import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
PARM = ROOT / "data_2" / "redundancy_params" / "params"
OUT = ROOT / "output_2" / "R1"
ENC = "utf-8-sig"
CLS = ["A00", "A0", "A", "B", "C", "D"]
BASELINES = ["B1", "B2", "B3", "B4"]
BASE_OF = {"B1": "A00", "B2": "A00", "B3": "A0", "B4": "A"}
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
LAM = 0.5

body = pd.read_csv(PARM / "body_redundancy_by_segment.csv", encoding=ENC)
body["vintage"] = body["vintage"].astype(str)
mass_rows = []
for B in BASELINES:
    sub = body[body["baseline"] == BASE_OF[B]]
    for _, r in sub.iterrows():
        if r["vintage"] not in {str(y) for y in YEARS}:
            continue
        fr, eq = float(r["frame_residual_kg"]), float(r["device_mass_kg"])
        mass_rows.append((B, r["segment"], r["vintage"], round(fr, 2), round(eq, 2), round(fr + eq, 2)))
mass = pd.DataFrame(mass_rows, columns=["baseline", "cls", "vintage", "frame_residual_kg", "equipment_mass_kg", "metal_redundancy_kg"])
mass.to_csv(OUT / "newcar_redundancy_mass_baseline_segment_year.csv", index=False, encoding=ENC)

dcp = pd.read_csv(PARM / "config_redundancy_device_split.csv", encoding=ENC)
dcp["vintage"] = dcp["vintage"].astype(str)
DC = {(r["baseline"], r["segment"], r["vintage"]): float(r["delta_C_kwh"]) for _, r in dcp.iterrows()}

bat_rows = []
cfg_check = []
for B in BASELINES:
    tr = pd.read_parquet(OUT / f"redundancy_trace_{B}.parquet")
    tr = tr[tr["lambda"] == LAM].copy()
    tr["year"] = tr["year"].astype(int)
    tr = tr[(tr["cohort"].astype(str) == tr["year"].astype(str)) & (tr["year"].isin(YEARS))]

    g = tr.groupby(["mc_iter", "region", "cls", "year"]).agg(
        behav=("behav_gwh", "sum"), config=("config_gwh", "sum"), N=("N", "sum")).reset_index()
    g["behav_kwh"] = g["behav"] / g["N"] * 1e6
    g["config_kwh"] = g["config"] / g["N"] * 1e6

    for (reg, cls, yr), gg in g.groupby(["region", "cls", "year"]):
        cfg = float(gg["config_kwh"].iloc[0])
        bm, blo, bhi = gg["behav_kwh"].mean(), gg["behav_kwh"].quantile(0.025), gg["behav_kwh"].quantile(0.975)
        bat_rows.append((B, reg, cls, str(yr), round(cfg, 4),
                         round(bm, 4), round(blo, 4), round(bhi, 4),
                         round(cfg + bm, 4), round(cfg + blo, 4), round(cfg + bhi, 4)))

        dc_ref = DC.get((BASE_OF[B], cls, str(yr)), 0.0)
        cfg_check.append(abs(cfg - dc_ref))
        assert gg["config_kwh"].std() < 1e-6, f"{B} {reg} {cls} {yr} config crossmcnon_constant"

bat = pd.DataFrame(bat_rows, columns=["baseline", "region", "cls", "vintage", "config_redundancy_kWh",
                                      "behav_redundancy_kWh_mean", "behav_redundancy_kWh_lo", "behav_redundancy_kWh_hi",
                                      "redundant_battery_kWh_mean", "redundant_battery_kWh_lo", "redundant_battery_kWh_hi"])
bat.to_csv(OUT / "newcar_redundancy_battery_baseline_city_segment_year.csv", index=False, encoding=ENC)
