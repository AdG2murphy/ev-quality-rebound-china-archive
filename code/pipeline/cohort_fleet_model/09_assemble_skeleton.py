import pandas as pd
BASE = r"..\..\data\cohort_fleet_model"

sk = pd.read_csv(BASE + r"\parameter\skeleton.csv", encoding="utf-8-sig")
sk["vintage"] = sk["vintage"].astype(str)

def long(name, val):
    d = pd.read_csv(BASE + rf"\parameter\{name}.csv", encoding="utf-8-sig")
    d["vintage"] = d["vintage"].astype(str)
    return d.melt(id_vars="vintage", var_name="segment", value_name=val).dropna(subset=[val])

out = (sk
       .merge(long("capacity_by_segment_year", "C_cls_kWh"), on=["vintage", "segment"], how="left")
       .merge(long("lfp_share_by_segment_year", "lfp_share"), on=["vintage", "segment"], how="left")
       .merge(long("battery_density_by_segment_year", "battery_density_whkg"), on=["vintage", "segment"], how="left")
       .merge(long("curb_mass_by_segment_year", "curb_mass_kg"), on=["vintage", "segment"], how="left"))

out["nmc_share"] = 1 - out["lfp_share"]
out["in_service_energy_kwh"] = out["stock_vehicles"] * out["C_cls_kWh"]
out["retired_energy_kwh"] = out["retired_vehicles"] * out["C_cls_kWh"]
out = out[["region", "obs_year", "vintage", "segment", "stock_vehicles", "retired_vehicles", "C_cls_kWh",
           "in_service_energy_kwh", "retired_energy_kwh", "lfp_share", "nmc_share", "battery_density_whkg", "curb_mass_kg"]]
out.to_csv(BASE + r"\parameter\skeleton_full.csv", index=False, encoding="utf-8-sig")
