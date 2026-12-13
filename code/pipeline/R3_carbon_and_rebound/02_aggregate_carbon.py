from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT/"output_2"/"R3"/"historical"; ENC = "utf-8-sig"
BASES = ["B1", "B2", "B3", "B4"]

CARBON = ["mfg_bat_phys", "mfg_bat_behav", "mfg_bat_config", "mfg_body_base", "mfg_body_frame", "mfg_body_equip",
    "use_total", "use_base", "use_bat_behav", "use_bat_config", "use_body_frame", "use_body_equip",
    "eol_bat_phys", "eol_bat_behav", "eol_bat_config"]


def blocks(p):
    p["need"] = p["mfg_bat_phys"] + p["mfg_body_base"] + p["use_base"] + p["eol_bat_phys"]
    p["redundant_body"] = p["mfg_body_frame"] + p["mfg_body_equip"] + p["use_body_frame"] + p["use_body_equip"]
    p["redundant_battery"] = p["mfg_bat_behav"] + p["mfg_bat_config"] + p["use_bat_behav"] + p["use_bat_config"] + p["eol_bat_behav"] + p["eol_bat_config"]
    p["redundant_total"] = p["redundant_body"] + p["redundant_battery"]; p["vehicle_total"] = p["need"] + p["redundant_total"]
    p["frame"] = p["mfg_body_frame"] + p["use_body_frame"]; p["equipment"] = p["mfg_body_equip"] + p["use_body_equip"]
    p["battery_mfg"] = p["mfg_bat_phys"] + p["mfg_bat_behav"] + p["mfg_bat_config"]
    p["body_mfg"] = p["mfg_body_base"] + p["mfg_body_frame"] + p["mfg_body_equip"]
    p["use"] = p["use_total"]; p["battery_eol"] = p["eol_bat_phys"] + p["eol_bat_behav"] + p["eol_bat_config"]
    p["need_mfg"] = p["mfg_bat_phys"] + p["mfg_body_base"]
    p["need_use"] = p["use_base"]
    p["need_eol"] = p["eol_bat_phys"]
    return p


BLK = ["vehicle_total", "need", "redundant_body", "redundant_battery", "redundant_total", "frame", "equipment", "battery_mfg", "body_mfg", "use", "battery_eol",
       "need_mfg", "need_use", "need_eol"]


def summarize(sub, keys):
    per = blocks(sub.groupby(["mc_iter", "lambda"] + keys, observed=True)[CARBON].sum().reset_index())
    Np = sub.groupby(["mc_iter", "lambda"] + keys, observed=True)["N"].sum().reset_index()
    per = per.merge(Np, on=["mc_iter", "lambda"] + keys)
    recs = []
    for gk, g in per.groupby(["lambda"] + keys, observed=True):
        gk = gk if isinstance(gk, tuple) else (gk,); d = dict(zip(["lambda"] + keys, gk))
        for c in BLK:
            v = g[c].to_numpy() / 1e7
            d[c + "_mean"] = v.mean(); d[c + "_lo"] = np.percentile(v, 2.5); d[c + "_hi"] = np.percentile(v, 97.5)
        d["N"] = g["N"].mean()
        d["redundant_carbon_per_veh_kg"] = g["redundant_total"].mean() / d["N"] if d["N"] > 0 else np.nan
        recs.append(d)
    return pd.DataFrame(recs)


city_all, cls_all = [], []
for b in BASES:
    df = pd.read_parquet(OUT/f"carbon_trace_{b}.parquet",
                         columns=["mc_iter", "lambda", "region", "year", "cls", "N"] + CARBON)
    oc = summarize(df, ["region", "year"]); oc.insert(0, "baseline", b)
    ok = summarize(df, ["cls", "year"]); ok.insert(0, "baseline", b)
    city_all.append(oc); cls_all.append(ok)
    del df

city = pd.concat(city_all).sort_values(["baseline", "lambda", "region", "year"])
cls = pd.concat(cls_all).sort_values(["baseline", "lambda", "cls", "year"])
city.to_csv(OUT/"fleet_annual_carbon_by_city_year.csv", index=False, encoding=ENC, float_format="%.6g")
cls.to_csv(OUT/"fleet_annual_carbon_by_segment_year.csv", index=False, encoding=ENC, float_format="%.6g")
