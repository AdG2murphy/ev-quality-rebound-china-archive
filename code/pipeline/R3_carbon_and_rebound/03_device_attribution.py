from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT/"output_2"/"R3"/"historical"; MOD = ROOT/"data_2"/"service_redundancy"; ENC = "utf-8-sig"
DEVICES = ["seats", "space", "awd", "fridge", "adas", "wheels", "screens", "audio", "sunroof", "air_suspension", "misc"]
BASES = ["B1", "B2", "B3", "B4"]
BASE2REF = {"B1": "A00", "B2": "A00", "B3": "A0", "B4": "A"}
V = ["battery_part", "self_weight_part", "frame_part", "total"]

dc_all = pd.read_csv(MOD/"params"/"config_redundancy_device_split.csv", encoding=ENC); dc_all["vintage"] = dc_all["vintage"].astype(str)
bd_all = pd.read_csv(MOD/"params"/"body_redundancy_by_segment.csv", encoding=ENC); bd_all["vintage"] = bd_all["vintage"].astype(str)


def dev_block(b):
    ref = BASE2REF[b]
    dc = dc_all[dc_all["baseline"] == ref]; bd = bd_all[bd_all["baseline"] == ref]
    CFG = {(r["segment"], r["vintage"]): {d: float(r.get("share_" + d, 0.0) or 0.0) for d in DEVICES} for _, r in dc.iterrows()}
    SELF = {(r["segment"], r["vintage"]): {d: float(r.get("devmass_share_" + d, 0.0) or 0.0) for d in DEVICES} for _, r in bd.iterrows()}
    FRAME = {(r["segment"], r["vintage"]): {d: float(r.get("frame_share_" + d, 0.0) or 0.0) for d in DEVICES} for _, r in bd.iterrows()}
    cols = ["mc_iter", "lambda", "region", "year", "cohort", "cls", "N", "mfg_bat_config", "use_bat_config",
            "mfg_body_frame", "use_body_frame", "mfg_body_equip", "use_body_equip"]
    t = pd.read_parquet(OUT/f"carbon_trace_{b}.parquet", columns=cols)
    df = t[(t["mc_iter"] == 0) & (np.abs(t["lambda"]) < 1e-9)].copy()
    del t
    df["config_battery_carbon"] = df["mfg_bat_config"] + df["use_bat_config"]
    df["frame_carbon"] = df["mfg_body_frame"] + df["use_body_frame"]
    df["equip_carbon"] = df["mfg_body_equip"] + df["use_body_equip"]
    longs = []
    for d in DEVICES:
        cfg_s = np.array([CFG.get((c, v), {}).get(d, 0.0) for c, v in zip(df["cls"], df["cohort"])])
        slf_s = np.array([SELF.get((c, v), {}).get(d, 0.0) for c, v in zip(df["cls"], df["cohort"])])
        frm_s = np.array([FRAME.get((c, v), {}).get(d, 0.0) for c, v in zip(df["cls"], df["cohort"])])
        p = pd.DataFrame({"region": df["region"].to_numpy(), "year": df["year"].to_numpy(), "cohort": df["cohort"].to_numpy(),
            "cls": df["cls"].to_numpy(), "device": d,
            "battery_part": df["config_battery_carbon"].to_numpy() * cfg_s, "self_weight_part": df["equip_carbon"].to_numpy() * slf_s, "frame_part": df["frame_carbon"].to_numpy() * frm_s})
        p["total"] = p["battery_part"] + p["self_weight_part"] + p["frame_part"]; longs.append(p)
    long = pd.concat(longs, ignore_index=True)
    out_cls = long.groupby(["cls", "year", "device"], observed=True)[V].sum().reset_index()
    out_cls[V] = out_cls[V] / 1e7
    Nreg = df.groupby(["region", "year"])["N"].sum().rename("N_fleet").reset_index()
    car = long.groupby(["region", "year", "device"], observed=True)[V].sum().reset_index().merge(Nreg, on=["region", "year"])
    for col in V: car[col + "_per_veh_kg"] = car[col] / car["N_fleet"]
    carout = car[["region", "year", "device", "N_fleet"] + [c + "_per_veh_kg" for c in V]]
    emb = df[df.cohort == df.year.astype(str)].copy()
    elongs = []
    for d in DEVICES:
        cfg_s = np.array([CFG.get((c, v), {}).get(d, 0.0) for c, v in zip(emb["cls"], emb["cohort"])])
        slf_s = np.array([SELF.get((c, v), {}).get(d, 0.0) for c, v in zip(emb["cls"], emb["cohort"])])
        frm_s = np.array([FRAME.get((c, v), {}).get(d, 0.0) for c, v in zip(emb["cls"], emb["cohort"])])
        elongs.append(pd.DataFrame({"region": emb["region"].to_numpy(), "year": emb["year"].to_numpy(), "device": d,
            "total": emb["mfg_bat_config"].to_numpy() * cfg_s + emb["mfg_body_equip"].to_numpy() * slf_s + emb["mfg_body_frame"].to_numpy() * frm_s}))
    elong = pd.concat(elongs, ignore_index=True)
    Nnew = emb.groupby(["region", "year"])["N"].sum().rename("Nnew").reset_index()
    eb = elong.groupby(["region", "year", "device"], observed=True)["total"].sum().reset_index().merge(Nnew, on=["region", "year"])
    eb["per_veh_kg"] = eb["total"] / eb["Nnew"]
    for d in (out_cls, carout, eb): d.insert(0, "baseline", b)
    return out_cls, carout, eb


cls_l, car_l, emb_l = [], [], []
for b in BASES:
    a, c, e = dev_block(b)
    cls_l.append(a); car_l.append(c); emb_l.append(e)
cls = pd.concat(cls_l); car = pd.concat(car_l); emb = pd.concat(emb_l)
cls.to_csv(OUT/"device_split_by_segment_year.csv", index=False, encoding=ENC, float_format="%.6g")
car.to_csv(OUT/"device_split_per_veh_by_city_year.csv", index=False, encoding=ENC, float_format="%.6g")
emb.to_csv(OUT/"intermediate_newcar_embodied_devices_by_city_year.csv", index=False, encoding=ENC, float_format="%.12g")
