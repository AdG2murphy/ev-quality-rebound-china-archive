import re, numpy as np, pandas as pd
from pathlib import Path
MOD = Path(r"..\..\data\redundancy_params")
COHORT = Path(r"..\..\data\cohort_fleet_model")
SRC = COHORT / "raw" / "vehicle_library.csv"
DST = MOD / "processed" / "configuration_inventory.csv"

SEAT_ADJ = ["seat-driver-fore_aft_adjust","seat-driver-backrest_adjust","seat-driver-height_adjust","seat-driver-legrest_adjust",
    "seat-passenger-fore_aft_adjust","seat-passenger-backrest_adjust","seat-passenger-height_adjust","seat-passenger-legrest_adjust",
    "seat-row2-fore_aft_adjust","seat-row2-backrest_adjust","seat-row2-height_adjust","seat-row2-legrest_adjust",
    "seat-row2-footrest_adjust","seat-row2-rotate_adjust","seat-row3-backrest_adjust"]
BIN_FIELDS = {"seat-driver-legrest_adjust":"driver_legrest","seat-passenger-legrest_adjust":"passenger_legrest","seat-row2-legrest_adjust":"row2_legrest",
    "seat-row2-footrest_adjust":"row2_footrest","seat-row2-rotate_adjust":"row2_rotate","seat-row3-backrest_adjust":"row3_backrest_adjust",
    "seat-zero_gravity_seat":"zero_gravity","seat-rear_folding_table":"folding_table","seat-front_center_armrest":"front_armrest",
    "seat-rear_center_armrest":"rear_armrest","seat-rear_cupholder":"rear_cupholder","connectivity-central_screen":"central_screen",
    "connectivity-rear_screen":"rear_screen","connectivity-passenger_screen":"passenger_screen","ac-heat_pump_ac":"heat_pump",
    "ac-air_purifier":"air_purifier","ac-fridge":"fridge","chassis-air_suspension":"air_suspension","chassis-active_suspension":"active_suspension"}
NUM_MAX = {"body-n_seats":"n_seats","connectivity-rear_screen_count":"rear_screen_count","connectivity-rear_screen_size":"rear_screen_size",
    "connectivity-passenger_screen_size":"passenger_screen_size","connectivity-central_screen_size":"central_screen_size","audio-n_speaker":"n_speaker",
    "wheel-front_wheel_inch":"front_wheel_inch","driving_hardware-n_lidar":"n_lidar","driving_hardware-n_camera":"n_camera",
    "motor-n_motors":"n_motors"}
CONT_MED = {"body-lengthmm":"lengthmm","body-widthmm":"widthmm","body-heightmm":"heightmm","body-wheelbasemm":"wheelbasemm",
    "battery-energykWh":"capacitykWh","body-dragCd":"Cd","basic/body-curb_masskg":"curb_masskg",
    "basic-CLTCrangekm":"CLTCrangekm"}
DELTA = ["n_seats","n_speaker","front_wheel_inch","central_screen_size","seat_function_count",
    "lengthmm","widthmm","heightmm","wheelbasemm","curb_masskg","capacitykWh","frontalWxH_m2","CdA"]

def smart_num(s):
    def one(v):
        if pd.isna(v): return np.nan
        try: return float(v)
        except (TypeError, ValueError):
            n = re.findall(r"\d+\.?\d*", str(v)); return max(map(float, n)) if n else np.nan
    return s.map(one)

df = pd.read_csv(SRC, encoding="utf-8-sig")
df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce").astype("Int64")
df = df[df["model_year"].notna()].copy()
df["form"] = np.where(df["segment"] == "A00", "baselineA00",
                      np.where(df["basic-body_form"] == "sedan", "sedan", "tall"))
for s in dict.fromkeys(list(BIN_FIELDS)+list(NUM_MAX)+list(CONT_MED)+SEAT_ADJ+["basic-NEDCrangekm"]):
    df["_"+s] = smart_num(df[s])
df["_awd"] = (df["chassis-drivetrain"].astype(str).str.contains("awd") | (df["_motor-n_motors"] >= 2)).astype(float)

_mc = "_basic/body-curb_masskg"
_n_miss = int(df[_mc].isna().sum())
df[_mc] = df[_mc].fillna(df.groupby(["segment","form"])[_mc].transform("median")).fillna(df.groupby("segment")[_mc].transform("median"))
df["_rangekm"] = df["_basic-CLTCrangekm"].fillna(df["_basic-NEDCrangekm"] * 1.033)
tw = df["sunroof-roof_type"].astype(str)
df["_sunroof"] = ((df["sunroof-roof_type"].notna()) & (tw != "none")).astype(float)
df["_panoramic_roof"] = tw.str.contains("panoramic").astype(float)

mkey = ["segment","model_year","form","brand","model"]
agg = {f"m_{n}": (f"_{s}", "max") for s, n in {**BIN_FIELDS, **NUM_MAX}.items()}
agg.update({"m_awd": ("_awd","max"), "m_sunroof": ("_sunroof","max"), "m_panoramic_roof": ("_panoramic_roof","max")})
mt = df.groupby(mkey, dropna=False).agg(**agg).reset_index()
for n in BIN_FIELDS.values():
    mt[f"m_{n}"] = (mt[f"m_{n}"] >= 1).where(mt[f"m_{n}"].notna()).astype(float)
adj = df.groupby(mkey, dropna=False)[[f"_{s}" for s in SEAT_ADJ]].max().reset_index()
mt["m_seat_function_count"] = sum((adj[f"_{s}"] >= 1).astype(float) for s in SEAT_ADJ)
mt["m_rear_tv"] = (mt["m_rear_screen_size"] >= 15).astype(float)

ckey = ["segment","model_year","form"]
dev = [f"m_{n}" for n in {**BIN_FIELDS, **NUM_MAX}.values()] + ["m_awd","m_sunroof","m_panoramic_roof","m_seat_function_count","m_rear_tv"]
cell = mt.groupby(ckey)[dev].mean().reset_index()
cell.columns = ckey + [c[2:] for c in dev]

med = df.groupby(ckey)[[f"_{s}" for s in CONT_MED]].median().reset_index()
med.columns = ckey + list(CONT_MED.values())
rng = df.groupby(ckey)["_rangekm"].median().rename("rangekm").reset_index()
for s, n in BIN_FIELDS.items():
    df[f"vocc_{n}"] = (df["_"+s] >= 1).where(df["_"+s].notna()).astype(float)
df["vocc_sunroof"] = df["_sunroof"]; df["vocc_panoramic_roof"] = df["_panoramic_roof"]
df["vocc_rear_tv"] = (df["_connectivity-rear_screen_size"] >= 15).astype(float)
df["vocc_has_lidar"] = (df["_driving_hardware-n_lidar"] >= 1).astype(float)
df["_function_countv"] = sum((df[f"_{s}"] >= 1).astype(float) for s in SEAT_ADJ)
vocc_cols = [c for c in df.columns if c.startswith("vocc_")]
vshare = df.groupby(ckey)[vocc_cols].mean().reset_index()
vshare.columns = ckey + [c[5:]+"_version_share" for c in vocc_cols]
VMEAN = {"body-n_seats":"n_seats","audio-n_speaker":"n_speaker","wheel-front_wheel_inch":"front_wheel_inch",
         "connectivity-rear_screen_count":"rear_screen_count","driving_hardware-n_lidar":"n_lidar","driving_hardware-n_camera":"n_camera",
         "connectivity-central_screen_size":"central_screen_size"}
vmean = df.groupby(ckey)[[f"_{s}" for s in VMEAN]+["_awd","_function_countv"]].mean().reset_index()
vmean.columns = ckey + [n+"_version_mean" for n in VMEAN.values()] + ["awd_version_share","seat_function_count_version_mean"]
nmod = mt.groupby(ckey).size().rename("nmodel").reset_index()
nver = df.groupby(ckey).size().rename("nversion").reset_index()

cell = (cell.merge(med,on=ckey).merge(rng,on=ckey)
        .merge(vshare,on=ckey).merge(vmean,on=ckey).merge(nmod,on=ckey).merge(nver,on=ckey))
cell["frontalWxH_m2"] = cell["widthmm"] * cell["heightmm"] / 1e6
cd_lf = df.groupby(["segment","form"])["_body-dragCd"].median(); cd_f = df.groupby("form")["_body-dragCd"].median()
def cdpick(r):
    if pd.notna(r["Cd"]): return r["Cd"]
    v = cd_lf.get((r["segment"],r["form"]), np.nan)
    return v if pd.notna(v) else cd_f.get(r["form"], np.nan)
cell["Cd_used"] = cell.apply(cdpick, axis=1)
cell["CdA"] = cell["Cd_used"] * cell["frontalWxH_m2"]

base = cell[cell["segment"]=="A00"].set_index("model_year")
a00 = df[df["segment"]=="A00"]
cda_a00 = a00["_body-dragCd"].median() * (a00["_body-widthmm"].median()*a00["_body-heightmm"].median()/1e6)
out = cell[cell["segment"]!="A00"].copy()
for c in DELTA:
    out["delta_CdA" if c=="CdA" else "delta_"+c] = (out["CdA"]-cda_a00) if c=="CdA" else (out[c]-out["model_year"].map(base[c]))
out = pd.concat([out, cell[cell["segment"]=="A00"]], ignore_index=True)
lv = pd.CategoricalDtype(["A00","A0","A","B","C","D"], ordered=True)
out["segment"] = out["segment"].astype(lv)
out = out.sort_values(["segment","model_year","form"]).reset_index(drop=True)
num = out.select_dtypes("number").columns; out[num] = out[num].round(3)

out["model_year"] = out["model_year"].astype(str)
vh = out[out["model_year"] == "2020"].copy(); vh["model_year"] = "vhist"
out = pd.concat([out, vh], ignore_index=True)
DST.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(DST, index=False, encoding="utf-8-sig")
