import numpy as np, pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config_coefficients import COEF, A00_CD, A00_W, A00_H, seat_tier
MOD = Path(r"..\..\data\redundancy_params")
COHORT = Path(r"..\..\data\cohort_fleet_model")
LEVELS = ["A00","A0","A","B","C","D"]; FORMS = ["sedan","tall"]
BASES = ["A00","A0","A"]; CLS_IDX = {c:i for i,c in enumerate(LEVELS)}
GROUPS = ["seat","space","awd","fridge","driving_automation","wheel","rear_tv/screen","speaker","sunroof","air_suspension/suspension","misc"]
DISP={'seat':'seats','space':'space','awd':'awd','fridge':'fridge','driving_automation':'adas','wheel':'wheels','rear_tv/screen':'screens','speaker':'audio','sunroof':'sunroof','air_suspension/suspension':'air_suspension','misc':'misc'}
C = COEF

lst = pd.read_csv(MOD/"processed"/"configuration_inventory.csv", encoding="utf-8-sig")
lst["vintage"] = lst["model_year"].astype(str)
dc = pd.read_csv(MOD/"processed"/"config_delta_c_ladder.csv", encoding="utf-8-sig")
dc["vintage"] = dc["vintage"].astype(str)
DC = {(r["baseline"],r["segment"],r["vintage"]): r["full_price_delta_c_kwh"] for _,r in dc.iterrows()}
def long(name,val):
    d = pd.read_csv(COHORT/"params"/f"{name}.csv", encoding="utf-8-sig"); d["vintage"]=d["vintage"].astype(str)
    return {(r["vintage"],c): r[c] for _,r in d.iterrows() for c in LEVELS if c in d.columns and pd.notna(r[c])}
CC = long("capacity_by_segment_year","C_cls"); DE = long("pack_density_by_segment_year","pack_density")

def g(r,k):
    v = r.get(k, 0.0); return 0.0 if pd.isna(v) else float(v)

def cell_forward(r, a00, v, cls, base, bCD, bW, bH):

    tier = seat_tier(g(r,"seat_function_count"))
    seat_body = g(r,"n_seats_version_mean")*tier - g(a00,"n_seats_version_mean")*C["w_seat16"]
    n_tt = g(r,"driver_legrest_version_share")+g(r,"passenger_legrest_version_share")+2*max(0.,g(r,"row2_legrest_version_share")-g(r,"zero_gravity_version_share"))
    seat_w = seat_body + n_tt*C["w_legrest_module"] + C["w_zero_gravity_seat"]*C["n_zero_gravity"]*g(r,"zero_gravity_version_share")
    tv = g(r,"rear_tv_version_share"); yl = max(0., g(r,"rear_screen_count_version_mean")-tv)
    scr_w = tv*C["w_rear_tv"] + yl*C["w_entertainment_screen"] + g(r,"passenger_screen_version_share")*C["w_passenger_screen"] \
            + max(0.,g(r,"central_screen_size_version_mean")-g(a00,"central_screen_size_version_mean"))*C["w_central_screen_inch"]
    awd = g(r,"awd_version_share")*C["w_awd"]
    susp = g(r,"air_suspension_version_share")*C["w_air_suspension"] + g(r,"active_suspension_version_share")*C["w_active_suspension"]
    fridge = g(r,"fridge_version_share")*C["w_fridge"]
    spk = max(0.,g(r,"n_speaker_version_mean")-g(a00,"n_speaker_version_mean"))*C["w_speaker"]
    wheel = max(0.,g(r,"front_wheel_inch_version_mean")-g(a00,"front_wheel_inch_version_mean"))*C["w_wheel_inch_corner"]*4
    roof = g(r,"panoramic_roof_version_share")*C["w_panoramic"] + max(0.,g(r,"sunroof_version_share")-g(r,"panoramic_roof_version_share"))*C["w_sunroof"]
    adas = g(r,"n_lidar_version_mean")*C["w_lidar"]+g(r,"n_camera_version_mean")*C["w_camera"]+g(r,"has_lidar_version_share")*C["w_controller"]
    small = g(r,"air_purifier_version_share")*C["w_air_purifier"]+g(r,"folding_table_version_share")*C["w_folding_table"]*2+C["w_misc"]
    selfw = {"seat":seat_w,"rear_tv/screen":scr_w,"awd":awd,"air_suspension/suspension":susp,"fridge":fridge,
             "speaker":spk,"wheel":wheel,"sunroof":roof,"driving_automation":adas,"misc":small,"space":0.0}
    S = sum(selfw.values())

    dbatt = CC[(v,cls)]*1000/DE[(v,cls)] - CC[(v,base)]*1000/DE[(v,base)]
    dm = g(r,"curb_masskg")-g(a00,"curb_masskg")
    frame = max(0., dm - dbatt - S)

    pL=max(g(r,"lengthmm")-g(a00,"lengthmm"),0)*C["bL"]; pW=max(g(r,"widthmm")-g(a00,"widthmm"),0)*C["bW"]; pH=max(g(r,"heightmm")-g(a00,"heightmm"),0)*C["bH"]
    t=pL+pW+pH; fL,fW,fH=(frame*pL/t,frame*pW/t,frame*pH/t) if t>0 else (0.,0.,0.)

    pfridge_length=C["prior_length_fridge"]*g(r,"fridge"); pfridge_width=C["prior_width_fridge"]*g(r,"fridge"); ptv_height=C["prior_height_rear_tv"]*g(r,"rear_tv")
    fr={"seat":fL*C["prior_length_seat"]+fW*C["prior_width_seat"]+fH*C["prior_height_posture"],
        "fridge":fL*pfridge_length+fW*pfridge_width,"rear_tv/screen":fH*ptv_height,
        "space":fL*(1-C["prior_length_seat"]-pfridge_length)+fW*(1-C["prior_width_seat"]-pfridge_width)+fH*(1-C["prior_height_posture"]-ptv_height)}

    R=g(r,"rangekm")/100; bm=C["b_mass"]*R/100; hrs=g(r,"rangekm")/C["mean_speed"]
    fw={k:fr.get(k,0.0) for k in GROUPS}
    mass={k:(selfw[k]+fw[k])*bm for k in GROUPS}

    W1,H1,Cd1=g(r,"widthmm")/1000,g(r,"heightmm")/1000,g(r,"Cd_used")
    Wm,Hm,Cdm=(W1+bW)/2,(H1+bH)/2,(Cd1+bCD)/2; Am=(W1*H1+bW*bH)/2
    k_aero=C["b_CdA"]*R
    eW=Cdm*(W1-bW)*Hm*k_aero; eH=Cdm*Wm*(H1-bH)*k_aero; eCd=Am*(Cd1-bCD)*k_aero
    aero={k:0.0 for k in GROUPS}; neg=0.0
    if eW>0: aero["seat"]+=eW*C["prior_width_seat"]; aero["fridge"]+=eW*pfridge_width; aero["space"]+=eW*(1-C["prior_width_seat"]-pfridge_width)
    else: neg+=eW
    if eH>0: aero["seat"]+=eH*C["prior_height_posture"]; aero["rear_tv/screen"]+=eH*ptv_height; aero["space"]+=eH*(1-C["prior_height_posture"]-ptv_height)
    else: neg+=eH
    neg+=eCd

    eff={k:0.0 for k in GROUPS}; eff["awd"]=C["b_awd_efficiency"]*R*g(r,"awd_version_share")
    el={k:0.0 for k in GROUPS}
    el["driving_automation"]=(C["P_lidar"]*g(r,"n_lidar_version_mean")+C["P_camera"]*g(r,"n_camera_version_mean")+C["P_controller"]*g(r,"has_lidar_version_share"))/1000*hrs
    el["fridge"]=g(r,"fridge_version_share")*C["P_fridge"]/1000*hrs
    el["rear_tv/screen"]=(g(r,"passenger_screen_version_share")*C["P_screen"]+yl*C["P_screen"]+tv*C["P_rear_tv"])/1000*C["screen_hours"]
    el["misc"]=g(r,"air_purifier_version_share")*C["P_air_purifier"]/1000*hrs
    sp=g(r,"n_speaker_version_mean"); el["speaker"]=C["P_audio"]/1000*C["screen_hours"]*(max(0.,g(r,"n_speaker_version_mean")-g(a00,"n_speaker_version_mean"))/sp if sp>0 else 0.)
    kwh={k:mass[k]+aero[k]+el[k]+eff[k] for k in GROUPS}
    return dict(selfw=selfw, S=S, dbatt=dbatt, dm=dm, frame=frame, fr=fr, curb_mass=g(r,"curb_masskg"),
                kwh=kwh, gross=sum(kwh.values()), neg=neg, n=g(r,"nmodel"))

a00rows = {row["vintage"]: row for _,row in lst[lst["segment"]=="A00"].iterrows()}
def pooled_base(base, v):
    if base=="A00": return a00rows.get(v)
    sub = lst[(lst["segment"]==base)&(lst["vintage"]==v)]
    if len(sub)==0: return None
    w = sub["nmodel"].fillna(0).values.astype(float)
    if w.sum()<=0: w = np.ones(len(sub))
    numc = sub.select_dtypes("number").columns
    return pd.Series({c: float(np.average(sub[c].fillna(0).values, weights=w)) for c in numc})
def base_aero(base, brow):
    if base=="A00": return A00_CD, A00_W, A00_H
    return float(brow["Cd_used"]), float(brow["widthmm"])/1000, float(brow["heightmm"])/1000

res = {}
for base in BASES:
    for _,r in lst[lst["segment"]!="A00"].iterrows():
        v,cls,form = r["vintage"], r["segment"], r["form"]
        if CLS_IDX[cls] <= CLS_IDX[base]: continue
        if (v,cls) not in CC or (v,base) not in CC: continue
        brow = pooled_base(base, v)
        if brow is None: continue
        if pd.isna(r["curb_masskg"]): continue
        bCD,bW,bH = base_aero(base, brow)
        res[(base,cls,v,form)] = cell_forward(r, brow, v, cls, base, bCD, bW, bH)

rows1, rows2 = [], []
keys = sorted({(base,cls,v) for (base,cls,v,f) in res}, key=lambda k:(BASES.index(k[0]),CLS_IDX[k[1]],k[2]))
for base,cls,v in keys:
    fs = [(f, res[(base,cls,v,f)]) for f in FORMS if (base,cls,v,f) in res]
    wsum = sum(d["n"] for _,d in fs)
    if wsum<=0: continue
    def wavg(fn): return sum(fn(d)*d["n"] for _,d in fs)/wsum
    selfw = {k: wavg(lambda d:d["selfw"][k]) for k in GROUPS}
    S = sum(selfw.values()); frame = wavg(lambda d:d["frame"]); dbatt = fs[0][1]["dbatt"]
    row2 = dict(baseline=base, segment=cls, vintage=v, curb_mass_kg=round(wavg(lambda d:d["curb_mass"]),1),
                delta_curb_mass_kg=round(wavg(lambda d:d["dm"]),1), delta_battery_mass_kg=round(dbatt,1),
                device_mass_kg=round(S,1), frame_residual_kg=round(frame,1))
    for k in GROUPS:
        if k!="space": row2["devmass_share_"+DISP[k]] = round(selfw[k]/S,4) if S>0 else 0.0
    FRAME_KEYS = ["seat","fridge","rear_tv/screen","space"]
    frame_dev = {k: wavg(lambda d: d["fr"].get(k,0.0)) for k in FRAME_KEYS}
    for k in FRAME_KEYS:
        row2["frame_share_"+DISP[k]] = round(frame_dev[k]/frame,4) if frame>0 else 0.0
    rows2.append(row2)
    kwh = {k: wavg(lambda d:d["kwh"][k]) for k in GROUPS}; gross = sum(kwh.values())
    net = gross + wavg(lambda d:d["neg"])
    dC = DC.get((base,cls,v), np.nan)
    row1 = dict(baseline=base, segment=cls, vintage=v, delta_C_kwh=round(dC,2), forward_net_kwh=round(net,2),
                closure_rate=round(dC/net*100) if net else np.nan, n_sample=int(wsum))
    for k in GROUPS:
        row1["share_"+DISP[k]] = round(kwh[k]/gross,4) if gross>0 else 0.0
    rows1.append(row1)

lv=pd.CategoricalDtype(LEVELS,ordered=True); bv=pd.CategoricalDtype(BASES,ordered=True)
o1=pd.DataFrame(rows1); o1["segment"]=o1["segment"].astype(lv); o1["baseline"]=o1["baseline"].astype(bv); o1=o1.sort_values(["baseline","segment","vintage"]).reset_index(drop=True)
o2=pd.DataFrame(rows2); o2["segment"]=o2["segment"].astype(lv); o2["baseline"]=o2["baseline"].astype(bv); o2=o2.sort_values(["baseline","segment","vintage"]).reset_index(drop=True)
o1.to_csv(MOD/"params"/"config_redundancy_device_split.csv", index=False, encoding="utf-8-sig")
o2.to_csv(MOD/"params"/"body_redundancy_by_segment.csv", index=False, encoding="utf-8-sig")
