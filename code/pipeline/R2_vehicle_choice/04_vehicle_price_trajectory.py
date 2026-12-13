import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")

MOD = Path(__file__).resolve().parents[1]; ROOT = MOD.parent
RAW = MOD/"raw"; PAR = MOD/"params"; MID = MOD/"intermediate"; ENC = "utf-8-sig"
CLS = ["A00","A0","A","B","C","D"]; FX = 7.1429
YEARS = np.arange(2025, 2101)

lib = pd.read_csv(ROOT/"cohort_fleet_model"/"raw"/"vehicle_library.csv", encoding=ENC)
lib["model_year"] = lib["model_year"].astype(str).str.extract(r"(\d{4})")[0]
wb = pd.to_numeric(lib["body-wheelbasemm"], errors="coerce"); pr = pd.to_numeric(lib["basic-msrp_10kcny"], errors="coerce")
lib["cls"] = pd.cut(wb, bins=[0,2450,2680,2780,2900,3100,99999], labels=CLS, right=True)
s25 = lib[(lib["model_year"]=="2025") & pr.notna()].copy(); s25["p"]=pr[s25.index]
MSRP = {c: float(s25[s25["cls"]==c]["p"].median()) for c in CLS}

cc = pd.read_csv(ROOT/"cohort_fleet_model"/"params"/"capacity_by_segment_year.csv", encoding=ENC)
lfp = pd.read_csv(ROOT/"cohort_fleet_model"/"params"/"lfp_share_by_segment_year.csv", encoding=ENC)
CAP  = {c: float(cc[cc["vintage"].astype(str)=="2025"][c].iloc[0]) for c in CLS}
SLFP = {c: float(lfp[lfp["vintage"].astype(str)=="2025"][c].iloc[0]) for c in CLS}

M = float(pd.read_csv(RAW/"TCO_scalar_params.csv", encoding=ENC).set_index("params")["value"]["margin_m"])
nbp = pd.read_csv(RAW/"purchase_price_non_battery_price_params.csv", encoding=ENC).set_index("params")["value"]
R_NB = float(nbp["non_battery_price_annual_decline_rate"]); FLOOR_NB = float(nbp["non_battery_price_floor_x2025"]); DISC = float(nbp["MSRP_transaction_discount"])

bt = pd.read_csv(MID/"battery_cost_trajectory.csv", encoding=ENC)
LFPc = bt[bt["chemistry"]=="LFP"].set_index("year")["cost_usd_per_kwh"].to_dict()
NCMc = bt[bt["chemistry"]=="NCM"].set_index("year")["cost_usd_per_kwh"].to_dict()

def batt_price(c, y):
    uc = SLFP[c]*LFPc[int(y)] + (1-SLFP[c])*NCMc[int(y)]
    return uc * FX * (1+M) * CAP[c] / 1e4
bp25 = {c: batt_price(c, 2025) for c in CLS}
nb25 = {c: MSRP[c]*DISC - bp25[c] for c in CLS}

K_LIST = [0.5, 0.75, 1.0]
rows = []
for k in K_LIST:
    for c in CLS:
        for y in YEARS:
            bp_full = batt_price(c, int(y))
            nb_full = nb25[c] * max(FLOOR_NB, (1-R_NB)**(y-2025))
            bp = bp25[c] - k * (bp25[c] - bp_full)
            nb = nb25[c] - k * (nb25[c] - nb_full)
            rows.append(dict(k=k, year=int(y), segment=c, purchase_price_10kcny=round(bp+nb,4),
                             battery_price_10kcny=round(bp,4), non_battery_price_10kcny=round(nb,4),
                             battery_price_share=round(bp/(bp+nb),3)))
out = pd.DataFrame(rows); out.to_csv(PAR/"vehicle_price_trajectory.csv", index=False, encoding=ENC)

print("=== 2025 purchase_price_split(10kcny)===")
print(f"{'segment':<5}{'MSRP':>7}{'battery_price':>8}{'non_battery':>8}{'battery%':>7}{'capacity':>7}{'LFP%':>6}")
for c in CLS:
    print(f"{c:<5}{MSRP[c]:>7.2f}{bp25[c]:>8.2f}{nb25[c]:>8.2f}{bp25[c]/MSRP[c]*100:>6.0f}%{CAP[c]:>7.1f}{SLFP[c]*100:>5.0f}%")
print(f"\nparams: m={M} FX={FX} non_battery_decline={R_NB}/yr floor={FLOOR_NB}x MSRPdiscount={DISC}")
print(f"battery_cost(USD/kWh): LFP {LFPc[2025]:.0f}->{LFPc[2050]:.0f} / NCM {NCMc[2025]:.0f}->{NCMc[2050]:.0f}")
print("\n=== purchase_price_trajectory(10kcny,k=1full_passthrough)===")
piv = out[out.k==1.0].pivot_table(index="segment", columns="year", values="purchase_price_10kcny")
print(f"{'segment':<5}{'2025':>8}{'2035':>8}{'2050':>8}{'2070':>8}{'2100':>8}{'->2100':>9}")
for c in CLS:
    v=piv.loc[c]; print(f"{c:<5}{v[2025]:>8.2f}{v[2035]:>8.2f}{v[2050]:>8.2f}{v[2070]:>8.2f}{v[2100]:>8.2f}{(v[2100]/v[2025]-1)*100:>8.1f}%")
print("\n=== Dlevel purchase_price passthroughkcompare(10kcny)===")
for k in K_LIST:
    v=out[(out.k==k)&(out.segment=='D')].set_index('year')['purchase_price_10kcny']
    print(f"  k={k}: 2025={v[2025]:.2f} 2040={v[2040]:.2f} 2060={v[2060]:.2f}")
print(f"\n[output] {PAR/'vehicle_price_trajectory.csv'} ({len(out)} rows = 3kx6segmentx{len(YEARS)}year)")
