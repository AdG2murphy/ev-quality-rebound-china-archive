import sys
from pathlib import Path
from math import gamma
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")

MOD = Path(__file__).resolve().parents[1]
RAW, PAR = MOD/"raw", MOD/"params"; PAR.mkdir(exist_ok=True)
ENC = "utf-8-sig"
rd = lambda p: pd.read_csv(RAW/p, encoding=ENC)

CITIES = ["Beijing","Shanghai","Guangzhou","Shenzhen","Nanjing","Chengdu","Chongqing"]
REGIONS = ["National"] + CITIES
SSP_MAP = {"SSP2": "mid", "SSP5": "fast", "SSP3": "slow"}

dag = rd("NationalDagumparams_2020-2025.csv")
r25 = dag[dag["year"] == 2025].iloc[0]
A, P = float(r25["dagum_a"]), float(r25["dagum_p"])
M   = gamma(P + 1/A) * gamma(1 - 1/A) / gamma(P)
MED = (2**(1/P) - 1) ** (-1/A)

pcdi = {"National": float(rd("national_mean_2020-2025.csv").query("year==2025")["pcdi_mean_cny"].iloc[0])}
city = rd("seven_city_per_capita_disposable_2020-2025.csv")
for c in CITIES:
    pcdi[c] = float(city[(city["year"] == 2025) & (city["city_cn"] == c)]["pcdi_cny"].iloc[0])
hh = rd("household_size_census20202020.csv").set_index("region_cn")["persons_per_household"].to_dict()
mean25 = {r: pcdi[r] * float(hh[r]) for r in REGIONS}

ssp = rd("SSP_GDP.csv")
ssp = ssp[ssp["unit"] == "USD_2017/yr"]
yrs5 = [c for c in ssp.columns if c.isdigit()]
GY = np.arange(2025, 2101)
growth = {}
for s in SSP_MAP:
    row = ssp[ssp["scenario"] == s].iloc[0]
    g5 = np.array([float(row[y]) for y in yrs5]); y5 = np.array([int(y) for y in yrs5])
    lg = np.interp(GY, y5, np.log(g5))
    g = np.exp(lg); growth[s] = dict(zip(GY, g / g[0]))

rows = []
SRC = ("level=all_residentsper_capita_disposablexhousehold_size(census2020);shape(a,p)=National2025 Dagumfrozen;"
       "future_only_borrowSSPper_capitaGDP(PPP,OECD ENV-Growth 2025,USD2017)growth_rate;SSPloglinear_interp_by_year;city_mean_ratio_frozen")
for s, dang in SSP_MAP.items():
    for r in REGIONS:
        for y in GY:
            mean_hh = mean25[r] * growth[s][int(y)]
            b = mean_hh / M
            rows.append(dict(year=int(y), region=r, scenario=s, growth_tier=dang,
                             dagum_a=round(A, 6), dagum_b=round(b, 2), dagum_p=round(P, 6),
                             mean_hh_cny=round(mean_hh, 1), median_hh_cny=round(b * MED, 1),
                             caliber="household_income.actual(2025constant_price)"))
out = pd.DataFrame(rows)
out.to_csv(PAR/"income_trajectory_ssp.csv", index=False, encoding=ENC)

print(f"[shape] National2025 Dagum a={A:.4f} p={P:.4f} -> mean/b={M:.4f} median/b={MED:.4f}")
print(f"[growth_factor 2025=1] 2060: " + ", ".join(f"{s}x{growth[s][2060]:.2f}" for s in SSP_MAP)
      + " | 2100: " + ", ".join(f"{s}x{growth[s][2100]:.2f}" for s in SSP_MAP))
print(f"[output] income_trajectory_ssp.csv ({len(out)}rows = {len(REGIONS)}regionx{len(SSP_MAP)}scenariox{len(GY)}year)")
print("each_region 2025 household_income_mean(10kcny,three_tiers_same):")
print("  " + " ".join(f"{r}={mean25[r]/1e4:.1f}" for r in REGIONS))
