import sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
ENC = "utf-8-sig"
LEVELS = ["A00", "A0", "A", "B", "C", "D"]
ECR_COL = "battery-ecr_per_100km_kwh"

lib = pd.read_csv(ROOT/"raw"/"vehicle_library.csv", encoding=ENC)
sub = lib[["segment", ECR_COL]].dropna(subset=[ECR_COL])

g = sub.groupby("segment")[ECR_COL].agg(ecr_kwh_100km="mean", n_models="count")
out = g.reindex(LEVELS).reset_index()
out["ecr_kwh_100km"] = out["ecr_kwh_100km"].round(2)
out["n_models"] = out["n_models"].astype(int)
out["convention"] = "full-version vehicle library battery-ecr_per_100km_kwh(CLTC) segment non-null mean"

dst = ROOT/"parameter"/"ecr_by_segment.csv"
out.to_csv(dst, index=False, encoding=ENC)
print(f"-> {dst}")
print(out.to_string(index=False))
print(f"\nmissing_rate {lib[ECR_COL].isna().mean()*100:.1f}%;vs clean-version old table: A00 9.5/A0 11.0/A 12.5/B 13.4/C 15.2/D 17.5")
