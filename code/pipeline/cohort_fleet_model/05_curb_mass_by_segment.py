import numpy as np, pandas as pd
BASE = r"..\..\data\cohort_fleet_model"
LV = ["A00", "A0", "A", "B", "C", "D"]
COL = "basic/body-curb_mass_kg"

df = pd.read_csv(BASE + r"\raw\vehicle_library.csv", encoding="utf-8-sig")
df[COL] = pd.to_numeric(df[COL], errors="coerce")
df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce")
df = df[df["model_year"].notna()].copy()
df["form"] = np.where(df["segment"] == "A00", "reference A00",
                      np.where(df["basic-body_form"] == "sedan", "sedan", "tall"))

n_miss = int(df[COL].isna().sum())
df[COL] = df[COL].fillna(df.groupby(["segment", "form"])[COL].transform("median")) \
                 .fillna(df.groupby("segment")[COL].transform("median"))

fmed = df.groupby(["model_year", "segment", "form"])[COL].median().rename("m")
nmod = df.groupby(["model_year", "segment", "form"]).apply(
    lambda g: g[["brand", "model"]].drop_duplicates().shape[0], include_groups=False).rename("n")
fw = pd.concat([fmed, nmod], axis=1).reset_index()

cy = fw.groupby(["model_year", "segment"]).apply(
    lambda g: np.average(g["m"], weights=g["n"]), include_groups=False).rename("m").reset_index()
med = cy.pivot(index="model_year", columns="segment", values="m").reindex(columns=LV).loc[lambda x: sorted(x.index)]

vh = med.loc[2020].copy(); vh.name = "vhist"
out = pd.concat([pd.DataFrame([vh]), med])
out.index = ["vhist"] + [str(int(y)) for y in med.index]
out.index.name = "vintage"
out.round(1).to_csv(BASE + r"\parameter\curb_mass_by_segment_year.csv", encoding="utf-8-sig")
