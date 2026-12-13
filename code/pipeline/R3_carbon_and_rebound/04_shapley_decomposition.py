import itertools
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT/"output_2"/"R3"/"historical"; ENC = "utf-8-sig"
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]; CLS = ['A00', 'A0', 'A', 'B', 'C', 'D']
REG = ["Shanghai", "Beijing", "Guangzhou", "Shenzhen", "Nanjing", "Chengdu", "Chongqing"]
BASES = ["B1", "B2", "B3", "B4"]
PERMS = list(itertools.permutations(['A', 'B', 'C', 'D']))
cols = ['mc_iter', 'lambda', 'region', 'year', 'cohort', 'cls', 'N', 'total_gwh', 'config_gwh', 'behav_gwh',
        'frame_residual_t', 'equipment_mass_t', 'body_mass_t', 'mfg_bat_phys', 'mfg_bat_config', 'mfg_bat_behav',
        'mfg_body_base', 'mfg_body_frame', 'mfg_body_equip']


def shapley_region(sub, MCS, M, batkwh, batcarbon, bodymass, bodycarbon):
    cm = sub.groupby(['year', 'cls']).agg(
        N=('N', 'first'), bmt=(bodymass, 'mean'), bmc=(bodycarbon, 'mean'),
        cfgc=(batcarbon, 'mean'), ckm=(batkwh, 'mean')).reset_index().set_index(['year', 'cls'])
    pv = sub.pivot_table(index='mc_iter', columns=['year', 'cls'], values=batkwh, aggfunc='first').reindex(index=MCS)

    def attrs(y):
        s_, bk, Im, bg, Ib, Nn = {}, {}, {}, {}, {}, {}
        tot = sum(float(cm.loc[(y, k), 'N']) if (y, k) in cm.index else 0. for k in CLS)
        for k in CLS:
            if (y, k) not in cm.index or cm.loc[(y, k), 'N'] == 0 or tot == 0:
                s_[k] = 0.; bk[k] = None; Im[k] = np.nan; bg[k] = np.nan; Ib[k] = np.nan; Nn[k] = 0.
                continue
            r = cm.loc[(y, k)]; N = float(r['N'])
            bkm = r['ckm'] * 1e6 / N; bgm = r['bmt'] * 1000 / N
            s_[k] = N / tot; Nn[k] = N
            bk[k] = pv[(y, k)].values * 1e6 / N
            Im[k] = (r['cfgc'] / N / bkm) if bkm else 0.
            bg[k] = bgm; Ib[k] = (r['bmc'] / N / bgm) if bgm else 0.
        return dict(s=s_, bk=bk, Im=Im, bg=bg, Ib=Ib, N=Nn)

    a0 = attrs(2020); rows = []
    for y in YEARS:
        a1 = attrs(y)
        b = {f: dict(a0[f]) for f in a0}; c = {f: dict(a1[f]) for f in a1}
        for k in CLS:
            if b['N'][k] == 0:
                b['bk'][k] = c['bk'][k]; b['Im'][k] = c['Im'][k]; b['bg'][k] = c['bg'][k]
            if c['N'][k] == 0:
                c['bk'][k] = b['bk'][k]; c['Im'][k] = b['Im'][k]; c['bg'][k] = b['bg'][k]
            for dd in (b, c):
                if dd['bk'][k] is None: dd['bk'][k] = np.zeros(M)
                for f in ['Im', 'bg']:
                    if np.isnan(dd[f][k]): dd[f][k] = 0.
                if np.isnan(c['Ib'][k]): c['Ib'][k] = 0.

        def R(on):
            out = np.zeros(M)
            for k in CLS:
                s_ = (c if 'A' in on else b)['s'][k]
                bkv = (c if 'B' in on else b)['bk'][k]
                Im = (c if 'D' in on else b)['Im'][k]
                bg = (c if 'C' in on else b)['bg'][k]
                out = out + s_ * (bkv * Im + bg * c['Ib'][k])
            return out

        Rc = {}
        for n in range(5):
            for S in itertools.combinations('ABCD', n):
                Rc[frozenset(S)] = R(set(S))
        sh = {f: np.zeros(M) for f in 'ABCD'}
        for p in PERMS:
            on = set()
            for f in p:
                pre = Rc[frozenset(on)]; on.add(f); sh[f] += Rc[frozenset(on)] - pre
        sh = {f: v / len(PERMS) for f, v in sh.items()}
        net = sh['A'] + sh['B'] + sh['C'] + sh['D']
        rec = dict(year=y)
        for name, f in [('mix', 'A'), ('body', 'C'), ('battery', 'B'), ('lfp', 'D')]:
            rec[name] = sh[f].mean(); rec[name + '_lo'], rec[name + '_hi'] = np.percentile(sh[f], [2.5, 97.5])
        rec['net'] = net.mean(); rec['net_lo'], rec['net_hi'] = np.percentile(net, [2.5, 97.5])
        rows.append(rec)
    return rows


dec_l, decfull_l, mech_l, bh_l, gx_l = [], [], [], [], []
for b in BASES:
    t = pd.read_parquet(OUT/f"carbon_trace_{b}.parquet", columns=cols)
    df = t[t.region.isin(REG) & (np.abs(t['lambda'] - 0.5) < 1e-9) & (t.cohort == t.year.astype(str))].copy()
    del t
    df['bat_gwh'] = df['config_gwh'] + df['behav_gwh']
    df['mfg_bat'] = df['mfg_bat_config'] + df['mfg_bat_behav']
    df['bodymass_redun_t'] = df['frame_residual_t'] + df['equipment_mass_t']
    df['mfgbody_redun'] = df['mfg_body_frame'] + df['mfg_body_equip']
    df['mfg_bat_full'] = df['mfg_bat_phys'] + df['mfg_bat_behav'] + df['mfg_bat_config']
    df['mfgbody_full'] = df['mfg_body_base'] + df['mfg_body_frame'] + df['mfg_body_equip']
    MCS = np.sort(df['mc_iter'].unique()); M = len(MCS)
    for reg in REG:
        sreg = df[df.region == reg]
        for rec in shapley_region(sreg, MCS, M, 'bat_gwh', 'mfg_bat', 'bodymass_redun_t', 'mfgbody_redun'):
            dec_l.append(dict(baseline=b, region=reg, **rec))
        for rec in shapley_region(sreg, MCS, M, 'total_gwh', 'mfg_bat_full', 'body_mass_t', 'mfgbody_full'):
            decfull_l.append(dict(baseline=b, region=reg, **rec))
    g2 = df.groupby(['mc_iter', 'region', 'year', 'cls']).agg(bat=('bat_gwh', 'sum'), N=('N', 'sum')).reset_index()
    g2['bk'] = g2['bat'] * 1e6 / g2['N']
    mech = g2.groupby(['region', 'year', 'cls']).agg(redundant_battery_kwh=('bk', 'mean'),
        redundant_battery_kwh_lo=('bk', lambda v: np.percentile(v, 2.5)), redundant_battery_kwh_hi=('bk', lambda v: np.percentile(v, 97.5))).reset_index()
    d0 = df[df.mc_iter == MCS[0]].groupby(['region', 'year', 'cls']).agg(frt=('frame_residual_t', 'sum'), eqt=('equipment_mass_t', 'sum'), N=('N', 'sum')).reset_index()
    d0['redundant_body_kg'] = (d0['frt'] + d0['eqt']) * 1000 / d0['N']
    mech = mech.merge(d0[['region', 'year', 'cls', 'redundant_body_kg']], on=['region', 'year', 'cls'])
    mech.insert(0, 'baseline', b); mech_l.append(mech)
    g2m = g2.groupby(['mc_iter', 'year', 'cls'])['bk'].mean().reset_index()
    mm = g2m.groupby(['year', 'cls']).agg(redundant_battery_kwh=('bk', 'mean'),
        redundant_battery_kwh_lo=('bk', lambda v: np.percentile(v, 2.5)), redundant_battery_kwh_hi=('bk', lambda v: np.percentile(v, 97.5))).reset_index()
    bm = d0.groupby(['year', 'cls'])['redundant_body_kg'].mean().reset_index()
    mm = mm.merge(bm, on=['year', 'cls']); mm.insert(0, 'region', 'seven_city_mean'); mm.insert(0, 'baseline', b); mech_l.append(mm)
    bb = df.groupby(['mc_iter', 'region', 'year']).agg(bh=('mfg_bat_behav', 'sum'), N=('N', 'sum')).reset_index()
    bb['kg'] = bb['bh'] / bb['N']
    bv = bb.groupby(['region', 'year'])['kg'].agg(behav_kg='mean', behav_kg_lo=lambda v: np.percentile(v, 2.5), behav_kg_hi=lambda v: np.percentile(v, 97.5)).reset_index()
    bv.insert(0, 'baseline', b); bh_l.append(bv)
    bbm = bb.groupby(['mc_iter', 'year'])['kg'].mean().reset_index()
    bvm = bbm.groupby('year')['kg'].agg(behav_kg='mean', behav_kg_lo=lambda v: np.percentile(v, 2.5), behav_kg_hi=lambda v: np.percentile(v, 97.5)).reset_index()
    bvm.insert(0, 'region', 'seven_city_mean'); bvm.insert(0, 'baseline', b); bh_l.append(bvm)
    gx = df.groupby(['mc_iter', 'region', 'year']).agg(gb=('mfg_bat_phys', 'sum'), gy=('mfg_body_base', 'sum'), N=('N', 'sum')).reset_index()
    gx['kg'] = (gx['gb'] + gx['gy']) / gx['N']
    gv = gx.groupby(['region', 'year'])['kg'].agg(need_kg='mean', need_kg_lo=lambda v: np.percentile(v, 2.5), need_kg_hi=lambda v: np.percentile(v, 97.5)).reset_index()
    gv.insert(0, 'baseline', b); gx_l.append(gv)
    gxm = gx.groupby(['mc_iter', 'year'])['kg'].mean().reset_index()
    gvm = gxm.groupby('year')['kg'].agg(need_kg='mean', need_kg_lo=lambda v: np.percentile(v, 2.5), need_kg_hi=lambda v: np.percentile(v, 97.5)).reset_index()
    gvm.insert(0, 'region', 'seven_city_mean'); gvm.insert(0, 'baseline', b); gx_l.append(gvm)

dec = pd.DataFrame(dec_l); decfull = pd.DataFrame(decfull_l)
mech = pd.concat(mech_l); bh = pd.concat(bh_l); gx = pd.concat(gx_l)
VC = [x + s for x in ['mix', 'body', 'battery', 'lfp', 'net'] for s in ['', '_lo', '_hi']]
meanrows = decfull.groupby(['baseline', 'year'], as_index=False)[VC].mean()
meanrows.insert(1, 'region', 'seven_city_mean')
decfull = pd.concat([decfull, meanrows], ignore_index=True)

dec.to_csv(OUT/"four_factor_redundant_by_city_year.csv", index=False, encoding=ENC, float_format="%.6g")
decfull.to_csv(OUT/"four_factor_decomposition.csv", index=False, encoding=ENC, float_format="%.6g")
mech.to_csv(OUT/"sparkline_battery_kwh_body_kg_by_segment_year.csv", index=False, encoding=ENC, float_format="%.6g")

dev = pd.read_csv(OUT/"intermediate_newcar_embodied_devices_by_city_year.csv", encoding=ENC)
devm = dev[dev.region.isin(REG)].groupby(["baseline", "year", "device"], as_index=False)["per_veh_kg"].mean()
devm.insert(1, "region", "seven_city_mean")
dev = pd.concat([dev, devm], ignore_index=True)
devw = dev.pivot_table(index=["baseline", "region", "year"], columns="device", values="per_veh_kg", observed=True)
devw.columns = ["device_" + c for c in devw.columns]; devw = devw.reset_index()
comp = gx.merge(devw, on=["baseline", "region", "year"]).merge(
    bh[["baseline", "region", "year", "behav_kg", "behav_kg_lo", "behav_kg_hi"]], on=["baseline", "region", "year"])
devcols = [c for c in comp.columns if c.startswith("device_")]
comp["vehicle_embodied_kg"] = comp["need_kg"] + comp[devcols].sum(1) + comp["behav_kg"]
comp.to_csv(OUT/"per_vehicle_embodied_composition.csv", index=False, encoding=ENC, float_format="%.6g")
