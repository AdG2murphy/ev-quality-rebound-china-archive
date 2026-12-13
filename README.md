# Data and code for "Electric vehicle quality rebound offsets technological emissions savings in China"

This repository contains the processed data and analysis code needed to reproduce the figures and main results of the paper.

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── code/
│   ├── figures/
│   │   ├── main/      # one script per main figure (Fig 1–5)
│   │   └── si/        # one script per Supplementary figure (Fig S1–S133)
│   └── pipeline/      # reference implementation of the analysis (see below)
└── data/
    └── processed/     # processed datasets that support every figure and table
```

Tested with Python 3.13; package versions are pinned in `requirements.txt`.

## Reproducing the figures

1. Create the environment: `pip install -r requirements.txt`
2. Each main figure is produced by a script in `code/figures/main/` that reads only files in `data/processed/`:
   - Figure 1 (service redundancy): `code/figures/main/fig1_service_redundancy.py`
   - Figure 2 (quality rebound in vehicle choice): `code/figures/main/fig2_quality_rebound.py`
   - Figure 3 (life-cycle carbon and decarbonization erosion): `code/figures/main/fig3_decarbonization_erosion.py`
   - Figure 4 (per-kilometre policy outcomes): `code/figures/main/fig4_policy_perkm.py`
   - Figure 5 (policy cumulative cost and benefit): `code/figures/main/fig5_policy_cumulative.py`
3. Supplementary figures are produced by the scripts in `code/figures/si/` (`figS01_*.py` … `figS26_*.py`; shared styling in `_style.py`), likewise reading only `data/processed/`.

## Analysis pipeline (`code/pipeline/`)

`code/pipeline/` is the **reference implementation** of the full analysis, organised by result block: `cohort_fleet_model/` (fleet stock-and-retirement model), `R1_service_redundancy/`, `R2_vehicle_choice/`, `R3_carbon_and_rebound/`, and `R4_policy/`. It documents, step by step, how the processed datasets in `data/processed/` are derived from the underlying inputs.

These scripts are provided for transparency and are **not expected to run end-to-end from this repository**: they read intermediate and raw inputs (vehicle driving/charging records, the full vehicle-specification database, survey microdata, and industry statistics) that are described in Supplementary Note 1 but, where proprietary or licensed, are **not redistributed here** (see "Data availability"). The figures are fully reproducible from the shipped `data/processed/` files using the scripts in `code/figures/`.

## Data dictionary

`data/processed/` holds the derived datasets that support the figures (77 files), grouped by figure (`fig1`–`fig5`), Supplementary (`si`), and the Supplementary robustness grid (`si_grid`).

### Shared conventions (apply throughout)

- **Vehicle segments** `A00, A0, A, B, C, D` — size classes from smallest (A00) to largest (D).
- **`region`** — one of the seven cities (`Shanghai, Beijing, Guangzhou, Shenzhen, Nanjing, Chengdu, Chongqing`), plus `National` and/or `seven_city_mean` where present.
- **`_mean` / `_lo` / `_hi`** — central estimate and lower/upper bound of the 95% Monte-Carlo (or 81-combination min/max) uncertainty interval.
- **Scenario axes** — `scenario` upsizing counterfactuals `X00` (neither income growth nor tech), `X10` (income only), `X11`/`X11_both` (both); `beta_tier` = cost-sensitivity tier `central/low/high`; `SSP` = `SSP1`–`SSP5`; `ef_scenario`(`EF_scenario`) = grid-decarbonization path `S1/S2/S3`; `s_rec_tier` = secondary-material penetration `slow/mid/fast`; `phi_tier` = battery-electrification path `low/mid/high`; `k` = cost-decline multiplier (`1.0` = baseline).
- **Policy knobs** — `m` = capacity right-sizing margin (0 = strictest); `tau` = progressive weight-tax rate; `kappa_2026` = fixed weight-tax rate; `version` = `strong/…`; `tier`/`tier_name` = Lax/Moderate/Strict labels.
- **Units** — energy `gwh` = GWh, `kwh` = kWh, `whkg` = Wh/kg; mass `_t` = tonnes, `kg` = kilograms; money `10kcny` = 10,000 CNY (万元); per-km carbon `perkm`/`per_vehicle_perkm` = gCO₂e/km; cumulative carbon `Mt` = million tonnes CO₂e; `ECR_kWh100km` = energy-consumption rate kWh/100 km; `z15…z30` = CATARC reference line at 15–30 gCO₂e/km.

### `fig1/` — service redundancy

- **`redundancy_by_city_year.csv`** — fleet battery + mass redundancy by baseline×λ×region×year. Key: `config_gwh/behav_gwh/phys_gwh/redund_total_gwh/total_gwh` (GWh, with `_mean/_lo/_hi`), `metal_redund_t/delta_battery_mass_t/curb_mass_t/device_mass_t` (tonnes), `N` (vehicles), `per_vehicle_redund_kwh` (kWh/veh), `battery_redund_share/mass_redund_share` (fractions).
- **`redundancy_by_segment_year.csv`** — same schema aggregated by segment (`cls`) instead of region.
- **`config_redundancy_device_split.csv`** — per-segment configuration (battery) redundancy. Key: `delta_C_kwh` (config over-provision, kWh), `forward_net_kwh`, `closure_rate`, `n_sample`, `share_<device>` (fraction of config redundancy by device: seats/space/awd/fridge/adas/wheels/screens/audio/sunroof/air_suspension/misc).
- **`body_redundancy_by_segment.csv`** — per-segment body (mass) redundancy. Key: `curb_mass_kg`, `delta_curb_mass_kg`, `delta_battery_mass_kg`, `device_mass_kg`, `frame_residual_kg` (kg); `devmass_share_<device>`, `frame_share_<device>` (attribution fractions).
- **`city_climate_coefficients.csv`** — per-city cold-climate ECR adjustment: `coldest_month_meanT_C`, `eta_lowtemp`, `eta_city`, `k_climate`, `ECR_peak_month/ECR_min_month`, `peak_season`.
- **`city_per_capita_gdp.csv`** — per-city GDP per capita (`pcgdp_cny`, `pcgdp_usd`), `national_rank`, `year`.

### `fig2/` — vehicle choice (upsizing economics)

- **`choice_model_parameters.csv`** — fitted discrete-choice parameters (`parameter`, `value`): `ASC_<segment>` (alternative-specific constants), `beta_ratio` (TCO-sensitivity), with LOCO robustness `beta_ratio_low/high`.
- **`city_gamma_effects.csv`** — per-city size-preference calibration: `gamma`, joint-fit SSE (`SSE_joint_gamma0` = γ fixed at 0, `SSE_joint_gamma` = calibrated), observed vs predicted 2025 C+D share (`CD25_observed/CD25_gamma0/CD25_gamma`).
- **`choice_backtest_obs_vs_pred.csv`** — in-sample share backtest: `observed`, `pred_no_gamma`, `pred_with_gamma` (shares ×100), `group`.
- **`choice_loco_obs_vs_pred.csv`** — leave-one-city-out validation: `held_out_city`, `observed`, `pred_loco`.
- **`counterfactual_scenario_aggregate.csv`** — forward segment shares by scenario×k×beta_tier×SSP×region×year: share columns `A00…D`, `CD_share`, `mean_curb_mass_kg`, `mean_battery_capacity_kwh`.
- **`counterfactual_scenario_redundancy.csv`** — mean per-vehicle redundancy under each scenario: `mean_redundant_battery_kwh`, `mean_redundant_mass_kg`.
- **`counterfactual_decomposition.csv`** — Shapley decomposition of the C+D share change: `X11` (total), `income_dY`, `tech_dK`, `interaction_dYK`, `tax`, `income_shapley`, `tech_shapley`, over metric×baseline×k×beta_tier×SSP×income_tier×region×year.

### `fig3/` — life-cycle carbon and quality rebound

- **`fleet_annual_carbon_by_city_year.csv`** — annual fleet embodied+use carbon by baseline×λ×region×year (2020–2025 historical; **unit = 10⁴ t CO₂e, i.e. 万t**). Blocks (`_mean/_lo/_hi`): `vehicle_total` (= `need` + `redundant_total`), `need` (essential) vs `redundant_body/redundant_battery/redundant_total`; LCA stages `battery_mfg/body_mfg/use/battery_eol` and `need_mfg/need_use/need_eol`; `frame/equipment`; `per_vehicle_redundant_carbon_kg` (kg CO₂e/veh).
- **`four_factor_decomposition.csv`** — per-new-vehicle redundant embodied-carbon growth vs the 2020 base, decomposed into `mix/body/battery/lfp` + `net` (each with `_lo/_hi`), by baseline×region×year (**kg CO₂e per vehicle**).
- **`per_vehicle_embodied_composition.csv`** — per-new-vehicle embodied carbon (**kg CO₂e/veh**): `need_kg` (essential) vs `behav_kg` (behavioural redundancy), `device_<device>` attribution, `vehicle_embodied_kg` (total).
- **`perkm_by_scenario_year.csv`** — fleet (segment-share-weighted) per-km LCA carbon (**gCO₂e/km**) by scenario×carbon_basis×region×year×(EF_scenario,s_rec_tier,phi_tier,SSP): `perkm` and `battery/body/use/eol` components.
- **`rebound_GIR_by_year.csv`** — fleet share-weighted **per-km** carbon (**gCO₂e/km**) by region×year×(EF,s_rec,phi): `E_A` (no technological improvement), `E_B` (tech improves, vehicle choice frozen), `E_C` (tech improves + upsizing); `G` = E_A−E_B (gross decarbonization benefit, gCO₂e/km), `I` = E_C−E_B (per-km carbon added back by quality rebound, gCO₂e/km), `R` = I/G (**dimensionless** rebound ratio); each split by stage `_total/_mfg/_use/_eol`.
- **`cumulative_Mt_by_city.csv` / `cumulative_Mt_sevencity.csv`** — cumulative 2025–2060 carbon: `E_A_Mt/E_B_Mt/E_C_Mt`, `tech_benefit_Mt`, `dE_R_Mt` (rebound add-back), `true_ratio_pct` (net benefit retained %), by adoption_scenario×carbon_scenario×stage.
- **`cumulative_Mt_by_city_income.csv`** — per-city X11 cumulative carbon split by stage: `E_x11_mfg/use/eol/total`.
- **`grid_emission_factor_by_year.csv`** — grid EF by region/province×scenario×year (`EF`, self-documented `unit`).
- **`city_per_capita_gdp.csv`** — as in `fig1/`.

### `fig4/` — per-kilometre policy outcomes

Four policy families — `weight_tax` (knob `tau`,`version`), `fixed_tax` (knob `kappa_2026`), `capacity_standard` (knob `m`,`baseline`), `combined` (`m`+`tau`) — each with two parallel outputs:

- **`*_perkm_by_year.csv`** — fleet per-km under policy by scenario×knob×region×year: `perkm_mean/min/max` (gCO₂e/km over the 81 carbon combos), `meet_rate_23/25` (share of combos ≤ CATARC 23/25), `central`, `n_combos`.
- **`*_coverage_by_year.csv`** — share of the fleet meeting each reference line `coverage_z15…z30`.
- **`*_rate_by_year.csv`** (weight_tax/fixed_tax) — the implied tax schedule per segment×year: `curb_mass_kg`, `excess_mass_kg`, effective rate, tax amount (`10k_cny`), `share_of_price_pct`.
- **`capacity_standard_by_segment_m.csv`** / **`combined_by_segment_m_tau.csv`** — engineered vehicle under the standard: right-sized `capacity_B`, `battery_mass_B`, `curb_B`, `ECR_B`, `implied_GB_limit`, `GB_margin`, TCO terms.
- **`reference_coverage_no_policy_by_year.csv`** / **`reference_perkm_no_policy_by_combo_year.csv`** — no-policy baselines (frozen-2025 vs upsizing) for the same coverage/per-km metrics.
- **`vehicle_side_dperkm_by_year.csv`** — per-km reduction attributable to the vehicle (supply) side by policy×tier×year: `dperkm_central/81mean/81min/81max`.

### `fig5/` — policy cost and benefit

- **`policy_cost_benefit_frontier.csv`** — per policy×tier: adoption loss (`adoption_loss_min/central/max`, %) vs per-km benefit (`dperkm_min/central/max`, gCO₂e/km).
- **`policy_by_city.csv`** — per policy×tier×city: `adoption_loss_*` (SSP min/central/max) and cost-effectiveness `efficiency_*`.
- **`policy_net_cumulative_Mt_by_substitute.csv`** — net cumulative carbon (Mt CO₂e) per policy×tier×`substitute` (forgo / old_ev / petrol), with min/central/max.

### `si/` — Supplementary inputs and trajectories

- **`cohort_skeleton.csv` / `cohort_skeleton_full.csv`** — fleet cohort model (region×obs_year×vintage×segment): `stock_vehicles`, `retired_vehicles`; the `_full` adds `C_cls_kWh`, `in_service_energy_kwh`, `retired_energy_kwh`, `lfp_share`, `nmc_share`, `battery_density_whkg`, `curb_mass_kg`.
- **`capacity_by_segment_year.csv` / `curb_mass_by_segment_year.csv` / `lfp_share_by_segment_year.csv` / `battery_density_by_segment_year.csv`** — segment attribute by vintage (wide: columns `A00…D`), i.e. mean battery capacity (kWh), curb mass (kg), LFP share (fraction), pack density (Wh/kg).
- **`capacity_alpha_calibration.csv`** — capacity-model calibration: `alpha`, `target_mean_capacity_kwh`, `model_stock_mean_capacity_kwh`, `deviation`.
- **`anchor_capacity_by_year.csv`** (`mean_kwh`), **`density_anchor_by_year.csv`** (`mean_density_whkg`), **`annual_mileage.csv`** (`mileage_km_per_year`, `source_note`) — external anchors.
- **`physical_by_segment_year.csv`** — forward segment physics: `capacity_kwh`, `lfp_share`, `rho_LFP/rho_NMC` (Wh/kg), `battery_mass_kg`, `body_mass_kg`, `curb_mass_kg`, `ECR_kWh100km`.
- **`income_trajectory_ssp.csv`** — household income distribution by year×region×scenario×growth_tier: Dagum `dagum_a/b/p`, `mean_hh_cny`, `median_hh_cny`, `caliber`.
- **`battery_cost_trajectory.csv`** — battery pack cost `cost_usd_per_kwh` by year×chemistry; **`vehicle_price_trajectory.csv`** — purchase/battery/non-battery price (`10kcny`) and `battery_price_share` by k×year×segment; **`annualized_tco_historical.csv`** — annualized TCO terms (`10kcny`) and `ECR_kWh100km` by year×segment.
- **`intensity_battery_Is.csv`** (`I_s_kgCO2perkWh`) / **`intensity_material_Imat.csv`** (`I_mat_kgCO2perkg`) — manufacturing carbon intensities by chemistry/material×year×scenario; **`battery_mfg_carbon_trajectory_params.csv`**, **`glider_carbon_intensity_params.csv`** — the parameter tables behind them; **`diag_battery_rate.csv`**, **`diag_srec.csv`** — diagnostic electrification / secondary-material penetration trajectories.
- **`national_ev_sales_by_segment.csv`** / **`national_ev_sales_trajectory.csv`** / **`seven_city_ev_sales_trajectory.csv`** — EV sales (10k units) by segment / national / city; **`national_mean_income_2020_2025.csv`**, **`lfp_install_share_by_year.csv`**, **`modellib_*`**, **`spec_dist_summary.csv`**, **`demand_distribution_boxstats.csv`** — supporting statistics (sales mix, model-library LFP/density, specification distributions, demand box-plot stats).
- **`per_vehicle_perkm_by_segment_year.csv`** — per-km LCA (gCO₂e/km) by region×(ef,s_rec,phi)×segment×year with `per_vehicle_battery/body/use/eol`.
- **`four_way_decomp_segment_city.csv`** — segment×city four-factor decomposition of per-vehicle redundant embodied carbon (mix/body/battery/lfp + net, `_lo/_hi`; **kg CO₂e per vehicle**).

### `si_grid/` — robustness grid over adoption parameters (α, WTP)

- **`adoption_loss_grid.csv`** — adoption loss (%) across the (`alpha`,`wtp`) grid × mechanism × knob × region × year × SSP.
- **`frontier_grid.csv`** / **`netcarbon_grid.csv`** — the Fig 5 frontier and net-carbon tables recomputed for every (`alpha`,`wtp`) pair.
- **`substitute_mobility_grid.csv`** — net carbon under the three mobility-substitution assumptions (forgo / old_ev / petrol) across the grid.

## Data availability

The processed and intermediate data generated in this study are deposited in the Zenodo repository under accession code https://doi.org/10.5281/zenodo.25148505. The sources of third-party data used in this study are cited in the Methods and Supplementary Information. Access to the restricted driving and charging records may be considered for approved research collaborations, subject to the underlying data-use agreement and the execution of an appropriate data-use agreement. Requests may be directed to the corresponding author.

## Code availability

The code generated in this study is deposited in the same Zenodo repository (https://doi.org/10.5281/zenodo.25148505) and is also available at https://github.com/AdG2murphy/ev-quality-rebound-china. The code was developed and tested with Python 3.13; dependency versions are pinned in `requirements.txt`.

## License

Code is released under the MIT license (see `LICENSE`). Data in `data/processed/` are released under CC BY 4.0.

## Citation

If you use this repository, please cite:

Zhao, Q. et al. Electric vehicle quality rebound offsets technological emissions savings in China. <TO FILL: journal>, <TO FILL: year>. <TO FILL: article DOI assigned at publication>.
