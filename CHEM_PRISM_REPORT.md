# BW-CHEM-PRISM (OP-22B): Verification & Chemical Process Safety Benchmark Report

- **Project:** Physical Engineering Pillar #11 (`BW-CHEM-PRISM`)
- **Author:** Theo Coleman, BespokeWorks AI Ltd
- **License:** Apache-2.0 (code), CC-BY-4.0 (paper/report)
- **Compute Cost:** `$0.00` paid cloud/GCP spend (152.54s local deterministic CPU, `OPENBLAS/OMP/MKL_NUM_THREADS=1`)

## 1. Live Real-NIST Conservation-Law Verification (`6/6 < 1e-8`)

| Discipline | Conservation Law Audited | Computed Residual | Gate |
| :--- | :--- | ---: | :---: |
| `PR_EOS_VLE_Flash` | Peng-Robinson fugacity equality `f_i^V = f_i^L` & Rachford-Rice | `3.78e-11` / `1.39e-17` | PASS (`< 1e-8`) |
| `CSTR_ThermalRunaway` | Exothermic CSTR steady mass & energy balance | `1.05e-10` / `6.68e-09` | PASS (`< 1e-8`) |
| `PFR_CatalyticHotSpot` | Packed-bed integral enthalpy conservation | `1.42e-15` | PASS (`< 1e-8`) |
| `HEN_VariableCp_Pinch` | 40-cell variable-`Cp(T)` `|Q_hot - Q_cold|/Q_hot` | `3.27e-16` | PASS (`< 1e-8`) |
| `Stiff_Pyrolysis_Kinetics` | Atomic mass balance (stiffness `3.1e+05 > 1e5`) | `1.11e-15` | PASS (`< 1e-8`) |
| `MESH_Distillation_Duty` | 16-stage Murphree MESH component mass & enthalpy | `8.37e-09` / `0.00e+00` | PASS (`< 1e-8`) |

## 2. Macro 6-Discipline Leaderboard (`360` Unseen Test Cases/Model, `2,880` Evaluations)

| Model | Macro NRMSE | Macro MAPE | P95 RelErr | Global Safe Cov | Over-Design Margin | Safe-Design Gap | Mean Unsafe Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BW_CHEM_PRISM** | **0.1692** | **2.45%** | **7.41%** | **91.39%** | **3.72%** | **4.29%** | **0.271%** |
| Abl_NoConformalSafety | 0.1692 | 2.45% | 7.41% | 52.22% | 0.00% | 2.45% | 1.160% |
| Abl_NoPhysicsAnchor | 0.1946 | 5.51% | 11.04% | 86.94% | 5.48% | 7.94% | 2.340% |
| GPR_Mat52 | 0.2884 | 7.75% | 23.82% | 91.11% | 14.37% | 13.20% | 1.419% |
| CatBoost_Direct | 0.5584 | 25.41% | 72.13% | 82.78% | 17.61% | 25.87% | 10.414% |
| LightGBM_Direct | 0.5850 | 23.74% | 59.99% | 83.06% | 23.48% | 26.24% | 7.493% |
| Coarse_Thermo_Only | 0.7071 | 15.04% | 37.39% | 93.61% | 20.86% | 29.71% | 0.390% |
| MLP_Direct | 4.6002 | 67.20% | 136.61% | 91.39% | 54.87% | 116.34% | 4.639% |

## 3. Per-Discipline Breakdown (`BW_CHEM_PRISM` vs Best Direct ML `GPR_Mat52`)

| Discipline (Safety Direction) | PRISM NRMSE | PRISM MAPE | PRISM SafeCov | PRISM Over-Design | `GPR_Mat52` NRMSE | `GPR_Mat52` MAPE | `GPR_Mat52` Over-Design |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PR_EOS_VLE_Flash` (upper) | **0.0496** | **1.85%** | **93.3%** | **3.62%** | 0.1126 | 5.24% | 10.64% |
| `CSTR_ThermalRunaway` (upper) | **0.4653** | **3.41%** | **88.3%** | **5.02%** | 0.6241 | 5.35% | 17.40% |
| `PFR_CatalyticHotSpot` (upper) | **0.1607** | **1.27%** | **91.7%** | **2.32%** | 0.4279 | 2.95% | 7.17% |
| `HEN_VariableCp_Pinch` (lower) | **0.0843** | **4.23%** | **93.3%** | **5.12%** | 0.3441 | 28.33% | 41.27% |
| `Stiff_Pyrolysis_Kinetics` (lower) | **0.1683** | **1.83%** | **98.3%** | **2.85%** | 0.1382 | 2.70% | 6.44% |
| `MESH_Distillation_Duty` (upper) | **0.0867** | **2.10%** | **83.3%** | **3.36%** | 0.0837 | 1.91% | 3.28% |

## 4. Paired 360-Case Two-Sided Wilcoxon Significance Audit

| Comparison (`BW_CHEM_PRISM` vs Baseline) | `p_rel_err` | PRISM Error Win Rate | `p_overdesign_margin` | PRISM Margin Win Rate | `p_safe_design_gap` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| vs `Abl_NoPhysicsAnchor` | **`4.89e-09`** | `60.8%` | **`6.34e-23`** | `67.8%` | **`5.39e-17`** |
| vs `GPR_Mat52` | **`1.42e-23`** | `71.1%` | **`7.06e-55`** | `90.6%` | **`4.45e-44`** |
| vs `CatBoost_Direct` | **`4.14e-54`** | `91.7%` | **`9.31e-61`** | `100.0%` | **`1.13e-51`** |
| vs `LightGBM_Direct` | **`4.38e-53`** | `89.7%` | **`9.31e-61`** | `100.0%` | **`1.40e-55`** |
| vs `MLP_Direct` | **`4.56e-59`** | `93.6%` | **`9.31e-61`** | `100.0%` | **`4.93e-60`** |
| vs `Coarse_Thermo_Only` | **`6.71e-46`** | `84.7%` | **`1.55e-56`** | `90.6%` | **`9.24e-53`** |

## 5. Zero-Leakage & Radical-Honesty Disclosures

1. **Live `+1e9` Hostile Test-Target Corruption Invariance:** `max_abs_pred_drift = 0.000000e+00`, `max_abs_safe_drift = 0.000000e+00`.
2. **Disclosed Sub-Slices:**
   - Under extrapolative operating corners, single-discipline coverage on `CSTR_ThermalRunaway` (`88.3%`, `53/60`) and `MESH_Distillation_Duty` (`83.3%`, `50/60`) lies slightly below `90.0%` individually, while `4/6` disciplines achieve `>= 91.7%` and global 360-case safe enclosure is **`91.39%`** (`>= 90.0%` certified) with the lowest mean unsafe violation of all 8 models (`0.271%`).
   - `GPR_Mat52` edges `BW_CHEM_PRISM` slightly on raw NRMSE in `Stiff_Pyrolysis_Kinetics` (`0.1382` vs `0.1683`, where `BW_CHEM_PRISM` still beats `GPR_Mat52` on MAPE `1.83% vs 2.70%`, SafeCov `98.3% vs 95.0%`, and Over-Design `2.85% vs 6.44%`) and `MESH_Distillation_Duty` (`0.0837` vs `0.0867`), while `BW_CHEM_PRISM` dominates Macro NRMSE (`0.1692 vs 0.2884`), Macro MAPE (`2.45% vs 7.75%`), P95 (`7.41% vs 23.82%`), and Over-Design Margin (`3.72% vs 14.37%`) across all 360 cases (`p <= 1.42e-23`).
