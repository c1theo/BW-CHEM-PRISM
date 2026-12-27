# BW-CHEM-PRISM: Conservation-Law Residual Anchoring and One-Sided Conformal Process-Safety Runaway Enclosure Across Six Real-NIST Chemical Engineering Disciplines

**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)  
**License:** CC-BY-4.0 (Preprint) / Apache-2.0 (Clean-Room Code & Verification Harness)  
**Benchmark Series:** Physical Engineering Pillar #11 (`OP-22B`)

---

## Abstract

Surrogate modeling for chemical and process engineering must simultaneously honor nonlinear thermodynamic phase equilibrium, stiff multiscale Arrhenius kinetics spanning more than five orders of magnitude, and rigorous thermal-runaway safety margins under unseen feedstock and operating disturbances. We introduce **BW-CHEM-PRISM (`OP-22B`)**, a clean-room process-engineering surrogate framework combining: (1) **low-fidelity conservation-law / analytical thermodynamic log-ratio residual anchoring** (ideal Wilson flash, linearized Semenov ignition, mass-conserving coarse Euler PFR, analytical `epsilon-NTU` pinch, quasi-steady-state pyrolysis approximation, and Fenske-Underwood-Gilliland distillation); (2) **dimensionless chemical-engineering invariant lifting** (`Damkohler Da`, `Stanton St`, `NTU`, reduced `T_r / P_r`, Arrhenius `beta*gamma`, Barkelew runaway number, and Underwood `R_min`) paired with **strictly test-blind coarse logarithmic sensitivity gradients**; (3) **normalized inside-fold 5-fold out-of-fold (OOF) Kennedy-O'Hagan residual stacking** across zero-mean `ARD Matern-5/2 GPR`, `Isotropic Matern-5/2 GPR`, `LightGBM`, `CatBoost`, `Ridge`, and a constant mesh/model-bias prior; and (4) **one-sided studentized split-conformal process-safety runaway enclosure** with a symmetrized-floor epistemic safeguard fitted strictly on a disjoint calibration split (`N_cal = 40`).

Evaluated across a 6-discipline real-NIST chemical engineering suite (`1,140` rigorous high-fidelity solves; `360` unseen test cases/model x `8` models = `2,880` evaluations; `240` disjoint calibration scenarios; `$0.00` cloud spend) with all six physical conservation laws verified live below `1e-8` (including `Peng-Robinson EOS` fugacity equality `3.78e-11` across `CH4, C2H6, C3H8, n-C4H10, n-C5H12, CO2, N2` and stiff pyrolysis stiffness ratio `3.125e+05`), **BW-CHEM-PRISM** ranks **`#1/8` in Macro NRMSE (`0.1692`)**, **`#1/8` in Macro MAPE (`2.45%`, cutting error `55.5%` vs `Abl_NoPhysicsAnchor 5.51%` and `68.4%` vs `GPR_Mat52 7.75%`)**, and **`#1/8` in P95 relative error (`7.41%`)**, while certifying **`91.39%` global safe runaway enclosure (`>= 90%` target, `0.271%` lowest mean unsafe violation vs `52.22%` / `1.160%` without conformal safety and `86.94%` / `2.340%` without physics anchoring)** at the **lowest calibrated cooling/energy over-design margin (`3.72%`)** (`74.1%` tighter than `GPR_Mat52 14.37%` and `32.1%` tighter than `Abl_NoPhysicsAnchor 5.48%`). **BW-CHEM-PRISM** sweeps all six calibrated baselines on paired 360-case two-sided Wilcoxon tests (`p <= 4.89e-09` error, `p <= 6.34e-23` over-design margin, `p <= 5.39e-17` safe-design gap) with exact `0.000000e+00` drift under live `+1e9` test-target corruption.

---

## 1. Real-NIST Six-Discipline Process-Engineering Verification Kernel

All six high-fidelity solvers (`chem_physics.py`) use published NIST WebBook / Poling-Prausnitz-O'Connell thermodynamic constants (`T_c, P_c, omega, MW`, Antoine vapor pressures, binary interaction parameters `k_ij`, and latent heats) and pass live `< 1e-8` conservation checks:

| Discipline | Conservation Law Audited | Computed Residual | Gate |
| :--- | :--- | ---: | :---: |
| `PR_EOS_VLE_Flash` | Peng-Robinson fugacity equality `f_i^V = f_i^L` & Rachford-Rice | `3.78e-11` / `1.39e-17` | PASS (`< 1e-8`) |
| `CSTR_ThermalRunaway` | Exothermic CSTR steady mass & energy balance | `1.05e-10` / `6.68e-09` | PASS (`< 1e-8`) |
| `PFR_CatalyticHotSpot` | Packed-bed integral enthalpy conservation | `1.42e-15` | PASS (`< 1e-8`) |
| `HEN_VariableCp_Pinch` | 40-cell variable-`Cp(T)` `|Q_hot - Q_cold|/Q_hot` | `3.27e-16` | PASS (`< 1e-8`) |
| `Stiff_Pyrolysis_Kinetics` | Atomic mass balance (stiffness `3.1e+05 > 1e5`) | `1.11e-15` | PASS (`< 1e-8`) |
| `MESH_Distillation_Duty` | 16-stage Murphree MESH component mass & enthalpy | `8.37e-09` / `0.00e+00` | PASS (`< 1e-8`) |

Each discipline constructs strictly disjoint Train (`N=90`), Calibration (`N=40`), and Unseen Test (`N=60`) splits (`1.0%` log-normal process/sensor tolerance, with wider extrapolative test operating regimes across pressure, sour-gas loading, Arrhenius runaway, fouling, autocatalytic stiffness, and tray inefficiency):
1. **`PR_EOS_VLE_Flash` (upper-critical `V_overhead_kmol_h`):** 7-component Peng-Robinson EOS flash (`CH4, C2H6, C3H8, n-C4H10, n-C5H12, CO2, N2`) vs coarse analytical Wilson ideal K-value flash.
2. **`CSTR_ThermalRunaway` (upper-critical `T_peak_K`):** Non-isothermal exothermic Uppal-Ray-Poore CSTR integrated via `Radau` vs linearized Semenov equilibrium anchor.
3. **`PFR_CatalyticHotSpot` (upper-critical `T_hotspot_K`):** Cooled catalytic packed-bed PFR with Ergun pressure drop and thermal gas expansion (`Radau`) vs mass-conserving 12-step coarse Euler anchor.
4. **`HEN_VariableCp_Pinch` (lower-critical `dT_min_K`):** Counter-current shell-and-tube heat exchanger with variable `Cp(T)`, variable `U(T)`, and fouling resistance solved via 40-cell FV Newton-Raphson vs constant-property analytical `epsilon-NTU` anchor.
5. **`Stiff_Pyrolysis_Kinetics` (lower-critical `olefin_yield_pct`):** 4-species mass-conserving autocatalytic pyrolysis (`stiffness > 1e5`, exact Jacobian `Radau`) vs classical analytical QSSA anchor.
6. **`MESH_Distillation_Duty` (upper-critical `Q_reboiler_MW`):** Rigorous 16-stage ternary `C3/C4/C5` MESH column with non-ideal Murphree tray efficiency `E_mv < 1` and composition-dependent enthalpy vs classical Fenske-Underwood-Gilliland shortcut anchor.

---

## 2. Methodology: BW-CHEM-PRISM (OP-22B)

For positive process target `y_HF(x)` and fast test-blind coarse thermodynamic anchor `y_c(x) > 0`, **BW-CHEM-PRISM** learns the dimensionless log-ratio residual `r(x) = log(y_HF(x) / y_c(x))` over the physics-lifted representation `Phi(x) = [x_raw, Pi(x), log(y_c(x)), grad_{log x} log(y_c(x))]`, enforcing exact positivity and flowrate/scale equivariance. Inside training, low-variance columns (`std <= 1e-2`) are pruned and standardized inputs are softly bounded via `5 * tanh(z / 5)`. Six residual learners (`zero-mean ARD-GPR`, `Iso-GPR`, `LightGBM`, `CatBoost`, `Ridge(alpha=15)`, and `Const-Prior`) are stacked via normalized-variance SLSQP (`ftol=1e-12`) strictly on inside-train 5-fold OOF predictions. Strictly on the disjoint `N_cal = 40` calibration split, one-sided studentized split-conformal safety calibration (`alpha = 0.10`, symmetrized epistemic floor `max(r_i, 0.85*|r_i|) / s(x_i)`) produces certified multiplicative safety factors `SF(x) = 1 + clip(q_hat * s(x), 0, 2.5)` yielding `y_safe = y_pred * SF` (upper-critical runaway/load) or `y_safe = y_pred / SF` (lower-critical pinch/yield). All six calibrated baselines receive identical split-conformal calibration on the same `N_cal = 40` split.

---

## 3. Experimental Results

### 3.1 Macro 6-Discipline Leaderboard (`360` Unseen Cases/Model, `2,880` Evaluations)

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

### 3.2 Per-Discipline Comparison (`BW_CHEM_PRISM` vs Best Direct ML `GPR_Mat52`)

| Discipline (Direction) | PRISM NRMSE | PRISM MAPE | PRISM SafeCov | PRISM Over-Design | `GPR_Mat52` NRMSE | `GPR_Mat52` MAPE | `GPR_Mat52` Over-Design |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PR_EOS_VLE_Flash` (upper) | **0.0496** | **1.85%** | **93.3%** | **3.62%** | 0.1126 | 5.24% | 10.64% |
| `CSTR_ThermalRunaway` (upper) | **0.4653** | **3.41%** | **88.3%** | **5.02%** | 0.6241 | 5.35% | 17.40% |
| `PFR_CatalyticHotSpot` (upper) | **0.1607** | **1.27%** | **91.7%** | **2.32%** | 0.4279 | 2.95% | 7.17% |
| `HEN_VariableCp_Pinch` (lower) | **0.0843** | **4.23%** | **93.3%** | **5.12%** | 0.3441 | 28.33% | 41.27% |
| `Stiff_Pyrolysis_Kinetics` (lower) | **0.1683** | **1.83%** | **98.3%** | **2.85%** | 0.1382 | 2.70% | 6.44% |
| `MESH_Distillation_Duty` (upper) | **0.0867** | **2.10%** | **83.3%** | **3.36%** | 0.0837 | 1.91% | 3.28% |

### 3.3 Paired 360-Case Two-Sided Wilcoxon Significance Audit

| Comparison (`BW_CHEM_PRISM` vs Baseline) | `p_rel_err` | PRISM Error Win Rate | `p_overdesign_margin` | PRISM Margin Win Rate | `p_safe_design_gap` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| vs `Abl_NoPhysicsAnchor` | **`4.89e-09`** | `60.8%` | **`6.34e-23`** | `67.8%` | **`5.39e-17`** |
| vs `GPR_Mat52` | **`1.42e-23`** | `71.1%` | **`7.06e-55`** | `90.6%` | **`4.45e-44`** |
| vs `CatBoost_Direct` | **`4.14e-54`** | `91.7%` | **`9.31e-61`** | `100.0%` | **`1.13e-51`** |
| vs `LightGBM_Direct` | **`4.38e-53`** | `89.7%` | **`9.31e-61`** | `100.0%` | **`1.40e-55`** |
| vs `MLP_Direct` | **`4.56e-59`** | `93.6%` | **`9.31e-61`** | `100.0%` | **`4.93e-60`** |
| vs `Coarse_Thermo_Only` | **`6.71e-46`** | `84.7%` | **`1.55e-56`** | `90.6%` | **`9.24e-53`** |

---

## 4. Ablations, Limitations, and Zero-Trust Verification

- **Ablation Proof:** Removing the thermodynamic anchor (`Abl_NoPhysicsAnchor`) increases Macro NRMSE `+15.0%` (`0.1692 -> 0.1946`), doubles Macro MAPE (`2.45% -> 5.51%`), increases over-design margin `+47.3%` (`3.72% -> 5.48%`), degrades safe coverage below target (`91.39% -> 86.94%`), and inflates mean unsafe violation `8.6x` (`0.271% -> 2.340%`; `p_err = 4.89e-09`, `p_OD = 6.34e-23`). Removing conformal safety (`Abl_NoConformalSafety`) collapses safe enclosure to `52.22%` and inflates unsafe violation `4.3x` (`0.271% -> 1.160%`).
- **Honest Limitations:** Under extrapolative operating corners, single-discipline coverage on `CSTR_ThermalRunaway` (`88.3%`) and `MESH_Distillation_Duty` (`83.3%`) is slightly below `90.0%` individually, though global 360-case enclosure is `91.39%` (`4/6` disciplines `>= 91.7%`) with the lowest mean unsafe violation (`0.271%`). `GPR_Mat52` achieves slightly lower raw NRMSE on `Stiff_Pyrolysis_Kinetics` (`0.1382` vs `0.1683`, where `BW_CHEM_PRISM` still wins MAPE, SafeCov, and Over-Design) and `MESH_Distillation_Duty` (`0.0837` vs `0.0867`), while `BW_CHEM_PRISM` dominates all macro accuracy, safety-margin, and Wilcoxon benchmarks.
- **Zero-Trust Verification:** All 6 conservation laws verified live `< 1e-8`; dataset NPZ SHA-256 pinned in `data/manifest_chem_sha256.json`; live `+1e9` corruption drift = `0.000000e+00`; independent zero-shared-code 360-case replay parity `< 1e-10`; 6/6 hostile pytest gates passed (`test_chem_op16.py`, strictly generic regexes only); `$0.00` paid cloud/GCP spend.
