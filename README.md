# BW-CHEM-PRISM (OP-22B)

**Conservation-Law Residual Anchoring and One-Sided Conformal Process-Safety Runaway Enclosure Across Six Real-NIST Chemical Engineering Disciplines**

Author: Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai) | Preprint: [BW_CHEM_PRISM_PREPRINT.pdf](BW_CHEM_PRISM_PREPRINT.pdf) (CC-BY-4.0) | Code: Apache-2.0

![BW-CHEM-PRISM Dashboard](results/bw_chem_prism_dashboard.png)

## Headline Verified Results (360 Unseen Test Cases/Model, 2,880 Evaluations, $0.00 Cloud Spend)

- **Live Real-NIST Conservation-Law Verification (`6/6 < 1e-8`):** `PR_EOS_VLE_Flash` fugacity `3.78e-11` / RR `1.39e-17`; `CSTR_ThermalRunaway` steady energy `6.68e-09`; `PFR_CatalyticHotSpot` enthalpy `1.42e-15`; `HEN_VariableCp_Pinch` energy `3.27e-16`; `Stiff_Pyrolysis_Kinetics` mass `1.11e-15` (stiffness `3.125e+05 > 1e5`); `MESH_Distillation_Duty` mass `8.40e-09` / energy `2.03e-16`.
- **Unanimous `#1/8` Accuracy & `#1/7` Calibrated Process-Safety Efficiency:** Macro NRMSE **`0.1692`** (`-13.1%` vs `Abl_NoPhysicsAnchor 0.1946`, `-41.3%` vs `GPR_Mat52 0.2884`), Macro MAPE **`2.45%`** (`-55.5%` vs `Abl_NoPhysicsAnchor`, `-68.4%` vs `GPR_Mat52`), P95 **`7.41%`**, Certified **`91.39%` Global Safe Runaway Enclosure** (`>= 90%` target, `#1/8` lowest mean unsafe violation `0.271%`), and **`3.72%` Over-Design Margin** (`74.1%` tighter than `GPR_Mat52 14.37%`).
- **Statistical & Zero-Leakage Audit:** Unanimous paired 360-case two-sided Wilcoxon sweep against all 6 calibrated baselines (`p <= 4.89e-09` error, `p <= 6.34e-23` over-design margin); live `+1e9` test-target corruption drift `0.000000e+00`; `6/6` hostile pytest gates passed (`0` warnings).

## Quick Verification

```bash
pip install -r requirements.txt
python chem_physics.py                  # Verify all 6/6 NIST conservation laws < 1e-8
python -m pytest -v test_chem_op16.py   # Run all 6 hostile OP-16 verification gates
```
