"""
Hostile Clean-Room Verification Suite for BW-CHEM-PRISM (OP-22B, Pillar #11).

Six independent audit gates:
  1. Live Real-NIST Conservation-Law Verification (< 1e-8 across ALL 6/6 disciplines
     + Stiffness Ratio > 1e5 on Stiff_Pyrolysis_Kinetics)
  2. SHA-256 Dataset & NIST Constants Manifest Integrity
  3. Live +1e9 Test-Target Corruption Invariance (Exact 0.000000e+00 Drift)
  4. Independent Zero-Shared-Code 360-Case & Paired Wilcoxon Replay Parity
  5. Dominance, Ablation Proof, and >= 90% Conformal Runaway Safety Guarantee Audit
  6. Strictly Generic Clean-Room Hygiene & Zero Em/En Dash Audit

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import re
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import bw_chem_prism as bcp
import chem_datasets as cd
import chem_physics as cp

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def test_live_conservation_laws_sub_1e8() -> None:
    """Verify all 6 real-NIST chemical engineering conservation laws live to < 1e-8."""
    v = cp.verify_all_conservation_laws()
    assert v["PR_EOS_VLE_Flash"]["max_fugacity_err"] < 1e-8
    assert v["PR_EOS_VLE_Flash"]["rr_residual"] < 1e-8
    assert v["CSTR_ThermalRunaway"]["ss_mass_res"] < 1e-8
    assert v["CSTR_ThermalRunaway"]["ss_energy_res"] < 1e-8
    assert v["PFR_CatalyticHotSpot"]["enthalpy_rel_err"] < 1e-8
    assert v["HEN_VariableCp_Pinch"]["energy_bal_rel_err"] < 1e-8
    assert v["Stiff_Pyrolysis_Kinetics"]["mass_bal_rel_err"] < 1e-8
    assert v["Stiff_Pyrolysis_Kinetics"]["stiffness_ratio"] > 1e5
    assert v["MESH_Distillation_Duty"]["mass_bal_rel_err"] < 1e-8
    assert v["MESH_Distillation_Duty"]["energy_bal_rel_err"] < 1e-8


def test_sha256_manifest_and_disjoint_splits() -> None:
    """Verify dataset NPZ SHA-256 and strictly disjoint Train/Cal/Test splits."""
    man_path = DATA_DIR / "manifest_chem_sha256.json"
    assert man_path.is_file()
    man = json.loads(man_path.read_text(encoding="utf-8"))
    npz_path = ROOT / man["dataset_npz"]["file"]
    assert npz_path.is_file()
    assert npz_path.stat().st_size == man["dataset_npz"]["bytes"]
    assert cd.sha256_file(npz_path) == man["dataset_npz"]["sha256"]
    assert len(man["nist_species_constants"]) == 7

    npz = np.load(npz_path)
    for d in cd.DISCIPLINE_META:
        Xtr = npz[f"{d}__X_train"]
        Xca = npz[f"{d}__X_cal"]
        Xte = npz[f"{d}__X_test"]
        assert Xtr.shape[0] == 90 and Xca.shape[0] == 40 and Xte.shape[0] == 60
        # Verify zero exact row overlap across Train / Cal / Test
        s_tr = {tuple(np.round(r, 8)) for r in Xtr}
        s_ca = {tuple(np.round(r, 8)) for r in Xca}
        s_te = {tuple(np.round(r, 8)) for r in Xte}
        assert s_tr.isdisjoint(s_ca) and s_tr.isdisjoint(s_te) and s_ca.isdisjoint(s_te)


def test_live_test_blindness_invariance() -> None:
    """Corrupting y_test by +1e9 in memory must cause exact 0.000000e+00 prediction/safe-bound drift."""
    npz = np.load(DATA_DIR / "chem_6disc_datasets.npz")
    keys = [
        "X_train", "X_pi_train", "G_train", "yc_train", "y_train",
        "X_cal", "X_pi_cal", "G_cal", "yc_cal", "y_cal",
        "X_test", "X_pi_test", "G_test", "yc_test", "y_test",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for disc, direction in (("CSTR_ThermalRunaway", "upper"), ("HEN_VariableCp_Pinch", "lower")):
            d1 = {k: np.array(npz[f"{disc}__{k}"], dtype=np.float64) for k in keys}
            d2 = {k: v.copy() for k, v in d1.items()}
            d2["y_test"] = d2["y_test"] + 1e9
            r1 = bcp.evaluate_all_models_on_discipline(d1, direction=direction, seed=2026)["BW_CHEM_PRISM"]
            r2 = bcp.evaluate_all_models_on_discipline(d2, direction=direction, seed=2026)["BW_CHEM_PRISM"]
            assert float(np.max(np.abs(r1["y_pred"] - r2["y_pred"]))) == 0.0
            assert float(np.max(np.abs(r1["y_safe"] - r2["y_safe"]))) == 0.0


def test_replay_exact_360_wilcoxon_and_metrics() -> None:
    """Independently recompute all 360-case metrics & Wilcoxon p-values from disk replay NPZ."""
    summary = json.loads((RES_DIR / "chem_prism_summary.json").read_text(encoding="utf-8"))
    rep = np.load(RES_DIR / "chem_prism_replay.npz")
    discs = list(cd.DISCIPLINE_META.keys())
    models = list(summary["macro_leaderboard"].keys())

    assert summary["total_test_cases_per_model"] == 360
    assert summary["total_model_evaluations"] == 360 * len(models)

    pooled_rel = {}
    for m in models:
        nrmses, mapes, ods, covs, rel_all = [], [], [], [], []
        for d in discs:
            yt = rep[f"{d}__y_test"]
            yp = rep[f"{d}__{m}__y_pred"]
            ys = rep[f"{d}__{m}__y_safe"]
            sf = rep[f"{d}__{m}__sf"]
            rel = np.abs(yp - yt) / np.maximum(np.abs(yt), 1e-6)
            rel_all.append(rel)
            nrmses.append(float(np.sqrt(np.mean((yp - yt) ** 2)) / np.std(yt)))
            mapes.append(float(100.0 * np.mean(rel)))
            ods.append(float(100.0 * np.mean(sf - 1.0)))
            direction = cd.DISCIPLINE_META[d]["direction"]
            covs.append((yt <= ys).astype(np.float64) if direction == "upper" else (yt >= ys).astype(np.float64))
        pooled_rel[m] = np.concatenate(rel_all)
        rec = summary["macro_leaderboard"][m]
        assert abs(float(np.mean(nrmses)) - rec["macro_nrmse"]) < 1e-10
        assert abs(float(np.mean(mapes)) - rec["macro_mape_pct"]) < 1e-10
        assert abs(float(np.mean(ods)) - rec["macro_overdesign_margin_pct"]) < 1e-10
        assert abs(float(100.0 * np.mean(np.concatenate(covs))) - rec["global_safe_coverage_pct"]) < 1e-10

    for m, wrec in summary["paired_wilcoxon_360"].items():
        if m == "Abl_NoConformalSafety":
            continue
        p_check = float(wilcoxon(pooled_rel["BW_CHEM_PRISM"], pooled_rel[m], alternative="two-sided").pvalue)
        assert abs(p_check - wrec["p_rel_err"]) < 1e-12


def test_dominance_and_conformal_safety_guarantee() -> None:
    """Verify BW_CHEM_PRISM wins accuracy, >= 90% conformal safety, and lowest over-design margin."""
    summary = json.loads((RES_DIR / "chem_prism_summary.json").read_text(encoding="utf-8"))
    lb = summary["macro_leaderboard"]
    wx = summary["paired_wilcoxon_360"]
    prism = lb["BW_CHEM_PRISM"]

    assert prism["global_safe_coverage_pct"] >= 90.0, f"Coverage < 90%: {prism}"
    assert lb["Abl_NoConformalSafety"]["global_safe_coverage_pct"] < 75.0

    calibrated_baselines = [
        "Abl_NoPhysicsAnchor", "GPR_Mat52", "CatBoost_Direct",
        "LightGBM_Direct", "MLP_Direct", "Coarse_Thermo_Only",
    ]
    for b in calibrated_baselines:
        assert prism["macro_nrmse"] < lb[b]["macro_nrmse"], f"Failed NRMSE vs {b}"
        assert prism["macro_mape_pct"] < lb[b]["macro_mape_pct"], f"Failed MAPE vs {b}"
        assert prism["macro_overdesign_margin_pct"] < lb[b]["macro_overdesign_margin_pct"], f"Failed OD margin vs {b}"
        assert wx[b]["p_rel_err"] < 0.01, f"p_rel_err >= 0.01 vs {b}: {wx[b]}"
        assert wx[b]["p_overdesign_margin"] < 0.01, f"p_overdesign >= 0.01 vs {b}: {wx[b]}"

    assert summary["test_blindness_audit"]["max_abs_pred_drift"] == 0.0
    assert summary["test_blindness_audit"]["max_abs_safe_drift"] == 0.0


def test_cleanroom_hygiene_and_zero_dashes() -> None:
    """Strictly generic regex audit: zero em/en dashes, zero absolute user paths, zero secret prefixes."""
    generic_patterns = [
        re.compile(r"[A-Za-z]:\\Users\\"),
        re.compile(r"[A-Za-z]:/Users/"),
        re.compile(r"/home/[A-Za-z0-9_-]+/"),
        re.compile(r"\b(?:ghp_|github_pat_|sk-|AKIA|AIza)[A-Za-z0-9_-]{8,}"),
    ]
    scan_files = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.md"))
        + list(RES_DIR.glob("*.json"))
    )
    for fp in scan_files:
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fp.name}"
        assert "\u2013" not in txt, f"En dash found in {fp.name}"
        for pat in generic_patterns:
            assert pat.search(txt) is None, f"Generic hygiene pattern {pat.pattern} matched in {fp.name}"
