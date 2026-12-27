"""
SHA-256-Pinned 6-Discipline Real-NIST Chemical & Process Engineering Dataset
Generator for BW-CHEM-PRISM (Physical Engineering Pillar #11, OP-22B).

Disciplines (strictly disjoint Train=90 / Cal=40 / Unseen Test=60 per discipline;
1,140 rigorous HF solves, 360 unseen feedstock/operating-regime test cases/model):
  1. PR_EOS_VLE_Flash        : 7-Component NIST Peng-Robinson Flash Vapor Load (upper-critical)
  2. CSTR_ThermalRunaway     : Non-Isothermal Exothermic CSTR Runaway Peak T   (upper-critical)
  3. PFR_CatalyticHotSpot    : Cooled Packed-Bed PFR Axial Hot-Spot Peak T     (upper-critical)
  4. HEN_VariableCp_Pinch    : Variable-Cp(T) Fouled Counter-Current Pinch dT  (lower-critical)
  5. Stiff_Pyrolysis_Kinetics: Stiff (>1e5) Multiscale Pyrolysis Olefin Yield  (lower-critical)
  6. MESH_Distillation_Duty  : Rigorous Ternary Murphree MESH Reboiler Duty    (upper-critical)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

import chem_physics as cp

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

N_TRAIN = 90
N_CAL = 40
N_TEST = 60

DISCIPLINE_META: Dict[str, Dict[str, Any]] = {
    "PR_EOS_VLE_Flash": {
        "direction": "upper",
        "target_name": "V_overhead_kmol_h",
        "unit": "kmol/h",
        "raw_names": ["z_CH4", "z_C2H6", "z_C3H8", "z_nC4", "z_CO2", "z_N2", "T_K", "P_bar", "F_kmol_h"],
        "tol_sigma": 0.010,
    },
    "CSTR_ThermalRunaway": {
        "direction": "upper",
        "target_name": "T_peak_K",
        "unit": "K",
        "raw_names": ["C_A0", "T_in", "T_cool", "tau_s", "UA_V_rhoCp", "dH_rhoCp", "log10_k0", "E_R"],
        "tol_sigma": 0.010,
    },
    "PFR_CatalyticHotSpot": {
        "direction": "upper",
        "target_name": "T_hotspot_K",
        "unit": "K",
        "raw_names": ["L_m", "T_in", "T_cool", "u_ms", "C_A0", "St_m", "dH_rhoCp", "log10_k0", "E_R", "ergun_beta"],
        "tol_sigma": 0.010,
    },
    "HEN_VariableCp_Pinch": {
        "direction": "lower",
        "target_name": "dT_min_K",
        "unit": "K",
        "raw_names": ["m_hot", "m_cold", "Th_in", "Tc_in", "U_clean", "A_m2", "R_foul", "cp_h0", "cp_c0", "beta_h", "beta_c"],
        "tol_sigma": 0.010,
    },
    "Stiff_Pyrolysis_Kinetics": {
        "direction": "lower",
        "target_name": "olefin_yield_pct",
        "unit": "%",
        "raw_names": ["k1", "log10_k2", "k3_over_k2", "k4_crack", "k_auto", "t_res", "yA0"],
        "tol_sigma": 0.010,
    },
    "MESH_Distillation_Duty": {
        "direction": "upper",
        "target_name": "Q_reboiler_MW",
        "unit": "MW",
        "raw_names": ["F_kmol_h", "z_c3", "z_c4", "P_bar", "q_feed", "E_mv", "xD_target", "R_mult"],
        "tol_sigma": 0.010,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _lhs_sample(rng: np.random.Generator, n: int, bounds: List[Tuple[float, float]]) -> np.ndarray:
    d = len(bounds)
    X = np.zeros((n, d), dtype=np.float64)
    for j, (lo, hi) in enumerate(bounds):
        u = (np.arange(n, dtype=np.float64) + rng.uniform(0.0, 1.0, size=n)) / float(n)
        rng.shuffle(u)
        X[:, j] = lo + u * (hi - lo)
    return X


def _coarse_log_grad(
    x: np.ndarray,
    coarse_fn: Callable[[np.ndarray], float],
    active_cols: List[int],
    y0: float,
) -> np.ndarray:
    """Strictly test-blind central-FD log-sensitivity of the coarse thermodynamic anchor."""
    grads = np.zeros(len(active_cols), dtype=np.float64)
    for k, j in enumerate(active_cols):
        step = max(0.015 * abs(x[j]), 1e-4)
        xp = x.copy(); xp[j] += step
        xm = x.copy(); xm[j] = max(xm[j] - step, 1e-5) if x[j] > 0 else xm[j] - step
        yp = max(abs(coarse_fn(xp)), 1e-5)
        ym = max(abs(coarse_fn(xm)), 1e-5)
        dx_eff = max(xp[j] - xm[j], 1e-9)
        grads[k] = float((np.log(yp) - np.log(ym)) / dx_eff * max(abs(x[j]), 1.0))
    return np.clip(grads, -15.0, 15.0)


# ---------------------------------------------------------------------------
# Per-Discipline Coarse Anchors, Chemical-Engineering Pi Invariants, HF Solvers
# ---------------------------------------------------------------------------
def _pr_zvec(x: np.ndarray) -> np.ndarray:
    z_c1, z_c2, z_c3, z_c4, z_co2, z_n2 = x[:6]
    z_c5 = max(1.0 - (z_c1 + z_c2 + z_c3 + z_c4 + z_co2 + z_n2), 0.03)
    z = np.array([z_c1, z_c2, z_c3, z_c4, z_c5, z_co2, z_n2], dtype=np.float64)
    return z / np.sum(z)


def _pr_coarse(x: np.ndarray) -> float:
    return cp.solve_pr_eos_flash_coarse(_pr_zvec(x), float(x[6]), float(x[7]), float(x[8]))["V_overhead_kmol_h"]


def _pr_hf(x: np.ndarray) -> float:
    return cp.solve_pr_eos_flash(_pr_zvec(x), float(x[6]), float(x[7]), float(x[8]))["V_overhead_kmol_h"]


def _pr_pi(x: np.ndarray) -> np.ndarray:
    z = _pr_zvec(x)
    T_K, P_bar, F = float(x[6]), float(x[7]), float(x[8])
    Tc_mix = float(np.dot(z, cp.NIST_TC_K))
    Pc_mix = float(np.dot(z, cp.NIST_PC_BAR))
    om_mix = float(np.dot(z, cp.NIST_OMEGA))
    mw_mix = float(np.dot(z, cp.NIST_MW))
    Tr_mix = T_K / Tc_mix
    Pr_mix = P_bar / Pc_mix
    # Non-ideal sour/inert gas loading (CO2 + N2) drives Peng-Robinson k_ij deviation
    non_hc = float(z[5] + z[6])
    light_heavy = float((z[0] + z[1] + z[6]) / max(z[2] + z[3] + z[4], 0.05))
    return np.array([Tr_mix, Pr_mix, Pr_mix / max(Tr_mix, 0.2), om_mix, mw_mix / 40.0, non_hc, non_hc * Pr_mix, light_heavy, np.log(F)], dtype=np.float64)


def _cstr_coarse(x: np.ndarray) -> float:
    C_A0, T_in, T_cool, tau_s, UA, dH, lk0, E_R = x
    return cp.solve_cstr_runaway_coarse(C_A0, T_in, T_cool, tau_s, UA, dH, 10.0 ** lk0, E_R)["T_peak_K"]


def _cstr_hf(x: np.ndarray) -> float:
    C_A0, T_in, T_cool, tau_s, UA, dH, lk0, E_R = x
    return cp.solve_cstr_runaway(C_A0, T_in, T_cool, tau_s, UA, dH, 10.0 ** lk0, E_R)["T_peak_K"]


def _cstr_pi(x: np.ndarray) -> np.ndarray:
    C_A0, T_in, T_cool, tau_s, UA, dH, lk0, E_R = x
    k_in = (10.0 ** lk0) * np.exp(-E_R / T_in)
    Da = k_in * tau_s                                 # Damkohler number
    St = UA * tau_s                                   # Cooling Stanton number
    gamma = E_R / T_in                                # Dimensionless Arrhenius activation
    beta = (dH * C_A0) / T_in                         # Dimensionless adiabatic rise
    B_sem = beta * gamma * Da / max(1.0 + St, 0.1)    # Semenov thermal-runaway criterion
    return np.array([np.log1p(Da), St, gamma, beta, beta * gamma, np.log1p(max(B_sem, 0.0)), (T_in - T_cool) / T_in], dtype=np.float64)


def _pfr_coarse(x: np.ndarray) -> float:
    L, T_in, T_cool, u, CA0, St, dH, lk0, E_R, ebeta = x
    return cp.solve_pfr_hotspot_coarse(L, T_in, T_cool, u, CA0, St, dH, 10.0 ** lk0, E_R, ebeta)["T_hotspot_K"]


def _pfr_hf(x: np.ndarray) -> float:
    L, T_in, T_cool, u, CA0, St, dH, lk0, E_R, ebeta = x
    return cp.solve_pfr_hotspot(L, T_in, T_cool, u, CA0, St, dH, 10.0 ** lk0, E_R, ebeta)["T_hotspot_K"]


def _pfr_pi(x: np.ndarray) -> np.ndarray:
    L, T_in, T_cool, u, CA0, St, dH, lk0, E_R, ebeta = x
    tau = L / max(u, 0.05)
    k_in = (10.0 ** lk0) * np.exp(-E_R / T_in)
    Da = k_in * tau
    St_tot = St * L
    gamma = E_R / T_in
    beta = (dH * CA0) / T_in
    # Barkelew hot-spot runaway parameter S_bark = beta * gamma * Da / max(St_tot, 0.1)
    S_bark = beta * gamma * Da / max(St_tot, 0.1)
    dp_scale = ebeta * L
    return np.array([np.log1p(Da), St_tot, gamma, beta, beta * gamma, np.log1p(max(S_bark, 0.0)), dp_scale, (T_in - T_cool) / T_in], dtype=np.float64)


def _hen_coarse(x: np.ndarray) -> float:
    return cp.solve_hen_pinch_coarse(*[float(v) for v in x])["dT_min_K"]


def _hen_hf(x: np.ndarray) -> float:
    return cp.solve_hen_pinch(*[float(v) for v in x])["dT_min_K"]


def _hen_pi(x: np.ndarray) -> np.ndarray:
    mh, mc, Thi, Tci, Uc, A, Rf, cph, cpc, bh, bc = x
    U_eff = 1.0 / (1.0 / Uc + Rf)
    Ch, Cc = mh * cph, mc * cpc
    Cmin, Cmax = min(Ch, Cc), max(Ch, Cc)
    Cr = Cmin / max(Cmax, 1.0)
    NTU = U_eff * A / max(Cmin, 1.0)
    dT_span = Thi - Tci
    foul_frac = Rf * U_eff
    return np.array([NTU, Cr, Ch / max(Cc, 1.0), foul_frac, dT_span, bh * dT_span / 100.0, bc * dT_span / 100.0, (bh - bc)], dtype=np.float64)


def _pyr_coarse(x: np.ndarray) -> float:
    k1, lk2, r32, k4, ka, tres, yA0 = x
    k2 = 10.0 ** lk2
    return cp.solve_pyrolysis_coarse(k1, k2, k2 * r32, k4, ka, tres, yA0)["olefin_yield_pct"]


def _pyr_hf(x: np.ndarray) -> float:
    k1, lk2, r32, k4, ka, tres, yA0 = x
    k2 = 10.0 ** lk2
    return cp.solve_pyrolysis_stiff(k1, k2, k2 * r32, k4, ka, tres, yA0)["olefin_yield_pct"]


def _pyr_pi(x: np.ndarray) -> np.ndarray:
    k1, lk2, r32, k4, ka, tres, yA0 = x
    Da1 = k1 * tres
    Da_crack = k4 * tres
    Da_auto = ka * yA0 * tres
    sel = 1.0 / (1.0 + r32)
    return np.array([Da1, Da_crack, Da_auto, Da_auto / max(Da1, 1e-4), Da_crack / max(Da1, 1e-4), sel, lk2 - np.log10(max(k1, 1e-5))], dtype=np.float64)


def _mesh_coarse(x: np.ndarray) -> float:
    return cp.solve_mesh_distillation_coarse(*[float(v) for v in x])["Q_reboiler_MW"]


def _mesh_hf(x: np.ndarray) -> float:
    return cp.solve_mesh_distillation(*[float(v) for v in x])["Q_reboiler_MW"]


def _mesh_pi(x: np.ndarray) -> np.ndarray:
    F, z3, z4, P, qf, Emv, xDt, Rmult = x
    z5 = max(1.0 - z3 - z4, 0.05)
    c_res = cp.solve_mesh_distillation_coarse(F, z3, z4, P, qf, Emv, xDt, Rmult)
    R_min = c_res["R_min_underwood"]
    return np.array([
        np.log(F), z3, z4, z5, z3 / max(z4, 0.05), P / 15.0, qf,
        Emv, 1.0 / max(Emv, 0.3), -np.log(max(1.0 - xDt, 1e-3)), R_min, R_min * Rmult,
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Parallel 6-Discipline Builder
# ---------------------------------------------------------------------------
def _build_one_discipline(task: Tuple[str, int]) -> Dict[str, Any]:
    disc, seed = task
    rng = np.random.default_rng(seed)
    tol_s = float(DISCIPLINE_META[disc]["tol_sigma"])

    if disc == "PR_EOS_VLE_Flash":
        # Natural gas / NGL feeds spanning rich-gas & high-CO2 sour-gas regimes (test widens P & CO2)
        b_tr = [(0.28, 0.50), (0.10, 0.20), (0.08, 0.16), (0.06, 0.12), (0.02, 0.12), (0.01, 0.07), (242.0, 292.0), (14.0, 44.0), (60.0, 180.0)]
        b_te = [(0.24, 0.54), (0.09, 0.22), (0.07, 0.18), (0.05, 0.14), (0.01, 0.16), (0.01, 0.09), (236.0, 298.0), (12.0, 50.0), (50.0, 210.0)]
        coarse_fn, hf_fn, pi_fn, g_cols = _pr_coarse, _pr_hf, _pr_pi, [0, 1, 2, 4, 6, 7, 8]
    elif disc == "CSTR_ThermalRunaway":
        # Non-isothermal exothermic CSTR spanning mild rise to sharp thermal-runaway ignition!
        b_tr = [(1.4, 2.5), (305.0, 332.0), (292.0, 315.0), (25.0, 70.0), (0.025, 0.075), (42.0, 72.0), (7.7, 8.5), (7100.0, 7750.0)]
        b_te = [(1.3, 2.7), (302.0, 338.0), (290.0, 318.0), (22.0, 78.0), (0.020, 0.082), (38.0, 78.0), (7.6, 8.6), (7000.0, 7850.0)]
        coarse_fn, hf_fn, pi_fn, g_cols = _cstr_coarse, _cstr_hf, _cstr_pi, [0, 1, 2, 3, 4, 5, 6, 7]
    elif disc == "PFR_CatalyticHotSpot":
        # Cooled catalytic packed-bed PFR with Ergun pressure drop & hot-spot sensitivity
        b_tr = [(2.5, 5.5), (415.0, 465.0), (395.0, 440.0), (0.85, 1.80), (1.1, 2.2), (0.55, 1.40), (48.0, 88.0), (7.2, 8.0), (7900.0, 8600.0), (0.015, 0.065)]
        b_te = [(2.2, 6.2), (410.0, 475.0), (390.0, 445.0), (0.75, 2.00), (1.0, 2.4), (0.48, 1.55), (45.0, 94.0), (7.1, 8.1), (7800.0, 8700.0), (0.010, 0.078)]
        coarse_fn, hf_fn, pi_fn, g_cols = _pfr_coarse, _pfr_hf, _pfr_pi, [0, 1, 2, 3, 4, 5, 6, 7, 8]
    elif disc == "HEN_VariableCp_Pinch":
        # Variable-Cp(T) fouled counter-current shell-and-tube HEN
        b_tr = [(1.6, 3.4), (1.8, 3.8), (435.0, 520.0), (295.0, 335.0), (500.0, 920.0), (16.0, 40.0), (0.0001, 0.0008), (2100.0, 2800.0), (1900.0, 2600.0), (0.05, 0.24), (0.02, 0.16)]
        b_te = [(1.4, 3.8), (1.6, 4.1), (425.0, 540.0), (290.0, 342.0), (440.0, 1020.0), (14.0, 46.0), (0.00005, 0.0010), (2000.0, 2950.0), (1800.0, 2750.0), (0.04, 0.28), (0.01, 0.20)]
        coarse_fn, hf_fn, pi_fn, g_cols = _hen_coarse, _hen_hf, _hen_pi, [0, 1, 2, 3, 4, 5, 6]
    elif disc == "Stiff_Pyrolysis_Kinetics":
        # Multiscale stiff (>1e5) catalytic pyrolysis with autocatalytic cracking
        b_tr = [(0.04, 0.16), (4.1, 5.2), (0.12, 0.45), (0.015, 0.085), (0.05, 0.35), (3.5, 11.0), (0.8, 1.6)]
        b_te = [(0.03, 0.19), (4.0, 5.4), (0.10, 0.52), (0.010, 0.100), (0.03, 0.44), (3.0, 12.5), (0.7, 1.8)]
        coarse_fn, hf_fn, pi_fn, g_cols = _pyr_coarse, _pyr_hf, _pyr_pi, [0, 2, 3, 5, 6]
    elif disc == "MESH_Distillation_Duty":
        # Rigorous ternary C3/C4/C5 distillation with non-ideal Murphree tray efficiency
        b_tr = [(75.0, 170.0), (0.30, 0.48), (0.26, 0.42), (10.0, 18.0), (0.60, 1.05), (0.64, 0.90), (0.88, 0.96), (1.15, 1.45)]
        b_te = [(65.0, 195.0), (0.27, 0.51), (0.24, 0.45), (9.0, 20.0), (0.50, 1.10), (0.58, 0.94), (0.86, 0.97), (1.10, 1.55)]
        coarse_fn, hf_fn, pi_fn, g_cols = _mesh_coarse, _mesh_hf, _mesh_pi, [0, 1, 2, 3, 4, 6, 7]
    else:
        raise ValueError(disc)

    X_tr = _lhs_sample(rng, N_TRAIN, b_tr)
    X_ca = _lhs_sample(rng, N_CAL, b_tr)
    X_te = _lhs_sample(rng, N_TEST, b_te)

    # Enforce physical simplex feasibility on mixture mole fractions
    if disc == "PR_EOS_VLE_Flash":
        for X in (X_tr, X_ca, X_te):
            s6 = np.sum(X[:, :6], axis=1)
            over = s6 > 0.95
            if np.any(over):
                X[over, :6] *= (0.94 / s6[over, None])
    elif disc == "MESH_Distillation_Duty":
        for X in (X_tr, X_ca, X_te):
            s2 = X[:, 1] + X[:, 2]
            over = s2 > 0.92
            if np.any(over):
                X[over, 1:3] *= (0.90 / s2[over, None])

    out: Dict[str, Any] = {"disc": disc}
    for split, X in (("train", X_tr), ("cal", X_ca), ("test", X_te)):
        n = X.shape[0]
        y_c = np.zeros(n, dtype=np.float64)
        y_h = np.zeros(n, dtype=np.float64)
        pis: List[np.ndarray] = []
        grads: List[np.ndarray] = []
        for i in range(n):
            xi = X[i]
            yc = float(coarse_fn(xi))
            yh = float(hf_fn(xi))
            noise = float(np.exp(rng.normal(0.0, tol_s)))
            y_c[i] = max(yc, 1e-4)
            y_h[i] = max(yh * noise, 1e-4)
            pis.append(pi_fn(xi))
            grads.append(_coarse_log_grad(xi, coarse_fn, g_cols, yc))
        out[f"X_{split}"] = X
        out[f"X_pi_{split}"] = np.vstack(pis)
        out[f"G_{split}"] = np.vstack(grads)
        out[f"yc_{split}"] = y_c
        out[f"y_{split}"] = y_h
    return out


def generate_all_datasets() -> Dict[str, Any]:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    discs = list(DISCIPLINE_META.keys())
    tasks = [(d, 20262000 + i * 101) for i, d in enumerate(discs)]

    results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_build_one_discipline, tasks):
            results[res["disc"]] = res

    npz_path = DATA_DIR / "chem_6disc_datasets.npz"
    arrays: Dict[str, np.ndarray] = {}
    stats: Dict[str, Dict[str, Any]] = {}
    for d in discs:
        r = results[d]
        for k in (
            "X_train", "X_pi_train", "G_train", "yc_train", "y_train",
            "X_cal", "X_pi_cal", "G_cal", "yc_cal", "y_cal",
            "X_test", "X_pi_test", "G_test", "yc_test", "y_test",
        ):
            arrays[f"{d}__{k}"] = r[k]
        coarse_rel = float(np.mean(np.abs(r["yc_test"] - r["y_test"]) / np.maximum(np.abs(r["y_test"]), 1e-6)) * 100.0)
        stats[d] = {
            "direction": DISCIPLINE_META[d]["direction"],
            "n_train": int(r["y_train"].size),
            "n_cal": int(r["y_cal"].size),
            "n_test": int(r["y_test"].size),
            "y_test_mean": float(np.mean(r["y_test"])),
            "y_test_std": float(np.std(r["y_test"])),
            "coarse_test_mape_pct": coarse_rel,
        }
    np.savez_compressed(npz_path, **arrays)

    cons_ver = cp.verify_all_conservation_laws()
    manifest = {
        "benchmark": "BW-CHEM-PRISM-6Disc-NIST-v1",
        "elapsed_s": round(time.time() - t0, 2),
        "nist_species_constants": {
            sp_nm: {
                "Tc_K": float(cp.NIST_TC_K[i]),
                "Pc_bar": float(cp.NIST_PC_BAR[i]),
                "omega": float(cp.NIST_OMEGA[i]),
                "MW": float(cp.NIST_MW[i]),
            }
            for i, sp_nm in enumerate(cp.NIST_SPECIES)
        },
        "conservation_law_verification": cons_ver,
        "dataset_npz": {
            "file": "data/chem_6disc_datasets.npz",
            "bytes": int(npz_path.stat().st_size),
            "sha256": sha256_file(npz_path),
        },
        "disciplines": stats,
    }
    man_path = DATA_DIR / "manifest_chem_sha256.json"
    with man_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    m = generate_all_datasets()
    print(json.dumps({
        "elapsed_s": m["elapsed_s"],
        "npz_sha256": m["dataset_npz"]["sha256"][:16],
        "disciplines": {
            k: {"y_mean": round(v["y_test_mean"], 2), "y_std": round(v["y_test_std"], 2), "coarse_mape_pct": round(v["coarse_test_mape_pct"], 2)}
            for k, v in m["disciplines"].items()
        },
    }, indent=2))
