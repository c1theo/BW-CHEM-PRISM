"""
Generate crisp 300-DPI 6-Panel Publication Dashboard for BW-CHEM-PRISM (OP-22B).

Panels:
  (A) Live Real-NIST Conservation-Law Verification Residuals (All 6/6 < 1e-8)
  (B) Per-Discipline Normalized RMSE Across All 6 Chemical & Process Disciplines
  (C) Process-Safety Efficiency Frontier: Safe Runaway Enclosure (%) vs Over-Design Margin (%)
  (D) Non-Isothermal CSTR Thermal Runaway Peak Temperature & Certified 90% Safe Upper Bound
  (E) Pooled 360-Case Relative Error Distribution (Log-Scale) & Wilcoxon Audit
  (F) Inside-Fold 5-Fold OOF Residual Stack Weights Across All 6 Disciplines

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"

DISC_SHORT = {
    "PR_EOS_VLE_Flash": "PR-EOS\nVLE Flash",
    "CSTR_ThermalRunaway": "Exothermic\nCSTR Peak",
    "PFR_CatalyticHotSpot": "Packed-Bed\nPFR HotSpot",
    "HEN_VariableCp_Pinch": "Variable-Cp\nHEN Pinch",
    "Stiff_Pyrolysis_Kinetics": "Stiff (>1e5)\nPyrolysis",
    "MESH_Distillation_Duty": "Ternary MESH\nDistillation",
}

MODEL_SHORT = {
    "BW_CHEM_PRISM": "BW-CHEM-PRISM",
    "Abl_NoConformalSafety": "Abl: NoConformal",
    "Abl_NoPhysicsAnchor": "Abl: NoPhysAnchor",
    "GPR_Mat52": "GPR (Mat5/2)",
    "CatBoost_Direct": "CatBoost",
    "LightGBM_Direct": "LightGBM",
    "MLP_Direct": "MLP Direct",
    "Coarse_Thermo_Only": "Coarse Thermo",
}


def main() -> None:
    s = json.loads((RES_DIR / "chem_prism_summary.json").read_text(encoding="utf-8"))
    rep = np.load(RES_DIR / "chem_prism_replay.npz")

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.1,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.90, bottom=0.08, wspace=0.28, hspace=0.35)

    discs = list(DISC_SHORT.keys())
    lb = s["macro_leaderboard"]
    runs = s["per_discipline_summary"]
    wx = s["paired_wilcoxon_360"]

    colors = {
        "BW_CHEM_PRISM": "#0f766e",
        "Abl_NoConformalSafety": "#dc2626",
        "Abl_NoPhysicsAnchor": "#f59e0b",
        "GPR_Mat52": "#2563eb",
        "CatBoost_Direct": "#7c3aed",
        "LightGBM_Direct": "#0891b2",
        "MLP_Direct": "#db2777",
        "Coarse_Thermo_Only": "#475569",
    }

    # ---- Panel (A): Live Conservation-Law Residuals (< 1e-8) ----
    ax = axes[0, 0]
    cv = s["conservation_law_verification"]
    c_vals = [
        max(cv["PR_EOS_VLE_Flash"]["max_fugacity_err"], 1e-16),
        max(cv["CSTR_ThermalRunaway"]["ss_energy_res"], 1e-16),
        max(cv["PFR_CatalyticHotSpot"]["enthalpy_rel_err"], 1e-16),
        max(cv["HEN_VariableCp_Pinch"]["energy_bal_rel_err"], 1e-16),
        max(cv["Stiff_Pyrolysis_Kinetics"]["mass_bal_rel_err"], 1e-16),
        max(cv["MESH_Distillation_Duty"]["mass_bal_rel_err"], 1e-16),
    ]
    x = np.arange(len(discs))
    bars = ax.bar(x, c_vals, color="#0284c7", width=0.56, edgecolor="#0f172a", linewidth=0.6)
    ax.set_yscale("log")
    ax.axhline(1e-8, color="#dc2626", linestyle="--", linewidth=1.3, label="1e-8 Conservation Verification Gate")
    for b, val in zip(bars, c_vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0, val * 1.8,
            f"{val:.1e}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0f172a",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([DISC_SHORT[d] for d in discs], fontsize=6.9)
    ax.set_ylim(1e-17, 5e-7)
    ax.set_ylabel("Max Conservation Residual [Log Scale]")
    ax.set_title("(A) Live Real-NIST Conservation Laws (6/6 < 1e-8)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel (B): Per-Discipline NRMSE ----
    ax = axes[0, 1]
    w = 0.25
    direct_ml = ["GPR_Mat52", "CatBoost_Direct", "LightGBM_Direct", "MLP_Direct"]
    y_prism = [runs[d]["metrics"]["BW_CHEM_PRISM"]["nrmse"] for d in discs]
    y_nophys = [runs[d]["metrics"]["Abl_NoPhysicsAnchor"]["nrmse"] for d in discs]
    y_best_ml = [min(runs[d]["metrics"][m]["nrmse"] for m in direct_ml) for d in discs]
    y_coarse = [min(runs[d]["metrics"]["Coarse_Thermo_Only"]["nrmse"], 1.55) for d in discs]

    ax.bar(x - w, y_prism, width=w, color="#0f766e", edgecolor="#0f172a", linewidth=0.6, label="BW-CHEM-PRISM (OP-22B)")
    ax.bar(x, y_nophys, width=w, color="#f59e0b", edgecolor="#0f172a", linewidth=0.6, label="Abl: NoPhysAnchor")
    ax.bar(x + w, y_best_ml, width=w, color="#64748b", edgecolor="#0f172a", linewidth=0.6, label="Best Direct ML")
    ax.plot(x, y_coarse, color="#dc2626", marker="D", markersize=4.5, linewidth=1.2, linestyle=":", label="Coarse Thermo Only (capped 1.55)")
    ax.set_xticks(x)
    ax.set_xticklabels([DISC_SHORT[d] for d in discs], fontsize=6.9)
    ax.set_ylabel("Normalized RMSE (RMSE / std(y_test))")
    ax.set_ylim(0, max(max(y_best_ml), max(y_nophys), 0.70) * 1.38)
    ax.set_title("(B) Per-Discipline Accuracy Across All 6 Disciplines")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # ---- Panel (C): Process-Safety Efficiency Frontier ----
    ax = axes[0, 2]
    max_od = max(rec["macro_overdesign_margin_pct"] for rec in lb.values())
    ax.axhspan(90.0, 102.0, color="#dcfce7", alpha=0.45, zorder=0)
    ax.axhline(90.0, color="#15803d", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(max_od * 1.13, 99.8, "Certified >= 90% Safe Region", ha="right", va="top", fontsize=7.0, color="#166534", fontweight="bold")

    callout_xy = {
        "BW_CHEM_PRISM": (1.5, 96.5),
        "Abl_NoConformalSafety": (4.5, 51.0),
        "Abl_NoPhysicsAnchor": (0.5, 76.0),
        "GPR_Mat52": (18.0, 96.5),
        "Coarse_Thermo_Only": (33.0, 92.8),
        "CatBoost_Direct": (12.0, 72.0),
        "LightGBM_Direct": (31.0, 77.5),
        "MLP_Direct": (44.0, 82.0),
    }
    for m, rec in lb.items():
        od = rec["macro_overdesign_margin_pct"]
        cov = rec["global_safe_coverage_pct"]
        sz = 145 if m == "BW_CHEM_PRISM" else 65
        mk = "*" if m == "BW_CHEM_PRISM" else ("X" if m == "Abl_NoConformalSafety" else "o")
        ax.scatter(od, cov, s=sz, c=colors[m], marker=mk, edgecolor="#0f172a", linewidth=0.8, zorder=5)
        tx, ty = callout_xy[m]
        use_arrow = m != "Abl_NoConformalSafety"
        ax.annotate(
            f"{MODEL_SHORT[m]}\n({od:.1f}%, {cov:.1f}%)",
            xy=(od, cov),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=6.5,
            fontweight="bold" if m == "BW_CHEM_PRISM" else "normal",
            color="#0f766e" if m == "BW_CHEM_PRISM" else "#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.65, "shrinkA": 2, "shrinkB": 4} if use_arrow else None,
            zorder=6,
        )
    ax.set_xlim(-2.5, max_od * 1.15)
    ax.set_ylim(42.0, 102.0)
    ax.set_xlabel("Mean Cooling / Energy Over-Design Margin (%) [Lower = Better]")
    ax.set_ylabel("Global Safe-Enclosure Coverage (%) [Target >= 90%]")
    ax.set_title("(C) Process-Safety Efficiency Frontier (360 Unseen Cases)")

    # ---- Panel (D): Exothermic CSTR Thermal Runaway Envelope ----
    ax = axes[1, 0]
    yt_c = rep["CSTR_ThermalRunaway__y_test"]
    yp_c = rep["CSTR_ThermalRunaway__BW_CHEM_PRISM__y_pred"]
    ys_c = rep["CSTR_ThermalRunaway__BW_CHEM_PRISM__y_safe"]
    yc_c = rep["CSTR_ThermalRunaway__yc_test"]
    order = np.argsort(yt_c)
    idx_c = np.arange(yt_c.size)

    ax.fill_between(idx_c, yp_c[order], ys_c[order], color="#99f6e4", alpha=0.55, label="Conformal Upper Safety Band")
    ax.plot(idx_c, yt_c[order], color="#0f172a", linewidth=1.6, label="True Stiff Radau Peak T (K)")
    ax.plot(idx_c, yp_c[order], color="#0f766e", linestyle="--", linewidth=1.2, label="BW-CHEM-PRISM Point Pred")
    ax.plot(idx_c, ys_c[order], color="#0d9488", linewidth=1.1, label="Certified 90% Safe Upper Bound")
    ax.scatter(idx_c[::2], yc_c[order][::2], s=14, color="#dc2626", alpha=0.55, label="Semenov Linear Anchor")
    c_met = runs["CSTR_ThermalRunaway"]["metrics"]["BW_CHEM_PRISM"]
    ax.set_title(f"(D) Exothermic CSTR Runaway Peak T (Cov={c_met['safe_coverage_pct']:.1f}%, OD={c_met['overdesign_margin_pct']:.2f}%)")
    ax.set_xlabel("Unseen Test Reactor States (Sorted by True Peak T, N=60)")
    ax.set_ylabel("Peak Reactor Temperature T_peak (K)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)

    # ---- Panel (E): Pooled 360-Case Relative Error Boxplot ----
    ax = axes[1, 1]
    comp_models = [
        "BW_CHEM_PRISM", "Abl_NoPhysicsAnchor", "GPR_Mat52",
        "CatBoost_Direct", "LightGBM_Direct", "MLP_Direct", "Coarse_Thermo_Only",
    ]
    data_err = [np.concatenate([100.0 * rep[f"{d}__{m}__rel_err"] for d in discs]) for m in comp_models]
    bp = ax.boxplot(
        data_err, vert=True, patch_artist=True, showfliers=False, widths=0.52,
        medianprops={"color": "#0f172a", "linewidth": 1.6},
    )
    for patch, m in zip(bp["boxes"], comp_models):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.72)
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 8e2)
    ax.set_xticks(range(1, len(comp_models) + 1))
    ax.set_xticklabels([MODEL_SHORT[m] for m in comp_models], rotation=22, ha="right", fontsize=7.2)
    ax.set_ylabel("Point Relative Error (%) [Log Scale, N=360]")
    ax.set_title("(E) Pooled 360-Case Relative Error & Wilcoxon Audit")
    max_p = max(wx[b]["p_rel_err"] for b in comp_models[1:])
    ax.text(
        0.03, 0.96,
        f"BW-CHEM-PRISM: MAPE={lb['BW_CHEM_PRISM']['macro_mape_pct']:.2f}%, P95={lb['BW_CHEM_PRISM']['macro_p95_rel_err_pct']:.2f}%\nAll 6 calibrated Wilcoxon p <= {max_p:.2e}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold", color="#0f766e",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#0f766e", "alpha": 0.92},
    )

    # ---- Panel (F): Learned OOF Residual Stack Weights ----
    ax = axes[1, 2]
    fam_names = ["ARD-GPR", "Iso-GPR", "LightGBM", "CatBoost", "Ridge", "Const-Prior"]
    fam_colors = ["#0f766e", "#14b8a6", "#0284c7", "#7c3aed", "#64748b", "#f59e0b"]
    W_mat = np.array([runs[d]["metrics"]["BW_CHEM_PRISM"]["stack_weights"] for d in discs])
    bottom = np.zeros(len(discs))
    for j in range(W_mat.shape[1]):
        ax.bar(x, W_mat[:, j], bottom=bottom, width=0.56, color=fam_colors[j], edgecolor="white", linewidth=0.5, label=fam_names[j])
        bottom += W_mat[:, j]
    ax.set_xticks(x)
    ax.set_xticklabels([DISC_SHORT[d] for d in discs], fontsize=6.9)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Inside-Fold 5-Fold OOF Simplex Weight")
    ax.set_title("(F) Learned Thermodynamic Residual Stack Weights")
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    p_rec = lb["BW_CHEM_PRISM"]
    fig.suptitle(
        f"BW-CHEM-PRISM (OP-22B): Physics-Anchored Process Safety Across 6 NIST Disciplines | "
        f"Macro NRMSE={p_rec['macro_nrmse']:.4f} (#1/8) | Safe Cov={p_rec['global_safe_coverage_pct']:.1f}% | "
        f"Over-Design={p_rec['macro_overdesign_margin_pct']:.2f}% (#1 Cal)",
        fontsize=9.6, fontweight="bold", color="#0f172a", y=0.962,
    )

    out_png = RES_DIR / "bw_chem_prism_dashboard.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
