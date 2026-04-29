# ============================================================
# main.py — Project entry point
# Project : Gordan's Theorem of Alternatives
#
# Run from the src/ directory:
#     python main.py
#
# Or from the project root:
#     python src/main.py
#
# Outputs:
#     results/plots/lp_duality.png
#     results/plots/kkt_verification.png
#     results/plots/svm_gordan.png
#     results/outputs/summary.txt
# ============================================================

import os
import sys
import numpy as np

# ── Path setup: allow imports from src/ regardless of CWD ──
SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(SRC_DIR)
DATA_PATH   = os.path.join(ROOT_DIR, "data",    "sample_data.csv")
PLOTS_DIR   = os.path.join(ROOT_DIR, "results", "plots")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "results", "outputs")
sys.path.insert(0, SRC_DIR)

from utils  import (ensure_dirs, load_data, build_gordan_matrix,
                    plot_svm, plot_lp_feasible_region, setup_plot_style)
from solver import (GordanSolver, LPSolver, MinimaxSolver,
                    KKTSolver, SVMSolver)


# ── Setup ────────────────────────────────────────────────────

ensure_dirs(PLOTS_DIR, OUTPUTS_DIR)
setup_plot_style()
results = {}          # collect every result dict for final summary


# ============================================================
# STEP 1 — Gordan's Theorem: numerical verification
# ============================================================

print("\n" + "█" * 60)
print("  STEP 1 — Gordan's Theorem of Alternatives")
print("█" * 60)

gordan   = GordanSolver(tol=1e-6)
matrices = ["system_I_feasible", "system_II_feasible", "random"]

gordan_results = []
for kind in matrices:
    A, label = build_gordan_matrix(kind)
    res      = gordan.verify(A, label=label)
    gordan_results.append(res)

results["gordan"] = gordan_results
all_confirmed     = all(r["gordan_confirmed"] for r in gordan_results)
print(f"\n  ✓ All 3 Gordan checks passed: {all_confirmed}")


# ============================================================
# STEP 2 — LP Strong Duality
# ============================================================

print("\n" + "█" * 60)
print("  STEP 2 — LP Strong Duality via Gordan")
print("█" * 60)

# Primal: min  -x1 - 2x2
#         s.t.  x1 + x2 <= 4   (as -x1-x2 >= -4)
#               x1       <= 3   (as -x1    >= -3)
#               x1, x2 >= 0
c_lp = np.array([-1.0, -2.0])
A_lp = np.array([[-1.0, -1.0],
                 [-1.0,  0.0]])
b_lp = np.array([-4.0, -3.0])

lp_solver      = LPSolver()
lp_res         = lp_solver.solve(c_lp, A_lp, b_lp,
                                 label="min -x1-2x2  s.t. x1+x2<=4, x1<=3")
results["lp"]  = lp_res

# Plot
plot_lp_feasible_region(
    c=c_lp, A=A_lp, b=b_lp,
    x_opt=lp_res["x_opt"],
    save_path=os.path.join(PLOTS_DIR, "lp_duality.png")
)


# ============================================================
# STEP 3 — Minimax Theorem (Zero-Sum Games)
# ============================================================

print("\n" + "█" * 60)
print("  STEP 3 — Minimax Theorem via Gordan")
print("█" * 60)

minimax = MinimaxSolver()

# Rock-Paper-Scissors
P_rps = np.array([
    [ 0,  1, -1],
    [-1,  0,  1],
    [ 1, -1,  0],
], dtype=float)
rps_res = minimax.solve(P_rps, label="Rock-Paper-Scissors (expect v*=0)")

# Asymmetric 2x2
P_asym  = np.array([[3., -1.], [-2., 4.]])
asym_res = minimax.solve(P_asym, label="Asymmetric 2x2 game")

results["minimax"] = [rps_res, asym_res]


# ============================================================
# STEP 4 — KKT Conditions
# ============================================================

print("\n" + "█" * 60)
print("  STEP 4 — KKT Conditions via Gordan")
print("█" * 60)

import matplotlib.pyplot as plt

kkt_solver = KKTSolver()
kkt_res    = kkt_solver.solve()
results["kkt"] = kkt_res

# KKT plot
x_opt_kkt = kkt_res["x_opt"]
lam_kkt   = kkt_res["lambda_opt"]

x1g = np.linspace(0, 1.4, 300)
x2g = np.linspace(0, 1.4, 300)
X1, X2 = np.meshgrid(x1g, x2g)
F = X1**2 + X2**2

feas = (X1 + X2 >= 1) & (X1 >= 0) & (X2 >= 0)

fig, ax = plt.subplots(figsize=(5, 5))
ax.contourf(X1, X2, np.where(feas, F, np.nan),
            levels=20, cmap="Blues", alpha=0.4)
ax.contour(X1, X2, F,
           levels=[0.1, 0.2, 0.3, 0.5, 0.8, 1.2],
           colors="#534AB7", linewidths=0.8, alpha=0.6)
ax.plot(x1g, 1 - x1g, "--", color="#D85A30",
        lw=1.5, label=r"$x_1+x_2=1$ (active)")
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(0, color="gray", lw=0.8)
ax.scatter(*x_opt_kkt, s=100, color="#D85A30", zorder=5)
ax.annotate(r"$x^*=(0.5,\ 0.5)$",
            xy=x_opt_kkt, xytext=(0.65, 0.72), fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=0.8))
grad_f = 2 * x_opt_kkt
ax.annotate("", xy=x_opt_kkt + 0.22 * grad_f / np.linalg.norm(grad_f),
            xytext=x_opt_kkt,
            arrowprops=dict(arrowstyle="->", color="#534AB7", lw=1.5))
ax.text(0.63, 0.44, r"$\nabla f$", color="#534AB7", fontsize=10)
ax.set_xlim(-0.05, 1.4); ax.set_ylim(-0.05, 1.4)
ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
ax.set_title("KKT point: min $x_1^2+x_2^2$  s.t. $x_1+x_2 \geq 1$\n"
             "Gordan's theorem guarantees multiplier existence", fontsize=10)
ax.legend(fontsize=8)
plt.tight_layout()
kkt_plot_path = os.path.join(PLOTS_DIR, "kkt_verification.png")
plt.savefig(kkt_plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  Plot saved → {kkt_plot_path}")


# ============================================================
# STEP 5 — Hard-Margin SVM
# ============================================================

print("\n" + "█" * 60)
print("  STEP 5 — Hard-Margin SVM via Gordan → KKT")
print("█" * 60)

# Load dataset
X_data, y_data = load_data(DATA_PATH)
print(f"  Dataset loaded: {X_data.shape[0]} points from {DATA_PATH}")

svm_solver = SVMSolver()
svm_res    = svm_solver.solve(X_data, y_data)

# Compare against sklearn
w_sk, b_sk, delta_w = svm_solver.compare_sklearn(
    X_data, y_data,
    w_cvxpy=svm_res["w_primal"],
    b_cvxpy=svm_res["b_primal"]
)
results["svm"] = {**svm_res, "w_sklearn": w_sk,
                  "b_sklearn": b_sk, "delta_w": delta_w}

# SVM plot
svm_plot_path = os.path.join(PLOTS_DIR, "svm_gordan.png")
plot_svm(
    X=X_data, y=y_data,
    w=svm_res["w_primal"],
    b=svm_res["b_primal"],
    sv_idx=svm_res["sv_idx"],
    save_path=svm_plot_path,
    title="Hard-margin SVM: Gordan → KKT → Maximum-Margin Hyperplane\n"
          "Circled = support vectors (KKT complementary slackness)"
)


# ============================================================
# FINAL SUMMARY — write to results/outputs/summary.txt
# ============================================================

summary_lines = [
    "=" * 60,
    "  GORDAN'S THEOREM OF ALTERNATIVES — PROJECT SUMMARY",
    "=" * 60,
    "",
    "  Chain: Gordan → Farkas → LP Duality → Minimax → KKT → SVM",
    "",
    f"  1. Gordan verification (3 matrices)",
    f"     All confirmed     : {all_confirmed}",
    "",
    f"  2. LP strong duality",
    f"     Primal opt        : {lp_res['primal_val']:.6f}",
    f"     Dual   opt        : {lp_res['dual_val']:.6f}",
    f"     Duality gap       : {lp_res['gap']:.2e}",
    f"     Confirmed         : {lp_res['gap'] < 1e-4}",
    "",
    f"  3. Minimax theorem — Rock-Paper-Scissors",
    f"     max-min v*        : {rps_res['v_maxmin']:.6f}",
    f"     min-max w*        : {rps_res['v_minmax']:.6f}",
    f"     Gap               : {rps_res['gap']:.2e}",
    "",
    f"  4. Minimax theorem — Asymmetric 2x2 game",
    f"     max-min v*        : {asym_res['v_maxmin']:.6f}",
    f"     min-max w*        : {asym_res['v_minmax']:.6f}",
    f"     Gap               : {asym_res['gap']:.2e}",
    "",
    f"  5. KKT conditions (QP)",
    f"     x*                : {np.round(kkt_res['x_opt'], 4)}",
    f"     λ*                : {np.round(kkt_res['lambda_opt'], 4)}",
    f"     Stationarity      : {kkt_res['stationarity_ok']}",
    f"     Primal feas.      : {kkt_res['primal_ok']}",
    f"     Dual feas.        : {kkt_res['dual_ok']}",
    f"     Comp. slackness   : {kkt_res['cs_ok']}",
    "",
    f"  6. Hard-margin SVM",
    f"     Primal opt        : {svm_res['primal_val']:.6f}",
    f"     Dual   opt        : {svm_res['dual_val']:.6f}",
    f"     Duality gap       : {svm_res['gap']:.2e}",
    f"     w* CVXPY          : {np.round(svm_res['w_primal'], 4)}",
    f"     w* sklearn        : {np.round(w_sk, 4)}",
    f"     Δw (max)          : {delta_w:.2e}",
    "",
    "  Saved figures:",
    f"     results/plots/lp_duality.png",
    f"     results/plots/kkt_verification.png",
    f"     results/plots/svm_gordan.png",
    "",
    "=" * 60,
    "  All results trace back to Gordan's Theorem (1873).",
    "=" * 60,
]

summary_path = os.path.join(OUTPUTS_DIR, "summary.txt")
with open(summary_path, "w") as f:
    f.write("\n".join(summary_lines))

print("\n" + "\n".join(summary_lines))
print(f"\n  Summary saved → {summary_path}")
print("\n  ✓ main.py complete. All steps done.")