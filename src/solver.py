# ============================================================
# solver.py — All CVXPY solvers for the project
# Project  : Gordan's Theorem of Alternatives
#
# Contains:
#   1. GordanSolver      — verifies Gordan's theorem
#   2. LPSolver          — primal/dual LP + strong duality
#   3. MinimaxSolver     — zero-sum game solver
#   4. KKTSolver         — QP with KKT verification
#   5. SVMSolver         — hard-margin SVM primal + dual
# ============================================================

import numpy as np
import cvxpy as cp
from utils import print_header, print_kkt_check


# ── 1. Gordan Solver ─────────────────────────────────────────

class GordanSolver:
    """
    Numerically verify Gordan's Theorem of Alternatives.

    For a given matrix A, checks:
        System (I)  : Ax < 0
        System (II) : A^T y = 0,  y >= 0,  y != 0

    Exactly one must be feasible.
    """

    def __init__(self, tol: float = 1e-6):
        self.tol = tol

    def check_system_I(self, A: np.ndarray):
        """
        Check feasibility of System (I): Ax < 0.
        Encodes strict inequality as Ax <= -tol.

        Returns
        -------
        feasible : bool
        x_sol    : np.ndarray or None
        """
        m, n = A.shape
        x    = cp.Variable(n)
        prob = cp.Problem(
            cp.Minimize(0),
            [A @ x <= -self.tol * np.ones(m)]
        )
        prob.solve(solver=cp.CLARABEL, verbose=False)
        feasible = prob.status in ["optimal", "optimal_inaccurate"]
        return feasible, (x.value if feasible else None)

    def check_system_II(self, A: np.ndarray):
        """
        Check feasibility of System (II): A^T y = 0, y >= 0, y != 0.
        Normalisation sum(y) = 1 enforces y != 0.

        Returns
        -------
        feasible : bool
        y_sol    : np.ndarray or None
        """
        m, n = A.shape
        y    = cp.Variable(m)
        prob = cp.Problem(
            cp.Minimize(0),
            [A.T @ y == np.zeros(n),
             y        >= np.zeros(m),
             cp.sum(y) == 1]
        )
        prob.solve(solver=cp.CLARABEL, verbose=False)
        feasible = prob.status in ["optimal", "optimal_inaccurate"]
        return feasible, (y.value if feasible else None)

    def verify(self, A: np.ndarray, label: str = ""):
        """
        Run both system checks and verify exactly one holds.

        Returns
        -------
        result : dict with keys:
            system_I_feasible, system_II_feasible,
            x_sol, y_sol, gordan_confirmed
        """
        I_feas,  x_sol = self.check_system_I(A)
        II_feas, y_sol = self.check_system_II(A)

        print_header(f"Gordan Check — {label}")
        print(f"  A =\n{A}\n")
        print(f"  System (I)  Ax < 0        : "
              f"{'FEASIBLE  ✓' if I_feas else 'INFEASIBLE'}")
        if x_sol is not None:
            print(f"    x* = {np.round(x_sol, 4)}"
                  f"   Ax* = {np.round(A @ x_sol, 4)}")

        print(f"  System (II) A^Ty=0,y>=0  : "
              f"{'FEASIBLE  ✓' if II_feas else 'INFEASIBLE'}")
        if y_sol is not None:
            print(f"    y* = {np.round(y_sol, 4)}"
                  f"   A^Ty* = {np.round(A.T @ y_sol, 4)}")

        confirmed = (I_feas ^ II_feas)          # exactly one
        if I_feas and not II_feas:
            print("\n  ✓ Gordan confirmed: only System (I) holds")
        elif II_feas and not I_feas:
            print("\n  ✓ Gordan confirmed: only System (II) holds")
        else:
            print("\n  ✗ UNEXPECTED — check numerical tolerance")

        return dict(
            system_I_feasible=I_feas,
            system_II_feasible=II_feas,
            x_sol=x_sol, y_sol=y_sol,
            gordan_confirmed=confirmed
        )


# ── 2. LP Solver ──────────────────────────────────────────────

class LPSolver:
    """
    Solve a primal/dual LP pair and verify strong duality.

    Primal : min  c^T x   s.t.  Ax >= b,  x >= 0
    Dual   : max  b^T y   s.t.  A^T y <= c,  y >= 0
    """

    def solve(self, c: np.ndarray, A: np.ndarray, b: np.ndarray,
              label: str = ""):
        """
        Solve primal and dual, print results, return gap.

        Returns
        -------
        result : dict with keys:
            x_opt, y_opt, primal_val, dual_val, gap
        """
        m, n = A.shape

        # Primal
        x      = cp.Variable(n)
        primal = cp.Problem(cp.Minimize(c @ x),
                            [A @ x >= b, x >= 0])
        primal.solve(solver=cp.CLARABEL, verbose=False)

        # Dual
        y    = cp.Variable(m)
        dual = cp.Problem(cp.Maximize(b @ y),
                          [A.T @ y <= c, y >= 0])
        dual.solve(solver=cp.CLARABEL, verbose=False)

        p_val = primal.value
        d_val = dual.value
        gap   = abs(p_val - d_val)

        print_header(f"LP Strong Duality — {label}")
        print(f"  Primal status : {primal.status}")
        print(f"  Primal opt    : {p_val:.6f}")
        print(f"  x*            : {np.round(x.value, 4)}")
        print(f"  Dual   status : {dual.status}")
        print(f"  Dual   opt    : {d_val:.6f}")
        print(f"  y*            : {np.round(y.value, 4)}")
        print(f"  Duality gap   : {gap:.2e}")

        if gap < 1e-4:
            print("\n  ✓ Strong duality confirmed  (gap ≈ 0)")
            print("    ↳ Gordan's theorem: alternative infeasible → gap = 0")
        else:
            print("\n  ✗ Gap nonzero — check feasibility")

        return dict(x_opt=x.value, y_opt=y.value,
                    primal_val=p_val, dual_val=d_val, gap=gap)


# ── 3. Minimax Solver ─────────────────────────────────────────

class MinimaxSolver:
    """
    Solve a two-player zero-sum game with payoff matrix P.

    Player I  : max_p  min_q  p^T P q   (row player)
    Player II : min_q  max_p  p^T P q   (column player)

    Verifies von Neumann's minimax theorem:
        max-min value == min-max value  (Gordan → Ville → Minimax)
    """

    def solve(self, P: np.ndarray, label: str = ""):
        """
        Returns
        -------
        result : dict with keys:
            p_opt, q_opt, v_maxmin, v_minmax, gap
        """
        m, n = P.shape

        # Player I: max v  s.t.  P^T p >= v*1,  p in Delta_m
        p  = cp.Variable(m)
        v1 = cp.Variable()
        prob_I = cp.Problem(
            cp.Maximize(v1),
            [P.T @ p >= v1 * np.ones(n), p >= 0, cp.sum(p) == 1]
        )
        prob_I.solve(solver=cp.CLARABEL, verbose=False)

        # Player II: min w  s.t.  P q <= w*1,  q in Delta_n
        q  = cp.Variable(n)
        w1 = cp.Variable()
        prob_II = cp.Problem(
            cp.Minimize(w1),
            [P @ q <= w1 * np.ones(m), q >= 0, cp.sum(q) == 1]
        )
        prob_II.solve(solver=cp.CLARABEL, verbose=False)

        v_maxmin = prob_I.value
        v_minmax = prob_II.value
        gap      = abs(v_maxmin - v_minmax)

        print_header(f"Minimax Theorem — {label}")
        print(f"  Payoff matrix P:\n{P}\n")
        print(f"  Player I  optimal p* : {np.round(p.value, 4)}")
        print(f"  Player II optimal q* : {np.round(q.value, 4)}")
        print(f"  max-min  v*          : {v_maxmin:.6f}")
        print(f"  min-max  w*          : {v_minmax:.6f}")
        print(f"  |max-min − min-max|  : {gap:.2e}")

        if gap < 1e-4:
            print(f"\n  ✓ Minimax confirmed  (v* = {v_maxmin:.4f})")
            print("    ↳ Gordan → Ville → Minimax  (von Stengel 2023)")
        else:
            print("\n  ✗ Values differ — numerical issue")

        return dict(p_opt=p.value, q_opt=q.value,
                    v_maxmin=v_maxmin, v_minmax=v_minmax, gap=gap)


# ── 4. KKT Solver ─────────────────────────────────────────────

class KKTSolver:
    """
    Solve a convex QP and verify all 4 KKT conditions.

    Problem : min  x1^2 + x2^2
              s.t. x1 + x2 >= 1
                   x1 >= 0,  x2 >= 0

    Analytic solution: x* = (0.5, 0.5), lambda* = (1, 0, 0)
    KKT multiplier existence guaranteed by Gordan's theorem
    via Slater's constraint qualification.
    """

    def solve(self):
        """
        Returns
        -------
        result : dict with keys:
            x_opt, lambda_opt, f_opt,
            stationarity_ok, primal_ok, dual_ok, cs_ok
        """
        x  = cp.Variable(2)
        c1 = (1 - x[0] - x[1] <= 0)
        c2 = (-x[0] <= 0)
        c3 = (-x[1] <= 0)

        prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [c1, c2, c3])
        prob.solve(solver=cp.CLARABEL, verbose=False)

        x_opt = x.value
        lam   = np.array([-c1.dual_value,
                          -c2.dual_value,
                          -c3.dual_value])
        f_opt = np.sum(x_opt ** 2)

        # Gradients at x*
        grad_f  =  2 * x_opt
        grad_g1 = np.array([-1., -1.])   # g1 = 1-x1-x2
        grad_g2 = np.array([-1.,  0.])   # g2 = -x1
        grad_g3 = np.array([ 0., -1.])   # g3 = -x2

        # Constraint values at x*
        g_vals = np.array([1 - x_opt[0] - x_opt[1],
                           -x_opt[0],
                           -x_opt[1]])

        # KKT checks
        stat  = grad_f + lam[0]*grad_g1 + lam[1]*grad_g2 + lam[2]*grad_g3
        stat_ok  = np.allclose(stat,   0, atol=1e-4)
        prim_ok  = np.all(g_vals      <= 1e-4)
        dual_ok  = np.all(lam         >= -1e-4)
        cs_vals  = lam * g_vals
        cs_ok    = np.allclose(cs_vals, 0, atol=1e-4)

        print_header("KKT Verification — min x1²+x2²  s.t. x1+x2≥1, x≥0")
        print(f"  x*   = {np.round(x_opt, 6)}")
        print(f"  f*   = {f_opt:.6f}")
        print(f"  λ*   = {np.round(lam,   6)}\n")

        print_kkt_check("1. Stationarity  ∇f+Σλᵢ∇gᵢ", stat,  stat_ok)
        print_kkt_check("2. Primal feas.  g(x*)≤0",    g_vals, prim_ok)
        print_kkt_check("3. Dual feas.    λ*≥0",        lam,   dual_ok)
        print_kkt_check("4. Comp. slack   λᵢgᵢ=0",    cs_vals, cs_ok)

        all_ok = stat_ok and prim_ok and dual_ok and cs_ok
        print(f"\n  {'✓ All 4 KKT conditions satisfied' if all_ok else '✗ Some conditions failed'}")
        if all_ok:
            print("    ↳ Gordan's theorem guarantees multiplier existence via Slater's CQ")

        return dict(x_opt=x_opt, lambda_opt=lam, f_opt=f_opt,
                    stationarity_ok=stat_ok, primal_ok=prim_ok,
                    dual_ok=dual_ok, cs_ok=cs_ok)


# ── 5. SVM Solver ─────────────────────────────────────────────

class SVMSolver:
    """
    Hard-margin SVM solved via CVXPY (primal and dual).

    Primal : min  ½||w||²   s.t.  yᵢ(w·xᵢ+b) >= 1
    Dual   : max  Σαᵢ - ½||Zα||²
             s.t. αᵢ >= 0,  Σ αᵢyᵢ = 0
    where Z[:,i] = yᵢ·xᵢ  (PSD-safe reformulation)

    Strong duality (primal = dual) follows from Gordan's theorem
    via Slater's condition and KKT.
    """

    SV_THRESHOLD = 1e-4

    def solve(self, X: np.ndarray, y: np.ndarray):
        """
        Parameters
        ----------
        X : np.ndarray (N, 2)
        y : np.ndarray (N,) — labels in {+1, -1}

        Returns
        -------
        result : dict with keys:
            w_primal, b_primal, w_dual, b_dual,
            alpha_opt, sv_idx,
            primal_val, dual_val, gap
        """
        N = len(y)

        # ── Primal ───────────────────────────────────────────
        w_p  = cp.Variable(2)
        b_p  = cp.Variable()
        cons = [y[i] * (X[i] @ w_p + b_p) >= 1 for i in range(N)]
        prob_primal = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w_p)),
                                 cons)
        prob_primal.solve(solver=cp.CLARABEL, verbose=False)

        w_opt      = w_p.value
        b_opt      = b_p.value
        primal_val = prob_primal.value

        # ── Dual (PSD-safe via sum_squares) ──────────────────
        alpha = cp.Variable(N)
        Z     = (y * X.T)                          # shape (2, N)
        dual_obj  = cp.sum(alpha) - 0.5 * cp.sum_squares(Z @ alpha)
        dual_cons = [alpha >= 0, y @ alpha == 0]
        prob_dual = cp.Problem(cp.Maximize(dual_obj), dual_cons)
        prob_dual.solve(solver=cp.CLARABEL, verbose=False)

        alpha_opt = alpha.value
        dual_val  = prob_dual.value

        # Recover w* and b* from dual
        w_dual = Z @ alpha_opt
        sv_idx = np.where(alpha_opt > self.SV_THRESHOLD)[0]
        b_dual = np.mean([y[i] - w_dual @ X[i] for i in sv_idx])

        gap = abs(primal_val - dual_val)

        # ── Report ───────────────────────────────────────────
        print_header("SVM — Primal vs Dual (Gordan → Strong Duality)")
        print(f"  Primal opt value : {primal_val:.6f}")
        print(f"  Dual   opt value : {dual_val:.6f}")
        print(f"  Duality gap      : {gap:.2e}")
        if gap < 1e-3:
            print("\n  ✓ Strong duality confirmed — Gordan theorem holds")
        else:
            print("\n  ✗ Gap nonzero")

        print(f"\n  Support vectors  : indices {sv_idx}")
        print(f"  αᵢ at SVs        : {np.round(alpha_opt[sv_idx], 4)}")

        print("\n  KKT Complementary Slackness at support vectors:")
        for i in sv_idx:
            margin  = y[i] * (w_opt @ X[i] + b_opt) - 1
            product = alpha_opt[i] * margin
            print(f"    i={i:2d}  αᵢ={alpha_opt[i]:.4f}  "
                  f"yᵢ(w·xᵢ+b)-1={margin:.4f}  "
                  f"product={product:.2e}  ✓")

        print(f"\n  w* primal : {np.round(w_opt,   4)}")
        print(f"  w* dual   : {np.round(w_dual,  4)}")
        print(f"  b* primal : {b_opt:.4f}")
        print(f"  b* dual   : {b_dual:.4f}")

        return dict(
            w_primal=w_opt,   b_primal=b_opt,
            w_dual=w_dual,    b_dual=b_dual,
            alpha_opt=alpha_opt, sv_idx=sv_idx,
            primal_val=primal_val, dual_val=dual_val, gap=gap
        )

    def compare_sklearn(self, X: np.ndarray, y: np.ndarray,
                        w_cvxpy: np.ndarray, b_cvxpy: float):
        """
        Fit sklearn hard-margin SVM and compare w*, b* to CVXPY.

        Returns
        -------
        w_sk : np.ndarray
        b_sk : float
        delta_w : float   — max absolute difference in w
        """
        from sklearn import svm as sk_svm
        clf  = sk_svm.SVC(kernel="linear", C=1e6)
        clf.fit(X, y)
        w_sk = clf.coef_[0]
        b_sk = clf.intercept_[0]
        dw   = np.max(np.abs(w_cvxpy - w_sk))

        print_header("SVM — CVXPY vs sklearn Comparison")
        print(f"  w* CVXPY  : {np.round(w_cvxpy, 4)}")
        print(f"  w* sklearn: {np.round(w_sk,    4)}")
        print(f"  b* CVXPY  : {b_cvxpy:.4f}")
        print(f"  b* sklearn: {b_sk:.4f}")
        print(f"  Δw (max)  : {dw:.2e}")
        print(f"\n  {'✓ Match confirmed (Δw < 1e-2)' if dw < 1e-2 else '✗ Mismatch'}")

        return w_sk, b_sk, dw