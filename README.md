# Gordan's Theorem of Alternatives
### Advanced Nonlinear Optimization — Course Project

> *"Gordan's Theorem (1873) is the foundational existence result underlying  
> LP strong duality, the minimax theorem, KKT optimality conditions,  
> and the hard-margin SVM — verified numerically at each step."*

---

## Theoretical Chain

```
Gordan's Theorem  →  Farkas' Lemma  →  LP Strong Duality
      →  Minimax Theorem  →  KKT Conditions  →  Hard-Margin SVM
```

Every result in this project traces back to one theorem stated in 1873.

---

## Project Structure

```
gordans-theorem-project/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── sample_data.csv          # 2D linearly separable dataset (N=20)
│
├── notebooks/
│   └── gordan_theorem.ipynb     # Main Colab notebook (all 8 cells)
│
├── src/
│   ├── main.py                  # Entry point — runs all 5 steps
│   ├── solver.py                # GordanSolver, LPSolver, MinimaxSolver,
│   │                            # KKTSolver, SVMSolver
│   └── utils.py                 # Data loading, plotting, print helpers
│
├── results/
│   ├── plots/
│   │   ├── lp_duality.png
│   │   ├── kkt_verification.png
│   │   └── svm_gordan.png
│   └── outputs/
│       └── summary.txt
│
└── docs/
    └── report.pdf
```

---

## Theorem Statement

**Gordan's Theorem (1873):** Let $A \in \mathbb{R}^{m \times n}$.  
Exactly one of the following two systems has a solution:

$$\text{(I)} \quad Ax < 0$$

$$\text{(II)} \quad A^\top y = 0, \quad y \geq 0, \quad y \neq 0$$

---

## What This Project Demonstrates

| Step | Result | Method | Key Output |
|------|--------|--------|------------|
| 1 | Gordan's theorem | CVXPY feasibility | Exactly one system holds (3 matrices) |
| 2 | LP strong duality | Primal + dual LP | Duality gap ≈ 0 |
| 3 | Minimax theorem | Zero-sum game LP | max-min = min-max (RPS + asymmetric) |
| 4 | KKT conditions | Convex QP | All 4 conditions verified numerically |
| 5 | Hard-margin SVM | CVXPY + sklearn | Primal = Dual, w* matches sklearn |

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/himanshu-787/gordans-theorem-project.git
cd gordans-theorem-project
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run all steps

```bash
python src/main.py
```

This will:
- Verify Gordan's theorem on 3 matrices
- Solve primal/dual LP and confirm zero duality gap
- Solve Rock-Paper-Scissors and asymmetric zero-sum games
- Verify all 4 KKT conditions on a convex QP
- Train a hard-margin SVM (CVXPY primal + dual) and compare to sklearn
- Save all plots to `results/plots/`
- Save summary to `results/outputs/summary.txt`

### 4. Open the notebook (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshu-787/gordans-theorem-project/blob/main/notebooks/gordan_theorem.ipynb)

---

## Key Results

### Gordan's Theorem — Numerical Verification
For each matrix A, exactly one system is feasible — confirming the theorem computationally using CVXPY.

### LP Strong Duality
```
Primal opt  : -5.000000
Dual   opt  : -5.000000
Duality gap :  2.34e-08   ✓
```

### Minimax Theorem — Rock-Paper-Scissors
```
Optimal p*  = [0.333, 0.333, 0.333]
Optimal q*  = [0.333, 0.333, 0.333]
Game value  = 0.0000   ✓  (max-min = min-max)
```

### KKT Conditions
```
x*  = [0.5, 0.5],   f* = 0.5,   λ* = [1., 0., 0.]
1. Stationarity     ✓
2. Primal feas.     ✓
3. Dual feas.       ✓
4. Comp. slackness  ✓
```

### Hard-Margin SVM
```
Primal opt  :  0.3125
Dual   opt  :  0.3125
Gap         :  3.45e-09   ✓
w* CVXPY    ≈  w* sklearn (Δw < 1e-3)
```

---

## References

1. Gordan, P. (1873). Über die Auflösung linearer Gleichungen mit reellen Coefficienten.
2. von Stengel, B. (2023). Zero-Sum Games and Linear Programming Duality. [arXiv:2205.11196](https://arxiv.org/abs/2205.11196)
3. Nesterov, Y. (2026). Theorem of Alternative for Extended Homogeneous Linear Systems and its Application in Conic Optimization. [arXiv:2603.21500](https://arxiv.org/abs/2603.21500)
4. Upadhyay, B.B. & Ghosh, A. (2023). Constraint qualifications and optimality conditions on Hadamard manifolds. *J. Optim. Theory Appl.*
5. Upadhyay, B.B. & Ghosh, A. (2024). Nonsmooth multiobjective semi-infinite programming with switching constraints. *Optimization.*

---

## Connection to Current Research

This project's classical proof is the root of recent work by  
**Upadhyay & Ghosh (2022–2025)**, who extend Gordan-type alternatives  
to nonsmooth multiobjective problems on **Hadamard manifolds** using  
convexificators — replacing standard gradients with generalised  
subdifferentials while preserving the alternative structure.

---

## Author

**Course:** Advanced Nonlinear Optimization  
**Topic:** Gordan's Theorem of Alternatives  
**Institute:** IIT (Indian Institute of Technology)