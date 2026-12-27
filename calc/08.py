#!/usr/bin/env python3
"""MATH-08 Numerical & Algebraic Verification Script (Python standard library only).

Covers four self-contained verifications aligned with
book/08-convex-optimization-duality-and-curvature.md:
1. Ill-conditioned 2D quadratic bowl L(w1, w2) = 0.5 * (w1^2 + 50 * w2^2)
   (mu=1, L=50, kappa=50, 2/L=0.04) under four GD step sizes (0.01, optimal
   2/51, critical 0.04, divergent 0.041), plus Polyak heavy-ball and Nesterov
   accelerated gradient comparisons.
2. Linearly constrained quadratic programming (min 0.5 * ||w - c||^2 s.t.
   a^T w <= b): primal KKT solution, Lagrangian dual ascent verification,
   weak duality samples, complementary slackness, zero duality gap, plus a
   4-point 2D hard-margin SVM dual sparsity verification.
3. High-dimensional non-convex stationary point Hessian eigenvalue sign
   Monte Carlo (GOE symmetric random matrices via pure-Python Jacobi
   eigensolver) for d in {2, 5, 10, 20}, showing exponential collapse of local
   minima probability and strict saddle dominance.
4. L2 regularization (ridge regression / weight decay) spectral shift and
   condition-number improvement versus regularization bias trade-off.
"""

from __future__ import annotations

import math
import random
import statistics


# ---------------------------------------------------------------------------
# 1. Ill-Conditioned Quadratic Bowl: GD Stability, Optimal Step, Acceleration
# ---------------------------------------------------------------------------


def quadratic_loss(w1: float, w2: float, mu: float = 1.0, L: float = 50.0) -> float:
    """Evaluate L(w1, w2) = 0.5 * (mu * w1^2 + L * w2^2)."""
    return 0.5 * (mu * w1 * w1 + L * w2 * w2)


def run_gd_quadratic(
    eta: float,
    w0: tuple[float, float] = (4.0, 0.8),
    mu: float = 1.0,
    L: float = 50.0,
    max_steps: int = 2000,
    tol: float = 1e-6,
    explode_limit: float = 1e12,
) -> dict[str, object]:
    """Run deterministic gradient descent on L(w) = 0.5 * (mu*w1^2 + L*w2^2)."""
    w1, w2 = w0
    trace: list[tuple[int, float, float, float]] = [
        (0, w1, w2, quadratic_loss(w1, w2, mu, L))
    ]
    steps_to_tol: int | None = None
    diverged_step: int | None = None

    for k in range(1, max_steps + 1):
        g1, g2 = mu * w1, L * w2
        w1 = w1 - eta * g1
        w2 = w2 - eta * g2
        loss = quadratic_loss(w1, w2, mu, L)
        if k <= 40 or k in (50, 100, 200, 250, 500, 1000, max_steps):
            trace.append((k, w1, w2, loss))
        if steps_to_tol is None and loss <= tol:
            steps_to_tol = k
        if loss >= explode_limit:
            diverged_step = k
            break

    r1 = 1.0 - eta * mu
    r2 = 1.0 - eta * L
    rho = max(abs(r1), abs(r2))
    return {
        "eta": eta,
        "factor_w1": r1,
        "factor_w2": r2,
        "spectral_radius": rho,
        "loss_decay_bound": rho * rho,
        "steps_to_1e-6": steps_to_tol,
        "diverged_step": diverged_step,
        "final_step": trace[-1][0],
        "final_w": (trace[-1][1], trace[-1][2]),
        "final_loss": trace[-1][3],
        "trace": trace,
    }


def run_polyak_heavy_ball(
    w0: tuple[float, float] = (4.0, 0.8),
    mu: float = 1.0,
    L: float = 50.0,
    max_steps: int = 500,
    tol: float = 1e-6,
) -> dict[str, object]:
    """Run Polyak (1964) optimal heavy-ball momentum on quadratic bowl.

    Optimal parameters for quadratic with eigenvalues in [mu, L]:
      eta  = 4 / (sqrt(L) + sqrt(mu))^2
      beta = ((sqrt(L) - sqrt(mu)) / (sqrt(L) + sqrt(mu)))^2
    Asymptotic contraction factor: (sqrt(kappa) - 1) / (sqrt(kappa) + 1).
    """
    sqL, sqmu = math.sqrt(L), math.sqrt(mu)
    eta = 4.0 / ((sqL + sqmu) ** 2)
    beta = ((sqL - sqmu) / (sqL + sqmu)) ** 2
    w1, w2 = w0
    p1, p2 = w0
    steps_to_tol: int | None = None
    trace: list[tuple[int, float, float, float]] = [
        (0, w1, w2, quadratic_loss(w1, w2, mu, L))
    ]
    for k in range(1, max_steps + 1):
        g1, g2 = mu * w1, L * w2
        n1 = w1 - eta * g1 + beta * (w1 - p1)
        n2 = w2 - eta * g2 + beta * (w2 - p2)
        p1, p2 = w1, w2
        w1, w2 = n1, n2
        loss = quadratic_loss(w1, w2, mu, L)
        if k <= 40 or k in (50, 100):
            trace.append((k, w1, w2, loss))
        if steps_to_tol is None and loss <= tol:
            steps_to_tol = k
            break
    return {
        "eta": eta,
        "beta": beta,
        "asymptotic_rho": (sqL - sqmu) / (sqL + sqmu),
        "steps_to_1e-6": steps_to_tol,
        "final_loss": quadratic_loss(w1, w2, mu, L),
        "trace": trace,
    }


def run_nesterov_nag(
    w0: tuple[float, float] = (4.0, 0.8),
    mu: float = 1.0,
    L: float = 50.0,
    max_steps: int = 500,
    tol: float = 1e-6,
) -> dict[str, object]:
    """Run Nesterov Accelerated Gradient (strongly convex constant momentum).

    Parameters (Nesterov 2018, Scheme 2.2.22):
      eta  = 1 / L
      beta = (sqrt(kappa) - 1) / (sqrt(kappa) + 1)
    """
    kappa = L / mu
    eta = 1.0 / L
    beta = (math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)
    w1, w2 = w0
    y1, y2 = w0
    steps_to_tol: int | None = None
    trace: list[tuple[int, float, float, float]] = [
        (0, w1, w2, quadratic_loss(w1, w2, mu, L))
    ]
    for k in range(1, max_steps + 1):
        g1, g2 = mu * y1, L * y2
        n1 = y1 - eta * g1
        n2 = y2 - eta * g2
        y1 = n1 + beta * (n1 - w1)
        y2 = n2 + beta * (n2 - w2)
        w1, w2 = n1, n2
        loss = quadratic_loss(w1, w2, mu, L)
        if k <= 40 or k in (50, 100):
            trace.append((k, w1, w2, loss))
        if steps_to_tol is None and loss <= tol:
            steps_to_tol = k
            break
    return {
        "eta": eta,
        "beta": beta,
        "theory_loss_rate": 1.0 - 1.0 / math.sqrt(kappa),
        "steps_to_1e-6": steps_to_tol,
        "final_loss": quadratic_loss(w1, w2, mu, L),
        "trace": trace,
    }


def verify_ill_conditioned_quadratic() -> dict[str, object]:
    """Verify GD stability threshold 2/L, optimal step 2/(L+mu), and acceleration."""
    mu, L = 1.0, 50.0
    kappa = L / mu
    eta_opt = 2.0 / (L + mu)
    w0 = (4.0, 0.8)

    gd_cons = run_gd_quadratic(0.01, w0=w0, mu=mu, L=L, max_steps=1200)
    gd_invL = run_gd_quadratic(1.0 / L, w0=w0, mu=mu, L=L, max_steps=1000)
    gd_opt = run_gd_quadratic(eta_opt, w0=w0, mu=mu, L=L, max_steps=500)
    gd_crit = run_gd_quadratic(0.04, w0=w0, mu=mu, L=L, max_steps=200)
    gd_div = run_gd_quadratic(0.041, w0=w0, mu=mu, L=L, max_steps=200)
    hb = run_polyak_heavy_ball(w0=w0, mu=mu, L=L)
    nag = run_nesterov_nag(w0=w0, mu=mu, L=L)

    assert gd_cons["steps_to_1e-6"] is not None
    assert gd_opt["steps_to_1e-6"] is not None
    assert gd_opt["steps_to_1e-6"] < gd_cons["steps_to_1e-6"]
    assert gd_crit["steps_to_1e-6"] is None
    assert abs(gd_crit["final_loss"] - 16.0) < 1e-4
    assert gd_div["final_loss"] > 1e6
    assert abs(gd_opt["spectral_radius"] - (kappa - 1.0) / (kappa + 1.0)) < 1e-12
    assert nag["steps_to_1e-6"] < gd_opt["steps_to_1e-6"]
    assert hb["steps_to_1e-6"] < gd_opt["steps_to_1e-6"]

    return {
        "mu": mu,
        "L": L,
        "kappa": kappa,
        "w0": w0,
        "init_loss": quadratic_loss(w0[0], w0[1], mu, L),
        "eta_crit": 2.0 / L,
        "eta_opt": eta_opt,
        "gd_0.01": gd_cons,
        "gd_1/L": gd_invL,
        "gd_opt": gd_opt,
        "gd_0.04": gd_crit,
        "gd_0.041": gd_div,
        "heavy_ball": hb,
        "nesterov_nag": nag,
    }


# ---------------------------------------------------------------------------
# 2. Constrained QP: KKT Conditions, Lagrangian Duality, and Mini 2D SVM
# ---------------------------------------------------------------------------


def solve_halfspace_qp(
    c: tuple[float, float], a: tuple[float, float], b: float
) -> dict[str, object]:
    """Solve min 0.5 * ||w - c||_2^2  s.t.  a^T w <= b via KKT & Lagrangian dual.

    Lagrangian: L(w, lam) = 0.5*||w - c||^2 + lam*(a^T w - b), lam >= 0.
    Minimizer over w: w(lam) = c - lam * a.
    Dual function:    g(lam) = -0.5 * lam^2 * ||a||^2 + lam * (a^T c - b).
    Dual maximizer:   lam*   = max(0, (a^T c - b) / ||a||^2).
    """
    a_norm2 = a[0] * a[0] + a[1] * a[1]
    ac_minus_b = a[0] * c[0] + a[1] * c[1] - b
    lam_star = max(0.0, ac_minus_b / a_norm2)
    w_star = (c[0] - lam_star * a[0], c[1] - lam_star * a[1])

    def primal_obj(w: tuple[float, float]) -> float:
        return 0.5 * ((w[0] - c[0]) ** 2 + (w[1] - c[1]) ** 2)

    def dual_obj(lam: float) -> float:
        return -0.5 * lam * lam * a_norm2 + lam * ac_minus_b

    p_star = primal_obj(w_star)
    d_star = dual_obj(lam_star)
    gap = p_star - d_star

    # Check KKT four conditions
    slack = a[0] * w_star[0] + a[1] * w_star[1] - b
    comp_slack = lam_star * slack
    grad_f = (w_star[0] - c[0], w_star[1] - c[1])
    stat_res = math.hypot(grad_f[0] + lam_star * a[0], grad_f[1] + lam_star * a[1])

    # Verify dual projected gradient ascent converges to lam_star
    lam_num = 0.0
    step = 0.1  # < 2 / ||a||^2 = 0.4 for ||a||^2 = 5
    for _ in range(200):
        grad_g = -a_norm2 * lam_num + ac_minus_b
        lam_num = max(0.0, lam_num + step * grad_g)

    weak_samples = [(lv, dual_obj(lv), p_star - dual_obj(lv)) for lv in (0.0, 0.5, 1.0, 1.5, 2.0)]

    assert slack <= 1e-12
    assert lam_star >= -1e-12
    assert abs(comp_slack) <= 1e-12
    assert stat_res <= 1e-12
    assert abs(gap) <= 1e-12
    assert abs(lam_num - lam_star) <= 1e-10
    for _, gv, diff in weak_samples:
        assert gv <= p_star + 1e-12 and diff >= -1e-12

    return {
        "c": c,
        "a": a,
        "b": b,
        "active": ac_minus_b > 0.0,
        "lam_star": lam_star,
        "lam_dual_ascent": lam_num,
        "w_star": w_star,
        "grad_f_at_w_star": grad_f,
        "neg_grad_f": (-grad_f[0], -grad_f[1]),
        "slack": slack,
        "complementary_slackness": comp_slack,
        "stationarity_residual": stat_res,
        "p_star": p_star,
        "d_star": d_star,
        "duality_gap": gap,
        "weak_duality_samples": weak_samples,
    }


def verify_mini_svm_dual() -> dict[str, object]:
    """Verify hard-margin SVM Lagrangian dual and complementary slackness sparsity.

    4 labeled points in R^2:
      x1 = (1, 1),   y1 = +1  (support vector)
      x2 = (3, 3),   y2 = +1  (interior, alpha2* = 0)
      x3 = (-1, -1), y3 = -1  (support vector)
      x4 = (-3, -2), y4 = -1  (interior, alpha4* = 0)
    Dual: max_{alpha >= 0, sum y_i alpha_i = 0}
          sum alpha_i - 0.5 * sum_{i,j} alpha_i alpha_j y_i y_j (x_i^T x_j).
    """
    pts = [(1.0, 1.0), (3.0, 3.0), (-1.0, -1.0), (-3.0, -2.0)]
    ys = [1.0, 1.0, -1.0, -1.0]
    n = len(pts)

    # Gram matrix Q_ij = y_i y_j (x_i^T x_j)
    Q = [
        [ys[i] * ys[j] * (pts[i][0] * pts[j][0] + pts[i][1] * pts[j][1]) for j in range(n)]
        for i in range(n)
    ]

    # Projected gradient ascent on dual with constraint sum y_i alpha_i = 0, alpha_i >= 0
    # Use coordinate-wise SMO-style pairwise update for exact convergence.
    alpha = [0.0] * n
    for _ in range(500):
        for i in range(n):
            for j in range(i + 1, n):
                if ys[i] == ys[j]:
                    continue
                # Since y_i = -y_j, alpha_i - alpha_j stays invariant if we shift both by +delta
                # Wait: y_i * alpha_i + y_j * alpha_j = const => delta_j = -(y_i/y_j)*delta_i = +delta_i
                # Let alpha_i' = alpha_i + d, alpha_j' = alpha_j + d.
                # Dual objective derivative w.r.t. d:
                #   (1 - (Q alpha)_i) + (1 - (Q alpha)_j) - d * (Q_ii + Q_jj + 2 Q_ij) = 0
                qi = sum(Q[i][k] * alpha[k] for k in range(n))
                qj = sum(Q[j][k] * alpha[k] for k in range(n))
                denom = Q[i][i] + Q[j][j] + 2.0 * Q[i][j]
                if denom <= 1e-12:
                    continue
                d = ((1.0 - qi) + (1.0 - qj)) / denom
                d_min = max(-alpha[i], -alpha[j])
                if d < d_min:
                    d = d_min
                alpha[i] += d
                alpha[j] += d

    w = (
        sum(alpha[i] * ys[i] * pts[i][0] for i in range(n)),
        sum(alpha[i] * ys[i] * pts[i][1] for i in range(n)),
    )
    # Recover b from any support vector (alpha_i > 1e-6)
    sv_idx = [i for i in range(n) if alpha[i] > 1e-6]
    b_vals = [ys[i] - (w[0] * pts[i][0] + w[1] * pts[i][1]) for i in sv_idx]
    b = sum(b_vals) / len(b_vals)

    margins = [ys[i] * (w[0] * pts[i][0] + w[1] * pts[i][1] + b) for i in range(n)]
    comp = [alpha[i] * (1.0 - margins[i]) for i in range(n)]
    primal_val = 0.5 * (w[0] * w[0] + w[1] * w[1])
    dual_val = sum(alpha) - 0.5 * sum(
        alpha[i] * alpha[j] * Q[i][j] for i in range(n) for j in range(n)
    )
    gap = primal_val - dual_val

    assert abs(gap) < 1e-10
    assert all(m >= 1.0 - 1e-9 for m in margins)
    assert all(abs(c_val) < 1e-9 for c_val in comp)
    assert sv_idx == [0, 2]
    assert alpha[1] < 1e-9 and alpha[3] < 1e-9

    return {
        "alpha": alpha,
        "support_vectors": sv_idx,
        "w": w,
        "b": b,
        "geometric_margin": 1.0 / math.hypot(w[0], w[1]),
        "margins": margins,
        "complementary_slackness": comp,
        "primal_val": primal_val,
        "dual_val": dual_val,
        "duality_gap": gap,
    }


def verify_qp_kkt_and_duality() -> dict[str, object]:
    """Verify active QP, inactive QP, and 4-point SVM dual."""
    active = solve_halfspace_qp(c=(3.0, 2.0), a=(1.0, 2.0), b=2.0)
    inactive = solve_halfspace_qp(c=(0.5, 0.5), a=(1.0, 2.0), b=2.0)
    svm = verify_mini_svm_dual()
    return {"active_qp": active, "inactive_qp": inactive, "mini_svm": svm}


# ---------------------------------------------------------------------------
# 3. High-Dimensional Random Symmetric Hessian Eigenvalue Sign Monte Carlo
# ---------------------------------------------------------------------------


def jacobi_eigenvalues_symmetric(A: list[list[float]], tol: float = 1e-10, max_sweeps: int = 80) -> list[float]:
    """Compute all eigenvalues of a real symmetric matrix via cyclic Jacobi rotations."""
    n = len(A)
    M = [row[:] for row in A]
    for _ in range(max_sweeps):
        off_max = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = M[p][q]
                if abs(apq) > off_max:
                    off_max = abs(apq)
                if abs(apq) <= tol:
                    continue
                app = M[p][p]
                aqq = M[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                M[p][p] = app - t * apq
                M[q][q] = aqq + t * apq
                M[p][q] = 0.0
                M[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        mkp = M[k][p]
                        mkq = M[k][q]
                        M[k][p] = M[p][k] = c * mkp - s * mkq
                        M[k][q] = M[q][k] = s * mkp + c * mkq
        if off_max <= tol:
            break
    return sorted(M[i][i] for i in range(n))


def verify_high_dim_saddle_dominance(
    dims: tuple[int, ...] = (2, 5, 10, 20),
    n_trials: int = 2000,
    seed: int = 20261227,
) -> list[dict[str, object]]:
    """Monte Carlo of eigenvalue signs for GOE random symmetric Hessians.

    Generates H = (G + G^T) / sqrt(2*d) with i.i.d. N(0, 1) entries in G,
    matching the Gaussian Orthogonal Ensemble (GOE) used in random matrix
    analyses of high-dimensional non-convex critical points (Dauphin et al., 2014).
    """
    # Sanity check Jacobi solver against known analytic 2x2 matrix [[3, 1], [1, 3]] -> {2, 4}
    check_eigs = jacobi_eigenvalues_symmetric([[3.0, 1.0], [1.0, 3.0]])
    assert abs(check_eigs[0] - 2.0) < 1e-10 and abs(check_eigs[1] - 4.0) < 1e-10

    rng = random.Random(seed)
    results: list[dict[str, object]] = []
    for d in dims:
        n_min = 0
        n_max = 0
        n_saddle = 0
        neg_fracs: list[float] = []
        scale = 1.0 / math.sqrt(d)
        sqrt2 = math.sqrt(2.0)

        for _ in range(n_trials):
            H = [[0.0] * d for _ in range(d)]
            for i in range(d):
                H[i][i] = rng.gauss(0.0, sqrt2) * scale
                for j in range(i + 1, d):
                    v = rng.gauss(0.0, 1.0) * scale
                    H[i][j] = v
                    H[j][i] = v
            eigs = jacobi_eigenvalues_symmetric(H)
            neg_cnt = sum(1 for e in eigs if e < 0.0)
            pos_cnt = sum(1 for e in eigs if e > 0.0)
            neg_fracs.append(neg_cnt / d)
            if neg_cnt == 0 and pos_cnt == d:
                n_min += 1
            elif pos_cnt == 0 and neg_cnt == d:
                n_max += 1
            else:
                n_saddle += 1

        results.append(
            {
                "d": d,
                "trials": n_trials,
                "local_min_count": n_min,
                "local_min_rate": n_min / n_trials,
                "local_max_count": n_max,
                "local_max_rate": n_max / n_trials,
                "strict_saddle_count": n_saddle,
                "strict_saddle_rate": n_saddle / n_trials,
                "indep_coin_min_prob": 2.0 ** (-d),
                "mean_neg_frac": statistics.mean(neg_fracs),
                "std_neg_frac": statistics.pstdev(neg_fracs),
            }
        )
    return results


# ---------------------------------------------------------------------------
# 4. L2 Regularization (Ridge / Weight Decay) Condition Number Improvement
# ---------------------------------------------------------------------------


def verify_l2_regularization_conditioning() -> list[dict[str, object]]:
    """Compute exact condition number reduction and bias trade-off under L2 penalty.

    Unregularized Hessian: H_0 = diag(100.0, 10.0, 1.0, 0.01), kappa_0 = 10,000.
    True unregularized optimum: w_0* = (1.0, 1.0, 1.0, 1.0).
    With penalty (gamma / 2) * ||w||^2:
      H_gamma = H_0 + gamma * I,
      w_gamma*_i = (lambda_i / (lambda_i + gamma)) * w_0*_i.
    """
    eigs0 = [100.0, 10.0, 1.0, 0.01]
    w0_star = [1.0, 1.0, 1.0, 1.0]
    gammas = [0.0, 0.01, 0.1, 1.0, 10.0]
    rows: list[dict[str, object]] = []

    for g in gammas:
        L_g = max(eigs0) + g
        mu_g = min(eigs0) + g
        kappa_g = L_g / mu_g
        rho_g = (kappa_g - 1.0) / (kappa_g + 1.0)
        # Steps to reduce ||w_k - w*|| by 1e-3 (loss by 1e-6)
        steps_1e3 = math.ceil(math.log(1e-3) / math.log(rho_g))
        w_g = [lam / (lam + g) * w0_star[idx] for idx, lam in enumerate(eigs0)]
        bias_l2 = math.sqrt(sum((w_g[i] - w0_star[i]) ** 2 for i in range(len(eigs0))))
        rows.append(
            {
                "gamma": g,
                "mu": mu_g,
                "L": L_g,
                "kappa": kappa_g,
                "kappa_reduction": (max(eigs0) / min(eigs0)) / kappa_g,
                "opt_gd_rho": rho_g,
                "opt_gd_steps_1e-6_loss": steps_1e3,
                "w_star_gamma": w_g,
                "bias_l2": bias_l2,
            }
        )

    assert abs(rows[0]["kappa"] - 10000.0) < 1e-9
    assert abs(rows[3]["kappa"] - 100.0) < 1e-9  # (100+1)/(0.01+1) = 101/1.01 = 100.0 exact!
    return rows


# ---------------------------------------------------------------------------
# Main report
# ---------------------------------------------------------------------------


def main() -> None:
    print("=== 1. Ill-Conditioned Quadratic Bowl (mu=1, L=50, kappa=50) ===")
    q = verify_ill_conditioned_quadratic()
    print(f"w0 = {q['w0']}, L(w0) = {q['init_loss']:.4f}, 2/L = {q['eta_crit']:.4f}, eta* = 2/51 = {q['eta_opt']:.6f}")
    for key in ("gd_0.01", "gd_1/L", "gd_opt", "gd_0.04", "gd_0.041"):
        r = q[key]
        print(
            f"  {key:8s}: eta={r['eta']:.6f}, r1={r['factor_w1']:+.6f}, r2={r['factor_w2']:+.6f}, "
            f"rho={r['spectral_radius']:.6f}, steps_to_1e-6={r['steps_to_1e-6']}, "
            f"final(k={r['final_step']}) loss={r['final_loss']:.6e}"
        )
    print("  Early trajectory samples (k=0..8):")
    for key in ("gd_0.01", "gd_opt", "gd_0.04", "gd_0.041"):
        pts = [(k, round(w1, 4), round(w2, 4), round(loss, 6)) for k, w1, w2, loss in q[key]["trace"][:9]]
        print(f"    {key}: {pts}")
    hb = q["heavy_ball"]
    nag = q["nesterov_nag"]
    print(
        f"  Polyak HB : eta={hb['eta']:.6f}, beta={hb['beta']:.6f}, "
        f"asymp_rho={hb['asymptotic_rho']:.6f}, steps_to_1e-6={hb['steps_to_1e-6']}"
    )
    print(
        f"  Nesterov  : eta={nag['eta']:.6f}, beta={nag['beta']:.6f}, "
        f"theory_rate={nag['theory_loss_rate']:.6f}, steps_to_1e-6={nag['steps_to_1e-6']}"
    )

    print("\n=== 2. Constrained QP (KKT & Dual) and Mini 2D SVM ===")
    kkt = verify_qp_kkt_and_duality()
    for tag in ("active_qp", "inactive_qp"):
        r = kkt[tag]
        print(
            f"  {tag:11s}: c={r['c']}, w*={r['w_star']}, lam*={r['lam_star']:.6f} "
            f"(dual_ascent={r['lam_dual_ascent']:.6f}), slack={r['slack']:.6f}, "
            f"comp_slack={r['complementary_slackness']:.2e}, p*={r['p_star']:.6f}, "
            f"d*={r['d_star']:.6f}, gap={r['duality_gap']:.2e}"
        )
    print("  Weak duality samples (active_qp):", [(lv, round(gv, 4), round(df, 4)) for lv, gv, df in kkt["active_qp"]["weak_duality_samples"]])
    svm = kkt["mini_svm"]
    print(
        f"  mini_svm   : alpha={[round(v, 6) for v in svm['alpha']]}, SVs={svm['support_vectors']}, "
        f"w=({svm['w'][0]:.4f}, {svm['w'][1]:.4f}), b={svm['b']:.4f}, "
        f"geom_margin={svm['geometric_margin']:.6f}, primal={svm['primal_val']:.6f}, "
        f"dual={svm['dual_val']:.6f}, gap={svm['duality_gap']:.2e}"
    )

    print("\n=== 3. High-Dimensional Random Symmetric Hessian (GOE) Saddle Dominance ===")
    saddles = verify_high_dim_saddle_dominance()
    for s in saddles:
        print(
            f"  d={s['d']:2d} (N={s['trials']}): min={s['local_min_count']:4d} ({s['local_min_rate']:.4%}), "
            f"max={s['local_max_count']:4d} ({s['local_max_rate']:.4%}), "
            f"saddle={s['strict_saddle_count']:4d} ({s['strict_saddle_rate']:.4%}), "
            f"indep 2^-d={s['indep_coin_min_prob']:.4%}, "
            f"neg_frac={s['mean_neg_frac']:.4f} +/- {s['std_neg_frac']:.4f}"
        )

    print("\n=== 4. L2 Regularization (Ridge / Weight Decay) Conditioning vs Bias ===")
    l2_rows = verify_l2_regularization_conditioning()
    for r in l2_rows:
        print(
            f"  gamma={r['gamma']:5.2f}: mu={r['mu']:5.2f}, L={r['L']:6.2f}, "
            f"kappa={r['kappa']:9.2f} ({r['kappa_reduction']:7.2f}x better), "
            f"rho={r['opt_gd_rho']:.6f}, steps(1e-6)={r['opt_gd_steps_1e-6_loss']:5d}, "
            f"bias_l2={r['bias_l2']:.6f}"
        )


if __name__ == "__main__":
    main()
