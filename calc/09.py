#!/usr/bin/env python3
"""MATH-09 Numerical & Algebraic Verification Script (Python standard library only).

Covers five self-contained verifications aligned with
book/09-fixed-points-and-contraction-mapping.md:
1. 1D fixed-point iterations: f1(x) = cos(x) (Dottie number, contractive),
   g1(x) = 0.6x + 0.4 (contractive) vs. f2(x) = 1.2x - 0.2 (divergent),
   and Newton's method for sqrt(2) (quadratic convergence).
2. PageRank (d = 0.85) on a 4-node directed graph: exact l1 contraction ratio,
   40-step trajectory vs. 0.85^k envelope, and Banach prior/posterior error bounds.
3. Linear iteration x_{k+1} = M x_k + b: Jacobi vs. Gauss-Seidel spectral radius
   on a 3x3 system, plus a non-normal 2x2 matrix with rho(M) = 0.5 < 1 yet ||M|| > 1
   illustrating transient growth before asymptotic decay.
4. 4-state MDP Bellman expectation operator T^pi and Bellman optimality operator T*
   (gamma = 0.9): l_inf contraction verification across 1,000 random pairs and two
   50-step trajectories from distinct initial vectors converging to the same v*.
5. Incomplete metric space counterexample: exact rational Cauchy sequence in Q
   under T(x) = (x + 2/x) / 2 whose limit sqrt(2) lies outside Q.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction


# ---------------------------------------------------------------------------
# Linear Algebra Helpers (Pure Standard Library)
# ---------------------------------------------------------------------------


def mat_vec(M: list[list[float]], v: list[float]) -> list[float]:
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n, m, p = len(A), len(B), len(B[0])
    return [
        [sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)]
        for i in range(n)
    ]


def norm_l1(v: list[float]) -> float:
    return sum(abs(x) for x in v)


def norm_l2(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def norm_linf(v: list[float]) -> float:
    return max(abs(x) for x in v)


def vec_sub(u: list[float], v: list[float]) -> list[float]:
    return [a - b for a, b in zip(u, v)]


def gaussian_elimination(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def spectral_radius_power(M: list[list[float]], steps: int = 200) -> float:
    """Estimate dominant eigenvalue modulus via power iteration on M."""
    n = len(M)
    v = [1.0 / math.sqrt(n)] * n
    lam = 0.0
    for _ in range(steps):
        w = mat_vec(M, v)
        nrm = norm_l2(w)
        if nrm == 0.0:
            return 0.0
        lam = nrm
        v = [x / nrm for x in w]
    return lam


# ---------------------------------------------------------------------------
# 1. 1D Fixed-Point Iteration & Newton Quadratic Convergence
# ---------------------------------------------------------------------------


def verify_1d_fixed_points_and_newton() -> dict[str, object]:
    """Verify f1(x)=cos(x), f2(x)=1.2x-0.2, g1(x)=0.6x+0.4, and Newton for sqrt(2)."""
    # High-precision Dottie number via 100 iterations of cos(x)
    x_star = 0.5
    for _ in range(120):
        x_star = math.cos(x_star)
    deriv_at_star = abs(-math.sin(x_star))
    # Contraction factor on [0, 1]: max |(-sin x)| = sin(1)
    gamma_cos_01 = math.sin(1.0)

    # Trajectory A: cos(x) from x0 = 0.0
    cos_traj_a = [0.0]
    for _ in range(30):
        cos_traj_a.append(math.cos(cos_traj_a[-1]))

    # Trajectory B: cos(x) from x0 = 1.0 (inside [0, 1] invariant interval)
    cos_traj_b = [1.0]
    for _ in range(30):
        cos_traj_b.append(math.cos(cos_traj_b[-1]))

    # Verify Banach prior & posterior bounds on [0, 1] starting from x0 = 0.0
    d10 = abs(cos_traj_a[1] - cos_traj_a[0])  # |1 - 0| = 1.0
    cos_bounds = []
    for k in (1, 5, 10, 15, 20, 30):
        err = abs(cos_traj_a[k] - x_star)
        prior = (gamma_cos_01**k) / (1.0 - gamma_cos_01) * d10
        post = (gamma_cos_01 / (1.0 - gamma_cos_01)) * abs(
            cos_traj_a[k] - cos_traj_a[k - 1]
        )
        assert err <= post + 1e-15
        assert post <= prior + 1e-15
        cos_bounds.append((k, cos_traj_a[k], err, post, prior))

    # Linear contractive g1(x) = 0.6x + 0.4 (fixed point x* = 1.0) from x0 = 0.0
    g1_traj = [0.0]
    for _ in range(10):
        g1_traj.append(0.6 * g1_traj[-1] + 0.4)

    # Divergent linear map f2(x) = 1.2x - 0.2 (fixed point x* = 1.0) from x0 = 1.05
    f2_traj = [1.05]
    for _ in range(10):
        f2_traj.append(1.2 * f2_traj[-1] - 0.2)

    # Newton's method for sqrt(2): x_{k+1} = 0.5 * (x_k + 2/x_k)
    sqrt2 = math.sqrt(2.0)
    newton_rows = []
    x = 2.0
    for k in range(7):
        err = abs(x - sqrt2)
        newton_rows.append((k, x, err))
        x = 0.5 * (x + 2.0 / x)

    # Verify uniqueness from x0=0.0 and x0=1.0
    assert abs(cos_traj_a[-1] - cos_traj_b[-1]) < 1e-5
    assert abs(newton_rows[5][2]) < 1e-15

    return {
        "dottie_x_star": x_star,
        "dottie_deriv": deriv_at_star,
        "gamma_cos_01": gamma_cos_01,
        "cos_traj_a_first10": cos_traj_a[:11],
        "cos_traj_b_end": cos_traj_b[-1],
        "cos_bounds": cos_bounds,
        "g1_traj": g1_traj,
        "f2_traj": f2_traj,
        "newton_rows": newton_rows,
    }


# ---------------------------------------------------------------------------
# 2. PageRank (d = 0.85) Contraction & 40-Step Verification
# ---------------------------------------------------------------------------


def verify_pagerank_contraction() -> dict[str, object]:
    """Verify PageRank l1 contraction on a 4-node directed web graph with d = 0.85.

    Graph edges:
      0 -> 1, 2  (out-degree 2)
      1 -> 2     (out-degree 1)
      2 -> 0     (out-degree 1)
      3 -> 0, 2  (out-degree 2)
    Column-stochastic transition matrix H satisfies ||H||_1 = 1.
    """
    d = 0.85
    n = 4
    H = [
        [0.0, 0.0, 1.0, 0.5],
        [0.5, 0.0, 0.0, 0.0],
        [0.5, 1.0, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    ]
    # Check column stochasticity
    for j in range(n):
        assert abs(sum(H[i][j] for i in range(n)) - 1.0) < 1e-15

    # Exact stationary PageRank r* via (I - d H) r* = ((1-d)/n) 1
    A = [
        [(1.0 if i == j else 0.0) - d * H[i][j] for j in range(n)]
        for i in range(n)
    ]
    b = [(1.0 - d) / n] * n
    r_star = gaussian_elimination(A, b)
    assert abs(sum(r_star) - 1.0) < 1e-14

    def T_pr(r: list[float]) -> list[float]:
        Hr = mat_vec(H, r)
        return [d * Hr[i] + (1.0 - d) / n for i in range(n)]

    # Start from r0 = [1, 0, 0, 0]
    r0 = [1.0, 0.0, 0.0, 0.0]
    traj = [r0]
    for _ in range(40):
        traj.append(T_pr(traj[-1]))

    # Start from uniform u0 = [0.25, 0.25, 0.25, 0.25] to verify uniqueness
    u = [0.25] * n
    for _ in range(40):
        u = T_pr(u)
    assert norm_l1(vec_sub(traj[-1], u)) < 1e-3

    err0 = norm_l1(vec_sub(traj[0], r_star))
    d10 = norm_l1(vec_sub(traj[1], traj[0]))
    records = []
    max_step_ratio = 0.0
    for k in range(1, 41):
        err_k = norm_l1(vec_sub(traj[k], r_star))
        err_prev = norm_l1(vec_sub(traj[k - 1], r_star))
        step_diff = norm_l1(vec_sub(traj[k], traj[k - 1]))
        if err_prev > 1e-15:
            max_step_ratio = max(max_step_ratio, err_k / err_prev)
        env = (d**k) * err0
        prior = (d**k) / (1.0 - d) * d10
        post = (d / (1.0 - d)) * step_diff
        assert err_k <= env + 1e-14
        assert err_k <= post + 1e-14
        assert post <= prior + 1e-14
        records.append((k, err_k, env, post, prior))

    return {
        "d": d,
        "r_star": r_star,
        "err0": err0,
        "d10": d10,
        "max_step_ratio": max_step_ratio,
        "records": records,
        "r40": traj[40],
        "u40": u,
    }


# ---------------------------------------------------------------------------
# 3. Linear Iteration Spectral Radius: Jacobi vs. Gauss-Seidel & Non-Normal M
# ---------------------------------------------------------------------------


def verify_linear_iteration_spectral_radius() -> dict[str, object]:
    """Compare Jacobi vs. Gauss-Seidel on a 3x3 SPD system, plus non-normal M."""
    A = [
        [4.0, -1.0, 0.0],
        [-1.0, 4.0, -1.0],
        [0.0, -1.0, 4.0],
    ]
    b = [15.0, 10.0, 10.0]
    x_star = gaussian_elimination(A, b)

    # Jacobi iteration matrix M_J = -D^{-1}(L + U)
    M_J = [
        [0.0, 0.25, 0.0],
        [0.25, 0.0, 0.25],
        [0.0, 0.25, 0.0],
    ]
    # Exact spectral radius of tridiagonal Jacobi: 2 * 0.25 * cos(pi/4) = sqrt(2)/4
    rho_J_exact = math.sqrt(2.0) / 4.0
    # For 2-cyclic / consistently ordered SPD matrices, rho(M_GS) = rho(M_J)^2 = 1/8 = 0.125
    rho_GS_exact = rho_J_exact**2

    # Run Jacobi from x0 = [0, 0, 0] until ||x_k - x*||_inf < 1e-8
    xj = [0.0, 0.0, 0.0]
    jacobi_steps = 0
    while norm_linf(vec_sub(xj, x_star)) >= 1e-8:
        xj = [
            (b[0] + xj[1]) / 4.0,
            (b[1] + xj[0] + xj[2]) / 4.0,
            (b[2] + xj[1]) / 4.0,
        ]
        jacobi_steps += 1

    # Run Gauss-Seidel from x0 = [0, 0, 0] until ||x_k - x*||_inf < 1e-8
    xgs = [0.0, 0.0, 0.0]
    gs_steps = 0
    while norm_linf(vec_sub(xgs, x_star)) >= 1e-8:
        xgs[0] = (b[0] + xgs[1]) / 4.0
        xgs[1] = (b[1] + xgs[0] + xgs[2]) / 4.0
        xgs[2] = (b[2] + xgs[1]) / 4.0
        gs_steps += 1

    # Non-normal 2x2 matrix M = [[0.5, 4.0], [0.0, 0.5]]
    # Eigenvalues are both 0.5 => rho(M) = 0.5 < 1, so M^k -> 0.
    # Yet ||M||_inf = 4.5 > 1, causing transient growth before decay!
    M_nn = [[0.5, 4.0], [0.0, 0.5]]
    Mk = [[1.0, 0.0], [0.0, 1.0]]
    nn_inf_norms = []
    for k in range(1, 16):
        Mk = mat_mul(Mk, M_nn)
        # Induced l_inf matrix norm = max row absolute sum
        n_inf = max(sum(abs(x) for x in row) for row in Mk)
        nn_inf_norms.append((k, n_inf))
    assert nn_inf_norms[0][1] == 4.5  # k=1 grows
    assert nn_inf_norms[1][1] == 4.25  # k=2 still > 4
    assert nn_inf_norms[-1][1] < 0.01  # k=15 decays below 0.01

    return {
        "x_star": x_star,
        "rho_J_exact": rho_J_exact,
        "rho_GS_exact": rho_GS_exact,
        "jacobi_steps_1e8": jacobi_steps,
        "gs_steps_1e8": gs_steps,
        "nn_inf_norms": nn_inf_norms,
    }


# ---------------------------------------------------------------------------
# 4. 4-State MDP Bellman Expectation & Optimality Operators (gamma = 0.9)
# ---------------------------------------------------------------------------


def verify_bellman_operators_contraction() -> dict[str, object]:
    """Verify l_inf contraction of T^pi and T* on a 4-state, 2-action MDP (gamma = 0.9).

    States: s0, s1, s2, s3
    Actions: a0 (steady), a1 (aggressive)
    """
    gamma = 0.9
    n_states = 4

    # P[a][s][s'] = P(s' | s, a), R[a][s] = E[R | s, a]
    P = {
        0: [
            [0.2, 0.7, 0.1, 0.0],
            [0.1, 0.2, 0.6, 0.1],
            [0.0, 0.1, 0.2, 0.7],
            [0.2, 0.0, 0.1, 0.7],
        ],
        1: [
            [0.1, 0.2, 0.6, 0.1],
            [0.0, 0.1, 0.3, 0.6],
            [0.1, 0.0, 0.1, 0.8],
            [0.5, 0.0, 0.0, 0.5],
        ],
    }
    R = {
        0: [1.0, 2.0, 3.0, 5.0],
        1: [0.5, 1.2, 4.0, 6.2],
    }

    for a in (0, 1):
        for s in range(n_states):
            assert abs(sum(P[a][s]) - 1.0) < 1e-15

    def T_star(v: list[float]) -> list[float]:
        out = []
        for s in range(n_states):
            q_vals = [
                R[a][s] + gamma * sum(P[a][s][sp] * v[sp] for sp in range(n_states))
                for a in (0, 1)
            ]
            out.append(max(q_vals))
        return out

    def greedy_policy(v: list[float]) -> list[int]:
        pi = []
        for s in range(n_states):
            q0 = R[0][s] + gamma * sum(P[0][s][sp] * v[sp] for sp in range(n_states))
            q1 = R[1][s] + gamma * sum(P[1][s][sp] * v[sp] for sp in range(n_states))
            pi.append(0 if q0 >= q1 else 1)
        return pi

    # Fixed policy pi_unif: 50% a0, 50% a1
    P_pi = [
        [0.5 * P[0][s][sp] + 0.5 * P[1][s][sp] for sp in range(n_states)]
        for s in range(n_states)
    ]
    r_pi = [0.5 * R[0][s] + 0.5 * R[1][s] for s in range(n_states)]

    def T_pi(v: list[float]) -> list[float]:
        Pv = mat_vec(P_pi, v)
        return [r_pi[s] + gamma * Pv[s] for s in range(n_states)]

    # Exact v_pi via (I - gamma P_pi) v_pi = r_pi
    A_pi = [
        [(1.0 if i == j else 0.0) - gamma * P_pi[i][j] for j in range(n_states)]
        for i in range(n_states)
    ]
    v_pi_exact = gaussian_elimination(A_pi, r_pi)

    # Randomized stress test: 1,000 arbitrary vector pairs for T* and T^pi
    rng = random.Random(202609)
    max_ratio_star = 0.0
    max_ratio_pi = 0.0
    for _ in range(1000):
        u = [rng.uniform(-50.0, 50.0) for _ in range(n_states)]
        v = [rng.uniform(-50.0, 50.0) for _ in range(n_states)]
        d_in = norm_linf(vec_sub(u, v))
        if d_in < 1e-12:
            continue
        r_s = norm_linf(vec_sub(T_star(u), T_star(v))) / d_in
        r_p = norm_linf(vec_sub(T_pi(u), T_pi(v))) / d_in
        assert r_s <= gamma + 1e-12
        assert r_p <= gamma + 1e-12
        max_ratio_star = max(max_ratio_star, r_s)
        max_ratio_pi = max(max_ratio_pi, r_p)

    # High-precision reference v* via 400 iterations
    v_star = [0.0] * n_states
    for _ in range(400):
        v_star = T_star(v_star)
    pi_star = greedy_policy(v_star)

    # Verify exact fixed point residual ||T*(v*) - v*||_inf < 1e-13
    assert norm_linf(vec_sub(T_star(v_star), v_star)) < 1e-13

    # Two concrete trajectories from distinct initial vectors for 50 steps
    v0 = [0.0, 0.0, 0.0, 0.0]
    u0 = [10.0, -5.0, 8.0, -2.0]
    traj_v = [v0]
    traj_u = [u0]
    for _ in range(50):
        traj_v.append(T_star(traj_v[-1]))
        traj_u.append(T_star(traj_u[-1]))

    d0_uv = norm_linf(vec_sub(u0, v0))  # 10.0
    d0_vstar = norm_linf(vec_sub(v0, v_star))
    bellman_trace = []
    for k in range(51):
        d_uv = norm_linf(vec_sub(traj_u[k], traj_v[k]))
        d_vstar = norm_linf(vec_sub(traj_v[k], v_star))
        bound_uv = (gamma**k) * d0_uv
        bound_vstar = (gamma**k) * d0_vstar
        assert d_uv <= bound_uv + 1e-11
        assert d_vstar <= bound_vstar + 1e-11
        bellman_trace.append((k, d_uv, bound_uv, d_vstar, bound_vstar))

    return {
        "gamma": gamma,
        "v_pi_exact": v_pi_exact,
        "v_star": v_star,
        "pi_star": pi_star,
        "max_ratio_star_1000": max_ratio_star,
        "max_ratio_pi_1000": max_ratio_pi,
        "d0_uv": d0_uv,
        "d0_vstar": d0_vstar,
        "v50": traj_v[50],
        "u50": traj_u[50],
        "bellman_trace": bellman_trace,
    }


# ---------------------------------------------------------------------------
# 5. Incomplete Space Counterexample (Rational Cauchy Sequence -> sqrt(2))
# ---------------------------------------------------------------------------


def verify_incomplete_space_counterexample() -> dict[str, object]:
    """Construct exact rational Cauchy sequence in Q converging to sqrt(2) not in Q."""
    x = Fraction(2, 1)
    rows = []
    sqrt2 = math.sqrt(2.0)
    for k in range(6):
        val = float(x)
        # Exact rational residual x^2 - 2 > 0 proves x_k != sqrt(2) even past float64 precision
        sq_res = x * x - Fraction(2, 1)
        exact_err = float(sq_res) / (val + sqrt2)
        rows.append((k, x.numerator, x.denominator, val, exact_err, sq_res))
        x = (x + Fraction(2, 1) / x) / 2
    step_5_4 = abs(rows[5][3] - rows[4][3])
    assert step_5_4 < 1e-11
    assert rows[5][5] > 0  # x_5^2 - 2 = 1 / 627013566048^2 > 0
    return {
        "rows": rows,
        "step_5_4": step_5_4,
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    print("=== 1. 1D Fixed-Point Iteration & Newton Method ===")
    r1 = verify_1d_fixed_points_and_newton()
    print(f"Dottie x* = {r1['dottie_x_star']:.10f}, |f'(x*)| = {r1['dottie_deriv']:.10f}")
    print(f"Contraction factor on [0,1]: sin(1) = {r1['gamma_cos_01']:.10f}")
    print("cos(x) from x0=0.0 first 11 iterates:")
    for k, xv in enumerate(r1["cos_traj_a_first10"]):
        print(f"  k={k:2d}: x_k = {xv:.6f}, |x_k - x*| = {abs(xv - r1['dottie_x_star']):.6f}")
    print("cos(x) Banach bounds (k, x_k, actual_err, post_bound, prior_bound):")
    for k, xv, err, post, prior in r1["cos_bounds"]:
        print(f"  k={k:2d}: x_k={xv:.6f} | err={err:.6e} <= post={post:.6e} <= prior={prior:.6e}")
    print("g1(x)=0.6x+0.4 (x0=0.0) vs f2(x)=1.2x-0.2 (x0=1.05) around x*=1.0:")
    for k in range(11):
        print(
            f"  k={k:2d}: g1={r1['g1_traj'][k]:.6f} (|e|={abs(r1['g1_traj'][k]-1):.6f}) | "
            f"f2={r1['f2_traj'][k]:.6f} (|e|={abs(r1['f2_traj'][k]-1):.6f})"
        )
    print("Newton method for sqrt(2) from x0=2.0:")
    for k, xv, err in r1["newton_rows"]:
        print(f"  k={k}: x_k = {xv:.16f}, |x_k - sqrt(2)| = {err:.3e}")

    print("\n=== 2. PageRank (d = 0.85, 4-Node Graph) ===")
    r2 = verify_pagerank_contraction()
    print("Exact r* =", [round(v, 6) for v in r2["r_star"]])
    print(
        f"||r0 - r*||_1 = {r2['err0']:.6f}, ||r1 - r0||_1 = {r2['d10']:.6f}, "
        f"max empirical step ratio = {r2['max_step_ratio']:.6f}"
    )
    for k, err, env, post, prior in r2["records"]:
        if k in (1, 2, 5, 10, 15, 20, 30, 40):
            print(
                f"  k={k:2d}: err={err:.6e} | 0.85^k*e0={env:.6e} | "
                f"post={post:.6e} | prior={prior:.6e}"
            )

    print("\n=== 3. Linear Iteration: Jacobi vs. Gauss-Seidel & Non-Normal M ===")
    r3 = verify_linear_iteration_spectral_radius()
    print("Exact x* =", [round(v, 6) for v in r3["x_star"]])
    print(
        f"rho(M_J) = {r3['rho_J_exact']:.6f} ({r3['jacobi_steps_1e8']} steps to 1e-8) | "
        f"rho(M_GS) = {r3['rho_GS_exact']:.6f} ({r3['gs_steps_1e8']} steps to 1e-8)"
    )
    print("Non-normal M=[[0.5,4],[0,0.5]] (rho=0.5 < 1) ||M^k||_inf:")
    for k, n_inf in r3["nn_inf_norms"]:
        if k in (1, 2, 3, 5, 8, 12, 15):
            print(f"  k={k:2d}: ||M^k||_inf = {n_inf:.6f}")

    print("\n=== 4. 4-State MDP Bellman Operators (gamma = 0.9) ===")
    r4 = verify_bellman_operators_contraction()
    print("Exact v_pi (uniform) =", [round(v, 6) for v in r4["v_pi_exact"]])
    print("Optimal v*           =", [round(v, 6) for v in r4["v_star"]])
    print("Optimal pi*          =", r4["pi_star"])
    print(
        f"1,000 random pairs max contraction ratio: T* = {r4['max_ratio_star_1000']:.6f}, "
        f"T^pi = {r4['max_ratio_pi_1000']:.6f} (limit = {r4['gamma']})"
    )
    print(
        f"||u0 - v0||_inf = {r4['d0_uv']:.4f}, ||v0 - v*||_inf = {r4['d0_vstar']:.6f}"
    )
    for k, d_uv, b_uv, d_vs, b_vs in r4["bellman_trace"]:
        if k in (0, 1, 5, 10, 20, 30, 40, 50):
            print(
                f"  k={k:2d}: ||u_k-v_k||_inf={d_uv:.6e} (bound {b_uv:.6e}) | "
                f"||v_k-v*||_inf={d_vs:.6e} (bound {b_vs:.6e})"
            )

    print("\n=== 5. Incomplete Space Counterexample (Q -> sqrt(2)) ===")
    r5 = verify_incomplete_space_counterexample()
    for k, num, den, val, err, sq_res in r5["rows"]:
        print(
            f"  k={k}: {num}/{den} = {val:.15f}, |x_k - sqrt(2)| = {err:.3e}, "
            f"x_k^2 - 2 = {sq_res.numerator}/{sq_res.denominator}"
        )
    print(f"  |x_5 - x_4| = {r5['step_5_4']:.3e} (Cauchy in Q, limit sqrt(2) not in Q)")


if __name__ == "__main__":
    main()
