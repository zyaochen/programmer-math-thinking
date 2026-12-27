#!/usr/bin/env python3
"""MATH-03 Numerical & Algebraic Verification Script (Python standard library only).

Covers five self-contained verifications aligned with book/03-linear-algebra-operators-and-svd.md:
1. Exact 2x2 SVD geometry (non-symmetric matrix A = [[2, 1], [0, 1]]):
   analytical eigendecomposition of A^T A, unit-circle-to-ellipse verification,
   and contrast with non-orthogonal eigenvectors of A.
2. Least-squares orthogonal projection and normal equations (A^T A x_hat = A^T b):
   2D projection onto a line + 5x2 overdetermined regression, checking orthogonality
   |A^T r| < 1e-14, projection idempotence P^2 = P, symmetry P^T = P, and trace(P) = rank(A).
3. Power iteration on a 4-node directed web graph for PageRank (d = 0.85, Brin & Page 1998):
   convergence curve vs. exact stationary vector, subdominant eigenvalue |lambda_2| bound,
   and initial-vector invariance.
4. Full Jacobi SVD on an 8x8 structured matrix + Eckart-Young-Mirsky best low-rank
   approximation verification (Frobenius & spectral error) + PCA-SVD algebraic equivalence
   on a 20x4 centered dataset.
5. LoRA (Hu et al., ICLR 2022) parameter compression ratios for d = 4096 across
   r in {4, 8, 16, 64}, GPT-3 175B sanity check, and zero-overhead merge identity.
"""

from __future__ import annotations

import math
import random


# ---------------------------------------------------------------------------
# Pure-Python Linear Algebra Primitives (standard library only)
# ---------------------------------------------------------------------------


def mat_transpose(a: list[list[float]]) -> list[list[float]]:
    return [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]


def mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m, k, n = len(a), len(a[0]), len(b[0])
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def mat_vec(a: list[list[float]], x: list[float]) -> list[float]:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def vec_dot(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def vec_norm2(u: list[float]) -> float:
    return math.sqrt(vec_dot(u, u))


def vec_norm1(u: list[float]) -> float:
    return sum(abs(x) for x in u)


def mat_sub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_frobenius(a: list[list[float]]) -> float:
    return math.sqrt(sum(val * val for row in a for val in row))


def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting."""
    n = len(a)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        assert abs(m[piv][col]) > 1e-15, "singular matrix"
        m[col], m[piv] = m[piv], m[col]
        diag = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= diag
        for r in range(n):
            if r != col:
                factor = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


def mat_inv(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    cols = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(solve_linear(a, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def jacobi_sym_eig(
    a_in: list[list[float]], tol: float = 1e-14, max_sweeps: int = 100
) -> tuple[list[float], list[list[float]]]:
    """Compute eigenvalues and orthonormal eigenvectors of a real symmetric matrix.

    Returns eigenvalues sorted in descending order and matrix V whose columns are
    the corresponding unit eigenvectors (A V = V diag(evals)).
    """
    n = len(a_in)
    a = [list(row) for row in a_in]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        p, q = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[i][j]) > max_off:
                    max_off = abs(a[i][j])
                    p, q = i, j
        if max_off < tol:
            break
        diff = a[q][q] - a[p][p]
        if abs(a[p][q]) < 1e-30:
            t = 0.0
        else:
            tau = diff / (2.0 * a[p][q])
            t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(n):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    evals = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: evals[i], reverse=True)
    evals_sorted = [evals[i] for i in order]
    v_sorted = [[v[r][i] for i in order] for r in range(n)]
    return evals_sorted, v_sorted


def svd_full(
    a: list[list[float]],
) -> tuple[list[list[float]], list[float], list[list[float]]]:
    """Compute thin SVD A = U diag(S) V^T for m x n matrix with m >= n via A^T A."""
    m, n = len(a), len(a[0])
    assert m >= n
    ata = mat_mul(mat_transpose(a), a)
    evals, v = jacobi_sym_eig(ata)
    sigmas = [math.sqrt(max(0.0, ev)) for ev in evals]
    u_cols: list[list[float]] = []
    for i in range(n):
        vi = [v[r][i] for r in range(n)]
        avi = mat_vec(a, vi)
        if sigmas[i] > 1e-12:
            ui = [val / sigmas[i] for val in avi]
        else:
            # Complete orthonormal column via Gram-Schmidt if rank-deficient
            ui = [1.0 if r == i else 0.0 for r in range(m)]
            for prev in u_cols:
                proj = vec_dot(ui, prev)
                ui = [ui[r] - proj * prev[r] for r in range(m)]
            nrm = vec_norm2(ui)
            ui = [val / nrm for val in ui]
        u_cols.append(ui)
    u = [[u_cols[c][r] for c in range(n)] for r in range(m)]
    return u, sigmas, v


# ---------------------------------------------------------------------------
# 1. Exact 2x2 SVD Geometry: Unit Circle -> Ellipse
# ---------------------------------------------------------------------------


def verify_2x2_svd_geometry() -> dict[str, object]:
    """Analytically compute SVD of non-symmetric A = [[2, 1], [0, 1]] and verify geometry.

    A^T A = [[4, 2], [2, 2]] has trace 6 and det 4, hence eigenvalues 3 +/- sqrt(5).
    Singular values: sigma_1 = sqrt(3 + sqrt(5)), sigma_2 = sqrt(3 - sqrt(5)).
    """
    a = [[2.0, 1.0], [0.0, 1.0]]
    ata = mat_mul(mat_transpose(a), a)
    tr = ata[0][0] + ata[1][1]
    det = ata[0][0] * ata[1][1] - ata[0][1] * ata[1][0]
    disc = math.sqrt(tr * tr - 4.0 * det)
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    s1, s2 = math.sqrt(lam1), math.sqrt(lam2)

    # Right singular vectors: solve (A^T A - lam I) v = 0
    v1_raw = [ata[0][1], lam1 - ata[0][0]]
    v1_n = vec_norm2(v1_raw)
    v1 = [v1_raw[0] / v1_n, v1_raw[1] / v1_n]
    v2 = [-v1[1], v1[0]]  # exact orthogonal complement in R^2

    # Left singular vectors: u_i = (A v_i) / sigma_i
    av1 = mat_vec(a, v1)
    av2 = mat_vec(a, v2)
    u1 = [av1[0] / s1, av1[1] / s1]
    u2 = [av2[0] / s2, av2[1] / s2]

    # Reconstruction check A = U Sigma V^T
    u_mat = [[u1[0], u2[0]], [u1[1], u2[1]]]
    sig_mat = [[s1, 0.0], [0.0, s2]]
    vt_mat = [[v1[0], v1[1]], [v2[0], v2[1]]]
    recon = mat_mul(mat_mul(u_mat, sig_mat), vt_mat)
    recon_err = mat_frobenius(mat_sub(a, recon))
    v_ortho = abs(vec_dot(v1, v2))
    u_ortho = abs(vec_dot(u1, u2))

    # Eigenvectors of A itself: e1 = (1, 0) for lambda=2, e2 = (-1/sqrt(2), 1/sqrt(2)) for lambda=1
    eig1 = [1.0, 0.0]
    eig2 = [-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]
    eig_angle_deg = math.degrees(math.acos(vec_dot(eig1, eig2)))

    # Verify unit circle maps exactly onto ellipse (u1^T y / s1)^2 + (u2^T y / s2)^2 = 1
    max_ellipse_err = 0.0
    max_norm = 0.0
    min_norm = 1e9
    n_samples = 720
    for k in range(n_samples):
        theta = 2.0 * math.pi * k / n_samples
        x = [math.cos(theta), math.sin(theta)]
        y = mat_vec(a, x)
        ny = vec_norm2(y)
        max_norm = max(max_norm, ny)
        min_norm = min(min_norm, ny)
        c1 = vec_dot(u1, y) / s1
        c2 = vec_dot(u2, y) / s2
        max_ellipse_err = max(max_ellipse_err, abs(c1 * c1 + c2 * c2 - 1.0))

    u1_angle_deg = math.degrees(math.atan2(u1[1], u1[0]))
    v1_angle_deg = math.degrees(math.atan2(v1[1], v1[0]))

    assert recon_err < 1e-14
    assert v_ortho < 1e-15 and u_ortho < 1e-14
    assert max_ellipse_err < 1e-14
    assert abs(s1 * s2 - 2.0) < 1e-14
    assert abs(s1 * s1 + s2 * s2 - 6.0) < 1e-14

    return {
        "A": a,
        "ATA": ata,
        "sigma1": s1,
        "sigma2": s2,
        "sigma_prod": s1 * s2,
        "sigma_sq_sum": s1 * s1 + s2 * s2,
        "v1": v1,
        "v2": v2,
        "u1": u1,
        "u2": u2,
        "av1": av1,
        "av2": av2,
        "v1_angle_deg": v1_angle_deg,
        "u1_angle_deg": u1_angle_deg,
        "eig_angle_deg": eig_angle_deg,
        "recon_err": recon_err,
        "u_ortho": u_ortho,
        "max_ellipse_err": max_ellipse_err,
        "sampled_max_norm": max_norm,
        "sampled_min_norm": min_norm,
    }


# ---------------------------------------------------------------------------
# 2. Orthogonal Projection & Least-Squares Normal Equations
# ---------------------------------------------------------------------------


def verify_least_squares_projection() -> dict[str, object]:
    """Verify 2D line projection and 5x2 overdetermined least-squares regression.

    Checks A^T r = 0 to machine precision, Pythagorean decomposition ||b||^2 = ||p||^2 + ||r||^2,
    and projection matrix properties P^2 = P, P^T = P, trace(P) = rank(A).
    """
    # Part A: Exact 2D geometric projection of b = (1, 3)^T onto span(a), a = (2, 1)^T
    a_vec = [2.0, 1.0]
    b_vec = [1.0, 3.0]
    x_hat_1d = vec_dot(a_vec, b_vec) / vec_dot(a_vec, a_vec)
    p_vec = [x_hat_1d * a_vec[0], x_hat_1d * a_vec[1]]
    r_vec = [b_vec[0] - p_vec[0], b_vec[1] - p_vec[1]]
    dot_ar_1d = vec_dot(a_vec, r_vec)
    pyth_err_1d = abs(vec_dot(p_vec, p_vec) + vec_dot(r_vec, r_vec) - vec_dot(b_vec, b_vec))
    assert abs(dot_ar_1d) < 1e-15 and pyth_err_1d < 1e-15

    # Part B: 5x2 overdetermined regression (latency b vs QPS feature x with intercept)
    a_mat = [
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 3.0],
        [1.0, 4.0],
        [1.0, 5.0],
    ]
    b_obs = [2.1, 3.9, 6.2, 8.1, 9.8]
    at = mat_transpose(a_mat)
    ata = mat_mul(at, a_mat)
    atb = mat_vec(at, b_obs)
    x_hat = solve_linear(ata, atb)
    p_obs = mat_vec(a_mat, x_hat)
    r_obs = [b_obs[i] - p_obs[i] for i in range(len(b_obs))]

    atr = mat_vec(at, r_obs)
    atr_norm = vec_norm2(atr)
    r_norm = vec_norm2(r_obs)
    b_norm_sq = vec_dot(b_obs, b_obs)
    p_norm_sq = vec_dot(p_obs, p_obs)
    r_norm_sq = vec_dot(r_obs, r_obs)
    pyth_err_5d = abs((p_norm_sq + r_norm_sq) - b_norm_sq)

    # Projection matrix P = A (A^T A)^-1 A^T
    p_mat = mat_mul(mat_mul(a_mat, mat_inv(ata)), at)
    p_idem_err = mat_frobenius(mat_sub(mat_mul(p_mat, p_mat), p_mat))
    p_sym_err = mat_frobenius(mat_sub(mat_transpose(p_mat), p_mat))
    p_trace = sum(p_mat[i][i] for i in range(len(p_mat)))

    # Perturbation optimality check
    rng = random.Random(42)
    min_perturbed_r = 1e9
    for _ in range(500):
        cand = [x_hat[0] + rng.uniform(-0.5, 0.5), x_hat[1] + rng.uniform(-0.5, 0.5)]
        if abs(cand[0] - x_hat[0]) + abs(cand[1] - x_hat[1]) < 1e-6:
            continue
        rc = [b_obs[i] - mat_vec(a_mat, cand)[i] for i in range(len(b_obs))]
        min_perturbed_r = min(min_perturbed_r, vec_norm2(rc))

    assert atr_norm < 1e-14
    assert pyth_err_5d < 1e-13
    assert p_idem_err < 1e-14 and p_sym_err < 1e-14
    assert abs(p_trace - 2.0) < 1e-14
    assert r_norm < min_perturbed_r

    return {
        "proj_2d": {
            "a": a_vec,
            "b": b_vec,
            "x_hat": x_hat_1d,
            "p": p_vec,
            "r": r_vec,
            "dot_ar": dot_ar_1d,
            "b_norm_sq": vec_dot(b_vec, b_vec),
            "p_norm_sq": vec_dot(p_vec, p_vec),
            "r_norm_sq": vec_dot(r_vec, r_vec),
        },
        "reg_5x2": {
            "ATA": ata,
            "ATb": atb,
            "x_hat": x_hat,
            "p": p_obs,
            "r": r_obs,
            "r_norm": r_norm,
            "atr_norm": atr_norm,
            "pyth_err": pyth_err_5d,
            "p_idem_err": p_idem_err,
            "p_sym_err": p_sym_err,
            "p_trace": p_trace,
        },
    }


# ---------------------------------------------------------------------------
# 3. Power Iteration for 4-Node PageRank (d = 0.85)
# ---------------------------------------------------------------------------


def verify_pagerank_power_iteration() -> dict[str, object]:
    """Compute PageRank stationary vector via power iteration on a 4-node directed graph.

    Edges:
      0 (Home) -> 1, 2
      1 (Docs) -> 2
      2 (Blog) -> 0
      3 (API)  -> 0, 1, 2
    Google matrix G = d * H + (1 - d) / n * 1 1^T with d = 0.85 (Brin & Page, 1998).
    """
    n = 4
    d = 0.85
    # Column-stochastic link matrix H (H[i][j] = prob j -> i)
    h = [
        [0.0, 0.0, 1.0, 1.0 / 3.0],
        [0.5, 0.0, 0.0, 1.0 / 3.0],
        [0.5, 1.0, 0.0, 1.0 / 3.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    g = [[d * h[i][j] + (1.0 - d) / n for j in range(n)] for i in range(n)]

    # Verify column-stochasticity
    for j in range(n):
        assert abs(sum(g[i][j] for i in range(n)) - 1.0) < 1e-15

    # Exact stationary solution via linear system:
    # First n-1 rows of (I - G) pi = 0, last row sum(pi) = 1
    sys_a = [
        [(1.0 if i == j else 0.0) - g[i][j] for j in range(n)] for i in range(n - 1)
    ] + [[1.0] * n]
    sys_b = [0.0] * (n - 1) + [1.0]
    pi_exact = solve_linear(sys_a, sys_b)

    # Verify G pi_exact = pi_exact
    g_pi = mat_vec(g, pi_exact)
    stat_err = vec_norm1([g_pi[i] - pi_exact[i] for i in range(n)])
    assert stat_err < 1e-14

    # Power iteration from uniform distribution
    pi = [1.0 / n] * n
    history: list[tuple[int, float, list[float]]] = []
    err0 = vec_norm1([pi[i] - pi_exact[i] for i in range(n)])
    history.append((0, err0, list(pi)))
    for k in range(1, 51):
        pi = mat_vec(g, pi)
        err = vec_norm1([pi[i] - pi_exact[i] for i in range(n)])
        history.append((k, err, list(pi)))

    # Power iteration from concentrated start [1, 0, 0, 0]
    pi_alt = [1.0, 0.0, 0.0, 0.0]
    for _ in range(50):
        pi_alt = mat_vec(g, pi_alt)
    init_invariance_err = vec_norm1([pi_alt[i] - pi_exact[i] for i in range(n)])
    assert init_invariance_err < 1e-10

    # Estimate subdominant eigenvalue magnitude |lambda_2| from deflated matrix
    # G_def = G - pi_exact * 1^T (annihilates lambda_1 = 1)
    # Note: for H on 0,1,2, eigenvalues of the 3-node subblock are 1 and (-1 +/- i sqrt(3))/...
    # Compute |lambda_2| explicitly from characteristic polynomial of H's {0,1,2} subblock:
    # H_sub = [[0, 0, 1], [0.5, 0, 0], [0.5, 1, 0]]
    # det(lam I - H_sub) = lam^3 - 0.5 lam - 0.5 = (lam - 1)(lam^2 + lam + 0.5) = 0
    # So non-principal eigenvalues of H are (-1 +/- i) / 2, with modulus 1 / sqrt(2) = 0.70710678.
    # For G = d H + (1-d) 1 1^T / n, non-principal eigenvalues scale by d:
    # |lambda_2(G)| = d / sqrt(2) = 0.85 / sqrt(2) = 0.601040764!
    lambda2_abs = d / math.sqrt(2.0)

    # Check empirical decay ratio over k=10..30
    e10 = history[10][1]
    e30 = history[30][1]
    emp_rate = (e30 / e10) ** (1.0 / 20.0)
    assert abs(emp_rate - lambda2_abs) < 0.01

    return {
        "damping": d,
        "pi_exact": pi_exact,
        "stat_err": stat_err,
        "lambda2_abs": lambda2_abs,
        "emp_rate": emp_rate,
        "init_invariance_err": init_invariance_err,
        "checkpoints": [
            (k, history[k][1], history[k][2]) for k in (0, 1, 2, 5, 10, 15, 20, 30, 40)
        ],
        "curve_0_25": [(k, history[k][1]) for k in range(26)],
    }


# ---------------------------------------------------------------------------
# 4. 8x8 Low-Rank SVD Energy Retention, Eckart-Young-Mirsky & PCA Equivalence
# ---------------------------------------------------------------------------


def verify_svd_low_rank_and_pca() -> dict[str, object]:
    """Compute exact 8x8 SVD via Jacobi, check Eckart-Young-Mirsky & PCA equivalence."""
    # Build deterministic 8x8 telemetry matrix: 2 strong latent modes + 1 medium + tiny noise
    rng = random.Random(202603)
    n = 8
    u_true = [
        [0.42, 0.39, 0.36, 0.34, 0.35, 0.33, 0.31, 0.31],
        [0.50, 0.44, 0.28, 0.10, -0.15, -0.32, -0.40, -0.43],
        [0.35, -0.30, -0.45, -0.25, 0.30, 0.48, 0.15, -0.42],
    ]
    v_true = [
        [0.40, 0.38, 0.36, 0.35, 0.34, 0.33, 0.33, 0.33],
        [0.48, 0.36, 0.20, 0.05, -0.12, -0.30, -0.45, -0.54],
        [-0.40, 0.35, 0.42, -0.15, -0.45, 0.25, 0.40, -0.30],
    ]
    weights = [18.0, 7.5, 2.2]
    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            val = sum(weights[k] * u_true[k][i] * v_true[k][j] for k in range(3))
            val += rng.gauss(0.0, 0.32)
            a[i][j] = round(val, 4)

    u, sigmas, v = svd_full(a)
    total_energy = sum(s * s for s in sigmas)
    vt = mat_transpose(v)

    # Full reconstruction check
    a_full = mat_mul(
        mat_mul(u, [[sigmas[i] if i == j else 0.0 for j in range(n)] for i in range(n)]),
        vt,
    )
    full_recon_err = mat_frobenius(mat_sub(a, a_full))
    assert full_recon_err < 1e-11

    rank_stats: list[dict[str, float | int]] = []
    cum = 0.0
    for r in range(1, n + 1):
        cum += sigmas[r - 1] ** 2
        energy_ratio = cum / total_energy
        # Build rank-r truncation A_r
        a_r = [[0.0] * n for _ in range(n)]
        for k in range(r):
            sk = sigmas[k]
            for i in range(n):
                for j in range(n):
                    a_r[i][j] += sk * u[i][k] * v[j][k]
        diff = mat_sub(a, a_r)
        frob_err = mat_frobenius(diff)
        frob_theory = math.sqrt(sum(s * s for s in sigmas[r:]))
        assert abs(frob_err - frob_theory) < 1e-11
        # Spectral norm of (A - A_r) equals sigma_{r+1} (0 if r == n)
        _, diff_s, _ = svd_full(diff)
        spec_err = diff_s[0]
        spec_theory = sigmas[r] if r < n else 0.0
        assert abs(spec_err - spec_theory) < 1e-11
        rank_stats.append(
            {
                "r": r,
                "sigma": sigmas[r - 1],
                "energy_pct": energy_ratio * 100.0,
                "frob_err": frob_err,
                "spec_err": spec_err,
            }
        )

    # Randomized Eckart-Young sanity check at r = 2: 200 random rank-2 projections
    r2_frob = float(rank_stats[1]["frob_err"])
    best_random_r2 = 1e9
    for _ in range(200):
        # Random 2D orthonormal basis Q (8x2) via Gram-Schmidt, project A -> Q Q^T A
        q1 = [rng.gauss(0.0, 1.0) for _ in range(n)]
        n1 = vec_norm2(q1)
        q1 = [x / n1 for x in q1]
        q2 = [rng.gauss(0.0, 1.0) for _ in range(n)]
        p12 = vec_dot(q1, q2)
        q2 = [q2[i] - p12 * q1[i] for i in range(n)]
        n2 = vec_norm2(q2)
        q2 = [x / n2 for x in q2]
        q = [[q1[i], q2[i]] for i in range(n)]
        a_rand = mat_mul(mat_mul(q, mat_transpose(q)), a)
        best_random_r2 = min(best_random_r2, mat_frobenius(mat_sub(a, a_rand)))
    assert r2_frob < best_random_r2

    # PCA vs SVD equivalence on a 20x4 dataset
    m_pca, d_pca = 20, 4
    x_raw = [
        [
            2.0 * rng.gauss(0.0, 1.0) + 10.0,
            0.0,
            0.0,
            0.0,
        ]
        for _ in range(m_pca)
    ]
    for row in x_raw:
        z1 = row[0] - 10.0
        z2 = rng.gauss(0.0, 0.8)
        row[1] = 1.5 * z1 + 0.4 * z2 + rng.gauss(0.0, 0.12) - 3.0
        row[2] = -0.8 * z1 + 1.1 * z2 + rng.gauss(0.0, 0.12) + 5.0
        row[3] = 0.2 * z1 - 0.3 * z2 + rng.gauss(0.0, 0.15) + 1.0
    means = [sum(x_raw[i][j] for i in range(m_pca)) / m_pca for j in range(d_pca)]
    x_c = [[x_raw[i][j] - means[j] for j in range(d_pca)] for i in range(m_pca)]

    # Covariance C = X_c^T X_c / (m - 1)
    xtx = mat_mul(mat_transpose(x_c), x_c)
    cov = [[xtx[i][j] / (m_pca - 1) for j in range(d_pca)] for i in range(d_pca)]
    cov_evals, cov_vecs = jacobi_sym_eig(cov)
    _, x_sigmas, x_v = svd_full(x_c)
    svd_evals = [(s * s) / (m_pca - 1) for s in x_sigmas]
    pca_eval_err = max(abs(cov_evals[i] - svd_evals[i]) for i in range(d_pca))
    # Eigenvectors match up to sign: |v_cov^T v_svd| == 1
    pca_vec_err = max(
        abs(
            abs(
                vec_dot(
                    [cov_vecs[r][i] for r in range(d_pca)],
                    [x_v[r][i] for r in range(d_pca)],
                )
            )
            - 1.0
        )
        for i in range(d_pca)
    )
    assert pca_eval_err < 1e-12 and pca_vec_err < 1e-11

    return {
        "sigmas": sigmas,
        "total_energy": total_energy,
        "full_recon_err": full_recon_err,
        "rank_stats": rank_stats,
        "eym_r2_svd": r2_frob,
        "eym_r2_best_random": best_random_r2,
        "pca_evals": cov_evals,
        "pca_eval_err": pca_eval_err,
        "pca_vec_err": pca_vec_err,
    }


# ---------------------------------------------------------------------------
# 5. LoRA Parameter Compression & Zero-Latency Merge Verification
# ---------------------------------------------------------------------------


def verify_lora_compression() -> dict[str, object]:
    """Compute exact LoRA parameter counts and compression ratios (Hu et al., ICLR 2022)."""
    d = 4096
    full_params = d * d
    rows = []
    for r in (1, 4, 8, 16, 32, 64):
        lora_params = 2 * d * r
        ratio = full_params / lora_params
        pct = (lora_params / full_params) * 100.0
        rows.append(
            {
                "r": r,
                "full_params": full_params,
                "lora_params": lora_params,
                "ratio": ratio,
                "pct": pct,
            }
        )

    # GPT-3 175B check (96 layers, d_model=12288, adapting W_q and W_v with r=4)
    gpt3_layers = 96
    gpt3_d = 12288
    gpt3_r = 4
    gpt3_lora_qv = gpt3_layers * 2 * (2 * gpt3_d * gpt3_r)
    gpt3_total = 175_000_000_000
    gpt3_ratio = gpt3_total / gpt3_lora_qv

    # Numerical check of W_0 x + (alpha / r) B (A x) == (W_0 + (alpha / r) B A) x
    rng = random.Random(7)
    dim, rank, alpha = 16, 2, 4.0
    w0 = [[rng.gauss(0.0, 0.1) for _ in range(dim)] for _ in range(dim)]
    a_lora = [[rng.gauss(0.0, 0.1) for _ in range(dim)] for _ in range(rank)]
    b_zero = [[0.0 for _ in range(rank)] for _ in range(dim)]
    b_trained = [[rng.gauss(0.0, 0.1) for _ in range(rank)] for _ in range(dim)]
    x = [rng.gauss(0.0, 1.0) for _ in range(dim)]

    # At initialization (B = 0), delta W = 0
    y_init = [
        mat_vec(w0, x)[i] + (alpha / rank) * mat_vec(b_zero, mat_vec(a_lora, x))[i]
        for i in range(dim)
    ]
    init_diff = vec_norm2([y_init[i] - mat_vec(w0, x)[i] for i in range(dim)])
    assert init_diff == 0.0

    # After training, merged weights produce identical output to two-branch forward
    y_branch = [
        mat_vec(w0, x)[i] + (alpha / rank) * mat_vec(b_trained, mat_vec(a_lora, x))[i]
        for i in range(dim)
    ]
    ba = mat_mul(b_trained, a_lora)
    w_merged = [
        [w0[i][j] + (alpha / rank) * ba[i][j] for j in range(dim)] for i in range(dim)
    ]
    y_merged = mat_vec(w_merged, x)
    merge_err = vec_norm2([y_branch[i] - y_merged[i] for i in range(dim)])
    assert merge_err < 1e-14

    return {
        "d": d,
        "full_params": full_params,
        "rows": rows,
        "gpt3_lora_qv_r4": gpt3_lora_qv,
        "gpt3_ratio": gpt3_ratio,
        "init_diff": init_diff,
        "merge_err": merge_err,
    }


def main() -> None:
    print("=== 1. 2x2 SVD Geometry (A = [[2, 1], [0, 1]]) ===")
    r1 = verify_2x2_svd_geometry()
    print(f"sigma1 = {r1['sigma1']:.6f}, sigma2 = {r1['sigma2']:.6f}")
    print(
        f"sigma1*sigma2 = {r1['sigma_prod']:.6f} (= |det A| = 2), "
        f"sigma1^2 + sigma2^2 = {r1['sigma_sq_sum']:.6f} (= ||A||_F^2 = 6)"
    )
    print(
        f"v1 = ({r1['v1'][0]:.4f}, {r1['v1'][1]:.4f}) [angle {r1['v1_angle_deg']:.2f} deg], "
        f"v2 = ({r1['v2'][0]:.4f}, {r1['v2'][1]:.4f})"
    )
    print(
        f"u1 = ({r1['u1'][0]:.4f}, {r1['u1'][1]:.4f}) [angle {r1['u1_angle_deg']:.2f} deg], "
        f"u2 = ({r1['u2'][0]:.4f}, {r1['u2'][1]:.4f})"
    )
    print(
        f"A v1 = ({r1['av1'][0]:.4f}, {r1['av1'][1]:.4f}), "
        f"A v2 = ({r1['av2'][0]:.4f}, {r1['av2'][1]:.4f})"
    )
    print(
        f"Eigenvector angle = {r1['eig_angle_deg']:.1f} deg (non-orthogonal!), "
        f"recon_err = {r1['recon_err']:.2e}, max_ellipse_err = {r1['max_ellipse_err']:.2e}"
    )

    print("\n=== 2. Orthogonal Projection & Least-Squares Normal Equations ===")
    r2 = verify_least_squares_projection()
    p2 = r2["proj_2d"]
    print(
        f"2D line: a={p2['a']}, b={p2['b']} -> x_hat={p2['x_hat']:.4f}, "
        f"p={p2['p']}, r={p2['r']}, a^T r={p2['dot_ar']:.2e}, "
        f"||p||^2+||r||^2={p2['p_norm_sq']:.1f}+{p2['r_norm_sq']:.1f}={p2['b_norm_sq']:.1f}"
    )
    reg = r2["reg_5x2"]
    print(
        f"5x2 reg: x_hat=({reg['x_hat'][0]:.4f}, {reg['x_hat'][1]:.4f}), "
        f"||r||_2={reg['r_norm']:.6f}, ||A^T r||_2={reg['atr_norm']:.2e}, "
        f"pyth_err={reg['pyth_err']:.2e}"
    )
    print(
        f"Projection matrix P: ||P^2-P||_F={reg['p_idem_err']:.2e}, "
        f"||P^T-P||_F={reg['p_sym_err']:.2e}, trace(P)={reg['p_trace']:.4f}"
    )

    print("\n=== 3. 4-Node PageRank Power Iteration (d = 0.85) ===")
    r3 = verify_pagerank_power_iteration()
    print(
        "pi* = [" + ", ".join(f"{x:.6f}" for x in r3["pi_exact"]) + f"], "
        f"stat_err={r3['stat_err']:.2e}"
    )
    print(
        f"|lambda_2(G)| = d/sqrt(2) = {r3['lambda2_abs']:.6f}, "
        f"empirical rate (k=10..30) = {r3['emp_rate']:.6f}, "
        f"init_invariance_err = {r3['init_invariance_err']:.2e}"
    )
    for k, err, vec in r3["checkpoints"]:
        vstr = ", ".join(f"{x:.4f}" for x in vec)
        print(f"  k={k:2d}: ||pi^(k)-pi*||_1 = {err:.6e}  pi=({vstr})")

    print("\n=== 4. 8x8 Low-Rank SVD Energy, Eckart-Young-Mirsky & PCA ===")
    r4 = verify_svd_low_rank_and_pca()
    print(f"Full recon error = {r4['full_recon_err']:.2e}, total energy = {r4['total_energy']:.4f}")
    for st in r4["rank_stats"]:
        print(
            f"  r={st['r']}: sigma={st['sigma']:.4f}, "
            f"energy={st['energy_pct']:.2f}%, "
            f"frob_err={st['frob_err']:.4f}, spec_err={st['spec_err']:.4f}"
        )
    print(
        f"Eckart-Young r=2 check: SVD frob_err={r4['eym_r2_svd']:.4f} "
        f"< best of 200 random rank-2 proj={r4['eym_r2_best_random']:.4f}"
    )
    print(
        f"PCA vs SVD (20x4): max eval diff={r4['pca_eval_err']:.2e}, "
        f"max vec align err={r4['pca_vec_err']:.2e}, "
        f"evals={[round(x, 4) for x in r4['pca_evals']]}"
    )

    print("\n=== 5. LoRA Parameter Compression (d = 4096) ===")
    r5 = verify_lora_compression()
    for row in r5["rows"]:
        print(
            f"  r={row['r']:2d}: trainable={row['lora_params']:7,d} / {row['full_params']:,d} "
            f"({row['pct']:.4f}%), compression={row['ratio']:.1f}x"
        )
    print(
        f"GPT-3 175B (96 layers, d=12288, W_q & W_v, r=4): "
        f"trainable={r5['gpt3_lora_qv_r4']:,d}, ratio={r5['gpt3_ratio']:.1f}x"
    )
    print(
        f"Zero-init diff={r5['init_diff']:.1e}, "
        f"Zero-latency merge err={r5['merge_err']:.2e}"
    )


if __name__ == "__main__":
    main()
