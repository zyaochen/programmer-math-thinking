#!/usr/bin/env python3
"""MATH-04 Numerical Linear Algebra & Sparsity Verification Script (stdlib only).

Covers five self-contained verifications aligned with
book/04-numerical-linear-algebra-and-sparsity.md:
1. 5x5 Hilbert matrix exact inverse (via Fractions), spectral condition number
   kappa_2, right-hand-side 1e-6 perturbation amplification, plus Wilkinson
   no-pivoting LU failure and normal-equations vs Householder QR conditioning.
2. Steepest Descent vs Conjugate Gradient (CG) and Jacobi-preconditioned CG
   on kappa = 100 symmetric positive definite systems (20D) and exact 2-step
   CG convergence on a 2D kappa = 25 quadratic bowl.
3. CSR sparse matrix format, zero-dependency SpMV verification, 10,000 x 10,000
   memory compression ratio (nnz = 100,000), and arithmetic intensity analysis.
4. 6-node two-community barbell graph Laplacian L = D - A, quadratic form
   identity, Fiedler eigenvalue/eigenvector spectral bisection, and GNN
   repeated normalized-adjacency smoothing (over-smoothing variance decay).
"""

from __future__ import annotations

from fractions import Fraction
import math


# ---------------------------------------------------------------------------
# Basic Pure-Python Linear Algebra Helpers
# ---------------------------------------------------------------------------


def dot(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def norm2(u: list[float]) -> float:
    return math.sqrt(dot(u, u))


def matvec(A: list[list[float]], x: list[float]) -> list[float]:
    return [dot(row, x) for row in A]


def vec_add(u: list[float], v: list[float], alpha: float = 1.0) -> list[float]:
    return [a + alpha * b for a, b in zip(u, v)]


def lu_solve_pivoted(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (PA = LU)."""
    n = len(A)
    M = [row[:] for row in A]
    rhs = b[:]
    for k in range(n):
        piv = max(range(k, n), key=lambda i: abs(M[i][k]))
        if abs(M[piv][k]) == 0.0:
            raise ValueError("Singular matrix")
        if piv != k:
            M[k], M[piv] = M[piv], M[k]
            rhs[k], rhs[piv] = rhs[piv], rhs[k]
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            M[i][k] = 0.0
            for j in range(k + 1, n):
                M[i][j] -= factor * M[k][j]
            rhs[i] -= factor * rhs[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i]
    return x


def lu_solve_no_pivot(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination WITHOUT pivoting (for instability demonstration)."""
    n = len(A)
    M = [row[:] for row in A]
    rhs = b[:]
    for k in range(n):
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            M[i][k] = 0.0
            for j in range(k + 1, n):
                M[i][j] -= factor * M[k][j]
            rhs[i] -= factor * rhs[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i]
    return x


def householder_qr_solve(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve overdetermined min ||Ax - b||_2 via Householder QR."""
    m = len(A)
    n = len(A[0])
    R = [row[:] for row in A]
    qty = b[:]
    for k in range(n):
        col = [R[i][k] for i in range(k, m)]
        sigma = norm2(col)
        if sigma == 0.0:
            continue
        sign = 1.0 if col[0] >= 0.0 else -1.0
        v = col[:]
        v[0] += sign * sigma
        v_norm2 = dot(v, v)
        if v_norm2 == 0.0:
            continue
        for j in range(k, n):
            proj = sum(v[i - k] * R[i][j] for i in range(k, m))
            coeff = 2.0 * proj / v_norm2
            for i in range(k, m):
                R[i][j] -= coeff * v[i - k]
        proj_b = sum(v[i - k] * qty[i] for i in range(k, m))
        coeff_b = 2.0 * proj_b / v_norm2
        for i in range(k, m):
            qty[i] -= coeff_b * v[i - k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = qty[i] - sum(R[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / R[i][i]
    return x


def jacobi_symmetric_eigen(
    A: list[list[float]], tol: float = 1e-15, max_sweeps: int = 200
) -> tuple[list[float], list[list[float]]]:
    """Compute all eigenvalues and orthonormal eigenvectors of a symmetric matrix."""
    n = len(A)
    M = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps * n * n):
        p, q, max_val = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(M[i][j]) > max_val:
                    max_val = abs(M[i][j])
                    p, q = i, j
        if max_val < tol:
            break
        app, aqq, apq = M[p][p], M[q][q], M[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (
            1.0 / (tau + math.sqrt(1.0 + tau * tau))
            if tau >= 0.0
            else -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
        )
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        for i in range(n):
            if i != p and i != q:
                mip, miq = M[i][p], M[i][q]
                M[i][p] = M[p][i] = c * mip - s * miq
                M[i][q] = M[q][i] = s * mip + c * miq
        M[p][p] = app - t * apq
        M[q][q] = aqq + t * apq
        M[p][q] = M[q][p] = 0.0
        for i in range(n):
            vip, viq = V[i][p], V[i][q]
            V[i][p] = c * vip - s * viq
            V[i][q] = s * vip + c * viq
    eigvals = [M[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda idx: eigvals[idx])
    eigvals_sorted = [eigvals[idx] for idx in order]
    eigvecs_sorted = [[V[row][idx] for row in range(n)] for idx in order]
    return eigvals_sorted, eigvecs_sorted


# ---------------------------------------------------------------------------
# 1. 5x5 Hilbert Matrix Ill-Conditioning, Pivoting & QR vs Normal Equations
# ---------------------------------------------------------------------------


def exact_hilbert_inverse(n: int) -> list[list[Fraction]]:
    """Compute exact inverse of n x n Hilbert matrix via Gauss-Jordan in Q."""
    aug = [
        [Fraction(1, i + j + 1) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def verify_hilbert_and_stability() -> dict[str, object]:
    """Verify 5x5 Hilbert condition number, 1e-6 perturbation amplification,
    no-pivot LU instability, and Normal Equations vs Householder QR.

    Formula: ||dx|| / ||x|| <= kappa(A) * ||db|| / ||b||.
    """
    n = 5
    H = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
    H_inv_exact = exact_hilbert_inverse(n)
    norm_inf_H = max(sum(Fraction(1, i + j + 1) for j in range(n)) for i in range(n))
    norm_inf_Hinv = max(sum(abs(v) for v in row) for row in H_inv_exact)
    kappa_inf = float(norm_inf_H * norm_inf_Hinv)

    eigvals, eigvecs = jacobi_symmetric_eigen(H)
    lmin, lmax = eigvals[0], eigvals[-1]
    kappa_2 = lmax / lmin

    x_true = [1.0] * n
    b = matvec(H, x_true)
    x_clean = lu_solve_pivoted(H, b)
    clean_rel_err = norm2(vec_add(x_clean, x_true, -1.0)) / norm2(x_true)

    # Perturbation 1: worst-case direction (aligned with smallest eigenvector)
    # scaled so ||db||_2 / ||b||_2 == 1e-6 exactly.
    b_norm = norm2(b)
    v_min = eigvecs[0]
    db_worst = [1e-6 * b_norm * vi for vi in v_min]
    x_pert_worst = lu_solve_pivoted(H, vec_add(b, db_worst))
    rel_dx_worst = norm2(vec_add(x_pert_worst, x_true, -1.0)) / norm2(x_true)
    amp_worst = rel_dx_worst / 1e-6

    # Perturbation 2: single-entry perturbation on b[4] with ||db||_2 / ||b||_2 == 1e-6
    db_e5 = [0.0, 0.0, 0.0, 0.0, 1e-6 * b_norm]
    x_pert_e5 = lu_solve_pivoted(H, vec_add(b, db_e5))
    rel_dx_e5 = norm2(vec_add(x_pert_e5, x_true, -1.0)) / norm2(x_true)
    amp_e5 = rel_dx_e5 / 1e-6

    # Residual check on perturbed solution (small residual != small forward error)
    res_e5 = norm2(vec_add(matvec(H, x_pert_e5), b, -1.0)) / b_norm

    # Wilkinson 2x2 no-pivoting LU failure vs partial pivoting
    eps = 1e-12
    W = [[eps, 1.0], [1.0, 1.0]]
    bw = [1.0, 2.0]
    # Exact solution: x2 = (1 - 2*eps)/(1 - eps), x1 = 1/(1 - eps)
    xw_exact = [1.0 / (1.0 - eps), (1.0 - 2.0 * eps) / (1.0 - eps)]
    xw_nopiv = lu_solve_no_pivot(W, bw)
    xw_piv = lu_solve_pivoted(W, bw)
    err_nopiv = norm2(vec_add(xw_nopiv, xw_exact, -1.0)) / norm2(xw_exact)
    err_piv = norm2(vec_add(xw_piv, xw_exact, -1.0)) / norm2(xw_exact)

    # Normal equations vs Householder QR on Lauchli matrix (eps = 1e-8)
    le = 1e-8
    L_mat = [[1.0, 1.0], [le, 0.0], [0.0, le]]
    # True least squares for b_ls = [2, le, le]: exact x = [1, 1]
    b_ls = [2.0, le, le]
    x_qr = householder_qr_solve(L_mat, b_ls)
    err_qr = norm2(vec_add(x_qr, [1.0, 1.0], -1.0)) / norm2([1.0, 1.0])
    # Form A^T A in IEEE-754 float64: 1 + 1e-16 rounds to 1.0!
    ATA = [
        [sum(L_mat[r][i] * L_mat[r][j] for r in range(3)) for j in range(2)]
        for i in range(2)
    ]
    normal_eq_singular = abs(ATA[0][0] * ATA[1][1] - ATA[0][1] * ATA[1][0]) == 0.0

    assert amp_worst <= kappa_2 * 1.0001
    assert amp_e5 <= kappa_2
    assert normal_eq_singular and err_qr < 1e-14

    return {
        "hilbert_eigvals": eigvals,
        "kappa_2": kappa_2,
        "kappa_inf": kappa_inf,
        "max_exact_inv_entry": max(abs(int(v)) for row in H_inv_exact for v in row),
        "clean_rel_err": clean_rel_err,
        "worst_rel_dx": rel_dx_worst,
        "worst_amp": amp_worst,
        "e5_rel_dx": rel_dx_e5,
        "e5_amp": amp_e5,
        "e5_rel_residual": res_e5,
        "x_pert_e5": x_pert_e5,
        "wilkinson_err_nopiv": err_nopiv,
        "wilkinson_err_piv": err_piv,
        "lauchli_normal_eq_singular": normal_eq_singular,
        "lauchli_qr_err": err_qr,
    }


# ---------------------------------------------------------------------------
# 2. Steepest Descent vs Conjugate Gradient (CG) & Preconditioned CG
# ---------------------------------------------------------------------------


def steepest_descent_spd(
    A: list[list[float]], b: list[float], x0: list[float], tol: float, max_iter: int
) -> tuple[list[float], list[float], list[list[float]]]:
    """Exact line-search steepest descent for SPD Ax = b."""
    x = x0[:]
    r = vec_add(b, matvec(A, x), -1.0)
    r0_norm = norm2(r)
    rel_hist = [1.0]
    traj = [x[:]]
    for _ in range(max_iter):
        if norm2(r) / r0_norm < tol:
            break
        Ar = matvec(A, r)
        alpha = dot(r, r) / dot(r, Ar)
        x = vec_add(x, r, alpha)
        r = vec_add(r, Ar, -alpha)
        rel_hist.append(norm2(r) / r0_norm)
        traj.append(x[:])
    return x, rel_hist, traj


def conjugate_gradient_spd(
    A: list[list[float]], b: list[float], x0: list[float], tol: float, max_iter: int
) -> tuple[list[float], list[float], list[list[float]]]:
    """Hestenes-Stiefel Conjugate Gradient for SPD Ax = b."""
    x = x0[:]
    r = vec_add(b, matvec(A, x), -1.0)
    p = r[:]
    rs_old = dot(r, r)
    r0_norm = math.sqrt(rs_old)
    rel_hist = [1.0]
    traj = [x[:]]
    for _ in range(max_iter):
        if math.sqrt(rs_old) / r0_norm < tol:
            break
        Ap = matvec(A, p)
        alpha = rs_old / dot(p, Ap)
        x = vec_add(x, p, alpha)
        r = vec_add(r, Ap, -alpha)
        rs_new = dot(r, r)
        rel_hist.append(math.sqrt(rs_new) / r0_norm)
        traj.append(x[:])
        if math.sqrt(rs_new) / r0_norm < tol:
            break
        beta = rs_new / rs_old
        p = vec_add(r, p, beta)
        rs_old = rs_new
    return x, rel_hist, traj


def preconditioned_cg_jacobi(
    A: list[list[float]], b: list[float], x0: list[float], tol: float, max_iter: int
) -> tuple[list[float], list[float]]:
    """Jacobi (diagonal) preconditioned Conjugate Gradient for SPD Ax = b."""
    n = len(A)
    inv_diag = [1.0 / A[i][i] for i in range(n)]
    x = x0[:]
    r = vec_add(b, matvec(A, x), -1.0)
    z = [inv_diag[i] * r[i] for i in range(n)]
    p = z[:]
    rz_old = dot(r, z)
    r0_norm = norm2(r)
    rel_hist = [1.0]
    for _ in range(max_iter):
        if norm2(r) / r0_norm < tol:
            break
        Ap = matvec(A, p)
        alpha = rz_old / dot(p, Ap)
        x = vec_add(x, p, alpha)
        r = vec_add(r, Ap, -alpha)
        rel_hist.append(norm2(r) / r0_norm)
        if norm2(r) / r0_norm < tol:
            break
        z = [inv_diag[i] * r[i] for i in range(n)]
        rz_new = dot(r, z)
        beta = rz_new / rz_old
        p = vec_add(z, p, beta)
        rz_old = rz_new
    return x, rel_hist


def verify_cg_vs_sd() -> dict[str, object]:
    """Verify SD vs CG on 2D kappa=25 bowl and 20D kappa=100 SPD systems."""
    # Part A: 2D quadratic bowl kappa = 25, starting from (-3.6, 0.8)
    A2 = [[1.0, 0.0], [0.0, 25.0]]
    b2 = [0.0, 0.0]
    x0_2 = [-3.6, 0.8]
    _, sd2_hist, sd2_traj = steepest_descent_spd(A2, b2, x0_2, tol=1e-6, max_iter=500)
    x_cg2, cg2_hist, cg2_traj = conjugate_gradient_spd(
        A2, b2, x0_2, tol=1e-12, max_iter=10
    )
    assert len(cg2_traj) - 1 == 2 and norm2(x_cg2) < 1e-14

    # Part B: 20D SPD system with exact kappa = 100 (eigenvalues geometrically
    # spaced from 1 to 100, rotated by a deterministic orthogonal Householder
    # transform so the matrix is dense and non-diagonal).
    n = 20
    eigs = [100.0 ** (i / (n - 1)) for i in range(n)]
    # Build orthogonal matrix Q = I - 2 u u^T / ||u||^2
    u = [math.sin(1.3 * (i + 1)) + 0.5 for i in range(n)]
    u_n2 = dot(u, u)
    Q = [
        [(1.0 if i == j else 0.0) - 2.0 * u[i] * u[j] / u_n2 for j in range(n)]
        for i in range(n)
    ]
    A20 = [
        [sum(Q[i][k] * eigs[k] * Q[j][k] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]
    x_true = [1.0 if i % 2 == 0 else -0.5 for i in range(n)]
    b20 = matvec(A20, x_true)
    x0_20 = [0.0] * n

    x_sd20, sd20_hist, _ = steepest_descent_spd(A20, b20, x0_20, tol=1e-6, max_iter=2000)
    x_cg20, cg20_hist, _ = conjugate_gradient_spd(A20, b20, x0_20, tol=1e-6, max_iter=100)

    # Part C: 20D diagonally scaled SPD system (kappa = 100) where Jacobi
    # preconditioning collapses kappa from 100 down to ~1.73
    D_scale = [10.0 ** (i / (n - 1)) for i in range(n)]  # entries 1..10
    # Base matrix B = tridiagonal (diag 1.0, off-diag -0.15) -> well-conditioned
    A_diag_dom = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            base = 1.0 if i == j else (-0.15 if abs(i - j) == 1 else 0.0)
            A_diag_dom[i][j] = D_scale[i] * base * D_scale[j]
    eig_dd, _ = jacobi_symmetric_eigen(A_diag_dom)
    kappa_dd_raw = eig_dd[-1] / eig_dd[0]
    # Preconditioned matrix M^{-1/2} A M^{-1/2} = base tridiagonal
    B_base = [
        [1.0 if i == j else (-0.15 if abs(i - j) == 1 else 0.0) for j in range(n)]
        for i in range(n)
    ]
    eig_base, _ = jacobi_symmetric_eigen(B_base)
    kappa_dd_prec = eig_base[-1] / eig_base[0]
    b_dd = matvec(A_diag_dom, x_true)
    _, cg_dd_hist, _ = conjugate_gradient_spd(A_diag_dom, b_dd, x0_20, tol=1e-6, max_iter=100)
    _, pcg_dd_hist = preconditioned_cg_jacobi(A_diag_dom, b_dd, x0_20, tol=1e-6, max_iter=100)

    sd_err = norm2(vec_add(x_sd20, x_true, -1.0)) / norm2(x_true)
    cg_err = norm2(vec_add(x_cg20, x_true, -1.0)) / norm2(x_true)
    assert sd_err < 1e-4 and cg_err < 1e-5

    return {
        "sd2_steps": len(sd2_hist) - 1,
        "cg2_steps": len(cg2_hist) - 1,
        "sd2_traj_first8": sd2_traj[:9],
        "cg2_traj": cg2_traj,
        "kappa_20d": eigs[-1] / eigs[0],
        "sd20_steps": len(sd20_hist) - 1,
        "cg20_steps": len(cg20_hist) - 1,
        "sd20_hist": sd20_hist,
        "cg20_hist": cg20_hist,
        "sd_rate_theory": (100.0 - 1.0) / (100.0 + 1.0),
        "cg_rate_theory": (math.sqrt(100.0) - 1.0) / (math.sqrt(100.0) + 1.0),
        "kappa_dd_raw": kappa_dd_raw,
        "kappa_dd_prec": kappa_dd_prec,
        "cg_dd_steps": len(cg_dd_hist) - 1,
        "pcg_dd_steps": len(pcg_dd_hist) - 1,
    }


# ---------------------------------------------------------------------------
# 3. CSR Sparse Format, Hand-Written SpMV & Memory Bandwidth Compression
# ---------------------------------------------------------------------------


def dense_to_csr(
    A: list[list[float]],
) -> tuple[list[float], list[int], list[int]]:
    """Convert dense matrix to Compressed Sparse Row (val, col_idx, row_ptr)."""
    val: list[float] = []
    col_idx: list[int] = []
    row_ptr: list[int] = [0]
    for row in A:
        for j, v in enumerate(row):
            if v != 0.0:
                val.append(v)
                col_idx.append(j)
        row_ptr.append(len(val))
    return val, col_idx, row_ptr


def spmv_csr(
    val: list[float], col_idx: list[int], row_ptr: list[int], x: list[float]
) -> list[float]:
    """Compute y = A x directly from CSR arrays."""
    m = len(row_ptr) - 1
    y = [0.0] * m
    for i in range(m):
        acc = 0.0
        for p in range(row_ptr[i], row_ptr[i + 1]):
            acc += val[p] * x[col_idx[p]]
        y[i] = acc
    return y


def verify_csr_and_spmv() -> dict[str, object]:
    """Verify CSR SpMV exactness and 10,000x10,000 sparse memory/bandwidth math."""
    sample = [
        [4.0, 0.0, 0.0, -1.0],
        [0.0, 5.0, -2.0, 0.0],
        [0.0, 0.0, 6.0, 0.0],
        [-1.0, 0.0, 3.0, 7.0],
    ]
    x_s = [1.0, 2.0, 3.0, 4.0]
    val, col_idx, row_ptr = dense_to_csr(sample)
    y_csr = spmv_csr(val, col_idx, row_ptr, x_s)
    y_dense = matvec(sample, x_s)
    max_diff = max(abs(a - b) for a, b in zip(y_csr, y_dense))
    assert max_diff == 0.0

    # Large-scale calculation: N = 10,000, 10 nonzeros per row
    N = 10_000
    nnz_per_row = 10
    nnz = N * nnz_per_row
    dense_bytes = N * N * 8  # float64
    csr_bytes = nnz * 8 + nnz * 4 + (N + 1) * 4  # float64 val + int32 col/row_ptr
    coo_bytes = nnz * (8 + 4 + 4)  # float64 val + int32 row + int32 col
    compression_csr = dense_bytes / csr_bytes
    compression_coo = dense_bytes / coo_bytes

    # Arithmetic intensity for SpMV (2 FLOPs per nonzero):
    # Optimistic (x cached, 1 read per x entry): 8*nnz + 4*nnz + 4*(N+1) + 8*N (read x) + 8*N (write y)
    flops = 2 * nnz
    bytes_best = nnz * 12 + (N + 1) * 4 + 16 * N
    # Pessimistic (every x[col_idx[p]] misses cache -> +8 bytes per nnz):
    bytes_worst = nnz * 20 + (N + 1) * 4 + 8 * N
    ai_best = flops / bytes_best
    ai_worst = flops / bytes_worst

    return {
        "sample_val": val,
        "sample_col_idx": col_idx,
        "sample_row_ptr": row_ptr,
        "sample_y": y_csr,
        "spmv_max_diff": max_diff,
        "N": N,
        "nnz": nnz,
        "density_pct": 100.0 * nnz / (N * N),
        "dense_bytes": dense_bytes,
        "csr_bytes": csr_bytes,
        "coo_bytes": coo_bytes,
        "compression_csr": compression_csr,
        "compression_coo": compression_coo,
        "ai_best_flops_per_byte": ai_best,
        "ai_worst_flops_per_byte": ai_worst,
    }


# ---------------------------------------------------------------------------
# 4. 6-Node Two-Community Barbell Graph Laplacian, Fiedler & GNN Over-Smoothing
# ---------------------------------------------------------------------------


def verify_graph_laplacian_and_oversmoothing() -> dict[str, object]:
    """Verify L = D - A quadratic form, Fiedler bisection, and GCN over-smoothing."""
    n = 6
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    A = [[0.0] * n for _ in range(n)]
    for u, v in edges:
        A[u][v] = 1.0
        A[v][u] = 1.0
    deg = [sum(row) for row in A]
    L = [
        [(deg[i] if i == j else 0.0) - A[i][j] for j in range(n)]
        for i in range(n)
    ]

    eigvals, eigvecs = jacobi_symmetric_eigen(L)
    # Canonical sign for Fiedler vector: make v2[0] > 0
    v2 = eigvecs[1][:]
    if v2[0] < 0:
        v2 = [-x for x in v2]
    partition = ["C1" if x > 0 else "C2" for x in v2]
    assert partition == ["C1", "C1", "C1", "C2", "C2", "C2"]

    # Quadratic form identity check on two test signals
    x_step = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]
    x_noisy = [1.4, 0.8, 0.9, -0.7, -1.3, -1.1]
    quad_step = dot(x_step, matvec(L, x_step))
    edge_sum_step = sum((x_step[u] - x_step[v]) ** 2 for u, v in edges)
    quad_noisy = dot(x_noisy, matvec(L, x_noisy))
    edge_sum_noisy = sum((x_noisy[u] - x_noisy[v]) ** 2 for u, v in edges)
    assert abs(quad_step - edge_sum_step) < 1e-12
    assert abs(quad_noisy - edge_sum_noisy) < 1e-12

    # Kipf & Welling (2017) renormalized propagation operator:
    # A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}
    A_tilde = [[A[i][j] + (1.0 if i == j else 0.0) for j in range(n)] for i in range(n)]
    d_tilde = [sum(row) for row in A_tilde]
    A_hat = [
        [A_tilde[i][j] / math.sqrt(d_tilde[i] * d_tilde[j]) for j in range(n)]
        for i in range(n)
    ]
    # Random-walk smoothing operator P_rw = D_tilde^{-1} A_tilde (Li et al. 2018)
    P_rw = [[A_tilde[i][j] / d_tilde[i] for j in range(n)] for i in range(n)]

    eig_ahat, _ = jacobi_symmetric_eigen(A_hat)
    second_largest_ahat = sorted(eig_ahat, reverse=True)[1]

    # Measure repeated smoothing on x_noisy under P_rw (converges to constant vector)
    # and under A_hat (converges to span(d_tilde^{1/2})).
    def variance(vec: list[float]) -> float:
        mu = sum(vec) / len(vec)
        return sum((z - mu) ** 2 for z in vec) / len(vec)

    def intra_community_var(vec: list[float]) -> float:
        c1, c2 = vec[:3], vec[3:]
        m1, m2 = sum(c1) / 3.0, sum(c2) / 3.0
        return (
            sum((z - m1) ** 2 for z in c1) + sum((z - m2) ** 2 for z in c2)
        ) / 6.0

    def inter_community_gap(vec: list[float]) -> float:
        return abs(sum(vec[:3]) / 3.0 - sum(vec[3:]) / 3.0)

    # Track P_rw^k x_noisy for k = 0..30
    xk_rw = x_noisy[:]
    rw_trace: list[dict[str, float]] = []
    for k in range(31):
        energy = dot(xk_rw, matvec(L, xk_rw))
        rw_trace.append(
            {
                "k": k,
                "var_total": variance(xk_rw),
                "var_intra": intra_community_var(xk_rw),
                "inter_gap": inter_community_gap(xk_rw),
                "dirichlet_energy": energy,
            }
        )
        xk_rw = matvec(P_rw, xk_rw)

    # Track A_hat^k x_noisy (and degree-normalized cosine similarity to stationary d_tilde^{1/2})
    xk_sym = x_noisy[:]
    sym_trace: list[dict[str, float]] = []
    d_sqrt = [math.sqrt(d) for d in d_tilde]
    d_sqrt_norm = norm2(d_sqrt)
    for k in range(31):
        # Project out stationary direction span(d_tilde^{1/2}) to measure remaining discriminative norm
        proj = dot(xk_sym, d_sqrt) / (d_sqrt_norm ** 2)
        perp = [xk_sym[i] - proj * d_sqrt[i] for i in range(n)]
        # Also evaluate degree-unscaled representation z_i = x_i / sqrt(d_tilde_i)
        z = [xk_sym[i] / d_sqrt[i] for i in range(n)]
        sym_trace.append(
            {
                "k": k,
                "perp_norm": norm2(perp),
                "unscaled_var": variance(z),
                "inter_gap": inter_community_gap(z),
            }
        )
        xk_sym = matvec(A_hat, xk_sym)

    return {
        "degrees": deg,
        "laplacian": L,
        "laplacian_eigvals": eigvals,
        "fiedler_val": eigvals[1],
        "fiedler_vec": v2,
        "partition": partition,
        "quad_step": quad_step,
        "quad_noisy": quad_noisy,
        "ahat_eigvals": eig_ahat,
        "ahat_lambda2": second_largest_ahat,
        "rw_trace": rw_trace,
        "sym_trace": sym_trace,
    }


def main() -> None:
    print("=== 1. Hilbert 5x5 Ill-Conditioning, Pivoting & QR ===")
    r1 = verify_hilbert_and_stability()
    print("  H_5 eigenvalues:", [f"{v:.6e}" for v in r1["hilbert_eigvals"]])
    print(f"  kappa_2(H_5)   = {r1['kappa_2']:.4f}")
    print(f"  kappa_inf(H_5) = {r1['kappa_inf']:.4f}")
    print(f"  max |H_5^-1|   = {r1['max_exact_inv_entry']}")
    print(f"  clean rel err  = {r1['clean_rel_err']:.3e}")
    print(f"  worst-dir 1e-6: rel_dx = {r1['worst_rel_dx']:.6f}, amp = {r1['worst_amp']:.2f}x")
    print(f"  e5-entry  1e-6: rel_dx = {r1['e5_rel_dx']:.6f}, amp = {r1['e5_amp']:.2f}x, rel_res = {r1['e5_rel_residual']:.3e}")
    print(f"  x_pert_e5      = {[round(v, 5) for v in r1['x_pert_e5']]}")
    print(f"  Wilkinson 2x2 (eps=1e-12): no-pivot err = {r1['wilkinson_err_nopiv']:.3e}, pivoted err = {r1['wilkinson_err_piv']:.3e}")
    print(f"  Lauchli (eps=1e-8): normal eq singular = {r1['lauchli_normal_eq_singular']}, QR rel err = {r1['lauchli_qr_err']:.3e}")

    print("\n=== 2. Steepest Descent vs CG & Preconditioned CG ===")
    r2 = verify_cg_vs_sd()
    print(f"  2D bowl (kappa=25): SD steps = {r2['sd2_steps']}, CG steps = {r2['cg2_steps']}")
    print("  SD 2D first 7 pts:", [[round(c, 3) for c in p] for p in r2["sd2_traj_first8"][:7]])
    print("  CG 2D exact pts:  ", [[round(c, 4) for c in p] for p in r2["cg2_traj"]])
    print(f"  20D SPD (kappa={r2['kappa_20d']:.1f}, tol=1e-6): SD steps = {r2['sd20_steps']}, CG steps = {r2['cg20_steps']}")
    print(f"  Theory factor/step: SD = {r2['sd_rate_theory']:.4f}, CG = {r2['cg_rate_theory']:.4f}")
    print("  CG 20D rel residuals (k=0..20):", [f"{v:.2e}" for v in r2["cg20_hist"]])
    print("  SD 20D rel residuals (k=0,5,10,20,40,80,150,300):", [f"{r2['sd20_hist'][k]:.2e}" for k in [0, 5, 10, 20, 40, 80, 150, 300] if k < len(r2["sd20_hist"])])
    print(f"  Diag-scaled 20D: raw kappa = {r2['kappa_dd_raw']:.2f} -> Jacobi prec kappa = {r2['kappa_dd_prec']:.2f}")
    print(f"  Diag-scaled 20D steps (tol=1e-6): unpreconditioned CG = {r2['cg_dd_steps']}, Jacobi PCG = {r2['pcg_dd_steps']}")

    print("\n=== 3. CSR Sparse Format, SpMV & Memory Bandwidth ===")
    r3 = verify_csr_and_spmv()
    print(f"  4x4 CSR val     = {r3['sample_val']}")
    print(f"  4x4 CSR col_idx = {r3['sample_col_idx']}")
    print(f"  4x4 CSR row_ptr = {r3['sample_row_ptr']}")
    print(f"  4x4 SpMV y      = {r3['sample_y']} (max_diff = {r3['spmv_max_diff']})")
    print(f"  10000x10000 (nnz={r3['nnz']:,}, density={r3['density_pct']:.2f}%):")
    print(f"    Dense float64 = {r3['dense_bytes']:,} B ({r3['dense_bytes']/1e6:.2f} MB)")
    print(f"    CSR           = {r3['csr_bytes']:,} B ({r3['csr_bytes']/1e6:.4f} MB) -> {r3['compression_csr']:.2f}x smaller")
    print(f"    COO           = {r3['coo_bytes']:,} B ({r3['coo_bytes']/1e6:.2f} MB) -> {r3['compression_coo']:.2f}x smaller")
    print(f"    SpMV AI       = {r3['ai_worst_flops_per_byte']:.4f} .. {r3['ai_best_flops_per_byte']:.4f} FLOP/Byte")

    print("\n=== 4. 6-Node Barbell Graph Laplacian, Fiedler & GNN Over-Smoothing ===")
    r4 = verify_graph_laplacian_and_oversmoothing()
    print("  Laplacian eigenvalues:", [round(v, 5) for v in r4["laplacian_eigvals"]])
    print(f"  Fiedler lambda_2 = {r4['fiedler_val']:.6f}")
    print("  Fiedler vector v2:", [round(v, 4) for v in r4["fiedler_vec"]])
    print("  Spectral partition:", r4["partition"])
    print(f"  Quadratic form: x_step^T L x_step = {r4['quad_step']:.4f}, x_noisy^T L x_noisy = {r4['quad_noisy']:.4f}")
    print(f"  A_hat eigenvalues: {[round(v, 4) for v in r4['ahat_eigvals']]} (lambda_2 = {r4['ahat_lambda2']:.4f})")
    print("  P_rw^k smoothing trace (k, var_total, var_intra, inter_gap, dirichlet_E):")
    for k in [0, 1, 2, 4, 8, 12, 20, 30]:
        t = r4["rw_trace"][k]
        print(
            f"    k={k:2d}: var_total={t['var_total']:.5f}, var_intra={t['var_intra']:.5f}, "
            f"inter_gap={t['inter_gap']:.5f}, E={t['dirichlet_energy']:.5f}"
        )
    print("  A_hat^k (GCN) smoothing trace (k, perp_norm, unscaled_var, inter_gap):")
    for k in [0, 1, 2, 4, 8, 12, 20, 30]:
        t = r4["sym_trace"][k]
        print(
            f"    k={k:2d}: perp_norm={t['perp_norm']:.5f}, unscaled_var={t['unscaled_var']:.5f}, "
            f"inter_gap={t['inter_gap']:.5f}"
        )


if __name__ == "__main__":
    main()
