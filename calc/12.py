#!/usr/bin/env python3
"""MATH-12 numerical verification script (Python standard library only).

Covers four core empirical modules for:
  "High-Dimensional Geometry, Gradient Flow, and Scaling Laws"
  1. High-dimensional measure concentration:
     - Hypersphere outer shell volume fraction 1 - (1 - eps)^d
     - Standard Gaussian radial concentration ||x||_2 / sqrt(d)
     - Random unit vector pairwise cosine std vs exact 1 / sqrt(d)
     - Near-orthogonal packing lower bound exp(d * eps^2 / 4) (Superposition)
  2. Johnson-Lindenstrauss (JL) random projection:
     - Dasgupta & Gupta (2003) dimension bound k >= 4 ln(n) / (eps^2/2 - eps^3/3)
     - Empirical 1000-D -> k-D squared-distance distortion across k in {32, 64, 128, 256}
  3. 50-layer deep network forward variance & backward gradient flow:
     - Pure multiplicative ReLU chain: under-init, Xavier (1/sqrt(n)), He (sqrt(2/n))
     - Residual networks: unscaled residual, 1/sqrt(L)-scaled residual,
       Post-RMSNorm vs Pre-RMSNorm (+ final RMSNorm & 1/sqrt(L) scaling)
       reporting both activation variance, dL/dx_l norm, and weight gradient ||dL/dW_l||_F
  4. Chinchilla neural scaling laws (Hoffmann et al., 2022) Lagrangian optimization:
     - Exact exponents a = beta/(alpha+beta), b = alpha/(alpha+beta), constant G
     - Compute-optimal N*(C), D*(C), D*/N*, and minimum loss L*(C) for C in [1e21, 1e24]
     - Iso-FLOP loss valley sweep at C = 5.76e23 FLOPs (Chinchilla / Gopher scale)
"""

from __future__ import annotations

import math
import random
import statistics


def high_dim_concentration(seed: int = 42) -> list[dict[str, float]]:
    """Verify hypersphere shell volume, Gaussian soap-bubble, and cosine concentration.

    Formulas:
      - Shell volume fraction: V_shell / V_ball = 1 - (1 - eps)^d
      - For x ~ N(0, I_d): E[||x||^2] = d, Std(||x|| / sqrt(d)) ~ 1 / sqrt(2d)
      - For independent uniform u, v on S^{d-1}: E[u^T v] = 0, Std(u^T v) = 1 / sqrt(d)
    """
    rng = random.Random(seed)
    dims = [2, 10, 50, 100, 500, 1000]
    n_gauss = 2000
    n_unit = 160  # C(160, 2) = 12,720 pairs
    results: list[dict[str, float]] = []

    for d in dims:
        shell_1pct = 1.0 - (1.0 - 0.01) ** d
        shell_5pct = 1.0 - (1.0 - 0.05) ** d

        # Standard Gaussian radial ratios ||x||_2 / sqrt(d)
        ratios: list[float] = []
        inv_sqrt_d = 1.0 / math.sqrt(d)
        for _ in range(n_gauss):
            sq = 0.0
            for _ in range(d):
                z = rng.gauss(0.0, 1.0)
                sq += z * z
            ratios.append(math.sqrt(sq) * inv_sqrt_d)
        r_mean = statistics.mean(ratios)
        r_std = statistics.stdev(ratios)
        r_in_10pct = sum(1 for r in ratios if abs(r - 1.0) <= 0.10) / n_gauss

        # Random unit vectors on S^{d-1}
        vecs: list[list[float]] = []
        for _ in range(n_unit):
            v = [rng.gauss(0.0, 1.0) for _ in range(d)]
            norm = math.sqrt(sum(x * x for x in v))
            vecs.append([x / norm for x in v])

        cosines: list[float] = []
        for i in range(n_unit):
            vi = vecs[i]
            for j in range(i + 1, n_unit):
                vj = vecs[j]
                cosines.append(sum(a * b for a, b in zip(vi, vj)))

        cos_std_emp = statistics.stdev(cosines)
        cos_std_thy = 1.0 / math.sqrt(d)
        cos_within_01 = sum(1 for c in cosines if abs(c) <= 0.10) / len(cosines)
        cos_max_abs = max(abs(c) for c in cosines)

        results.append(
            {
                "d": float(d),
                "shell_1pct": shell_1pct,
                "shell_5pct": shell_5pct,
                "gauss_r_mean": r_mean,
                "gauss_r_std": r_std,
                "gauss_r_std_asymp": 1.0 / math.sqrt(2.0 * d),
                "gauss_in_10pct": r_in_10pct,
                "cos_std_emp": cos_std_emp,
                "cos_std_thy": cos_std_thy,
                "cos_within_01": cos_within_01,
                "cos_max_abs": cos_max_abs,
            }
        )
    return results


def near_orthogonal_capacity() -> list[dict[str, float]]:
    """Probabilistic lower bound on mutually eps-nearly-orthogonal unit vectors in R^d.

    Using spherical concentration P(|u^T v| > eps) <= 2 exp(-d * eps^2 / 2),
    union bound over M(M-1)/2 pairs yields M >= floor(exp(d * eps^2 / 4)).
    """
    cases = [
        (100, 0.20),
        (100, 0.30),
        (512, 0.15),
        (512, 0.20),
        (1000, 0.15),
        (1000, 0.20),
        (1000, 0.30),
    ]
    out: list[dict[str, float]] = []
    for d, eps in cases:
        exponent = d * eps * eps / 4.0
        log10_m = exponent / math.log(10.0)
        m_bound = math.exp(exponent)
        out.append(
            {
                "d": float(d),
                "eps": eps,
                "exponent": exponent,
                "log10_M": log10_m,
                "M_bound": m_bound,
            }
        )
    return out


def jl_projection_experiment(
    seed: int = 42,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Verify Dasgupta-Gupta JL lower bound and empirical 1000-D -> k-D distortion.

    Dasgupta & Gupta (2003) bound:
      k >= ceil(4 * ln(n) / (eps^2 / 2 - eps^3 / 3))
    Empirical experiment:
      n = 80 points in R^1000 projected via R in R^{k x d}, R_{ij} ~ N(0, 1/k).
      Squared-distance ratio r = ||Rx_i - Rx_j||^2 / ||x_i - x_j||^2 has
      E[r] = 1, Std(r) = sqrt(2 / k).
    """
    bounds: list[dict[str, float]] = []
    for n in [1000, 10000, 1000000]:
        for eps in [0.1, 0.2, 0.3]:
            denom = (eps * eps) / 2.0 - (eps**3) / 3.0
            k_min = math.ceil(4.0 * math.log(n) / denom)
            bounds.append({"n": float(n), "eps": eps, "k_min": float(k_min)})

    rng = random.Random(seed)
    n_pts = 80
    d_orig = 1000
    pts = [[rng.gauss(0.0, 1.0) for _ in range(d_orig)] for _ in range(n_pts)]

    orig_sq: list[float] = []
    for i in range(n_pts):
        pi = pts[i]
        for j in range(i + 1, n_pts):
            pj = pts[j]
            orig_sq.append(sum((a - b) * (a - b) for a, b in zip(pi, pj)))

    emp_results: list[dict[str, float]] = []
    for k in [32, 64, 128, 256]:
        scale = 1.0 / math.sqrt(k)
        proj_pts: list[list[float]] = [[0.0] * k for _ in range(n_pts)]
        for row_idx in range(k):
            r_row = [rng.gauss(0.0, scale) for _ in range(d_orig)]
            for p_idx in range(n_pts):
                proj_pts[p_idx][row_idx] = sum(
                    a * b for a, b in zip(r_row, pts[p_idx])
                )

        ratios: list[float] = []
        abs_distortions: list[float] = []
        idx = 0
        for i in range(n_pts):
            qi = proj_pts[i]
            for j in range(i + 1, n_pts):
                qj = proj_pts[j]
                proj_sq = sum((a - b) * (a - b) for a, b in zip(qi, qj))
                r = proj_sq / orig_sq[idx]
                ratios.append(r)
                abs_distortions.append(abs(r - 1.0))
                idx += 1

        abs_distortions.sort()
        p95 = abs_distortions[int(0.95 * len(abs_distortions))]
        within_20 = sum(1 for e in abs_distortions if e <= 0.20) / len(abs_distortions)
        within_30 = sum(1 for e in abs_distortions if e <= 0.30) / len(abs_distortions)
        emp_results.append(
            {
                "k": float(k),
                "ratio_mean": statistics.mean(ratios),
                "ratio_std_emp": statistics.stdev(ratios),
                "ratio_std_thy": math.sqrt(2.0 / k),
                "p95_abs_err": p95,
                "max_abs_err": abs_distortions[-1],
                "within_20pct": within_20,
                "within_30pct": within_30,
            }
        )
    return bounds, emp_results


def _matvec(w: list[list[float]], x: list[float]) -> list[float]:
    return [sum(wij * xj for wij, xj in zip(row, x)) for row in w]


def _matTvec(w: list[list[float]], g: list[float]) -> list[float]:
    n = len(w[0])
    out = [0.0] * n
    for i, row in enumerate(w):
        gi = g[i]
        for j, wij in enumerate(row):
            out[j] += wij * gi
    return out


def _rms_norm_forward(x: list[float], eps: float = 1e-8) -> tuple[list[float], float]:
    n = len(x)
    ms = sum(v * v for v in x) / n + eps
    rms = math.sqrt(ms)
    return [v / rms for v in x], rms


def _rms_norm_backward(x: list[float], rms: float, g_out: list[float]) -> list[float]:
    """Exact VJP of y = x / rms(x), where rms = sqrt(mean(x^2) + eps)."""
    n = len(x)
    dot = sum(xi * gi for xi, gi in zip(x, g_out))
    coeff = dot / (n * (rms**3))
    inv_rms = 1.0 / rms
    return [gi * inv_rms - coeff * xi for xi, gi in zip(x, g_out)]


def deep_gradient_flow_experiment(
    depth: int = 50, width: int = 64, n_trials: int = 8, seed: int = 42
) -> tuple[dict[str, dict[int, tuple[float, float]]], dict[str, dict[int, float]]]:
    """Simulate 50-layer forward activation variance, dL/dx_l norm, and weight grad norm.

    Compares 7 regimes (geometric mean across n_trials fixed-seed runs):
      1. relu_under:     Pure ReLU, std = 0.7 / sqrt(n)  (severe vanishing)
      2. relu_xavier:    Pure ReLU, std = 1.0 / sqrt(n)  (Xavier ignores ReLU 1/2 factor)
      3. relu_he:        Pure ReLU, std = sqrt(2 / n)    (He critical variance conservation)
      4. res_unscaled:   Linear residual x_{l+1} = x_l + W_l x_l, std = 1/sqrt(n)
      5. res_scaled:     Linear residual x_{l+1} = x_l + (1/sqrt(L)) W_l x_l
      6. post_ln:        Post-RMSNorm residual x_{l+1} = RMSNorm(x_l + W_l x_l)
      7. pre_ln:         Pre-RMSNorm residual + Final RMSNorm (Xiong et al. 2020):
                         x_{l+1} = x_l + W_l RMSNorm(x_l), y = RMSNorm(x_L)
      8. pre_ln_scaled:  Pre-RMSNorm + 1/sqrt(L) residual scaling + Final RMSNorm:
                         x_{l+1} = x_l + (1/sqrt(L)) W_l RMSNorm(x_l), y = RMSNorm(x_L)

    For rank-1 outer product dL/dW_l = g_branch_l * h_l^T, its Frobenius norm equals
    ||g_branch_l||_2 * ||h_l||_2.
    """
    rng = random.Random(seed)
    checkpoints = [0, 5, 10, 20, 30, 40, 50]
    w_checkpoints = [0, 9, 19, 29, 39, 49]  # 0-indexed layer weights W_l (1st..50th layer)
    regimes = [
        "relu_under",
        "relu_xavier",
        "relu_he",
        "res_unscaled",
        "res_scaled",
        "post_ln",
        "pre_ln",
        "pre_ln_scaled",
    ]
    accum_var: dict[str, dict[int, list[float]]] = {
        r: {c: [] for c in checkpoints} for r in regimes
    }
    accum_grad: dict[str, dict[int, list[float]]] = {
        r: {c: [] for c in checkpoints} for r in regimes
    }
    accum_wgrad: dict[str, dict[int, list[float]]] = {
        r: {c: [] for c in w_checkpoints} for r in ["post_ln", "pre_ln", "pre_ln_scaled"]
    }

    inv_sqrt_n = 1.0 / math.sqrt(width)
    he_std = math.sqrt(2.0 / width)
    res_scale = 1.0 / math.sqrt(depth)

    for _ in range(n_trials):
        x0 = [rng.gauss(0.0, 1.0) for _ in range(width)]
        x0_rms = math.sqrt(sum(v * v for v in x0) / width)
        x0 = [v / x0_rms for v in x0]

        g_top = [rng.gauss(0.0, 1.0) for _ in range(width)]
        g_norm = math.sqrt(sum(v * v for v in g_top))
        g_top = [v / g_norm for v in g_top]

        base_weights = [
            [[rng.gauss(0.0, 1.0) for _ in range(width)] for _ in range(width)]
            for _ in range(depth)
        ]

        # 1-3: Pure multiplicative ReLU networks
        for name, std in [
            ("relu_under", 0.7 * inv_sqrt_n),
            ("relu_xavier", inv_sqrt_n),
            ("relu_he", he_std),
        ]:
            xs = [x0]
            masks: list[list[float]] = []
            x = x0
            for l in range(depth):
                w = [[v * std for v in row] for row in base_weights[l]]
                z = _matvec(w, x)
                mask = [1.0 if zi > 0.0 else 0.0 for zi in z]
                x = [zi if zi > 0.0 else 0.0 for zi in z]
                masks.append(mask)
                xs.append(x)

            grads: list[list[float]] = [[]] * (depth + 1)
            g = g_top
            grads[depth] = g
            for l in range(depth - 1, -1, -1):
                g_pre = [gi * mi for gi, mi in zip(g, masks[l])]
                w = [[v * std for v in row] for row in base_weights[l]]
                g = _matTvec(w, g_pre)
                grads[l] = g

            for c in checkpoints:
                accum_var[name][c].append(max(sum(v * v for v in xs[c]) / width, 1e-300))
                accum_grad[name][c].append(max(math.sqrt(sum(v * v for v in grads[c])), 1e-300))

        # 4 & 5: Pure linear residual (unscaled vs 1/sqrt(L)-scaled)
        for name, alpha in [("res_unscaled", 1.0), ("res_scaled", res_scale)]:
            xs = [x0]
            x = x0
            for l in range(depth):
                w = [[v * inv_sqrt_n * alpha for v in row] for row in base_weights[l]]
                fx = _matvec(w, x)
                x = [a + b for a, b in zip(x, fx)]
                xs.append(x)
            grads = [[]] * (depth + 1)
            g = g_top
            grads[depth] = g
            for l in range(depth - 1, -1, -1):
                w = [[v * inv_sqrt_n * alpha for v in row] for row in base_weights[l]]
                gw = _matTvec(w, g)
                g = [a + b for a, b in zip(g, gw)]
                grads[l] = g
            for c in checkpoints:
                accum_var[name][c].append(sum(v * v for v in xs[c]) / width)
                accum_grad[name][c].append(math.sqrt(sum(v * v for v in grads[c])))

        # 6: Post-RMSNorm residual: x_{l+1} = RMSNorm(x_l + W_l x_l)
        xs = [x0]
        pre_norms: list[list[float]] = []
        rmss: list[float] = []
        x = x0
        for l in range(depth):
            w = [[v * inv_sqrt_n for v in row] for row in base_weights[l]]
            fx = _matvec(w, x)
            u = [a + b for a, b in zip(x, fx)]
            y, rms = _rms_norm_forward(u)
            pre_norms.append(u)
            rmss.append(rms)
            x = y
            xs.append(x)
        grads = [[]] * (depth + 1)
        g = g_top
        grads[depth] = g
        for l in range(depth - 1, -1, -1):
            gu = _rms_norm_backward(pre_norms[l], rmss[l], g)
            if l in accum_wgrad["post_ln"]:
                gu_norm = math.sqrt(sum(v * v for v in gu))
                xl_norm = math.sqrt(sum(v * v for v in xs[l]))
                accum_wgrad["post_ln"][l].append(gu_norm * xl_norm)
            w = [[v * inv_sqrt_n for v in row] for row in base_weights[l]]
            gw = _matTvec(w, gu)
            g = [a + b for a, b in zip(gu, gw)]
            grads[l] = g
        for c in checkpoints:
            accum_var["post_ln"][c].append(sum(v * v for v in xs[c]) / width)
            accum_grad["post_ln"][c].append(math.sqrt(sum(v * v for v in grads[c])))

        # 7 & 8: Pre-RMSNorm (+ Final RMSNorm), unscaled vs 1/sqrt(L)-scaled
        for name, alpha in [("pre_ln", 1.0), ("pre_ln_scaled", res_scale)]:
            xs = [x0]
            xns: list[list[float]] = []
            rmss_pre: list[float] = []
            x = x0
            for l in range(depth):
                xn, rms = _rms_norm_forward(x)
                xns.append(xn)
                rmss_pre.append(rms)
                w = [[v * inv_sqrt_n * alpha for v in row] for row in base_weights[l]]
                fx = _matvec(w, xn)
                x = [a + b for a, b in zip(x, fx)]
                xs.append(x)
            _, rms_final = _rms_norm_forward(x)

            grads = [[]] * (depth + 1)
            # Backprop through Final RMSNorm (present in GPT-2 / Pre-LN Transformers)
            g = _rms_norm_backward(xs[depth], rms_final, g_top)
            grads[depth] = g
            for l in range(depth - 1, -1, -1):
                if l in accum_wgrad[name]:
                    g_norm_l = math.sqrt(sum(v * v for v in g))
                    xn_norm = math.sqrt(sum(v * v for v in xns[l]))
                    accum_wgrad[name][l].append(g_norm_l * xn_norm * alpha)
                w = [[v * inv_sqrt_n * alpha for v in row] for row in base_weights[l]]
                g_xn = _matTvec(w, g)
                g_branch = _rms_norm_backward(xs[l], rmss_pre[l], g_xn)
                g = [a + b for a, b in zip(g, g_branch)]
                grads[l] = g
            for c in checkpoints:
                accum_var[name][c].append(sum(v * v for v in xs[c]) / width)
                accum_grad[name][c].append(math.sqrt(sum(v * v for v in grads[c])))

    summary: dict[str, dict[int, tuple[float, float]]] = {}
    for r in regimes:
        summary[r] = {}
        for c in checkpoints:
            v_gmean = math.exp(statistics.mean(math.log(v) for v in accum_var[r][c]))
            g_gmean = math.exp(statistics.mean(math.log(g) for g in accum_grad[r][c]))
            summary[r][c] = (v_gmean, g_gmean)

    wgrad_summary: dict[str, dict[int, float]] = {}
    for r in ["post_ln", "pre_ln", "pre_ln_scaled"]:
        wgrad_summary[r] = {}
        for c in w_checkpoints:
            wgrad_summary[r][c] = math.exp(
                statistics.mean(math.log(v) for v in accum_wgrad[r][c])
            )
    return summary, wgrad_summary


def chinchilla_scaling_analysis() -> dict[str, object]:
    """Lagrangian optimization of Hoffmann et al. (2022) Chinchilla scaling law.

    Loss model (Approach 3):
      L(N, D) = E + A * N^(-alpha) + B * D^(-beta)
      E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28
    Compute constraint:
      C = 6 * N * D
    Exact Lagrangian solution:
      a = beta / (alpha + beta), b = alpha / (alpha + beta)
      G = ((alpha * A) / (beta * B))^(1 / (alpha + beta))
      N*(C) = G * (C / 6)^a,  D*(C) = G^(-1) * (C / 6)^b
    """
    E = 1.69
    A = 406.4
    B = 410.7
    alpha = 0.34
    beta = 0.28

    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))

    def loss(N: float, D: float) -> float:
        return E + A * (N ** (-alpha)) + B * (D ** (-beta))

    budgets = [1e21, 1e22, 1e23, 5.76e23, 1e24]
    table: list[dict[str, float]] = []
    for C in budgets:
        N_opt = G * ((C / 6.0) ** a)
        D_opt = (1.0 / G) * ((C / 6.0) ** b)
        L_opt = loss(N_opt, D_opt)
        lhs = alpha * A * (N_opt ** (-alpha))
        rhs = beta * B * (D_opt ** (-beta))
        table.append(
            {
                "C": C,
                "N_opt": N_opt,
                "D_opt": D_opt,
                "D_over_N": D_opt / N_opt,
                "L_opt": L_opt,
                "opt_gap": abs(lhs - rhs),
            }
        )

    # Iso-FLOP valley sweep at C_ref = 5.76e23 FLOPs (Gopher/Chinchilla scale)
    C_ref = 5.76e23
    N_ref = G * ((C_ref / 6.0) ** a)
    sweep_multipliers = [0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    valley: list[dict[str, float]] = []
    for mult in sweep_multipliers:
        N_val = N_ref * mult
        D_val = C_ref / (6.0 * N_val)
        valley.append(
            {
                "mult": mult,
                "N_B": N_val / 1e9,
                "D_B": D_val / 1e9,
                "D_over_N": D_val / N_val,
                "L": loss(N_val, D_val),
            }
        )

    L_gopher_pred = loss(280e9, 300e9)
    L_chinchilla_pred = loss(70e9, 1400e9)

    return {
        "a": a,
        "b": b,
        "G": G,
        "table": table,
        "valley": valley,
        "C_ref": C_ref,
        "N_ref_B": N_ref / 1e9,
        "L_gopher_pred": L_gopher_pred,
        "L_chinchilla_pred": L_chinchilla_pred,
    }


def main() -> None:
    print("=== 1. High-Dimensional Measure Concentration ===")
    conc = high_dim_concentration()
    print(
        f"{'d':>6} {'Shell1%':>10} {'Shell5%':>10} {'R/sqrt(d)':>10} "
        f"{'R_std':>8} {'1/sqrt2d':>9} {'In+-10%':>8} {'CosStd':>8} {'1/sqrtd':>8} {'|c|<=0.1':>9}"
    )
    for row in conc:
        print(
            f"{int(row['d']):>6} {row['shell_1pct']:>10.6f} {row['shell_5pct']:>10.6f} "
            f"{row['gauss_r_mean']:>10.4f} {row['gauss_r_std']:>8.4f} "
            f"{row['gauss_r_std_asymp']:>9.4f} {row['gauss_in_10pct']:>8.4f} "
            f"{row['cos_std_emp']:>8.4f} {row['cos_std_thy']:>8.4f} {row['cos_within_01']:>9.4f}"
        )

    print("\n=== 1b. Near-Orthogonal Packing Lower Bound exp(d*eps^2/4) ===")
    for row in near_orthogonal_capacity():
        print(
            f"d={int(row['d']):>4}, eps={row['eps']:.2f} -> "
            f"exponent={row['exponent']:.3f}, M >= {row['M_bound']:.3e} (10^{row['log10_M']:.2f})"
        )

    print("\n=== 2. Johnson-Lindenstrauss Bound & Empirical 1000D -> kD ===")
    jl_bounds, jl_emp = jl_projection_experiment()
    print("Theoretical Dasgupta-Gupta k_min:")
    for row in jl_bounds:
        print(
            f"  n={int(row['n']):>7}, eps={row['eps']:.1f} -> k_min={int(row['k_min']):>5}"
        )
    print("\nEmpirical 1000-D -> k-D (n=80 points, 3,160 pairs):")
    print(
        f"{'k':>5} {'MeanR':>8} {'StdEmp':>8} {'StdThy':>8} "
        f"{'P95Err':>8} {'MaxErr':>8} {'<=20%':>8} {'<=30%':>8}"
    )
    for row in jl_emp:
        print(
            f"{int(row['k']):>5} {row['ratio_mean']:>8.4f} {row['ratio_std_emp']:>8.4f} "
            f"{row['ratio_std_thy']:>8.4f} {row['p95_abs_err']:>8.4f} "
            f"{row['max_abs_err']:>8.4f} {row['within_20pct']:>8.4f} {row['within_30pct']:>8.4f}"
        )

    print("\n=== 3. 50-Layer Deep Network Forward Variance & Backward Gradient Norm ===")
    flow, wgrads = deep_gradient_flow_experiment()
    checkpoints = [0, 5, 10, 20, 30, 40, 50]
    for regime, data in flow.items():
        print(f"\nRegime: {regime}")
        print(f"  {'Layer':>5} {'FwdVar':>14} {'GradNorm(dL/dx_l)':>18}")
        for c in checkpoints:
            v, g = data[c]
            print(f"  {c:>5} {v:>14.4e} {g:>18.4e}")

    print("\n=== 3b. Weight Gradient Norm ||dL/dW_l||_F: Post-LN vs Pre-LN ===")
    print(f"  {'Layer':>5} {'Post-LN':>12} {'Pre-LN':>12} {'Pre-LN+1/sqrtL':>16}")
    for l in [0, 9, 19, 29, 39, 49]:
        print(
            f"  {l+1:>5} {wgrads['post_ln'][l]:>12.4f} "
            f"{wgrads['pre_ln'][l]:>12.4f} {wgrads['pre_ln_scaled'][l]:>16.4f}"
        )

    print("\n=== 4. Chinchilla Scaling Law Lagrangian Optimization ===")
    ch = chinchilla_scaling_analysis()
    print(f"a = beta/(alpha+beta)  = {ch['a']:.6f}")
    print(f"b = alpha/(alpha+beta) = {ch['b']:.6f}")
    print(f"G = ((aA)/(bB))^(1/(a+b)) = {ch['G']:.6f}")
    print(
        f"\n{'C (FLOPs)':>11} {'N* (B)':>10} {'D* (B)':>11} {'D*/N*':>8} {'L*(C)':>8} {'OptGap':>10}"
    )
    for row in ch["table"]:
        print(
            f"{row['C']:>11.2e} {row['N_opt']/1e9:>10.3f} {row['D_opt']/1e9:>11.2f} "
            f"{row['D_over_N']:>8.2f} {row['L_opt']:>8.4f} {row['opt_gap']:>10.2e}"
        )
    print(
        f"\nIso-FLOP loss valley at C = {ch['C_ref']:.2e} FLOPs (N* = {ch['N_ref_B']:.2f}B):"
    )
    for row in ch["valley"]:
        print(
            f"  mult={row['mult']:>5.2f}x  N={row['N_B']:>7.2f}B  "
            f"D={row['D_B']:>8.2f}B  D/N={row['D_over_N']:>6.2f}  L={row['L']:.4f}"
        )
    print(
        f"\nModel comparison: L(Gopher 280B, 300B) = {ch['L_gopher_pred']:.4f}, "
        f"L(Chinchilla 70B, 1400B) = {ch['L_chinchilla_pred']:.4f}"
    )


if __name__ == "__main__":
    main()
