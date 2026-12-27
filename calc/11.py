#!/usr/bin/env python3
"""MATH-11 Numerical & Algebraic Verification Script (Python standard library only).

Covers five self-contained verifications aligned with
book/11-transformer-attention-and-rope-geometry.md:
1. Scaled Dot-Product Attention variance, Softmax Shannon entropy, max weight,
   and Softmax Jacobian Frobenius norm across d_k in {16, 64, 512, 4096}
   (plus intermediate dimensions for plotting).
2. Softmax temperature tau in {0.1, 0.2, 0.5, 1.0, 2.0, 5.0} Boltzmann entropy
   evolution, dH/dtau = Var_p(z)/tau^3 identity, and 5x5 attention weight heatmaps
   at tau=0.2 vs tau=1.0.
3. Kernel / Linear Attention associativity equivalence
   (Phi(Q) Phi(K)^T) V == Phi(Q) (Phi(K)^T V) and O(N^2 d) vs O(N d^2) FLOPs ratio.
4. RoPE 2D SO(2) block-diagonal rotation group exact relative-position invariance
   (R_m q)^T (R_n k) == q^T R_{n-m} k (< 1e-15), long-range decay curve, 2D vector
   panel coordinates, and YaRN frequency-partition / temperature scaling.
5. KV Cache memory & compression ratio for 32-layer d_model=4096 BF16 at 128K context
   (MHA vs GQA-8 vs MQA vs MLA), plus MLA inference-time weight absorption matrix
   identity verification (< 1e-14).
"""

from __future__ import annotations

import math
import random


# ---------------------------------------------------------------------------
# Basic Pure-Python Linear Algebra Helpers
# ---------------------------------------------------------------------------


def dot(a: list[float], b: list[float]) -> float:
    """Euclidean inner product of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b))


def vec_norm(a: list[float]) -> float:
    """Euclidean (L2) norm of a vector."""
    return math.sqrt(sum(x * x for x in a))


def matvec(mat: list[list[float]], v: list[float]) -> list[float]:
    """Matrix-vector product M @ v."""
    return [dot(row, v) for row in mat]


def transpose(mat: list[list[float]]) -> list[list[float]]:
    """Matrix transpose M^T."""
    if not mat:
        return []
    nrows, ncols = len(mat), len(mat[0])
    return [[mat[r][c] for r in range(nrows)] for c in range(ncols)]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix-matrix product A @ B."""
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def softmax(logits: list[float], tau: float = 1.0) -> list[float]:
    """Numerically stable Softmax with temperature tau > 0."""
    scaled = [z / tau for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def shannon_entropy(probs: list[float]) -> float:
    """Shannon entropy H(p) = -sum_i p_i ln(p_i) in nats."""
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def softmax_jacobian_frobenius(probs: list[float]) -> float:
    """Frobenius norm of J = diag(p) - p p^T.

    Exact identity: ||J||_F^2 = sum_i p_i^2 - 2 sum_i p_i^3 + (sum_i p_i^2)^2.
    """
    s2 = sum(p * p for p in probs)
    s3 = sum(p * p * p for p in probs)
    val = s2 - 2.0 * s3 + s2 * s2
    return math.sqrt(max(0.0, val))


# ---------------------------------------------------------------------------
# 1. Scaled vs. Unscaled Dot-Product Attention Variance & Gradient Collapse
# ---------------------------------------------------------------------------


def verify_scaled_dot_product(
    dims: tuple[int, ...] = (16, 64, 512, 4096),
    seq_len: int = 64,
    trials: int = 20,
    seed: int = 20261211,
) -> dict[int, dict[str, float]]:
    """Measure empirical logit variance, Softmax entropy, max weight, and
    Softmax Jacobian Frobenius norm for unscaled vs 1/sqrt(d_k) scaled dot products.

    Under q_i, k_{j,i} i.i.d. ~ N(0, 1):
      E[q^T k] = 0, Var(q^T k) = d_k, Var(q^T k / sqrt(d_k)) = 1.
    """
    rng = random.Random(seed)
    results: dict[int, dict[str, float]] = {}

    # Cross-check O(N) Jacobian Frobenius formula against explicit N x N matrix once
    test_p = softmax([0.5, -1.2, 2.3, 0.1, -0.7])
    n_t = len(test_p)
    explicit_sq = 0.0
    for i in range(n_t):
        for j in range(n_t):
            j_ij = test_p[i] * ((1.0 if i == j else 0.0) - test_p[j])
            explicit_sq += j_ij * j_ij
    assert abs(math.sqrt(explicit_sq) - softmax_jacobian_frobenius(test_p)) < 1e-15

    for dk in dims:
        raw_logits_all: list[float] = []
        scaled_logits_all: list[float] = []
        unscaled_ent = 0.0
        scaled_ent = 0.0
        unscaled_pmax = 0.0
        scaled_pmax = 0.0
        unscaled_jnorm = 0.0
        scaled_jnorm = 0.0
        inv_sqrt_dk = 1.0 / math.sqrt(dk)

        for _ in range(trials):
            q = [rng.gauss(0.0, 1.0) for _ in range(dk)]
            raw = []
            for _j in range(seq_len):
                k = [rng.gauss(0.0, 1.0) for _ in range(dk)]
                raw.append(dot(q, k))
            scl = [z * inv_sqrt_dk for z in raw]

            raw_logits_all.extend(raw)
            scaled_logits_all.extend(scl)

            p_raw = softmax(raw)
            p_scl = softmax(scl)

            unscaled_ent += shannon_entropy(p_raw)
            scaled_ent += shannon_entropy(p_scl)
            unscaled_pmax += max(p_raw)
            scaled_pmax += max(p_scl)
            unscaled_jnorm += softmax_jacobian_frobenius(p_raw)
            scaled_jnorm += softmax_jacobian_frobenius(p_scl)

        n_tot = len(raw_logits_all)
        mean_raw = sum(raw_logits_all) / n_tot
        var_raw = sum((z - mean_raw) ** 2 for z in raw_logits_all) / (n_tot - 1)
        mean_scl = sum(scaled_logits_all) / n_tot
        var_scl = sum((z - mean_scl) ** 2 for z in scaled_logits_all) / (n_tot - 1)

        results[dk] = {
            "var_unscaled": var_raw,
            "var_scaled": var_scl,
            "entropy_unscaled": unscaled_ent / trials,
            "entropy_scaled": scaled_ent / trials,
            "pmax_unscaled": unscaled_pmax / trials,
            "pmax_scaled": scaled_pmax / trials,
            "jac_frob_unscaled": unscaled_jnorm / trials,
            "jac_frob_scaled": scaled_jnorm / trials,
        }

    return results


# ---------------------------------------------------------------------------
# 2. Softmax Temperature & Boltzmann Free-Energy Identity + 5x5 Heatmaps
# ---------------------------------------------------------------------------


def verify_softmax_temperature(
    taus: tuple[float, ...] = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0),
    seq_len: int = 64,
    seed: int = 20261212,
) -> dict[str, object]:
    """Verify Softmax temperature sweep H(tau), effective support exp(H),
    and the statistical mechanics identity dH/dtau = Var_p(z) / tau^3.
    Also produces deterministic 5x5 self-attention weight matrices at tau=0.2 vs tau=1.0.
    """
    rng = random.Random(seed)
    logits = [rng.gauss(0.0, 1.0) for _ in range(seq_len)]
    h_max = math.log(seq_len)

    sweep: list[dict[str, float]] = []
    max_dh_err = 0.0
    eps = 1e-6

    for tau in taus:
        p = softmax(logits, tau=tau)
        ent = shannon_entropy(p)
        pmax = max(p)
        jnorm = softmax_jacobian_frobenius(p)
        mean_z = sum(pi * zi for pi, zi in zip(p, logits))
        var_z = sum(pi * (zi - mean_z) ** 2 for pi, zi in zip(p, logits))
        dh_analytic = var_z / (tau ** 3)
        dh_numeric = (
            shannon_entropy(softmax(logits, tau=tau + eps))
            - shannon_entropy(softmax(logits, tau=tau - eps))
        ) / (2.0 * eps)
        err = abs(dh_analytic - dh_numeric)
        max_dh_err = max(max_dh_err, err)

        sweep.append(
            {
                "tau": tau,
                "entropy": ent,
                "eff_support": math.exp(ent),
                "pmax": pmax,
                "jac_frob": jnorm,
                "dh_analytic": dh_analytic,
                "dh_numeric": dh_numeric,
                "dh_err": err,
            }
        )

    assert max_dh_err < 1e-6, f"dH/dtau mismatch: {max_dh_err}"

    # Deterministic 5x5 scaled score matrix for heatmap visualization (tau=0.2 vs tau=1.0)
    raw_scores_5x5 = [
        [1.8, 0.9, 0.2, 0.1, 0.4],
        [0.7, 1.9, 1.1, 0.3, 0.5],
        [0.3, 1.2, 1.7, 0.8, 0.6],
        [0.2, 0.4, 0.9, 1.6, 1.3],
        [0.5, 0.8, 0.4, 1.2, 1.9],
    ]
    attn_sharp = [softmax(row, tau=0.2) for row in raw_scores_5x5]
    attn_mild = [softmax(row, tau=1.0) for row in raw_scores_5x5]
    ent_sharp = sum(shannon_entropy(r) for r in attn_sharp) / 5.0
    ent_mild = sum(shannon_entropy(r) for r in attn_mild) / 5.0

    return {
        "h_max": h_max,
        "sweep": sweep,
        "max_dh_err": max_dh_err,
        "attn_tau_02": attn_sharp,
        "attn_tau_10": attn_mild,
        "mean_entropy_tau_02": ent_sharp,
        "mean_entropy_tau_10": ent_mild,
    }


# ---------------------------------------------------------------------------
# 3. Kernel / Linear Attention Associativity & Complexity Ratio
# ---------------------------------------------------------------------------


def phi_elu_plus_one(v: list[float]) -> list[float]:
    """Positive feature map phi(x) = elu(x) + 1 from Katharopoulos et al. (2020)."""
    return [(x + 1.0) if x >= 0.0 else math.exp(x) for x in v]


def verify_linear_attention_associativity(
    seq_len: int = 16,
    dim: int = 8,
    seed: int = 20261213,
) -> dict[str, float]:
    """Verify exact equivalence of O(N^2 d) explicit kernel attention vs O(N d^2)
    associative linear attention, plus FLOPs comparison at N=4096, d=64.
    """
    rng = random.Random(seed)
    Q = [[rng.gauss(0.0, 0.5) for _ in range(dim)] for _ in range(seq_len)]
    K = [[rng.gauss(0.0, 0.5) for _ in range(dim)] for _ in range(seq_len)]
    V = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(seq_len)]

    PhiQ = [phi_elu_plus_one(q) for q in Q]
    PhiK = [phi_elu_plus_one(k) for k in K]

    # Quadratic order: (PhiQ @ PhiK^T) @ V, normalized row-wise
    K_mat = matmul(PhiQ, transpose(PhiK))  # N x N
    num_quad = matmul(K_mat, V)  # N x d
    out_quad = [
        [num_quad[i][c] / sum(K_mat[i]) for c in range(dim)] for i in range(seq_len)
    ]

    # Linear order: PhiQ @ (PhiK^T @ V) and denominator PhiQ @ (sum_j PhiK_j)
    KV = matmul(transpose(PhiK), V)  # d x d
    num_lin = matmul(PhiQ, KV)  # N x d
    z_vec = [sum(PhiK[j][c] for j in range(seq_len)) for c in range(dim)]
    out_lin = [
        [num_lin[i][c] / dot(PhiQ[i], z_vec) for c in range(dim)]
        for i in range(seq_len)
    ]

    max_err = max(
        abs(out_quad[i][c] - out_lin[i][c])
        for i in range(seq_len)
        for c in range(dim)
    )
    assert max_err < 1e-14, f"Linear attention mismatch: {max_err}"

    # FLOPs comparison for N=4096, d=64 (ignoring O(Nd) normalization)
    n_bench, d_bench = 4096, 64
    flops_quad = 2 * n_bench * n_bench * d_bench * 2  # QK^T and AV
    flops_lin = 2 * n_bench * d_bench * d_bench * 2  # K^T V and Q(K^T V)
    return {
        "max_abs_err": max_err,
        "bench_N": float(n_bench),
        "bench_d": float(d_bench),
        "flops_quad": float(flops_quad),
        "flops_lin": float(flops_lin),
        "speedup_ratio": flops_quad / flops_lin,
    }


# ---------------------------------------------------------------------------
# 4. RoPE SO(2) Block-Diagonal Rotation Group & Extrapolation
# ---------------------------------------------------------------------------


def rope_freqs(dim: int, base: float = 10000.0) -> list[float]:
    """Standard RoPE inverse frequencies theta_j = base^(-2j/d), j = 0..d/2-1."""
    assert dim % 2 == 0
    return [base ** (-2.0 * j / dim) for j in range(dim // 2)]


def apply_rope(vec: list[float], pos: float, freqs: list[float]) -> list[float]:
    """Apply block-diagonal SO(2) rotation R_pos to vec."""
    out = [0.0] * len(vec)
    for j, theta in enumerate(freqs):
        ang = pos * theta
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = vec[2 * j], vec[2 * j + 1]
        out[2 * j] = c * x0 - s * x1
        out[2 * j + 1] = s * x0 + c * x1
    return out


def verify_rope_geometry(seed: int = 20261214) -> dict[str, object]:
    """Verify exact relative inner-product invariance, norm preservation, group
    composition, long-range decay, 2D visualization coordinates, and YaRN scaling.
    """
    rng = random.Random(seed)
    dim = 8
    freqs8 = rope_freqs(dim, base=10000.0)
    q = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    k = [rng.gauss(0.0, 1.0) for _ in range(dim)]

    positions = [0, 3, 17, 42, 128]
    max_rel_err = 0.0
    max_norm_err = 0.0
    max_group_err = 0.0
    q_norm = vec_norm(q)

    for m in positions:
        rm_q = apply_rope(q, m, freqs8)
        max_norm_err = max(max_norm_err, abs(vec_norm(rm_q) - q_norm))
        for n in positions:
            rn_k = apply_rope(k, n, freqs8)
            lhs = dot(rm_q, rn_k)
            rhs = dot(q, apply_rope(k, n - m, freqs8))
            max_rel_err = max(max_rel_err, abs(lhs - rhs))

            # Group homomorphism: R_m (R_n q) == R_{m+n} q
            comp = apply_rope(apply_rope(q, n, freqs8), m, freqs8)
            direct = apply_rope(q, m + n, freqs8)
            for a, b in zip(comp, direct):
                max_group_err = max(max_group_err, abs(a - b))

    assert max_rel_err < 1e-14, f"RoPE relative error too high: {max_rel_err}"
    assert max_norm_err < 1e-14
    assert max_group_err < 1e-14

    # Long-range decay for d=64 (normalized dot product of all-ones unit vectors)
    freqs64 = rope_freqs(64, base=10000.0)
    deltas = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    decay_curve = []
    for dlt in deltas:
        val = sum(math.cos(dlt * th) for th in freqs64) / len(freqs64)
        decay_curve.append((dlt, val))

    # 2D geometric illustration coordinates (base q, k rotated by theta=15 deg)
    # Panel 1: (m=0, n=3) -> angles 0 deg, 45 deg; Panel 2: (m=2, n=5) -> 30 deg, 75 deg
    q2 = [1.8, 0.3]
    k2 = [1.5, 0.9]
    th_vis = math.radians(15.0)
    q2_m2 = apply_rope(q2, 2, [th_vis])
    k2_n5 = apply_rope(k2, 5, [th_vis])
    q2_m0 = apply_rope(q2, 0, [th_vis])
    k2_n3 = apply_rope(k2, 3, [th_vis])
    vis_dot_25 = dot(q2_m2, k2_n5)
    vis_dot_03 = dot(q2_m0, k2_n3)
    assert abs(vis_dot_25 - vis_dot_03) < 1e-14

    # YaRN NTK-by-parts partition for d_head=128, L_orig=4096, s=8 (to 32K), alpha=1, beta=32
    freqs128 = rope_freqs(128, base=10000.0)
    l_orig = 4096.0
    scale_s = 8.0
    alpha, beta = 1.0, 32.0
    extrap_count = 0
    interp_count = 0
    blend_count = 0
    for th in freqs128:
        lam = 2.0 * math.pi / th
        rotations = l_orig / lam
        if rotations < alpha:
            interp_count += 1
        elif rotations > beta:
            extrap_count += 1
        else:
            blend_count += 1
    yarn_sqrt_inv_t = 0.1 * math.log(scale_s) + 1.0
    yarn_t = 1.0 / (yarn_sqrt_inv_t ** 2)

    return {
        "freqs8": freqs8,
        "max_rel_err": max_rel_err,
        "max_norm_err": max_norm_err,
        "max_group_err": max_group_err,
        "decay_curve_d64": decay_curve,
        "vis_2d": {
            "q": q2,
            "k": k2,
            "q_m2": q2_m2,
            "k_n5": k2_n5,
            "k_n3": k2_n3,
            "dot_m2_n5": vis_dot_25,
            "dot_m0_n3": vis_dot_03,
        },
        "yarn_s8": {
            "extrap_pairs": extrap_count,
            "blend_pairs": blend_count,
            "interp_pairs": interp_count,
            "sqrt_inv_t": yarn_sqrt_inv_t,
            "t_temp": yarn_t,
        },
    }


# ---------------------------------------------------------------------------
# 5. KV Cache Memory (MHA/GQA/MQA/MLA) & MLA Weight Absorption Identity
# ---------------------------------------------------------------------------


def verify_kv_cache_and_mla(seed: int = 20261215) -> dict[str, object]:
    """Compute exact BF16 KV cache footprint at 128K context for a 32-layer
    d_model=4096 model (MHA-32, GQA-8, MQA-1, MLA d_c=512 d_R=64) and verify
    the MLA inference-time weight absorption matrix identity (< 1e-14).
    """
    layers = 32
    d_model = 4096
    n_heads = 32
    d_head = d_model // n_heads  # 128
    bytes_per_elem = 2  # BF16
    seq_128k = 128 * 1024  # 131,072 tokens
    gib = 1024 ** 3
    kib = 1024

    def calc_arch(name: str, elems_per_tok_layer: int) -> dict[str, float | str]:
        per_tok_bytes = layers * elems_per_tok_layer * bytes_per_elem
        total_bytes_128k = per_tok_bytes * seq_128k
        return {
            "name": name,
            "elems_per_tok_layer": elems_per_tok_layer,
            "per_tok_kib": per_tok_bytes / kib,
            "total_gib_128k": total_bytes_128k / gib,
        }

    mha = calc_arch("MHA (32 KV heads)", 2 * n_heads * d_head)
    gqa8 = calc_arch("GQA-8 (8 KV heads)", 2 * 8 * d_head)
    mqa = calc_arch("MQA (1 KV head)", 2 * 1 * d_head)
    mla = calc_arch("MLA (d_c=512, d_R=64)", 512 + 64)

    base_elems = float(mha["elems_per_tok_layer"])
    for item in (mha, gqa8, mqa, mla):
        ratio = base_elems / float(item["elems_per_tok_layer"])
        item["compression_vs_mha"] = ratio
        item["saving_pct"] = (1.0 - 1.0 / ratio) * 100.0

    # MLA Weight Absorption Matrix Identity Numerical Verification
    # Dimensions: d=16, n_h=4, d_h=4, d_c=6, d_R=4, seq_len=8
    rng = random.Random(seed)
    d, nh, dh, dc, dr, slen = 16, 4, 4, 6, 4, 8
    scale = 1.0 / math.sqrt(dh + dr)
    freqs_r = rope_freqs(dr, base=10000.0)

    def rand_mat(r: int, c: int) -> list[list[float]]:
        s = 1.0 / math.sqrt(c)
        return [[rng.gauss(0.0, s) for _ in range(c)] for _ in range(r)]

    H = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(slen)]
    W_DKV = rand_mat(dc, d)
    W_KR = rand_mat(dr, d)
    W_Q = [rand_mat(dh, d) for _ in range(nh)]
    W_QR = [rand_mat(dr, d) for _ in range(nh)]
    W_UK = [rand_mat(dh, dc) for _ in range(nh)]
    W_UV = [rand_mat(dh, dc) for _ in range(nh)]
    W_O = [rand_mat(d, dh) for _ in range(nh)]

    # Shared compressed KV latents & shared decoupled RoPE key
    C_KV = [matvec(W_DKV, H[t]) for t in range(slen)]
    K_R = [apply_rope(matvec(W_KR, H[t]), t, freqs_r) for t in range(slen)]

    # Path A: Explicit reconstruction of K^C and V^C
    logits_A: list[list[list[float]]] = []
    out_A = [[0.0] * d for _ in range(slen)]
    for i in range(nh):
        K_C_i = [matvec(W_UK[i], C_KV[s]) for s in range(slen)]
        V_C_i = [matvec(W_UV[i], C_KV[s]) for s in range(slen)]
        head_logits = []
        for t in range(slen):
            q_c = matvec(W_Q[i], H[t])
            q_r = apply_rope(matvec(W_QR[i], H[t]), t, freqs_r)
            row = [
                (dot(q_c, K_C_i[s]) + dot(q_r, K_R[s])) * scale
                for s in range(t + 1)
            ]
            head_logits.append(row)
            probs = softmax(row)
            ctx_v = [0.0] * dh
            for s, p in enumerate(probs):
                for j in range(dh):
                    ctx_v[j] += p * V_C_i[s][j]
            proj_o = matvec(W_O[i], ctx_v)
            for j in range(d):
                out_A[t][j] += proj_o[j]
        logits_A.append(head_logits)

    # Path B: Inference-time absorbed weights W_Q_tilde = (W_UK)^T W_Q, W_O_tilde = W_O W_UV
    W_Q_tilde = [matmul(transpose(W_UK[i]), W_Q[i]) for i in range(nh)]  # dc x d
    W_O_tilde = [matmul(W_O[i], W_UV[i]) for i in range(nh)]  # d x dc
    logits_B: list[list[list[float]]] = []
    out_B = [[0.0] * d for _ in range(slen)]
    for i in range(nh):
        head_logits = []
        for t in range(slen):
            q_tilde = matvec(W_Q_tilde[i], H[t])  # dc
            q_r = apply_rope(matvec(W_QR[i], H[t]), t, freqs_r)
            row = [
                (dot(q_tilde, C_KV[s]) + dot(q_r, K_R[s])) * scale
                for s in range(t + 1)
            ]
            head_logits.append(row)
            probs = softmax(row)
            ctx_c = [0.0] * dc
            for s, p in enumerate(probs):
                for j in range(dc):
                    ctx_c[j] += p * C_KV[s][j]
            proj_o = matvec(W_O_tilde[i], ctx_c)
            for j in range(d):
                out_B[t][j] += proj_o[j]
        logits_B.append(head_logits)

    max_logit_err = max(
        abs(logits_A[i][t][s] - logits_B[i][t][s])
        for i in range(nh)
        for t in range(slen)
        for s in range(t + 1)
    )
    max_out_err = max(
        abs(out_A[t][j] - out_B[t][j]) for t in range(slen) for j in range(d)
    )
    assert max_logit_err < 1e-14, f"MLA logit absorption error: {max_logit_err}"
    assert max_out_err < 1e-14, f"MLA output absorption error: {max_out_err}"

    return {
        "kv_table": [mha, gqa8, mqa, mla],
        "mla_max_logit_err": max_logit_err,
        "mla_max_out_err": max_out_err,
    }


def main() -> None:
    print("=== 1. Scaled vs Unscaled Dot-Product Attention (N=64, 40 trials) ===")
    all_dims = (4, 16, 64, 256, 512, 1024, 4096)
    res1 = verify_scaled_dot_product(dims=all_dims, seq_len=64, trials=40)
    print(
        f"{'d_k':>6} | {'Var(raw)':>9} | {'Var(scl)':>8} | "
        f"{'H(raw)':>7} | {'H(scl)':>7} | {'pmax(raw)':>9} | {'pmax(scl)':>9} | "
        f"{'||J||_F(raw)':>12} | {'||J||_F(scl)':>12}"
    )
    for dk in all_dims:
        r = res1[dk]
        print(
            f"{dk:>6d} | {r['var_unscaled']:>9.2f} | {r['var_scaled']:>8.4f} | "
            f"{r['entropy_unscaled']:>7.4f} | {r['entropy_scaled']:>7.4f} | "
            f"{r['pmax_unscaled']:>9.4f} | {r['pmax_scaled']:>9.4f} | "
            f"{r['jac_frob_unscaled']:>12.6f} | {r['jac_frob_scaled']:>12.6f}"
        )

    print("\n=== 2. Softmax Temperature Sweep (N=64, H_max=ln(64)=4.1589) ===")
    res2 = verify_softmax_temperature()
    print(f"Max |dH/dtau - Var_p(z)/tau^3| = {res2['max_dh_err']:.3e}")
    for row in res2["sweep"]:
        print(
            f"tau={row['tau']:>3.1f} | H={row['entropy']:.4f} | "
            f"exp(H)={row['eff_support']:>6.2f} | pmax={row['pmax']:.4f} | "
            f"||J||_F={row['jac_frob']:.4f} | dH/dtau={row['dh_analytic']:.4f}"
        )
    print(
        f"5x5 Heatmap mean entropy: tau=0.2 -> {res2['mean_entropy_tau_02']:.4f}, "
        f"tau=1.0 -> {res2['mean_entropy_tau_10']:.4f}"
    )
    print("5x5 tau=0.2 rounded:", [[round(v, 2) for v in r] for r in res2["attn_tau_02"]])
    print("5x5 tau=1.0 rounded:", [[round(v, 2) for v in r] for r in res2["attn_tau_10"]])

    print("\n=== 3. Linear Attention Associativity & FLOPs ===")
    res3 = verify_linear_attention_associativity()
    print(
        f"max_abs_err={res3['max_abs_err']:.3e}, "
        f"N={int(res3['bench_N'])}, d={int(res3['bench_d'])}, "
        f"quad_flops={res3['flops_quad']:.3e}, lin_flops={res3['flops_lin']:.3e}, "
        f"ratio={res3['speedup_ratio']:.1f}x"
    )

    print("\n=== 4. RoPE SO(2) Geometry & YaRN Partition ===")
    res4 = verify_rope_geometry()
    print(
        f"d=8 freqs={res4['freqs8']}, "
        f"max_rel_err={res4['max_rel_err']:.3e}, "
        f"max_norm_err={res4['max_norm_err']:.3e}, "
        f"max_group_err={res4['max_group_err']:.3e}"
    )
    print("RoPE d=64 decay (delta, cos_avg):", [(d, round(v, 4)) for d, v in res4["decay_curve_d64"]])
    v2 = res4["vis_2d"]
    print(
        f"2D vis: q={v2['q']}, k={v2['k']}, "
        f"q_m2={[round(x,3) for x in v2['q_m2']]}, "
        f"k_n5={[round(x,3) for x in v2['k_n5']]}, "
        f"k_n3={[round(x,3) for x in v2['k_n3']]}, "
        f"dot(m=2,n=5)={v2['dot_m2_n5']:.6f}, dot(m=0,n=3)={v2['dot_m0_n3']:.6f}"
    )
    yn = res4["yarn_s8"]
    print(
        f"YaRN (d_h=128, L=4096->32K, s=8): extrap={yn['extrap_pairs']}, "
        f"blend={yn['blend_pairs']}, interp={yn['interp_pairs']} (total 64 pairs); "
        f"sqrt(1/t)={yn['sqrt_inv_t']:.4f}, t={yn['t_temp']:.4f}"
    )

    print("\n=== 5. KV Cache (L=32, d=4096, BF16, 128K) & MLA Absorption ===")
    res5 = verify_kv_cache_and_mla()
    for item in res5["kv_table"]:
        print(
            f"{item['name']:<24} | elems/tok/layer={item['elems_per_tok_layer']:>4d} | "
            f"{item['per_tok_kib']:>6.1f} KiB/tok | "
            f"{item['total_gib_128k']:>6.2f} GiB @128K | "
            f"{item['compression_vs_mha']:>5.2f}x ({item['saving_pct']:>5.2f}% saved)"
        )
    print(
        f"MLA weight absorption identity: "
        f"max_logit_err={res5['mla_max_logit_err']:.3e}, "
        f"max_out_err={res5['mla_max_out_err']:.3e}"
    )


if __name__ == "__main__":
    main()
