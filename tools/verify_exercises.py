#!/usr/bin/env python3
"""Pure-stdlib verification script for all 15 exercises in book/exercises.md.

Usage:
  python3 tools/verify_exercises.py          # run all 15 exercises and print exact values
  python3 tools/verify_exercises.py --quiet  # run assertions silently (exit 0 on pass)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            raise ValueError("singular matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv_val
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _softmax(logits: list[float]) -> list[float]:
    max_z = max(logits)
    exps = [math.exp(z - max_z) for z in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def e01_binary_search_overflow_and_adt() -> list[str]:
    """E01 (MATH-01/02): 32-bit signed midpoint overflow and ADT state-space reduction."""
    low = 1_500_000_000
    high = 2_000_000_000
    raw_sum = low + high
    wrapped_sum = ((raw_sum + (1 << 31)) % (1 << 32)) - (1 << 31)
    bad_mid = wrapped_sum >> 1
    safe_mid = low + (high - low) // 2
    unsigned_mid = (raw_sum & 0xFFFFFFFF) >> 1

    assert raw_sum == 3_500_000_000
    assert wrapped_sum == -794_967_296
    assert bad_mid == -397_483_648
    assert safe_mid == 1_750_000_000
    assert unsigned_mid == safe_mid

    product_states = 3 * 2 * 4 * 2
    sum_states = 2 + 1 + 4 * 2
    illegal_states = product_states - sum_states
    illegal_ratio = illegal_states / product_states
    reduction_factor = product_states / sum_states

    assert product_states == 48
    assert sum_states == 11
    assert illegal_states == 37
    assert abs(illegal_ratio - 37.0 / 48.0) < 1e-12

    return [
        f"  low + high (exact)        = {raw_sum:,}",
        f"  32-bit signed wrapped sum = {wrapped_sum:,}",
        f"  overflowed midpoint       = {bad_mid:,}",
        f"  safe midpoint             = {safe_mid:,}",
        f"  product-type cardinality  = {product_states}",
        f"  ADT sum-type cardinality  = {sum_states}",
        f"  eliminated illegal states = {illegal_states} ({illegal_ratio * 100:.4f}%)",
        f"  state-space reduction     = {reduction_factor:.4f}x",
    ]


def e02_lora_and_svd_energy() -> list[str]:
    """E02 (MATH-03/04): LoRA low-rank parameter compression and SVD rank-2 energy."""
    dim = 4096
    rank = 16
    full_params = dim * dim
    lora_params = 2 * dim * rank
    param_ratio = lora_params / full_params
    compress_x = full_params / lora_params

    assert full_params == 16_777_216
    assert lora_params == 131_072
    assert abs(compress_x - 128.0) < 1e-12

    sigmas = [10.0, 4.0, 1.0, 0.5]
    total_energy = sum(s * s for s in sigmas)
    rank2_energy = sum(s * s for s in sigmas[:2])
    residual_energy = sum(s * s for s in sigmas[2:])
    retained_ratio = rank2_energy / total_energy
    rel_frob_err = math.sqrt(residual_energy / total_energy)
    cond_num = sigmas[0] / sigmas[-1]

    assert abs(total_energy - 117.25) < 1e-12
    assert abs(rank2_energy - 116.0) < 1e-12
    assert abs(residual_energy - 1.25) < 1e-12
    assert abs(cond_num - 20.0) < 1e-12

    return [
        f"  full W0 params            = {full_params:,}",
        f"  LoRA (r={rank}) params       = {lora_params:,} ({param_ratio * 100:.5f}%, {compress_x:.1f}x smaller)",
        f"  total Frobenius energy    = {total_energy:.2f}",
        f"  rank-2 retained energy    = {rank2_energy:.2f} ({retained_ratio * 100:.4f}%)",
        f"  rank-2 rel Frobenius err  = {rel_frob_err * 100:.4f}%",
        f"  spectral condition kappa2 = {cond_num:.1f}",
    ]


def e03_base_rate_and_fanout_p99() -> list[str]:
    """E03 (MATH-05): Bayes base-rate fallacy and 100-way RPC fan-out tail amplification."""
    prior = 0.001
    tpr = 0.99
    fpr = 0.01
    p_alert = tpr * prior + fpr * (1.0 - prior)
    posterior = (tpr * prior) / p_alert

    assert abs(p_alert - 0.01098) < 1e-12
    assert abs(posterior - (11.0 / 122.0)) < 1e-12

    fanout = 100
    p_single = 0.01
    p_overall_slow = 1.0 - (1.0 - p_single) ** fanout
    p_single_required = 1.0 - (0.99 ** (1.0 / fanout))

    assert abs(p_overall_slow - (1.0 - 0.99**100)) < 1e-12
    assert abs((1.0 - p_single_required) ** fanout - 0.99) < 1e-12

    return [
        f"  P(alert)                  = {p_alert:.5f}",
        f"  P(fault | alert)          = {posterior:.6f} ({posterior * 100:.4f}%)",
        f"  100-way slow prob (p=1%)  = {p_overall_slow:.6f} ({p_overall_slow * 100:.4f}%)",
        f"  required single-shard p   = {p_single_required:.8f} (P{(1 - p_single_required) * 100:.4f})",
    ]


def e04_little_law_and_usl() -> list[str]:
    """E04 (MATH-21): M/M/1 Little's law response blow-up and Gunther USL peak."""
    mu = 100.0  # req/s (10 ms mean service time)
    rhos = [0.50, 0.75, 0.90]
    mm1_lines: list[str] = []
    for rho in rhos:
        lam = rho * mu
        w_ms = 1000.0 / (mu - lam)
        l_avg = lam * (w_ms / 1000.0)
        assert abs(l_avg - rho / (1.0 - rho)) < 1e-12
        mm1_lines.append(
            f"  M/M/1 rho={rho:.2f}: lambda={lam:.1f} req/s, W={w_ms:.2f} ms, L={l_avg:.2f}"
        )

    alpha = 0.05
    beta = 0.002

    def usl(n: float) -> float:
        return n / (1.0 + alpha * (n - 1.0) + beta * n * (n - 1.0))

    n_star = math.sqrt((1.0 - alpha) / beta)
    c_cont_peak = usl(n_star)
    cand = [math.floor(n_star), math.ceil(n_star)]
    n_int_peak = max(cand, key=usl)
    c_int_peak = usl(n_int_peak)
    c_64 = usl(64.0)
    drop_64_pct = (1.0 - c_64 / c_int_peak) * 100.0

    assert abs(n_star - math.sqrt(475.0)) < 1e-12
    assert n_int_peak == 22
    assert c_64 < c_int_peak

    return mm1_lines + [
        f"  USL continuous peak N*    = {n_star:.4f}, C(N*) = {c_cont_peak:.4f}",
        f"  USL integer peak N_peak   = {n_int_peak}, C({n_int_peak}) = {c_int_peak:.4f}",
        f"  USL at N=64               = {c_64:.4f} (drop vs peak: {drop_64_pct:.2f}%)",
    ]


def e05_birthday_id_and_bloom_filter() -> list[str]:
    """E05 (MATH-22): 64-bit ID birthday collision thresholds and Bloom Filter sizing."""
    space = float(1 << 64)
    n_1e6 = math.sqrt(-2.0 * space * math.log(1.0 - 1e-6))
    n_half = math.sqrt(-2.0 * space * math.log(0.5))

    p_check_1e6 = 1.0 - math.exp(-n_1e6 * (n_1e6 - 1.0) / (2.0 * space))
    p_check_half = 1.0 - math.exp(-n_half * (n_half - 1.0) / (2.0 * space))
    assert abs(p_check_1e6 - 1e-6) < 1e-11
    assert abs(p_check_half - 0.5) < 1e-9

    n_keys = 10_000_000
    target_p = 0.01
    ln2 = math.log(2.0)
    bits_per_key = -math.log(target_p) / (ln2 * ln2)
    m_bits = math.ceil(n_keys * bits_per_key)
    m_mib = m_bits / (8.0 * 1024.0 * 1024.0)
    k_cont = (m_bits / n_keys) * ln2
    k_int = round(k_cont)
    actual_p = (1.0 - math.exp(-k_int * n_keys / m_bits)) ** k_int
    info_lb = -math.log2(target_p)
    overhead = bits_per_key / info_lb

    assert k_int == 7
    assert abs(overhead - 1.0 / ln2) < 1e-12
    assert abs(actual_p - 0.010039) < 1e-5

    return [
        f"  64-bit ID n (p=1e-6)      = {n_1e6:,.0f} ({n_1e6 / 1e6:.4f}M)",
        f"  64-bit ID n (p=0.50)      = {n_half:,.0f} ({n_half / 1e9:.4f}B)",
        f"  Bloom bits/key (p=1%)     = {bits_per_key:.4f} (info LB = {info_lb:.4f}, overhead = {overhead:.4f}x)",
        f"  Bloom m for 10M keys      = {m_bits:,} bits ({m_mib:.4f} MiB)",
        f"  Bloom k* = {k_cont:.4f} -> k={k_int}, actual classic FPR = {actual_p:.6f} ({actual_p * 100:.4f}%)",
    ]


def e06_pid_phase_lag_and_rs63() -> list[str]:
    """E06 (MATH-25/26): Delayed feedback phase lag and RS(6,3) durability vs 3x replication."""
    tau = 60.0
    period = 240.0
    omega = 2.0 * math.pi / period
    phase_rad = omega * tau
    phase_deg = math.degrees(phase_rad)
    t_crit = 2.0 * tau

    assert abs(phase_rad - math.pi / 2.0) < 1e-12
    assert abs(phase_deg - 90.0) < 1e-12
    assert abs(t_crit - 120.0) < 1e-12

    k_data, m_parity = 6, 3
    n_total = k_data + m_parity
    amp_rep3 = 3.0
    amp_rs63 = n_total / k_data
    q = 0.01
    p_loss_rep3 = q**3
    p_loss_rs63 = sum(
        math.comb(n_total, j) * (q**j) * ((1.0 - q) ** (n_total - j))
        for j in range(m_parity + 1, n_total + 1)
    )

    p_survive_rs63 = sum(
        math.comb(n_total, j) * (q**j) * ((1.0 - q) ** (n_total - j))
        for j in range(m_parity + 1)
    )
    assert abs(amp_rs63 - 1.5) < 1e-12
    assert abs(p_loss_rep3 - 1e-6) < 1e-15
    assert abs((p_loss_rs63 + p_survive_rs63) - 1.0) < 1e-12
    assert 1.20e-6 < p_loss_rs63 < 1.22e-6

    return [
        f"  phase lag (tau=60s, T=240s) = {phase_rad:.6f} rad ({phase_deg:.1f} deg)",
        f"  critical inversion T_crit   = {t_crit:.1f} s",
        f"  storage amplification       = 3x rep: {amp_rep3:.2f}x vs RS(6,3): {amp_rs63:.2f}x",
        f"  loss prob (q=1%): 3x rep    = {p_loss_rep3:.6e}",
        f"  loss prob (q=1%): RS(6,3)   = {p_loss_rs63:.6e} (ratio {p_loss_rs63 / p_loss_rep3:.4f}x)",
    ]


def e07_entropy_kl_ppl_bpb() -> list[str]:
    """E07 (MATH-06): Shannon entropy, cross-entropy, KL identity, PPL, and BPB."""
    p = [0.5, 0.25, 0.125, 0.125]
    q = [0.4, 0.3, 0.2, 0.1]
    assert abs(sum(p) - 1.0) < 1e-12
    assert abs(sum(q) - 1.0) < 1e-12

    h_bits = -sum(pi * math.log2(pi) for pi in p)
    ce_bits = -sum(pi * math.log2(qi) for pi, qi in zip(p, q))
    kl_bits = sum(pi * math.log2(pi / qi) for pi, qi in zip(p, q))
    ln2 = math.log(2.0)
    h_nats = h_bits * ln2
    ce_nats = ce_bits * ln2
    kl_nats = kl_bits * ln2

    assert abs(h_bits - 1.75) < 1e-12
    assert abs((h_bits + kl_bits) - ce_bits) < 1e-12
    assert kl_bits > 0.0

    loss_nats = 2.0
    bytes_per_token = 3.8
    ppl = math.exp(loss_nats)
    bpb = loss_nats / (bytes_per_token * ln2)

    assert abs(ppl - math.e**2) < 1e-12

    return [
        f"  H(p)                      = {h_bits:.6f} bits ({h_nats:.6f} nats)",
        f"  H(p, q)                   = {ce_bits:.6f} bits ({ce_nats:.6f} nats)",
        f"  D_KL(p || q)              = {kl_bits:.6f} bits ({kl_nats:.6f} nats)",
        f"  identity check |H+KL-CE|  = {abs(h_bits + kl_bits - ce_bits):.2e}",
        f"  PPL (L=2.0 nats/tok)      = {ppl:.4f}",
        f"  BPB (3.8 bytes/tok)       = {bpb:.4f} bits/byte",
    ]


def e08_quadratic_bowl_gd_and_momentum() -> list[str]:
    """E08 (MATH-08/10): Ill-conditioned quadratic GD optimal step vs Polyak heavy-ball."""
    mu, l_smooth = 1.0, 100.0
    kappa = l_smooth / mu
    eta_max = 2.0 / l_smooth
    eta_opt = 2.0 / (l_smooth + mu)
    rho_gd = (kappa - 1.0) / (kappa + 1.0)
    target = 1e-3
    k_gd_bound = math.ceil(math.log(target) / math.log(rho_gd))

    x1, x2 = 10.0, 1.0
    init_norm = math.hypot(x1, x2)
    k_gd_actual = 0
    while math.hypot(x1, x2) / init_norm >= target:
        x1 -= eta_opt * (mu * x1)
        x2 -= eta_opt * (l_smooth * x2)
        k_gd_actual += 1

    sqrt_k = math.sqrt(kappa)
    rho_mom = (sqrt_k - 1.0) / (sqrt_k + 1.0)
    k_mom_bound = math.ceil(math.log(target) / math.log(rho_mom))
    speedup = k_gd_bound / k_mom_bound

    assert abs(eta_max - 0.02) < 1e-12
    assert abs(rho_gd - 99.0 / 101.0) < 1e-12
    assert rho_gd**k_gd_bound < target <= rho_gd ** (k_gd_bound - 1)
    assert k_gd_actual == k_gd_bound
    assert abs(rho_mom - 9.0 / 11.0) < 1e-12
    assert rho_mom**k_mom_bound < target <= rho_mom ** (k_mom_bound - 1)

    return [
        f"  kappa = {kappa:.0f}, eta_max = {eta_max:.4f}, eta* = {eta_opt:.6f}",
        f"  GD optimal contraction    = {rho_gd:.6f} (99/101)",
        f"  GD steps to 1e-3          = {k_gd_bound} (bound) / {k_gd_actual} (actual)",
        f"  Polyak momentum rho*      = {rho_mom:.6f} (9/11)",
        f"  momentum steps to 1e-3    = {k_mom_bound} (speedup {speedup:.2f}x)",
    ]


def e09_pagerank_banach_contraction() -> list[str]:
    """E09 (MATH-09): PageRank l1 Banach a-priori step bound and exact verification."""
    d = 0.85
    # 4-node directed graph column-stochastic matrix H:
    # 0 -> {1, 2}, 1 -> {2}, 2 -> {0}, 3 -> {0, 2}
    h_mat = [
        [0.0, 0.0, 1.0, 0.5],
        [0.5, 0.0, 0.0, 0.0],
        [0.5, 1.0, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    ]
    n = 4
    teleport = (1.0 - d) / n
    a_mat = [
        [(1.0 if i == j else 0.0) - d * h_mat[i][j] for j in range(n)] for i in range(n)
    ]
    r_star = _solve_linear(a_mat, [teleport] * n)
    assert abs(sum(r_star) - 1.0) < 1e-12

    def apply_t(vec: list[float]) -> list[float]:
        return [
            d * sum(h_mat[i][j] * vec[j] for j in range(n)) + teleport for i in range(n)
        ]

    r = [0.25] * n
    r1 = apply_t(r)
    step1_l1 = sum(abs(a - b) for a, b in zip(r1, r))
    eps = 1e-6
    k_bound = math.ceil(math.log(eps * (1.0 - d) / step1_l1) / math.log(d))

    k_actual = 0
    while sum(abs(a - b) for a, b in zip(r, r_star)) >= eps:
        r = apply_t(r)
        k_actual += 1

    r_at_bound = [0.25] * n
    for _ in range(k_bound):
        r_at_bound = apply_t(r_at_bound)
    err_at_bound = sum(abs(a - b) for a, b in zip(r_at_bound, r_star))

    assert k_actual <= k_bound
    assert err_at_bound < eps

    r_star_str = ", ".join(f"{val:.6f}" for val in r_star)
    return [
        f"  exact stationary r*       = ({r_star_str})",
        f"  first-step ||r1 - r0||_1  = {step1_l1:.6f}",
        f"  Banach a-priori k_bound   = {k_bound} (err at k_bound = {err_at_bound:.3e})",
        f"  actual steps to < 1e-6    = {k_actual}",
    ]


def e10_attention_scaling_and_kv_cache() -> list[str]:
    """E10 (MATH-11): Scaled dot-product variance/entropy and MHA vs GQA KV Cache."""
    d_k = 128
    var_raw = float(d_k)
    std_raw = math.sqrt(var_raw)
    var_scaled = var_raw / d_k

    # 8 unit-spaced representative scores with mean 0, std 1: scaled vs unscaled
    base_scores = [-1.5, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 1.5]
    mean_b = sum(base_scores) / len(base_scores)
    std_b = math.sqrt(sum((x - mean_b) ** 2 for x in base_scores) / len(base_scores))
    unit_scores = [(x - mean_b) / std_b for x in base_scores]
    raw_scores = [x * std_raw for x in unit_scores]

    p_scaled = _softmax(unit_scores)
    p_raw = _softmax(raw_scores)
    h_scaled = -sum(pi * math.log2(pi) for pi in p_scaled if pi > 0.0)
    h_raw = -sum(pi * math.log2(pi) for pi in p_raw if pi > 0.0)

    assert abs(var_scaled - 1.0) < 1e-12
    assert max(p_raw) > 0.99
    assert h_raw < 0.05
    assert h_scaled > 2.0
    assert h_scaled > 50.0 * h_raw

    layers, batch, seq_len, d_head, dtype_bytes = 32, 16, 8192, 128, 2
    kv_mha_bytes = 2 * layers * batch * seq_len * 32 * d_head * dtype_bytes
    kv_gqa_bytes = 2 * layers * batch * seq_len * 8 * d_head * dtype_bytes
    gib = float(1 << 30)
    kv_mha_gib = kv_mha_bytes / gib
    kv_gqa_gib = kv_gqa_bytes / gib
    saving_pct = (1.0 - kv_gqa_gib / kv_mha_gib) * 100.0

    assert abs(kv_mha_gib - 64.0) < 1e-12
    assert abs(kv_gqa_gib - 16.0) < 1e-12
    assert abs(saving_pct - 75.0) < 1e-12

    return [
        f"  Var(q^T k) unscaled       = {var_raw:.1f} (std = {std_raw:.4f}), scaled = {var_scaled:.1f}",
        f"  unscaled softmax          = max_p={max(p_raw):.6f}, H={h_raw:.6f} bits",
        f"  scaled softmax            = max_p={max(p_scaled):.6f}, H={h_scaled:.6f} bits",
        f"  KV Cache MHA (n_kv=32)    = {kv_mha_gib:.2f} GiB",
        f"  KV Cache GQA (n_kv=8)     = {kv_gqa_gib:.2f} GiB (saving {saving_pct:.1f}%)",
    ]


def e11_chinchilla_and_residual_flow() -> list[str]:
    """E11 (MATH-12): Chinchilla compute-optimal allocation and residual variance flow."""
    e_irred, a_coef, b_coef = 1.69, 406.4, 410.7
    alpha, beta = 0.34, 0.28
    compute = 5.76e23

    exp_a = beta / (alpha + beta)
    exp_b = alpha / (alpha + beta)
    g_const = ((alpha * a_coef) / (beta * b_coef)) ** (1.0 / (alpha + beta))

    n_opt = g_const * ((compute / 6.0) ** exp_a)
    d_opt = (1.0 / g_const) * ((compute / 6.0) ** exp_b)
    ratio_opt = d_opt / n_opt

    def loss(n_p: float, d_t: float) -> float:
        return e_irred + a_coef * (n_p ** (-alpha)) + b_coef * (d_t ** (-beta))

    l_opt = loss(n_opt, d_opt)
    kkt_gap = abs(
        alpha * a_coef * (n_opt ** (-alpha)) - beta * b_coef * (d_opt ** (-beta))
    )
    n_gopher = 280e9
    d_gopher = compute / (6.0 * n_gopher)
    l_gopher = loss(n_gopher, d_gopher)
    delta_l = l_gopher - l_opt

    assert kkt_gap < 1e-12
    assert abs(6.0 * n_opt * d_opt - compute) / compute < 1e-12
    assert delta_l > 0.0

    depth = 64
    s_val = 0.9
    plain_scale = s_val**depth
    gamma = 1.0 / math.sqrt(depth)
    res_var_growth = (1.0 + (gamma * s_val) ** 2) ** depth
    res_std_growth = math.sqrt(res_var_growth)
    res_limit = math.exp(0.5 * s_val * s_val)

    assert plain_scale < 2e-3
    assert res_std_growth < res_limit

    return [
        f"  Chinchilla N*             = {n_opt / 1e9:.2f}B, D* = {d_opt / 1e9:.2f}B (D*/N* = {ratio_opt:.2f})",
        f"  L(N*, D*)                 = {l_opt:.4f} (KKT gap = {kkt_gap:.2e})",
        f"  Gopher-ratio (280B, {d_gopher / 1e9:.2f}B) L = {l_gopher:.4f} (delta L = +{delta_l:.4f})",
        f"  64-layer plain s^L        = {plain_scale:.6e}",
        f"  64-layer 1/sqrt(L) res    = std {res_std_growth:.4f} (asymp limit exp(s^2/2) = {res_limit:.4f})",
    ]


def e12_online_softmax_and_quantization() -> list[str]:
    """E12 (MATH-14): FlashAttention online Softmax equivalence and INT8/INT4 SQNR."""
    logits = [1.2, 3.5, -0.4, 4.1, 2.0, -1.5]
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    full_probs = _softmax(logits)
    full_out = sum(p * v for p, v in zip(full_probs, values))

    m_run = -math.inf
    l_run = 0.0
    o_run = 0.0
    for start in (0, 3):
        z_blk = logits[start : start + 3]
        v_blk = values[start : start + 3]
        m_blk = max(z_blk)
        m_new = max(m_run, m_blk)
        alpha_old = math.exp(m_run - m_new) if m_run > -math.inf else 0.0
        exp_blk = [math.exp(z - m_new) for z in z_blk]
        l_blk = sum(exp_blk)
        l_new = l_run * alpha_old + l_blk
        o_blk = sum(e * v for e, v in zip(exp_blk, v_blk))
        o_run = (o_run * l_run * alpha_old + o_blk) / l_new
        m_run = m_new
        l_run = l_new

    online_err = abs(o_run - full_out)
    assert online_err < 1e-14

    w_max = 1.0
    var_w = (w_max**2) / 3.0
    quant_results: dict[int, tuple[float, float, float]] = {}
    for bits in (8, 4):
        delta = (2.0 * w_max) / ((1 << bits) - 1)
        mse = (delta**2) / 12.0
        sqnr_db = 10.0 * math.log10(var_w / mse)
        quant_results[bits] = (delta, mse, sqnr_db)

    sqnr_drop = quant_results[8][2] - quant_results[4][2]
    assert abs(sqnr_drop - 20.0 * math.log10(255.0 / 15.0)) < 1e-12

    d8, mse8, snr8 = quant_results[8]
    d4, mse4, snr4 = quant_results[4]
    return [
        f"  full Softmax output       = {full_out:.12f}",
        f"  online Softmax output     = {o_run:.12f} (|err| = {online_err:.2e})",
        f"  INT8: delta={d8:.6f}, MSE={mse8:.4e}, SQNR={snr8:.4f} dB",
        f"  INT4: delta={d4:.6f}, MSE={mse4:.4e}, SQNR={snr4:.4f} dB",
        f"  INT8 -> INT4 SQNR drop    = {sqnr_drop:.4f} dB (~4 * 6.02 dB)",
    ]


def e13_ucb1_confidence_radius() -> list[str]:
    """E13 (MATH-16): 5-arm UCB1 confidence radius and exploration overtake threshold."""
    t_round = 1000
    arms = [
        (1, 500, 0.520),
        (2, 300, 0.550),
        (3, 150, 0.480),
        (4, 40, 0.420),
        (5, 10, 0.300),
    ]
    assert sum(n for _, n, _ in arms) == t_round

    indices: list[tuple[int, float, float]] = []
    lines: list[str] = []
    for arm_id, n_a, mu_hat in arms:
        radius = math.sqrt(2.0 * math.log(t_round) / n_a)
        idx = mu_hat + radius
        indices.append((arm_id, radius, idx))
        lines.append(
            f"  arm {arm_id} (N={n_a:3d}, mu={mu_hat:.3f}): r={radius:.4f}, UCB1={idx:.4f}"
        )

    best_arm = max(indices, key=lambda item: item[2])[0]
    arm2_ucb = indices[1][2]
    # Solve 0.300 + sqrt(2*ln(1000)/N5) < arm2_ucb
    n5_min_cont = (2.0 * math.log(t_round)) / ((arm2_ucb - 0.300) ** 2)
    n5_min_int = math.floor(n5_min_cont) + 1

    assert best_arm == 5
    assert 0.300 + math.sqrt(2.0 * math.log(t_round) / n5_min_int) < arm2_ucb
    assert 0.300 + math.sqrt(2.0 * math.log(t_round) / (n5_min_int - 1)) >= arm2_ucb

    lines.append(
        f"  selected arm at t=1000    = arm {best_arm} (overtakes empirical best arm 2)"
    )
    lines.append(
        f"  arm 5 drop-below-arm-2 N5 = > {n5_min_cont:.2f} -> at least {n5_min_int} pulls"
    )
    return lines


def e14_two_state_mdp_bellman() -> list[str]:
    """E14 (MATH-17): Closed-form 2-state Bellman matrix inversion and value iteration."""
    gamma = 0.9
    r_vec = [10.0, -20.0]
    p_mat = [[0.8, 0.2], [0.4, 0.6]]

    a00 = 1.0 - gamma * p_mat[0][0]
    a01 = -gamma * p_mat[0][1]
    a10 = -gamma * p_mat[1][0]
    a11 = 1.0 - gamma * p_mat[1][1]
    det = a00 * a11 - a01 * a10

    v1 = (a11 * r_vec[0] - a01 * r_vec[1]) / det
    v2 = (-a10 * r_vec[0] + a00 * r_vec[1]) / det

    assert abs(det - 0.064) < 1e-12
    assert abs(v1 - 15.625) < 1e-12
    assert abs(v2 - (-31.25)) < 1e-12

    stat = [2.0 / 3.0, 1.0 / 3.0]
    avg_r = stat[0] * r_vec[0] + stat[1] * r_vec[1]
    scaled_avg_v = (1.0 - gamma) * (stat[0] * v1 + stat[1] * v2)
    assert abs(avg_r - 0.0) < 1e-12
    assert abs(scaled_avg_v - avg_r) < 1e-12

    # Value iteration for policy evaluation from v0 = (0, 0)
    vk = [0.0, 0.0]
    eps = 1e-4
    steps = 0
    while max(abs(vk[0] - v1), abs(vk[1] - v2)) >= eps:
        vk = [
            r_vec[0] + gamma * (p_mat[0][0] * vk[0] + p_mat[0][1] * vk[1]),
            r_vec[1] + gamma * (p_mat[1][0] * vk[0] + p_mat[1][1] * vk[1]),
        ]
        steps += 1

    # Also compare naive gamma^k bound vs actual spectral radius of P's non-unit eigenvalue (0.4)
    k_gamma_bound = math.ceil(math.log(eps / max(abs(v1), abs(v2))) / math.log(gamma))
    assert steps <= k_gamma_bound

    return [
        f"  det(I - gamma P)          = {det:.4f}",
        f"  exact v_pi                = ({v1:.4f}, {v2:.4f})",
        f"  stationary check          = r_bar={avg_r:.4f}, (1-gamma) mu^T v_pi={scaled_avg_v:.4e}",
        f"  iterative eval (< 1e-4)   = {steps} steps (generic gamma^k bound = {k_gamma_bound})",
    ]


def e15_bon_kl_and_rlhf_boltzmann() -> list[str]:
    """E15 (MATH-20): Best-of-N exact KL and RLHF KL-regularized Boltzmann closed form."""
    ns = [4, 16, 64, 256]
    lines: list[str] = []
    for n in ns:
        kl_exact = math.log(n) - (n - 1.0) / n
        kl_upper = math.log(n)
        gap = kl_upper - kl_exact
        assert kl_exact > 0.0
        assert abs(gap - (n - 1.0) / n) < 1e-12
        lines.append(
            f"  BoN N={n:3d}: exact KL={kl_exact:.4f} nats, ln(N)={kl_upper:.4f}, gap={gap:.4f}"
        )

    pi_ref = [0.5, 0.3, 0.2]
    rewards = [1.0, 2.0, 2.5]
    base_exp_r = sum(p * r for p, r in zip(pi_ref, rewards))
    assert abs(base_exp_r - 1.60) < 1e-12
    lines.append(f"  RLHF base E[r] (pi_ref)   = {base_exp_r:.4f}")

    prev_r = base_exp_r
    prev_kl = 0.0
    for beta in (1.0, 0.2):
        unnorm = [p * math.exp(r / beta) for p, r in zip(pi_ref, rewards)]
        z_beta = sum(unnorm)
        pi_star = [u / z_beta for u in unnorm]
        exp_r = sum(p * r for p, r in zip(pi_star, rewards))
        kl_val = sum(p * math.log(p / p0) for p, p0 in zip(pi_star, pi_ref))
        # Verify variational optimality: E[r] - beta * KL = beta * ln Z(beta)
        obj_lhs = exp_r - beta * kl_val
        obj_rhs = beta * math.log(z_beta)
        assert abs(obj_lhs - obj_rhs) < 1e-12
        assert exp_r > prev_r
        assert kl_val > prev_kl
        prev_r, prev_kl = exp_r, kl_val
        dist_str = ", ".join(f"{p:.4f}" for p in pi_star)
        lines.append(
            f"  beta={beta:.1f}: Z={z_beta:.4f}, pi*=({dist_str}), E[r]={exp_r:.4f}, KL={kl_val:.4f} nats"
        )

    return lines


EXERCISES: list[tuple[str, str, Callable[[], list[str]]]] = [
    (
        "E01",
        "Vol 1 · Binary Search Overflow & ADT Cardinality (MATH-01/02)",
        e01_binary_search_overflow_and_adt,
    ),
    (
        "E02",
        "Vol 1 · LoRA Compression & SVD Rank-2 Energy (MATH-03/04)",
        e02_lora_and_svd_energy,
    ),
    (
        "E03",
        "Vol 1 · Base-Rate Fallacy & 100-Way Fan-Out P99 (MATH-05)",
        e03_base_rate_and_fanout_p99,
    ),
    (
        "E04",
        "Vol 2 · M/M/1 Little's Law & Gunther USL Peak (MATH-21)",
        e04_little_law_and_usl,
    ),
    (
        "E05",
        "Vol 2 · 64-Bit ID Birthday Bound & Bloom Filter (MATH-22)",
        e05_birthday_id_and_bloom_filter,
    ),
    (
        "E06",
        "Vol 2 · Delayed PID Phase Lag & RS(6,3) Durability (MATH-25/26)",
        e06_pid_phase_lag_and_rs63,
    ),
    (
        "E07",
        "Vol 3 · Entropy, Cross-Entropy, KL, PPL & BPB (MATH-06)",
        e07_entropy_kl_ppl_bpb,
    ),
    (
        "E08",
        "Vol 3 · Quadratic Bowl GD vs Polyak Momentum (MATH-08/10)",
        e08_quadratic_bowl_gd_and_momentum,
    ),
    (
        "E09",
        "Vol 3 · PageRank Banach l1 Contraction Bound (MATH-09)",
        e09_pagerank_banach_contraction,
    ),
    (
        "E10",
        "Vol 4 · Attention Variance & MHA vs GQA KV Cache (MATH-11)",
        e10_attention_scaling_and_kv_cache,
    ),
    (
        "E11",
        "Vol 4 · Chinchilla Compute Allocation & Residual Flow (MATH-12)",
        e11_chinchilla_and_residual_flow,
    ),
    (
        "E12",
        "Vol 4 · Online Softmax Equivalence & INT8/INT4 SQNR (MATH-14)",
        e12_online_softmax_and_quantization,
    ),
    (
        "E13",
        "Vol 5 · 5-Arm UCB1 Confidence Radius & Overtake (MATH-16)",
        e13_ucb1_confidence_radius,
    ),
    (
        "E14",
        "Vol 5 · 2-State MDP Bellman Closed-Form Inversion (MATH-17)",
        e14_two_state_mdp_bellman,
    ),
    (
        "E15",
        "Vol 5 · Best-of-N Exact KL & RLHF Boltzmann Policy (MATH-20)",
        e15_bon_kl_and_rlhf_boltzmann,
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify all 15 engineering exercises in book/exercises.md."
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed output and only report failures",
    )
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    for code, title, fn in EXERCISES:
        lines = fn()
        if not args.quiet:
            print(f"[{code}] {title}")
            for line in lines:
                print(line)
    elapsed = time.monotonic() - t0
    if not args.quiet:
        print(
            f"\nAll {len(EXERCISES)}/{len(EXERCISES)} exercises verified ({elapsed:.4f}s)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
