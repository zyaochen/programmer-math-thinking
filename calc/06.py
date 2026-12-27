#!/usr/bin/env python3
"""MATH-06 Numerical & Algebraic Verification Script (Python standard library only).

Covers six self-contained verifications aligned with
book/06-information-theory-entropy-and-kl.md:
1. Binary Shannon entropy H(p), concavity, cross-entropy H(P, Q) lower bound,
   and Gibbs inequality D_KL(P || Q) >= 0.
2. Discrete source entropy, exact Huffman code construction, Kraft sum <= 1,
   Shannon's first source coding theorem H(P) <= L_bar < H(P) + 1, and skewed
   binary source overhead vs. block coding & arithmetic coding interval budget.
3. Conditional entropy, joint entropy chain rule, and mutual information I(X; Y)
   on a Binary Symmetric Channel (BSC).
4. Bimodal Gaussian mixture p(x) = 0.5*N(-2, 0.7^2) + 0.5*N(2, 0.7^2):
   closed-form Forward KL (mean-seeking) optimum vs. numerically optimized
   Reverse KL (mode-seeking) local optimum.
5. Disjoint-support distance behavior: 1D sliding Uniform[0, 1] vs. Uniform[theta, theta+1]
   (and WGAN Example 1 parallel lines) comparing KL, JS, TV, and Wasserstein-1 = |theta|,
   plus narrow Gaussian gradient saturation check.
6. MLE equivalence to empirical Forward KL minimization, and cross-tokenizer
   Perplexity (PPL) distortion vs. tokenizer-invariant Bits-Per-Byte (BPB).
"""

from __future__ import annotations

import heapq
import math
import random


# ---------------------------------------------------------------------------
# 1. Binary Entropy, Cross-Entropy, and Gibbs Inequality
# ---------------------------------------------------------------------------


def binary_entropy_bits(p: float) -> float:
    """Compute binary Shannon entropy H_2(p) in bits."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def binary_cross_entropy_bits(p: float, q: float) -> float:
    """Compute binary cross-entropy H(P, Q) in bits for P=(p,1-p), Q=(q,1-q)."""
    if q <= 0.0 or q >= 1.0:
        return math.inf
    term1 = 0.0 if p == 0.0 else -p * math.log2(q)
    term2 = 0.0 if p == 1.0 else -(1.0 - p) * math.log2(1.0 - q)
    return term1 + term2


def verify_binary_entropy_and_ce() -> dict[str, object]:
    """Verify H_2(p) concavity and H(P, Q) = H(P) + D_KL(P || Q) >= H(P)."""
    p_true = 0.7
    h_true = binary_entropy_bits(p_true)
    h_half = binary_entropy_bits(0.5)

    # Check Jensen / concavity at two endpoints
    p1, p2 = 0.2, 0.8
    mid = 0.5 * (p1 + p2)
    jensen_gap = binary_entropy_bits(mid) - 0.5 * (
        binary_entropy_bits(p1) + binary_entropy_bits(p2)
    )
    assert jensen_gap > 0.0

    ce_rows = []
    for q in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95]:
        ce = binary_cross_entropy_bits(p_true, q)
        kl = ce - h_true
        assert kl >= -1e-12
        ce_rows.append((q, ce, kl))

    min_q, min_ce, min_kl = min(ce_rows, key=lambda r: r[1])
    assert abs(min_q - p_true) < 1e-12
    assert abs(min_kl) < 1e-12
    return {
        "p_true": p_true,
        "H_p_true_bits": h_true,
        "H_half_bits": h_half,
        "jensen_gap_02_08": jensen_gap,
        "ce_rows": ce_rows,
    }


# ---------------------------------------------------------------------------
# 2. Huffman Coding, Kraft Inequality & Arithmetic Coding Gap
# ---------------------------------------------------------------------------


def build_huffman_codes(probs: dict[str, float]) -> dict[str, str]:
    """Build an optimal binary prefix-free Huffman code for a discrete distribution."""
    if len(probs) == 1:
        sym = next(iter(probs))
        return {sym: "0"}
    heap: list[tuple[float, int, object]] = []
    counter = 0
    for sym, prob in probs.items():
        heapq.heappush(heap, (prob, counter, sym))
        counter += 1
    while len(heap) > 1:
        p1, _, n1 = heapq.heappop(heap)
        p2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (p1 + p2, counter, (n1, n2)))
        counter += 1

    codes: dict[str, str] = {}

    def walk(node: object, prefix: str) -> None:
        if isinstance(node, str):
            codes[node] = prefix
        else:
            left, right = node  # type: ignore[misc]
            walk(left, prefix + "0")
            walk(right, prefix + "1")

    walk(heap[0][2], "")
    return codes


def shannon_entropy_bits(probs: dict[str, float]) -> float:
    """Compute Shannon entropy H(P) = -sum p_i log2 p_i in bits."""
    return -sum(p * math.log2(p) for p in probs.values() if p > 0.0)


def verify_huffman_and_kraft() -> dict[str, object]:
    """Verify Kraft inequality, Huffman optimality, and block/arithmetic coding gap."""
    # Source A: 6-symbol production log-event distribution
    source_a = {
        "OK": 0.45,
        "CACHE_HIT": 0.25,
        "REDIRECT": 0.12,
        "RETRY": 0.08,
        "TIMEOUT": 0.06,
        "ERR_5XX": 0.04,
    }
    assert abs(sum(source_a.values()) - 1.0) < 1e-12
    h_a = shannon_entropy_bits(source_a)
    codes_a = build_huffman_codes(source_a)
    avg_len_a = sum(source_a[s] * len(codes_a[s]) for s in source_a)
    kraft_a = sum(2.0 ** (-len(codes_a[s])) for s in source_a)
    redundancy_a = avg_len_a - h_a
    # Check prefix-free property explicitly
    code_list = list(codes_a.values())
    for i, c1 in enumerate(code_list):
        for j, c2 in enumerate(code_list):
            if i != j:
                assert not c2.startswith(c1)
    assert h_a <= avg_len_a < h_a + 1.0
    assert abs(kraft_a - 1.0) < 1e-12

    # Source B: highly skewed binary source P=(0.95, 0.05)
    p0, p1 = 0.95, 0.05
    h_b = binary_entropy_bits(p0)
    huff_1 = 1.0  # Single-symbol binary Huffman must use 1 bit per symbol

    # Block Huffman for k=4 symbols (16 joint tuples)
    block4_probs: dict[str, float] = {}
    for mask in range(16):
        bits = f"{mask:04b}"
        ones = bits.count("1")
        zeros = 4 - ones
        block4_probs[bits] = (p0**zeros) * (p1**ones)
    codes_b4 = build_huffman_codes(block4_probs)
    avg_len_b4_per_sym = (
        sum(block4_probs[s] * len(codes_b4[s]) for s in block4_probs) / 4.0
    )
    kraft_b4 = sum(2.0 ** (-len(codes_b4[s])) for s in block4_probs)
    assert abs(kraft_b4 - 1.0) < 1e-12

    # Arithmetic coding theoretical bound on N=1000 i.i.d. symbols:
    # Exact interval width W = prod p(x_i), bits <= ceil(-log2 W) + 1 <= -log2 W + 2
    n_seq = 1000
    expected_arith_bits_per_sym = h_b + 2.0 / n_seq

    return {
        "source_a": source_a,
        "codes_a": codes_a,
        "H_a_bits": h_a,
        "H_a_nats": h_a * math.log(2.0),
        "avg_len_a": avg_len_a,
        "redundancy_a": redundancy_a,
        "kraft_a": kraft_a,
        "H_b_bits": h_b,
        "huff_1_bits": huff_1,
        "huff_1_overhead_pct": (huff_1 - h_b) / h_b * 100.0,
        "huff_block4_per_sym": avg_len_b4_per_sym,
        "arith_1000_upper_per_sym": expected_arith_bits_per_sym,
    }


# ---------------------------------------------------------------------------
# 3. Conditional Entropy & Mutual Information on a Binary Symmetric Channel
# ---------------------------------------------------------------------------


def verify_mutual_information() -> dict[str, object]:
    """Verify chain rule H(X,Y) = H(X) + H(Y|X) and I(X;Y) = D_KL(P_XY || P_X P_Y)."""
    rows = []
    px = [0.5, 0.5]
    for eps in [0.0, 0.05, 0.1, 0.2, 0.5]:
        # Joint distribution P(X=x, Y=y)
        pxy = [
            [px[0] * (1.0 - eps), px[0] * eps],
            [px[1] * eps, px[1] * (1.0 - eps)],
        ]
        py = [pxy[0][0] + pxy[1][0], pxy[0][1] + pxy[1][1]]
        h_x = -sum(p * math.log2(p) for p in px if p > 0)
        h_y = -sum(p * math.log2(p) for p in py if p > 0)
        h_xy = -sum(
            pxy[i][j] * math.log2(pxy[i][j])
            for i in range(2)
            for j in range(2)
            if pxy[i][j] > 0
        )
        h_y_given_x = h_xy - h_x
        mi = h_x + h_y - h_xy
        # Compute I(X; Y) directly as D_KL(P_XY || P_X P_Y)
        kl_mi = sum(
            pxy[i][j] * math.log2(pxy[i][j] / (px[i] * py[j]))
            for i in range(2)
            for j in range(2)
            if pxy[i][j] > 0
        )
        assert abs(mi - kl_mi) < 1e-12
        assert abs(mi - (1.0 - binary_entropy_bits(eps))) < 1e-12
        rows.append((eps, h_x, h_y_given_x, h_xy, mi))
    return {"bsc_rows": rows}


# ---------------------------------------------------------------------------
# 4. Bimodal Gaussian Mixture: Forward KL vs. Reverse KL
# ---------------------------------------------------------------------------


def normal_pdf(x: float, mu: float, sigma: float) -> float:
    """Evaluate 1D Gaussian density N(x; mu, sigma^2)."""
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def bimodal_gmm_pdf(x: float) -> float:
    """Target bimodal mixture: 0.5*N(-2, 0.7^2) + 0.5*N(2, 0.7^2)."""
    return 0.5 * normal_pdf(x, -2.0, 0.7) + 0.5 * normal_pdf(x, 2.0, 0.7)


def kl_p_q_nats(xs: list[float], dx: float, mu: float, sigma: float) -> float:
    """Numerical integral for Forward KL: D_KL(p || q) in nats."""
    total = 0.0
    for x in xs:
        px = bimodal_gmm_pdf(x)
        if px > 1e-300:
            qx = max(normal_pdf(x, mu, sigma), 1e-300)
            total += px * math.log(px / qx) * dx
    return total


def kl_q_p_nats(xs: list[float], dx: float, mu: float, sigma: float) -> float:
    """Numerical integral for Reverse KL: D_KL(q || p) in nats."""
    total = 0.0
    for x in xs:
        qx = normal_pdf(x, mu, sigma)
        if qx > 1e-300:
            px = max(bimodal_gmm_pdf(x), 1e-300)
            total += qx * math.log(qx / px) * dx
    return total


def verify_forward_vs_reverse_kl() -> dict[str, object]:
    """Compare optimal single-Gaussian fits under Forward KL vs. Reverse KL."""
    x_min, x_max, n_grid = -10.0, 10.0, 4000
    dx = (x_max - x_min) / n_grid
    xs = [x_min + (i + 0.5) * dx for i in range(n_grid)]

    norm_p = sum(bimodal_gmm_pdf(x) * dx for x in xs)
    assert abs(norm_p - 1.0) < 1e-10

    # Forward KL closed-form moment-matching optimum:
    # mu* = E_p[X] = 0, sigma* = sqrt(0.5*(4+0.49) + 0.5*(4+0.49)) = sqrt(4.49)
    mu_fwd = 0.0
    sigma_fwd = math.sqrt(4.0 + 0.7**2)
    fwd_kl_at_fwd = kl_p_q_nats(xs, dx, mu_fwd, sigma_fwd)
    rev_kl_at_fwd = kl_q_p_nats(xs, dx, mu_fwd, sigma_fwd)

    # Reverse KL local optimum (right mode, mu > 0): coarse grid + coordinate refinement
    best_val = math.inf
    best_mu, best_sigma = 2.0, 0.7
    for i in range(40):
        mu = 1.6 + i * 0.02
        for j in range(40):
            sigma = 0.55 + j * 0.01
            val = kl_q_p_nats(xs, dx, mu, sigma)
            if val < best_val:
                best_val, best_mu, best_sigma = val, mu, sigma

    # Fine coordinate-descent refinement down to 1e-5 step
    step_mu, step_sigma = 0.01, 0.005
    for _ in range(12):
        improved = True
        while improved:
            improved = False
            for d_mu, d_s in [
                (step_mu, 0.0),
                (-step_mu, 0.0),
                (0.0, step_sigma),
                (0.0, -step_sigma),
            ]:
                cand_s = best_sigma + d_s
                if cand_s <= 0.05:
                    continue
                cand_mu = best_mu + d_mu
                val = kl_q_p_nats(xs, dx, cand_mu, cand_s)
                if val < best_val - 1e-12:
                    best_val, best_mu, best_sigma = val, cand_mu, cand_s
                    improved = True
        step_mu *= 0.5
        step_sigma *= 0.5

    rev_kl_at_rev = best_val
    fwd_kl_at_rev = kl_p_q_nats(xs, dx, best_mu, best_sigma)

    # Check valley density at x = 0 and left-mode density at x = -2
    p_at_0 = bimodal_gmm_pdf(0.0)
    q_fwd_at_0 = normal_pdf(0.0, mu_fwd, sigma_fwd)
    q_rev_at_0 = normal_pdf(0.0, best_mu, best_sigma)
    p_at_m2 = bimodal_gmm_pdf(-2.0)
    q_fwd_at_m2 = normal_pdf(-2.0, mu_fwd, sigma_fwd)
    q_rev_at_m2 = normal_pdf(-2.0, best_mu, best_sigma)

    # Triangle inequality counterexample for KL divergence (in nats):
    # P=(0.9, 0.1), M=(0.5, 0.5), Q=(0.1, 0.9)
    def disc_kl(a: tuple[float, float], b: tuple[float, float]) -> float:
        return sum(x * math.log(x / y) for x, y in zip(a, b))

    kl_pq = disc_kl((0.9, 0.1), (0.1, 0.9))
    kl_pm = disc_kl((0.9, 0.1), (0.5, 0.5))
    kl_mq = disc_kl((0.5, 0.5), (0.1, 0.9))
    assert kl_pq > kl_pm + kl_mq

    return {
        "norm_p": norm_p,
        "mu_fwd": mu_fwd,
        "sigma_fwd": sigma_fwd,
        "fwd_kl_at_fwd_nats": fwd_kl_at_fwd,
        "fwd_kl_at_fwd_bits": fwd_kl_at_fwd / math.log(2.0),
        "rev_kl_at_fwd_nats": rev_kl_at_fwd,
        "mu_rev": best_mu,
        "sigma_rev": best_sigma,
        "rev_kl_at_rev_nats": rev_kl_at_rev,
        "rev_kl_at_rev_bits": rev_kl_at_rev / math.log(2.0),
        "fwd_kl_at_rev_nats": fwd_kl_at_rev,
        "p_at_0": p_at_0,
        "q_fwd_at_0": q_fwd_at_0,
        "q_rev_at_0": q_rev_at_0,
        "p_at_m2": p_at_m2,
        "q_fwd_at_m2": q_fwd_at_m2,
        "q_rev_at_m2": q_rev_at_m2,
        "tri_kl_pq": kl_pq,
        "tri_kl_pm": kl_pm,
        "tri_kl_mq": kl_mq,
    }


# ---------------------------------------------------------------------------
# 5. Disjoint Support: KL, JS, TV vs. Wasserstein-1 Distance
# ---------------------------------------------------------------------------


def uniform_cdf(x: float, low: float, high: float) -> float:
    """CDF of Uniform[low, high]."""
    if x <= low:
        return 0.0
    if x >= high:
        return 1.0
    return (x - low) / (high - low)


def js_divergence_sliding_uniform_nats(theta: float) -> float:
    """Exact JS(Uniform[0, 1] || Uniform[theta, theta+1]) in nats for theta >= 0."""
    overlap = max(0.0, 1.0 - abs(theta))
    disjoint_mass = 1.0 - overlap
    # On disjoint regions of total length 2*disjoint_mass, M(x) = 0.5,
    # contributing 0.5 * disjoint_mass * ln(2) + 0.5 * disjoint_mass * ln(2).
    return disjoint_mass * math.log(2.0)


def w1_sliding_uniform_numerical(theta: float, n_grid: int = 4000) -> float:
    """Numerical W_1 = integral |F_P(x) - F_Q(x)| dx for Uniform[0,1] vs Uniform[theta,theta+1]."""
    x_min = min(0.0, theta) - 0.1
    x_max = max(1.0, theta + 1.0) + 0.1
    dx = (x_max - x_min) / n_grid
    return sum(
        abs(uniform_cdf(x_min + (i + 0.5) * dx, 0.0, 1.0)
            - uniform_cdf(x_min + (i + 0.5) * dx, theta, theta + 1.0)) * dx
        for i in range(n_grid)
    )


def js_two_gaussians_nats(theta: float, sigma: float) -> float:
    """Numerical JS(N(0, sigma^2) || N(theta, sigma^2)) in nats."""
    x_min = -10.0 * sigma
    x_max = theta + 10.0 * sigma
    n_grid = 4000
    dx = (x_max - x_min) / n_grid
    total = 0.0
    for i in range(n_grid):
        x = x_min + (i + 0.5) * dx
        p = normal_pdf(x, 0.0, sigma)
        q = normal_pdf(x, theta, sigma)
        m = 0.5 * (p + q)
        if p > 1e-300 and m > 1e-300:
            total += 0.5 * p * math.log(p / m) * dx
        if q > 1e-300 and m > 1e-300:
            total += 0.5 * q * math.log(q / m) * dx
    return total


def verify_disjoint_support_distances() -> dict[str, object]:
    """Verify KL, JS, TV, and W_1 on sliding uniforms and WGAN parallel lines."""
    ln2 = math.log(2.0)
    rows = []
    for theta in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        kl = 0.0 if theta == 0.0 else math.inf
        js = js_divergence_sliding_uniform_nats(theta)
        tv = min(1.0, abs(theta))
        w1_exact = abs(theta)
        w1_num = w1_sliding_uniform_numerical(theta)
        assert abs(w1_num - w1_exact) < 1e-4
        if theta >= 1.0:
            assert abs(js - ln2) < 1e-12
        rows.append((theta, kl, js, tv, w1_exact, w1_num))

    # Narrow Gaussian (sigma=0.05) gradient saturation check for JS vs W_1
    sigma = 0.05
    h = 1e-4
    gauss_rows = []
    for theta in [0.1, 0.2, 0.5, 1.0]:
        js_val = js_two_gaussians_nats(theta, sigma)
        djs_dtheta = (
            js_two_gaussians_nats(theta + h, sigma)
            - js_two_gaussians_nats(theta - h, sigma)
        ) / (2.0 * h)
        # W_1 between N(0, sigma^2) and N(theta, sigma^2) equals |theta| exactly
        gauss_rows.append((theta, js_val, djs_dtheta, abs(theta), 1.0))

    return {
        "ln2": ln2,
        "sliding_uniform_rows": rows,
        "narrow_gaussian_rows": gauss_rows,
    }


# ---------------------------------------------------------------------------
# 6. MLE = Forward KL Minimization, and Perplexity (PPL) vs. Bits-Per-Byte (BPB)
# ---------------------------------------------------------------------------


def verify_mle_ppl_bpb() -> dict[str, object]:
    """Verify NLL = H(P_hat) + D_KL(P_hat || Q) and cross-tokenizer PPL vs. BPB."""
    rng = random.Random(202606)
    true_probs = [0.40, 0.30, 0.20, 0.10]
    n_samples = 2000
    counts = [0, 0, 0, 0]
    for _ in range(n_samples):
        u = rng.random()
        acc = 0.0
        for idx, p in enumerate(true_probs):
            acc += p
            if u <= acc:
                counts[idx] += 1
                break
    p_hat = [c / n_samples for c in counts]
    h_hat_nats = -sum(p * math.log(p) for p in p_hat if p > 0)

    # Check identity NLL(Q) == H(P_hat) + D_KL(P_hat || Q) on candidate Q models
    candidates = {
        "MLE (Q = P_hat)": p_hat,
        "True P": true_probs,
        "Uniform": [0.25, 0.25, 0.25, 0.25],
        "Miscalibrated": [0.70, 0.10, 0.10, 0.10],
    }
    mle_rows = []
    for name, q in candidates.items():
        nll = -sum((counts[i] / n_samples) * math.log(q[i]) for i in range(4))
        kl = sum(p_hat[i] * math.log(p_hat[i] / q[i]) for i in range(4) if p_hat[i] > 0)
        assert abs(nll - (h_hat_nats + kl)) < 1e-12
        mle_rows.append((name, nll, h_hat_nats, kl))

    # Cross-tokenizer PPL vs. BPB exact arithmetic on identical L_B = 3600 UTF-8 bytes
    l_bytes = 3600
    bpt_a = 3.2  # bytes/token for Tokenizer A -> 1125 tokens
    bpt_b = 4.5  # bytes/token for Tokenizer B -> 800 tokens
    lt_a = int(round(l_bytes / bpt_a))
    lt_b = int(round(l_bytes / bpt_b))
    assert lt_a == 1125 and lt_b == 800

    # Scenario 1: Identical compression quality (BPB = 0.8000 bits/byte)
    bpb_equal = 0.8000
    total_bits_s1 = l_bytes * bpb_equal  # 2880.0 bits
    loss_a_bits_s1 = total_bits_s1 / lt_a
    loss_b_bits_s1 = total_bits_s1 / lt_b
    loss_a_nats_s1 = loss_a_bits_s1 * math.log(2.0)
    loss_b_nats_s1 = loss_b_bits_s1 * math.log(2.0)
    ppl_a_s1 = math.exp(loss_a_nats_s1)
    ppl_b_s1 = math.exp(loss_b_nats_s1)
    # Inverse check: recover BPB from (L_T / L_B) * loss_nats / ln(2)
    bpb_a_check = (lt_a / l_bytes) * loss_a_nats_s1 / math.log(2.0)
    bpb_b_check = (lt_b / l_bytes) * loss_b_nats_s1 / math.log(2.0)
    assert abs(bpb_a_check - bpb_equal) < 1e-12
    assert abs(bpb_b_check - bpb_equal) < 1e-12

    # Scenario 2: Model B is genuinely 10% better (BPB = 0.7200 vs 0.8000)
    # yet still shows higher token-level PPL!
    bpb_b_s2 = 0.7200
    total_bits_b_s2 = l_bytes * bpb_b_s2  # 2592.0 bits
    loss_b_bits_s2 = total_bits_b_s2 / lt_b
    loss_b_nats_s2 = loss_b_bits_s2 * math.log(2.0)
    ppl_b_s2 = math.exp(loss_b_nats_s2)
    assert ppl_b_s2 > ppl_a_s1 and bpb_b_s2 < bpb_equal

    # Gao et al. (2020) The Pile GPT-2 token-to-byte ratio: 0.29335 tokens/byte
    pile_gpt2_ratio = 0.29335
    pile_gpt2_bpt = 1.0 / pile_gpt2_ratio

    return {
        "p_hat": p_hat,
        "h_hat_nats": h_hat_nats,
        "mle_rows": mle_rows,
        "l_bytes": l_bytes,
        "lt_a": lt_a,
        "lt_b": lt_b,
        "bpt_a": bpt_a,
        "bpt_b": bpt_b,
        "s1": {
            "bpb": bpb_equal,
            "total_bits": total_bits_s1,
            "loss_a_bits": loss_a_bits_s1,
            "loss_a_nats": loss_a_nats_s1,
            "ppl_a": ppl_a_s1,
            "loss_b_bits": loss_b_bits_s1,
            "loss_b_nats": loss_b_nats_s1,
            "ppl_b": ppl_b_s1,
            "ppl_ratio_b_over_a": ppl_b_s1 / ppl_a_s1,
        },
        "s2": {
            "bpb_a": bpb_equal,
            "ppl_a": ppl_a_s1,
            "bpb_b": bpb_b_s2,
            "loss_b_bits": loss_b_bits_s2,
            "loss_b_nats": loss_b_nats_s2,
            "ppl_b": ppl_b_s2,
        },
        "pile_gpt2_ratio": pile_gpt2_ratio,
        "pile_gpt2_bpt": pile_gpt2_bpt,
    }


def main() -> None:
    print("=== 1. Binary Entropy & Cross-Entropy Lower Bound ===")
    r1 = verify_binary_entropy_and_ce()
    print(f"H(0.5) = {r1['H_half_bits']:.4f} bits, H(0.7) = {r1['H_p_true_bits']:.4f} bits")
    print(f"Jensen concavity gap at (0.2, 0.8): {r1['jensen_gap_02_08']:.4f} bits")
    for q, ce, kl in r1["ce_rows"]:  # type: ignore[union-attr]
        print(f"  q={q:4.2f} -> H(P,Q)={ce:.4f} bits, D_KL(P||Q)={kl:.4f} bits")

    print("\n=== 2. Huffman Coding, Kraft Inequality & Arithmetic Coding ===")
    r2 = verify_huffman_and_kraft()
    print(f"Source A H(P) = {r2['H_a_bits']:.4f} bits ({r2['H_a_nats']:.4f} nats)")
    for s, p in r2["source_a"].items():  # type: ignore[union-attr]
        code = r2["codes_a"][s]  # type: ignore[index]
        print(f"  {s:10s}: p={p:.2f}, -log2(p)={-math.log2(p):.4f}, code={code:5s} (len={len(code)})")
    print(
        f"Source A Huffman avg_len = {r2['avg_len_a']:.4f} bits, "
        f"redundancy = {r2['redundancy_a']:.4f} bits, Kraft sum = {r2['kraft_a']:.4f}"
    )
    print(
        f"Source B (0.95/0.05): H(P) = {r2['H_b_bits']:.4f} bits, "
        f"1-sym Huffman = {r2['huff_1_bits']:.4f} bits (+{r2['huff_1_overhead_pct']:.1f}%), "
        f"4-sym block Huffman = {r2['huff_block4_per_sym']:.4f} bits/sym, "
        f"Arith(N=1000) <= {r2['arith_1000_upper_per_sym']:.4f} bits/sym"
    )

    print("\n=== 3. Mutual Information on Binary Symmetric Channel (BSC) ===")
    r3 = verify_mutual_information()
    for eps, hx, hyx, hxy, mi in r3["bsc_rows"]:  # type: ignore[union-attr]
        print(
            f"  eps={eps:4.2f}: H(X)={hx:.4f}, H(Y|X)={hyx:.4f}, "
            f"H(X,Y)={hxy:.4f}, I(X;Y)={mi:.4f} bits"
        )

    print("\n=== 4. Bimodal GMM: Forward KL vs. Reverse KL ===")
    r4 = verify_forward_vs_reverse_kl()
    print(
        f"Forward KL optimum: mu={r4['mu_fwd']:.4f}, sigma={r4['sigma_fwd']:.4f}, "
        f"D_KL(p||q)={r4['fwd_kl_at_fwd_nats']:.4f} nats ({r4['fwd_kl_at_fwd_bits']:.4f} bits), "
        f"D_KL(q||p)={r4['rev_kl_at_fwd_nats']:.4f} nats"
    )
    print(
        f"Reverse KL optimum: mu={r4['mu_rev']:.4f}, sigma={r4['sigma_rev']:.4f}, "
        f"D_KL(q||p)={r4['rev_kl_at_rev_nats']:.4f} nats ({r4['rev_kl_at_rev_bits']:.4f} bits), "
        f"D_KL(p||q)={r4['fwd_kl_at_rev_nats']:.4f} nats"
    )
    print(
        f"Valley x=0 densities: p(0)={r4['p_at_0']:.5f}, "
        f"q_fwd(0)={r4['q_fwd_at_0']:.5f}, q_rev(0)={r4['q_rev_at_0']:.5f}"
    )
    print(
        f"Left mode x=-2 densities: p(-2)={r4['p_at_m2']:.5f}, "
        f"q_fwd(-2)={r4['q_fwd_at_m2']:.5f}, q_rev(-2)={r4['q_rev_at_m2']:.3e}"
    )
    print(
        f"KL triangle violation (P=0.9, M=0.5, Q=0.1): "
        f"KL(P||Q)={r4['tri_kl_pq']:.4f} > KL(P||M)({r4['tri_kl_pm']:.4f}) + "
        f"KL(M||Q)({r4['tri_kl_mq']:.4f}) = {r4['tri_kl_pm'] + r4['tri_kl_mq']:.4f} nats"
    )

    print("\n=== 5. Disjoint Support: KL, JS, TV vs. Wasserstein-1 ===")
    r5 = verify_disjoint_support_distances()
    print(f"ln(2) = {r5['ln2']:.6f} nats")
    for theta, kl, js, tv, w1e, w1n in r5["sliding_uniform_rows"]:  # type: ignore[union-attr]
        kl_s = "0.0000" if kl == 0.0 else "   inf"
        print(
            f"  theta={theta:4.2f}: KL={kl_s}, JS={js:.4f} nats, "
            f"TV={tv:.4f}, W1_exact={w1e:.4f} (num={w1n:.4f})"
        )
    print("Narrow Gaussian (sigma=0.05) JS gradient saturation vs W1 gradient=1:")
    for theta, jsv, djs, w1v, dw1 in r5["narrow_gaussian_rows"]:  # type: ignore[union-attr]
        print(
            f"  theta={theta:4.2f}: JS={jsv:.6f}, dJS/dtheta={djs:.3e}, "
            f"W1={w1v:.4f}, dW1/dtheta={dw1:.1f}"
        )

    print("\n=== 6. MLE = Forward KL & Cross-Tokenizer PPL vs. BPB ===")
    r6 = verify_mle_ppl_bpb()
    print(f"Empirical P_hat (N=2000): {[round(x, 4) for x in r6['p_hat']]}, H(P_hat)={r6['h_hat_nats']:.4f} nats")  # type: ignore[union-attr]
    for name, nll, h_hat, kl in r6["mle_rows"]:  # type: ignore[union-attr]
        print(f"  {name:16s}: NLL={nll:.4f} = H({h_hat:.4f}) + KL({kl:.4f}) nats")
    s1 = r6["s1"]  # type: ignore[assignment]
    s2 = r6["s2"]  # type: ignore[assignment]
    print(
        f"Text L_B={r6['l_bytes']} bytes | Tok A: {r6['bpt_a']} B/tok ({r6['lt_a']} toks) "
        f"| Tok B: {r6['bpt_b']} B/tok ({r6['lt_b']} toks)"
    )
    print(
        f"Scenario 1 (equal BPB={s1['bpb']:.4f}): "
        f"A loss={s1['loss_a_nats']:.4f} nats ({s1['loss_a_bits']:.4f} bits) -> PPL={s1['ppl_a']:.4f} | "
        f"B loss={s1['loss_b_nats']:.4f} nats ({s1['loss_b_bits']:.4f} bits) -> PPL={s1['ppl_b']:.4f} "
        f"(ratio={s1['ppl_ratio_b_over_a']:.2f}x)"
    )
    print(
        f"Scenario 2 (B better: BPB={s2['bpb_b']:.4f} vs A={s2['bpb_a']:.4f}): "
        f"PPL_A={s2['ppl_a']:.4f} vs PPL_B={s2['ppl_b']:.4f} (PPL ranks worse model A first!)"
    )
    print(
        f"The Pile GPT-2 ratio: {r6['pile_gpt2_ratio']:.5f} tok/byte "
        f"({r6['pile_gpt2_bpt']:.4f} bytes/tok)"
    )


if __name__ == "__main__":
    main()
