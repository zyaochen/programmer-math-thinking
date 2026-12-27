#!/usr/bin/env python3
"""MATH-14 Numerical Verification Script (Python standard library only).

Covers five self-contained verifications aligned with
book/14-floating-point-precision-and-numerical-stability.md:
1. Exact IEEE 754 / AI floating-point format parameters (FP32, FP16, BF16,
   FP8-E4M3, FP8-E5M2), FP16 Softmax overflow vs. Safe Softmax, and
   Mixed Precision loss scaling / master-weight swamping.
2. Strict IEEE 754 FP32 summation simulation via struct.pack('f', ...):
   naive sequential summation vs. pairwise tree summation vs. Kahan
   compensated summation up to n = 1,000,000.
3. Catastrophic cancellation in textbook one-pass variance vs. Welford
   single-pass recurrence on shifted datasets (1e8 + {1, 2, 3} and 1e9 + {1, 2, 3}).
4. FlashAttention blockwise Online Safe Softmax (4 blocks x 16 tokens, d = 8)
   vs. global Safe Softmax (max abs error < 1e-15) and HBM IO / memory analysis.
5. Quantization math: uniform quantization variance Delta^2 / 12, W8A8 with
   100x activation outliers vs. SmoothQuant migration alpha in [0, 1], and
   GPTQ second-order Hessian error compensation vs. Round-To-Nearest (RTN).
"""

from __future__ import annotations

import math
import random
import struct
from decimal import Decimal, getcontext


# ---------------------------------------------------------------------------
# Helpers: strict IEEE 754 FP32 & FP16 rounding using Python standard library
# ---------------------------------------------------------------------------


def f32(x: float) -> float:
    """Round a Python float (FP64) to IEEE 754 binary32 (round-to-nearest-even)."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f16(x: float) -> float:
    """Round a Python float (FP64) to IEEE 754 binary16 (round-to-nearest-even)."""
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def bf16(x: float) -> float:
    """Round a Python float to BFLOAT16 (round-to-nearest-even on top 16 bits of FP32)."""
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return f32(x)
    bits = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    lsb = (bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    rounded = (bits + rounding_bias) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


# ---------------------------------------------------------------------------
# 1. Floating-Point Formats, FP16 Softmax Overflow, and Mixed Precision
# ---------------------------------------------------------------------------


def verify_float_formats_and_safe_softmax() -> dict[str, object]:
    """Compute exact bit-layout parameters for FP32/FP16/BF16/FP8-E4M3/FP8-E5M2
    and demonstrate FP16 Softmax overflow vs. Log-Sum-Exp Safe Softmax.

    Convention:
      e = exponent bits, p = explicit mantissa (fraction) bits (total bits = 1+e+p).
      eps_mach = ulp(1.0) = 2^(-p); unit roundoff u = 0.5 * eps_mach = 2^(-(p+1)).
      FP8-E4M3 follows Micikevicius et al. (2022): no Inf, only S.1111.111 is NaN,
      so max normal exponent is 15 - 7 = 8 with mantissa 110_2 (1.75 * 2^8 = 448).
    """
    specs = [
        ("FP32", 8, 23, 127, False),
        ("FP16", 5, 10, 15, False),
        ("BF16", 8, 7, 127, False),
        ("FP8-E4M3", 4, 3, 7, True),
        ("FP8-E5M2", 5, 2, 15, False),
    ]
    formats: list[dict[str, object]] = []
    for name, e_bits, p_bits, bias, no_inf in specs:
        eps_mach = 2.0 ** (-p_bits)
        unit_roundoff = 2.0 ** (-(p_bits + 1))
        e_min = 1 - bias
        min_normal = 2.0**e_min
        min_subnormal = 2.0 ** (e_min - p_bits)
        if no_inf:
            e_max = (2**e_bits - 1) - bias
            # Max non-NaN significand has all-1s except LSB=0: (2 - 2^(1-p_bits))
            max_sig = 2.0 - 2.0 ** (1 - p_bits)
            max_finite = max_sig * (2.0**e_max)
        else:
            e_max = (2**e_bits - 2) - bias
            max_sig = 2.0 - 2.0 ** (-p_bits)
            max_finite = max_sig * (2.0**e_max)
        formats.append(
            {
                "name": name,
                "bits": 1 + e_bits + p_bits,
                "exp_bits": e_bits,
                "mant_bits": p_bits,
                "bias": bias,
                "eps_mach": eps_mach,
                "unit_roundoff": unit_roundoff,
                "min_normal": min_normal,
                "min_subnormal": min_subnormal,
                "max_finite": max_finite,
            }
        )

    # Assert exact canonical values
    by_name = {f["name"]: f for f in formats}
    assert by_name["FP16"]["max_finite"] == 65504.0
    assert by_name["FP8-E4M3"]["max_finite"] == 448.0
    assert by_name["FP8-E5M2"]["max_finite"] == 57344.0

    # FP16 naive Softmax overflow vs. Safe Softmax (logits = [12, 11, 10])
    logits = [12.0, 11.0, 10.0]
    fp16_overflow_threshold = math.log(65504.0)
    naive_exps_f16 = [f16(math.exp(x)) for x in logits]
    naive_sum_f16 = f16(sum(naive_exps_f16))
    naive_softmax_f16 = [
        float("nan") if (math.isinf(v) and math.isinf(naive_sum_f16)) else f16(v / naive_sum_f16)
        for v in naive_exps_f16
    ]

    m = max(logits)
    safe_exps_f16 = [f16(math.exp(x - m)) for x in logits]
    safe_sum_f16 = f16(sum(safe_exps_f16))
    safe_softmax_f16 = [f16(v / safe_sum_f16) for v in safe_exps_f16]
    exact_exps = [math.exp(x - m) for x in logits]
    exact_softmax = [v / sum(exact_exps) for v in exact_exps]
    safe_max_err = max(abs(a - b) for a, b in zip(safe_softmax_f16, exact_softmax))

    assert math.isinf(naive_exps_f16[0])
    assert math.isnan(naive_softmax_f16[0])
    assert all(math.isfinite(v) for v in safe_softmax_f16)

    # Mixed Precision Loss Scaling & Master-Weight Swamping demonstration
    small_grad = 2.0**-25  # ~2.9802e-8 < FP16 min_subnormal (2^-24)
    grad_unscaled_f16 = f16(small_grad)  # flushes to 0.0
    loss_scale = 1024.0  # 2^10
    grad_scaled_f16 = f16(small_grad * loss_scale)  # 2^-15 (subnormal/preserved)
    grad_recovered_f32 = f32(grad_scaled_f16 / loss_scale)
    assert grad_unscaled_f16 == 0.0
    assert abs(grad_recovered_f32 - small_grad) == 0.0

    # Master-weight swamping: w = 1.0, delta = 2^-12 (~2.44e-4 < 0.5 * ulp_FP16(1.0) = 2^-11)
    w_f16 = f16(1.0)
    delta = 2.0**-12
    w_after_1000_f16 = w_f16
    for _ in range(1000):
        w_after_1000_f16 = f16(w_after_1000_f16 - f16(delta))
    w_after_1000_f32 = f32(1.0)
    for _ in range(1000):
        w_after_1000_f32 = f32(w_after_1000_f32 - f32(delta))
    expected_w = 1.0 - 1000.0 * delta
    assert w_after_1000_f16 == 1.0  # completely frozen!
    assert abs(w_after_1000_f32 - expected_w) < 1e-6

    return {
        "formats": formats,
        "fp16_exp_overflow_threshold": fp16_overflow_threshold,
        "exp_12_exact": math.exp(12.0),
        "naive_exps_f16": naive_exps_f16,
        "naive_softmax_f16": naive_softmax_f16,
        "safe_softmax_f16": safe_softmax_f16,
        "exact_softmax": exact_softmax,
        "safe_f16_max_err": safe_max_err,
        "small_grad": small_grad,
        "grad_unscaled_f16": grad_unscaled_f16,
        "loss_scale": loss_scale,
        "grad_scaled_f16": grad_scaled_f16,
        "grad_recovered_f32": grad_recovered_f32,
        "w_after_1000_f16": w_after_1000_f16,
        "w_after_1000_f32": w_after_1000_f32,
        "expected_w": expected_w,
    }


# ---------------------------------------------------------------------------
# 2. IEEE 754 FP32 Summation: Naive vs. Pairwise vs. Kahan Compensated
# ---------------------------------------------------------------------------


def fp32_naive_sum(val_f32: float, n: int) -> float:
    """Sequential left-to-right FP32 sum of n copies of val_f32."""
    s = f32(0.0)
    for _ in range(n):
        s = f32(s + val_f32)
    return s


def fp32_pairwise_sum_constant(val_f32: float, n: int) -> float:
    """Exact binary-tree pairwise FP32 sum of n identical elements (depth ceil(log2 n))."""
    if n == 0:
        return f32(0.0)
    if n == 1:
        return val_f32
    mid = n // 2
    left = fp32_pairwise_sum_constant(val_f32, mid)
    right = fp32_pairwise_sum_constant(val_f32, n - mid)
    return f32(left + right)


def fp32_kahan_sum(val_f32: float, n: int) -> float:
    """Kahan (1965) compensated summation in strict IEEE 754 FP32."""
    s = f32(0.0)
    c = f32(0.0)
    for _ in range(n):
        y = f32(val_f32 - c)
        t = f32(s + y)
        c = f32(f32(t - s) - y)
        s = t
    return s


def verify_fp32_summation_and_kahan() -> dict[str, object]:
    """Compare naive, pairwise, and Kahan FP32 summation of 0.001 up to n = 1,000,000.

    Note: We report relative error against the exact mathematical sum of the stored
    FP32 addends (n * Decimal(f32(0.001))) to isolate summation rounding error from
    the one-time input representation error of 0.001 in binary32 (~4.75e-8).
    """
    getcontext().prec = 50
    x_f32 = f32(0.001)
    x_dec = Decimal.from_float(x_f32)
    repr_rel_err = abs(x_f32 - 0.001) / 0.001

    checkpoints = [100, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
    rows: list[dict[str, object]] = []
    # Run streaming naive and Kahan in one pass to save time while recording checkpoints
    s_naive = f32(0.0)
    s_kahan = f32(0.0)
    c_kahan = f32(0.0)
    cp_set = set(checkpoints)
    max_n = max(checkpoints)

    for k in range(1, max_n + 1):
        s_naive = f32(s_naive + x_f32)
        y = f32(x_f32 - c_kahan)
        t = f32(s_kahan + y)
        c_kahan = f32(f32(t - s_kahan) - y)
        s_kahan = t
        if k in cp_set:
            s_pair = fp32_pairwise_sum_constant(x_f32, k)
            exact_f32_sum = float(Decimal(k) * x_dec)
            exact_dec_sum = k * 0.001
            err_naive = abs(s_naive - exact_f32_sum) / exact_f32_sum
            err_pair = abs(s_pair - exact_f32_sum) / exact_f32_sum
            err_kahan = abs(s_kahan - exact_f32_sum) / exact_f32_sum
            rows.append(
                {
                    "n": k,
                    "exact_f32_sum": exact_f32_sum,
                    "exact_dec_sum": exact_dec_sum,
                    "naive": s_naive,
                    "pairwise": s_pair,
                    "kahan": s_kahan,
                    "rel_err_naive": err_naive,
                    "rel_err_pairwise": err_pair,
                    "rel_err_kahan": err_kahan,
                }
            )

    # Also test swamping: 2^24 + 1.0 == 2^24 in FP32
    swamp_base = f32(float(2**24))  # 16,777,216.0
    swamp_naive = swamp_base
    swamp_kahan = swamp_base
    swamp_c = f32(0.0)
    for _ in range(100_000):
        swamp_naive = f32(swamp_naive + f32(1.0))
        y = f32(f32(1.0) - swamp_c)
        t = f32(swamp_kahan + y)
        swamp_c = f32(f32(t - swamp_kahan) - y)
        swamp_kahan = t

    assert swamp_naive == swamp_base  # lost all 100,000 increments!
    assert swamp_kahan == f32(float(2**24 + 100_000))

    last = rows[-1]
    assert last["rel_err_naive"] > 1e-3  # > 0.1% error in naive FP32
    assert last["rel_err_kahan"] < 1e-7  # O(eps) error in Kahan

    return {
        "x_f32": x_f32,
        "repr_rel_err": repr_rel_err,
        "rows": rows,
        "swamp_base": swamp_base,
        "swamp_naive": swamp_naive,
        "swamp_kahan": swamp_kahan,
        "swamp_exact": float(2**24 + 100_000),
    }


# ---------------------------------------------------------------------------
# 3. Catastrophic Cancellation & Welford Single-Pass Variance
# ---------------------------------------------------------------------------


def textbook_variance_fp64(xs: list[float], ddof: int = 1) -> float:
    """Naive one-pass variance: (sum(x^2) - (sum(x))^2 / n) / (n - ddof)."""
    n = len(xs)
    s1 = 0.0
    s2 = 0.0
    for x in xs:
        s1 += x
        s2 += x * x
    return (s2 - (s1 * s1) / n) / (n - ddof)


def textbook_variance_fp32(xs: list[float], ddof: int = 1) -> float:
    """Naive one-pass variance simulated in strict IEEE 754 FP32."""
    n = f32(float(len(xs)))
    s1 = f32(0.0)
    s2 = f32(0.0)
    for x in xs:
        xf = f32(x)
        s1 = f32(s1 + xf)
        s2 = f32(s2 + f32(xf * xf))
    mean_sq_n = f32(f32(s1 * s1) / n)
    return f32(f32(s2 - mean_sq_n) / f32(float(len(xs) - ddof)))


def welford_variance_fp64(xs: list[float], ddof: int = 1) -> tuple[float, float]:
    """Welford (1962) single-pass numerically stable mean and variance."""
    mean = 0.0
    m2 = 0.0
    for k, x in enumerate(xs, start=1):
        delta = x - mean
        mean += delta / k
        delta2 = x - mean
        m2 += delta * delta2
    return mean, m2 / (len(xs) - ddof)


def verify_cancellation_and_welford() -> dict[str, object]:
    """Test textbook one-pass variance vs. Welford on large-offset datasets."""
    datasets = {
        "1e8+{1,2,3}": [1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0],
        "1e9+{1,2,3}": [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0],
        "1e9+{4,7,13,16}": [1e9 + 4.0, 1e9 + 7.0, 1e9 + 13.0, 1e9 + 16.0],
    }
    exact_vars = {
        "1e8+{1,2,3}": 1.0,
        "1e9+{1,2,3}": 1.0,
        "1e9+{4,7,13,16}": 30.0,
    }
    results: dict[str, dict[str, float]] = {}
    for label, xs in datasets.items():
        tb64 = textbook_variance_fp64(xs, ddof=1)
        tb32 = textbook_variance_fp32(xs, ddof=1)
        w_mean, w_var = welford_variance_fp64(xs, ddof=1)
        exact = exact_vars[label]
        assert abs(w_var - exact) < 1e-12
        results[label] = {
            "exact_sample_var": exact,
            "textbook_fp64": tb64,
            "textbook_fp32": tb32,
            "welford_mean": w_mean,
            "welford_fp64": w_var,
        }

    # Check a textbook FP64 dataset that actually produces a NEGATIVE variance!
    # Using x = [1e8 + 1, 1e8 + 2, 1e8 + 3] in FP64 vs FP32, and find exact negative case:
    neg_case = [1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0, 1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0]
    tb64_neg = textbook_variance_fp64(neg_case, ddof=1)
    _, w_neg = welford_variance_fp64(neg_case, ddof=1)
    # Also test 1e9 + [1, 2, 3] with 6 elements or 10 elements
    neg_probe: list[tuple[str, float, float]] = []
    for base in [1e8, 1e9]:
        for rep in [1, 2, 3, 5]:
            arr = [base + v for _ in range(rep) for v in (1.0, 2.0, 3.0)]
            tb = textbook_variance_fp64(arr, ddof=1)
            _, wf = welford_variance_fp64(arr, ddof=1)
            if tb <= 0.0:
                neg_probe.append((f"{base:.0e} x {rep}*(1,2,3)", tb, wf))

    return {
        "results": results,
        "neg_case_6elem": {"textbook_fp64": tb64_neg, "welford_fp64": w_neg},
        "negative_or_zero_fp64_cases": neg_probe,
    }


# ---------------------------------------------------------------------------
# 4. FlashAttention Blockwise Online Safe Softmax & HBM IO Analysis
# ---------------------------------------------------------------------------


def verify_flashattention_online_softmax() -> dict[str, object]:
    """Verify exact equivalence of 4-block Online Safe Softmax (4 x 16 = 64 tokens,
    head dim d = 8) against global Safe Softmax, and compute HBM memory/IO savings.
    """
    rng = random.Random(20261214)
    n_blocks = 4
    block_size = 16
    seq_len = n_blocks * block_size
    d_head = 8

    # Construct query q and keys K, values V with challenging large logit range (~45)
    q = [rng.gauss(0.0, 2.5) for _ in range(d_head)]
    K = [[rng.gauss(0.0, 2.5) for _ in range(d_head)] for _ in range(seq_len)]
    V = [[rng.gauss(0.0, 1.0) for _ in range(d_head)] for _ in range(seq_len)]
    # Inject a strong peak in block 2 (index 37) to stress max rescaling across blocks
    for j in range(d_head):
        K[37][j] = q[j] * 2.2

    inv_sqrt_d = 1.0 / math.sqrt(d_head)
    scores_all = [
        sum(q[j] * K[i][j] for j in range(d_head)) * inv_sqrt_d for i in range(seq_len)
    ]

    # --- Standard Global Safe Softmax ---
    m_global = max(scores_all)
    p_unnorm = [math.exp(s - m_global) for s in scores_all]
    l_global = sum(p_unnorm)
    p_global = [u / l_global for u in p_unnorm]
    o_global = [
        sum(p_global[i] * V[i][j] for i in range(seq_len)) for j in range(d_head)
    ]

    # --- FlashAttention Blockwise Online Safe Softmax (Dao et al. 2022) ---
    m_run = -math.inf
    l_run = 0.0
    o_run = [0.0] * d_head
    block_trace: list[dict[str, float]] = []

    for b in range(n_blocks):
        start = b * block_size
        end = start + block_size
        s_blk = [
            sum(q[j] * K[i][j] for j in range(d_head)) * inv_sqrt_d
            for i in range(start, end)
        ]
        m_blk = max(s_blk)
        p_blk = [math.exp(s - m_blk) for s in s_blk]
        l_blk = sum(p_blk)
        pv_blk = [
            sum(p_blk[r] * V[start + r][j] for r in range(block_size))
            for j in range(d_head)
        ]

        m_new = max(m_run, m_blk)
        alpha = 0.0 if m_run == -math.inf else math.exp(m_run - m_new)
        beta = math.exp(m_blk - m_new)
        l_new = alpha * l_run + beta * l_blk
        o_new = [
            (alpha * l_run * o_run[j] + beta * pv_blk[j]) / l_new
            for j in range(d_head)
        ]
        m_run, l_run, o_run = m_new, l_new, o_new
        block_trace.append(
            {
                "block": b + 1,
                "m_blk": m_blk,
                "m_run": m_run,
                "l_blk": l_blk,
                "l_run": l_run,
                "alpha": alpha,
                "beta": beta,
            }
        )

    # Also verify exact softmax probability vector recovery via 2nd pass using (m_run, l_run)
    p_online = [math.exp(s - m_run) / l_run for s in scores_all]
    max_prob_err = max(abs(a - b) for a, b in zip(p_online, p_global))
    max_out_err = max(abs(a - b) for a, b in zip(o_run, o_global))
    assert max_prob_err < 1e-15
    assert max_out_err < 1e-15
    assert abs(m_run - m_global) == 0.0

    # HBM Auxiliary Memory & IO Complexity comparison (FP16 = 2 bytes, d = 64, M = 98,304 elems = 192 KB)
    d_io = 64
    sram_elems = 98_304  # 192 KB / 2 bytes (A100 per-SM shared memory order)
    io_table: list[dict[str, float]] = []
    for n_seq in [1024, 4096, 16384, 65536]:
        # Standard auxiliary memory for P matrix (FP16): N^2 * 2 bytes
        std_aux_mb = (n_seq * n_seq * 2) / (1024**2)
        # FlashAttention stores only logsumexp vector L (FP32: 4 * N bytes)
        flash_aux_mb = (n_seq * 4) / (1024**2)
        # Standard HBM accesses (elements, single head): Q,K read + S write + S read + P write + P,V read + O write
        # = 4*N*d + 4*N^2 (Dao et al. 2022 Section 3.2: Theta(Nd + N^2))
        std_hbm_elems = 4 * n_seq * d_io + 4 * n_seq * n_seq
        # FlashAttention HBM accesses: block size Bc = ceil(M/(4d)) = 384 (Dao et al. 2022)
        bc = math.ceil(sram_elems / (4 * d_io))
        tc = math.ceil(n_seq / bc)
        # Outer loop over K,V (tc blocks), inner loop reads Q_i, O_i and writes O_i (3*N*d per outer step)
        flash1_hbm_elems = 2 * n_seq * d_io + tc * (3 * n_seq * d_io)
        io_table.append(
            {
                "N": n_seq,
                "bc": bc,
                "std_aux_MB": std_aux_mb,
                "flash_aux_MB": flash_aux_mb,
                "mem_reduction_x": std_aux_mb / flash_aux_mb,
                "std_hbm_MB": std_hbm_elems * 2 / (1024**2),
                "flash1_hbm_MB": flash1_hbm_elems * 2 / (1024**2),
                "io_reduction_fa1_x": std_hbm_elems / flash1_hbm_elems,
            }
        )

    return {
        "seq_len": seq_len,
        "n_blocks": n_blocks,
        "block_size": block_size,
        "d_head": d_head,
        "logit_min": min(scores_all),
        "logit_max": m_global,
        "max_prob_err": max_prob_err,
        "max_out_err": max_out_err,
        "block_trace": block_trace,
        "io_table": io_table,
    }


# ---------------------------------------------------------------------------
# 5. Quantization Math: Delta^2/12, SmoothQuant (100x Outliers), and GPTQ
# ---------------------------------------------------------------------------


def quantize_sym_int(mat: list[list[float]], bits: int = 8) -> tuple[list[list[float]], float]:
    """Per-tensor symmetric integer quantization to [-qmax, qmax]."""
    qmax = (1 << (bits - 1)) - 1
    amax = max(abs(v) for row in mat for v in row)
    if amax == 0.0:
        return [row[:] for row in mat], 0.0
    scale = amax / qmax
    out = [
        [max(-qmax, min(qmax, round(v / scale))) * scale for v in row]
        for row in mat
    ]
    return out, scale


def matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """Pure-Python dense matrix multiplication."""
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    BT = [[B[r][c] for r in range(k)] for c in range(n)]
    return [
        [sum(A[i][t] * BT[j][t] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def mse_matrix(A: list[list[float]], B: list[list[float]]) -> float:
    total = 0.0
    cnt = 0
    for r1, r2 in zip(A, B):
        for a, b in zip(r1, r2):
            diff = a - b
            total += diff * diff
            cnt += 1
    return total / cnt


def invert_matrix(M: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan matrix inversion for small square matrices (pure Python)."""
    n = len(M)
    aug = [M[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        assert abs(piv_val) > 1e-12, "Singular matrix"
        aug[col] = [v / piv_val for v in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                aug[r] = [aug[r][j] - factor * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def verify_quantization_smoothquant_and_gptq() -> dict[str, object]:
    """Verify:
    (A) Uniform quantization noise variance matches Delta^2 / 12.
    (B) SmoothQuant channel migration on a linear layer X @ W with 100x activation
        outliers across alpha in [0.0, 1.0].
    (C) GPTQ second-order Hessian inverse error compensation vs. RTN at INT3/INT4.
    """
    rng = random.Random(20261214)

    # --- (A) Uniform quantization error variance Delta^2 / 12 ---
    n_samples = 50_000
    r_bound = 1.0
    qmax_8 = 127
    delta_8 = (2.0 * r_bound) / (2 * qmax_8)  # 1/127
    samples = [rng.uniform(-r_bound, r_bound) for _ in range(n_samples)]
    q_errors = [x - round(x / delta_8) * delta_8 for x in samples]
    emp_var = sum(e * e for e in q_errors) / n_samples
    theo_var = (delta_8**2) / 12.0
    var_ratio = emp_var / theo_var
    assert 0.97 < var_ratio < 1.03

    # --- (B) SmoothQuant with 100x activation outliers (W8A8 per-tensor INT8) ---
    t_tokens = 32
    c_in = 256
    c_out = 32
    outlier_channels = {0, 1}
    outlier_factor = 100.0

    X: list[list[float]] = []
    for _ in range(t_tokens):
        row = []
        for j in range(c_in):
            val = rng.gauss(0.0, 1.0)
            if j in outlier_channels:
                val *= outlier_factor
            row.append(val)
        X.append(row)

    # Smooth weight matrix W (C_in x C_out)
    W = [[rng.gauss(0.0, 0.25) for _ in range(c_out)] for _ in range(c_in)]
    Y_exact = matmul(X, W)

    # Compute per-channel max magnitudes
    x_max = [max(abs(X[i][j]) for i in range(t_tokens)) for j in range(c_in)]
    w_max = [max(abs(W[j][k]) for k in range(c_out)) for j in range(c_in)]

    # Naive per-tensor W8A8 (no scaling)
    Xq_naive, x_scale_naive = quantize_sym_int(X, bits=8)
    Wq_naive, w_scale_naive = quantize_sym_int(W, bits=8)
    Y_naive = matmul(Xq_naive, Wq_naive)
    mse_naive = mse_matrix(Y_exact, Y_naive)

    # SmoothQuant scan over alpha in {0.0, 0.1, ..., 1.0}
    alpha_scan: list[dict[str, float]] = []
    for step in range(11):
        alpha = round(step * 0.1, 1)
        s = [(x_max[j] ** alpha) / (w_max[j] ** (1.0 - alpha)) for j in range(c_in)]
        X_hat = [[X[i][j] / s[j] for j in range(c_in)] for i in range(t_tokens)]
        W_hat = [[W[j][k] * s[j] for k in range(c_out)] for j in range(c_in)]
        # Verify exact mathematical equivalence before quantization
        if step == 5:
            Y_equiv = matmul(X_hat, W_hat)
            equiv_err = max(
                abs(Y_exact[i][k] - Y_equiv[i][k])
                for i in range(t_tokens)
                for k in range(c_out)
            )
            assert equiv_err < 1e-11
        Xq, x_sc = quantize_sym_int(X_hat, bits=8)
        Wq, w_sc = quantize_sym_int(W_hat, bits=8)
        Y_sq = matmul(Xq, Wq)
        mse_sq = mse_matrix(Y_exact, Y_sq)
        alpha_scan.append(
            {
                "alpha": alpha,
                "mse": mse_sq,
                "x_scale": x_sc,
                "w_scale": w_sc,
                "reduction_vs_naive": mse_naive / mse_sq,
            }
        )

    sq_05 = alpha_scan[5]  # alpha = 0.5
    assert sq_05["reduction_vs_naive"] > 20.0

    # --- (C) GPTQ Second-Order Hessian Compensation vs. RTN (INT3, C_in = 8) ---
    d_gptq = 8
    n_cal = 128
    # Generate strongly correlated calibration activations X_cal (n_cal x d_gptq)
    # so off-diagonal Hessian entries are substantial (where 2nd-order compensation shines)
    X_cal: list[list[float]] = []
    for _ in range(n_cal):
        z = rng.gauss(0.0, 1.0)
        row = [0.85 * z + 0.52 * rng.gauss(0.0, 1.0) for _ in range(d_gptq)]
        # Give feature 0 and 1 larger variance
        row[0] *= 2.5
        row[1] *= 2.0
        X_cal.append(row)

    w_true = [rng.gauss(0.0, 1.0) for _ in range(d_gptq)]
    # Hessian H = 2 * X^T X / n_cal + damp * I
    H = [
        [
            2.0 * sum(X_cal[r][i] * X_cal[r][j] for r in range(n_cal)) / n_cal
            + (1e-4 if i == j else 0.0)
            for j in range(d_gptq)
        ]
        for i in range(d_gptq)
    ]

    # INT3 symmetric quantization: qmax = 3
    qmax_3 = 3
    w_scale_3 = max(abs(v) for v in w_true) / qmax_3

    def q3(val: float) -> float:
        return max(-qmax_3, min(qmax_3, round(val / w_scale_3))) * w_scale_3

    # RTN
    w_rtn = [q3(v) for v in w_true]

    # GPTQ sequential quantization with exact inverse-Hessian update of remaining columns
    w_work = w_true[:]
    w_gptq = [0.0] * d_gptq
    for q_idx in range(d_gptq):
        wq = q3(w_work[q_idx])
        w_gptq[q_idx] = wq
        err = w_work[q_idx] - wq
        if q_idx + 1 < d_gptq:
            # Sub-Hessian of remaining indices [q_idx .. d_gptq-1]
            sub_H = [row[q_idx:] for row in H[q_idx:]]
            sub_H_inv = invert_matrix(sub_H)
            denom = sub_H_inv[0][0]
            for offset in range(1, d_gptq - q_idx):
                w_work[q_idx + offset] -= err * (sub_H_inv[offset][0] / denom)

    def layer_mse(w_hat: list[float]) -> float:
        total = 0.0
        for row in X_cal:
            y_ref = sum(row[j] * w_true[j] for j in range(d_gptq))
            y_est = sum(row[j] * w_hat[j] for j in range(d_gptq))
            total += (y_ref - y_est) ** 2
        return total / n_cal

    mse_rtn = layer_mse(w_rtn)
    mse_gptq = layer_mse(w_gptq)
    assert mse_gptq < mse_rtn

    return {
        "uniform_quant": {
            "delta_8": delta_8,
            "empirical_var": emp_var,
            "theoretical_var": theo_var,
            "ratio": var_ratio,
        },
        "smoothquant": {
            "t_tokens": t_tokens,
            "c_in": c_in,
            "c_out": c_out,
            "outlier_factor": outlier_factor,
            "mse_naive": mse_naive,
            "x_scale_naive": x_scale_naive,
            "w_scale_naive": w_scale_naive,
            "alpha_scan": alpha_scan,
            "alpha_05_mse": sq_05["mse"],
            "alpha_05_reduction": sq_05["reduction_vs_naive"],
        },
        "gptq_int3": {
            "d": d_gptq,
            "n_cal": n_cal,
            "mse_rtn": mse_rtn,
            "mse_gptq": mse_gptq,
            "reduction_x": mse_rtn / mse_gptq,
        },
    }


def main() -> None:
    print("=== 1. Floating-Point Formats & Safe Softmax ===")
    r1 = verify_float_formats_and_safe_softmax()
    for f in r1["formats"]:
        print(
            f"  {f['name']:8s} | bits={f['bits']:2d} (1+{f['exp_bits']}+{f['mant_bits']}) "
            f"| eps_mach={f['eps_mach']:.6e} | u={f['unit_roundoff']:.6e} "
            f"| min_norm={f['min_normal']:.4e} | min_sub={f['min_subnormal']:.4e} "
            f"| max_fin={f['max_finite']:.6e}"
        )
    print(f"  FP16 exp overflow threshold ln(65504) = {r1['fp16_exp_overflow_threshold']:.6f}")
    print(f"  exp(12) exact = {r1['exp_12_exact']:.2f} > 65504 -> FP16 naive exps = {r1['naive_exps_f16']}")
    print(f"  FP16 naive softmax = {r1['naive_softmax_f16']}")
    print(f"  FP16 safe  softmax = {[round(v, 6) for v in r1['safe_softmax_f16']]}")
    print(f"  FP64 exact softmax = {[round(v, 6) for v in r1['exact_softmax']]} (max err={r1['safe_f16_max_err']:.6e})")
    print(
        f"  Mixed Precision grad={r1['small_grad']:.4e}: unscaled FP16={r1['grad_unscaled_f16']}, "
        f"scaled(1024) FP16={r1['grad_scaled_f16']:.4e}, recovered FP32={r1['grad_recovered_f32']:.4e}"
    )
    print(
        f"  Master-weight swamping (1000 x 2^-12 from 1.0): expected={r1['expected_w']:.6f}, "
        f"FP16-only={r1['w_after_1000_f16']:.6f}, FP32-master={r1['w_after_1000_f32']:.6f}"
    )

    print("\n=== 2. IEEE 754 FP32 Summation (0.001) & Kahan Compensation ===")
    r2 = verify_fp32_summation_and_kahan()
    print(f"  f32(0.001) = {r2['x_f32']:.16f} (repr rel err = {r2['repr_rel_err']:.6e})")
    for row in r2["rows"]:
        print(
            f"  n={row['n']:9d} | exact_f32_sum={row['exact_f32_sum']:11.6f} "
            f"| naive={row['naive']:11.6f} (rel={row['rel_err_naive']:.3e}) "
            f"| pair={row['pairwise']:11.6f} (rel={row['rel_err_pairwise']:.3e}) "
            f"| kahan={row['kahan']:11.6f} (rel={row['rel_err_kahan']:.3e})"
        )
    print(
        f"  Swamping 2^24 + 100,000*1.0: exact={r2['swamp_exact']:.0f}, "
        f"naive={r2['swamp_naive']:.0f}, kahan={r2['swamp_kahan']:.0f}"
    )

    print("\n=== 3. Catastrophic Cancellation vs. Welford Variance ===")
    r3 = verify_cancellation_and_welford()
    for lbl, d in r3["results"].items():
        print(
            f"  {lbl:16s} | exact={d['exact_sample_var']:6.2f} "
            f"| textbook_FP64={d['textbook_fp64']:14.4f} "
            f"| textbook_FP32={d['textbook_fp32']:14.4f} "
            f"| welford_FP64={d['welford_fp64']:8.4f}"
        )
    print(f"  Negative/zero FP64 textbook cases: {r3['negative_or_zero_fp64_cases']}")

    print("\n=== 4. FlashAttention Online Safe Softmax (4 blocks x 16, d = 8) ===")
    r4 = verify_flashattention_online_softmax()
    print(
        f"  Logit range = [{r4['logit_min']:.3f}, {r4['logit_max']:.3f}] "
        f"| max_prob_err = {r4['max_prob_err']:.3e} | max_out_err = {r4['max_out_err']:.3e}"
    )
    for bt in r4["block_trace"]:
        print(
            f"  Block {bt['block']}: m_blk={bt['m_blk']:7.3f}, m_run={bt['m_run']:7.3f}, "
            f"l_blk={bt['l_blk']:7.4f}, l_run={bt['l_run']:7.4f}, "
            f"alpha={bt['alpha']:.3e}, beta={bt['beta']:.3e}"
        )
    print("  HBM Auxiliary Memory & IO (d=64, FP16, SRAM=192KB, Bc=384):")
    for row in r4["io_table"]:
        print(
            f"    N={row['N']:5d} | aux_mem: std={row['std_aux_MB']:8.2f} MB vs flash={row['flash_aux_MB']:.4f} MB "
            f"({row['mem_reduction_x']:,.0f}x) | HBM IO: std={row['std_hbm_MB']:8.2f} MB vs FA={row['flash1_hbm_MB']:7.2f} MB "
            f"({row['io_reduction_fa1_x']:.2f}x)"
        )

    print("\n=== 5. Quantization: Delta^2/12, SmoothQuant (100x Outliers), GPTQ ===")
    r5 = verify_quantization_smoothquant_and_gptq()
    uq = r5["uniform_quant"]
    print(
        f"  Uniform INT8 ([-1,1], Delta={uq['delta_8']:.6f}): "
        f"emp_var={uq['empirical_var']:.6e}, Delta^2/12={uq['theoretical_var']:.6e}, ratio={uq['ratio']:.4f}"
    )
    sq = r5["smoothquant"]
    print(
        f"  Naive W8A8 MSE = {sq['mse_naive']:.6f} "
        f"(x_scale={sq['x_scale_naive']:.4f}, w_scale={sq['w_scale_naive']:.6f})"
    )
    for row in sq["alpha_scan"]:
        print(
            f"    alpha={row['alpha']:.1f} | MSE={row['mse']:10.6f} "
            f"| vs_naive={row['reduction_vs_naive']:7.1f}x "
            f"| x_scale={row['x_scale']:.4f}, w_scale={row['w_scale']:.4f}"
        )
    gq = r5["gptq_int3"]
    print(
        f"  GPTQ INT3 (d={gq['d']}, n_cal={gq['n_cal']}): "
        f"RTN_MSE={gq['mse_rtn']:.6f}, GPTQ_MSE={gq['mse_gptq']:.6f} ({gq['reduction_x']:.2f}x better)"
    )


if __name__ == "__main__":
    main()
