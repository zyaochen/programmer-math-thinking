#!/usr/bin/env python3
"""MATH-22 Numerical & Probabilistic Verification Script (Python 3.9+ stdlib only).

Covers six self-contained verifications aligned with
book/22-combinatorics-hashing-and-probabilistic-ds.md:
1. Birthday paradox exact probability vs. exponential approximation, Monte Carlo
   collision verification, and engineering ID-space safety thresholds (RFC 9562, SHA-1).
2. Carter-Wegman universal hashing family pairwise collision bound vs. naive modulo.
3. Bloom filter optimal k*, classic vs. independent vs. Bose et al. (2008) exact
   false-positive rate (via Stirling numbers of the second kind), information-theoretic
   overhead, and Kirsch-Mitzenmacher double-hashing empirical verification.
4. Count-Min Sketch (Cormode & Muthukrishnan, 2005) on a Zipfian stream (s = 1.2),
   verifying one-sided error, (epsilon, delta) bound, and row-min collision suppression.
5. HyperLogLog (Flajolet et al., 2007) relative standard error 1.04 / sqrt(m) across
   m in {64, 256, 1024} (plus Redis m = 16384 memory/RSE check) and harmonic vs.
   arithmetic mean outlier resistance.
6. Consistent hashing ring (Karger et al., 1997; Dynamo, 2007): virtual node count
   V in {1, 10, 50, 100, 200} load-balance CV ~ sqrt((1 - 1/K)/V) and key migration
   ratio vs. modular hashing.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import random
import statistics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sha256_u64(data: bytes, seed: int = 0) -> int:
    """Return a deterministic 64-bit unsigned integer digest."""
    h = hashlib.sha256(seed.to_bytes(4, "big") + data).digest()
    return int.from_bytes(h[:8], "big")


def sha256_two_u64(data: bytes, seed: int = 0) -> tuple[int, int]:
    """Return two independent 64-bit unsigned digests from one SHA-256 call."""
    h = hashlib.sha256(seed.to_bytes(4, "big") + data).digest()
    return int.from_bytes(h[:8], "big"), int.from_bytes(h[8:16], "big")


# ---------------------------------------------------------------------------
# 1. Birthday Paradox & ID Space Collision Thresholds
# ---------------------------------------------------------------------------


def birthday_exact(n: int, m: int) -> float:
    """Exact probability that at least two of n uniform draws from m values collide.

    Formula: p(n, M) = 1 - prod_{i=0}^{n-1} (1 - i / M).
    """
    if n <= 1:
        return 0.0
    if n > m:
        return 1.0
    no_collision = 1.0
    for i in range(1, n):
        no_collision *= 1.0 - i / m
    return 1.0 - no_collision


def birthday_approx(n: int, m: float) -> float:
    """Exponential approximation: 1 - exp(-n * (n - 1) / (2 * M))."""
    if n <= 1:
        return 0.0
    return -math.expm1(-n * (n - 1) / (2.0 * m))


def birthday_threshold(p: float, m: float) -> float:
    """Approximate sample size n achieving collision probability p in space M.

    Derived from 1 - exp(-n^2 / (2M)) = p => n ≈ sqrt(2 * M * ln(1 / (1 - p))).
    """
    return math.sqrt(2.0 * m * (-math.log1p(-p)))


def verify_birthday_paradox() -> dict[str, object]:
    """Verify exact vs. approx birthday formula, Monte Carlo on M=2^16, and ID thresholds."""
    classic_365 = []
    for n in (10, 20, 23, 30, 50, 70):
        ex = birthday_exact(n, 365)
        ap = birthday_approx(n, 365)
        classic_365.append((n, ex, ap, abs(ex - ap)))

    # Monte Carlo on M = 65536 (16-bit space), 2000 trials per n
    rng = random.Random(20261222)
    m16 = 65536
    trials = 2000
    mc_rows = []
    for n in (64, 128, 256, 302, 512, 768):
        hits = 0
        for _ in range(trials):
            seen: set[int] = set()
            collided = False
            for _ in range(n):
                v = rng.randrange(m16)
                if v in seen:
                    collided = True
                    break
                seen.add(v)
            if collided:
                hits += 1
        emp = hits / trials
        ex = birthday_exact(n, m16)
        ap = birthday_approx(n, m16)
        mc_rows.append((n, n / math.sqrt(m16), ex, ap, emp))

    # Engineering ID spaces
    spaces = [
        ("7-hex Git 短哈希 (2^28)", 2**28),
        ("32 位哈希 / CRC32 (2^32)", 2**32),
        ("6 位 Base62 短链 (62^6)", 62**6),
        ("64 位哈希 / 随机 ID (2^64)", 2**64),
        ("UUIDv7 毫秒内随机域 (2^74)", 2**74),
        ("UUIDv4 随机空间 (2^122)", 2**122),
        ("SHA-1 完整摘要 (2^160)", 2**160),
    ]
    thresholds = []
    for name, m_val in spaces:
        thresholds.append(
            {
                "name": name,
                "M": m_val,
                "n_1e-9": birthday_threshold(1e-9, float(m_val)),
                "n_1e-6": birthday_threshold(1e-6, float(m_val)),
                "n_1e-3": birthday_threshold(1e-3, float(m_val)),
                "n_0.5": birthday_threshold(0.5, float(m_val)),
            }
        )

    assert birthday_exact(23, 365) > 0.5
    assert birthday_exact(22, 365) < 0.5
    return {
        "classic_365": classic_365,
        "mc_16bit": mc_rows,
        "thresholds": thresholds,
    }


# ---------------------------------------------------------------------------
# 2. Carter-Wegman Universal Hashing
# ---------------------------------------------------------------------------


def verify_universal_hashing() -> dict[str, object]:
    """Compare Carter-Wegman universal hash collision rate against naive modulo.

    Family: h_{a,b}(x) = ((a * x + b) mod p) mod m, with p prime, a in [1..p-1], b in [0..p-1].
    Universal bound: Pr_{a,b}[h_{a,b}(x) = h_{a,b}(y)] <= 1 / m for all x != y.
    """
    p = 1009  # prime > key universe
    m = 64
    # Exact check over ALL (p - 1) * p pairs for two adversarial keys x=0, y=64 (same mod 64!)
    x_adv, y_adv = 0, 64
    naive_collide = (x_adv % m) == (y_adv % m)

    # Exact enumeration over all a in [1..p-1], b in [0..p-1]
    # Note: (a*x+b) mod p and (a*y+b) mod p run uniformly over all distinct pairs (u, v) in Z_p^2
    # so we can verify directly by counting bucket sizes r_j = |{u in [0..p-1] : u mod m == j}|.
    q, rem = divmod(p, m)
    # Number of ordered distinct pairs (u, v) in the same residue class mod m:
    same_bucket_ordered = rem * (q + 1) * q + (m - rem) * q * (q - 1)
    total_ordered = p * (p - 1)
    exact_pr = same_bucket_ordered / total_ordered

    # Brute-force check on smaller prime p_small = 101, m_small = 16 to assert formula identity
    p_s, m_s = 101, 16
    collisions_bf = 0
    for a in range(1, p_s):
        for b in range(p_s):
            if ((a * 0 + b) % p_s) % m_s == ((a * 16 + b) % p_s) % m_s:
                collisions_bf += 1
    bf_pr = collisions_bf / ((p_s - 1) * p_s)
    qs, rems = divmod(p_s, m_s)
    formula_pr_s = (rems * (qs + 1) * qs + (m_s - rems) * qs * (qs - 1)) / (p_s * (p_s - 1))
    assert abs(bf_pr - formula_pr_s) < 1e-12
    assert exact_pr <= 1.0 / m

    # Adversarial structured workload: 64 keys x_i = 64 * i mod 10007
    p_big = 10007
    keys = [64 * i for i in range(64)]
    naive_buckets = [0] * m
    for k in keys:
        naive_buckets[k % m] += 1

    rng = random.Random(20261222)
    max_loads = []
    for _ in range(500):
        a = rng.randrange(1, p_big)
        b = rng.randrange(0, p_big)
        buckets = [0] * m
        for k in keys:
            buckets[((a * k + b) % p_big) % m] += 1
        max_loads.append(max(buckets))

    return {
        "p": p,
        "m": m,
        "naive_adversarial_collide": naive_collide,
        "universal_exact_pr": exact_pr,
        "upper_bound_1_over_m": 1.0 / m,
        "naive_max_bucket_load": max(naive_buckets),
        "universal_mean_max_load": statistics.mean(max_loads),
        "universal_max_of_max_load": max(max_loads),
    }


# ---------------------------------------------------------------------------
# 3. Bloom Filter: Optimal k*, Exact vs. Classic FPR, Information Lower Bound
# ---------------------------------------------------------------------------


def stirling2_table(n_max: int, k_max: int) -> list[list[int]]:
    """Compute Stirling numbers of the second kind S(n, k) for 0 <= n <= n_max, 0 <= k <= k_max."""
    dp = [[0] * (k_max + 1) for _ in range(n_max + 1)]
    dp[0][0] = 1
    for n in range(1, n_max + 1):
        for k in range(1, min(n, k_max) + 1):
            dp[n][k] = k * dp[n - 1][k] + dp[n - 1][k - 1]
    return dp


def bloom_fpr_classic(m: int, n: int, k: int) -> float:
    """Classic asymptotic Bloom filter false-positive approximation: (1 - exp(-k*n/m))^k."""
    return (1.0 - math.exp(-k * n / m)) ** k


def bloom_fpr_indep(m: int, n: int, k: int) -> float:
    """Finite-m independent-bit approximation: (1 - (1 - 1/m)^(k*n))^k."""
    return (1.0 - (1.0 - 1.0 / m) ** (k * n)) ** k


def bloom_fpr_exact_bose(m: int, n: int, k: int) -> float:
    """Exact Bloom filter false-positive rate (Bose et al., 2008).

    Formula:
      p_exact = (1 / m^(k*(n+1))) * sum_{j=1}^{min(m, k*n)} j^k * j! * C(m, j) * S(k*n, j)
    where S(k*n, j) is the Stirling number of the second kind.
    """
    kn = k * n
    max_j = min(m, kn)
    s2 = stirling2_table(kn, max_j)
    total = 0
    for j in range(1, max_j + 1):
        ways_j = math.comb(m, j) * math.factorial(j) * s2[kn][j]
        total += (j**k) * ways_j
    denom = m ** (k * (n + 1))
    return total / denom


def verify_bloom_filter() -> dict[str, object]:
    """Verify Bloom filter k* valley, Bose exact > indep inequality, and Kirsch-Mitzenmacher sim."""
    # Part A: Exact vs Classic vs Indep on small filter (Bose et al., 2008 demonstration)
    small_cases = []
    for m_s, n_s, k_s in [(16, 2, 3), (32, 4, 3), (40, 4, 7), (64, 8, 5)]:
        ex = bloom_fpr_exact_bose(m_s, n_s, k_s)
        ind = bloom_fpr_indep(m_s, n_s, k_s)
        cls = bloom_fpr_classic(m_s, n_s, k_s)
        assert ex > ind, "Bose et al. (2008) proves exact FPR strictly exceeds indep approx!"
        small_cases.append((m_s, n_s, k_s, ind, cls, ex, ex - ind))

    # Part B: Sweep k at m/n = 10 (n = 2000, m = 20000), empirical test on 50,000 non-members
    n_sim = 2000
    m_sim = 20000
    n_queries = 50000
    # Precompute double-hash pairs for members and non-members (Kirsch & Mitzenmacher, 2005/2008)
    member_hashes = [sha256_two_u64(f"mem-{i}".encode(), seed=11) for i in range(n_sim)]
    query_hashes = [sha256_two_u64(f"qry-{i}".encode(), seed=22) for i in range(n_queries)]

    sweep_m10 = []
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16):
        bits = bytearray(m_sim)
        for h1, h2 in member_hashes:
            for j in range(k):
                bits[(h1 + j * h2) % m_sim] = 1
        fp = 0
        for h1, h2 in query_hashes:
            present = True
            for j in range(k):
                if not bits[(h1 + j * h2) % m_sim]:
                    present = False
                    break
            if present:
                fp += 1
        emp_fpr = fp / n_queries
        cls_fpr = bloom_fpr_classic(m_sim, n_sim, k)
        ind_fpr = bloom_fpr_indep(m_sim, n_sim, k)
        fill_ratio = sum(bits) / m_sim
        sweep_m10.append((k, cls_fpr, ind_fpr, emp_fpr, fill_ratio))

    # Also compute theoretical curve for m/n = 6 and m/n = 14 (for plotting multiple curves)
    curve_m6 = [(k, bloom_fpr_classic(60000, 10000, k)) for k in range(1, 17)]
    curve_m14 = [(k, bloom_fpr_classic(140000, 10000, k)) for k in range(1, 17)]

    # Part C: Information-theoretic lower bound vs Bloom bits/key
    info_table = []
    ln2 = math.log(2.0)
    overhead = 1.0 / ln2  # ~1.442695
    for target_p in (0.1, 0.01, 0.001, 1e-4, 1e-6):
        lb_bits = math.log2(1.0 / target_p)
        bloom_bits = -math.log(target_p) / (ln2 * ln2)
        k_opt = bloom_bits * ln2
        info_table.append((target_p, lb_bits, bloom_bits, k_opt, bloom_bits / lb_bits))

    return {
        "small_bose_cases": small_cases,
        "sweep_m10": sweep_m10,
        "curve_m6": curve_m6,
        "curve_m14": curve_m14,
        "info_table": info_table,
        "overhead_factor": overhead,
    }


# ---------------------------------------------------------------------------
# 4. Count-Min Sketch on Zipfian Stream
# ---------------------------------------------------------------------------


def verify_count_min_sketch() -> dict[str, object]:
    """Verify Count-Min Sketch (epsilon, delta) guarantee on a Zipf(s=1.2) stream."""
    # Parameters: epsilon = 0.002, delta = 0.01 => w = ceil(e/eps) = 1360, d = ceil(ln(1/delta)) = 5
    eps = 0.002
    delta = 0.01
    w = math.ceil(math.e / eps)
    d = math.ceil(math.log(1.0 / delta))
    assert w == 1360 and d == 5

    # Generate Zipfian stream: U = 5000 keys, N = 100,000 events, exponent s = 1.2
    u_keys = 5000
    n_events = 100000
    s_exp = 1.2
    weights = [1.0 / ((i + 1) ** s_exp) for i in range(u_keys)]
    total_w = sum(weights)
    cdf = []
    acc = 0.0
    for wt in weights:
        acc += wt / total_w
        cdf.append(acc)
    cdf[-1] = 1.0

    rng = random.Random(20261222)
    true_counts = [0] * u_keys
    for _ in range(n_events):
        r = rng.random()
        idx = bisect.bisect_left(cdf, r)
        true_counts[idx] += 1

    # Build Count-Min Sketch with d independent SHA-256 hash rows
    table = [[0] * w for _ in range(d)]
    # Precompute hash indices per key for speed
    key_cols = [
        [sha256_u64(f"cms-key-{i}".encode(), seed=100 + r) % w for r in range(d)]
        for i in range(u_keys)
    ]
    for i, cnt in enumerate(true_counts):
        if cnt:
            cols = key_cols[i]
            for r in range(d):
                table[r][cols[r]] += cnt

    # Evaluate estimates: single row (d=1), mean across rows, min across rows (CMS)
    err_bound = eps * n_events  # 200.0
    under_count = 0
    exceed_cms = 0
    exceed_row0 = 0
    cms_errors = []
    row0_errors = []
    mean_errors = []

    top10_rows = []
    for i in range(u_keys):
        f_true = true_counts[i]
        vals = [table[r][key_cols[i][r]] for r in range(d)]
        f_min = min(vals)
        f_row0 = vals[0]
        f_mean = sum(vals) / d
        if f_min < f_true:
            under_count += 1
        e_min = f_min - f_true
        e_row0 = f_row0 - f_true
        e_mean = f_mean - f_true
        cms_errors.append(e_min)
        row0_errors.append(e_row0)
        mean_errors.append(e_mean)
        if e_min > err_bound:
            exceed_cms += 1
        if e_row0 > err_bound:
            exceed_row0 += 1
        if i < 10:
            top10_rows.append((i + 1, f_true, f_min, e_min, f_row0, e_row0))

    assert under_count == 0

    # Also build a compact toy CMS (d=4, w=10) for fig-04 heatmap illustration
    toy_keys = [
        ("hot_A", 420),
        ("hot_B", 260),
        ("mid_C", 85),
        ("mid_D", 55),
        ("cold_x", 12),
        ("cold_y", 8),
        ("cold_z", 5),
        ("tail_1", 15),
        ("tail_2", 18),
        ("tail_3", 22),
    ]
    toy_d, toy_w = 4, 10
    toy_mat = [[0] * toy_w for _ in range(toy_d)]
    toy_pos: dict[str, list[int]] = {}
    for name, cnt in toy_keys:
        cols = [sha256_u64(name.encode(), seed=300 + r) % toy_w for r in range(toy_d)]
        toy_pos[name] = cols
        for r in range(toy_d):
            toy_mat[r][cols[r]] += cnt
    cold_x_vals = [toy_mat[r][toy_pos["cold_x"][r]] for r in range(toy_d)]

    return {
        "eps": eps,
        "delta": delta,
        "w": w,
        "d": d,
        "N": n_events,
        "U": u_keys,
        "err_bound": err_bound,
        "under_count": under_count,
        "exceed_cms_rate": exceed_cms / u_keys,
        "exceed_row0_rate": exceed_row0 / u_keys,
        "cms_mean_err": statistics.mean(cms_errors),
        "cms_max_err": max(cms_errors),
        "cms_p99_err": sorted(cms_errors)[int(0.99 * u_keys)],
        "row0_mean_err": statistics.mean(row0_errors),
        "row0_max_err": max(row0_errors),
        "mean_agg_mean_err": statistics.mean(mean_errors),
        "top10": top10_rows,
        "toy_d": toy_d,
        "toy_w": toy_w,
        "toy_mat": toy_mat,
        "toy_cold_x_cols": toy_pos["cold_x"],
        "toy_cold_x_vals": cold_x_vals,
        "toy_hot_A_cols": toy_pos["hot_A"],
        "toy_hot_B_cols": toy_pos["hot_B"],
    }


# ---------------------------------------------------------------------------
# 5. HyperLogLog Cardinality Estimation & Harmonic Mean Outlier Suppression
# ---------------------------------------------------------------------------


def hll_alpha(m: int) -> float:
    """Flajolet et al. (2007) bias correction constant alpha_m."""
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


def hll_estimate_from_stream(n: int, p: int, seed: int) -> tuple[float, list[int]]:
    """Run HyperLogLog (64-bit hash, m = 2^p buckets) on n distinct items."""
    m = 1 << p
    regs = [0] * m
    rem_bits = 64 - p
    mask_rem = (1 << rem_bits) - 1
    for i in range(n):
        hv = sha256_u64(f"hll-{i}".encode(), seed=seed)
        bucket = hv >> rem_bits
        w_val = hv & mask_rem
        # Position of leftmost 1-bit in the remaining rem_bits bits (1-indexed)
        if w_val == 0:
            rho = rem_bits + 1
        else:
            rho = rem_bits - w_val.bit_length() + 1
        if rho > regs[bucket]:
            regs[bucket] = rho

    alpha = hll_alpha(m)
    inv_sum = sum(2.0 ** (-r) for r in regs)
    raw_est = alpha * (m * m) / inv_sum

    # Small-range Linear Counting correction (Flajolet et al., 2007)
    zeros = regs.count(0)
    if raw_est <= 2.5 * m and zeros > 0:
        est = m * math.log(m / zeros)
    else:
        est = raw_est
    return est, regs


def verify_hyperloglog() -> dict[str, object]:
    """Verify HLL relative standard error ~ 1.04 / sqrt(m) and harmonic vs arithmetic mean."""
    # Evaluate across m in {64, 256, 1024} over 25 independent hash seeds on n = 100,000 items
    n_stream = 100000
    n_trials = 25
    hll_rows = []
    for p in (6, 8, 10):
        m = 1 << p
        rel_errs = []
        for t in range(n_trials):
            est, _ = hll_estimate_from_stream(n_stream, p, seed=500 + t * 17)
            rel_errs.append((est - n_stream) / n_stream)
        emp_rmse = math.sqrt(sum(e * e for e in rel_errs) / len(rel_errs))
        emp_bias = statistics.mean(rel_errs)
        theo_rse = 1.04 / math.sqrt(m)
        mem_bytes_6bit = (m * 6) // 8
        hll_rows.append(
            {
                "p": p,
                "m": m,
                "theo_rse": theo_rse,
                "emp_rmse": emp_rmse,
                "emp_bias": emp_bias,
                "min_rel_err": min(rel_errs),
                "max_rel_err": max(rel_errs),
                "mem_bytes_6bit": mem_bytes_6bit,
            }
        )

    # Single large stream test: n = 1,000,000 on m = 1024 (p = 10)
    est_1m, regs_1m = hll_estimate_from_stream(1_000_000, 10, seed=2026)
    rel_err_1m = (est_1m - 1_000_000) / 1_000_000

    # Redis HLL theoretical check: m = 16384 (p = 14), 6-bit registers
    redis_m = 16384
    redis_bytes = (redis_m * 6) // 8  # 12288 bytes = 12 KiB
    redis_rse = 1.04 / math.sqrt(redis_m)  # 0.008125 = 0.8125%

    # Outlier resistance experiment on m = 256 registers from n = 100,000
    est_base, regs_base = hll_estimate_from_stream(n_stream, 8, seed=777)
    alpha_256 = hll_alpha(256)
    # Compute 3 estimators: Harmonic (HLL), Geometric (LogLog), Arithmetic
    def three_means(regs: list[int]) -> tuple[float, float, float]:
        m_loc = len(regs)
        harm = alpha_256 * (m_loc * m_loc) / sum(2.0 ** (-r) for r in regs)
        geom = 0.39701 * m_loc * (2.0 ** (sum(regs) / m_loc))
        arith = m_loc * (sum(2.0**r for r in regs) / m_loc)
        return harm, geom, arith

    clean_h, clean_g, clean_a = three_means(regs_base)
    regs_outlier = list(regs_base)
    regs_outlier[0] = 28  # inject a single 1-in-2^28 freak leading-zero bucket
    out_h, out_g, out_a = three_means(regs_outlier)

    return {
        "n_stream": n_stream,
        "n_trials": n_trials,
        "hll_rows": hll_rows,
        "est_1m_m1024": est_1m,
        "rel_err_1m_m1024": rel_err_1m,
        "redis_m": redis_m,
        "redis_bytes": redis_bytes,
        "redis_rse": redis_rse,
        "outlier_clean": {"harmonic": clean_h, "geometric": clean_g, "arithmetic": clean_a},
        "outlier_injected": {"harmonic": out_h, "geometric": out_g, "arithmetic": out_a},
        "outlier_ratio": {
            "harmonic": out_h / clean_h,
            "geometric": out_g / clean_g,
            "arithmetic": out_a / clean_a,
        },
    }


# ---------------------------------------------------------------------------
# 6. Consistent Hashing Ring & Virtual Nodes
# ---------------------------------------------------------------------------


def ring_shares(k_nodes: int, vnodes: int, seed: int) -> list[float]:
    """Compute exact fractional arc-length share owned by each of k_nodes physical nodes."""
    ring_max = 1 << 64
    points: list[tuple[int, int]] = []
    for node_id in range(k_nodes):
        for v in range(vnodes):
            pos = sha256_u64(f"node-{node_id}-vn-{v}".encode(), seed=seed)
            points.append((pos, node_id))
    points.sort(key=lambda x: x[0])

    shares = [0] * k_nodes
    total_pts = len(points)
    for i in range(total_pts):
        pos_cur, owner = points[i]
        pos_prev = points[i - 1][0]
        arc = (pos_cur - pos_prev) % ring_max
        shares[owner] += arc
    return [s / ring_max for s in shares]


def verify_consistent_hashing() -> dict[str, object]:
    """Verify Dirichlet arc-sum CV = sqrt((1 - 1/K) / (V * (1 + 1/(K*V)))) and key migration."""
    k_nodes = 16
    n_seeds = 100
    vnode_rows = []
    for v in (1, 10, 50, 100, 200):
        cv_sq_list = []
        max_ratios = []
        min_ratios = []
        for s in range(n_seeds):
            sh = ring_shares(k_nodes, v, seed=900 + s * 31)
            mean_s = 1.0 / k_nodes
            var_s = sum((x - mean_s) ** 2 for x in sh) / k_nodes
            cv_sq_list.append(var_s / (mean_s * mean_s))
            max_ratios.append(max(sh) / mean_s)
            min_ratios.append(min(sh) / mean_s)
        theo_cv = math.sqrt((1.0 - 1.0 / k_nodes) / (v * (1.0 + 1.0 / (k_nodes * v))))
        emp_rms_cv = math.sqrt(statistics.mean(cv_sq_list))
        vnode_rows.append(
            {
                "V": v,
                "theo_cv": theo_cv,
                "emp_cv": emp_rms_cv,
                "avg_max_over_mean": statistics.mean(max_ratios),
                "avg_min_over_mean": statistics.mean(min_ratios),
            }
        )

    # Key migration ratio when scaling K = 16 -> 17 on 50,000 keys (V = 100)
    n_keys = 50000
    v_mig = 100

    def build_ring(k_cnt: int) -> tuple[list[int], list[int]]:
        pts = []
        for nid in range(k_cnt):
            for vn in range(v_mig):
                pts.append((sha256_u64(f"mig-node-{nid}-vn-{vn}".encode(), seed=42), nid))
        pts.sort(key=lambda x: x[0])
        return [p[0] for p in pts], [p[1] for p in pts]

    pos16, own16 = build_ring(16)
    pos17, own17 = build_ring(17)
    ch_moved = 0
    mod_moved = 0
    for i in range(n_keys):
        kh = sha256_u64(f"key-{i}".encode(), seed=1234)
        idx16 = bisect.bisect_left(pos16, kh)
        o16 = own16[0] if idx16 == len(pos16) else own16[idx16]
        idx17 = bisect.bisect_left(pos17, kh)
        o17 = own17[0] if idx17 == len(pos17) else own17[idx17]
        if o16 != o17:
            ch_moved += 1
        if (kh % 16) != (kh % 17):
            mod_moved += 1

    return {
        "K": k_nodes,
        "n_seeds": n_seeds,
        "vnode_rows": vnode_rows,
        "n_keys": n_keys,
        "ch_migration_rate": ch_moved / n_keys,
        "mod_migration_rate": mod_moved / n_keys,
        "theo_ch_migration": 1.0 / 17.0,
        "theo_mod_migration": 16.0 / 17.0,
    }


def main() -> None:
    print("=== 1. BIRTHDAY PARADOX & ID THRESHOLDS ===")
    b = verify_birthday_paradox()
    print("Classic M=365:")
    for n, ex, ap, diff in b["classic_365"]:
        print(f"  n={n:2d}: exact={ex:.6f}, approx={ap:.6f}, |diff|={diff:.6f}")
    print("Monte Carlo M=65536 (2000 trials):")
    for n, ratio, ex, ap, emp in b["mc_16bit"]:
        print(
            f"  n={n:3d} (n/sqrt(M)={ratio:.3f}): exact={ex:.4f}, approx={ap:.4f}, emp={emp:.4f}"
        )
    print("Engineering ID Space Thresholds:")
    for row in b["thresholds"]:
        print(
            f"  {row['name']}: p=1e-9 -> {row['n_1e-9']:.3e}, "
            f"p=1e-6 -> {row['n_1e-6']:.3e}, "
            f"p=1e-3 -> {row['n_1e-3']:.3e}, "
            f"p=0.5 -> {row['n_0.5']:.3e}"
        )

    print("\n=== 2. UNIVERSAL HASHING ===")
    u = verify_universal_hashing()
    for k, v in u.items():
        print(f"  {k}: {v}")

    print("\n=== 3. BLOOM FILTER ===")
    bf = verify_bloom_filter()
    print("Bose et al. (2008) exact vs indep vs classic (small filters):")
    for m_s, n_s, k_s, ind, cls, ex, diff in bf["small_bose_cases"]:
        print(
            f"  (m={m_s}, n={n_s}, k={k_s}): indep={ind:.6f}, classic={cls:.6f}, "
            f"exact={ex:.6f}, exact-indep={diff:+.6f}"
        )
    print("Sweep k at m/n = 10 (m=20000, n=2000, 50000 queries):")
    for k, cls, ind, emp, fill in bf["sweep_m10"]:
        print(
            f"  k={k:2d}: classic={cls:.5f}, indep={ind:.5f}, emp={emp:.5f}, fill={fill:.4f}"
        )
    print("Info-theoretic lower bound vs Bloom (overhead =", f"{bf['overhead_factor']:.4f}):")
    for p, lb, bb, ko, ratio in bf["info_table"]:
        print(
            f"  p={p:.0e}: log2(1/p)={lb:.3f} b/key, Bloom={bb:.3f} b/key, "
            f"k*={ko:.2f}, ratio={ratio:.4f}"
        )

    print("\n=== 4. COUNT-MIN SKETCH (Zipf s=1.2) ===")
    cms = verify_count_min_sketch()
    print(
        f"  eps={cms['eps']}, delta={cms['delta']} => w={cms['w']}, d={cms['d']}, "
        f"eps*N={cms['err_bound']:.1f}"
    )
    print(
        f"  under_count={cms['under_count']}, exceed_cms={cms['exceed_cms_rate']:.4%}, "
        f"exceed_row0={cms['exceed_row0_rate']:.4%}"
    )
    print(
        f"  CMS mean_err={cms['cms_mean_err']:.2f}, p99_err={cms['cms_p99_err']:.1f}, "
        f"max_err={cms['cms_max_err']:.1f}"
    )
    print(
        f"  Row0 mean_err={cms['row0_mean_err']:.2f}, max_err={cms['row0_max_err']:.1f}; "
        f"Mean-agg mean_err={cms['mean_agg_mean_err']:.2f}"
    )
    print("  Top-5 heavy hitters (rank, true, cms_est, cms_err, row0_est, row0_err):")
    for row in cms["top10"][:5]:
        print(f"    {row}")
    print(
        f"  Toy CMS (d={cms['toy_d']}, w={cms['toy_w']}) cold_x(true=12): "
        f"cols={cms['toy_cold_x_cols']}, vals={cms['toy_cold_x_vals']}, "
        f"min={min(cms['toy_cold_x_vals'])}"
    )
    print(f"  Toy hot_A cols={cms['toy_hot_A_cols']}, hot_B cols={cms['toy_hot_B_cols']}")
    for r_idx, row in enumerate(cms["toy_mat"]):
        print(f"    row {r_idx}: {row}")

    print("\n=== 5. HYPERLOGLOG ===")
    hll = verify_hyperloglog()
    print(f"  Stream n={hll['n_stream']}, trials={hll['n_trials']}:")
    for row in hll["hll_rows"]:
        print(
            f"    p={row['p']:2d}, m={row['m']:4d}: theo_RSE={row['theo_rse']:.4%}, "
            f"emp_RMSE={row['emp_rmse']:.4%}, bias={row['emp_bias']:+.4%}, "
            f"range=[{row['min_rel_err']:+.2%}, {row['max_rel_err']:+.2%}], "
            f"mem(6b)={row['mem_bytes_6bit']} B"
        )
    print(
        f"  1M stream (m=1024): est={hll['est_1m_m1024']:.0f}, "
        f"rel_err={hll['rel_err_1m_m1024']:+.4%}"
    )
    print(
        f"  Redis HLL (m={hll['redis_m']}): mem={hll['redis_bytes']} B (12 KiB), "
        f"theo_RSE={hll['redis_rse']:.4%}"
    )
    print("  Outlier test (inject rho=28 into 1 of 256 buckets, true n=100,000):")
    print(f"    clean   : {hll['outlier_clean']}")
    print(f"    injected: {hll['outlier_injected']}")
    print(f"    ratio   : {hll['outlier_ratio']}")

    print("\n=== 6. CONSISTENT HASHING & VIRTUAL NODES ===")
    ch = verify_consistent_hashing()
    print(f"  K={ch['K']} nodes, {ch['n_seeds']} random rings:")
    for row in ch["vnode_rows"]:
        print(
            f"    V={row['V']:3d}: theo_CV={row['theo_cv']:.4f}, emp_CV={row['emp_cv']:.4f}, "
            f"max/mean={row['avg_max_over_mean']:.3f}, min/mean={row['avg_min_over_mean']:.3f}"
        )
    print(
        f"  Scaling 16->17 ({ch['n_keys']} keys): CH moved={ch['ch_migration_rate']:.4%} "
        f"(theo {ch['theo_ch_migration']:.4%}), Mod moved={ch['mod_migration_rate']:.4%} "
        f"(theo {ch['theo_mod_migration']:.4%})"
    )


if __name__ == "__main__":
    main()
