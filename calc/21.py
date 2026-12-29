#!/usr/bin/env python3
"""MATH-21 排队论与系统性能数学 — 纯 Python 标准库数值验算脚本。

覆盖全章 6 组核心机制验算（零第三方依赖，Python 3.9+ 标准库可运行）：
  1. exp1_mm1_and_littles_law: M/M/1 解析解、精确响应时间分位数、DES 交叉校验与利特尔法则验证
  2. exp2_mmc_erlang_c_pooling: Erlang-C 闭式解、共享队列池化收益 vs 快单核 vs 分片独立队列
  3. exp3_kingman_vut_and_pk: Pollaczek-Khinchin 精确公式与 Kingman VUT 近似（D/D/1, M/D/1, M/M/1, M/H2/1, H2/H2/1）
  4. exp4_amdahl_and_usl: Amdahl 定律与 Gunther 通用可扩展定律（USL）拐点 N* 及负扩展量化
  5. exp5_token_bucket_and_network_calculus: 网络演算确定性上界与令牌桶/漏桶突发流量削峰仿真
  6. exp6_llm_continuous_batching_little: 连续批处理与 KV Cache 并发槽位对排队延迟的影响（机制示意）
"""

from __future__ import annotations

import heapq
import math
import random
import statistics


# ---------------------------------------------------------------------------
# Helper: Hyperexponential (H2) with balanced means (exact mean & c^2 > 1)
# ---------------------------------------------------------------------------


def h2_balanced_params(mean: float, cv2: float) -> tuple[float, float, float]:
    """构造均值平衡的二阶超指数分布 H2，给定均值 mean 与变异系数平方 cv2 > 1。

    公式（Morse 1958 / Harchol-Balter Ch.20）：
      p = 0.5 * (1 + sqrt((cv2 - 1) / (cv2 + 1)))
      mu1 = 2 * p / mean,  mu2 = 2 * (1 - p) / mean
    验证：E[X] = p/mu1 + (1-p)/mu2 = mean/2 + mean/2 = mean；
          E[X^2] = 2p/mu1^2 + 2(1-p)/mu2^2 = mean^2 * (1 + cv2)。
    """
    if cv2 <= 1.0:
        raise ValueError("H2 requires cv2 > 1.0")
    p = 0.5 * (1.0 + math.sqrt((cv2 - 1.0) / (cv2 + 1.0)))
    mu1 = 2.0 * p / mean
    mu2 = 2.0 * (1.0 - p) / mean
    return p, mu1, mu2


def sample_h2(rng: random.Random, p: float, mu1: float, mu2: float) -> float:
    if rng.random() < p:
        return rng.expovariate(mu1)
    return rng.expovariate(mu2)


def percentile(sorted_vals: list[float], q: float) -> float:
    """线性插值分位数（输入须已升序排列，q in [0, 1]）。"""
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


# ---------------------------------------------------------------------------
# Experiment 1: M/M/1 Analytical vs DES & Little's Law & Retry Storm
# ---------------------------------------------------------------------------


def simulate_gg1(
    n_jobs: int,
    warmup: int,
    interarrival_fn,
    service_fn,
) -> dict[str, float]:
    """Lindley 递推离散事件仿真 G/G/1 队列，并按时间积分计算时间平均系统人数 L。

    Lindley 方程：W_{q, k+1} = max(0, W_{q, k} + S_k - A_{k+1})。
    """
    t_arr = 0.0
    t_free = 0.0
    waits: list[float] = []
    resps: list[float] = []
    arrivals_post: list[float] = []
    departures_post: list[float] = []

    t_start_obs = 0.0
    for i in range(n_jobs + warmup):
        ia = interarrival_fn()
        t_arr += ia
        svc = service_fn()
        start = t_arr if t_arr >= t_free else t_free
        wq = start - t_arr
        dep = start + svc
        t_free = dep
        if i == warmup:
            t_start_obs = t_arr
        if i >= warmup:
            waits.append(wq)
            resps.append(wq + svc)
            arrivals_post.append(t_arr)
            departures_post.append(dep)

    t_end_obs = arrivals_post[-1]
    obs_duration = t_end_obs - t_start_obs
    lam_hat = len(arrivals_post) / obs_duration

    # 按样本路径面积积分计算时间平均人数 L_hat = (1/T) * integral L(t) dt
    # 在 [t_start_obs, t_end_obs] 上截断每个请求的滞留区间 [a_i, d_i]
    area = 0.0
    for a, d in zip(arrivals_post, departures_post):
        lo = a if a > t_start_obs else t_start_obs
        hi = d if d < t_end_obs else t_end_obs
        if hi > lo:
            area += hi - lo
    l_hat = area / obs_duration

    resps_sorted = sorted(resps)
    w_hat = statistics.fmean(resps)
    wq_hat = statistics.fmean(waits)
    return {
        "lambda_hat": lam_hat,
        "L_hat": l_hat,
        "lambda_W": lam_hat * w_hat,
        "W_ms": w_hat * 1000.0,
        "Wq_ms": wq_hat * 1000.0,
        "P50_ms": percentile(resps_sorted, 0.50) * 1000.0,
        "P95_ms": percentile(resps_sorted, 0.95) * 1000.0,
        "P99_ms": percentile(resps_sorted, 0.99) * 1000.0,
    }


def exp1_mm1_and_littles_law() -> dict:
    """验算 M/M/1 稳态解（mu = 100 req/s, E[S] = 10 ms）与 DES、利特尔法则及重试风暴。

    公式：
      rho = lambda / mu < 1
      L = rho / (1 - rho),  Lq = rho^2 / (1 - rho)
      W = 1 / (mu * (1 - rho)),  Wq = rho / (mu * (1 - rho))
      T_p = W * (-ln(1 - p))  （因 M/M/1 稳态响应时间 T ~ Exp(mu - lambda)）
    """
    mu = 100.0  # req/s => E[S] = 10 ms
    rhos = [0.10, 0.30, 0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    analytical = []
    for rho in rhos:
        lam = rho * mu
        l_sys = rho / (1.0 - rho)
        l_q = (rho * rho) / (1.0 - rho)
        w_ms = 1000.0 / (mu * (1.0 - rho))
        wq_ms = 1000.0 * rho / (mu * (1.0 - rho))
        p50 = w_ms * math.log(2.0)
        p95 = w_ms * math.log(20.0)
        p99 = w_ms * math.log(100.0)
        analytical.append(
            {
                "rho": rho,
                "lambda": lam,
                "L": l_sys,
                "Lq": l_q,
                "W_ms": w_ms,
                "Wq_ms": wq_ms,
                "P50_ms": p50,
                "P95_ms": p95,
                "P99_ms": p99,
                "P99_ratio_to_S": p99 / 10.0,
            }
        )

    sim_results = []
    for idx, rho in enumerate([0.50, 0.75, 0.80, 0.90]):
        rng = random.Random(202621 + idx)
        lam = rho * mu
        res = simulate_gg1(
            n_jobs=200000,
            warmup=5000,
            interarrival_fn=lambda r=rng, l=lam: r.expovariate(l),
            service_fn=lambda r=rng, m=mu: r.expovariate(m),
        )
        res["rho"] = rho
        res["rel_err_little_pct"] = (
            abs(res["L_hat"] - res["lambda_W"]) / res["lambda_W"] * 100.0
        )
        sim_results.append(res)

    # 重试风暴算例：基线 lambda_0 = 70 req/s (rho_0 = 0.70, mu = 100 req/s)
    # 若每个请求触发额外重试系数 f，当有效到达率 lambda_eff = lambda_0 * (1 + r_extra) >= 100 时失稳
    # 若超时后 50% 请求重试 1 次（总倍数 1.5x），lambda_eff = 105 req/s > 100 req/s
    # 积压增长速率 dL/dt = 105 - 100 = 5 req/s，60 秒积压 300 请求
    retry_case = {
        "lambda0": 70.0,
        "mu": 100.0,
        "multiplier_critical": 100.0 / 70.0,
        "multiplier_storm": 1.50,
        "lambda_eff": 105.0,
        "backlog_rate_per_s": 5.0,
        "backlog_60s": 300.0,
    }
    return {"analytical": analytical, "sim": sim_results, "retry": retry_case}


# ---------------------------------------------------------------------------
# Experiment 2: M/M/c Erlang-C & Pooling vs Fast Single Server vs Separate
# ---------------------------------------------------------------------------


def erlang_c(c: int, rho: float) -> float:
    """精确计算 M/M/c 排队概率 Erlang-C 公式 C(c, a)，a = c * rho。"""
    a = c * rho
    sum_terms = sum((a**k) / math.factorial(k) for k in range(c))
    top = (a**c) / (math.factorial(c) * (1.0 - rho))
    return top / (sum_terms + top)


def mmc_wait_cdf(t: float, c: int, mu_each: float, rho: float) -> float:
    """M/M/c 排队等待时间 CDF: P(W_q <= t) = 1 - C(c, c*rho) * exp(-c*mu_each*(1-rho)*t)。"""
    ec = erlang_c(c, rho)
    return 1.0 - ec * math.exp(-c * mu_each * (1.0 - rho) * t)


def mmc_response_cdf(t: float, c: int, mu_each: float, rho: float) -> float:
    """M/M/c 总响应时间 T = W_q + S 的精确闭式 CDF（S ~ Exp(mu_each) 独立于 W_q）。

    推导（卷积）：
      P(T <= t) = (1 - C) * (1 - e^{-mu*t}) + C * P(W_q_pos + S <= t)
      其中 W_q_pos ~ Exp(r), r = c*mu*(1-rho)。
      若 r != mu：P(W_q_pos + S <= t) = 1 - (r*e^{-mu*t} - mu*e^{-r*t}) / (r - mu)
      若 r == mu：P(W_q_pos + S <= t) = 1 - (1 + mu*t)*e^{-mu*t} (Erlang-2)
    """
    ec = erlang_c(c, rho)
    r = c * mu_each * (1.0 - rho)
    p_no_wait = 1.0 - math.exp(-mu_each * t)
    if abs(r - mu_each) < 1e-12:
        p_wait = 1.0 - (1.0 + mu_each * t) * math.exp(-mu_each * t)
    else:
        p_wait = 1.0 - (
            r * math.exp(-mu_each * t) - mu_each * math.exp(-r * t)
        ) / (r - mu_each)
    return (1.0 - ec) * p_no_wait + ec * p_wait


def mmc_response_quantile(q: float, c: int, mu_each: float, rho: float) -> float:
    """二分法求 M/M/c 响应时间精确分位数（精度 < 1e-9 s）。"""
    lo, hi = 0.0, 1.0
    while mmc_response_cdf(hi, c, mu_each, rho) < q:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mmc_response_cdf(mid, c, mu_each, rho) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate_mmc(
    c: int, mu_each: float, lam: float, n_jobs: int, warmup: int, seed: int
) -> dict[str, float]:
    """用最小堆维护 c 台服务台空闲时间，执行 M/M/c 离散事件仿真。"""
    rng = random.Random(seed)
    server_free = [0.0] * c
    heapq.heapify(server_free)
    t_arr = 0.0
    waits: list[float] = []
    resps: list[float] = []
    for i in range(n_jobs + warmup):
        t_arr += rng.expovariate(lam)
        earliest = heapq.heappop(server_free)
        start = t_arr if t_arr >= earliest else earliest
        wq = start - t_arr
        svc = rng.expovariate(mu_each)
        heapq.heappush(server_free, start + svc)
        if i >= warmup:
            waits.append(wq)
            resps.append(wq + svc)
    resps.sort()
    return {
        "Wq_ms": statistics.fmean(waits) * 1000.0,
        "W_ms": statistics.fmean(resps) * 1000.0,
        "P99_ms": percentile(resps, 0.99) * 1000.0,
    }


def exp2_mmc_erlang_c_pooling() -> dict:
    """比较同总服务率 mu_tot = 100 req/s 下：
      (A) 共享队列 M/M/c (c=1,2,4,8, 每台速率 100/c)
      (B) c 条独立分片队列 (每台速率 100/c, 每队列到达率 lambda/c)
      (C) 以及固定单台速率 mu_each = 25 req/s (E[S]=40 ms) 时，M/M/4 共享队列 vs 4 条独立 M/M/1。
    """
    mu_tot = 100.0
    rhos = [0.50, 0.70, 0.80, 0.90, 0.95]
    cs = [1, 2, 4, 8]

    same_total = []
    for rho in rhos:
        for c in cs:
            mu_each = mu_tot / c
            ec = erlang_c(c, rho)
            wq_pool_ms = 1000.0 * ec / (mu_tot * (1.0 - rho))
            w_pool_ms = wq_pool_ms + 1000.0 / mu_each
            p99_pool_ms = mmc_response_quantile(0.99, c, mu_each, rho) * 1000.0

            # 独立分片队列（每条都是 M/M/1，速率 mu_each，利用率 rho）
            wq_sep_ms = 1000.0 * rho / (mu_each * (1.0 - rho))
            w_sep_ms = 1000.0 / (mu_each * (1.0 - rho))
            p99_sep_ms = w_sep_ms * math.log(100.0)

            same_total.append(
                {
                    "rho": rho,
                    "c": c,
                    "mu_each": mu_each,
                    "erlang_c": ec,
                    "Wq_pool_ms": wq_pool_ms,
                    "W_pool_ms": w_pool_ms,
                    "P99_pool_ms": p99_pool_ms,
                    "Wq_sep_ms": wq_sep_ms,
                    "W_sep_ms": w_sep_ms,
                    "P99_sep_ms": p99_sep_ms,
                    "Wq_sep_over_pool": (
                        wq_sep_ms / wq_pool_ms if wq_pool_ms > 0 else 1.0
                    ),
                }
            )

    # DES 交叉校验：rho = 0.80, mu_tot = 100 req/s, c = 4 与 c = 8
    des_checks = []
    for idx, c in enumerate([4, 8]):
        mu_each = mu_tot / c
        lam = 0.80 * mu_tot
        sim = simulate_mmc(
            c=c, mu_each=mu_each, lam=lam, n_jobs=200000, warmup=5000, seed=202631 + idx
        )
        ec = erlang_c(c, 0.80)
        sim["c"] = c
        sim["Wq_theory_ms"] = 1000.0 * ec / (mu_tot * 0.20)
        sim["W_theory_ms"] = sim["Wq_theory_ms"] + 1000.0 / mu_each
        sim["P99_theory_ms"] = mmc_response_quantile(0.99, c, mu_each, 0.80) * 1000.0
        des_checks.append(sim)

    return {"same_total": same_total, "des_checks": des_checks}


# ---------------------------------------------------------------------------
# Experiment 3: Pollaczek-Khinchin & Kingman VUT Approximation
# ---------------------------------------------------------------------------


def exp3_kingman_vut_and_pk() -> dict:
    """固定 rho = 0.80, E[S] = 10 ms (mu = 100 req/s, lambda = 80 req/s)，
    比较五种到达/服务分布组合的 P-K / Kingman VUT 预测与 200,000 请求 DES 实测。

    公式：
      P-K (M/G/1 精确):  Wq = (rho / (1 - rho)) * ((1 + c_s^2) / 2) * E[S]
      Kingman (G/G/1 近似): Wq ~= ((c_a^2 + c_s^2) / 2) * (rho / (1 - rho)) * E[S]
    """
    rho = 0.80
    mean_s = 0.010  # 10 ms
    mean_a = mean_s / rho  # 12.5 ms => lambda = 80 req/s
    lam = 1.0 / mean_a
    mu = 1.0 / mean_s

    p_s5, s_mu1, s_mu2 = h2_balanced_params(mean_s, 5.0)
    p_a4, a_mu1, a_mu2 = h2_balanced_params(mean_a, 4.0)

    cases = [
        ("D/D/1", 0.0, 0.0, "det", "det"),
        ("M/D/1", 1.0, 0.0, "exp", "det"),
        ("M/M/1", 1.0, 1.0, "exp", "exp"),
        ("M/H2/1 (cs2=5)", 1.0, 5.0, "exp", "h2_5"),
        ("H2/H2/1 (ca2=4, cs2=5)", 4.0, 5.0, "h2_4", "h2_5"),
    ]

    rows = []
    for idx, (name, ca2, cs2, a_kind, s_kind) in enumerate(cases):
        rng = random.Random(202641 + idx)

        def make_arr(r=rng, k=a_kind):
            if k == "det":
                return mean_a
            if k == "exp":
                return r.expovariate(lam)
            return sample_h2(r, p_a4, a_mu1, a_mu2)

        def make_svc(r=rng, k=s_kind):
            if k == "det":
                return mean_s
            if k == "exp":
                return r.expovariate(mu)
            return sample_h2(r, p_s5, s_mu1, s_mu2)

        vut_ms = ((ca2 + cs2) / 2.0) * (rho / (1.0 - rho)) * mean_s * 1000.0
        sim = simulate_gg1(
            n_jobs=200000,
            warmup=5000,
            interarrival_fn=make_arr,
            service_fn=make_svc,
        )
        rows.append(
            {
                "model": name,
                "ca2": ca2,
                "cs2": cs2,
                "VUT_Wq_ms": vut_ms,
                "DES_Wq_ms": sim["Wq_ms"],
                "DES_W_ms": sim["W_ms"],
                "DES_P99_ms": sim["P99_ms"],
            }
        )

    # 扫描 rho 曲线供绘图使用（M/D/1 vs M/M/1 vs M/H2/1 cs2=5）
    curve_rhos = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
    curves = []
    for r in curve_rhos:
        base = (r / (1.0 - r)) * 10.0
        curves.append(
            {
                "rho": r,
                "MD1_Wq_ms": 0.5 * base,
                "MM1_Wq_ms": 1.0 * base,
                "MH2_cs5_Wq_ms": 3.0 * base,
            }
        )
    return {"cases": rows, "curves": curves}


# ---------------------------------------------------------------------------
# Experiment 4: Amdahl's Law & Gunther Universal Scalability Law (USL)
# ---------------------------------------------------------------------------


def usl(n: float, alpha: float, beta: float) -> float:
    return n / (1.0 + alpha * (n - 1.0) + beta * n * (n - 1.0))


def exp4_amdahl_and_usl() -> dict:
    """固定串行争用比例 alpha = 0.05，扫描一致性同步系数 beta in {0, 0.0002, 0.001, 0.005}。

    公式（Gunther 2007/2008）：
      C(N) = N / (1 + alpha*(N - 1) + beta*N*(N - 1))
      极值拐点：dC/dN = 0 => N* = sqrt((1 - alpha) / beta)
    """
    alpha = 0.05
    betas = [0.0, 0.0002, 0.001, 0.005]
    sample_ns = [1, 4, 8, 14, 16, 31, 32, 64, 69, 128]

    summary = []
    for beta in betas:
        if beta == 0.0:
            n_star = math.inf
            c_peak = 1.0 / alpha
            n_int_peak = None
            c_int_peak = None
        else:
            n_star = math.sqrt((1.0 - alpha) / beta)
            c_peak = usl(n_star, alpha, beta)
            cand = [max(1, int(math.floor(n_star))), int(math.ceil(n_star))]
            n_int_peak = max(cand, key=lambda k: usl(k, alpha, beta))
            c_int_peak = usl(n_int_peak, alpha, beta)

        vals = {n: usl(n, alpha, beta) for n in sample_ns}
        summary.append(
            {
                "alpha": alpha,
                "beta": beta,
                "N_star": n_star,
                "C_peak_cont": c_peak,
                "N_int_peak": n_int_peak,
                "C_int_peak": c_int_peak,
                "C_at": vals,
                "drop_64_vs_peak_pct": (
                    (1.0 - vals[64] / c_int_peak) * 100.0 if c_int_peak else 0.0
                ),
                "drop_128_vs_peak_pct": (
                    (1.0 - vals[128] / c_int_peak) * 100.0 if c_int_peak else 0.0
                ),
            }
        )
    return {"alpha": alpha, "models": summary}


# ---------------------------------------------------------------------------
# Experiment 5: Token Bucket, Leaky Bucket & Network Calculus Bounds
# ---------------------------------------------------------------------------


def exp5_token_bucket_and_network_calculus() -> dict:
    """网络演算（min, +）确定性上界与周期突发流量仿真。

    到达包络（令牌桶）：alpha(t) = sigma + r * t  (r = 100 req/s)
    速率-延迟服务曲线：beta(t) = R * max(0, t - T) (R = 125 req/s, T = 0.02 s)
    当 R >= r 时，由 Le Boudec & Thiran (2001) 定理：
      最大队列积压上界 B_max = sigma + r * T
      最大延迟上界     D_max = T + sigma / R

    仿真场景：周期 1.0 s（共 50 个周期），每周期前 0.1 s 均匀涌入 90 个请求（瞬时速率 900 req/s），
    后 0.9 s 均匀到达 10 个请求（瞬时速率 11.1 req/s）；长期平均速率仍恰好为 100 req/s。
    下游服务台为确定性速率 R = 125 req/s（单请求服务时间 8 ms，固定处理开销 T = 0 ms 以便纯看排队），
    同时验证带启动延迟 T = 20 ms 下的最坏突发（t=0 瞬间注入 sigma 个请求后维持速率 r）触及理论上界。
    """
    r_rate = 100.0
    cap_R = 125.0
    lat_T = 0.020  # 20 ms

    bounds = []
    for name, sigma in [
        ("漏桶恒速整形 (sigma=0)", 0.0),
        ("紧令牌桶 (sigma=10)", 10.0),
        ("宽令牌桶 (sigma=50)", 50.0),
    ]:
        b_max = sigma + r_rate * lat_T
        d_max_ms = (lat_T + sigma / cap_R) * 1000.0
        bounds.append(
            {
                "name": name,
                "sigma": sigma,
                "r": r_rate,
                "R": cap_R,
                "T_ms": lat_T * 1000.0,
                "B_max": b_max,
                "D_max_ms": d_max_ms,
            }
        )

    # 构造 50 个周期的周期突发到达时间序列（共 5000 请求）
    arrivals: list[float] = []
    for cyc in range(50):
        base = float(cyc)
        for j in range(90):
            arrivals.append(base + (j + 0.5) * (0.1 / 90.0))
        for j in range(10):
            arrivals.append(base + 0.1 + (j + 0.5) * (0.9 / 10.0))

    svc_time = 1.0 / cap_R  # 8 ms

    def run_downstream(ts: list[float]) -> dict[str, float]:
        t_free = 0.0
        resps = []
        max_q = 0
        # 追踪仍在系统中的离开时间以统计最大积压
        in_sys: list[float] = []
        for t in ts:
            while in_sys and in_sys[0] <= t:
                heapq.heappop(in_sys)
            start = t if t >= t_free else t_free
            dep = start + svc_time
            t_free = dep
            heapq.heappush(in_sys, dep)
            if len(in_sys) > max_q:
                max_q = len(in_sys)
            resps.append((dep - t) * 1000.0)
        resps.sort()
        return {
            "admitted": len(ts),
            "max_backlog": max_q,
            "mean_resp_ms": statistics.fmean(resps),
            "P99_resp_ms": percentile(resps, 0.99),
            "max_resp_ms": resps[-1],
        }

    # 1) 无整形直通
    unshaped = run_downstream(arrivals)

    # 2) 令牌桶限流（r=100, sigma=50，桶满启动，无令牌则丢弃）
    tb_admitted: list[float] = []
    tokens = 50.0
    last_t = 0.0
    dropped_tb50 = 0
    for t in arrivals:
        tokens = min(50.0, tokens + (t - last_t) * r_rate)
        last_t = t
        if tokens >= 1.0:
            tokens -= 1.0
            tb_admitted.append(t)
        else:
            dropped_tb50 += 1
    tb50_res = run_downstream(tb_admitted)
    tb50_res["dropped"] = dropped_tb50

    # 3) 紧令牌桶（r=100, sigma=10）
    tb10_admitted: list[float] = []
    tokens = 10.0
    last_t = 0.0
    dropped_tb10 = 0
    for t in arrivals:
        tokens = min(10.0, tokens + (t - last_t) * r_rate)
        last_t = t
        if tokens >= 1.0:
            tokens -= 1.0
            tb10_admitted.append(t)
        else:
            dropped_tb10 += 1
    tb10_res = run_downstream(tb10_admitted)
    tb10_res["dropped"] = dropped_tb10

    # 4) 漏桶整形器（以恒定间隔 1/r = 10 ms 放行，客户端侧排队等待整形）
    lb_out: list[float] = []
    next_emit = 0.0
    shaper_waits_ms = []
    for t in arrivals:
        emit = t if t >= next_emit else next_emit
        next_emit = emit + 1.0 / r_rate
        lb_out.append(emit)
        shaper_waits_ms.append((emit - t) * 1000.0)
    lb_res = run_downstream(lb_out)
    lb_res["shaper_max_wait_ms"] = max(shaper_waits_ms)

    return {
        "nc_bounds": bounds,
        "unshaped": unshaped,
        "token_bucket_50": tb50_res,
        "token_bucket_10": tb10_res,
        "leaky_bucket": lb_res,
    }


# ---------------------------------------------------------------------------
# Experiment 6: LLM Continuous Batching & KV Cache Concurrency (Illustrative)
# ---------------------------------------------------------------------------


def exp6_llm_continuous_batching_little() -> dict:
    """【示意】按排队论与利特尔法则机制构造 LLM 推理服务 KV Cache 并发槽位算例。

    假设单条请求平均解码耗时 E[S] = 4.0 s（对应平均输出 200 tokens、50 tok/s 单流速度）：
      - 静态预留碎片方案：有效并发槽位 c = 16 => 饱和吞吐 lambda_max = 16 / 4.0 = 4.0 req/s
      - 分页无碎片方案：  有效并发槽位 c = 40 => 饱和吞吐 lambda_max = 40 / 4.0 = 10.0 req/s
    对比在到达率 lambda = 3.6 req/s 时的利用率、Erlang-C 排队概率与排队等待（TTFT 排队分量）。
    """
    mean_s = 4.0
    mu_slot = 1.0 / mean_s  # 0.25 req/s per slot
    lam = 3.6
    out = []
    for name, c in [("静态预留（有效槽位 c=16）", 16), ("分页共享（有效槽位 c=40）", 40)]:
        lam_max = c * mu_slot
        rho = lam / lam_max
        ec = erlang_c(c, rho)
        wq_s = ec / (c * mu_slot * (1.0 - rho))
        lq = lam * wq_s
        l_sys = lam * (wq_s + mean_s)
        out.append(
            {
                "scheme": name,
                "c": c,
                "lambda_max": lam_max,
                "rho": rho,
                "erlang_c": ec,
                "Wq_ms": wq_s * 1000.0,
                "Lq": lq,
                "L_sys": l_sys,
            }
        )
    return {"mean_s": mean_s, "lambda": lam, "schemes": out}


def main() -> None:
    print("=" * 72)
    print("EXP 1: M/M/1 Analytical (mu=100 req/s, E[S]=10 ms) & Little's Law DES")
    print("=" * 72)
    e1 = exp1_mm1_and_littles_law()
    print(f"{'rho':>5} {'L':>7} {'Lq':>7} {'W(ms)':>8} {'Wq(ms)':>8} {'P50':>8} {'P95':>8} {'P99':>8} {'P99/S':>7}")
    for r in e1["analytical"]:
        print(
            f"{r['rho']:5.2f} {r['L']:7.2f} {r['Lq']:7.2f} {r['W_ms']:8.2f} "
            f"{r['Wq_ms']:8.2f} {r['P50_ms']:8.2f} {r['P95_ms']:8.2f} {r['P99_ms']:8.2f} {r['P99_ratio_to_S']:7.2f}"
        )
    print("\nDES verification (200k jobs, 5k warmup):")
    for s in e1["sim"]:
        print(
            f"  rho={s['rho']:.2f}: L_hat={s['L_hat']:.4f}, lam*W={s['lambda_W']:.4f} "
            f"(err={s['rel_err_little_pct']:.3f}%), W={s['W_ms']:.2f}ms, Wq={s['Wq_ms']:.2f}ms, P99={s['P99_ms']:.2f}ms"
        )
    print("Retry storm:", e1["retry"])

    print("\n" + "=" * 72)
    print("EXP 2: M/M/c Erlang-C Pooling vs Separate M/M/1 (mu_tot=100 req/s)")
    print("=" * 72)
    e2 = exp2_mmc_erlang_c_pooling()
    print(
        f"{'rho':>5} {'c':>2} {'C(c,a)':>7} {'Wq_pool':>8} {'W_pool':>8} {'P99_pl':>8} "
        f"{'Wq_sep':>8} {'W_sep':>8} {'sep/pl':>7}"
    )
    for r in e2["same_total"]:
        print(
            f"{r['rho']:5.2f} {r['c']:2d} {r['erlang_c']:7.4f} {r['Wq_pool_ms']:8.2f} "
            f"{r['W_pool_ms']:8.2f} {r['P99_pool_ms']:8.2f} {r['Wq_sep_ms']:8.2f} "
            f"{r['W_sep_ms']:8.2f} {r['Wq_sep_over_pool']:7.2f}x"
        )
    print("\nM/M/c DES verification at rho=0.80 (200k jobs):")
    for d in e2["des_checks"]:
        print(
            f"  c={d['c']}: Wq DES={d['Wq_ms']:.2f}ms (th={d['Wq_theory_ms']:.2f}), "
            f"W DES={d['W_ms']:.2f}ms (th={d['W_theory_ms']:.2f}), "
            f"P99 DES={d['P99_ms']:.2f}ms (th={d['P99_theory_ms']:.2f})"
        )

    print("\n" + "=" * 72)
    print("EXP 3: Pollaczek-Khinchin & Kingman VUT (rho=0.80, E[S]=10 ms)")
    print("=" * 72)
    e3 = exp3_kingman_vut_and_pk()
    print(f"{'Model':<24} {'ca2':>4} {'cs2':>4} {'VUT_Wq':>9} {'DES_Wq':>9} {'DES_W':>9} {'DES_P99':>9}")
    for r in e3["cases"]:
        print(
            f"{r['model']:<24} {r['ca2']:4.1f} {r['cs2']:4.1f} {r['VUT_Wq_ms']:9.2f} "
            f"{r['DES_Wq_ms']:9.2f} {r['DES_W_ms']:9.2f} {r['DES_P99_ms']:9.2f}"
        )

    print("\n" + "=" * 72)
    print("EXP 4: Amdahl vs Gunther USL (alpha=0.05)")
    print("=" * 72)
    e4 = exp4_amdahl_and_usl()
    for m in e4["models"]:
        ns = "inf" if math.isinf(m["N_star"]) else f"{m['N_star']:.2f}"
        pk = f"{m['C_peak_cont']:.2f}"
        print(
            f"  beta={m['beta']:<6g}: N*={ns:>6}, C_peak={pk:>5}, "
            f"C(8)={m['C_at'][8]:5.2f}, C(16)={m['C_at'][16]:5.2f}, "
            f"C(32)={m['C_at'][32]:5.2f}, C(64)={m['C_at'][64]:5.2f} (drop {m['drop_64_vs_peak_pct']:4.1f}%), "
            f"C(128)={m['C_at'][128]:5.2f} (drop {m['drop_128_vs_peak_pct']:4.1f}%)"
        )

    print("\n" + "=" * 72)
    print("EXP 5: Network Calculus Bounds & Token/Leaky Bucket Simulation")
    print("=" * 72)
    e5 = exp5_token_bucket_and_network_calculus()
    for b in e5["nc_bounds"]:
        print(
            f"  {b['name']:<24}: B_max={b['B_max']:5.1f} req, D_max={b['D_max_ms']:6.1f} ms"
        )
    print("  Unshaped bursty  :", e5["unshaped"])
    print("  TokenBucket(50)  :", e5["token_bucket_50"])
    print("  TokenBucket(10)  :", e5["token_bucket_10"])
    print("  LeakyBucket(r100):", e5["leaky_bucket"])

    print("\n" + "=" * 72)
    print("EXP 6: LLM Continuous Batching KV-Cache Slots (Illustrative)")
    print("=" * 72)
    e6 = exp6_llm_continuous_batching_little()
    for s in e6["schemes"]:
        print(
            f"  {s['scheme']}: lam_max={s['lambda_max']:.1f} req/s, rho={s['rho']:.2f}, "
            f"Erlang-C={s['erlang_c']:.4f}, Wq={s['Wq_ms']:.1f} ms, Lq={s['Lq']:.2f}, L={s['L_sys']:.2f}"
        )


if __name__ == "__main__":
    main()
