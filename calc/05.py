#!/usr/bin/env python3
"""MATH-05 Numerical & Statistical Verification Script (Python standard library only).

Covers five self-contained verifications aligned with book/05-probability-bayes-and-heavy-tails.md:
1. Base-rate fallacy exact Bayesian posteriors (1, 2, and 3 independent positive tests)
   and Beta-Binomial conjugate prior-to-posterior updating.
2. Zero correlation without independence (Y = X^2), linearity of expectation without
   independence (matching problem), and covariance matrix positive semi-definiteness.
3. Microservice fan-out P99 tail amplification 1 - (1 - p)^N for N in {1, 10, 50, 100, 500}
   plus analytical and Monte Carlo verification of Hedged Requests (Dean & Barroso, 2013).
4. Sample-mean convergence comparison under fixed RNG seed: Gaussian N(3, 1) vs.
   Pareto(xm=1.0, alpha=1.5) (identical finite mean 3.0, infinite variance) and
   Pareto(xm=1.0, alpha=0.8) (infinite mean), illustrating CLT breakdown and single big jump.
5. Rare-event probability P(Z > 4) via naive Monte Carlo vs. shifted-proposal Importance
   Sampling q = N(4, 1), including exact analytical variance-reduction factor and ESS.
"""

from __future__ import annotations

import math
import random
import statistics


# ---------------------------------------------------------------------------
# 1. Base-Rate Fallacy & Beta-Binomial Conjugate Updating
# ---------------------------------------------------------------------------


def verify_bayes_and_conjugate() -> dict[str, object]:
    """Compute exact Bayesian posteriors for the base-rate fallacy and Beta-Binomial updates.

    Base-rate setup:
      prior P(D) = 0.001 (0.1%)
      sensitivity P(+ | D) = 0.99 (99%)
      false positive rate P(+ | not D) = 0.01 (1%)
    """
    prior = 0.001
    tpr = 0.99
    fpr = 0.01

    posteriors: list[float] = []
    p = prior
    for _ in range(3):
        num = tpr * p
        den = num + fpr * (1.0 - p)
        p = num / den
        posteriors.append(p)

    # Exact rational check for single test: 99 / 1098 = 11 / 122
    assert abs(posteriors[0] - 11.0 / 122.0) < 1e-15

    # Axelsson (2000) illustrative IDS base-rate numbers:
    # 1,000,000 events/day, 20 intrusive events (base rate 2e-5), tpr=1.0, fpr=0.001
    ids_prior = 20.0 / 1_000_000.0
    ids_fpr = 0.001
    ids_tpr = 1.0
    ids_post = (ids_tpr * ids_prior) / (ids_tpr * ids_prior + ids_fpr * (1.0 - ids_prior))

    # Beta-Binomial conjugate update: prior Beta(a0=2, b0=18) -> mean 0.10
    a0, b0 = 2, 18
    stages = [
        ("prior", a0, b0),
        ("after_n10_k4", a0 + 4, b0 + 6),
        ("after_n100_k30", a0 + 30, b0 + 70),
    ]
    beta_summary = []
    for name, a, b in stages:
        mean = a / (a + b)
        var = (a * b) / (((a + b) ** 2) * (a + b + 1))
        mode = (a - 1) / (a + b - 2) if (a > 1 and b > 1) else float("nan")
        beta_summary.append(
            {"stage": name, "a": a, "b": b, "mean": mean, "std": math.sqrt(var), "mode": mode}
        )

    return {
        "prior": prior,
        "tpr": tpr,
        "fpr": fpr,
        "post_1_test": posteriors[0],
        "post_2_tests": posteriors[1],
        "post_3_tests": posteriors[2],
        "axelsson_ids_post": ids_post,
        "beta_stages": beta_summary,
    }


# ---------------------------------------------------------------------------
# 2. Correlation != Independence, Linearity of Expectation & Covariance PSD
# ---------------------------------------------------------------------------


def verify_covariance_and_linearity() -> dict[str, object]:
    """Verify Cov(X, X^2)=0 despite deterministic dependence, linearity on matching problem,
    and positive semi-definiteness of a 2x2 covariance matrix.
    """
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    ys = [x * x for x in xs]
    n = len(xs)
    ex = sum(xs) / n
    ey = sum(ys) / n
    cov_xy = sum((x - ex) * (y - ey) for x, y in zip(xs, ys)) / n
    var_x = sum((x - ex) ** 2 for x in xs) / n
    var_y = sum((y - ey) ** 2 for y in ys) / n
    corr_xy = cov_xy / math.sqrt(var_x * var_y)

    assert abs(cov_xy) < 1e-15
    assert abs(corr_xy) < 1e-15

    # Matching problem (linearity of expectation without independence):
    # n=50 items randomly permuted; E[fixed points] = sum_i E[I_i] = 50 * (1/50) = 1.0
    rng = random.Random(202505)
    m_trials = 20_000
    n_items = 50
    base = list(range(n_items))
    hits = []
    for _ in range(m_trials):
        perm = base[:]
        rng.shuffle(perm)
        hits.append(sum(1 for i, v in enumerate(perm) if i == v))
    emp_mean_hits = statistics.fmean(hits)
    emp_var_hits = statistics.pvariance(hits)

    # 2x2 covariance matrix with positive correlation rho = 0.6, sigma1 = 2.0, sigma2 = 3.0
    s1, s2, rho = 2.0, 3.0, 0.6
    cov12 = rho * s1 * s2  # 3.6
    # Sigma = [[4.0, 3.6], [3.6, 9.0]]
    tr = s1 * s1 + s2 * s2
    det = (s1 * s1) * (s2 * s2) - cov12 * cov12
    disc = math.sqrt(tr * tr - 4.0 * det)
    lam_max = 0.5 * (tr + disc)
    lam_min = 0.5 * (tr - disc)
    assert lam_min >= 0.0 and det >= 0.0
    var_sum_indep = s1 * s1 + s2 * s2
    var_sum_corr = s1 * s1 + s2 * s2 + 2.0 * cov12

    return {
        "ex": ex,
        "ey": ey,
        "var_x": var_x,
        "var_y": var_y,
        "cov_x_x2": cov_xy,
        "corr_x_x2": corr_xy,
        "matching_n": n_items,
        "matching_trials": m_trials,
        "matching_emp_mean": emp_mean_hits,
        "matching_emp_var": emp_var_hits,
        "cov_matrix_trace": tr,
        "cov_matrix_det": det,
        "cov_eig_max": lam_max,
        "cov_eig_min": lam_min,
        "var_sum_indep": var_sum_indep,
        "var_sum_corr": var_sum_corr,
    }


# ---------------------------------------------------------------------------
# 3. Fan-Out P99 Amplification & Hedged Requests
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Compute quantile q in [0, 1] on a pre-sorted list using linear interpolation."""
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _sample_single_node_latency(rng: random.Random) -> float:
    """Illustrative bimodal single-node latency model (ms) inspired by Dean & Barroso (2013):
    - 99% normal requests: log-normal centered near 10 ms (exp(N(ln(10), 0.25^2)))
    - 1% slow-tail requests: uniform in [1000, 1500] ms
    """
    if rng.random() < 0.01:
        return rng.uniform(1000.0, 1500.0)
    return math.exp(rng.gauss(math.log(10.0), 0.25))


def verify_tail_amplification_and_hedging() -> dict[str, object]:
    """Verify fan-out tail probability 1 - (1 - p)^N and Hedged Requests mitigation."""
    fanouts = [1, 10, 50, 100, 500]
    p99_amp = {n: 1.0 - (0.99**n) for n in fanouts}
    p999_amp = {n: 1.0 - (0.999**n) for n in fanouts}

    # Exact independent hedged slow-tail probability:
    # Single node slow prob drops from p=0.01 to p^2=0.0001; at N=100, 1-(1-p^2)^100 = 0.995%
    hedged_slow_prob_n100 = 1.0 - (1.0 - 0.01**2) ** 100

    # Monte Carlo simulation at N = 100 leaf fan-out
    rng = random.Random(20250501)
    n_fanout = 100
    n_requests = 10_000
    # Empirical P95 of single-node latency is ~15.5 ms (exp(ln(10) + 1.645*0.25) = 15.09 ms,
    # slightly shifted by 1% tail -> ~15.5 ms); set hedge delay = 16.0 ms (~P95 threshold).
    hedge_delay = 16.0

    no_hedge_lat: list[float] = []
    hedged_lat: list[float] = []
    extra_rpcs = 0
    total_primary_rpcs = n_requests * n_fanout

    for _ in range(n_requests):
        max_plain = 0.0
        max_hedged = 0.0
        for _ in range(n_fanout):
            t1 = _sample_single_node_latency(rng)
            if t1 > max_plain:
                max_plain = t1
            if t1 > hedge_delay:
                extra_rpcs += 1
                t2 = _sample_single_node_latency(rng)
                eff = min(t1, hedge_delay + t2)
            else:
                eff = t1
            if eff > max_hedged:
                max_hedged = eff
        no_hedge_lat.append(max_plain)
        hedged_lat.append(max_hedged)

    no_hedge_lat.sort()
    hedged_lat.sort()
    over_1s_plain = sum(1 for v in no_hedge_lat if v > 1000.0) / n_requests
    over_1s_hedged = sum(1 for v in hedged_lat if v > 1000.0) / n_requests

    return {
        "p99_amplification": p99_amp,
        "p999_amplification": p999_amp,
        "hedged_slow_prob_n100_exact": hedged_slow_prob_n100,
        "mc_fanout": n_fanout,
        "mc_requests": n_requests,
        "hedge_delay_ms": hedge_delay,
        "extra_rpc_ratio": extra_rpcs / total_primary_rpcs,
        "plain_p50_ms": _percentile(no_hedge_lat, 0.50),
        "plain_p95_ms": _percentile(no_hedge_lat, 0.95),
        "plain_p99_ms": _percentile(no_hedge_lat, 0.99),
        "plain_over_1s": over_1s_plain,
        "hedged_p50_ms": _percentile(hedged_lat, 0.50),
        "hedged_p95_ms": _percentile(hedged_lat, 0.95),
        "hedged_p99_ms": _percentile(hedged_lat, 0.99),
        "hedged_over_1s": over_1s_hedged,
    }


# ---------------------------------------------------------------------------
# 4. LLN / CLT: Gaussian vs. Pareto (alpha=1.5, infinite variance) & alpha=0.8
# ---------------------------------------------------------------------------


def verify_gaussian_vs_pareto() -> dict[str, object]:
    """Compare running sample mean stability for N(3, 1) vs. Pareto(xm=1, alpha=1.5).

    Both have exact theoretical mean 3.0:
      E[Pareto(xm=1, alpha=1.5)] = alpha * xm / (alpha - 1) = 1.5 / 0.5 = 3.0
    Yet Var(Pareto(1, 1.5)) = +infinity since alpha <= 2.
    """
    rng = random.Random(20250505)
    n_max = 50_000
    checkpoints = [100, 500, 1000, 5000, 10000, 20000, 50000]

    g_sum = 0.0
    p15_sum = 0.0
    p15_max = 0.0
    p08_sum = 0.0

    # Also store points for plotting (12 log-spaced checkpoints)
    plot_ns = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 35000, 50000]
    trace_rows: list[dict[str, float]] = []
    plot_rows: list[dict[str, float]] = []

    for i in range(1, n_max + 1):
        g = rng.gauss(3.0, 1.0)
        u1 = rng.random()
        p15 = (1.0 - u1) ** (-1.0 / 1.5)
        u2 = rng.random()
        p08 = (1.0 - u2) ** (-1.0 / 0.8)

        g_sum += g
        p15_sum += p15
        if p15 > p15_max:
            p15_max = p15
        p08_sum += p08

        if i in checkpoints:
            trace_rows.append(
                {
                    "n": i,
                    "gauss_mean": g_sum / i,
                    "pareto15_mean": p15_sum / i,
                    "pareto15_max": p15_max,
                    "pareto15_max_share": p15_max / p15_sum,
                    "pareto08_mean": p08_sum / i,
                }
            )
        if i in plot_ns:
            plot_rows.append(
                {
                    "n": i,
                    "gauss_mean": g_sum / i,
                    "pareto15_mean": p15_sum / i,
                }
            )

    # Multi-trial stability at n = 10,000 across 200 independent runs
    rng2 = random.Random(20250506)
    n_runs = 200
    n_each = 10_000
    g_means: list[float] = []
    p15_means: list[float] = []
    for _ in range(n_runs):
        gs = sum(rng2.gauss(3.0, 1.0) for _ in range(n_each)) / n_each
        ps = sum((1.0 - rng2.random()) ** (-1.0 / 1.5) for _ in range(n_each)) / n_each
        g_means.append(gs)
        p15_means.append(ps)

    g_in_band = sum(1 for m in g_means if abs(m - 3.0) <= 0.1) / n_runs
    p15_in_band = sum(1 for m in p15_means if abs(m - 3.0) <= 0.1) / n_runs

    return {
        "true_mean": 3.0,
        "trace": trace_rows,
        "plot_rows": plot_rows,
        "multi_runs": n_runs,
        "multi_n": n_each,
        "gauss_runs_std": statistics.stdev(g_means),
        "gauss_runs_in_0p1": g_in_band,
        "pareto15_runs_std": statistics.stdev(p15_means),
        "pareto15_runs_min": min(p15_means),
        "pareto15_runs_max": max(p15_means),
        "pareto15_runs_in_0p1": p15_in_band,
    }


# ---------------------------------------------------------------------------
# 5. Rare-Event Monte Carlo vs. Importance Sampling P(Z > 4)
# ---------------------------------------------------------------------------


def verify_importance_sampling() -> dict[str, object]:
    """Compare naive Monte Carlo vs. shifted-proposal Importance Sampling for P(Z > 4).

    Exact probability:
      p_exact = P(Z > 4) = 0.5 * erfc(4 / sqrt(2)) ~= 3.167124e-5
    Proposal q = N(mu=4, sigma=1):
      likelihood ratio w(x) = p(x)/q(x) = exp(-4*x + 8)
    Exact single-sample second moment under q:
      E_q[1_{X>4} * w(X)^2] = exp(16) * P(Z > 8) = exp(16) * 0.5 * erfc(8 / sqrt(2))
    """
    a = 4.0
    mu_q = 4.0
    p_exact = 0.5 * math.erfc(a / math.sqrt(2.0))

    # Exact single-sample variances
    var_naive_1 = p_exact * (1.0 - p_exact)
    second_moment_is_1 = math.exp(mu_q * mu_q) * 0.5 * math.erfc((a + mu_q) / math.sqrt(2.0))
    var_is_1 = second_moment_is_1 - p_exact * p_exact
    exact_vr_factor = var_naive_1 / var_is_1

    n_samples = 10_000
    n_trials = 200
    rng = random.Random(20250509)

    naive_ests: list[float] = []
    is_ests: list[float] = []
    zero_hit_trials = 0

    for _ in range(n_trials):
        # Naive MC
        hits = 0
        for _ in range(n_samples):
            if rng.gauss(0.0, 1.0) > a:
                hits += 1
        if hits == 0:
            zero_hit_trials += 1
        naive_ests.append(hits / n_samples)

        # Importance sampling with q = N(4, 1)
        w_sum = 0.0
        for _ in range(n_samples):
            x = rng.gauss(mu_q, 1.0)
            if x > a:
                w_sum += math.exp(-mu_q * x + 0.5 * mu_q * mu_q)
        is_ests.append(w_sum / n_samples)

    naive_mean = statistics.fmean(naive_ests)
    naive_var = statistics.variance(naive_ests)
    is_mean = statistics.fmean(is_ests)
    is_var = statistics.variance(is_ests)
    emp_vr_factor = naive_var / is_var

    # Kish Effective Sample Size (ESS) ratio on one diagnostic draw of N(mu_q, 1) vs N(0, 1)
    # For general shift mu between two unit Gaussians, theoretical ESS/n = exp(-mu^2).
    # For rare-event indicator truncated at x>4 with q=N(4,1), compute empirical ESS of active weights.
    rng_ess = random.Random(20250510)
    active_w = []
    for _ in range(n_samples):
        x = rng_ess.gauss(mu_q, 1.0)
        if x > a:
            active_w.append(math.exp(-mu_q * x + 0.5 * mu_q * mu_q))
    sum_w = sum(active_w)
    sum_w2 = sum(w * w for w in active_w)
    ess_active = (sum_w * sum_w) / sum_w2

    # Unconditional Gaussian shift ESS/n = exp(-mu^2) for mu in {0.5, 1.0, 1.5, 2.0}
    shift_ess = {mu: math.exp(-(mu * mu)) for mu in [0.5, 1.0, 1.5, 2.0]}

    return {
        "p_exact": p_exact,
        "n_samples": n_samples,
        "n_trials": n_trials,
        "exact_naive_se": math.sqrt(var_naive_1 / n_samples),
        "exact_is_se": math.sqrt(var_is_1 / n_samples),
        "exact_vr_factor": exact_vr_factor,
        "naive_mean": naive_mean,
        "naive_se_emp": math.sqrt(naive_var),
        "naive_zero_hit_ratio": zero_hit_trials / n_trials,
        "is_mean": is_mean,
        "is_se_emp": math.sqrt(is_var),
        "emp_vr_factor": emp_vr_factor,
        "active_hits_in_10k": len(active_w),
        "ess_active": ess_active,
        "unconditional_shift_ess": shift_ess,
    }


def main() -> None:
    print("=== 1. Base-Rate Fallacy & Beta-Binomial Conjugate Updating ===")
    r1 = verify_bayes_and_conjugate()
    print(f"Prior={r1['prior']:.4%}, TPR={r1['tpr']:.2%}, FPR={r1['fpr']:.2%}")
    print(
        f"Posterior: 1 test = {r1['post_1_test']:.6f} ({r1['post_1_test']:.3%}), "
        f"2 tests = {r1['post_2_tests']:.6f} ({r1['post_2_tests']:.3%}), "
        f"3 tests = {r1['post_3_tests']:.6f} ({r1['post_3_tests']:.3%})"
    )
    print(f"Axelsson IDS example posterior = {r1['axelsson_ids_post']:.6f} ({r1['axelsson_ids_post']:.3%})")
    for st in r1["beta_stages"]:  # type: ignore[union-attr]
        print(
            f"  {st['stage']:15s}: Beta({st['a']},{st['b']}) "
            f"mean={st['mean']:.4f}, std={st['std']:.4f}, mode={st['mode']:.4f}"
        )

    print("\n=== 2. Correlation != Independence, Linearity & Covariance PSD ===")
    r2 = verify_covariance_and_linearity()
    print(
        f"Y=X^2 on {{-2,-1,0,1,2}}: E[X]={r2['ex']:.1f}, E[Y]={r2['ey']:.1f}, "
        f"Var(X)={r2['var_x']:.2f}, Var(Y)={r2['var_y']:.2f}, "
        f"Cov={r2['cov_x_x2']:.6f}, rho={r2['corr_x_x2']:.6f}"
    )
    print(
        f"Matching problem (n={r2['matching_n']}, {r2['matching_trials']} trials): "
        f"emp mean={r2['matching_emp_mean']:.4f} (exact 1.0), "
        f"emp var={r2['matching_emp_var']:.4f} (exact 1.0)"
    )
    print(
        f"2x2 Cov Matrix [[4, 3.6], [3.6, 9]]: trace={r2['cov_matrix_trace']:.2f}, "
        f"det={r2['cov_matrix_det']:.2f}, eig=({r2['cov_eig_max']:.4f}, {r2['cov_eig_min']:.4f})"
    )
    print(
        f"Var(X1+X2): indep={r2['var_sum_indep']:.2f}, corr(rho=0.6)={r2['var_sum_corr']:.2f}"
    )

    print("\n=== 3. Fan-Out P99 Amplification & Hedged Requests ===")
    r3 = verify_tail_amplification_and_hedging()
    for n, p in r3["p99_amplification"].items():  # type: ignore[union-attr]
        p3 = r3["p999_amplification"][n]  # type: ignore[index]
        print(f"  N={n:3d}: P(>=1 > P99) = {p:.6f} ({p:.2%}) | P(>=1 > P999) = {p3:.6f} ({p3:.2%})")
    print(f"Exact hedged slow prob at N=100 (p^2=1e-4): {r3['hedged_slow_prob_n100_exact']:.6f} ({r3['hedged_slow_prob_n100_exact']:.3%})")
    print(
        f"MC N={r3['mc_fanout']} ({r3['mc_requests']} reqs, hedge@{r3['hedge_delay_ms']}ms, "
        f"extra RPC={r3['extra_rpc_ratio']:.2%}):"
    )
    print(
        f"  Plain : P50={r3['plain_p50_ms']:.2f}ms, P95={r3['plain_p95_ms']:.2f}ms, "
        f"P99={r3['plain_p99_ms']:.2f}ms, P(>1s)={r3['plain_over_1s']:.2%}"
    )
    print(
        f"  Hedged: P50={r3['hedged_p50_ms']:.2f}ms, P95={r3['hedged_p95_ms']:.2f}ms, "
        f"P99={r3['hedged_p99_ms']:.2f}ms, P(>1s)={r3['hedged_over_1s']:.2%}"
    )

    print("\n=== 4. Gaussian N(3,1) vs. Pareto(xm=1, alpha=1.5) & alpha=0.8 ===")
    r4 = verify_gaussian_vs_pareto()
    for row in r4["trace"]:  # type: ignore[union-attr]
        print(
            f"  n={row['n']:5d}: Gauss={row['gauss_mean']:.4f} | "
            f"Pareto(1.5)={row['pareto15_mean']:.4f} (max={row['pareto15_max']:.1f}, "
            f"max_share={row['pareto15_max_share']:.2%}) | Pareto(0.8)={row['pareto08_mean']:.2f}"
        )
    print(
        f"200 runs @ n={r4['multi_n']}: Gauss std={r4['gauss_runs_std']:.4f}, "
        f"in [2.9,3.1]={r4['gauss_runs_in_0p1']:.1%} | "
        f"Pareto(1.5) std={r4['pareto15_runs_std']:.4f}, "
        f"range=[{r4['pareto15_runs_min']:.3f}, {r4['pareto15_runs_max']:.3f}], "
        f"in [2.9,3.1]={r4['pareto15_runs_in_0p1']:.1%}"
    )
    print("Plot points (log10(n), gauss_mean, pareto15_mean):")
    for row in r4["plot_rows"]:  # type: ignore[union-attr]
        print(f"  n={row['n']:5d} (log10={math.log10(row['n']):.3f}): G={row['gauss_mean']:.4f}, P1.5={row['pareto15_mean']:.4f}")

    print("\n=== 5. Rare-Event P(Z > 4): Naive MC vs. Importance Sampling ===")
    r5 = verify_importance_sampling()
    print(f"Exact P(Z > 4) = {r5['p_exact']:.6e}")
    print(
        f"Exact SE (n={r5['n_samples']}): Naive={r5['exact_naive_se']:.4e} "
        f"(rel={r5['exact_naive_se']/r5['p_exact']:.2%}), "
        f"IS={r5['exact_is_se']:.4e} (rel={r5['exact_is_se']/r5['p_exact']:.2%})"
    )
    print(f"Exact variance reduction factor = {r5['exact_vr_factor']:.1f}x")
    print(
        f"Empirical ({r5['n_trials']} trials x {r5['n_samples']}): "
        f"Naive mean={r5['naive_mean']:.4e}, SE={r5['naive_se_emp']:.4e}, "
        f"zero-hit trials={r5['naive_zero_hit_ratio']:.1%}"
    )
    print(
        f"  IS    mean={r5['is_mean']:.4e}, SE={r5['is_se_emp']:.4e}, "
        f"emp VR factor={r5['emp_vr_factor']:.1f}x"
    )
    print(
        f"Diagnostic IS draw (10k): active hits={r5['active_hits_in_10k']}, "
        f"ESS(active)={r5['ess_active']:.1f}"
    )
    print("Unconditional Gaussian shift ESS/n = exp(-mu^2):")
    for mu, ratio in r5["unconditional_shift_ess"].items():  # type: ignore[union-attr]
        print(f"  mu={mu:.1f}: ESS/n = {ratio:.4f} ({ratio:.2%})")


if __name__ == "__main__":
    main()
