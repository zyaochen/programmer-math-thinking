#!/usr/bin/env python3
"""MATH-15 Numerical & Statistical Verification Script (Python standard library only).

Covers four self-contained verifications aligned with
book/15-causal-inference-and-counterfactuals.md:
1. Simpson's paradox & Back-door adjustment / IPW:
   (a) UC Berkeley 1973 graduate admissions 6 largest departments (Bickel et al., 1975);
   (b) Mechanism-constructed online gray-release rollout showing reversal from
       naive -14.00 pp to back-door / IPW true ATE +4.00 pp.
2. Berkson's collider bias (Berkson, 1946):
   20,000 independent standard normal pairs (A, B) conditioned on A + B > tau.
3. Online A/B testing statistics:
   (a) Sequential peeking Type-I error inflation over 30 daily looks (2,000 A/A runs),
       compared against fixed-horizon day-20/30 test and Bonferroni peeking threshold;
   (b) Two-sample sample-size MDE curve O(1/delta^2) with and without CUPED;
   (c) CUPED variance reduction verification (Deng et al., WSDM 2013) at rho = 0.7.
4. Multiple testing (m = 20 hypotheses):
   Single-run concrete table and 2,000-trial Monte Carlo comparison of Uncorrected,
   Bonferroni (FWER), and Benjamini-Hochberg (FDR, 1995).
"""

from __future__ import annotations

import math
import random
import statistics


# ---------------------------------------------------------------------------
# Normal distribution helpers (standard library only, via math.erf)
# ---------------------------------------------------------------------------


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_sf_two_sided(z: float) -> float:
    """Two-sided p-value 2 * (1 - Phi(|z|)) for standard normal z-statistic."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via bisection to 1e-12 precision."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly in (0, 1)")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 1. Simpson's Paradox, UC Berkeley 1973, Back-door Adjustment & IPW
# ---------------------------------------------------------------------------


def verify_simpson_and_backdoor() -> dict[str, object]:
    """Verify UC Berkeley 1973 6-department data and back-door / IPW on a rollout table."""
    # Exact counts from Bickel, Hammel & O'Connell (Science, 1975) / R UCBAdmissions
    # Format: (dept, men_admit, men_reject, women_admit, women_reject)
    berkeley = [
        ("A", 512, 313, 89, 19),
        ("B", 353, 207, 17, 8),
        ("C", 120, 205, 202, 391),
        ("D", 138, 279, 131, 244),
        ("E", 53, 138, 94, 299),
        ("F", 22, 351, 24, 317),
    ]
    dept_rows = []
    tot_m_adm = tot_m_n = tot_w_adm = tot_w_n = 0
    for d, ma, mr, wa, wr in berkeley:
        mn, wn = ma + mr, wa + wr
        tot_m_adm += ma
        tot_m_n += mn
        tot_w_adm += wa
        tot_w_n += wn
        dept_rows.append(
            {
                "dept": d,
                "men_n": mn,
                "men_rate": ma / mn,
                "women_n": wn,
                "women_rate": wa / wn,
                "diff_w_minus_m": (wa / wn) - (ma / mn),
                "total_n": mn + wn,
            }
        )
    grand_n = tot_m_n + tot_w_n
    pooled_m = tot_m_adm / tot_m_n
    pooled_w = tot_w_adm / tot_w_n
    # Marginal department-weighted rates (holding department mix fixed at P(D))
    adj_m = sum(r["men_rate"] * (r["total_n"] / grand_n) for r in dept_rows)
    adj_w = sum(r["women_rate"] * (r["total_n"] / grand_n) for r in dept_rows)

    # Mechanism-constructed online canary rollout with confounder Z (traffic tier)
    # Z=0 (General, N=10000): e(0)=P(X=1|Z=0)=0.80, P(Y=1|X=0,Z=0)=0.10, P(Y=1|X=1,Z=0)=0.14
    # Z=1 (VIP,     N=10000): e(1)=P(X=1|Z=1)=0.20, P(Y=1|X=0,Z=1)=0.40, P(Y=1|X=1,Z=1)=0.44
    rollout = [
        {"tier": "General (Z=0)", "n0": 2000, "y0": 200, "n1": 8000, "y1": 1120},
        {"tier": "VIP (Z=1)", "n0": 8000, "y0": 3200, "n1": 2000, "y1": 880},
    ]
    total_n = sum(r["n0"] + r["n1"] for r in rollout)
    naive_x0 = sum(r["y0"] for r in rollout) / sum(r["n0"] for r in rollout)
    naive_x1 = sum(r["y1"] for r in rollout) / sum(r["n1"] for r in rollout)
    naive_diff = naive_x1 - naive_x0

    # Back-door adjustment: P(Y=1 | do(X=x)) = sum_z P(Y=1 | X=x, Z=z) * P(Z=z)
    do_x0 = 0.0
    do_x1 = 0.0
    for r in rollout:
        pz = (r["n0"] + r["n1"]) / total_n
        do_x0 += (r["y0"] / r["n0"]) * pz
        do_x1 += (r["y1"] / r["n1"]) * pz
    backdoor_ate = do_x1 - do_x0

    # Inverse Propensity Weighting (IPW) Horvitz-Thompson estimator on exact group counts
    ipw_sum_x1 = 0.0
    ipw_sum_x0 = 0.0
    for r in rollout:
        nz = r["n0"] + r["n1"]
        e_z = r["n1"] / nz  # propensity score P(X=1 | Z=z)
        ipw_sum_x1 += r["y1"] / e_z
        ipw_sum_x0 += r["y0"] / (1.0 - e_z)
    ipw_x1 = ipw_sum_x1 / total_n
    ipw_x0 = ipw_sum_x0 / total_n
    ipw_ate = ipw_x1 - ipw_x0

    assert abs(backdoor_ate - 0.04) < 1e-12
    assert abs(ipw_ate - 0.04) < 1e-12
    assert abs(naive_diff - (-0.14)) < 1e-12

    return {
        "berkeley_total_n": grand_n,
        "berkeley_men_n": tot_m_n,
        "berkeley_women_n": tot_w_n,
        "berkeley_pooled_men": pooled_m,
        "berkeley_pooled_women": pooled_w,
        "berkeley_pooled_diff_w_minus_m": pooled_w - pooled_m,
        "berkeley_adj_men": adj_m,
        "berkeley_adj_women": adj_w,
        "berkeley_adj_diff_w_minus_m": adj_w - adj_m,
        "berkeley_depts": dept_rows,
        "rollout_naive_x0": naive_x0,
        "rollout_naive_x1": naive_x1,
        "rollout_naive_diff": naive_diff,
        "rollout_do_x0": do_x0,
        "rollout_do_x1": do_x1,
        "rollout_backdoor_ate": backdoor_ate,
        "rollout_ipw_ate": ipw_ate,
    }


# ---------------------------------------------------------------------------
# 2. Berkson's Collider Bias (Conditioning on a Common Effect)
# ---------------------------------------------------------------------------


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    """Compute sample Pearson correlation coefficient between two equal-length sequences."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy)


def verify_berkson_collider_bias(n_samples: int = 20000, seed: int = 42) -> dict[str, object]:
    """Demonstrate spurious negative correlation when conditioning on collider C = I[A + B > tau]."""
    rng = random.Random(seed)
    a_vals = [rng.gauss(0.0, 1.0) for _ in range(n_samples)]
    b_vals = [rng.gauss(0.0, 1.0) for _ in range(n_samples)]
    r_full = pearson_corr(a_vals, b_vals)

    thresholds = [0.0, 0.5, 1.0, 1.5, 2.0]
    sweep = []
    for tau in thresholds:
        sel_a = [a for a, b in zip(a_vals, b_vals) if a + b > tau]
        sel_b = [b for a, b in zip(a_vals, b_vals) if a + b > tau]
        sweep.append(
            {
                "tau": tau,
                "selected_n": len(sel_a),
                "selected_frac": len(sel_a) / n_samples,
                "cond_corr": pearson_corr(sel_a, sel_b),
            }
        )

    assert abs(r_full) < 0.03
    assert sweep[3]["cond_corr"] < -0.40  # tau = 1.5 strongly negative
    return {"n_samples": n_samples, "full_corr": r_full, "sweep": sweep}


# ---------------------------------------------------------------------------
# 3. A/B Testing: Sequential Peeking, Sample Size MDE Curve, and CUPED
# ---------------------------------------------------------------------------


def verify_peeking_and_cuped(
    n_trials: int = 2000,
    max_days: int = 30,
    daily_per_arm: int = 100,
    alpha: float = 0.05,
    seed: int = 202612,
) -> dict[str, object]:
    """Simulate sequential peeking FPR inflation, MDE sample sizes, and CUPED reduction."""
    rng = random.Random(seed)
    z_crit = norm_ppf(1.0 - alpha / 2.0)  # 1.959964
    z_bonf_20 = norm_ppf(1.0 - (alpha / 20.0) / 2.0)  # 3.023341
    z_bonf_30 = norm_ppf(1.0 - (alpha / 30.0) / 2.0)  # 3.144028

    cum_fp_counts = [0] * max_days
    cum_fp_bonf20_day20 = 0
    cum_fp_bonf30_day30 = 0
    fixed_day20_fp = 0
    fixed_day30_fp = 0

    for _ in range(n_trials):
        s0 = s0_sq = 0.0
        s1 = s1_sq = 0.0
        ever_sig = False
        ever_bonf20 = False
        ever_bonf30 = False

        for d in range(1, max_days + 1):
            # Append daily_per_arm samples to each arm (A/A: both N(0, 1))
            for _ in range(daily_per_arm):
                x0 = rng.gauss(0.0, 1.0)
                x1 = rng.gauss(0.0, 1.0)
                s0 += x0
                s0_sq += x0 * x0
                s1 += x1
                s1_sq += x1 * x1

            n = d * daily_per_arm
            m0 = s0 / n
            m1 = s1 / n
            v0 = (s0_sq - n * m0 * m0) / (n - 1)
            v1 = (s1_sq - n * m1 * m1) / (n - 1)
            se = math.sqrt((v0 + v1) / n)
            z_stat = abs(m1 - m0) / se

            if z_stat > z_crit:
                ever_sig = True
            if d <= 20 and z_stat > z_bonf_20:
                ever_bonf20 = True
            if z_stat > z_bonf_30:
                ever_bonf30 = True

            if ever_sig:
                cum_fp_counts[d - 1] += 1
            if d == 20 and z_stat > z_crit:
                fixed_day20_fp += 1
            if d == 30 and z_stat > z_crit:
                fixed_day30_fp += 1

        if ever_bonf20:
            cum_fp_bonf20_day20 += 1
        if ever_bonf30:
            cum_fp_bonf30_day30 += 1

    cum_fpr = [c / n_trials for c in cum_fp_counts]

    # Sample-size MDE curve: n_per_arm = 2 * sigma^2 * (z_{1-alpha/2} + z_{1-beta})^2 / delta^2
    # Baseline conversion p0 = 0.10 => sigma^2 = 0.09; alpha=0.05, power=0.80
    p0 = 0.10
    sigma_sq = p0 * (1.0 - p0)
    z_beta = norm_ppf(0.80)  # 0.841621
    rho_cuped = 0.70
    cuped_factor = 1.0 - rho_cuped * rho_cuped  # 0.51
    mde_list = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050]
    mde_table = []
    for delta in mde_list:
        n_raw = math.ceil(2.0 * sigma_sq * ((z_crit + z_beta) ** 2) / (delta * delta))
        n_cuped = math.ceil(n_raw * cuped_factor)
        mde_table.append(
            {
                "delta": delta,
                "n_raw": n_raw,
                "n_cuped": n_cuped,
                "reduction_pct": (1.0 - n_cuped / n_raw) * 100.0,
            }
        )

    # CUPED empirical single-experiment & 1000-rep verification (rho = 0.70)
    rng_c = random.Random(202615)
    n_arm = 10000
    tau_true = 0.05
    xs_all, ys_all, ts_all = [], [], []
    noise_scale = math.sqrt(1.0 - rho_cuped * rho_cuped)
    for t in (0, 1):
        for _ in range(n_arm):
            x = rng_c.gauss(0.0, 1.0)
            y = rho_cuped * x + noise_scale * rng_c.gauss(0.0, 1.0) + (tau_true if t == 1 else 0.0)
            xs_all.append(x)
            ys_all.append(y)
            ts_all.append(t)

    mx = statistics.fmean(xs_all)
    my = statistics.fmean(ys_all)
    var_x = sum((x - mx) ** 2 for x in xs_all) / (len(xs_all) - 1)
    cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs_all, ys_all)) / (len(xs_all) - 1)
    theta_hat = cov_xy / var_x
    y_cuped = [y - theta_hat * (x - mx) for x, y in zip(xs_all, ys_all)]

    y0 = [y for y, t in zip(ys_all, ts_all) if t == 0]
    y1 = [y for y, t in zip(ys_all, ts_all) if t == 1]
    yc0 = [y for y, t in zip(y_cuped, ts_all) if t == 0]
    yc1 = [y for y, t in zip(y_cuped, ts_all) if t == 1]

    var_raw_pool = 0.5 * (statistics.variance(y0) + statistics.variance(y1))
    var_cuped_pool = 0.5 * (statistics.variance(yc0) + statistics.variance(yc1))
    diff_raw = statistics.fmean(y1) - statistics.fmean(y0)
    diff_cuped = statistics.fmean(yc1) - statistics.fmean(yc0)
    se_raw = math.sqrt((statistics.variance(y0) + statistics.variance(y1)) / n_arm)
    se_cuped = math.sqrt((statistics.variance(yc0) + statistics.variance(yc1)) / n_arm)

    # Power comparison across 1000 experiments with n=1000 per arm, true lift = 0.10, rho = 0.70
    power_reps = 1000
    n_pow = 1000
    lift_pow = 0.10
    raw_hits = 0
    cuped_hits = 0
    for _ in range(power_reps):
        x0s = [rng_c.gauss(0.0, 1.0) for _ in range(n_pow)]
        x1s = [rng_c.gauss(0.0, 1.0) for _ in range(n_pow)]
        y0s = [rho_cuped * x + noise_scale * rng_c.gauss(0.0, 1.0) for x in x0s]
        y1s = [rho_cuped * x + noise_scale * rng_c.gauss(0.0, 1.0) + lift_pow for x in x1s]
        z_r = abs(statistics.fmean(y1s) - statistics.fmean(y0s)) / math.sqrt(
            (statistics.variance(y0s) + statistics.variance(y1s)) / n_pow
        )
        if z_r > z_crit:
            raw_hits += 1
        xa = x0s + x1s
        ya = y0s + y1s
        mxa = statistics.fmean(xa)
        mya = statistics.fmean(ya)
        th = sum((x - mxa) * (y - mya) for x, y in zip(xa, ya)) / sum((x - mxa) ** 2 for x in xa)
        c0s = [y - th * (x - mxa) for x, y in zip(x0s, y0s)]
        c1s = [y - th * (x - mxa) for x, y in zip(x1s, y1s)]
        z_c = abs(statistics.fmean(c1s) - statistics.fmean(c0s)) / math.sqrt(
            (statistics.variance(c0s) + statistics.variance(c1s)) / n_pow
        )
        if z_c > z_crit:
            cuped_hits += 1

    return {
        "n_trials": n_trials,
        "z_crit": z_crit,
        "z_beta": z_beta,
        "z_bonf_20": z_bonf_20,
        "z_bonf_30": z_bonf_30,
        "cum_fpr": cum_fpr,
        "fixed_day20_fpr": fixed_day20_fp / n_trials,
        "fixed_day30_fpr": fixed_day30_fp / n_trials,
        "bonf20_day20_fpr": cum_fp_bonf20_day20 / n_trials,
        "bonf30_day30_fpr": cum_fp_bonf30_day30 / n_trials,
        "mde_table": mde_table,
        "cuped": {
            "rho": rho_cuped,
            "theoretical_var_ratio": cuped_factor,
            "theta_hat": theta_hat,
            "var_raw": var_raw_pool,
            "var_cuped": var_cuped_pool,
            "empirical_var_ratio": var_cuped_pool / var_raw_pool,
            "empirical_var_reduction_pct": (1.0 - var_cuped_pool / var_raw_pool) * 100.0,
            "diff_raw": diff_raw,
            "se_raw": se_raw,
            "z_raw": diff_raw / se_raw,
            "diff_cuped": diff_cuped,
            "se_cuped": se_cuped,
            "z_cuped": diff_cuped / se_cuped,
            "power_raw_n1000": raw_hits / power_reps,
            "power_cuped_n1000": cuped_hits / power_reps,
        },
    }


# ---------------------------------------------------------------------------
# 4. Multiple Testing: Uncorrected vs Bonferroni vs Benjamini-Hochberg FDR
# ---------------------------------------------------------------------------


def apply_bh_fdr(pvals: list[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg step-up procedure at FDR level q."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    k_star = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= (rank / m) * q:
            k_star = rank
    rejected = [False] * m
    for rank in range(k_star):
        rejected[order[rank]] = True
    return rejected


def verify_multiple_testing(
    m: int = 20,
    n_true: int = 5,
    n_reps: int = 2000,
    alpha: float = 0.05,
    seed: int = 202699,
) -> dict[str, object]:
    """Compare Uncorrected, Bonferroni, and BH-FDR on m=20 simultaneous tests."""
    # Signal z-mean = 2.90 for true signals (power ~ 0.82 at alpha=0.05, ~0.45 at Bonferroni 0.0025)
    signal_z = 2.90
    rng = random.Random(seed)

    # First run: concrete single-batch example for detailed table
    sample_items = []
    for i in range(m):
        is_alt = i < n_true
        z = rng.gauss(signal_z if is_alt else 0.0, 1.0)
        p = norm_sf_two_sided(z)
        sample_items.append({"id": f"H{i + 1:02d}", "is_alt": is_alt, "z": z, "p": p})

    pvals = [item["p"] for item in sample_items]
    bonf_thr = alpha / m
    bh_rej = apply_bh_fdr(pvals, q=alpha)
    order = sorted(range(m), key=lambda i: pvals[i])
    ranked_table = []
    for rank, idx in enumerate(order, start=1):
        it = sample_items[idx]
        ranked_table.append(
            {
                "rank": rank,
                "id": it["id"],
                "is_alt": it["is_alt"],
                "p": it["p"],
                "bh_thr": (rank / m) * alpha,
                "rej_raw": it["p"] <= alpha,
                "rej_bonf": it["p"] <= bonf_thr,
                "rej_bh": bh_rej[idx],
            }
        )

    # Monte Carlo over n_reps replications
    stats_acc = {
        name: {"fwer_hits": 0, "fdr_sum": 0.0, "tp_sum": 0, "fp_sum": 0}
        for name in ("uncorrected", "bonferroni", "bh_fdr")
    }
    for _ in range(n_reps):
        ps = []
        alts = []
        for i in range(m):
            is_alt = i < n_true
            alts.append(is_alt)
            z = rng.gauss(signal_z if is_alt else 0.0, 1.0)
            ps.append(norm_sf_two_sided(z))

        decisions = {
            "uncorrected": [p <= alpha for p in ps],
            "bonferroni": [p <= bonf_thr for p in ps],
            "bh_fdr": apply_bh_fdr(ps, q=alpha),
        }
        for name, dec in decisions.items():
            tp = sum(1 for d, a in zip(dec, alts) if d and a)
            fp = sum(1 for d, a in zip(dec, alts) if d and not a)
            r_tot = tp + fp
            stats_acc[name]["tp_sum"] += tp
            stats_acc[name]["fp_sum"] += fp
            if fp > 0:
                stats_acc[name]["fwer_hits"] += 1
            stats_acc[name]["fdr_sum"] += (fp / r_tot) if r_tot > 0 else 0.0

    summary = {}
    for name, acc in stats_acc.items():
        summary[name] = {
            "fwer": acc["fwer_hits"] / n_reps,
            "fdr": acc["fdr_sum"] / n_reps,
            "power": acc["tp_sum"] / (n_reps * n_true),
            "avg_fp": acc["fp_sum"] / n_reps,
        }

    return {
        "m": m,
        "n_true": n_true,
        "bonf_thr": bonf_thr,
        "ranked_table": ranked_table,
        "mc_summary": summary,
    }


def main() -> None:
    print("=== 1. Simpson's Paradox, UC Berkeley 1973, Back-door & IPW ===")
    r1 = verify_simpson_and_backdoor()
    print(
        f"UC Berkeley 6 depts (N={r1['berkeley_total_n']}): "
        f"Men {r1['berkeley_pooled_men']:.4%} ({r1['berkeley_men_n']}), "
        f"Women {r1['berkeley_pooled_women']:.4%} ({r1['berkeley_women_n']}), "
        f"Pooled diff (W-M) = {r1['berkeley_pooled_diff_w_minus_m']*100:+.2f} pp"
    )
    print(
        f"UC Berkeley dept-weighted (fixed P(D)): "
        f"Men {r1['berkeley_adj_men']:.4%}, Women {r1['berkeley_adj_women']:.4%}, "
        f"Adjusted diff (W-M) = {r1['berkeley_adj_diff_w_minus_m']*100:+.2f} pp"
    )
    for d in r1["berkeley_depts"]:
        print(
            f"  Dept {d['dept']}: Men {d['men_rate']:.2%} (n={d['men_n']}), "
            f"Women {d['women_rate']:.2%} (n={d['women_n']}), "
            f"W-M = {d['diff_w_minus_m']*100:+.2f} pp"
        )
    print(
        f"Canary Rollout: Naive X=0 {r1['rollout_naive_x0']:.2%}, X=1 {r1['rollout_naive_x1']:.2%}, "
        f"Naive diff = {r1['rollout_naive_diff']*100:+.2f} pp"
    )
    print(
        f"Canary Rollout: Back-door do(X=0) {r1['rollout_do_x0']:.2%}, do(X=1) {r1['rollout_do_x1']:.2%}, "
        f"Back-door ATE = {r1['rollout_backdoor_ate']*100:+.2f} pp, IPW ATE = {r1['rollout_ipw_ate']*100:+.2f} pp"
    )

    print("\n=== 2. Berkson Collider Bias (N=20,000) ===")
    r2 = verify_berkson_collider_bias()
    print(f"Unconditional Pearson r(A, B) = {r2['full_corr']:+.4f}")
    for row in r2["sweep"]:
        print(
            f"  tau={row['tau']:.1f}: selected={row['selected_n']:5d} "
            f"({row['selected_frac']*100:5.2f}%), r(A,B|A+B>tau) = {row['cond_corr']:+.4f}"
        )

    print("\n=== 3. A/B Peeking, MDE Sample Size & CUPED ===")
    r3 = verify_peeking_and_cuped()
    print(
        f"z_crit(0.05)={r3['z_crit']:.4f}, z_beta(0.80)={r3['z_beta']:.4f}, "
        f"z_bonf(20)={r3['z_bonf_20']:.4f}, z_bonf(30)={r3['z_bonf_30']:.4f}"
    )
    for day in (1, 2, 3, 5, 7, 10, 14, 15, 20, 25, 30):
        print(f"  Day {day:2d} cumulative peeking FPR = {r3['cum_fpr'][day - 1]*100:5.2f}%")
    print(
        f"Fixed-horizon FPR: Day 20 = {r3['fixed_day20_fpr']*100:.2f}%, "
        f"Day 30 = {r3['fixed_day30_fpr']*100:.2f}%"
    )
    print(
        f"Bonferroni-adjusted peeking FPR: 20 looks = {r3['bonf20_day20_fpr']*100:.2f}%, "
        f"30 looks = {r3['bonf30_day30_fpr']*100:.2f}%"
    )
    print("MDE per-arm sample size (p0=0.10, alpha=0.05, power=0.80, CUPED rho=0.70):")
    for row in r3["mde_table"]:
        print(
            f"  delta={row['delta']*100:4.1f} pp: n_raw={row['n_raw']:6d}, "
            f"n_cuped={row['n_cuped']:6d} (-{row['reduction_pct']:.1f}%)"
        )
    c = r3["cuped"]
    print(
        f"CUPED single run (n=10000/arm, rho={c['rho']}, true tau=0.05): "
        f"theta_hat={c['theta_hat']:.4f}, var_raw={c['var_raw']:.4f}, var_cuped={c['var_cuped']:.4f} "
        f"(ratio={c['empirical_var_ratio']:.4f}, reduction={c['empirical_var_reduction_pct']:.2f}%)"
    )
    print(
        f"  Raw: diff={c['diff_raw']:+.4f}, SE={c['se_raw']:.4f}, z={c['z_raw']:.2f} | "
        f"CUPED: diff={c['diff_cuped']:+.4f}, SE={c['se_cuped']:.4f}, z={c['z_cuped']:.2f}"
    )
    print(
        f"  1000-rep Power (n=1000/arm, lift=0.10): Raw={c['power_raw_n1000']*100:.1f}%, "
        f"CUPED={c['power_cuped_n1000']*100:.1f}%"
    )

    print("\n=== 4. Multiple Testing: Uncorrected vs Bonferroni vs BH-FDR (m=20, 5 true) ===")
    r4 = verify_multiple_testing()
    print(f"Bonferroni threshold = {r4['bonf_thr']:.4f}")
    for row in r4["ranked_table"][:10]:
        tag = "TRUE" if row["is_alt"] else "NULL"
        print(
            f"  rank={row['rank']:2d} {row['id']} ({tag}): p={row['p']:.5f}, "
            f"BH_thr={row['bh_thr']:.4f} | Raw={row['rej_raw']} Bonf={row['rej_bonf']} BH={row['rej_bh']}"
        )
    print("2000-rep Monte Carlo Summary (m=20, 5 true signals, 15 nulls):")
    for name, s in r4["mc_summary"].items():
        print(
            f"  {name:12s}: FWER={s['fwer']*100:5.2f}%, FDR={s['fdr']*100:5.2f}%, "
            f"Power={s['power']*100:5.2f}%, AvgFP={s['avg_fp']:.2f}"
        )


if __name__ == "__main__":
    main()
