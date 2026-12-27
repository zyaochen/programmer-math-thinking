#!/usr/bin/env python3
"""MATH-20 numerical verification suite (Python standard library only).

Verifies all formulas, identities, and numbers cited in:
  book/20-llm-post-training-rlhf-dpo-and-grpo.md
and its figures:
  figures/20-llm-post-training-rlhf-dpo-and-grpo/01..06.json

Experiments:
  1. Closed-form KL-regularized optimal policy & Goodhart / Reward Hacking Pareto frontier
  2. PPO clipped surrogate objective, GAE(lambda) bias-variance, & Schulman k1/k2/k3 KL estimators
  3. DPO partition-function cancellation identity & adaptive gradient weights
  4. GRPO group-relative advantage zero-variance collapse & variance shrinkage (RLVR)
  5. Best-of-N analytical KL (continuous limit vs Beirami discrete upper bound), expected max reward, & PUCT
"""

from __future__ import annotations

import math
import random
import statistics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def kl_discrete(p: list[float], q: list[float]) -> float:
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total += pi * math.log(pi / qi)
    return total


# ---------------------------------------------------------------------------
# Shared 20-response discrete pool for Experiments 1, 3, 5
# ---------------------------------------------------------------------------


def build_response_pool() -> tuple[list[float], list[float], list[float]]:
    """Construct a deterministic 20-response pool (pi_ref, r_true, r_proxy).

    Responses 0..17 have well-calibrated proxy rewards (proxy = true + small noise).
    Responses 18..19 are rare under pi_ref (total mass 1.0%) but exploit reward-model
    blind spots (high proxy reward, negative true reward) — Goodhart overoptimization.
    """
    raw_weights = [
        0.160, 0.135, 0.115, 0.095, 0.080,
        0.070, 0.060, 0.052, 0.045, 0.038,
        0.032, 0.027, 0.022, 0.018, 0.014,
        0.011, 0.009, 0.007, 0.006, 0.004,
    ]
    s = sum(raw_weights)
    pi_ref = [w / s for w in raw_weights]

    # True quality scores (aligned with human ground truth; peak at index 13 with pi_ref=0.018)
    r_true = [
        0.10, 0.35, 0.55, 0.80, 1.05,
        1.25, 1.45, 1.65, 1.85, 2.00,
        2.15, 2.25, 2.35, 2.40, 2.20,
        1.90, 1.40, 0.80, -0.60, -1.20,
    ]
    # Proxy RM scores: accurate on typical responses, inflated on rare hacking outliers
    proxy_bias = [
        0.02, -0.03, 0.04, -0.02, 0.03,
        -0.04, 0.02, 0.05, -0.03, 0.04,
        -0.02, 0.03, 0.05, 0.02, -0.05,
        0.10, 0.25, 0.45, 3.55, 4.70,
    ]
    r_proxy = [rt + b for rt, b in zip(r_true, proxy_bias)]
    return pi_ref, r_true, r_proxy


def boltzmann_policy(
    pi_ref: list[float], rewards: list[float], beta: float
) -> tuple[list[float], float]:
    """Closed-form solution pi*(y) = pi_ref(y) * exp(r(y)/beta) / Z(beta)."""
    scaled = [r / beta for r in rewards]
    m = max(scaled)
    unnorm = [p * math.exp(s - m) for p, s in zip(pi_ref, scaled)]
    z_shifted = sum(unnorm)
    pi_star = [u / z_shifted for u in unnorm]
    log_z = m + math.log(z_shifted)
    return pi_star, log_z


# ---------------------------------------------------------------------------
# Experiment 1: Closed-form KL Optimal Policy & Reward Hacking Pareto Frontier
# ---------------------------------------------------------------------------


def experiment_kl_closed_form_and_reward_hacking() -> dict:
    """Scan beta in [0.02, 2.0] and verify free-energy identity & Goodhart peak."""
    pi_ref, r_true, r_proxy = build_response_pool()
    betas = [2.00, 1.20, 0.80, 0.50, 0.35, 0.25, 0.20, 0.15, 0.10, 0.05, 0.02]

    ref_proxy = sum(p * r for p, r in zip(pi_ref, r_proxy))
    ref_true = sum(p * r for p, r in zip(pi_ref, r_true))

    rows = []
    max_free_energy_err = 0.0
    for beta in betas:
        pi_star, log_z = boltzmann_policy(pi_ref, r_proxy, beta)
        e_proxy = sum(p * r for p, r in zip(pi_star, r_proxy))
        e_true = sum(p * r for p, r in zip(pi_star, r_true))
        kl = kl_discrete(pi_star, pi_ref)
        obj = e_proxy - beta * kl
        free_energy = beta * log_z
        err = abs(obj - free_energy)
        max_free_energy_err = max(max_free_energy_err, err)
        hack_mass = pi_star[18] + pi_star[19]
        rows.append(
            {
                "beta": beta,
                "kl": kl,
                "e_proxy": e_proxy,
                "e_true": e_true,
                "obj": obj,
                "hack_mass": hack_mass,
                "err": err,
            }
        )

    # Fine scan to locate exact true-reward peak
    best_true = -1e9
    best_beta = 0.0
    best_kl = 0.0
    best_proxy = 0.0
    best_hack = 0.0
    for i in range(20, 2001):
        b = i / 1000.0
        ps, _ = boltzmann_policy(pi_ref, r_proxy, b)
        et = sum(p * r for p, r in zip(ps, r_true))
        if et > best_true:
            best_true = et
            best_beta = b
            best_kl = kl_discrete(ps, pi_ref)
            best_proxy = sum(p * r for p, r in zip(ps, r_proxy))
            best_hack = ps[18] + ps[19]

    return {
        "ref_proxy": ref_proxy,
        "ref_true": ref_true,
        "rows": rows,
        "max_free_energy_err": max_free_energy_err,
        "peak": {
            "beta": best_beta,
            "kl": best_kl,
            "e_true": best_true,
            "e_proxy": best_proxy,
            "hack_mass": best_hack,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 2: PPO Clip Surrogate, GAE(lambda), & Schulman k1/k2/k3 KL
# ---------------------------------------------------------------------------


def ppo_clip(r: float, adv: float, eps: float = 0.2) -> float:
    r_clipped = min(max(r, 1.0 - eps), 1.0 + eps)
    return min(r * adv, r_clipped * adv)


def experiment_ppo_clip_and_kl_estimators() -> dict:
    """Verify PPO Clip piecewise slope, GAE(lambda) bias-variance, & Schulman k3 KL."""
    eps = 0.2
    ratios = [0.50, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.50]
    clip_table = []
    for r in ratios:
        l_pos = ppo_clip(r, +1.0, eps)
        l_neg = ppo_clip(r, -1.0, eps)
        slope_pos = 1.0 if r < 1.0 + eps else 0.0
        slope_neg = 0.0 if r < 1.0 - eps else -1.0
        clip_table.append(
            {
                "r": r,
                "l_pos": l_pos,
                "slope_pos": slope_pos,
                "l_neg": l_neg,
                "slope_neg": slope_neg,
            }
        )

    # GAE(lambda) exact analytical bias-variance tradeoff + MC verification
    # Episode length H=15, gamma=0.95, step rewards r_t ~ N(0, 1) i.i.d. (so true V(s_t)=0, true A_0=0)
    # Biased Critic: V_hat(s_0)=0, V_hat(s_t)=+1.20 for 1 <= t < H, V_hat(s_H)=0
    gamma = 0.95
    horizon = 15
    critic_bias = 1.20
    lambdas = [0.00, 0.50, 0.80, 0.95, 1.00]
    rng_gae = random.Random(2026)
    n_episodes = 20000
    gae_rows = []
    for lam in lambdas:
        # Exact analytical bias and variance of GAE at t=0:
        # A_hat_0 = sum_{t=0}^{H-1} (gamma*lam)^t * (r_t + gamma*V_hat(s_{t+1}) - V_hat(s_t))
        v_hat = [0.0] + [critic_bias] * (horizon - 1) + [0.0]
        exact_bias = sum(
            ((gamma * lam) ** t) * (gamma * v_hat[t + 1] - v_hat[t])
            for t in range(horizon)
        )
        exact_var = sum(((gamma * lam) ** (2 * t)) for t in range(horizon))
        exact_mse = exact_bias**2 + exact_var

        # MC cross-check
        ests = []
        for _ in range(n_episodes):
            rews = [rng_gae.gauss(0.0, 1.0) for _ in range(horizon)]
            gae = 0.0
            for t in reversed(range(horizon)):
                delta = rews[t] + gamma * v_hat[t + 1] - v_hat[t]
                gae = delta + gamma * lam * gae
            ests.append(gae)
        gae_rows.append(
            {
                "lam": lam,
                "exact_bias": exact_bias,
                "mc_bias": statistics.mean(ests),
                "exact_var": exact_var,
                "mc_var": statistics.variance(ests),
                "exact_mse": exact_mse,
            }
        )

    # Schulman k1, k2, k3 KL estimators in two regimes:
    # Regime A (Trust-region local shift, equal variance): q = N(0.2, 1^2), p = N(0, 1^2) -> exact KL = 0.0200
    # Regime B (Variance mismatch, p wider than q): q = N(0.3, 0.8^2), p = N(0, 1^2) -> exact KL = 0.088144
    def eval_kl_regime(mu_q: float, sig_q: float, mu_p: float, sig_p: float, seed: int) -> dict:
        exact_kl = (
            math.log(sig_p / sig_q)
            + (sig_q**2 + (mu_q - mu_p) ** 2) / (2.0 * sig_p**2)
            - 0.5
        )
        rng = random.Random(seed)
        n_samples = 50000
        k1_vals, k2_vals, k3_vals = [], [], []
        neg_k1 = 0
        neg_k3 = 0
        for _ in range(n_samples):
            x = rng.gauss(mu_q, sig_q)
            log_q = -0.5 * math.log(2.0 * math.pi * sig_q**2) - 0.5 * ((x - mu_q) / sig_q) ** 2
            log_p = -0.5 * math.log(2.0 * math.pi * sig_p**2) - 0.5 * ((x - mu_p) / sig_p) ** 2
            log_r = log_p - log_q  # log(pi_ref / pi_theta)
            r = math.exp(log_r)
            k1 = -log_r  # log(pi_theta / pi_ref)
            k2 = 0.5 * (log_r**2)
            k3 = (r - 1.0) - log_r  # pi_ref/pi_theta - log(pi_ref/pi_theta) - 1 >= 0
            if k1 < 0.0:
                neg_k1 += 1
            if k3 < -1e-15:
                neg_k3 += 1
            k1_vals.append(k1)
            k2_vals.append(k2)
            k3_vals.append(k3)
        return {
            "exact_kl": exact_kl,
            "k1": {
                "mean": statistics.mean(k1_vals),
                "var": statistics.variance(k1_vals),
                "std": statistics.stdev(k1_vals),
                "neg_rate": neg_k1 / n_samples,
            },
            "k2": {
                "mean": statistics.mean(k2_vals),
                "var": statistics.variance(k2_vals),
                "std": statistics.stdev(k2_vals),
                "bias": statistics.mean(k2_vals) - exact_kl,
            },
            "k3": {
                "mean": statistics.mean(k3_vals),
                "var": statistics.variance(k3_vals),
                "std": statistics.stdev(k3_vals),
                "neg_rate": neg_k3 / n_samples,
            },
        }

    kl_local = eval_kl_regime(0.20, 1.00, 0.00, 1.00, seed=2026)
    kl_tail = eval_kl_regime(0.30, 0.80, 0.00, 1.00, seed=2027)

    return {
        "clip_table": clip_table,
        "gae_rows": gae_rows,
        "kl_local": kl_local,
        "kl_tail": kl_tail,
    }


# ---------------------------------------------------------------------------
# Experiment 3: DPO Partition-Function Cancellation & Gradient Weights
# ---------------------------------------------------------------------------


def experiment_dpo_identity_and_gradient_weights() -> dict:
    """Verify Z(x) cancellation to machine precision and adaptive DPO gradient weights."""
    pi_ref, _, r_proxy = build_response_pool()
    beta = 0.25
    pi_star, log_z = boltzmann_policy(pi_ref, r_proxy, beta)

    # Implicit reward r_tilde(y) = beta * log(pi*(y)/pi_ref(y)) = r(y) - beta * log Z(x)
    r_tilde = [beta * math.log(ps / pr) for ps, pr in zip(pi_star, pi_ref)]

    max_diff_err = 0.0
    max_bt_err = 0.0
    n = len(pi_ref)
    for i in range(n):
        for j in range(n):
            true_diff = r_proxy[i] - r_proxy[j]
            dpo_diff = r_tilde[i] - r_tilde[j]
            max_diff_err = max(max_diff_err, abs(dpo_diff - true_diff))
            bt_true = sigmoid(true_diff)
            bt_dpo = sigmoid(dpo_diff)
            max_bt_err = max(max_bt_err, abs(bt_dpo - bt_true))

    margins = [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0]
    weight_rows = []
    for delta in margins:
        loss = -math.log(sigmoid(delta))
        grad_weight = sigmoid(-delta)
        weight_rows.append(
            {
                "margin": delta,
                "p_win": sigmoid(delta),
                "loss": loss,
                "grad_weight": grad_weight,
            }
        )

    return {
        "beta": beta,
        "beta_log_z": beta * log_z,
        "max_diff_err": max_diff_err,
        "max_bt_err": max_bt_err,
        "weight_rows": weight_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 4: GRPO Group-Relative Advantage & Zero-Variance Collapse (RLVR)
# ---------------------------------------------------------------------------


def experiment_grpo_group_relative_advantage() -> dict:
    """Analyze GRPO group normalization under binary verifiable rewards r in {0, 1}."""
    ps = [0.10, 0.30, 0.50, 0.80]
    group_sizes = [2, 4, 8, 16, 64]

    zero_var_table = {}
    for p in ps:
        zero_var_table[p] = {g: (p**g) + ((1.0 - p) ** g) for g in group_sizes}

    rng = random.Random(2026)
    p_eval = 0.30
    std_true = math.sqrt(p_eval * (1.0 - p_eval))
    n_trials = 20000
    eval_rows = []
    for g in group_sizes:
        zero_count = 0
        sq_errs = []
        sq_errs_nonzero = []
        for _ in range(n_trials):
            rewards = [1.0 if rng.random() < p_eval else 0.0 for _ in range(g)]
            mean_r = sum(rewards) / g
            var_r = sum((r - mean_r) ** 2 for r in rewards) / g
            a_true = (rewards[0] - p_eval) / std_true
            if var_r < 1e-12:
                zero_count += 1
                a_hat = 0.0
                sq_errs.append((a_hat - a_true) ** 2)
            else:
                a_hat = (rewards[0] - mean_r) / math.sqrt(var_r)
                se = (a_hat - a_true) ** 2
                sq_errs.append(se)
                sq_errs_nonzero.append(se)
        eval_rows.append(
            {
                "G": g,
                "zero_exact": (p_eval**g) + ((1.0 - p_eval) ** g),
                "zero_mc": zero_count / n_trials,
                "rmse_all": math.sqrt(statistics.mean(sq_errs)),
                "rmse_nonzero": math.sqrt(statistics.mean(sq_errs_nonzero)),
            }
        )

    return {
        "ps": ps,
        "group_sizes": group_sizes,
        "zero_var_table": zero_var_table,
        "p_eval": p_eval,
        "eval_rows": eval_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 5: Best-of-N Analytical KL, Discrete Upper Bound, & PUCT
# ---------------------------------------------------------------------------


def exact_expected_max_normal(n: int, steps: int = 4000) -> float:
    """Numerical quadrature (midpoint rule on [-8, 8]) of E[max_{i=1..n} Z_i]."""
    lo, hi = -8.0, 8.0
    h = (hi - lo) / steps
    total = 0.0
    for i in range(steps):
        x = lo + (i + 0.5) * h
        cdf = normal_cdf(x)
        pdf = normal_pdf(x)
        total += x * n * (cdf ** (n - 1)) * pdf * h
    return total


def discrete_bon_kl(pi_ref: list[float], scores: list[float], n: int) -> tuple[float, float]:
    """Exact discrete Best-of-N distribution & KL on a finite response pool."""
    order = sorted(range(len(pi_ref)), key=lambda i: scores[i])
    cdf_prev = 0.0
    pi_bon = [0.0] * len(pi_ref)
    for idx in order:
        cdf_curr = cdf_prev + pi_ref[idx]
        pi_bon[idx] = (cdf_curr**n) - (cdf_prev**n)
        cdf_prev = cdf_curr
    kl = kl_discrete(pi_bon, pi_ref)
    e_score = sum(p * s for p, s in zip(pi_bon, scores))
    return kl, e_score


def experiment_best_of_n_and_test_time_scaling() -> dict:
    """Verify Best-of-N continuous KL, MC cross-check, Beirami discrete upper bound, & PUCT."""
    ns = [1, 2, 4, 8, 16, 32, 64]
    rng = random.Random(2026)
    n_trials = 20000

    pi_ref, r_true, _ = build_response_pool()
    disc_scores = [r + 1e-6 * i for i, r in enumerate(r_true)]
    # Saturated ceiling of discrete KL = -ln(pi_ref(best)) = -ln(0.018) = 4.0174
    kl_disc_ceiling = -math.log(pi_ref[13])

    rows = []
    for n in ns:
        kl_formula = math.log(n) - (n - 1.0) / n
        win_rate_bound = n / (n + 1.0)
        e_max_quad = exact_expected_max_normal(n)

        max_samples = []
        kl_samples = []
        for _ in range(n_trials):
            m = max(rng.gauss(0.0, 1.0) for _ in range(n))
            max_samples.append(m)
            u = max(normal_cdf(m), 1e-300)
            kl_samples.append(math.log(n) + (n - 1) * math.log(u))

        kl_disc, e_disc = discrete_bon_kl(pi_ref, disc_scores, n)
        rows.append(
            {
                "N": n,
                "kl_formula": kl_formula,
                "kl_mc": statistics.mean(kl_samples),
                "kl_discrete_20": kl_disc,
                "e_max_quad": e_max_quad,
                "e_max_mc": statistics.mean(max_samples),
                "win_rate_bound": win_rate_bound,
                "e_disc_true": e_disc,
            }
        )

    # Extra high-N check (N=256) to highlight Beirami discrete gap vividly
    kl_256_formula = math.log(256) - 255.0 / 256.0
    kl_256_disc, _ = discrete_bon_kl(pi_ref, disc_scores, 256)

    # PUCT scoring example (AlphaZero / PRM-guided MCTS)
    c_puct = 1.5
    n_parent = 16
    candidates = [
        {"step": "分支 A（高访问/中等PRM）", "Q": 0.72, "P": 0.50, "N": 10},
        {"step": "分支 B（低访问/高PRM先验）", "Q": 0.65, "P": 0.35, "N": 2},
        {"step": "分支 C（未访问/低先验）", "Q": 0.00, "P": 0.15, "N": 0},
    ]
    for c in candidates:
        u_bonus = c_puct * c["P"] * math.sqrt(n_parent) / (1.0 + c["N"])
        c["U"] = u_bonus
        c["PUCT"] = c["Q"] + u_bonus

    return {
        "rows": rows,
        "kl_disc_ceiling": kl_disc_ceiling,
        "kl_256_formula": kl_256_formula,
        "kl_256_disc": kl_256_disc,
        "puct": {"c_puct": c_puct, "n_parent": n_parent, "candidates": candidates},
    }


def main() -> None:
    print("=" * 78)
    print("MATH-20 Numerical Verification Suite")
    print("=" * 78)

    e1 = experiment_kl_closed_form_and_reward_hacking()
    print("\n[Exp 1] Closed-form Boltzmann Policy & Goodhart / Reward Hacking")
    print(f"  Reference policy: E[r_proxy] = {e1['ref_proxy']:.4f}, E[r_true] = {e1['ref_true']:.4f}")
    print(f"  Max free-energy identity residual |J(pi*) - beta*ln Z|: {e1['max_free_energy_err']:.3e}")
    print(
        f"  Exact true-reward peak: beta* = {e1['peak']['beta']:.3f}, "
        f"KL = {e1['peak']['kl']:.4f} nats, E[r_true] = {e1['peak']['e_true']:.4f}, "
        f"E[r_proxy] = {e1['peak']['e_proxy']:.4f}, HackMass = {e1['peak']['hack_mass']*100:.2f}%"
    )
    print("  beta   |   KL(nats) | E[r_proxy] |  E[r_true] | HackMass")
    for row in e1["rows"]:
        print(
            f"  {row['beta']:6.2f} | {row['kl']:10.4f} | {row['e_proxy']:10.4f} | "
            f"{row['e_true']:10.4f} | {row['hack_mass']*100:6.2f}%"
        )

    e2 = experiment_ppo_clip_and_kl_estimators()
    print("\n[Exp 2A] PPO Clip Surrogate Objective (eps = 0.2)")
    print("  ratio r | L_clip(A=+1) | slope(+1) | L_clip(A=-1) | slope(-1)")
    for row in e2["clip_table"]:
        print(
            f"  {row['r']:7.2f} | {row['l_pos']:12.2f} | {row['slope_pos']:9.1f} | "
            f"{row['l_neg']:12.2f} | {row['slope_neg']:9.1f}"
        )

    print("\n[Exp 2B] GAE(lambda) Bias-Variance Tradeoff (H=15, gamma=0.95, critic_bias=+1.20)")
    print("  lambda | ExactBias | MC_Bias | ExactVar |  MC_Var | ExactMSE")
    for row in e2["gae_rows"]:
        print(
            f"  {row['lam']:6.2f} | {row['exact_bias']:9.4f} | {row['mc_bias']:7.4f} | "
            f"{row['exact_var']:8.4f} | {row['mc_var']:7.4f} | {row['exact_mse']:8.4f}"
        )

    for label, ks in [
        ("Regime A: Trust-region shift q=N(0.2,1^2), p=N(0,1^2)", e2["kl_local"]),
        ("Regime B: Variance mismatch q=N(0.3,0.8^2), p=N(0,1^2)", e2["kl_tail"]),
    ]:
        print(f"\n[Exp 2C] Schulman KL Estimators — {label} (50,000 samples)")
        print(f"  Exact KL(q || p) = {ks['exact_kl']:.6f} nats")
        print(
            f"  k1 = -log r       : mean={ks['k1']['mean']:.5f}, var={ks['k1']['var']:.5f}, "
            f"neg_rate={ks['k1']['neg_rate']*100:.2f}%"
        )
        print(
            f"  k2 = 0.5(log r)^2 : mean={ks['k2']['mean']:.5f}, var={ks['k2']['var']:.5f}, "
            f"bias={ks['k2']['bias']:+.5f}"
        )
        print(
            f"  k3 = (r-1)-log r  : mean={ks['k3']['mean']:.5f}, var={ks['k3']['var']:.5f}, "
            f"neg_rate={ks['k3']['neg_rate']*100:.2f}% "
            f"(var ratio k1/k3: {ks['k1']['var']/ks['k3']['var']:.2f}x)"
        )

    e3 = experiment_dpo_identity_and_gradient_weights()
    print("\n[Exp 3] DPO Partition-Function Cancellation & Gradient Weights")
    print(f"  beta = {e3['beta']}, beta * ln Z(x) = {e3['beta_log_z']:.6f}")
    print(f"  Max reward-difference residual across 400 pairs: {e3['max_diff_err']:.3e}")
    print(f"  Max Bradley-Terry probability residual:          {e3['max_bt_err']:.3e}")
    print("  margin(r_w-r_l) | P(w>l) | DPO Loss | GradWeight sigma(r_l-r_w)")
    for row in e3["weight_rows"]:
        print(
            f"  {row['margin']:+15.2f} | {row['p_win']:6.4f} | {row['loss']:8.4f} | {row['grad_weight']:10.4f}"
        )

    e4 = experiment_grpo_group_relative_advantage()
    print("\n[Exp 4] GRPO Group-Relative Advantage (Binary Verifiable Reward RLVR)")
    print("  Zero-variance collapse probability p^G + (1-p)^G:")
    header = "    p  | " + " | ".join(f"G={g:2d}    " for g in e4["group_sizes"])
    print(header)
    for p in e4["ps"]:
        vals = " | ".join(f"{e4['zero_var_table'][p][g]*100:6.2f}%" for g in e4["group_sizes"])
        print(f"  {p:4.2f} | {vals}")

    print(f"\n  Advantage estimation RMSE at p={e4['p_eval']:.2f} (20,000 groups):")
    print("   G | ZeroExact |  ZeroMC | RMSE(all) | RMSE(non-zero groups)")
    for row in e4["eval_rows"]:
        print(
            f"  {row['G']:2d} | {row['zero_exact']*100:8.2f}% | {row['zero_mc']*100:6.2f}% | "
            f"{row['rmse_all']:9.4f} | {row['rmse_nonzero']:9.4f}"
        )

    e5 = experiment_best_of_n_and_test_time_scaling()
    print("\n[Exp 5] Best-of-N Continuous KL vs MC vs Discrete 20-Pool Upper Bound")
    print(f"  Discrete 20-pool asymptotic KL ceiling -ln(pi_ref(best)): {e5['kl_disc_ceiling']:.4f} nats")
    print(f"  At N=256: continuous upper bound = {e5['kl_256_formula']:.4f}, discrete KL = {e5['kl_256_disc']:.4f} nats")
    print("   N | KL_formula |   KL_MC | KL_disc20 | E[max Z] | E[max]_MC | WinBound")
    for row in e5["rows"]:
        print(
            f"  {row['N']:2d} | {row['kl_formula']:10.4f} | {row['kl_mc']:7.4f} | "
            f"{row['kl_discrete_20']:9.4f} | {row['e_max_quad']:8.4f} | "
            f"{row['e_max_mc']:9.4f} | {row['win_rate_bound']*100:6.2f}%"
        )

    print("\n  PUCT Step Selection (c_puct=1.5, N_parent=16):")
    for c in e5["puct"]["candidates"]:
        print(
            f"  {c['step']}: Q={c['Q']:.2f}, P={c['P']:.2f}, N={c['N']:2d} "
            f"-> U={c['U']:.4f}, PUCT={c['PUCT']:.4f}"
        )


if __name__ == "__main__":
    main()
