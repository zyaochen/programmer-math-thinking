#!/usr/bin/env python3
"""MATH-16 numerical verification script (Python standard library only).

Covers four reproducible experiments for Chapter 16 (Multi-Armed Bandits & Online Learning):
  1. 5-arm Bernoulli stochastic bandit (T=5000, 30 seeds, plus T=20000 long-horizon check):
     fixed eps-greedy (0.10), decaying eps-greedy (min(1, 5/t)), UCB1, Beta(1,1)
     Thompson Sampling, and exact Lai-Robbins KL asymptotic lower bound, plus
     Beta posterior snapshots for early vs converged stages.
  2. Hoeffding confidence radius shrinkage table & UCB1 index overtake demonstration.
  3. 4-arm oblivious adversarial reward-flip environment (T=4000, 20 seeds):
     UCB1 lock-in vs Auer et al. (2002) EXP3 minimax-guaranteed recovery.
  4. 2D contextual bandit LinUCB (closed-form 2x2 ridge inverse, T=3000, 20 seeds)
     vs context-free UCB1 on heterogeneous user segments.
"""

from __future__ import annotations

import math
import random
import statistics


def bernoulli_kl(p: float, q: float) -> float:
    """Exact KL divergence D_KL(Bern(p) || Bern(q)) in nats."""
    if p == q:
        return 0.0
    if q <= 0.0 or q >= 1.0:
        return float("inf")
    val = 0.0
    if p > 0.0:
        val += p * math.log(p / q)
    if p < 1.0:
        val += (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return val


def lai_robbins_benchmark(means: list[float], horizon: int) -> dict:
    """Compute exact Lai-Robbins asymptotic lower bound slope and T-step benchmark.

    Formula:
      C_LR = sum_{a: Delta_a > 0} Delta_a / D_KL(mu_a || mu*)
      Asymptotic baseline at horizon T: C_LR * ln(T)
    """
    mu_star = max(means)
    rows = []
    slope = 0.0
    for idx, mu in enumerate(means):
        delta = mu_star - mu
        if delta > 0.0:
            kl = bernoulli_kl(mu, mu_star)
            contrib = delta / kl
            slope += contrib
        else:
            kl = 0.0
            contrib = 0.0
        rows.append(
            {
                "arm": idx,
                "mu": mu,
                "delta": delta,
                "kl": kl,
                "contrib": contrib,
            }
        )
    return {
        "mu_star": mu_star,
        "rows": rows,
        "slope": slope,
        "bound_at_T": slope * math.log(horizon),
    }


def run_stochastic_bandits(
    means: list[float] | None = None,
    horizon: int = 5000,
    n_seeds: int = 30,
    checkpoints: list[int] | None = None,
) -> dict:
    """Run 5-arm Bernoulli stochastic bandit comparison across multiple seeds.

    Arms: mu = [0.50, 0.45, 0.40, 0.30, 0.20]
    Policies:
      - eps_fixed:  epsilon = 0.10
      - eps_decay:  epsilon_t = min(1.0, 5.0 / t)
      - ucb1:       mu_hat_a + sqrt(2 ln(t) / N_t(a))
      - thompson:   Beta(1 + S_a, 1 + F_a) posterior sampling
    """
    if means is None:
        means = [0.50, 0.45, 0.40, 0.30, 0.20]
    if checkpoints is None:
        checkpoints = [
            50,
            100,
            250,
            500,
            1000,
            1500,
            2000,
            2500,
            3000,
            3500,
            4000,
            4500,
            5000,
        ]

    k = len(means)
    mu_star = max(means)
    best_arm = means.index(mu_star)
    algos = ["eps_fixed", "eps_decay", "ucb1", "thompson"]

    curves = {a: {cp: [] for cp in checkpoints} for a in algos}
    final_regrets = {a: [] for a in algos}
    opt_ratios = {a: [] for a in algos}
    arm_pulls_sum = {a: [0.0] * k for a in algos}
    ts_snapshots: dict[int, list[tuple[int, int]]] = {}

    for seed in range(n_seeds):
        rng_env = random.Random(10000 + seed)
        rewards_table = [
            [1 if rng_env.random() < means[a] else 0 for a in range(k)]
            for _ in range(horizon)
        ]

        for algo_idx, algo in enumerate(algos):
            rng = random.Random(20000 + seed * 100 + algo_idx)
            counts = [0] * k
            sums = [0] * k
            cum_regret = 0.0

            for t in range(1, horizon + 1):
                if algo == "eps_fixed":
                    if t <= k:
                        arm = t - 1
                    elif rng.random() < 0.10:
                        arm = rng.randrange(k)
                    else:
                        arm = max(range(k), key=lambda a: sums[a] / counts[a])
                elif algo == "eps_decay":
                    eps_t = min(1.0, 5.0 / t)
                    if t <= k:
                        arm = t - 1
                    elif rng.random() < eps_t:
                        arm = rng.randrange(k)
                    else:
                        arm = max(range(k), key=lambda a: sums[a] / counts[a])
                elif algo == "ucb1":
                    if t <= k:
                        arm = t - 1
                    else:
                        ln_t = math.log(t)
                        arm = max(
                            range(k),
                            key=lambda a: (sums[a] / counts[a])
                            + math.sqrt(2.0 * ln_t / counts[a]),
                        )
                elif algo == "thompson":
                    samples = [
                        rng.betavariate(1 + sums[a], 1 + (counts[a] - sums[a]))
                        for a in range(k)
                    ]
                    arm = max(range(k), key=lambda a: samples[a])
                else:
                    raise ValueError(algo)

                r = rewards_table[t - 1][arm]
                counts[arm] += 1
                sums[arm] += r
                cum_regret += mu_star - means[arm]

                if t in curves[algo]:
                    curves[algo][t].append(cum_regret)

                if algo == "thompson" and seed == 0 and t in (40, 600):
                    ts_snapshots[t] = [
                        (1 + sums[a], 1 + (counts[a] - sums[a])) for a in range(k)
                    ]

            final_regrets[algo].append(cum_regret)
            opt_ratios[algo].append(counts[best_arm] / horizon)
            for a in range(k):
                arm_pulls_sum[algo][a] += counts[a] / n_seeds

    eps_linear_lb_slope = (0.10 / k) * sum(mu_star - m for m in means)
    summary = {}
    for algo in algos:
        summary[algo] = {
            "mean_regret": statistics.mean(final_regrets[algo]),
            "std_regret": statistics.stdev(final_regrets[algo]),
            "opt_ratio": statistics.mean(opt_ratios[algo]),
            "avg_pulls": arm_pulls_sum[algo],
            "curve": {cp: statistics.mean(curves[algo][cp]) for cp in checkpoints},
        }
    return {
        "means": means,
        "horizon": horizon,
        "n_seeds": n_seeds,
        "eps_linear_lb_slope": eps_linear_lb_slope,
        "lai_robbins": lai_robbins_benchmark(means, horizon),
        "summary": summary,
        "ts_snapshots": ts_snapshots,
    }


def hoeffding_and_ucb_overtake(t: int = 1000) -> dict:
    """Compute Hoeffding UCB1 confidence radius table and an index overtake example.

    Radius r(N, t) = sqrt(2 ln(t) / N).
    One-sided Hoeffding tail probability bound: exp(-2 N r^2) = t^{-4}.
    """
    n_grid = [5, 10, 20, 50, 100, 200, 500, 1000]
    ln_t = math.log(t)
    tail_prob = t ** (-4)
    table = []
    for n in n_grid:
        rad = math.sqrt(2.0 * ln_t / n)
        table.append(
            {"N": n, "radius": rad, "tail_bound": math.exp(-2.0 * n * rad * rad)}
        )

    arm_a_rad = math.sqrt(2.0 * ln_t / 400)
    arm_a_ucb = 0.50 + arm_a_rad
    arm_b_early_rad = math.sqrt(2.0 * ln_t / 20)
    arm_b_early_ucb = 0.35 + arm_b_early_rad
    arm_b_late_rad = math.sqrt(2.0 * ln_t / 200)
    arm_b_late_ucb = 0.35 + arm_b_late_rad

    return {
        "t": t,
        "ln_t": ln_t,
        "tail_prob": tail_prob,
        "table": table,
        "overtake": {
            "arm_a_mu": 0.50,
            "arm_a_N": 400,
            "arm_a_rad": arm_a_rad,
            "arm_a_ucb": arm_a_ucb,
            "arm_b_mu": 0.35,
            "arm_b_early_N": 20,
            "arm_b_early_rad": arm_b_early_rad,
            "arm_b_early_ucb": arm_b_early_ucb,
            "arm_b_late_N": 200,
            "arm_b_late_rad": arm_b_late_rad,
            "arm_b_late_ucb": arm_b_late_ucb,
        },
    }


def run_adversarial_flip(
    horizon: int = 4000,
    t1: int = 250,
    t2: int = 1200,
    n_seeds: int = 20,
) -> dict:
    """Compare UCB1 vs EXP3 under a 4-arm oblivious 3-phase adversarial reward flip.

    Phase 1 (1 <= t <= 250):     [0.15, 0.10, 0.10, 0.90] (arm 3 attracts early pulls)
    Phase 2 (251 <= t <= 1200):  [0.42, 0.10, 0.10, 0.00] (arm 3 suffers heavy drop)
    Phase 3 (1201 <= t <= 4000): [0.75, 0.10, 0.10, 1.00] (arm 3 flips back to optimal)

    In Phase 3, UCB1 remembers arm 3's large-sample depressed empirical mean and locks
    onto suboptimal arm 0, violating the minimax bound; EXP3 keeps randomized exploration
    and multiplicative weights, recovering arm 3 well within 2*sqrt((e-1)*T*K*ln K).
    """
    p1 = [0.15, 0.10, 0.10, 0.90]
    p2 = [0.42, 0.10, 0.10, 0.00]
    p3 = [0.75, 0.10, 0.10, 1.00]
    k = 4

    static_arm_totals = [
        t1 * p1[a] + (t2 - t1) * p2[a] + (horizon - t2) * p3[a] for a in range(k)
    ]
    best_static_total = max(static_arm_totals)
    dynamic_total = (
        t1 * max(p1) + (t2 - t1) * max(p2) + (horizon - t2) * max(p3)
    )

    gamma_theory = min(
        1.0, math.sqrt(k * math.log(k) / ((math.e - 1.0) * horizon))
    )
    eta_theory = gamma_theory / k
    exp3_bound = 2.0 * math.sqrt((math.e - 1.0) * horizon * k * math.log(k))

    ucb_static_regrets = []
    ucb_dyn_regrets = []
    ucb_post_arm3 = []

    exp3_static_regrets = []
    exp3_dyn_regrets = []
    exp3_post_arm3 = []

    for seed in range(n_seeds):
        rng_env = random.Random(30000 + seed)
        rewards_table = []
        for t in range(1, horizon + 1):
            m = p1 if t <= t1 else (p2 if t <= t2 else p3)
            rewards_table.append(
                [1 if rng_env.random() < m[a] else 0 for a in range(k)]
            )

        # --- UCB1 ---
        counts = [0] * k
        sums = [0] * k
        ucb_exp_reward = 0.0
        post3 = 0
        for t in range(1, horizon + 1):
            m = p1 if t <= t1 else (p2 if t <= t2 else p3)
            if t <= k:
                arm = t - 1
            else:
                ln_t = math.log(t)
                arm = max(
                    range(k),
                    key=lambda a: (sums[a] / counts[a])
                    + math.sqrt(2.0 * ln_t / counts[a]),
                )
            r = rewards_table[t - 1][arm]
            counts[arm] += 1
            sums[arm] += r
            ucb_exp_reward += m[arm]
            if t > t2 and arm == 3:
                post3 += 1
        ucb_static_regrets.append(best_static_total - ucb_exp_reward)
        ucb_dyn_regrets.append(dynamic_total - ucb_exp_reward)
        ucb_post_arm3.append(post3 / (horizon - t2))

        # --- EXP3 (Auer et al., 2002) ---
        rng = random.Random(40000 + seed)
        log_w = [0.0] * k
        exp3_exp_reward = 0.0
        post3_e = 0
        for t in range(1, horizon + 1):
            m = p1 if t <= t1 else (p2 if t <= t2 else p3)
            max_lw = max(log_w)
            w = [math.exp(lw - max_lw) for lw in log_w]
            w_sum = sum(w)
            probs = [
                (1.0 - gamma_theory) * (wi / w_sum) + gamma_theory / k
                for wi in w
            ]
            u = rng.random()
            acc = 0.0
            arm = k - 1
            for a, pa in enumerate(probs):
                acc += pa
                if u <= acc:
                    arm = a
                    break
            r = rewards_table[t - 1][arm]
            r_hat = r / probs[arm]
            log_w[arm] += eta_theory * r_hat
            exp3_exp_reward += m[arm]
            if t > t2 and arm == 3:
                post3_e += 1
        exp3_static_regrets.append(best_static_total - exp3_exp_reward)
        exp3_dyn_regrets.append(dynamic_total - exp3_exp_reward)
        exp3_post_arm3.append(post3_e / (horizon - t2))

    return {
        "horizon": horizon,
        "t1": t1,
        "t2": t2,
        "n_seeds": n_seeds,
        "static_arm_totals": static_arm_totals,
        "best_static_total": best_static_total,
        "dynamic_total": dynamic_total,
        "gamma_theory": gamma_theory,
        "eta_theory": eta_theory,
        "exp3_theory_bound": exp3_bound,
        "ucb1": {
            "static_regret": statistics.mean(ucb_static_regrets),
            "dynamic_regret": statistics.mean(ucb_dyn_regrets),
            "post_flip_opt_ratio": statistics.mean(ucb_post_arm3),
        },
        "exp3": {
            "static_regret": statistics.mean(exp3_static_regrets),
            "dynamic_regret": statistics.mean(exp3_dyn_regrets),
            "post_flip_opt_ratio": statistics.mean(exp3_post_arm3),
        },
    }


def _inv_2x2(m: list[list[float]]) -> list[list[float]]:
    """Closed-form inverse of a 2x2 matrix."""
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return [
        [m[1][1] / det, -m[0][1] / det],
        [-m[1][0] / det, m[0][0] / det],
    ]


def _matvec_2(m: list[list[float]], v: list[float]) -> list[float]:
    return [m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]]


def _dot_2(u: list[float], v: list[float]) -> float:
    return u[0] * v[0] + u[1] * v[1]


def run_linucb_2d(
    horizon: int = 3000,
    n_seeds: int = 20,
    alpha: float = 0.8,
    lam: float = 1.0,
) -> dict:
    """2D contextual bandit: LinUCB (2x2 ridge inverse) vs context-free UCB1.

    True linear reward parameters theta*_a (r_t ~ Bernoulli(x_t^T theta*_a)):
      Arm 0 (Tech):    [0.75, 0.15]
      Arm 1 (Sports):  [0.15, 0.75]
      Arm 2 (General): [0.48, 0.48]
    """
    thetas = [
        [0.75, 0.15],
        [0.15, 0.75],
        [0.48, 0.48],
    ]
    k = len(thetas)

    ucb_rewards = []
    ucb_regrets = []
    lin_rewards = []
    lin_regrets = []
    oracle_rewards = []
    lin_opt_ratios = []
    ucb_opt_ratios = []

    for seed in range(n_seeds):
        rng = random.Random(50000 + seed)
        contexts = []
        true_probs = []
        outcomes = []
        for _ in range(horizon):
            seg = 0 if rng.random() < 0.5 else 1
            u = rng.uniform(-0.08, 0.08)
            x = [0.90 + u, 0.10 - u] if seg == 0 else [0.10 - u, 0.90 + u]
            probs = [_dot_2(x, th) for th in thetas]
            outs = [1 if rng.random() < p else 0 for p in probs]
            contexts.append(x)
            true_probs.append(probs)
            outcomes.append(outs)

        oracle_tot = sum(max(ps) for ps in true_probs)
        oracle_rewards.append(oracle_tot / horizon)

        # --- Context-free UCB1 ---
        counts = [0] * k
        sums = [0] * k
        cf_rew = 0.0
        cf_opt = 0
        for t in range(1, horizon + 1):
            ps = true_probs[t - 1]
            best_a = max(range(k), key=lambda a: ps[a])
            if t <= k:
                arm = t - 1
            else:
                ln_t = math.log(t)
                arm = max(
                    range(k),
                    key=lambda a: (sums[a] / counts[a])
                    + math.sqrt(2.0 * ln_t / counts[a]),
                )
            r = outcomes[t - 1][arm]
            counts[arm] += 1
            sums[arm] += r
            cf_rew += ps[arm]
            if arm == best_a:
                cf_opt += 1
        ucb_rewards.append(cf_rew / horizon)
        ucb_regrets.append(oracle_tot - cf_rew)
        ucb_opt_ratios.append(cf_opt / horizon)

        # --- LinUCB (disjoint linear models with 2x2 ridge inverse) ---
        A_mats = [[[lam, 0.0], [0.0, lam]] for _ in range(k)]
        b_vecs = [[0.0, 0.0] for _ in range(k)]
        lu_rew = 0.0
        lu_opt = 0
        for t in range(1, horizon + 1):
            x = contexts[t - 1]
            ps = true_probs[t - 1]
            best_a = max(range(k), key=lambda a: ps[a])
            scores = []
            for a in range(k):
                A_inv = _inv_2x2(A_mats[a])
                theta_hat = _matvec_2(A_inv, b_vecs[a])
                A_inv_x = _matvec_2(A_inv, x)
                mean_est = _dot_2(theta_hat, x)
                bonus = alpha * math.sqrt(max(0.0, _dot_2(x, A_inv_x)))
                scores.append(mean_est + bonus)
            arm = max(range(k), key=lambda a: scores[a])
            r = outcomes[t - 1][arm]
            A_mats[arm][0][0] += x[0] * x[0]
            A_mats[arm][0][1] += x[0] * x[1]
            A_mats[arm][1][0] += x[1] * x[0]
            A_mats[arm][1][1] += x[1] * x[1]
            b_vecs[arm][0] += r * x[0]
            b_vecs[arm][1] += r * x[1]
            lu_rew += ps[arm]
            if arm == best_a:
                lu_opt += 1

        lin_rewards.append(lu_rew / horizon)
        lin_regrets.append(oracle_tot - lu_rew)
        lin_opt_ratios.append(lu_opt / horizon)

    cf_ctr = statistics.mean(ucb_rewards)
    lu_ctr = statistics.mean(lin_rewards)
    lift_pct = (lu_ctr - cf_ctr) / cf_ctr * 100.0

    return {
        "horizon": horizon,
        "n_seeds": n_seeds,
        "alpha": alpha,
        "lam": lam,
        "oracle_ctr": statistics.mean(oracle_rewards),
        "context_free_ucb1": {
            "mean_ctr": cf_ctr,
            "mean_regret": statistics.mean(ucb_regrets),
            "opt_ratio": statistics.mean(ucb_opt_ratios),
        },
        "linucb": {
            "mean_ctr": lu_ctr,
            "mean_regret": statistics.mean(lin_regrets),
            "opt_ratio": statistics.mean(lin_opt_ratios),
        },
        "relative_ctr_lift_pct": lift_pct,
    }


def main() -> None:
    print("=== Experiment 1: 5-Arm Stochastic Bernoulli Bandit (T=5000, 30 seeds) ===")
    e1 = run_stochastic_bandits()
    lr = e1["lai_robbins"]
    print(f"Best mean mu* = {lr['mu_star']:.2f}")
    for row in lr["rows"]:
        print(
            f"  Arm {row['arm']}: mu={row['mu']:.2f}, Delta={row['delta']:.2f}, "
            f"D_KL={row['kl']:.6f}, Delta/D_KL={row['contrib']:.4f}"
        )
    print(
        f"Lai-Robbins slope C_LR = {lr['slope']:.4f}, "
        f"C_LR * ln(5000) = {lr['bound_at_T']:.2f} (ln 5000 = {math.log(5000):.4f})"
    )
    print(
        f"Fixed eps=0.10 theoretical exploration floor slope = "
        f"{e1['eps_linear_lb_slope']:.4f}/step "
        f"(at T=5000 floor = {e1['eps_linear_lb_slope']*5000:.2f})"
    )
    print("\nPolicy summary at T=5000:")
    for algo, st in e1["summary"].items():
        pulls_str = ", ".join(f"{p:.1f}" for p in st["avg_pulls"])
        print(
            f"  {algo:10s} | R_5000 = {st['mean_regret']:7.2f} +/- {st['std_regret']:5.2f} "
            f"| opt_arm_ratio = {st['opt_ratio']*100:5.2f}% | avg_pulls = [{pulls_str}]"
        )
    print("\nRegret checkpoints (t -> eps_fixed, eps_decay, ucb1, thompson, LR_baseline):")
    for cp in sorted(e1["summary"]["ucb1"]["curve"]):
        vals = [
            e1["summary"][a]["curve"][cp]
            for a in ("eps_fixed", "eps_decay", "ucb1", "thompson")
        ]
        lr_val = lr["slope"] * math.log(cp)
        print(
            f"  t={cp:4d} | eps_fix={vals[0]:6.2f} | eps_dec={vals[1]:6.2f} "
            f"| ucb1={vals[2]:6.2f} | ts={vals[3]:6.2f} | LR={lr_val:6.2f}"
        )

    print("\nLong-horizon crossover check (T=20000, 15 seeds):")
    e1_long = run_stochastic_bandits(
        horizon=20000, n_seeds=15, checkpoints=[5000, 10000, 15000, 20000]
    )
    for algo in ("eps_fixed", "eps_decay", "ucb1", "thompson"):
        st = e1_long["summary"][algo]
        print(
            f"  {algo:10s} | R_20000 = {st['mean_regret']:7.2f} "
            f"| opt_arm_ratio = {st['opt_ratio']*100:5.2f}%"
        )
    print(
        f"  Lai-Robbins C_LR * ln(20000) = {e1_long['lai_robbins']['bound_at_T']:.2f}"
    )

    print("\nThompson Sampling seed=0 Beta posterior snapshots (alpha, beta, mean, std):")
    for t_snap, params in sorted(e1["ts_snapshots"].items()):
        print(f"  t={t_snap}:")
        for a, (al, be) in enumerate(params):
            mean = al / (al + be)
            std = math.sqrt((al * be) / (((al + be) ** 2) * (al + be + 1.0)))
            print(
                f"    Arm {a} (true {e1['means'][a]:.2f}): "
                f"Beta({al}, {be}) mean={mean:.4f} std={std:.4f}"
            )

    print("\n=== Experiment 2: Hoeffding Confidence Radius & UCB1 Overtake (t=1000) ===")
    e2 = hoeffding_and_ucb_overtake(1000)
    print(
        f"t={e2['t']}, ln(t)={e2['ln_t']:.6f}, "
        f"one-sided tail bound t^-4 = {e2['tail_prob']:.1e}"
    )
    for row in e2["table"]:
        print(
            f"  N={row['N']:4d} | radius={row['radius']:.4f} "
            f"| exp(-2 N r^2)={row['tail_bound']:.2e}"
        )
    ov = e2["overtake"]
    print(
        f"Overtake: Arm A (mu_hat={ov['arm_a_mu']:.2f}, N={ov['arm_a_N']}) "
        f"rad={ov['arm_a_rad']:.4f} -> UCB={ov['arm_a_ucb']:.4f}"
    )
    print(
        f"          Arm B early (mu_hat={ov['arm_b_mu']:.2f}, N={ov['arm_b_early_N']}) "
        f"rad={ov['arm_b_early_rad']:.4f} -> UCB={ov['arm_b_early_ucb']:.4f} (overtakes A)"
    )
    print(
        f"          Arm B late  (mu_hat={ov['arm_b_mu']:.2f}, N={ov['arm_b_late_N']}) "
        f"rad={ov['arm_b_late_rad']:.4f} -> UCB={ov['arm_b_late_ucb']:.4f} (falls below A)"
    )

    print("\n=== Experiment 3: 4-Arm Oblivious Adversarial Flip (T=4000, 20 seeds) ===")
    e3 = run_adversarial_flip()
    print(
        f"Static arm expected totals: {[round(v, 1) for v in e3['static_arm_totals']]} "
        f"(best static = {e3['best_static_total']:.1f})"
    )
    print(f"Dynamic oracle total = {e3['dynamic_total']:.1f}")
    print(
        f"EXP3 theory params: gamma={e3['gamma_theory']:.4f}, eta={e3['eta_theory']:.4f}, "
        f"minimax bound 2*sqrt((e-1)TK ln K) = {e3['exp3_theory_bound']:.2f}"
    )
    for name in ("ucb1", "exp3"):
        st = e3[name]
        print(
            f"  {name:5s} | static_regret={st['static_regret']:7.2f} "
            f"| dynamic_regret={st['dynamic_regret']:7.2f} "
            f"| phase3 arm3 ratio={st['post_flip_opt_ratio']*100:5.2f}%"
        )

    print("\n=== Experiment 4: 2D Contextual Bandit LinUCB vs Context-Free UCB1 (T=3000, 20 seeds) ===")
    e4 = run_linucb_2d()
    print(f"Oracle mean CTR = {e4['oracle_ctr']:.4f}")
    for name in ("context_free_ucb1", "linucb"):
        st = e4[name]
        print(
            f"  {name:18s} | mean_CTR={st['mean_ctr']:.4f} "
            f"| contextual_regret={st['mean_regret']:7.2f} "
            f"| opt_arm_ratio={st['opt_ratio']*100:5.2f}%"
        )
    print(
        f"LinUCB relative CTR lift over context-free UCB1 = "
        f"+{e4['relative_ctr_lift_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
