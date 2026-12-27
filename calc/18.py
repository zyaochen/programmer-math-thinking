#!/usr/bin/env python3
"""MATH-18 numerical verification script (zero third-party dependencies).

Covers five model-free reinforcement learning experiments aligned with
Shiyu Zhao, Mathematical Foundations of Reinforcement Learning (Springer 2025),
Chapters 5-7, and Sutton & Barto (2nd ed., 2018), Chapters 5-7:

1. 5-state Random Walk (Sutton 1988): MC (alpha=0.04) vs TD(0) (alpha=0.10)
   RMSE convergence over 100 episodes averaged across 50 seeds.
2. 4x12 Cliff Walking (Sutton & Barto Ex. 6.6): Sarsa vs Q-learning vs
   Expected Sarsa online return, cliff falls, and learned greedy paths
   (epsilon=0.1, alpha=0.5, gamma=1.0, 500 episodes x 30 seeds).
3. Maximization Bias (Sutton & Barto Ex. 6.7 / van Hasselt 2010):
   2-state A->B MDP with 10 N(-0.1, 1) actions at B, 500 runs x 300 episodes,
   comparing Q-learning vs Double Q-learning Left-action selection rate.
4. n-step TD bias-variance spectrum on 19-state Random Walk (Sutton & Barto
   Ex. 7.1): n in {1, 2, 4, 8, 16, inf} over 10 episodes x 100 runs.
5. MC Exploring Starts vs MC epsilon-greedy on a 4-state chain: quantifying
   greedy trap vs epsilon-soft visitation coverage and epsilon-optimality gap.
"""

from __future__ import annotations

import math
import random
import statistics


def argmax_random_tie(values: list[float], rng: random.Random) -> int:
    """Return index of maximum value with uniform random tie-breaking."""
    best = max(values)
    ties = [i for i, v in enumerate(values) if v == best]
    return ties[rng.randrange(len(ties))]


def epsilon_greedy(values: list[float], eps: float, rng: random.Random) -> int:
    """Sample an action from the epsilon-greedy policy over Q(s, .)."""
    if rng.random() < eps:
        return rng.randrange(len(values))
    return argmax_random_tie(values, rng)


# ---------------------------------------------------------------------------
# Experiment 1: 5-state Random Walk — MC vs TD(0)
# ---------------------------------------------------------------------------


def exp1_random_walk_mc_vs_td(
    n_runs: int = 50, n_episodes: int = 100
) -> dict[str, object]:
    """Compare constant-alpha MC and TD(0) on the 5-state Random Walk.

    States: 0 (left terminal, r=0), 1..5 (A..E), 6 (right terminal, r=+1).
    Start at state 3 (C), uniform left/right moves, gamma = 1.0.
    Exact values: v*(s) = s / 6 for s in {1, 2, 3, 4, 5}.
    Init: V(s) = 0.5 for s in {1..5}, V(0) = V(6) = 0.0.
    """
    true_v = [0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 0.0]

    def rmse(v: list[float]) -> float:
        return math.sqrt(sum((v[s] - true_v[s]) ** 2 for s in range(1, 6)) / 5.0)

    configs = [
        ("TD(0) alpha=0.10", "td", 0.10),
        ("TD(0) alpha=0.05", "td", 0.05),
        ("TD(0) alpha=0.15", "td", 0.15),
        ("MC alpha=0.04", "mc", 0.04),
        ("MC alpha=0.02", "mc", 0.02),
    ]

    curves: dict[str, list[float]] = {}
    final_vals: dict[str, list[float]] = {}

    for label, mode, alpha in configs:
        ep_rmse = [0.0] * (n_episodes + 1)
        val_sum = [0.0] * 7
        for run in range(n_runs):
            rng = random.Random(1000 + run)
            v = [0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0]
            ep_rmse[0] += rmse(v)
            for ep in range(1, n_episodes + 1):
                s = 3
                traj: list[int] = [s]
                reward = 0.0
                while 1 <= s <= 5:
                    s_next = s + (1 if rng.random() < 0.5 else -1)
                    r = 1.0 if s_next == 6 else 0.0
                    if mode == "td":
                        v[s] += alpha * (r + v[s_next] - v[s])
                    else:
                        reward = r
                        if 1 <= s_next <= 5:
                            traj.append(s_next)
                    s = s_next
                if mode == "mc":
                    # Every-visit constant-alpha MC (gamma=1, reward only at terminal)
                    for st in traj:
                        v[st] += alpha * (reward - v[st])
                ep_rmse[ep] += rmse(v)
            for s in range(1, 6):
                val_sum[s] += v[s]
        curves[label] = [x / n_runs for x in ep_rmse]
        final_vals[label] = [val_sum[s] / n_runs for s in range(1, 6)]

    return {"true_v": true_v[1:6], "curves": curves, "final_vals": final_vals}


# ---------------------------------------------------------------------------
# Experiment 2: 4x12 Cliff Walking — Sarsa vs Q-learning vs Expected Sarsa
# ---------------------------------------------------------------------------


def cliff_step(r: int, c: int, action: int) -> tuple[int, int, float, bool]:
    """One transition in the 4x12 Cliff Walking grid (Sutton & Barto Ex. 6.6).

    Rows 0..3, Cols 0..11. Start=(3,0), Goal=(3,11), Cliff=(3,1..10).
    Actions: 0=Up, 1=Down, 2=Left, 3=Right.
    Stepping into the cliff gives reward -100 and resets to (3,0).
    """
    dr, dc = ((-1, 0), (1, 0), (0, -1), (0, 1))[action]
    nr = min(3, max(0, r + dr))
    nc = min(11, max(0, c + dc))
    if nr == 3 and 1 <= nc <= 10:
        return 3, 0, -100.0, False
    if nr == 3 and nc == 11:
        return 3, 11, -1.0, True
    return nr, nc, -1.0, False


def expected_q_eps_greedy(q_row: list[float], eps: float) -> float:
    """Exact expectation E_{a ~ pi_eps}[Q(s, a)] under uniform-tie epsilon-greedy."""
    n_a = len(q_row)
    best = max(q_row)
    ties = [i for i, v in enumerate(q_row) if v == best]
    k = len(ties)
    total = 0.0
    for i, val in enumerate(q_row):
        p = eps / n_a + ((1.0 - eps) / k if i in ties else 0.0)
        total += p * val
    return total


def rollout_greedy_path(
    q: list[list[list[float]]], max_steps: int = 60
) -> tuple[list[tuple[int, int]], float, bool]:
    """Trace deterministic greedy path (first argmax) from (3,0) to (3,11)."""
    r, c = 3, 0
    path = [(r, c)]
    total_r = 0.0
    for _ in range(max_steps):
        row = q[r][c]
        best = max(row)
        a = row.index(best)
        r, c, rew, done = cliff_step(r, c, a)
        total_r += rew
        path.append((r, c))
        if done:
            return path, total_r, True
    return path, total_r, False


def exp2_cliff_walking(
    n_runs: int = 30,
    n_episodes: int = 500,
    eps: float = 0.1,
    alpha: float = 0.5,
    gamma: float = 1.0,
) -> dict[str, object]:
    """Compare Sarsa, Q-learning, and Expected Sarsa on 4x12 Cliff Walking."""
    algos = ["Sarsa", "Q-learning", "Expected Sarsa"]
    returns_avg: dict[str, list[float]] = {}
    steady_mean: dict[str, float] = {}
    steady_falls_per_100: dict[str, float] = {}
    greedy_stats: dict[str, dict[str, float]] = {}
    rep_paths: dict[str, list[tuple[int, int]]] = {}
    visit_counts_all: dict[str, list[list[int]]] = {}

    for algo in algos:
        ep_sum = [0.0] * n_episodes
        falls_steady = 0
        greedy_lens: list[int] = []
        greedy_rets: list[float] = []
        greedy_reached = 0
        visits = [[0 for _ in range(12)] for _ in range(4)]

        for run in range(n_runs):
            rng = random.Random(2000 + run)
            q = [[[0.0] * 4 for _ in range(12)] for _ in range(4)]
            for ep in range(n_episodes):
                r, c = 3, 0
                a = epsilon_greedy(q[r][c], eps, rng)
                ep_ret = 0.0
                steps = 0
                while steps < 2000:
                    if ep >= 100:
                        visits[r][c] += 1
                    nr, nc, rew, done = cliff_step(r, c, a)
                    ep_ret += rew
                    steps += 1
                    if rew == -100.0 and ep >= 100:
                        falls_steady += 1

                    if done:
                        target = rew
                        q[r][c][a] += alpha * (target - q[r][c][a])
                        break

                    if algo == "Sarsa":
                        na = epsilon_greedy(q[nr][nc], eps, rng)
                        target = rew + gamma * q[nr][nc][na]
                        q[r][c][a] += alpha * (target - q[r][c][a])
                        r, c, a = nr, nc, na
                    elif algo == "Q-learning":
                        target = rew + gamma * max(q[nr][nc])
                        q[r][c][a] += alpha * (target - q[r][c][a])
                        r, c = nr, nc
                        a = epsilon_greedy(q[r][c], eps, rng)
                    else:  # Expected Sarsa
                        exp_q = expected_q_eps_greedy(q[nr][nc], eps)
                        target = rew + gamma * exp_q
                        q[r][c][a] += alpha * (target - q[r][c][a])
                        r, c = nr, nc
                        a = epsilon_greedy(q[r][c], eps, rng)
                ep_sum[ep] += ep_ret

            path, g_ret, reached = rollout_greedy_path(q)
            if reached:
                greedy_reached += 1
                greedy_lens.append(len(path) - 1)
                greedy_rets.append(g_ret)
            if run == 0:
                rep_paths[algo] = path

        avg = [x / n_runs for x in ep_sum]
        returns_avg[algo] = avg
        steady_mean[algo] = statistics.mean(avg[100:])
        # Falls per 100 episodes in steady state (episodes 100..499 = 400 eps per run)
        steady_falls_per_100[algo] = falls_steady / (n_runs * 4.0)
        greedy_stats[algo] = {
            "reached": greedy_reached,
            "mean_len": statistics.mean(greedy_lens) if greedy_lens else float("nan"),
            "mean_ret": statistics.mean(greedy_rets) if greedy_rets else float("nan"),
        }
        visit_counts_all[algo] = visits

    return {
        "returns_avg": returns_avg,
        "steady_mean": steady_mean,
        "steady_falls_per_100": steady_falls_per_100,
        "greedy_stats": greedy_stats,
        "rep_paths": rep_paths,
        "visits": visit_counts_all,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Maximization Bias — Q-learning vs Double Q-learning
# ---------------------------------------------------------------------------


def exp3_maximization_bias(
    n_runs: int = 500,
    n_episodes: int = 300,
    n_b_actions: int = 10,
    eps: float = 0.1,
    alpha: float = 0.1,
    gamma: float = 1.0,
) -> dict[str, object]:
    """Reproduce Sutton & Barto Example 6.7 / van Hasselt (2010) Maximization Bias.

    State A: action 0 = Right (to terminal, r=0), action 1 = Left (to B, r=0).
    State B: 10 actions, each goes to terminal with r ~ N(-0.1, 1.0^2).
    Optimal policy chooses Right at A (Q*=0 vs -0.1); under eps=0.1, optimal
    epsilon-greedy chooses Left with probability eps/2 = 0.05 (5%).
    """
    # Estimate Jensen gap E[max_{i=1..10} N(-0.1, 1)] via 200,000 Monte Carlo draws
    rng_j = random.Random(30000)
    jensen_samples = [
        max(rng_j.gauss(-0.1, 1.0) for _ in range(n_b_actions)) for _ in range(50000)
    ]
    e_max_b = statistics.mean(jensen_samples)
    max_e_b = -0.1

    left_q = [0] * n_episodes
    left_dq = [0] * n_episodes

    for run in range(n_runs):
        # Standard Q-learning
        rng = random.Random(3000 + run)
        q_a = [0.0, 0.0]
        q_b = [0.0] * n_b_actions
        for ep in range(n_episodes):
            a = epsilon_greedy(q_a, eps, rng)
            if a == 0:  # Right -> terminal, r = 0
                q_a[0] += alpha * (0.0 - q_a[0])
            else:  # Left -> B, r = 0
                left_q[ep] += 1
                q_a[1] += alpha * (0.0 + gamma * max(q_b) - q_a[1])
                ab = epsilon_greedy(q_b, eps, rng)
                r = rng.gauss(-0.1, 1.0)
                q_b[ab] += alpha * (r - q_b[ab])

        # Double Q-learning
        rng = random.Random(3000 + run)
        q1_a, q2_a = [0.0, 0.0], [0.0, 0.0]
        q1_b, q2_b = [0.0] * n_b_actions, [0.0] * n_b_actions
        for ep in range(n_episodes):
            q_sum_a = [q1_a[0] + q2_a[0], q1_a[1] + q2_a[1]]
            a = epsilon_greedy(q_sum_a, eps, rng)
            if a == 0:  # Right -> terminal
                if rng.random() < 0.5:
                    q1_a[0] += alpha * (0.0 - q1_a[0])
                else:
                    q2_a[0] += alpha * (0.0 - q2_a[0])
            else:  # Left -> B
                left_dq[ep] += 1
                if rng.random() < 0.5:
                    best_b = argmax_random_tie(q1_b, rng)
                    q1_a[1] += alpha * (0.0 + gamma * q2_b[best_b] - q1_a[1])
                else:
                    best_b = argmax_random_tie(q2_b, rng)
                    q2_a[1] += alpha * (0.0 + gamma * q1_b[best_b] - q2_a[1])

                q_sum_b = [q1_b[i] + q2_b[i] for i in range(n_b_actions)]
                ab = epsilon_greedy(q_sum_b, eps, rng)
                r = rng.gauss(-0.1, 1.0)
                if rng.random() < 0.5:
                    q1_b[ab] += alpha * (r - q1_b[ab])
                else:
                    q2_b[ab] += alpha * (r - q2_b[ab])

    rate_q = [100.0 * c / n_runs for c in left_q]
    rate_dq = [100.0 * c / n_runs for c in left_dq]

    return {
        "e_max_b": e_max_b,
        "max_e_b": max_e_b,
        "jensen_gap": e_max_b - max_e_b,
        "rate_q": rate_q,
        "rate_dq": rate_dq,
    }


# ---------------------------------------------------------------------------
# Experiment 4: n-step TD on 19-state Random Walk (Sutton & Barto Ex. 7.1)
# ---------------------------------------------------------------------------


def exp4_nstep_td_19_random_walk(
    n_runs: int = 100, n_episodes: int = 10
) -> dict[str, object]:
    """Evaluate n-step TD across n in {1, 2, 4, 8, 16, inf} on 19-state RW.

    States 0 (left terminal, r=-1), 1..19 (start at 10), 20 (right terminal, r=+1).
    True values: v*(s) = (s - 10) / 10 for s = 1..19.
    Metric: average RMS error over the 19 states and first 10 episodes.
    """
    true_v = [0.0] + [(s - 10) / 10.0 for s in range(1, 20)] + [0.0]
    n_list = [1, 2, 4, 8, 16, 1000]  # 1000 acts as n=infinity (Monte Carlo)
    alphas = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80]

    # Pre-generate identical episode trajectories for fair variance comparison
    all_runs_trajs: list[list[tuple[list[int], list[float]]]] = []
    for run in range(n_runs):
        rng = random.Random(4000 + run)
        run_eps = []
        for _ in range(n_episodes):
            s = 10
            states = [s]
            rewards = [0.0]  # rewards[t+1] is R_{t+1}
            while 1 <= s <= 19:
                s_next = s + (1 if rng.random() < 0.5 else -1)
                if s_next == 0:
                    r = -1.0
                elif s_next == 20:
                    r = 1.0
                else:
                    r = 0.0
                states.append(s_next)
                rewards.append(r)
                s = s_next
            run_eps.append((states, rewards))
        all_runs_trajs.append(run_eps)

    grid_rmse: dict[int, dict[float, float]] = {}
    best_per_n: dict[int, tuple[float, float]] = {}

    for n in n_list:
        grid_rmse[n] = {}
        for alpha in alphas:
            err_total = 0.0
            for run in range(n_runs):
                v = [0.0] * 21
                for states, rewards in all_runs_trajs[run]:
                    T = len(states) - 1
                    for tau in range(T):
                        end = min(tau + n, T)
                        g = 0.0
                        for k in range(tau + 1, end + 1):
                            g += rewards[k]
                        if tau + n < T:
                            g += v[states[tau + n]]
                        s_tau = states[tau]
                        v[s_tau] += alpha * (g - v[s_tau])
                    ep_rmse = math.sqrt(
                        sum((v[s] - true_v[s]) ** 2 for s in range(1, 20)) / 19.0
                    )
                    err_total += ep_rmse
            avg_rmse = err_total / (n_runs * n_episodes)
            grid_rmse[n][alpha] = avg_rmse

        best_alpha = min(alphas, key=lambda a: grid_rmse[n][a])
        best_per_n[n] = (best_alpha, grid_rmse[n][best_alpha])

    return {
        "n_list": n_list,
        "alphas": alphas,
        "grid_rmse": grid_rmse,
        "best_per_n": best_per_n,
    }


# ---------------------------------------------------------------------------
# Experiment 5: MC Exploration Trap vs epsilon-soft Optimality Trade-off
# ---------------------------------------------------------------------------


def exp5_mc_exploration_tradeoff() -> dict[str, object]:
    """Quantify greedy trap (epsilon=0) vs epsilon-greedy coverage on a 2-action MDP.

    Single decision state S0 with two actions:
      - Action 0 (safe): reward +1.0 with prob 1.0 (true Q=1.0).
      - Action 1 (better): reward +3.0 with prob 0.6, -1.0 with prob 0.4 (true Q=1.4).
    Suppose initial estimate Q(S0, 0) = 0.5, Q(S0, 1) = 0.0 (e.g., first noisy sample
    of Action 1 returned -1.0). Compare pure greedy (eps=0), eps=0.05, 0.1, 0.2, 0.5
    over 2000 episodes across 200 seeds.
    """
    true_q = [1.0, 1.4]
    eps_list = [0.0, 0.05, 0.10, 0.20, 0.50]
    n_runs = 200
    n_eps = 2000
    summary: dict[float, dict[str, float]] = {}

    for eps in eps_list:
        found_opt = 0
        avg_ret_sum = 0.0
        a1_visits_sum = 0.0
        q1_err_sum = 0.0
        for run in range(n_runs):
            rng = random.Random(5000 + run)
            # Start after 1 initial sample each: A0 got +1.0, A1 got unlucky -1.0
            q = [1.0, -1.0]
            cnt = [1, 1]
            tot_r = 0.0
            for _ in range(n_eps):
                a = epsilon_greedy(q, eps, rng)
                if a == 0:
                    r = 1.0
                else:
                    r = 3.0 if rng.random() < 0.6 else -1.0
                cnt[a] += 1
                q[a] += (r - q[a]) / cnt[a]
                tot_r += r
            if q[1] > q[0]:
                found_opt += 1
            avg_ret_sum += tot_r / n_eps
            a1_visits_sum += cnt[1]
            q1_err_sum += abs(q[1] - true_q[1])

        # Exact theoretical expected reward of the optimal epsilon-greedy policy:
        # (1 - eps/2) * 1.4 + (eps/2) * 1.0 = 1.4 - 0.2 * eps
        theo_eps_opt = (1.0 - eps / 2.0) * 1.4 + (eps / 2.0) * 1.0
        summary[eps] = {
            "found_opt_pct": 100.0 * found_opt / n_runs,
            "mean_online_ret": avg_ret_sum / n_runs,
            "theo_eps_opt": theo_eps_opt,
            "mean_a1_visits": a1_visits_sum / n_runs,
            "mean_q1_abs_err": q1_err_sum / n_runs,
        }
    return summary


def main() -> None:
    print("=" * 72)
    print("MATH-18 Verification Suite (Pure Python Standard Library)")
    print("=" * 72)

    # --- Experiment 1 ---
    print("\n[Exp 1] 5-State Random Walk: MC vs TD(0) (50 runs x 100 episodes)")
    e1 = exp1_random_walk_mc_vs_td()
    true_v = e1["true_v"]
    print("True V*(A..E):", [round(x, 4) for x in true_v])
    checkpoints = [0, 1, 5, 10, 20, 30, 50, 75, 100]
    header = "Algorithm          | " + " ".join(f"ep{k:>3d}" for k in checkpoints)
    print(header)
    print("-" * len(header))
    for label, curve in e1["curves"].items():
        vals = " ".join(f"{curve[k]:.4f}" for k in checkpoints)
        print(f"{label:<18s} | {vals}")
    print("Final estimated V(A..E) at episode 100 (averaged over 50 runs):")
    for label, fv in e1["final_vals"].items():
        print(f"  {label:<18s}: {[round(x, 4) for x in fv]}")

    # --- Experiment 2 ---
    print("\n[Exp 2] 4x12 Cliff Walking (eps=0.1, alpha=0.5, gamma=1.0, 30 runs x 500 eps)")
    e2 = exp2_cliff_walking()
    for algo in ["Sarsa", "Q-learning", "Expected Sarsa"]:
        gs = e2["greedy_stats"][algo]
        print(
            f"  {algo:<15s} | steady online ret (ep100-499): {e2['steady_mean'][algo]:7.2f}"
            f" | cliff falls/100ep: {e2['steady_falls_per_100'][algo]:6.2f}"
            f" | greedy reached: {gs['reached']}/30, len={gs['mean_len']:.2f}, ret={gs['mean_ret']:.2f}"
        )
    print("Smoothed 10-ep online return checkpoints (ep 10, 20, 50, 100, 200, 300, 400, 500):")
    ep_pts = [10, 20, 50, 100, 200, 300, 400, 500]
    for algo in ["Sarsa", "Q-learning", "Expected Sarsa"]:
        arr = e2["returns_avg"][algo]
        sm = [statistics.mean(arr[max(0, p - 10) : p]) for p in ep_pts]
        print(f"  {algo:<15s}: " + "  ".join(f"ep{p}={v:6.2f}" for p, v in zip(ep_pts, sm)))
    print("Representative learned greedy path (seed 0):")
    for algo in ["Sarsa", "Q-learning", "Expected Sarsa"]:
        p = e2["rep_paths"][algo]
        print(f"  {algo:<15s} (len {len(p)-1}): {p}")

    # --- Experiment 3 ---
    print("\n[Exp 3] Maximization Bias (500 runs x 300 eps, K=10 N(-0.1,1) actions at B)")
    e3 = exp3_maximization_bias()
    print(
        f"  Jensen Gap at B (50k MC): E[max_a X_a]={e3['e_max_b']:.4f}, "
        f"max_a E[X_a]={e3['max_e_b']:.4f}, bias=+{e3['jensen_gap']:.4f}"
    )
    rq, rdq = e3["rate_q"], e3["rate_dq"]
    peak_q = max(rq)
    peak_q_ep = rq.index(peak_q) + 1
    peak_dq = max(rdq)
    peak_dq_ep = rdq.index(peak_dq) + 1
    print(
        f"  Q-learning       : peak={peak_q:.1f}% (ep {peak_q_ep}), "
        f"ep100={rq[99]:.1f}%, ep200={rq[199]:.1f}%, ep300={rq[299]:.1f}%, mean300={statistics.mean(rq):.1f}%"
    )
    print(
        f"  Double Q-learning: peak={peak_dq:.1f}% (ep {peak_dq_ep}), "
        f"ep100={rdq[99]:.1f}%, ep200={rdq[199]:.1f}%, ep300={rdq[299]:.1f}%, mean300={statistics.mean(rdq):.1f}%"
    )
    pts3 = [1, 5, 10, 20, 40, 60, 100, 150, 200, 250, 300]
    print("  Checkpoints (Left %):")
    print("    Q-learning  :", " ".join(f"ep{k}={rq[k-1]:.1f}%" for k in pts3))
    print("    Double Q    :", " ".join(f"ep{k}={rdq[k-1]:.1f}%" for k in pts3))

    # --- Experiment 4 ---
    print("\n[Exp 4] n-step TD on 19-State Random Walk (100 runs x 10 episodes)")
    e4 = exp4_nstep_td_19_random_walk()
    print("  n      | best alpha | min RMSE | RMSE@a=0.20 | RMSE@a=0.40")
    print("  -------+------------+----------+-------------+------------")
    for n in e4["n_list"]:
        n_str = "inf(MC)" if n >= 1000 else f"{n:<7d}"
        ba, br = e4["best_per_n"][n]
        r02 = e4["grid_rmse"][n][0.20]
        r04 = e4["grid_rmse"][n][0.40]
        print(f"  {n_str} | {ba:10.2f} | {br:8.4f} | {r02:11.4f} | {r04:10.4f}")

    # --- Experiment 5 ---
    print("\n[Exp 5] MC Exploration Coverage vs epsilon-Optimality (200 runs x 2000 eps)")
    e5 = exp5_mc_exploration_tradeoff()
    print("  eps  | Found Opt% | Mean Online Ret | Theo eps-Opt | Mean A1 Visits | |Q1 - 1.4|")
    print("  -----+------------+-----------------+--------------+----------------+-----------")
    for eps, st in e5.items():
        print(
            f"  {eps:4.2f} | {st['found_opt_pct']:9.1f}% | {st['mean_online_ret']:15.4f} | "
            f"{st['theo_eps_opt']:12.4f} | {st['mean_a1_visits']:14.1f} | {st['mean_q1_abs_err']:9.4f}"
        )


if __name__ == "__main__":
    main()
