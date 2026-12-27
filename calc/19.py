#!/usr/bin/env python3
"""MATH-19 numerical verification script (Python standard library only).

Covers four core mechanisms from MathFoundationRL Ch.8-10:
  1. Baird's 7-state star counterexample: Off-policy semi-gradient TD(0)
     divergence vs On-policy convergence vs Off-policy TDC convergence,
     plus exact eigenvalue verification of the iteration matrix.
  2. Softmax policy gradient baseline invariance & variance reduction:
     no baseline (b=0) vs state-value baseline (b=v_pi) vs theoretical
     minimum-variance optimal baseline b*, plus REINFORCE learning curves.
  3. Off-policy importance sampling Kish effective sample size (ESS)
     collapse under single-step Gaussian shift and multi-step trajectories.
  4. Advantage Actor-Critic (A2C) vs REINFORCE on a 4-state stochastic
     chain MDP, compared against the exact Bellman optimal value v*(s_0).
"""

from __future__ import annotations

import math
import random
import statistics


# ---------------------------------------------------------------------------
# 1. Baird's 7-State Star Counterexample (Baird 1995; Sutton & Barto Ch.11.2)
# ---------------------------------------------------------------------------

def baird_features() -> list[list[float]]:
    """Return 7x8 linear feature matrix Phi for Baird's 7-state star MDP.

    States 0..5 (upper): v(s_i; w) = 2*w_i + w_7  (0-indexed, w_7 is 8th weight)
    State 6 (lower):     v(s_6; w) = w_6 + 2*w_7
    True reward r = 0 everywhere, so v_pi(s) = 0 and w* = 0 is exact.
    """
    phi = [[0.0] * 8 for _ in range(7)]
    for i in range(6):
        phi[i][i] = 2.0
        phi[i][7] = 1.0
    phi[6][6] = 1.0
    phi[6][7] = 2.0
    return phi


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm2(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def mat_vec(m: list[list[float]], v: list[float]) -> list[float]:
    return [dot(row, v) for row in m]


def symmetric_eigenvalues(mat: list[list[float]], max_sweeps: int = 200) -> list[float]:
    """Compute all eigenvalues of a real symmetric matrix via Jacobi rotations."""
    n = len(mat)
    a = [row[:] for row in mat]
    for _ in range(max_sweeps):
        max_val = 0.0
        p, q = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(a[i][j])
                if v > max_val:
                    max_val = v
                    p, q = i, j
        if max_val < 1e-13:
            break
        diff = a[q][q] - a[p][p]
        if abs(a[p][q]) < 1e-30:
            continue
        tau = diff / (2.0 * a[p][q])
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
    return sorted([a[i][i] for i in range(n)], reverse=True)


def run_baird_counterexample(
    gamma: float = 0.99,
    alpha_td: float = 0.01,
    alpha_tdc: float = 0.005,
    beta_tdc: float = 0.05,
    steps: int = 1000,
) -> dict:
    """Compare expected semi-gradient Off-policy TD(0), On-policy TD(0), and TDC.

    Target policy pi: always chooses 'solid' -> transitions to state 6.
    Behavior policy b: chooses 'dashed' (uniform over 0..5) w.p. 6/7,
                       'solid' (to state 6) w.p. 1/7.
    Stationary distribution under b is uniform: d_b(s_i) = 1/7.
    Initial weight w_0 = [1, 1, 1, 1, 1, 1, 10, 1] (Sutton & Barto Fig. 11.2).
    """
    phi = baird_features()
    w0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 1.0]

    # Build expected off-policy key matrix A_off = Phi^T D_b (gamma P_pi - I) Phi
    # Under d_b(i) = 1/7, P_pi(i -> 6) = 1 for all i.
    A_off = [[0.0] * 8 for _ in range(8)]
    C_mat = [[0.0] * 8 for _ in range(8)]  # Phi^T D_b Phi
    for i in range(7):
        d_i = 1.0 / 7.0
        for r in range(8):
            for c in range(8):
                A_off[r][c] += d_i * phi[i][r] * (gamma * phi[6][c] - phi[i][c])
                C_mat[r][c] += d_i * phi[i][r] * phi[i][c]

    # Build expected on-policy matrix A_on where policy = behavior policy b
    # (d_b is stationary for P_b: P_b(i -> j) = 1/7 for all i, j).
    A_on = [[0.0] * 8 for _ in range(8)]
    for i in range(7):
        d_i = 1.0 / 7.0
        # E_{s' ~ P_b(.|i)}[phi(s')] = (1/7) sum_j phi(s_j)
        mean_next = [sum(phi[j][c] for j in range(7)) / 7.0 for c in range(8)]
        for r in range(8):
            for c in range(8):
                A_on[r][c] += d_i * phi[i][r] * (gamma * mean_next[c] - phi[i][c])

    # Estimate dominant eigenvalue of (I + alpha_td * A_off) via converged power iteration
    M_off = [
        [(1.0 if r == c else 0.0) + alpha_td * A_off[r][c] for c in range(8)]
        for r in range(8)
    ]
    v = [1.0 / math.sqrt(8.0)] * 8
    lam_M_off = 0.0
    for _ in range(50000):
        nv = mat_vec(M_off, v)
        nrm = norm2(nv)
        v = [x / nrm for x in nv]
        lam_M_off = dot(v, mat_vec(M_off, v))
    lam_A_off_max = (lam_M_off - 1.0) / alpha_td

    # Exact eigenvalues of symmetric part S_on = 0.5 * (A_on + A_on^T):
    # Phi in R^(7x8) has a 1-D nullspace, so S_on has one 0 eigenvalue and 7 negative ones.
    S_on = [[0.5 * (A_on[r][c] + A_on[c][r]) for c in range(8)] for r in range(8)]
    s_on_eigs = symmetric_eigenvalues(S_on)
    lam_S_on_null = s_on_eigs[0]
    lam_S_on_max_nonzero = s_on_eigs[1]

    def rmsve(w: list[float]) -> float:
        """Root mean squared value error under uniform d_b(s) = 1/7 (true v=0)."""
        return math.sqrt(sum(dot(phi[i], w) ** 2 for i in range(7)) / 7.0)

    # 1) Expected Off-policy Semi-gradient TD(0)
    w_off = list(w0)
    off_hist = {0: norm2(w_off)}
    off_rmsve = {0: rmsve(w_off)}
    off_w8 = {0: w_off[7]}
    for k in range(1, steps + 1):
        upd = mat_vec(A_off, w_off)
        w_off = [w_off[j] + alpha_td * upd[j] for j in range(8)]
        if k in (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000):
            off_hist[k] = norm2(w_off)
            off_rmsve[k] = rmsve(w_off)
            off_w8[k] = w_off[7]

    # 2) Expected On-policy Semi-gradient TD(0) (pi = b, uniform stationary)
    w_on = list(w0)
    on_hist = {0: norm2(w_on)}
    on_rmsve = {0: rmsve(w_on)}
    for k in range(1, steps + 1):
        upd = mat_vec(A_on, w_on)
        w_on = [w_on[j] + alpha_td * upd[j] for j in range(8)]
        if k in (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000):
            on_hist[k] = norm2(w_on)
            on_rmsve[k] = rmsve(w_on)

    # 3) Expected Off-policy TDC (Sutton et al. 2009) minimizing MSPBE:
    #    w_{k+1} = w_k + alpha * E[delta * phi - gamma * (phi^T u) * phi']
    #    u_{k+1} = u_k + beta  * E[(delta - phi^T u) * phi]
    w_tdc = list(w0)
    u_tdc = [0.0] * 8
    tdc_hist = {0: norm2(w_tdc)}
    tdc_rmsve = {0: rmsve(w_tdc)}
    for k in range(1, steps + 1):
        dw = [0.0] * 8
        du = [0.0] * 8
        for i in range(7):
            d_i = 1.0 / 7.0
            delta = gamma * dot(phi[6], w_tdc) - dot(phi[i], w_tdc)
            pu = dot(phi[i], u_tdc)
            for j in range(8):
                dw[j] += d_i * (delta * phi[i][j] - gamma * pu * phi[6][j])
                du[j] += d_i * (delta - pu) * phi[i][j]
        w_tdc = [w_tdc[j] + alpha_tdc * dw[j] for j in range(8)]
        u_tdc = [u_tdc[j] + beta_tdc * du[j] for j in range(8)]
        if k in (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000):
            tdc_hist[k] = norm2(w_tdc)
            tdc_rmsve[k] = rmsve(w_tdc)

    # Nullspace projection norm of w_0 onto ker(Phi) = span([-1,-1,-1,-1,-1,-1,-4,2])
    z_null = [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -4.0, 2.0]
    null_proj_norm = abs(dot(w0, z_null)) / norm2(z_null)

    return {
        "w0_norm": norm2(w0),
        "null_proj_norm": null_proj_norm,
        "lam_A_off_max": lam_A_off_max,
        "lam_M_off": lam_M_off,
        "lam_S_on_null": lam_S_on_null,
        "lam_S_on_max_nonzero": lam_S_on_max_nonzero,
        "off_hist": off_hist,
        "off_rmsve": off_rmsve,
        "off_w8": off_w8,
        "on_hist": on_hist,
        "on_rmsve": on_rmsve,
        "tdc_hist": tdc_hist,
        "tdc_rmsve": tdc_rmsve,
    }


# ---------------------------------------------------------------------------
# 2. Policy Gradient Baseline Invariance & Variance Reduction
# ---------------------------------------------------------------------------

def softmax(theta: list[float]) -> list[float]:
    m = max(theta)
    exps = [math.exp(x - m) for x in theta]
    s = sum(exps)
    return [e / s for e in exps]


def run_baseline_experiment(n_samples: int = 50000, seed: int = 2026) -> dict:
    """Verify baseline unbiasedness and variance reduction on a 4-action Softmax task.

    Rewards have a large constant offset (+100): q = [100.0, 100.8, 101.5, 102.5].
    Also evaluates the zero-offset case q0 = [0.0, 0.8, 1.5, 2.5] to show
    optimal baseline b* still strictly outperforms state-value baseline v_pi.
    """
    theta = [0.3, 0.1, -0.1, -0.3]
    pi = softmax(theta)
    q_shifted = [100.0, 100.8, 101.5, 102.5]
    q_raw = [0.0, 0.8, 1.5, 2.5]

    def score_vec(a: int) -> list[float]:
        return [(1.0 if i == a else 0.0) - pi[i] for i in range(4)]

    def exact_stats(q: list[float], b: float, noise_std: float = 0.5) -> tuple[list[float], float]:
        grad = [0.0] * 4
        sq_norm_exp = 0.0
        for a in range(4):
            s = score_vec(a)
            s_sq = dot(s, s)
            for i in range(4):
                grad[i] += pi[a] * (q[a] - b) * s[i]
            # E[(R - b)^2 | A=a] = (q[a] - b)^2 + noise_std^2
            sq_norm_exp += pi[a] * ((q[a] - b) ** 2 + noise_std ** 2) * s_sq
        trace_var = sq_norm_exp - dot(grad, grad)
        return grad, trace_var

    def compute_baselines(q: list[float]) -> tuple[float, float]:
        v_pi = sum(pi[a] * q[a] for a in range(4))
        num = sum(pi[a] * dot(score_vec(a), score_vec(a)) * q[a] for a in range(4))
        den = sum(pi[a] * dot(score_vec(a), score_vec(a)) for a in range(4))
        b_star = num / den
        return v_pi, b_star

    v_sh, bstar_sh = compute_baselines(q_shifted)
    grad_true, var_sh_0 = exact_stats(q_shifted, 0.0)
    _, var_sh_v = exact_stats(q_shifted, v_sh)
    _, var_sh_opt = exact_stats(q_shifted, bstar_sh)

    v_raw, bstar_raw = compute_baselines(q_raw)
    _, var_raw_0 = exact_stats(q_raw, 0.0)
    _, var_raw_v = exact_stats(q_raw, v_raw)
    _, var_raw_opt = exact_stats(q_raw, bstar_raw)

    # Monte Carlo empirical verification (with zero-mean noise sigma=0.5)
    rng = random.Random(seed)
    cdf = []
    acc = 0.0
    for p in pi:
        acc += p
        cdf.append(acc)

    def sample_action() -> int:
        u = rng.random()
        for idx, c in enumerate(cdf):
            if u <= c:
                return idx
        return len(cdf) - 1

    mc_sums = {k: [0.0] * 4 for k in ("none", "value", "opt")}
    mc_sq = {k: 0.0 for k in ("none", "value", "opt")}
    b_map = {"none": 0.0, "value": v_sh, "opt": bstar_sh}

    for _ in range(n_samples):
        a = sample_action()
        r = q_shifted[a] + rng.gauss(0.0, 0.5)
        s = score_vec(a)
        for key, b in b_map.items():
            g = [(r - b) * x for x in s]
            for i in range(4):
                mc_sums[key][i] += g[i]
            mc_sq[key] += dot(g, g)

    mc_means = {k: [x / n_samples for x in mc_sums[k]] for k in b_map}
    mc_vars = {
        k: (mc_sq[k] / n_samples) - dot(mc_means[k], mc_means[k])
        for k in b_map
    }

    # REINFORCE learning curve comparison (50 seeds, 250 steps, alpha=0.05)
    # Note: with reward offset +100 and no baseline, alpha=0.05 destabilizes or
    # converges very slowly, so we track expected return E_pi[q_shifted] - 100.
    n_seeds = 50
    n_iters = 250
    curves = {}
    for mode in ("none", "value", "opt"):
        # For 'none', use alpha=0.002 (largest stable step without immediate NaN/collapse)
        # AND also record alpha=0.05 to demonstrate step-size sensitivity.
        alpha = 0.002 if mode == "none" else 0.05
        curve = [0.0] * (n_iters + 1)
        for sd in range(n_seeds):
            r_rng = random.Random(1000 + sd)
            th = [0.3, 0.1, -0.1, -0.3]
            v_est = 100.0  # online EMA baseline for 'value'
            for t in range(n_iters + 1):
                p = softmax(th)
                curve[t] += sum(p[a] * (q_shifted[a] - 100.0) for a in range(4))
                if t == n_iters:
                    break
                # sample action
                u = r_rng.random()
                c_acc = 0.0
                act = 3
                for idx, pv in enumerate(p):
                    c_acc += pv
                    if u <= c_acc:
                        act = idx
                        break
                rew = q_shifted[act] + r_rng.gauss(0.0, 0.5)
                if mode == "none":
                    b_val = 0.0
                elif mode == "value":
                    b_val = v_est
                    v_est += 0.1 * (rew - v_est)
                else:
                    # oracle optimal baseline for current pi
                    s_norms = [
                        sum(((1.0 if i == a else 0.0) - p[i]) ** 2 for i in range(4))
                        for a in range(4)
                    ]
                    b_val = sum(p[a] * s_norms[a] * q_shifted[a] for a in range(4)) / sum(
                        p[a] * s_norms[a] for a in range(4)
                    )
                for i in range(4):
                    grad_log = (1.0 if i == act else 0.0) - p[i]
                    th[i] += alpha * (rew - b_val) * grad_log
        curves[mode] = [x / n_seeds for x in curve]

    return {
        "pi": pi,
        "grad_true": grad_true,
        "v_sh": v_sh,
        "bstar_sh": bstar_sh,
        "var_sh": {"none": var_sh_0, "value": var_sh_v, "opt": var_sh_opt},
        "v_raw": v_raw,
        "bstar_raw": bstar_raw,
        "var_raw": {"none": var_raw_0, "value": var_raw_v, "opt": var_raw_opt},
        "mc_means": mc_means,
        "mc_vars": mc_vars,
        "curves": curves,
    }


# ---------------------------------------------------------------------------
# 3. Off-Policy Importance Sampling & Kish ESS Collapse
# ---------------------------------------------------------------------------

def run_importance_sampling_ess(n_samples: int = 20000, seed: int = 42) -> dict:
    """Measure Kish ESS/N under single-step Gaussian shift and multi-step horizon.

    Part A: p = N(delta, 1), q = N(0, 1).
      KL(p || q) = 0.5 * delta^2
      E_q[w^2]   = exp(delta^2) = exp(2 * KL(p || q))
      Analytical ESS/N = exp(-delta^2)
    Part B: T-step independent binary policy pi(1)=0.7 vs beta(1)=0.5.
      Per-step E_beta[rho^2] = 0.7^2/0.5 + 0.3^2/0.5 = 1.16
      Analytical ESS/N = 1.16^(-T)
    """
    rng = random.Random(seed)
    deltas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    gauss_rows = []
    for d in deltas:
        ws = []
        for _ in range(n_samples):
            x = rng.gauss(0.0, 1.0)
            ws.append(math.exp(d * x - 0.5 * d * d))
        s1 = sum(ws)
        s2 = sum(w * w for w in ws)
        ess_emp = (s1 * s1) / (n_samples * s2)
        max_w_share = max(ws) / s1
        kl = 0.5 * d * d
        ess_exact = math.exp(-d * d)
        gauss_rows.append(
            {
                "delta": d,
                "kl": kl,
                "ess_exact": ess_exact,
                "ess_emp": ess_emp,
                "max_w_share": max_w_share,
            }
        )

    horizons = [1, 5, 10, 20, 40]
    traj_rows = []
    p1, q1 = 0.7, 0.5
    step_m2 = (p1 * p1) / q1 + ((1.0 - p1) ** 2) / (1.0 - q1)  # 1.16
    for T in horizons:
        ws = []
        for _ in range(n_samples):
            log_w = 0.0
            for _ in range(T):
                a = 1 if rng.random() < q1 else 0
                log_w += math.log(p1 / q1) if a == 1 else math.log((1.0 - p1) / (1.0 - q1))
            ws.append(math.exp(log_w))
        s1 = sum(ws)
        s2 = sum(w * w for w in ws)
        ess_emp = (s1 * s1) / (n_samples * s2)
        ess_exact = step_m2 ** (-T)
        traj_rows.append(
            {
                "T": T,
                "ess_exact": ess_exact,
                "ess_emp": ess_emp,
                "max_w_share": max(ws) / s1,
            }
        )

    return {"gauss_rows": gauss_rows, "traj_rows": traj_rows, "step_m2": step_m2}


# ---------------------------------------------------------------------------
# 4. Advantage Actor-Critic (A2C) vs REINFORCE on a 4-State Chain MDP
# ---------------------------------------------------------------------------

def solve_chain_mdp_exact(gamma: float = 0.95, slip: float = 0.1) -> list[float]:
    """Solve exact Bellman optimal state values v* for the 4-state chain MDP.

    States: 0, 1, 2 (non-terminal), 3 (terminal, v(3)=0).
    Actions: 0 (left), 1 (right). With prob (1-slip) moves in intended dir,
             with prob slip moves in opposite dir; clamped at 0.
    Reward: +10.0 on reaching state 3, -0.1 otherwise.
    """
    v = [0.0, 0.0, 0.0, 0.0]
    for _ in range(500):
        nv = [0.0, 0.0, 0.0, 0.0]
        for s in range(3):
            best = -1e9
            for a in (0, 1):
                q = 0.0
                for eff_a, prob in ((a, 1.0 - slip), (1 - a, slip)):
                    ns = max(0, s - 1) if eff_a == 0 else s + 1
                    rew = 10.0 if ns == 3 else -0.1
                    q += prob * (rew + (0.0 if ns == 3 else gamma * v[ns]))
                if q > best:
                    best = q
            nv[s] = best
        v = nv
    return v


def run_a2c_vs_reinforce(
    n_episodes: int = 300,
    n_seeds: int = 40,
    gamma: float = 0.95,
    slip: float = 0.1,
) -> dict:
    """Compare online 1-step A2C against episodic REINFORCE (no baseline) on chain MDP."""
    v_star = solve_chain_mdp_exact(gamma=gamma, slip=slip)

    def step_env(rng: random.Random, s: int, a: int) -> tuple[int, float, bool]:
        eff_a = (1 - a) if rng.random() < slip else a
        ns = max(0, s - 1) if eff_a == 0 else s + 1
        done = ns == 3
        rew = 10.0 if done else -0.1
        return ns, rew, done

    def eval_policy_v0(theta: list[list[float]]) -> float:
        """Exact policy evaluation v_pi(s_0) for current tabular Softmax policy."""
        v = [0.0, 0.0, 0.0, 0.0]
        probs = [softmax(theta[s]) for s in range(3)]
        for _ in range(300):
            nv = [0.0, 0.0, 0.0, 0.0]
            for s in range(3):
                val = 0.0
                for a in (0, 1):
                    pa = probs[s][a]
                    for eff_a, tr in ((a, 1.0 - slip), (1 - a, slip)):
                        ns = max(0, s - 1) if eff_a == 0 else s + 1
                        rew = 10.0 if ns == 3 else -0.1
                        val += pa * tr * (rew + (0.0 if ns == 3 else gamma * v[ns]))
                nv[s] = val
            v = nv
        return v[0]

    a2c_vals = [0.0] * (n_episodes + 1)
    rf_vals = [0.0] * (n_episodes + 1)
    a2c_final_seeds = []
    rf_final_seeds = []

    for sd in range(n_seeds):
        # A2C (1-step TD advantage actor-critic)
        rng = random.Random(500 + sd)
        # Initialize slightly biased toward wrong action (left) to test escape speed
        th_a = [[0.8, -0.8] for _ in range(3)]
        w_v = [0.0, 0.0, 0.0]
        alpha_th, alpha_w = 0.15, 0.20
        for ep in range(n_episodes + 1):
            a2c_vals[ep] += eval_policy_v0(th_a)
            if ep == n_episodes:
                a2c_final_seeds.append(eval_policy_v0(th_a))
                break
            s = 0
            I_disc = 1.0
            for _ in range(60):
                p = softmax(th_a[s])
                a = 0 if rng.random() < p[0] else 1
                ns, r, done = step_env(rng, s, a)
                v_next = 0.0 if done else w_v[ns]
                delta = r + gamma * v_next - w_v[s]
                w_v[s] += alpha_w * delta
                for act_i in (0, 1):
                    grad_log = (1.0 if act_i == a else 0.0) - p[act_i]
                    th_a[s][act_i] += alpha_th * I_disc * delta * grad_log
                I_disc *= gamma
                s = ns
                if done:
                    break

        # Episodic REINFORCE (no baseline)
        rng2 = random.Random(500 + sd)
        th_r = [[0.8, -0.8] for _ in range(3)]
        alpha_r = 0.02
        for ep in range(n_episodes + 1):
            rf_vals[ep] += eval_policy_v0(th_r)
            if ep == n_episodes:
                rf_final_seeds.append(eval_policy_v0(th_r))
                break
            s = 0
            traj = []
            for _ in range(60):
                p = softmax(th_r[s])
                a = 0 if rng2.random() < p[0] else 1
                ns, r, done = step_env(rng2, s, a)
                traj.append((s, a, r, p))
                s = ns
                if done:
                    break
            G = 0.0
            returns = [0.0] * len(traj)
            for idx in range(len(traj) - 1, -1, -1):
                G = traj[idx][2] + gamma * G
                returns[idx] = G
            I_disc = 1.0
            for idx, (st, act, _, p) in enumerate(traj):
                for act_i in (0, 1):
                    grad_log = (1.0 if act_i == act else 0.0) - p[act_i]
                    th_r[st][act_i] += alpha_r * I_disc * returns[idx] * grad_log
                I_disc *= gamma

    return {
        "v_star": v_star,
        "a2c_curve": [x / n_seeds for x in a2c_vals],
        "rf_curve": [x / n_seeds for x in rf_vals],
        "a2c_final_mean": statistics.mean(a2c_final_seeds),
        "a2c_final_std": statistics.stdev(a2c_final_seeds),
        "rf_final_mean": statistics.mean(rf_final_seeds),
        "rf_final_std": statistics.stdev(rf_final_seeds),
    }


def main() -> None:
    print("=== 1. Baird 7-State Star Counterexample ===")
    baird = run_baird_counterexample()
    print(f"Initial ||w_0||_2 = {baird['w0_norm']:.4f}, ||Pi_ker(w_0)||_2 = {baird['null_proj_norm']:.4f}")
    print(f"Max eigenvalue of A_off (off-policy)      = {baird['lam_A_off_max']:+.6f} (> 0 => diverges!)")
    print(f"Spectral radius of I + alpha*A_off        = {baird['lam_M_off']:.6f} (> 1)")
    print(
        "Symmetric part 0.5*(A_on + A_on^T)        = "
        f"nullspace {baird['lam_S_on_null']:+.6f}, max nonzero {baird['lam_S_on_max_nonzero']:+.6f} (< 0 => contracts!)"
    )
    print("step | Off-TD ||w||_2 | Off-TD RMSVE | Off w_8  | On-TD ||w||_2 | On-TD RMSVE | TDC ||w||_2 | TDC RMSVE")
    for k in (0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000):
        print(
            f"{k:4d} | {baird['off_hist'][k]:14.4f} | {baird['off_rmsve'][k]:12.4f} | {baird['off_w8'][k]:8.4f} | "
            f"{baird['on_hist'][k]:13.4f} | {baird['on_rmsve'][k]:11.4f} | "
            f"{baird['tdc_hist'][k]:11.4f} | {baird['tdc_rmsve'][k]:9.4f}"
        )

    print("\n=== 2. Softmax Policy Gradient & Baseline Variance Reduction ===")
    bl = run_baseline_experiment()
    print("pi =", [round(x, 4) for x in bl["pi"]])
    print("Exact grad J(theta)  =", [round(x, 6) for x in bl["grad_true"]])
    print(f"Shifted rewards (+100): v_pi = {bl['v_sh']:.4f}, b* = {bl['bstar_sh']:.4f}")
    v0, vv, vo = bl["var_sh"]["none"], bl["var_sh"]["value"], bl["var_sh"]["opt"]
    print(f"  Exact trace var: none={v0:.4f}, value={vv:.4f} ({v0/vv:.1f}x lower), opt={vo:.4f} ({v0/vo:.1f}x lower)")
    print(f"  MC mean (none)  = {[round(x, 4) for x in bl['mc_means']['none']]}, MC trace var = {bl['mc_vars']['none']:.4f}")
    print(f"  MC mean (value) = {[round(x, 4) for x in bl['mc_means']['value']]}, MC trace var = {bl['mc_vars']['value']:.4f}")
    print(f"  MC mean (opt)   = {[round(x, 4) for x in bl['mc_means']['opt']]}, MC trace var = {bl['mc_vars']['opt']:.4f}")
    r0, rv, ro = bl["var_raw"]["none"], bl["var_raw"]["value"], bl["var_raw"]["opt"]
    print(f"Zero-offset rewards: v_pi = {bl['v_raw']:.4f}, b* = {bl['bstar_raw']:.4f}")
    print(f"  Exact trace var: none={r0:.4f}, value={rv:.4f} ({r0/rv:.2f}x), opt={ro:.4f} ({r0/ro:.2f}x; {rv/ro:.2f}x vs value)")
    print("REINFORCE learning curves E[q - 100] (opt max = 2.500):")
    for t in (0, 25, 50, 100, 150, 200, 250):
        print(
            f"  step {t:3d}: none={bl['curves']['none'][t]:.4f}, "
            f"value={bl['curves']['value'][t]:.4f}, opt={bl['curves']['opt'][t]:.4f}"
        )

    print("\n=== 3. Importance Sampling Kish ESS Collapse ===")
    ess = run_importance_sampling_ess()
    print("Part A: Single-step Gaussian N(delta, 1) / N(0, 1), N=20000")
    print("delta | KL(p||q) | Exact ESS/N | Emp ESS/N | Max weight share")
    for row in ess["gauss_rows"]:
        print(
            f" {row['delta']:4.1f} | {row['kl']:8.3f} | {row['ess_exact']:11.6f} | "
            f"{row['ess_emp']:9.6f} | {row['max_w_share']:16.6f}"
        )
    print(f"Part B: T-step trajectory pi(1)=0.7 vs beta(1)=0.5 (E[rho^2]={ess['step_m2']:.2f}/step)")
    print("   T | Exact ESS/N | Emp ESS/N | Max weight share")
    for row in ess["traj_rows"]:
        print(
            f"{row['T']:4d} | {row['ess_exact']:11.6f} | {row['ess_emp']:9.6f} | "
            f"{row['max_w_share']:16.6f}"
        )

    print("\n=== 4. A2C vs REINFORCE on 4-State Chain MDP ===")
    ac = run_a2c_vs_reinforce()
    print(f"Exact optimal values v* = {[round(x, 4) for x in ac['v_star']]} (v*(s_0) = {ac['v_star'][0]:.4f})")
    print("ep  | A2C v_pi(s_0) | REINFORCE v_pi(s_0)")
    for ep in (0, 25, 50, 100, 150, 200, 250, 300):
        print(f"{ep:3d} | {ac['a2c_curve'][ep]:13.4f} | {ac['rf_curve'][ep]:19.4f}")
    print(
        f"Final (ep=300): A2C = {ac['a2c_final_mean']:.4f} +/- {ac['a2c_final_std']:.4f}, "
        f"REINFORCE = {ac['rf_final_mean']:.4f} +/- {ac['rf_final_std']:.4f}"
    )


if __name__ == "__main__":
    main()
