#!/usr/bin/env python3
"""MATH-17: MDP, Bellman Equations, and Dynamic Programming verification suite.

Zero third-party dependencies (Python standard library only).
All numbers reported in book/17-mdp-bellman-equations-and-dp.md and its six
figures are computed and asserted directly by this script.

Grid World setup (aligned with Shiyu Zhao, Mathematical Foundations of
Reinforcement Learning, Springer 2025, Ch. 1-4):
  - 5x5 grid: states s = 5*r + c for r, c in {0, 1, 2, 3, 4} (|S| = 25)
  - 5 deterministic actions (Stay-first tie breaking avoids coincidental moves
    before a value signal arrives):
      0: Stay  ( 0,  0)  "○"
      1: Up    (-1,  0)  "↑"
      2: Right ( 0,  1)  "→"
      3: Down  ( 1,  0)  "↓"
      4: Left  ( 0, -1)  "←"
  - Target cell:     (3, 2)
  - Forbidden cells: {(1, 1), (1, 2), (2, 2), (3, 1), (3, 3), (4, 1)}
  - Default rewards:
      r_target    = +1.0  (entering or staying at target)
      r_forbidden = -10.0 (entering or staying in a forbidden cell)
      r_boundary  = -1.0  (attempting to move outside the 5x5 grid; stays put)
      r_step      =  0.0  (moving to or staying on a normal cell)
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

ROWS = 5
COLS = 5
N_STATES = ROWS * COLS
TARGET = (3, 2)
FORBIDDEN = {(1, 1), (1, 2), (2, 2), (3, 1), (3, 3), (4, 1)}

ACTIONS: List[Tuple[int, int, str, str]] = [
    (0, 0, "○", "stay"),
    (-1, 0, "↑", "up"),
    (0, 1, "→", "right"),
    (1, 0, "↓", "down"),
    (0, -1, "←", "left"),
]
N_ACTIONS = len(ACTIONS)


def rc_to_s(r: int, c: int) -> int:
    return r * COLS + c


def s_to_rc(s: int) -> Tuple[int, int]:
    return divmod(s, COLS)


def step_model(
    s: int,
    a: int,
    r_target: float = 1.0,
    r_forb: float = -10.0,
    r_bound: float = -1.0,
    r_step: float = 0.0,
) -> Tuple[int, float]:
    """Deterministic transition model (s', r) for the 5x5 Grid World."""
    r, c = s_to_rc(s)
    dr, dc, _, _ = ACTIONS[a]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < ROWS and 0 <= nc < COLS):
        return s, r_bound
    if (nr, nc) == TARGET:
        return rc_to_s(nr, nc), r_target
    if (nr, nc) in FORBIDDEN:
        return rc_to_s(nr, nc), r_forb
    return rc_to_s(nr, nc), r_step


def build_transition_tables(
    r_target: float = 1.0,
    r_forb: float = -10.0,
    r_bound: float = -1.0,
    r_step: float = 0.0,
) -> Tuple[List[List[int]], List[List[float]]]:
    """Precompute next_state[s][a] and reward[s][a] for all 25 states and 5 actions."""
    next_s = [[0] * N_ACTIONS for _ in range(N_STATES)]
    rew = [[0.0] * N_ACTIONS for _ in range(N_STATES)]
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            ns, rw = step_model(s, a, r_target, r_forb, r_bound, r_step)
            next_s[s][a] = ns
            rew[s][a] = rw
    return next_s, rew


def policy_matrices(
    pi: Sequence[Sequence[float]],
    next_s: Sequence[Sequence[int]],
    rew: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[float]]:
    """Construct P_pi (|S|x|S| row-stochastic matrix) and r_pi (|S| vector)."""
    P = [[0.0] * N_STATES for _ in range(N_STATES)]
    r_pi = [0.0] * N_STATES
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            prob = pi[s][a]
            if prob != 0.0:
                P[s][next_s[s][a]] += prob
                r_pi[s] += prob * rew[s][a]
    return P, r_pi


def solve_linear_system(A: Sequence[Sequence[float]], b: Sequence[float]) -> List[float]:
    """Gaussian elimination with partial pivoting (pure Python, O(|S|^3))."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot_row][col]) < 1e-15:
            raise ValueError("Singular matrix in Gaussian elimination")
        M[col], M[pivot_row] = M[pivot_row], M[col]
        piv = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= piv
        for r in range(n):
            if r == col:
                continue
            factor = M[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def exact_policy_evaluation(
    pi: Sequence[Sequence[float]],
    gamma: float,
    next_s: Sequence[Sequence[int]],
    rew: Sequence[Sequence[float]],
) -> List[float]:
    """Closed-form solution v_pi = (I - gamma * P_pi)^{-1} r_pi via Gaussian elimination."""
    P, r_pi = policy_matrices(pi, next_s, rew)
    A = [
        [(1.0 if i == j else 0.0) - gamma * P[i][j] for j in range(N_STATES)]
        for i in range(N_STATES)
    ]
    return solve_linear_system(A, r_pi)


def l_inf(u: Sequence[float], v: Sequence[float]) -> float:
    return max(abs(a - b) for a, b in zip(u, v))


def mat_inf_norm(M: Sequence[Sequence[float]]) -> float:
    return max(sum(abs(x) for x in row) for row in M)


def bellman_expectation_backup(
    v: Sequence[float],
    P: Sequence[Sequence[float]],
    r_pi: Sequence[float],
    gamma: float,
) -> List[float]:
    return [
        r_pi[s] + gamma * sum(P[s][sp] * v[sp] for sp in range(N_STATES))
        for s in range(N_STATES)
    ]


def bellman_optimality_backup(
    v: Sequence[float],
    next_s: Sequence[Sequence[int]],
    rew: Sequence[Sequence[float]],
    gamma: float,
) -> Tuple[List[float], List[int]]:
    """Apply T* to v; returns (T* v, greedy deterministic action per state)."""
    v_new = [0.0] * N_STATES
    greedy = [0] * N_STATES
    for s in range(N_STATES):
        best_q = -1e300
        best_a = 0
        for a in range(N_ACTIONS):
            q = rew[s][a] + gamma * v[next_s[s][a]]
            if q > best_q + 1e-12:
                best_q = q
                best_a = a
        v_new[s] = best_q
        greedy[s] = best_a
    return v_new, greedy


def det_to_stoch_policy(det_pi: Sequence[int]) -> List[List[float]]:
    pi = [[0.0] * N_ACTIONS for _ in range(N_STATES)]
    for s, a in enumerate(det_pi):
        pi[s][a] = 1.0
    return pi


def experiment_1_bellman_equation(gamma: float = 0.9) -> Dict[str, object]:
    """Exp 1: Closed-form matrix inverse vs iterative policy evaluation under uniform policy."""
    next_s, rew = build_transition_tables()
    pi_unif = [[1.0 / N_ACTIONS] * N_ACTIONS for _ in range(N_STATES)]
    P, r_pi = policy_matrices(pi_unif, next_s, rew)

    # Verify row-stochasticity and ||gamma * P_pi||_inf == gamma < 1
    assert all(abs(sum(row) - 1.0) < 1e-15 for row in P)
    gamma_P = [[gamma * x for x in row] for row in P]
    norm_gamma_P = mat_inf_norm(gamma_P)
    assert abs(norm_gamma_P - gamma) < 1e-15

    v_exact = exact_policy_evaluation(pi_unif, gamma, next_s, rew)

    # Iterative policy evaluation from v_0 = 0
    v = [0.0] * N_STATES
    errors: List[float] = [l_inf(v, v_exact)]
    k_1e6 = None
    k_1e10 = None
    for k in range(1, 500):
        v = bellman_expectation_backup(v, P, r_pi, gamma)
        err = l_inf(v, v_exact)
        errors.append(err)
        if k_1e6 is None and err < 1e-6:
            k_1e6 = k
        if k_1e10 is None and err < 1e-10:
            k_1e10 = k
            break

    assert k_1e10 is not None and errors[-1] < 1e-10
    residual = l_inf(v_exact, bellman_expectation_backup(v_exact, P, r_pi, gamma))
    assert residual < 1e-13

    return {
        "gamma": gamma,
        "norm_gamma_P": norm_gamma_P,
        "v_exact": v_exact,
        "v_exact_min": min(v_exact),
        "v_exact_max": max(v_exact),
        "v_exact_target": v_exact[rc_to_s(*TARGET)],
        "v_exact_origin": v_exact[0],
        "k_1e6": k_1e6,
        "k_1e10": k_1e10,
        "final_err": errors[-1],
        "residual": residual,
        "errors_sample": [(k, errors[k]) for k in [0, 10, 25, 50, 100, 150, k_1e6, k_1e10]],
    }


def experiment_2_dp_algorithms(gamma: float = 0.9, tol: float = 1e-6) -> Dict[str, object]:
    """Exp 2: Compare VI (j=1), TPI (j=3,5,10), and exact PI (j=inf) from v_0 = 0."""
    next_s, rew = build_transition_tables()

    # Exact PI from all-stay policy (action 0) to verify policy improvement monotonicity
    det_pi = [0] * N_STATES
    pi_monotone_history: List[Tuple[int, List[float], List[int]]] = []
    for k in range(50):
        v_pi = exact_policy_evaluation(det_to_stoch_policy(det_pi), gamma, next_s, rew)
        if pi_monotone_history:
            prev_v = pi_monotone_history[-1][1]
            # Policy improvement theorem: elementwise v_{pi_{k+1}} >= v_{pi_k}
            assert all(nv >= ov - 1e-12 for nv, ov in zip(v_pi, prev_v))
        pi_monotone_history.append((k, v_pi, list(det_pi)))
        _, greedy = bellman_optimality_backup(v_pi, next_s, rew, gamma)
        if greedy == det_pi:
            break
        det_pi = greedy

    v_star = pi_monotone_history[-1][1]
    pi_star = pi_monotone_history[-1][2]
    Tv_star, greedy_star = bellman_optimality_backup(v_star, next_s, rew, gamma)
    assert l_inf(Tv_star, v_star) < 1e-12
    assert greedy_star == pi_star

    # Unified GPI / TPI(j) spectrum from v_0 = 0
    results: Dict[str, Dict[str, object]] = {}
    for j in [1, 3, 5, 10, None]:
        label = "VI (j=1)" if j == 1 else ("PI (j=inf)" if j is None else f"TPI (j={j})")
        v = [0.0] * N_STATES
        outer = 0
        q_backups = 0
        linear_solves = 0
        err_curve: List[float] = [l_inf(v, v_star)]
        policy_match_iter = None
        while err_curve[-1] >= tol and outer < 1000:
            outer += 1
            # Greedy policy improvement scans all |S|*|A| = 125 state-action pairs
            # and simultaneously yields the 1st evaluation iterate T* v_k
            v_one, greedy = bellman_optimality_backup(v, next_s, rew, gamma)
            q_backups += N_STATES * N_ACTIONS
            if policy_match_iter is None and greedy == pi_star:
                policy_match_iter = outer
            P_g, r_g = policy_matrices(det_to_stoch_policy(greedy), next_s, rew)
            if j is None:
                v_next = exact_policy_evaluation(det_to_stoch_policy(greedy), gamma, next_s, rew)
                linear_solves += 1
            else:
                v_next = v_one
                for _ in range(j - 1):
                    v_next = bellman_expectation_backup(v_next, P_g, r_g, gamma)
                    q_backups += N_STATES  # fixed-policy sweep evaluates 1 action per state
            # Elementwise monotonicity v_{k+1} >= v_k (since T* v_0 >= v_0 = 0)
            assert all(nv >= ov - 1e-12 for nv, ov in zip(v_next, v))
            v = v_next
            err_curve.append(l_inf(v, v_star))
        results[label] = {
            "j": j,
            "outer_iters": outer,
            "q_backups": q_backups,
            "linear_solves": linear_solves,
            "policy_match_iter": policy_match_iter,
            "final_err": err_curve[-1],
            "err_curve": err_curve,
        }

    return {
        "v_star": v_star,
        "pi_star": pi_star,
        "pi_from_stay_iters": len(pi_monotone_history) - 1,
        "pi_from_stay_errors": [l_inf(v, v_star) for _, v, _ in pi_monotone_history],
        "tpi_results": results,
    }


def experiment_3_affine_invariance(
    gamma: float = 0.9, a: float = 2.0, b: float = 5.0
) -> Dict[str, object]:
    """Exp 3: Verify Shiyu Zhao Sec. 3.5 reward affine transformation r' = a*r + b (a > 0)."""
    base = experiment_2_dp_algorithms(gamma=gamma)
    v_star: List[float] = base["v_star"]  # type: ignore[assignment]
    pi_star: List[int] = base["pi_star"]  # type: ignore[assignment]

    next_s, rew_aff = build_transition_tables(
        r_target=a * 1.0 + b,
        r_forb=a * (-10.0) + b,
        r_bound=a * (-1.0) + b,
        r_step=a * 0.0 + b,
    )
    det_pi = [0] * N_STATES
    for _ in range(50):
        v_pi = exact_policy_evaluation(det_to_stoch_policy(det_pi), gamma, next_s, rew_aff)
        _, greedy = bellman_optimality_backup(v_pi, next_s, rew_aff, gamma)
        if greedy == det_pi:
            break
        det_pi = greedy
    v_aff = exact_policy_evaluation(det_to_stoch_policy(det_pi), gamma, next_s, rew_aff)

    shift = b / (1.0 - gamma)
    v_pred = [a * v + shift for v in v_star]
    max_val_diff = l_inf(v_aff, v_pred)
    same_actions = sum(1 for x, y in zip(det_pi, pi_star) if x == y)

    assert same_actions == N_STATES, f"Expected 25/25 invariant, got {same_actions}"
    assert max_val_diff < 1e-10, f"Value formula mismatch: {max_val_diff}"

    # Non-affine perturbation counterexample: soften r_forb from -10 to -1 only
    next_s2, rew_mild = build_transition_tables(r_forb=-1.0)
    det_pi2 = [0] * N_STATES
    for _ in range(50):
        v_pi2 = exact_policy_evaluation(det_to_stoch_policy(det_pi2), gamma, next_s2, rew_mild)
        _, greedy2 = bellman_optimality_backup(v_pi2, next_s2, rew_mild, gamma)
        if greedy2 == det_pi2:
            break
        det_pi2 = greedy2
    changed_under_mild = sum(1 for x, y in zip(det_pi2, pi_star) if x != y)

    return {
        "a": a,
        "b": b,
        "shift": shift,
        "same_actions": same_actions,
        "max_val_diff": max_val_diff,
        "v_star_target": v_star[rc_to_s(*TARGET)],
        "v_aff_target": v_aff[rc_to_s(*TARGET)],
        "v_star_origin": v_star[0],
        "v_aff_origin": v_aff[0],
        "changed_under_mild_r_forb": changed_under_mild,
    }


def experiment_4_gamma_phase_transition() -> Dict[str, object]:
    """Exp 4: Scan gamma in {0.5, 0.9, 0.99} and locate critical threshold gamma_c."""
    next_s, rew = build_transition_tables()
    snapshots: Dict[float, Dict[str, object]] = {}

    for gamma in [0.5, 0.9, 0.99]:
        det_pi = [0] * N_STATES
        for _ in range(60):
            v_pi = exact_policy_evaluation(det_to_stoch_policy(det_pi), gamma, next_s, rew)
            _, greedy = bellman_optimality_backup(v_pi, next_s, rew, gamma)
            if greedy == det_pi:
                break
            det_pi = greedy
        v_star = exact_policy_evaluation(det_to_stoch_policy(det_pi), gamma, next_s, rew)

        entering_forb: List[Tuple[int, int]] = []
        for s in range(N_STATES):
            rc = s_to_rc(s)
            if rc in FORBIDDEN or rc == TARGET:
                continue
            ns = next_s[s][det_pi[s]]
            if s_to_rc(ns) in FORBIDDEN:
                entering_forb.append(rc)

        s30 = rc_to_s(3, 0)
        q_safe_30 = (gamma**13) / (1.0 - gamma)
        q_risky_30 = -10.0 + gamma / (1.0 - gamma)
        detour_cost_30 = (gamma - gamma**13) / (1.0 - gamma)

        snapshots[gamma] = {
            "v_star": v_star,
            "pi_star": det_pi,
            "v_target": v_star[rc_to_s(*TARGET)],
            "v_origin": v_star[0],
            "v_30": v_star[s30],
            "action_30": ACTIONS[det_pi[s30]][2],
            "q_safe_30": q_safe_30,
            "q_risky_30": q_risky_30,
            "detour_cost_30": detour_cost_30,
            "entering_forb": entering_forb,
            "n_entering_forb": len(entering_forb),
        }

    # Bisection for exact critical gamma_c where (gamma - gamma^13)/(1 - gamma) = 10
    lo, hi = 0.9, 0.9999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (mid - mid**13) / (1.0 - mid) < 10.0:
            lo = mid
        else:
            hi = mid
    gamma_c = 0.5 * (lo + hi)
    assert abs((gamma_c - gamma_c**13) / (1.0 - gamma_c) - 10.0) < 1e-11

    return {
        "snapshots": snapshots,
        "gamma_c": gamma_c,
    }


def experiment_5_contraction_check(gamma: float = 0.9, trials: int = 1000) -> Dict[str, object]:
    """Exp 5: Verify ||T* u - T* w||_inf <= gamma ||u - w||_inf across 1000 random pairs."""
    next_s, rew = build_transition_tables()
    rng = random.Random(202517)
    max_ratio = 0.0
    for _ in range(trials):
        u = [rng.uniform(-20.0, 20.0) for _ in range(N_STATES)]
        w = [rng.uniform(-20.0, 20.0) for _ in range(N_STATES)]
        d_in = l_inf(u, w)
        Tu, _ = bellman_optimality_backup(u, next_s, rew, gamma)
        Tw, _ = bellman_optimality_backup(w, next_s, rew, gamma)
        ratio = l_inf(Tu, Tw) / d_in
        assert ratio <= gamma + 1e-12
        if ratio > max_ratio:
            max_ratio = ratio
    return {"trials": trials, "gamma": gamma, "max_ratio": max_ratio}


def format_grid(v: Sequence[float], pi: Sequence[int]) -> str:
    lines = []
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            s = rc_to_s(r, c)
            sym = "★" if (r, c) == TARGET else ACTIONS[pi[s]][2]
            tag = "X" if (r, c) in FORBIDDEN else " "
            cells.append(f"{sym}{tag}({v[s]:6.2f})")
        lines.append("  " + "  ".join(cells))
    return "\n".join(lines)


if __name__ == "__main__":
    print("=== Experiment 1: Bellman Equation (Uniform Policy, gamma=0.9) ===")
    e1 = experiment_1_bellman_equation(0.9)
    print(f"||gamma * P_pi||_inf = {e1['norm_gamma_P']:.4f}")
    print(f"Exact solve residual = {e1['residual']:.2e}")
    print(
        f"v_pi(origin 0,0) = {e1['v_exact_origin']:.6f}, "
        f"v_pi(target 3,2) = {e1['v_exact_target']:.6f}, "
        f"min = {e1['v_exact_min']:.6f}, max = {e1['v_exact_max']:.6f}"
    )
    print(
        f"Iterative PE: k(<1e-6) = {e1['k_1e6']}, k(<1e-10) = {e1['k_1e10']}, "
        f"err = {e1['final_err']:.2e}"
    )
    print("Error checkpoints:", [(k, round(val, 8)) for k, val in e1["errors_sample"]])

    print("\n=== Experiment 2: VI vs TPI vs PI (gamma=0.9, tol=1e-6) ===")
    e2 = experiment_2_dp_algorithms(0.9, 1e-6)
    print(f"PI from all-stay policy converged in {e2['pi_from_stay_iters']} policy improvements")
    for name, info in e2["tpi_results"].items():
        print(
            f"  {name:12s} | outer={info['outer_iters']:3d} | q_backups={info['q_backups']:5d} "
            f"| lin_solves={info['linear_solves']:2d} | pi* at iter {info['policy_match_iter']:2d} "
            f"| final_err={info['final_err']:.2e}"
        )
    print("\nSelected curve checkpoints (outer iter k -> ||v_k - v*||_inf):")
    for name in ["VI (j=1)", "TPI (j=5)", "TPI (j=10)", "PI (j=inf)"]:
        c = e2["tpi_results"][name]["err_curve"]
        pts = [(k, round(c[k], 4)) for k in range(len(c)) if k in {0, 2, 4, 6, 8, 10, 12, 14, 15, 16, 20, 25, 31, 40, 60, 80, 100, 153}]
        print(f"  {name:12s}: {pts}")

    print("\nOptimal Grid (gamma=0.9):")
    print(format_grid(e2["v_star"], e2["pi_star"]))

    print("\n=== Experiment 3: Affine Reward Transformation r' = 2r + 5 (gamma=0.9) ===")
    e3 = experiment_3_affine_invariance(0.9, 2.0, 5.0)
    print(
        f"Invariant states: {e3['same_actions']}/25, "
        f"max|v'^* - (2v^* + 50)| = {e3['max_val_diff']:.2e}"
    )
    print(
        f"Target: {e3['v_star_target']:.4f} -> {e3['v_aff_target']:.4f}; "
        f"Origin: {e3['v_star_origin']:.4f} -> {e3['v_aff_origin']:.4f}"
    )
    print(
        f"Non-affine counterexample (r_forb -10 -> -1): "
        f"{e3['changed_under_mild_r_forb']}/25 states change action"
    )

    print("\n=== Experiment 4: Discount Factor Phase Transition ===")
    e4 = experiment_4_gamma_phase_transition()
    print(f"Critical threshold gamma_c = {e4['gamma_c']:.6f}")
    for g, snap in e4["snapshots"].items():
        print(
            f"  gamma={g:4.2f} | v*(T)={snap['v_target']:6.2f} | v*(0,0)={snap['v_origin']:7.4f} "
            f"| cell (3,0): action={snap['action_30']}, q_safe={snap['q_safe_30']:7.4f}, "
            f"q_risky={snap['q_risky_30']:7.4f}, detour_cost={snap['detour_cost_30']:7.4f} "
            f"| normal cells entering forbidden={snap['n_entering_forb']} {snap['entering_forb']}"
        )
    print("\nOptimal Grid (gamma=0.99):")
    print(format_grid(e4["snapshots"][0.99]["v_star"], e4["snapshots"][0.99]["pi_star"]))

    print("\n=== Experiment 5: Contraction Ratio Verification (1000 random pairs) ===")
    e5 = experiment_5_contraction_check(0.9, 1000)
    print(f"Trials={e5['trials']}, gamma={e5['gamma']}, max empirical ratio = {e5['max_ratio']:.6f}")
