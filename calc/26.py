#!/usr/bin/env python3
"""MATH-26 numerical verification script (Python standard library only).

Covers five experiments:
1. EWMA half-life, 90% step rise time, single-spike suppression, and white-noise variance factor.
2. Delayed discrete-time autoscaling feedback loop (d in {0, 2, 4}): pure P (steady-state offset),
   PI (zero static error, unstable under high gain + delay), PID (same-gain derivative damping
   stabilizing delayed loop + tuned PID), exact unwrapped Nyquist gain/phase margins, and
   integrator anti-windup under actuator saturation.
3. Two-flow bottleneck TCP phase plane: AIMD (Reno b=0.5 & CUBIC-like b=0.7) vs AIAD vs MIMD,
   verifying exponential fairness convergence (Chiu & Jain 1989).
4. Pure-Python DFT spectral decomposition of a 336-hour (14-day) QPS time series with
   24h/168h seasonality, Gaussian noise, and burst spikes, verifying Parseval's identity.
5. 100-Pod 1D bin packing (FF, BF, FFD vs LP volume bound and Dosa's 11/9 OPT + 6/9 tight bound,
   plus an exact 30-item 11/9 tightness witness) and 2D CPU+Memory complementary vector packing.
"""

from __future__ import annotations

import math
import random
import statistics
import time


# ---------------------------------------------------------------------------
# Experiment 1: EWMA response, half-life, spike suppression, variance factor
# ---------------------------------------------------------------------------
def exp_ewma() -> dict:
    """Verify EWMA analytical formulas against discrete simulation for alpha in {0.05, 0.125, 0.2, 0.5}.

    Formulas:
      y_t = alpha * x_t + (1 - alpha) * y_{t-1}
      half-life h_{1/2} = ln(0.5) / ln(1 - alpha)
      step 90% rise time t_90 = ln(0.1) / ln(1 - alpha)
      single-point impulse peak fraction = alpha (suppression = 1 - alpha)
      asymptotic white-noise variance ratio Var(y_inf) / sigma^2 = alpha / (2 - alpha)
    """
    alphas = [0.05, 0.125, 0.2, 0.5]
    rows = []
    step_trajectories = {}
    spike_trajectories = {}

    for alpha in alphas:
        half_life = math.log(0.5) / math.log(1.0 - alpha)
        t90_exact = math.log(0.1) / math.log(1.0 - alpha)
        t90_steps = math.ceil(t90_exact)
        var_ratio = alpha / (2.0 - alpha)
        suppression = 1.0 - alpha

        # Step response simulation: x_t = 1 for t >= 1, y_0 = 0
        y = 0.0
        traj_step = [(0, y)]
        first_90 = None
        for t in range(1, 61):
            y = alpha * 1.0 + (1.0 - alpha) * y
            traj_step.append((t, y))
            if first_90 is None and y >= 0.9:
                first_90 = t
        assert first_90 == t90_steps, f"mismatch {first_90} != {t90_steps}"
        assert abs(traj_step[20][1] - (1.0 - (1.0 - alpha) ** 20)) < 1e-14

        # Single-point spike simulation: baseline 1.0, spike +10.0 at t=5 (x_5 = 11.0)
        y = 1.0
        traj_spike = [(0, y)]
        for t in range(1, 31):
            x = 11.0 if t == 5 else 1.0
            y = alpha * x + (1.0 - alpha) * y
            traj_spike.append((t, y))
        peak_dev = max(val - 1.0 for _, val in traj_spike)
        assert abs(peak_dev - 10.0 * alpha) < 1e-12

        rows.append(
            {
                "alpha": alpha,
                "half_life": half_life,
                "t90_exact": t90_exact,
                "t90_steps": t90_steps,
                "spike_peak": 1.0 + peak_dev,
                "spike_suppression": suppression,
                "var_ratio": var_ratio,
                "std_ratio": math.sqrt(var_ratio),
                "step_t5": traj_step[5][1],
                "step_t10": traj_step[10][1],
                "step_t20": traj_step[20][1],
            }
        )
        step_trajectories[alpha] = traj_step
        spike_trajectories[alpha] = traj_spike

    return {
        "rows": rows,
        "step_trajectories": step_trajectories,
        "spike_trajectories": spike_trajectories,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Delayed discrete-time autoscaling (P, PI, PID + anti-windup)
# ---------------------------------------------------------------------------
def _simulate_autoscale(
    controller: str,
    delay: int,
    kp: float,
    ki: float = 0.0,
    kd: float = 0.0,
    gamma: float = 0.5,
    n_base: float = 10.0,
    n_min: float = 4.0,
    n_max: float = 32.0,
    anti_windup: bool = True,
    load_profile: list[float] | None = None,
    steps: int = 80,
) -> dict:
    """Discrete-time autoscaling plant with measurement/startup delay d.

    Plant dynamics:
      N_{t+1} = (1 - gamma) * N_t + gamma * u_{t - d}
    where u_t is the desired replica command computed from observed deficit
      e_t = Q_t / c0 - N_t  (c0 = 10 QPS/replica at target utilization u* = 0.625,
                             max capacity per replica = 16 QPS).
    Step load: Q_t = 100 QPS for t < 5, Q_t = 150 QPS for t >= 5 (ideal N* = 15.0).
    Proxy service latency (M/M/1-style):
      u = Q_t / (16 * N_t),  L_t = 10 / (1 - min(u, 0.975)) ms.
    """
    c0 = 10.0
    c_max = 16.0
    if load_profile is None:
        load_profile = [100.0 if t < 5 else 150.0 for t in range(steps + 1)]
    target_final = load_profile[-1] / c0

    n_curr = n_base
    u_hist = [n_base] * (delay + 1)
    integ = 0.0
    prev_n = n_base

    n_traj = []
    lat_traj = []
    u_traj = []

    for t in range(steps + 1):
        q = load_profile[t]
        n_target = q / c0
        err = n_target - n_curr
        util = q / (c_max * max(n_curr, 1e-6))
        lat = 10.0 / (1.0 - min(util, 0.975))

        n_traj.append(n_curr)
        lat_traj.append(lat)

        # Derivative on measurement (-dN/dt) avoids step-change derivative kick
        dn = n_curr - prev_n
        prev_n = n_curr

        if controller == "P":
            u_raw = n_base + kp * err
        elif controller == "PI":
            integ_cand = integ + err
            u_raw = n_base + kp * err + ki * integ_cand
            if anti_windup and (
                (u_raw > n_max and err > 0) or (u_raw < n_min and err < 0)
            ):
                u_raw = n_base + kp * err + ki * integ
            else:
                integ = integ_cand
        elif controller == "PID":
            integ_cand = integ + err
            u_raw = n_base + kp * err + ki * integ_cand - kd * dn
            if anti_windup and (
                (u_raw > n_max and err > 0) or (u_raw < n_min and err < 0)
            ):
                u_raw = n_base + kp * err + ki * integ - kd * dn
            else:
                integ = integ_cand
        else:
            raise ValueError(f"Unknown controller {controller}")

        u_cmd = max(n_min, min(n_max, u_raw))
        u_traj.append(u_cmd)
        u_hist.append(u_cmd)

        u_delayed = u_hist[-1 - delay]
        n_curr = (1.0 - gamma) * n_curr + gamma * u_delayed

    post = n_traj[5:]
    step_size = max(target_final - n_base, 1e-6)
    peak_n = max(post)
    overshoot_pct = max(0.0, (peak_n - target_final) / step_size) * 100.0
    final_n = n_traj[-1]
    steady_err = target_final - final_n
    peak_lat = max(lat_traj[5:])
    final_lat = lat_traj[-1]
    osc_amp_end = max(n_traj[-20:]) - min(n_traj[-20:])

    # Settling time into +-0.15 band around target_final (requires staying inside to the end)
    if osc_amp_end > 0.30 or abs(final_n - target_final) > 0.15:
        settling_t = None
    else:
        settling_t = 0
        for idx in range(len(n_traj) - 1, 4, -1):
            if abs(n_traj[idx] - target_final) > 0.15:
                settling_t = idx + 1 - 5
                break

    return {
        "controller": controller,
        "delay": delay,
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "n_traj": n_traj,
        "lat_traj": lat_traj,
        "u_traj": u_traj,
        "peak_n": peak_n,
        "overshoot_pct": overshoot_pct,
        "final_n": final_n,
        "steady_err": steady_err,
        "peak_lat": peak_lat,
        "final_lat": final_lat,
        "settling_steps": settling_t,
        "osc_amp_end": osc_amp_end,
    }


def _nyquist_margins(
    delay: int, kp: float, ki: float, kd: float, gamma: float = 0.5
) -> dict:
    """Evaluate unwrapped discrete open-loop frequency response L(e^{jw}) = C(e^{jw}) * P(e^{jw}).

    Plant: P(z) = gamma * z^{-d} / (z - (1 - gamma))
    Controller: C_eff(z) = kp + ki * z / (z - 1) + kd * (1 - z^{-1})
    Phase is continuously unwrapped from w -> 0+ so negative phase margin indicates instability.
    """
    n_grid = 20000
    gain_margin = float("inf")
    phase_margin_deg = float("inf")
    w_gc = None
    w_pc = None

    # Starting unwrapped phase near w -> 0+: -pi/2 if integrator present else 0
    w0 = math.pi / n_grid
    z0 = complex(math.cos(w0), math.sin(w0))
    l0 = (kp + ki * z0 / (z0 - 1.0) + kd * (1.0 - z0 ** (-1))) * (
        gamma * (z0 ** (-delay)) / (z0 - (1.0 - gamma))
    )
    prev_raw = math.atan2(l0.imag, l0.real)
    unwrapped = prev_raw
    if ki > 0 and unwrapped > 0:
        unwrapped -= 2.0 * math.pi
    prev_mag = abs(l0)
    prev_unwrapped = unwrapped

    for i in range(2, n_grid):
        w = math.pi * i / n_grid
        z = complex(math.cos(w), math.sin(w))
        p_z = gamma * (z ** (-delay)) / (z - (1.0 - gamma))
        c_z = kp + ki * z / (z - 1.0) + kd * (1.0 - z ** (-1))
        l_z = c_z * p_z

        raw = math.atan2(l_z.imag, l_z.real)
        delta = raw - prev_raw
        while delta > math.pi:
            delta -= 2.0 * math.pi
        while delta < -math.pi:
            delta += 2.0 * math.pi
        unwrapped += delta
        mag = abs(l_z)

        # Gain crossover: |L| crosses 1 from above
        if prev_mag >= 1.0 > mag:
            pm = (math.pi + unwrapped) * 180.0 / math.pi
            if pm < phase_margin_deg:
                phase_margin_deg = pm
                w_gc = w

        # Phase crossover: unwrapped phase crosses -pi downward
        if prev_unwrapped > -math.pi >= unwrapped:
            gm = 1.0 / mag if mag > 0 else float("inf")
            if gm < gain_margin:
                gain_margin = gm
                w_pc = w

        prev_raw = raw
        prev_unwrapped = unwrapped
        prev_mag = mag

    return {
        "gain_margin": gain_margin,
        "phase_margin_deg": phase_margin_deg,
        "w_gc": w_gc,
        "w_pc": w_pc,
    }


def exp_pid_autoscaling() -> dict:
    """Compare pure P, PI, same-gain PID, and conservative PID across delays d in {0, 2, 4},
    plus anti-windup under actuator saturation.
    """
    # Step: Q = 100 -> 150 QPS (N: 10 -> 15, step size = 5).
    # Pure P (Kp = 1.50): analytic steady-state error = 5 / (1 + 1.5) = 2.00 replicas -> N_inf = 13.00.
    # PI (Kp = 0.65, Ki = 0.35): zero static error at d=0, high overshoot at d=2, unstable (PM<0) at d=4.
    # PID-same (Kp = 0.65, Ki = 0.35, Kd = 0.65): pure derivative damping with identical Kp, Ki rescues d=4!
    # PID-tuned (Kp = 0.35, Ki = 0.14, Kd = 0.35): delay-matched PID with near-zero overshoot even at d=4.
    configs = [
        ("P", 0, 1.50, 0.00, 0.00),
        ("P", 2, 1.50, 0.00, 0.00),
        ("P", 4, 1.50, 0.00, 0.00),
        ("PI", 0, 0.65, 0.35, 0.00),
        ("PI", 2, 0.65, 0.35, 0.00),
        ("PI", 4, 0.65, 0.35, 0.00),
        ("PID", 0, 0.65, 0.35, 0.65),
        ("PID", 2, 0.65, 0.35, 0.65),
        ("PID", 4, 0.65, 0.35, 0.65),
        ("PID", 4, 0.35, 0.14, 0.35),
    ]
    results = []
    for ctrl, d, kp, ki, kd in configs:
        sim = _simulate_autoscale(ctrl, d, kp, ki, kd, steps=80)
        margins = _nyquist_margins(d, kp, ki, kd)
        sim.update(margins)
        results.append(sim)

    # Anti-windup saturation experiment:
    # Burst to Q=280 (ideal 28 replicas) for t in [5, 24] while cluster cap N_max=20,
    # then drop back to Q=140 (ideal 14 replicas) for t in [25, 80], d=1.
    burst_profile = [
        100.0 if t < 5 else (280.0 if t < 25 else 140.0) for t in range(81)
    ]
    aw_off = _simulate_autoscale(
        "PID",
        delay=1,
        kp=0.40,
        ki=0.20,
        kd=0.25,
        n_max=20.0,
        anti_windup=False,
        load_profile=burst_profile,
        steps=80,
    )
    aw_on = _simulate_autoscale(
        "PID",
        delay=1,
        kp=0.40,
        ki=0.20,
        kd=0.25,
        n_max=20.0,
        anti_windup=True,
        load_profile=burst_profile,
        steps=80,
    )

    def _recovery_steps(traj: list[float]) -> int | None:
        for t in range(25, len(traj)):
            if abs(traj[t] - 14.0) <= 0.5:
                return t - 25
        return None

    return {
        "runs": results,
        "anti_windup": {
            "off_traj": aw_off["n_traj"],
            "on_traj": aw_on["n_traj"],
            "off_recovery_steps": _recovery_steps(aw_off["n_traj"]),
            "on_recovery_steps": _recovery_steps(aw_on["n_traj"]),
            "off_t35": aw_off["n_traj"][35],
            "on_t35": aw_on["n_traj"][35],
            "off_stuck_at_cap_steps": sum(1 for v in aw_off["n_traj"][25:] if v >= 19.8),
            "on_stuck_at_cap_steps": sum(1 for v in aw_on["n_traj"][25:] if v >= 19.8),
        },
    }


# ---------------------------------------------------------------------------
# Experiment 3: TCP AIMD vs AIAD vs MIMD phase plane (Chiu & Jain 1989)
# ---------------------------------------------------------------------------
def _jain_index(x1: float, x2: float) -> float:
    denom = 2.0 * (x1 * x1 + x2 * x2)
    return ((x1 + x2) ** 2) / denom if denom > 0 else 1.0


def _run_cc_rule(
    mode: str,
    cap: float = 100.0,
    x0: tuple[float, float] = (15.0, 65.0),
    steps: int = 160,
    a_inc: float = 2.0,
    b_dec: float = 0.5,
    d_dec: float = 4.0,
    u_inc: float = 1.15,
) -> dict:
    x1, x2 = x0
    pts = [(x1, x2)]
    jains = [_jain_index(x1, x2)]
    epochs = 0

    for _ in range(steps):
        if x1 + x2 <= cap:
            if mode in ("AIMD", "AIAD"):
                x1 += a_inc
                x2 += a_inc
            elif mode == "MIMD":
                x1 *= u_inc
                x2 *= u_inc
        else:
            epochs += 1
            if mode in ("AIMD", "MIMD"):
                x1 *= b_dec
                x2 *= b_dec
            elif mode == "AIAD":
                x1 = max(1.0, x1 - d_dec)
                x2 = max(1.0, x2 - d_dec)
        pts.append((x1, x2))
        jains.append(_jain_index(x1, x2))

    late_utils = [min(p[0] + p[1], cap) / cap for p in pts[steps // 2 :]]
    step_999 = next((i for i, j in enumerate(jains) if j >= 0.999), None)

    return {
        "mode": mode,
        "b_dec": b_dec,
        "points": pts,
        "jains": jains,
        "epochs": epochs,
        "initial_jain": jains[0],
        "final_jain": jains[-1],
        "final_pt": pts[-1],
        "final_diff": abs(pts[-1][0] - pts[-1][1]),
        "final_ratio": pts[-1][1] / max(pts[-1][0], 1e-9),
        "step_jain_999": step_999,
        "late_avg_util": statistics.mean(late_utils),
    }


def exp_aimd_phase_plane() -> dict:
    """Compare AIMD (Reno b=0.5, CUBIC-like b=0.7), AIAD, and MIMD on a 100 Mbps bottleneck."""
    return {
        "AIMD_0.5": _run_cc_rule("AIMD", b_dec=0.5, steps=160),
        "AIMD_0.7": _run_cc_rule("AIMD", b_dec=0.7, steps=160),
        "AIAD": _run_cc_rule("AIAD", d_dec=4.0, steps=160),
        "MIMD": _run_cc_rule("MIMD", u_inc=1.15, b_dec=0.5, steps=160),
    }


# ---------------------------------------------------------------------------
# Experiment 4: Pure-Python DFT on 336-hour (14-day) QPS series + Parseval
# ---------------------------------------------------------------------------
def dft_real(x: list[float]) -> list[complex]:
    """Direct O(N^2) Discrete Fourier Transform via orthogonal trigonometric projection."""
    n = len(x)
    two_pi_over_n = 2.0 * math.pi / n
    out = []
    for k in range(n):
        re = 0.0
        im = 0.0
        ang_step = two_pi_over_n * k
        for t, val in enumerate(x):
            ang = ang_step * t
            re += val * math.cos(ang)
            im -= val * math.sin(ang)
        out.append(complex(re, im))
    return out


def idft_real(X: list[complex]) -> list[float]:
    """Inverse DFT returning real part."""
    n = len(X)
    two_pi_over_n = 2.0 * math.pi / n
    out = []
    for t in range(n):
        acc = 0.0
        ang_step = two_pi_over_n * t
        for k, ck in enumerate(X):
            ang = ang_step * k
            acc += ck.real * math.cos(ang) - ck.imag * math.sin(ang)
        out.append(acc / n)
    return out


def exp_dft_timeseries() -> dict:
    """336-hour (14-day) QPS series with 168h weekly, 24h daily, 12h harmonic, noise, and 3 spikes."""
    n = 336
    rng = random.Random(42)
    spikes = {82: 450.0, 195: 600.0, 290: 520.0}

    signal = []
    for t in range(n):
        val = (
            1000.0
            + 180.0 * math.cos(2.0 * math.pi * 2 * t / n - 0.6)
            + 320.0 * math.cos(2.0 * math.pi * 14 * t / n - 1.2)
            + 90.0 * math.cos(2.0 * math.pi * 28 * t / n + 0.4)
            + rng.gauss(0.0, 25.0)
            + spikes.get(t, 0.0)
        )
        signal.append(val)

    X = dft_real(signal)

    time_energy = sum(v * v for v in signal)
    freq_energy = sum((c.real * c.real + c.imag * c.imag) for c in X) / n
    parseval_rel_err = abs(time_energy - freq_energy) / time_energy
    assert parseval_rel_err < 1e-12

    ac_total = sum((X[k].real ** 2 + X[k].imag ** 2) for k in range(1, n)) / n
    onesided = []
    for k in range(1, n // 2 + 1):
        mag2 = X[k].real ** 2 + X[k].imag ** 2
        bin_energy = (mag2 / n) if k == n // 2 else (2.0 * mag2 / n)
        amp = (math.sqrt(mag2) / n) if k == n // 2 else (2.0 * math.sqrt(mag2) / n)
        onesided.append(
            {
                "k": k,
                "period_h": n / k,
                "amp": amp,
                "energy": bin_energy,
                "ac_share_pct": 100.0 * bin_energy / ac_total,
            }
        )

    top_bins = sorted(onesided, key=lambda r: r["energy"], reverse=True)[:8]

    keep = {0, 2, 14, 28, n - 2, n - 14, n - 28}
    X_filt = [X[k] if k in keep else 0j for k in range(n)]
    baseline = idft_real(X_filt)
    residuals = [signal[t] - baseline[t] for t in range(n)]
    res_med = statistics.median(residuals)
    mad = statistics.median(abs(r - res_med) for r in residuals)
    robust_sigma = 1.4826 * mad
    detected = [
        (t, residuals[t], (residuals[t] - res_med) / robust_sigma)
        for t in range(n)
        if abs(residuals[t] - res_med) > 5.0 * robust_sigma
    ]

    raw_mean = statistics.mean(signal)
    raw_std = statistics.stdev(signal)
    raw_spike_z = {t: (signal[t] - raw_mean) / raw_std for t in spikes}

    return {
        "n": n,
        "dc_mean": X[0].real / n,
        "time_energy": time_energy,
        "freq_energy": freq_energy,
        "parseval_rel_err": parseval_rel_err,
        "ac_total_energy": ac_total,
        "top_bins": top_bins,
        "onesided": onesided,
        "periodic_ac_share_pct": sum(
            r["ac_share_pct"] for r in onesided if r["k"] in {2, 14, 28}
        ),
        "robust_sigma": robust_sigma,
        "detected_spikes": detected,
        "raw_spike_z": raw_spike_z,
        "signal": signal,
        "baseline": baseline,
    }


# ---------------------------------------------------------------------------
# Experiment 5: 1D (100 Pods) & 2D (CPU+Memory) Bin Packing
# ---------------------------------------------------------------------------
def _pack_1d_ff(items: list[float], cap: float = 1.0) -> list[float]:
    bins: list[float] = []
    for s in items:
        for i, used in enumerate(bins):
            if used + s <= cap + 1e-12:
                bins[i] = used + s
                break
        else:
            bins.append(s)
    return bins


def _pack_1d_bf(items: list[float], cap: float = 1.0) -> list[float]:
    bins: list[float] = []
    for s in items:
        best_i = -1
        best_rem = cap + 1.0
        for i, used in enumerate(bins):
            rem = cap - (used + s)
            if rem >= -1e-12 and rem < best_rem:
                best_rem = rem
                best_i = i
        if best_i >= 0:
            bins[best_i] += s
        else:
            bins.append(s)
    return bins


def _pack_2d(
    items: list[tuple[float, float]], strategy: str, cap: tuple[float, float] = (1.0, 1.0)
) -> list[tuple[float, float]]:
    """2D CPU+Memory bin packing strategies:
    - 'ff': arrival-order First-Fit
    - 'ffd_sum': sort by cpu+mem descending, then First-Fit
    - 'dot_product': Tetris-style complementary packing: iteratively pick the feasible bin
                     whose remaining capacity vector (rc, rm) maximizes normalized dot product
                     with the pod demand vector (c, m), pairing CPU-heavy with Memory-heavy pods.
    """
    ordered = list(items)
    if strategy == "ffd_sum":
        ordered.sort(key=lambda x: x[0] + x[1], reverse=True)
    elif strategy == "dot_product":
        # Interleave/pair by dominant resource descending, selecting bin by cosine alignment
        ordered.sort(key=lambda x: max(x[0], x[1]), reverse=True)

    bins: list[list[float]] = []
    if strategy in ("ff", "ffd_sum"):
        for c, m in ordered:
            placed = False
            for b in bins:
                if b[0] + c <= cap[0] + 1e-12 and b[1] + m <= cap[1] + 1e-12:
                    b[0] += c
                    b[1] += m
                    placed = True
                    break
            if not placed:
                bins.append([c, m])
    elif strategy == "dot_product":
        # Bin-centric complementary packing (Tetris-style): open a bin with the largest
        # remaining unplaced pod, then greedily pack the unplaced pod with highest dot-product
        # alignment against the bin's remaining capacity vector (rc, rm).
        remaining = list(ordered)
        while remaining:
            c0, m0 = remaining.pop(0)
            used_c, used_m = c0, m0
            while True:
                rc, rm = cap[0] - used_c, cap[1] - used_m
                best_idx = -1
                best_score = -1.0
                for idx, (c, m) in enumerate(remaining):
                    if c <= rc + 1e-12 and m <= rm + 1e-12:
                        score = rc * c + rm * m
                        if score > best_score:
                            best_score = score
                            best_idx = idx
                if best_idx < 0:
                    break
                c_add, m_add = remaining.pop(best_idx)
                used_c += c_add
                used_m += m_add
            bins.append([used_c, used_m])
    else:
        raise ValueError(strategy)

    return [(b[0], b[1]) for b in bins]


def exp_bin_packing() -> dict:
    """100 heterogeneous Pods 1D bin packing + exact Dosa 11/9 witness + 2D CPU/Memory packing."""
    rng = random.Random(2026)
    pods_1d = []
    for _ in range(35):
        pods_1d.append(round(rng.uniform(0.08, 0.24), 4))
    for _ in range(40):
        pods_1d.append(round(rng.uniform(0.25, 0.49), 4))
    for _ in range(25):
        pods_1d.append(round(rng.uniform(0.51, 0.72), 4))
    pods_random_order = list(pods_1d)
    rng.shuffle(pods_random_order)

    total_vol = sum(pods_1d)
    lp_lb = math.ceil(total_vol)
    dosa_bound_on_lb = (11.0 / 9.0) * lp_lb + 6.0 / 9.0

    def _summarize_1d(name: str, bins: list[float]) -> dict:
        b = len(bins)
        frag = 1.0 - total_vol / b
        return {
            "algo": name,
            "bins": b,
            "waste": b - total_vol,
            "frag_pct": 100.0 * frag,
            "ratio_to_lp": b / lp_lb,
            "avg_util_pct": 100.0 * total_vol / b,
        }

    res_random = [
        _summarize_1d("FF (随机到达)", _pack_1d_ff(pods_random_order)),
        _summarize_1d("BF (随机到达)", _pack_1d_bf(pods_random_order)),
        _summarize_1d("FFD (降序首适)", _pack_1d_ff(sorted(pods_random_order, reverse=True))),
        _summarize_1d("BFD (降序最优)", _pack_1d_bf(sorted(pods_random_order, reverse=True))),
    ]
    res_asc = [
        _summarize_1d("FF (小到大到达)", _pack_1d_ff(pods_1d)),
        _summarize_1d("BF (小到大到达)", _pack_1d_bf(pods_1d)),
        _summarize_1d("FFD (降序首适)", _pack_1d_ff(sorted(pods_1d, reverse=True))),
    ]

    # Exact tightness witness for FFD(I) <= (11/9) OPT(I) + 6/9 (30 items: OPT=9, FFD=11)
    eps = 0.001
    witness_items = (
        [0.5 + eps] * 6
        + [0.25 + 2 * eps] * 6
        + [0.25 + eps] * 6
        + [0.25 - 2 * eps] * 12
    )
    witness_ffd = len(_pack_1d_ff(sorted(witness_items, reverse=True)))
    witness_opt = 9
    assert abs(sum(witness_items) - 9.0) < 1e-12
    assert witness_ffd == 11

    # 2D CPU + Memory packing: 100 Pods (40 CPU-heavy, 40 Mem-heavy, 20 balanced)
    # Two CPU-heavy pods leave <0.10 CPU, blocking Mem-heavy pods and stranding ~80% RAM!
    rng2 = random.Random(2027)
    pods_2d = []
    for _ in range(40):
        pods_2d.append((round(rng2.uniform(0.45, 0.49), 3), round(rng2.uniform(0.09, 0.13), 3)))
    for _ in range(40):
        pods_2d.append((round(rng2.uniform(0.09, 0.13), 3), round(rng2.uniform(0.43, 0.47), 3)))
    for _ in range(20):
        pods_2d.append((round(rng2.uniform(0.28, 0.34), 3), round(rng2.uniform(0.28, 0.34), 3)))
    pods_2d_wave = list(pods_2d)
    pods_2d_rand = list(pods_2d)
    rng2.shuffle(pods_2d_rand)

    sum_cpu = sum(c for c, _ in pods_2d)
    sum_mem = sum(m for _, m in pods_2d)
    lp_2d_lb = max(math.ceil(sum_cpu), math.ceil(sum_mem))

    def _summarize_2d(name: str, bins: list[tuple[float, float]]) -> dict:
        b = len(bins)
        avg_cpu = 100.0 * sum_cpu / b
        avg_mem = 100.0 * sum_mem / b
        imbalance = statistics.mean(abs(c - m) for c, m in bins)
        return {
            "algo": name,
            "bins": b,
            "avg_cpu_pct": avg_cpu,
            "avg_mem_pct": avg_mem,
            "avg_frag_pct": 100.0 - 0.5 * (avg_cpu + avg_mem),
            "mean_imbalance": imbalance,
        }

    res_2d = [
        _summarize_2d("2D FF (波次到达)", _pack_2d(pods_2d_wave, "ff")),
        _summarize_2d("2D FF (随机到达)", _pack_2d(pods_2d_rand, "ff")),
        _summarize_2d("2D FFD (按 CPU+MEM 降序)", _pack_2d(pods_2d_wave, "ffd_sum")),
        _summarize_2d("2D 向量互补 (内积对齐)", _pack_2d(pods_2d_wave, "dot_product")),
    ]

    return {
        "total_vol_1d": total_vol,
        "lp_lb_1d": lp_lb,
        "dosa_bound_on_lb": dosa_bound_on_lb,
        "res_random": res_random,
        "res_asc": res_asc,
        "witness_opt": witness_opt,
        "witness_ffd": witness_ffd,
        "sum_cpu_2d": sum_cpu,
        "sum_mem_2d": sum_mem,
        "lp_2d_lb": lp_2d_lb,
        "res_2d": res_2d,
    }


def main() -> None:
    t0 = time.perf_counter()

    print("=== EXP 1: EWMA ===")
    e1 = exp_ewma()
    for r in e1["rows"]:
        print(
            f"alpha={r['alpha']:<5.3f} | h_1/2={r['half_life']:6.3f} | "
            f"t90={r['t90_exact']:6.2f} (steps={r['t90_steps']:2d}) | "
            f"spike_peak={r['spike_peak']:5.2f} (suppress={r['spike_suppression']*100:5.1f}%) | "
            f"var_ratio={r['var_ratio']:.4f} (std={r['std_ratio']:.4f}) | "
            f"step@5/10/20={r['step_t5']:.3f}/{r['step_t10']:.3f}/{r['step_t20']:.3f}"
        )

    print("\n=== EXP 2: Delayed PID Autoscaling ===")
    e2 = exp_pid_autoscaling()
    for r in e2["runs"]:
        print(
            f"{r['controller']:3s} d={r['delay']} (Kp={r['kp']:.2f},Ki={r['ki']:.2f},Kd={r['kd']:.2f}) | "
            f"peakN={r['peak_n']:5.2f} (OS={r['overshoot_pct']:5.1f}%) | "
            f"finalN={r['final_n']:5.2f} (err={r['steady_err']:+5.2f}) | "
            f"peakLat={r['peak_lat']:5.1f}ms finalLat={r['final_lat']:4.1f}ms | "
            f"oscEnd={r['osc_amp_end']:5.2f} | settle={str(r['settling_steps']):>4s} | "
            f"GM={r['gain_margin']:5.2f} PM={r['phase_margin_deg']:+6.1f}deg"
        )
    aw = e2["anti_windup"]
    print(
        f"Anti-windup: OFF stuck={aw['off_stuck_at_cap_steps']} steps, t35={aw['off_t35']:.2f}, "
        f"recov={aw['off_recovery_steps']} | ON stuck={aw['on_stuck_at_cap_steps']} steps, "
        f"t35={aw['on_t35']:.2f}, recov={aw['on_recovery_steps']}"
    )

    print("\n=== EXP 3: TCP AIMD vs AIAD vs MIMD ===")
    e3 = exp_aimd_phase_plane()
    for key, r in e3.items():
        print(
            f"{key:9s} | J0={r['initial_jain']:.4f} -> J_end={r['final_jain']:.4f} | "
            f"final=({r['final_pt'][0]:5.2f}, {r['final_pt'][1]:5.2f}) | "
            f"|x1-x2|={r['final_diff']:5.2f} | ratio={r['final_ratio']:.3f} | "
            f"epochs={r['epochs']:2d} | step(J>=0.999)={r['step_jain_999']} | "
            f"lateUtil={r['late_avg_util']*100:.1f}%"
        )

    print("\n=== EXP 4: Pure-Python DFT on 336h QPS ===")
    e4 = exp_dft_timeseries()
    print(
        f"N={e4['n']} | DC={e4['dc_mean']:.2f} | Parseval time={e4['time_energy']:.2f}, "
        f"freq={e4['freq_energy']:.2f}, rel_err={e4['parseval_rel_err']:.2e}"
    )
    print(f"Top periodic bins (k=2,14,28) share of AC energy: {e4['periodic_ac_share_pct']:.2f}%")
    for b in e4["top_bins"][:5]:
        print(
            f"  k={b['k']:3d} (T={b['period_h']:6.1f}h) | amp={b['amp']:6.2f} QPS | "
            f"AC_share={b['ac_share_pct']:5.2f}%"
        )
    print(f"Robust residual sigma={e4['robust_sigma']:.2f} QPS | Detected (>5sigma):")
    for t, res, z in e4["detected_spikes"]:
        print(f"  t={t:3d}h | resid={res:+7.2f} QPS | Z={z:5.2f} | raw_Z={e4['raw_spike_z'].get(t, float('nan')):.2f}")

    print("\n=== EXP 5: 1D & 2D Container Bin Packing ===")
    e5 = exp_bin_packing()
    print(
        f"1D 100 Pods: sum={e5['total_vol_1d']:.3f}, LP_LB={e5['lp_lb_1d']}, "
        f"Dosa bound on LB=(11/9)*LB+6/9={e5['dosa_bound_on_lb']:.2f}"
    )
    for r in e5["res_random"]:
        print(
            f"  {r['algo']:16s} | bins={r['bins']:2d} | waste={r['waste']:5.3f} | "
            f"frag={r['frag_pct']:5.2f}% | ratio/LP={r['ratio_to_lp']:.4f}"
        )
    for r in e5["res_asc"]:
        print(
            f"  {r['algo']:16s} | bins={r['bins']:2d} | waste={r['waste']:5.3f} | "
            f"frag={r['frag_pct']:5.2f}% | ratio/LP={r['ratio_to_lp']:.4f}"
        )
    print(
        f"Tightness witness (30 items): OPT={e5['witness_opt']}, FFD={e5['witness_ffd']} "
        f"(ratio={e5['witness_ffd']/e5['witness_opt']:.4f} == 11/9)"
    )
    print(
        f"2D 100 Pods: sumCPU={e5['sum_cpu_2d']:.2f}, sumMEM={e5['sum_mem_2d']:.2f}, LP_LB={e5['lp_2d_lb']}"
    )
    for r in e5["res_2d"]:
        print(
            f"  {r['algo']:24s} | bins={r['bins']:2d} | avgCPU={r['avg_cpu_pct']:5.1f}% "
            f"avgMEM={r['avg_mem_pct']:5.1f}% | frag={r['avg_frag_pct']:5.1f}% | "
            f"imbalance={r['mean_imbalance']:.3f}"
        )

    print(f"\nElapsed: {time.perf_counter() - t0:.3f}s")


if __name__ == "__main__":
    main()
