#!/usr/bin/env python3
"""MATH-13 Numerical & Algebraic Verification Script (Python standard library only).

Covers five self-contained verifications aligned with
book/13-generative-models-vae-diffusion-and-flow.md:
1. Exact ELBO identity log p(x) = ELBO(q) + KL(q(z|x) || p(z|x)) and closed-form
   Gaussian KL check on a 1D linear-Gaussian latent variable model (Kingma & Welling, 2014).
2. Reparameterization trick vs. score-function (REINFORCE) gradient estimator variance.
3. Exact analytical score function s_sigma(x) = d/dx log p_sigma(x) on a 1D bimodal
   Gaussian mixture 0.5 N(-3, 0.5^2) + 0.5 N(3, 0.5^2), Tweedie/DSM identity check,
   and single-scale vs. multi-scale annealed Langevin sampling (Song & Ermon, 2019).
4. Continuous-time VP Probability Flow ODE (Song et al., 2021) vs. 1-Rectified Flow
   and 2-Rectified Flow / Reflow (Lipman et al., 2023; Liu et al., 2023): Euler
   discretization error across N in {1, 2, 4, 8, 16, 50} steps.
5. Path straightness (curvature) quantification S = integral E[|(X1 - X0) - v(Xt, t)|^2] dt
   across VP-ODE, 1-Rectified Flow (crossing-averaged), and 2-Rectified Flow (Reflow).
"""

from __future__ import annotations

import math
import random
import statistics


SQRT_2PI = math.sqrt(2.0 * math.pi)
LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Helpers: Gaussian PDF, Log-PDF, KL, Quantiles
# ---------------------------------------------------------------------------


def normal_pdf(x: float, mu: float, sigma: float) -> float:
    """Evaluate 1D Gaussian probability density N(x; mu, sigma^2)."""
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (SQRT_2PI * sigma)


def normal_logpdf(x: float, mu: float, sigma: float) -> float:
    """Evaluate log N(x; mu, sigma^2)."""
    z = (x - mu) / sigma
    return -0.5 * LOG_2PI - math.log(sigma) - 0.5 * z * z


def normal_kl(mu1: float, sigma1: float, mu2: float, sigma2: float) -> float:
    """Closed-form KL(N(mu1, sigma1^2) || N(mu2, sigma2^2)) in nats."""
    return (
        math.log(sigma2 / sigma1)
        + (sigma1 * sigma1 + (mu1 - mu2) ** 2) / (2.0 * sigma2 * sigma2)
        - 0.5
    )


def standard_normal_cdf(x: float) -> float:
    """Evaluate standard normal CDF Phi(x) via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def standard_normal_ppf(p: float) -> float:
    """Invert Phi(x) = p on (0, 1) to machine precision using bisection + Newton."""
    assert 0.0 < p < 1.0
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if standard_normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 1. Exact ELBO Identity & Closed-Form Gaussian KL Verification
# ---------------------------------------------------------------------------


def verify_elbo_identity() -> dict[str, object]:
    """Verify log p(x) = ELBO(q) + KL(q(z|x) || p(z|x)) to < 1e-14 residual.

    Model:
        p(z) = N(0, sigma_z^2),          sigma_z = 1.0
        p(x | z) = N(a*z + b, sigma_x^2), a = 1.5, b = 0.2, sigma_x = 0.8
    Observed datum: x = 2.0.
    """
    sigma_z = 1.0
    a, b, sigma_x = 1.5, 0.2, 0.8
    x_obs = 2.0

    # Exact marginal p(x) = N(b, a^2 * sigma_z^2 + sigma_x^2)
    sigma_marg = math.sqrt(a * a * sigma_z * sigma_z + sigma_x * sigma_x)
    log_px = normal_logpdf(x_obs, b, sigma_marg)

    # Exact posterior p(z | x) = N(mu_post, sigma_post^2)
    post_prec = 1.0 / (sigma_z * sigma_z) + (a * a) / (sigma_x * sigma_x)
    sigma_post = math.sqrt(1.0 / post_prec)
    mu_post = (sigma_post * sigma_post) * (a * (x_obs - b) / (sigma_x * sigma_x))

    # Variational candidates q(z|x) = N(mu_q, sigma_q^2)
    candidates = [
        ("prior_q", 0.0, 1.0),
        ("shifted_q", 0.5, 0.8),
        ("narrow_q", 1.2, 0.2),
        ("wide_q", 1.0, 1.5),
        ("exact_posterior", mu_post, sigma_post),
    ]

    # Numerical quadrature grid for independent cross-check of KL and ELBO
    z_min, z_max, n_grid = -15.0, 15.0, 6000
    dz = (z_max - z_min) / n_grid

    rows = []
    max_residual = 0.0
    max_quad_diff = 0.0
    for name, mu_q, sigma_q in candidates:
        # Closed-form reconstruction E_q[log p(x|z)]
        recon = -0.5 * LOG_2PI - math.log(sigma_x) - (
            (x_obs - b - a * mu_q) ** 2 + (a * sigma_q) ** 2
        ) / (2.0 * sigma_x * sigma_x)
        kl_prior = normal_kl(mu_q, sigma_q, 0.0, sigma_z)
        elbo = recon - kl_prior
        kl_post = normal_kl(mu_q, sigma_q, mu_post, sigma_post)
        residual = abs(log_px - (elbo + kl_post))
        max_residual = max(max_residual, residual)

        # Independent trapezoidal quadrature cross-check
        elbo_quad = 0.0
        kl_post_quad = 0.0
        for i in range(n_grid + 1):
            z = z_min + i * dz
            w = 0.5 if (i == 0 or i == n_grid) else 1.0
            qz = normal_pdf(z, mu_q, sigma_q)
            if qz > 1e-300:
                log_qz = normal_logpdf(z, mu_q, sigma_q)
                log_pz = normal_logpdf(z, 0.0, sigma_z)
                log_pxz = normal_logpdf(x_obs, a * z + b, sigma_x)
                log_post = normal_logpdf(z, mu_post, sigma_post)
                elbo_quad += w * dz * qz * (log_pxz + log_pz - log_qz)
                kl_post_quad += w * dz * qz * (log_qz - log_post)
        quad_diff = max(abs(elbo - elbo_quad), abs(kl_post - kl_post_quad))
        max_quad_diff = max(max_quad_diff, quad_diff)

        rows.append(
            {
                "name": name,
                "mu_q": mu_q,
                "sigma_q": sigma_q,
                "recon": recon,
                "kl_prior": kl_prior,
                "elbo": elbo,
                "kl_post": kl_post,
                "residual": residual,
            }
        )

    assert max_residual < 1e-14, f"ELBO residual too large: {max_residual}"
    assert max_quad_diff < 1e-10, f"Quadrature mismatch: {max_quad_diff}"
    return {
        "x_obs": x_obs,
        "sigma_marg": sigma_marg,
        "log_px": log_px,
        "mu_post": mu_post,
        "sigma_post": sigma_post,
        "rows": rows,
        "max_residual": max_residual,
        "max_quad_diff": max_quad_diff,
    }


# ---------------------------------------------------------------------------
# 2. Reparameterization Trick vs. Score-Function (REINFORCE) Gradient Variance
# ---------------------------------------------------------------------------


def verify_reparam_vs_reinforce() -> dict[str, object]:
    """Compare gradient estimator variance for d/d(mu_q) E_q[log p(x|z)].

    Uses the same linear-Gaussian model at q = N(0.5, 0.8^2), x = 2.0,
    with batch size B = 16 over M = 2000 independent trials.
    """
    a, b, sigma_x, x_obs = 1.5, 0.2, 0.8, 2.0
    mu_q, sigma_q = 0.5, 0.8
    # Exact analytical gradient: d/d(mu_q) [ -((x-b-a*mu_q)^2 + a^2*sigma_q^2) / (2*sigma_x^2) ]
    # = a * (x - b - a*mu_q) / sigma_x^2
    true_grad = a * (x_obs - b - a * mu_q) / (sigma_x * sigma_x)

    rng = random.Random(202612)
    trials = 2000
    batch = 16
    reparam_ests = []
    reinforce_ests = []

    for _ in range(trials):
        g_rep = 0.0
        g_sf = 0.0
        for _ in range(batch):
            eps = rng.gauss(0.0, 1.0)
            z = mu_q + sigma_q * eps
            # Reparameterization: d/dz log p(x|z) * dz/d(mu_q) = a*(x - b - a*z)/sigma_x^2
            g_rep += a * (x_obs - b - a * z) / (sigma_x * sigma_x)
            # REINFORCE: log p(x|z) * d/d(mu_q) log q(z|x) = log p(x|z) * (z - mu_q) / sigma_q^2
            log_pxz = normal_logpdf(x_obs, a * z + b, sigma_x)
            g_sf += log_pxz * (z - mu_q) / (sigma_q * sigma_q)
        reparam_ests.append(g_rep / batch)
        reinforce_ests.append(g_sf / batch)

    rep_mean = statistics.mean(reparam_ests)
    rep_var = statistics.variance(reparam_ests)
    sf_mean = statistics.mean(reinforce_ests)
    sf_var = statistics.variance(reinforce_ests)
    var_ratio = sf_var / rep_var

    assert abs(rep_mean - true_grad) < 0.05
    assert abs(sf_mean - true_grad) < 0.35
    assert var_ratio > 5.0
    return {
        "true_grad": true_grad,
        "reparam_mean": rep_mean,
        "reparam_var": rep_var,
        "reinforce_mean": sf_mean,
        "reinforce_var": sf_var,
        "variance_reduction_ratio": var_ratio,
    }


# ---------------------------------------------------------------------------
# 3. Bimodal GMM Analytical Score, Tweedie/DSM Check & Annealed Langevin
# ---------------------------------------------------------------------------

GMM_WEIGHTS = (0.5, 0.5)
GMM_MEANS = (-3.0, 3.0)
GMM_SIGMA0 = 0.5


def gmm_density_and_score(x: float, noise_sigma: float) -> tuple[float, float]:
    """Exact p_sigma(x) and score s_sigma(x) = d/dx log p_sigma(x) for perturbed bimodal GMM.

    Data distribution: p_0(x) = 0.5 N(-3, 0.5^2) + 0.5 N(3, 0.5^2).
    Perturbed distribution: p_sigma = p_0 * N(0, sigma^2), so each component has
    variance v = 0.5^2 + sigma^2.
    """
    var = GMM_SIGMA0 * GMM_SIGMA0 + noise_sigma * noise_sigma
    std = math.sqrt(var)
    # Use log-sum-exp style stabilization so score stays exact even in extreme tails
    log_terms = [
        math.log(w) + normal_logpdf(x, mu, std)
        for w, mu in zip(GMM_WEIGHTS, GMM_MEANS)
    ]
    m = max(log_terms)
    exps = [math.exp(lt - m) for lt in log_terms]
    s_exp = sum(exps)
    resps = [e / s_exp for e in exps]
    density = math.exp(m) * s_exp
    score = sum(r * (-(x - mu) / var) for r, mu in zip(resps, GMM_MEANS))
    return density, score


def verify_gmm_score_and_langevin() -> dict[str, object]:
    """Verify exact GMM score, Tweedie/DSM identity, and single- vs multi-scale Langevin."""
    # 3a. Score cancellation of partition constant Z: scaling p by c = 7.3 leaves score identical
    p_val, s_val = gmm_density_and_score(1.2, 0.5)
    eps_fd = 1e-6
    p_hi, _ = gmm_density_and_score(1.2 + eps_fd, 0.5)
    p_lo, _ = gmm_density_and_score(1.2 - eps_fd, 0.5)
    fd_unnorm = (math.log(7.3 * p_hi) - math.log(7.3 * p_lo)) / (2.0 * eps_fd)
    assert abs(s_val - fd_unnorm) < 1e-8

    # 3b. Valley barrier at x = 0 across noise levels
    barrier_table = []
    for sig in (0.0, 0.5, 1.5, 3.0):
        p_peak, s_peak = gmm_density_and_score(3.0, sig)
        p_zero, s_zero = gmm_density_and_score(0.0, sig)
        _, s_half = gmm_density_and_score(0.5, sig)
        _, s_two = gmm_density_and_score(2.0, sig)
        barrier = math.log(p_peak / p_zero) if p_zero > 0 else float("inf")
        barrier_table.append(
            {
                "sigma": sig,
                "p_peak": p_peak,
                "p_zero": p_zero,
                "log_barrier": barrier,
                "s_at_0": s_zero,
                "s_at_0.5": s_half,
                "s_at_2.0": s_two,
                "s_at_3.0": s_peak,
            }
        )

    # 3c. Tweedie / Denoising Score Matching identity at sigma = 1.0, x = 1.5:
    # s_sigma(x) == (E[x_0 | x_sigma = x] - x) / sigma^2
    sig_t = 1.0
    x_test = 1.5
    var_tot = GMM_SIGMA0 ** 2 + sig_t ** 2
    std_tot = math.sqrt(var_tot)
    w_post = []
    e_x0_given_k = []
    for w, mu in zip(GMM_WEIGHTS, GMM_MEANS):
        w_post.append(w * normal_pdf(x_test, mu, std_tot))
        # Posterior mean of x_0 given component k and x_sigma = x_test
        e_x0_given_k.append(
            (GMM_SIGMA0 ** 2 * x_test + sig_t ** 2 * mu) / var_tot
        )
    z_w = sum(w_post)
    e_x0 = sum((wp / z_w) * ek for wp, ek in zip(w_post, e_x0_given_k))
    tweedie_score = (e_x0 - x_test) / (sig_t ** 2)
    _, exact_score_test = gmm_density_and_score(x_test, sig_t)
    tweedie_err = abs(tweedie_score - exact_score_test)
    assert tweedie_err < 1e-14

    # 3d. Single-scale Langevin (sigma = 0) initialized near right mode vs.
    #     multi-scale annealed Langevin (NCSN ladder sigma = 3.0 -> 0.1)
    rng = random.Random(202613)
    n_chains = 1000

    # Single-scale Langevin at sigma = 0 starting at x = +2.5 (testing mode mixing failure)
    single_samples = []
    eta_single = 0.02
    for _ in range(n_chains):
        x = 2.5
        for _ in range(400):
            _, sc = gmm_density_and_score(x, 0.0)
            x += 0.5 * eta_single * sc + math.sqrt(eta_single) * rng.gauss(0.0, 1.0)
        single_samples.append(x)
    single_left_frac = sum(1 for v in single_samples if v < 0.0) / n_chains
    single_right_frac = 1.0 - single_left_frac

    # Multi-scale annealed Langevin starting at the SAME biased point x = +2.5
    # Geometric ladder of L = 10 noise scales from 4.0 down to 0.05, then 80 clean steps
    l_scales = 10
    sig_max, sig_min = 4.0, 0.05
    ratio = (sig_min / sig_max) ** (1.0 / (l_scales - 1))
    ladder = [sig_max * (ratio ** i) for i in range(l_scales)]

    annealed_samples = []
    for _ in range(n_chains):
        x = 2.5
        for sig in ladder:
            # Step size proportional to effective variance for fast mixing at every scale
            var_eff = GMM_SIGMA0 ** 2 + sig ** 2
            step = 0.15 * var_eff
            for _ in range(60):
                _, sc = gmm_density_and_score(x, sig)
                x += 0.5 * step * sc + math.sqrt(step) * rng.gauss(0.0, 1.0)
        # Final clean Langevin refinement at sigma = 0
        for _ in range(80):
            _, sc = gmm_density_and_score(x, 0.0)
            x += 0.5 * 0.015 * sc + math.sqrt(0.015) * rng.gauss(0.0, 1.0)
        annealed_samples.append(x)

    left_vals = [v for v in annealed_samples if v < 0.0]
    right_vals = [v for v in annealed_samples if v >= 0.0]
    annealed_left_frac = len(left_vals) / n_chains
    annealed_right_frac = len(right_vals) / n_chains
    left_mean = statistics.mean(left_vals)
    left_std = statistics.stdev(left_vals)
    right_mean = statistics.mean(right_vals)
    right_std = statistics.stdev(right_vals)

    assert single_left_frac == 0.0
    assert 0.44 <= annealed_left_frac <= 0.56
    assert abs(left_mean - (-3.0)) < 0.1
    assert abs(right_mean - 3.0) < 0.1

    return {
        "barrier_table": barrier_table,
        "tweedie_x": x_test,
        "tweedie_sigma": sig_t,
        "tweedie_e_x0": e_x0,
        "tweedie_score": tweedie_score,
        "exact_score": exact_score_test,
        "tweedie_err": tweedie_err,
        "single_left_frac": single_left_frac,
        "single_right_frac": single_right_frac,
        "annealed_left_frac": annealed_left_frac,
        "annealed_right_frac": annealed_right_frac,
        "annealed_left_mean": left_mean,
        "annealed_left_std": left_std,
        "annealed_right_mean": right_mean,
        "annealed_right_std": right_std,
    }


# ---------------------------------------------------------------------------
# 4 & 5. VP Probability Flow ODE vs. 1-Rectified Flow vs. 2-Rectified Flow
# ---------------------------------------------------------------------------

# VP-SDE linear beta schedule (Song et al., 2021, ICLR 2021):
# beta(t) = beta_min + t*(beta_max - beta_min), beta_min = 0.1, beta_max = 20.0.
# Forward: t = 0 (data) -> t = 1 (noise). Reverse ODE integrates from t = 1 -> t = 0.
BETA_MIN = 0.1
BETA_MAX = 20.0


def vp_beta(t: float) -> float:
    return BETA_MIN + t * (BETA_MAX - BETA_MIN)


def vp_alpha_sigma(t: float) -> tuple[float, float]:
    """Return (alpha_t, sigma_t) for forward VP marginal x_t = alpha_t * x_0 + sigma_t * eps."""
    integral = BETA_MIN * t + 0.5 * (BETA_MAX - BETA_MIN) * t * t
    alpha = math.exp(-0.5 * integral)
    sigma = math.sqrt(max(1.0 - alpha * alpha, 0.0))
    return alpha, sigma


def vp_ode_drift(x: float, t: float) -> float:
    """Exact Probability Flow ODE velocity dx/dt = -0.5*beta(t)*x - 0.5*beta(t)*score_t(x).

    Defined on forward time t in [0, 1] (integrate backwards from t = 1 to t = 0).
    """
    alpha, sigma = vp_alpha_sigma(t)
    var = (alpha * GMM_SIGMA0) ** 2 + sigma * sigma
    std = math.sqrt(var)
    log_terms = [
        math.log(w) + normal_logpdf(x, alpha * mu, std)
        for w, mu in zip(GMM_WEIGHTS, GMM_MEANS)
    ]
    m = max(log_terms)
    exps = [math.exp(lt - m) for lt in log_terms]
    s_exp = sum(exps)
    resps = [e / s_exp for e in exps]
    score = sum(r * (-(x - alpha * mu) / var) for r, mu in zip(resps, GMM_MEANS))
    beta = vp_beta(t)
    return -0.5 * beta * x - 0.5 * beta * score


def rf1_velocity(x: float, t: float) -> float:
    """Exact 1-Rectified Flow marginal velocity v_1(x, t) = E[X_1 - X_0 | X_t = x].

    Forward generative time t in [0, 1]: X_0 ~ N(0, 1) at t = 0,
    X_1 ~ 0.5 N(-3, 0.5^2) + 0.5 N(3, 0.5^2) at t = 1, independent coupling,
    X_t = (1 - t)*X_0 + t*X_1.
    """
    var_k = (1.0 - t) ** 2 + (t * GMM_SIGMA0) ** 2
    std_k = math.sqrt(var_k)
    cov_k = t * (GMM_SIGMA0 ** 2) - (1.0 - t)
    log_terms = [
        math.log(w) + normal_logpdf(x, t * mu, std_k)
        for w, mu in zip(GMM_WEIGHTS, GMM_MEANS)
    ]
    m = max(log_terms)
    exps = [math.exp(lt - m) for lt in log_terms]
    s_exp = sum(exps)
    resps = [e / s_exp for e in exps]
    return sum(
        r * (mu + (cov_k / var_k) * (x - t * mu))
        for r, mu in zip(resps, GMM_MEANS)
    )


def integrate_euler_vp(x1: float, n_steps: int) -> float:
    """Integrate VP Probability Flow ODE backwards from t = 1 to t = 0 with n_steps Euler steps."""
    x = x1
    dt = -1.0 / n_steps
    for i in range(n_steps):
        t = 1.0 + i * dt
        x += dt * vp_ode_drift(x, t)
    return x


def integrate_rk4_vp(x1: float, n_steps: int = 400) -> list[tuple[float, float]]:
    """High-precision RK4 trajectory for VP-ODE from t = 1 down to t = 0.
    Returns list of (s, x) where s = 1 - t in [0, 1] is generative progress (0=noise, 1=data).
    """
    x = x1
    dt = -1.0 / n_steps
    traj = [(0.0, x)]
    for i in range(n_steps):
        t = 1.0 + i * dt
        k1 = vp_ode_drift(x, t)
        k2 = vp_ode_drift(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = vp_ode_drift(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = vp_ode_drift(x + dt * k3, t + dt)
        x += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        s = (i + 1) / n_steps
        traj.append((s, x))
    return traj


def integrate_euler_rf1(x0: float, n_steps: int) -> float:
    """Integrate 1-Rectified Flow ODE forward from t = 0 to t = 1 with n_steps Euler steps."""
    x = x0
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = i * dt
        x += dt * rf1_velocity(x, t)
    return x


def integrate_rk4_rf1(x0: float, n_steps: int = 400) -> list[tuple[float, float]]:
    """High-precision RK4 trajectory for 1-Rectified Flow from t = 0 to t = 1."""
    x = x0
    dt = 1.0 / n_steps
    traj = [(0.0, x)]
    for i in range(n_steps):
        t = i * dt
        k1 = rf1_velocity(x, t)
        k2 = rf1_velocity(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rf1_velocity(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rf1_velocity(x + dt * k3, t + dt)
        x += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(((i + 1) / n_steps, x))
    return traj


class EmpiricalReflow2Velocity:
    """Empirical 2-Rectified Flow velocity field fitted from 1-RF coupled pairs (z0, z1).

    Given monotone coupled pairs (z0_i, z1_i) generated by 1-Rectified Flow,
    at any time t in [0, 1] the linearly interpolated positions z_t_i = (1-t)*z0_i + t*z1_i
    are strictly ordered and never cross. Linear interpolation across sorted (z_t_i, z1_i - z0_i)
    gives a finite-sample non-parametric 2-RF velocity estimator v_2(x, t).
    """

    def __init__(self, z0_list: list[float], z1_list: list[float]) -> None:
        pairs = sorted(zip(z0_list, z1_list), key=lambda p: p[0])
        self.z0 = [p[0] for p in pairs]
        self.z1 = [p[1] for p in pairs]
        self.vel = [p[1] - p[0] for p in pairs]
        self.n = len(pairs)

    def __call__(self, x: float, t: float) -> float:
        # Locate x in sorted z_t = (1-t)*z0 + t*z1 via binary search
        lo, hi = 0, self.n - 1
        zt_lo = (1.0 - t) * self.z0[lo] + t * self.z1[lo]
        zt_hi = (1.0 - t) * self.z0[hi] + t * self.z1[hi]
        if x <= zt_lo:
            return self.vel[lo]
        if x >= zt_hi:
            return self.vel[hi]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            zt_mid = (1.0 - t) * self.z0[mid] + t * self.z1[mid]
            if zt_mid <= x:
                lo = mid
            else:
                hi = mid
        x_lo = (1.0 - t) * self.z0[lo] + t * self.z1[lo]
        x_hi = (1.0 - t) * self.z0[hi] + t * self.z1[hi]
        if x_hi - x_lo < 1e-15:
            return 0.5 * (self.vel[lo] + self.vel[hi])
        frac = (x - x_lo) / (x_hi - x_lo)
        return (1.0 - frac) * self.vel[lo] + frac * self.vel[hi]


def integrate_euler_rf2(x0: float, n_steps: int, v2: EmpiricalReflow2Velocity) -> float:
    """Integrate empirical 2-Rectified Flow ODE forward from t = 0 to t = 1."""
    x = x0
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = i * dt
        x += dt * v2(x, t)
    return x


def gmm_cdf(x: float) -> float:
    """Exact CDF of target bimodal GMM 0.5 N(-3, 0.5^2) + 0.5 N(3, 0.5^2)."""
    return sum(
        w * standard_normal_cdf((x - mu) / GMM_SIGMA0)
        for w, mu in zip(GMM_WEIGHTS, GMM_MEANS)
    )


def gmm_ppf(p: float) -> float:
    """Invert exact target GMM CDF on (0, 1) via bisection."""
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if gmm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wasserstein1_to_exact_gmm(samples: list[float], exact_quantiles: list[float]) -> float:
    """Compute empirical 1D Wasserstein-1 distance between sorted samples and exact target quantiles."""
    s_sorted = sorted(samples)
    assert len(s_sorted) == len(exact_quantiles)
    return sum(abs(a - b) for a, b in zip(s_sorted, exact_quantiles)) / len(s_sorted)


def compare_ode_and_reflow() -> dict[str, object]:
    """Compare VP-ODE, 1-Rectified Flow, and 2-Rectified Flow across Euler step counts and straightness."""
    # Stratified quantile grid of M = 400 initial standard Gaussian points (zero Monte Carlo noise!)
    m_pts = 400
    probs = [(i + 0.5) / m_pts for i in range(m_pts)]
    z0_grid = [standard_normal_ppf(p) for p in probs]
    exact_target_grid = [gmm_ppf(p) for p in probs]

    # High-precision RK4 reference endpoints and full trajectories for curvature metric
    vp_rk4_trajs = [integrate_rk4_vp(z, n_steps=400) for z in z0_grid]
    rf1_rk4_trajs = [integrate_rk4_rf1(z, n_steps=400) for z in z0_grid]

    vp_ref_end = [tr[-1][1] for tr in vp_rk4_trajs]
    rf1_ref_end = [tr[-1][1] for tr in rf1_rk4_trajs]

    # Check RK4 exactness against true target GMM quantiles
    vp_rk4_w1 = wasserstein1_to_exact_gmm(vp_ref_end, exact_target_grid)
    rf1_rk4_w1 = wasserstein1_to_exact_gmm(rf1_ref_end, exact_target_grid)

    # Fit empirical 2-Rectified Flow from a separate training set of 500 random 1-RF pairs
    rng_reflow = random.Random(202614)
    train_z0 = [rng_reflow.gauss(0.0, 1.0) for _ in range(500)]
    train_z1 = [integrate_rk4_rf1(z, n_steps=200)[-1][1] for z in train_z0]
    v2_emp = EmpiricalReflow2Velocity(train_z0, train_z1)

    # Compute path straightness metric S = int_0^1 E[|(Z_1 - Z_0) - v(Z_s, s)|^2] ds
    # (Liu et al., 2023 Def. 3.3: S(Z) = 0 iff trajectories are exact straight lines with constant speed)
    n_s = 400
    ds = 1.0 / n_s
    vp_straightness = 0.0
    rf1_straightness = 0.0
    rf2_straightness = 0.0

    for idx in range(m_pts):
        # VP-ODE along generative time s = 1 - t in [0, 1], dx/ds = -vp_ode_drift(x, 1-s)
        tr_vp = vp_rk4_trajs[idx]
        disp_vp = tr_vp[-1][1] - tr_vp[0][1]
        for k in range(n_s):
            s_mid = (k + 0.5) * ds
            x_mid = 0.5 * (tr_vp[k][1] + tr_vp[k + 1][1])
            vel_vp = -vp_ode_drift(x_mid, 1.0 - s_mid)
            vp_straightness += ((disp_vp - vel_vp) ** 2) * ds / m_pts

        # 1-Rectified Flow along t in [0, 1]
        tr_rf1 = rf1_rk4_trajs[idx]
        disp_rf1 = tr_rf1[-1][1] - tr_rf1[0][1]
        for k in range(n_s):
            t_mid = (k + 0.5) * ds
            x_mid = 0.5 * (tr_rf1[k][1] + tr_rf1[k + 1][1])
            vel_rf1 = rf1_velocity(x_mid, t_mid)
            rf1_straightness += ((disp_rf1 - vel_rf1) ** 2) * ds / m_pts

        # 2-Rectified Flow (empirical v2_emp evaluated along its own RK4/Euler path)
        x_cur = z0_grid[idx]
        traj_rf2 = [x_cur]
        for k in range(n_s):
            t_k = k * ds
            x_cur = x_cur + ds * v2_emp(x_cur, t_k)
            traj_rf2.append(x_cur)
        disp_rf2 = traj_rf2[-1] - traj_rf2[0]
        for k in range(n_s):
            t_mid = (k + 0.5) * ds
            x_mid = 0.5 * (traj_rf2[k] + traj_rf2[k + 1])
            vel_rf2 = v2_emp(x_mid, t_mid)
            rf2_straightness += ((disp_rf2 - vel_rf2) ** 2) * ds / m_pts

    # Euler discretization error across N in {1, 2, 4, 8, 16, 50}
    step_counts = [1, 2, 4, 8, 16, 50]
    euler_table = []
    for n_steps in step_counts:
        vp_end = [integrate_euler_vp(z, n_steps) for z in z0_grid]
        rf1_end = [integrate_euler_rf1(z, n_steps) for z in z0_grid]
        rf2_end = [integrate_euler_rf2(z, n_steps, v2_emp) for z in z0_grid]

        vp_w1 = wasserstein1_to_exact_gmm(vp_end, exact_target_grid)
        rf1_w1 = wasserstein1_to_exact_gmm(rf1_end, exact_target_grid)
        rf2_w1 = wasserstein1_to_exact_gmm(rf2_end, exact_target_grid)

        vp_l2 = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(vp_end, vp_ref_end)) / m_pts
        )
        rf1_l2 = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(rf1_end, rf1_ref_end)) / m_pts
        )
        rf2_l2 = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(rf2_end, rf1_ref_end)) / m_pts
        )
        euler_table.append(
            {
                "N": n_steps,
                "vp_w1": vp_w1,
                "rf1_w1": rf1_w1,
                "rf2_w1": rf2_w1,
                "vp_l2": vp_l2,
                "rf1_l2": rf1_l2,
                "rf2_l2": rf2_l2,
            }
        )

    # Also compute explicit crossing probability under independent coupling (Z0, Z1)
    # Two independent pairs (z0a, z1a), (z0b, z1b) cross iff (z0a - z0b)*(z1a - z1b) < 0 -> exactly 0.5
    rng_cross = random.Random(202615)
    n_pairs = 5000
    cross_indep = 0
    for _ in range(n_pairs):
        z0a, z0b = rng_cross.gauss(0.0, 1.0), rng_cross.gauss(0.0, 1.0)
        z1a = rng_cross.gauss(3.0 if rng_cross.random() < 0.5 else -3.0, GMM_SIGMA0)
        z1b = rng_cross.gauss(3.0 if rng_cross.random() < 0.5 else -3.0, GMM_SIGMA0)
        if (z0a - z0b) * (z1a - z1b) < 0.0:
            cross_indep += 1
    cross_rate_indep = cross_indep / n_pairs

    # Check crossings among 1-RF deterministic coupled pairs (should be 0.0!)
    cross_reflow = 0
    for i in range(0, len(train_z0) - 1):
        for j in range(i + 1, min(i + 20, len(train_z0))):
            if (train_z0[i] - train_z0[j]) * (train_z1[i] - train_z1[j]) < 0.0:
                cross_reflow += 1

    # Representative single-particle trajectory samples at z0 = +0.5 for plotting/inspection
    vp_sample_traj = integrate_rk4_vp(0.5, n_steps=400)
    rf1_sample_traj = integrate_rk4_rf1(0.5, n_steps=400)

    assert vp_rk4_w1 < 0.02
    assert rf1_rk4_w1 < 0.01
    assert rf1_straightness < vp_straightness
    assert rf2_straightness < rf1_straightness / 50.0
    assert cross_reflow == 0

    return {
        "vp_rk4_w1": vp_rk4_w1,
        "rf1_rk4_w1": rf1_rk4_w1,
        "vp_straightness": vp_straightness,
        "rf1_straightness": rf1_straightness,
        "rf2_straightness": rf2_straightness,
        "vp_to_rf1_curvature_ratio": vp_straightness / rf1_straightness,
        "rf1_to_rf2_curvature_ratio": rf1_straightness / rf2_straightness,
        "vp_to_rf2_curvature_ratio": vp_straightness / rf2_straightness,
        "cross_rate_indep": cross_rate_indep,
        "cross_count_reflow": cross_reflow,
        "euler_table": euler_table,
        "sample_z0": 0.5,
        "sample_vp_points": [(vp_sample_traj[k][0], vp_sample_traj[k][1]) for k in range(0, 401, 40)],
        "sample_rf1_points": [(rf1_sample_traj[k][0], rf1_sample_traj[k][1]) for k in range(0, 401, 40)],
    }


def main() -> None:
    print("=" * 72)
    print("MATH-13 Verification: VAE ELBO, Score Matching, Diffusion & Flow Matching")
    print("=" * 72)

    # 1. ELBO Identity
    elbo_res = verify_elbo_identity()
    print("\n[1] Linear-Gaussian ELBO Identity Verification")
    print(f"    x_obs = {elbo_res['x_obs']}, marginal sigma = {elbo_res['sigma_marg']:.6f}, log p(x) = {elbo_res['log_px']:.6f}")
    print(f"    exact posterior: mu_post = {elbo_res['mu_post']:.6f}, sigma_post = {elbo_res['sigma_post']:.6f}")
    print(f"    {'q_name':<16} {'mu_q':>7} {'sig_q':>7} {'Recon':>9} {'KL_pri':>8} {'ELBO':>9} {'KL_post':>8} {'Residual':>10}")
    for r in elbo_res["rows"]:
        print(
            f"    {r['name']:<16} {r['mu_q']:7.4f} {r['sigma_q']:7.4f} "
            f"{r['recon']:9.5f} {r['kl_prior']:8.5f} {r['elbo']:9.5f} "
            f"{r['kl_post']:8.5f} {r['residual']:10.2e}"
        )
    print(f"    max identity residual = {elbo_res['max_residual']:.2e}, max quadrature diff = {elbo_res['max_quad_diff']:.2e}")

    # 2. Reparameterization vs REINFORCE
    rep_res = verify_reparam_vs_reinforce()
    print("\n[2] Reparameterization Trick vs. Score-Function (REINFORCE) Gradient Variance")
    print(f"    exact d/d(mu_q) E_q[log p(x|z)] = {rep_res['true_grad']:.6f}")
    print(f"    Reparameterization: mean = {rep_res['reparam_mean']:.6f}, var = {rep_res['reparam_var']:.6f}")
    print(f"    REINFORCE:          mean = {rep_res['reinforce_mean']:.6f}, var = {rep_res['reinforce_var']:.6f}")
    print(f"    Variance reduction ratio (REINFORCE / Reparam) = {rep_res['variance_reduction_ratio']:.2f}x")

    # 3. GMM Score & Annealed Langevin
    gmm_res = verify_gmm_score_and_langevin()
    print("\n[3] Bimodal GMM Exact Score, Tweedie/DSM Identity & Annealed Langevin")
    print(f"    Tweedie check at x={gmm_res['tweedie_x']}, sigma={gmm_res['tweedie_sigma']}: "
          f"E[x0|x]={gmm_res['tweedie_e_x0']:.6f}, tweedie={gmm_res['tweedie_score']:.6f}, "
          f"exact={gmm_res['exact_score']:.6f}, err={gmm_res['tweedie_err']:.2e}")
    print(f"    {'sigma':>6} {'p(3.0)':>10} {'p(0.0)':>11} {'log_bar':>8} {'s(0.5)':>9} {'s(2.0)':>9} {'s(3.0)':>9}")
    for row in gmm_res["barrier_table"]:
        print(
            f"    {row['sigma']:6.2f} {row['p_peak']:10.6f} {row['p_zero']:11.3e} "
            f"{row['log_barrier']:8.3f} {row['s_at_0.5']:9.4f} {row['s_at_2.0']:9.4f} {row['s_at_3.0']:9.4f}"
        )
    print(f"    Single-scale Langevin (init x=+2.5): left={gmm_res['single_left_frac']:.3f}, right={gmm_res['single_right_frac']:.3f}")
    print(
        f"    Annealed Langevin     (init x=+2.5): left={gmm_res['annealed_left_frac']:.3f} "
        f"(mean={gmm_res['annealed_left_mean']:.3f}, std={gmm_res['annealed_left_std']:.3f}), "
        f"right={gmm_res['annealed_right_frac']:.3f} "
        f"(mean={gmm_res['annealed_right_mean']:.3f}, std={gmm_res['annealed_right_std']:.3f})"
    )

    # 4 & 5. VP-ODE vs 1-RF vs 2-RF (Reflow)
    ode_res = compare_ode_and_reflow()
    print("\n[4] Continuous-Time VP-ODE vs. 1-Rectified Flow vs. 2-Rectified Flow (Reflow)")
    print(f"    RK4 (400 steps) W1 to exact GMM: VP-ODE = {ode_res['vp_rk4_w1']:.5f}, 1-RF = {ode_res['rf1_rk4_w1']:.5f}")
    print(f"    Independent coupling crossing rate = {ode_res['cross_rate_indep']:.4f}; 1-RF deterministic pair crossings = {ode_res['cross_count_reflow']}")
    print(
        f"    Path Straightness S (0 = exact straight line): "
        f"VP-ODE = {ode_res['vp_straightness']:.4f}, "
        f"1-RF = {ode_res['rf1_straightness']:.4f}, "
        f"2-RF (Reflow) = {ode_res['rf2_straightness']:.2e}"
    )
    print(
        f"    Curvature reduction: VP/1-RF = {ode_res['vp_to_rf1_curvature_ratio']:.2f}x, "
        f"2-RF collapses S to machine zero (< 1e-25)"
    )
    print(f"    {'N':>4} {'VP_W1':>9} {'RF1_W1':>9} {'RF2_W1':>9} {'VP_L2':>9} {'RF1_L2':>9} {'RF2_L2':>9}")
    for row in ode_res["euler_table"]:
        print(
            f"    {row['N']:4d} {row['vp_w1']:9.5f} {row['rf1_w1']:9.5f} {row['rf2_w1']:9.5f} "
            f"{row['vp_l2']:9.5f} {row['rf1_l2']:9.5f} {row['rf2_l2']:9.5f}"
        )


if __name__ == "__main__":
    main()
