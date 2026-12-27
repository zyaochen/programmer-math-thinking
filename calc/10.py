#!/usr/bin/env python3
"""MATH-10 数值验算脚本：随机逼近与现代优化器（零第三方依赖，纯 Python 标准库）。

覆盖五组核心验算：
  1. Robbins-Monro 含噪求根（三种步长：a_k = 1/k、常数 0.15、过快衰减 0.5/k^2）
  2. 病态二次目标（kappa = 50）上 SGD、Polyak Momentum (beta = 0.9) 与 AdamW 收敛步数与轨迹
  3. 各向异性梯度下 Adam+L2 与 AdamW 解耦权重衰减的实际衰减系数差异
  4. 纯 Python 3x3 动量矩阵的 Muon 五次 Newton-Schulz 5 步正交化实测（对照经典系数）
  5. Reddi et al. (2018) Adam 非收敛反例与 AMSGrad 修正验算
"""

from __future__ import annotations

import math
import random
import statistics


# ---------------------------------------------------------------------------
# 实验 1：Robbins-Monro 含噪求根三种步长对比
# ---------------------------------------------------------------------------


def exp1_robbins_monro(
    steps: int = 2000, trials: int = 100, seed: int = 202610
) -> dict:
    """求解 g(w) = w - 3 = 0，观测含噪 g_tilde = (w - 3) + eta, eta ~ N(0, 1)。

    对比三种步长：
      - harmonic : a_k = 1 / k         （满足 sum a_k = inf, sum a_k^2 < inf）
      - constant : a_k = 0.15          （违反 sum a_k^2 < inf，稳态方差 a/(2-a)）
      - fast     : a_k = 0.5 / k^2     （违反 sum a_k = inf，提前冻结在真解之外）
    """
    w_star = 3.0
    rng = random.Random(seed)

    # 生成共享噪声矩阵 trials x steps，保证三条策略同分布公平对比
    noises = [[rng.gauss(0.0, 1.0) for _ in range(steps)] for _ in range(trials)]

    schedules = {
        "harmonic_1_over_k": lambda k: 1.0 / k,
        "constant_0.15": lambda k: 0.15,
        "fast_0.5_over_k2": lambda k: 0.5 / (k * k),
    }

    # 无噪确定性下 fast_0.5_over_k2 的理论冻结极限
    det_prod = 1.0
    for k in range(1, steps + 1):
        det_prod *= 1.0 - 0.5 / (k * k)
    fast_det_limit = w_star * (1.0 - det_prod)
    # Euler 正弦乘积解析极限：prod_{k=1}^inf (1 - x^2/k^2) = sin(pi x)/(pi x), x = 1/sqrt(2)
    x_euler = 1.0 / math.sqrt(2.0)
    fast_euler_limit = w_star * (1.0 - math.sin(math.pi * x_euler) / (math.pi * x_euler))

    checkpoints = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    results = {}

    for name, step_fn in schedules.items():
        finals = []
        abs_errs_end = []
        trial0_traj = {}
        mse_at_cp = {cp: 0.0 for cp in checkpoints}

        for t in range(trials):
            w = 0.0
            if t == 0:
                trial0_traj[0] = w
            mse_at_cp[0] += (w - w_star) ** 2
            for k in range(1, steps + 1):
                a_k = step_fn(k)
                g_tilde = (w - w_star) + noises[t][k - 1]
                w = w - a_k * g_tilde
                if k in mse_at_cp:
                    mse_at_cp[k] += (w - w_star) ** 2
                    if t == 0:
                        trial0_traj[k] = w
            finals.append(w)
            abs_errs_end.append(abs(w - w_star))

        mean_final = statistics.mean(finals)
        std_final = statistics.stdev(finals)
        var_final = std_final**2
        mean_abs_err = statistics.mean(abs_errs_end)
        rmse_cp = {cp: math.sqrt(mse_at_cp[cp] / trials) for cp in checkpoints}

        results[name] = {
            "mean_final": mean_final,
            "bias": mean_final - w_star,
            "std_final": std_final,
            "var_final": var_final,
            "mean_abs_err": mean_abs_err,
            "trial0_traj": trial0_traj,
            "rmse_cp": rmse_cp,
        }

    # 理论对照值
    results["theory"] = {
        "harmonic_std_2000": 1.0 / math.sqrt(steps),
        "constant_steady_var": 0.15 / (2.0 - 0.15),
        "constant_steady_std": math.sqrt(0.15 / (2.0 - 0.15)),
        "fast_det_limit_2000": fast_det_limit,
        "fast_euler_limit_inf": fast_euler_limit,
        "fast_sum_ak_inf": (math.pi**2) / 12.0,
    }
    return results


# ---------------------------------------------------------------------------
# 实验 2：病态二次目标（kappa = 50）优化器对比
# ---------------------------------------------------------------------------


def exp2_ill_conditioned_bowl(
    kappa: float = 50.0,
    w0: tuple[float, float] = (-4.0, 1.0),
    tol: float = 1e-4,
    max_steps: int = 2000,
) -> dict:
    """目标函数 L(w1, w2) = 0.5 * (w1^2 + kappa * w2^2)，条件数 kappa = 50。

    对比：
      - SGD (GD) 最优步长 eta = 2/(L+mu) = 2/51 与近边界步长 eta = 0.038
      - Polyak Momentum (beta = 0.9, eta = 0.015) 及理论最优重球参数
      - Nesterov 加速梯度 (beta = 0.9, eta = 0.015)
      - AdamW (eta = 0.25, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = 0.0)
    """
    mu, L = 1.0, kappa

    def loss(w1: float, w2: float) -> float:
        return 0.5 * (mu * w1 * w1 + L * w2 * w2)

    def grad(w1: float, w2: float) -> tuple[float, float]:
        return mu * w1, L * w2

    out = {}

    # 1a. SGD / GD 固定步长 eta = 0.038（略低于发散阈值 2/L = 0.04，之字震荡显著）
    for label, eta in [("gd_0.038", 0.038), ("gd_optimal_2_over_51", 2.0 / (L + mu))]:
        w1, w2 = w0
        traj = [(w1, w2)]
        hit = None
        for k in range(1, max_steps + 1):
            g1, g2 = grad(w1, w2)
            w1 -= eta * g1
            w2 -= eta * g2
            traj.append((w1, w2))
            if hit is None and loss(w1, w2) < tol:
                hit = k
                break
        out[label] = {
            "steps": hit,
            "final_loss": loss(w1, w2),
            "traj_head": traj[:16],
        }

    # 2. Polyak Momentum (beta = 0.9, eta = 0.015)
    for label, eta, beta in [
        ("polyak_beta0.9_eta0.015", 0.015, 0.9),
        (
            "polyak_theoretical_opt",
            4.0 / ((math.sqrt(L) + math.sqrt(mu)) ** 2),
            ((math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)) ** 2,
        ),
    ]:
        w1, w2 = w0
        v1, v2 = 0.0, 0.0
        traj = [(w1, w2)]
        hit = None
        for k in range(1, max_steps + 1):
            g1, g2 = grad(w1, w2)
            v1 = beta * v1 + g1
            v2 = beta * v2 + g2
            w1 -= eta * v1
            w2 -= eta * v2
            traj.append((w1, w2))
            if hit is None and loss(w1, w2) < tol:
                hit = k
                break
        out[label] = {
            "eta": eta,
            "beta": beta,
            "steps": hit,
            "final_loss": loss(w1, w2),
            "traj_head": traj[:16],
        }

    # 3. Nesterov Accelerated Gradient (beta = 0.9, eta = 0.015)
    w1, w2 = w0
    v1, v2 = 0.0, 0.0
    eta, beta = 0.015, 0.9
    traj = [(w1, w2)]
    hit = None
    for k in range(1, max_steps + 1):
        # lookahead 处求梯度
        g1, g2 = grad(w1 - eta * beta * v1, w2 - eta * beta * v2)
        v1 = beta * v1 + g1
        v2 = beta * v2 + g2
        w1 -= eta * v1
        w2 -= eta * v2
        traj.append((w1, w2))
        if hit is None and loss(w1, w2) < tol:
            hit = k
            break
    out["nesterov_beta0.9_eta0.015"] = {
        "steps": hit,
        "final_loss": loss(w1, w2),
        "traj_head": traj[:16],
    }

    # 4. AdamW (wd = 0.0 在纯二次碗上对比自适应预条件轨迹)
    w1, w2 = w0
    m1 = m2 = v1 = v2 = 0.0
    eta, b1, b2, eps = 0.25, 0.9, 0.999, 1e-8
    traj = [(w1, w2)]
    hit = None
    for k in range(1, max_steps + 1):
        g1, g2 = grad(w1, w2)
        m1 = b1 * m1 + (1.0 - b1) * g1
        m2 = b1 * m2 + (1.0 - b1) * g2
        v1 = b2 * v1 + (1.0 - b2) * g1 * g1
        v2 = b2 * v2 + (1.0 - b2) * g2 * g2
        m1_hat = m1 / (1.0 - b1**k)
        m2_hat = m2 / (1.0 - b1**k)
        v1_hat = v1 / (1.0 - b2**k)
        v2_hat = v2 / (1.0 - b2**k)
        w1 -= eta * m1_hat / (math.sqrt(v1_hat) + eps)
        w2 -= eta * m2_hat / (math.sqrt(v2_hat) + eps)
        traj.append((w1, w2))
        if hit is None and loss(w1, w2) < tol:
            hit = k
            break
    out["adamw_eta0.25"] = {
        "steps": hit,
        "final_loss": loss(w1, w2),
        "traj_head": traj[:16],
    }

    return out


# ---------------------------------------------------------------------------
# 实验 3：Adam+L2 vs AdamW 在各向异性梯度下的实际权重衰减差异
# ---------------------------------------------------------------------------


def exp3_adam_l2_vs_adamw(
    steps: int = 500,
    eta: float = 0.01,
    lam: float = 0.1,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> dict:
    """两个初始均为 1.0 的权重坐标承受零均值交替数据梯度：
      - 大梯度坐标 w_big   : g_data = +10 / -10 交替
      - 小梯度坐标 w_small : g_data = +0.1 / -0.1 交替

    对比名义相同超参 (eta=0.01, lam=0.1) 下 Adam+L2 与 AdamW 的实际衰减行为。
    """
    # Adam + L2 (惩罚项 lambda*w 并入梯度，被 sqrt(v_hat) 缩放)
    w_l2 = [1.0, 1.0]
    m_l2 = [0.0, 0.0]
    v_l2 = [0.0, 0.0]

    # AdamW (解耦权重衰减：先 w <- (1 - eta*lam)*w，再施加数据梯度 Adam 步)
    w_aw = [1.0, 1.0]
    m_aw = [0.0, 0.0]
    v_aw = [0.0, 0.0]

    amps = [10.0, 0.1]
    for t in range(1, steps + 1):
        sign = 1.0 if (t % 2 == 1) else -1.0
        for i in range(2):
            g_data = sign * amps[i]

            # --- Adam + L2 ---
            g_tot = g_data + lam * w_l2[i]
            m_l2[i] = b1 * m_l2[i] + (1.0 - b1) * g_tot
            v_l2[i] = b2 * v_l2[i] + (1.0 - b2) * g_tot * g_tot
            m_hat = m_l2[i] / (1.0 - b1**t)
            v_hat = v_l2[i] / (1.0 - b2**t)
            w_l2[i] -= eta * m_hat / (math.sqrt(v_hat) + eps)

            # --- AdamW ---
            m_aw[i] = b1 * m_aw[i] + (1.0 - b1) * g_data
            v_aw[i] = b2 * v_aw[i] + (1.0 - b2) * g_data * g_data
            m_hat_w = m_aw[i] / (1.0 - b1**t)
            v_hat_w = v_aw[i] / (1.0 - b2**t)
            w_aw[i] = w_aw[i] * (1.0 - eta * lam) - eta * m_hat_w / (
                math.sqrt(v_hat_w) + eps
            )

    # 500 步的纯指数衰减基准 (1 - eta * lam)^steps
    pure_decay_ref = (1.0 - eta * lam) ** steps
    # 等效单步衰减率 lambda_eff: (1 - eta * lam_eff)^steps = w_end
    eff_l2_big = (1.0 - (max(w_l2[0], 1e-12) ** (1.0 / steps))) / eta
    eff_l2_small = (1.0 - (max(w_l2[1], 1e-12) ** (1.0 / steps))) / eta
    eff_aw_big = (1.0 - (max(w_aw[0], 1e-12) ** (1.0 / steps))) / eta
    eff_aw_small = (1.0 - (max(w_aw[1], 1e-12) ** (1.0 / steps))) / eta

    return {
        "steps": steps,
        "eta": eta,
        "lam": lam,
        "pure_decay_ref": pure_decay_ref,
        "adam_l2_w_big": w_l2[0],
        "adam_l2_w_small": w_l2[1],
        "adam_l2_eff_lam_big": eff_l2_big,
        "adam_l2_eff_lam_small": eff_l2_small,
        "adamw_w_big": w_aw[0],
        "adamw_w_small": w_aw[1],
        "adamw_eff_lam_big": eff_aw_big,
        "adamw_eff_lam_small": eff_aw_small,
    }


# ---------------------------------------------------------------------------
# 实验 4：Muon 五次 Newton-Schulz 5 步矩阵正交化（纯 Python 3x3 线性代数）
# ---------------------------------------------------------------------------


def _mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n, m, p = len(A), len(B), len(B[0])
    return [
        [sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)
    ]


def _mat_T(A: list[list[float]]) -> list[list[float]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def _mat_add(
    A: list[list[float]], B: list[list[float]], sa: float = 1.0, sb: float = 1.0
) -> list[list[float]]:
    return [
        [sa * A[i][j] + sb * B[i][j] for j in range(len(A[0]))] for i in range(len(A))
    ]


def _frob_norm(A: list[list[float]]) -> float:
    return math.sqrt(sum(v * v for row in A for v in row))


def _eye(n: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _jacobi_sym_eig(A: list[list[float]], tol: float = 1e-13) -> tuple[list[float], list[list[float]]]:
    """对称矩阵 Jacobi 特征分解，返回降序特征值与对应正交特征向量矩阵 V。"""
    n = len(A)
    M = [row[:] for row in A]
    V = _eye(n)
    for _ in range(200):
        # 找最大非对角元素
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(M[i][j]) > max_off:
                    max_off = abs(M[i][j])
                    p, q = i, j
        if max_off < tol:
            break
        diff = M[q][q] - M[p][p]
        if abs(M[p][q]) < 1e-30:
            continue
        if abs(diff) < 1e-30:
            t = 1.0 if M[p][q] > 0 else -1.0
        else:
            tau = diff / (2.0 * M[p][q])
            t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        # 更新 M
        app, aqq, apq = M[p][p], M[q][q], M[p][q]
        M[p][p] = app - t * apq
        M[q][q] = aqq + t * apq
        M[p][q] = M[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = M[r][p], M[r][q]
                M[r][p] = M[p][r] = c * arp - s * arq
                M[r][q] = M[q][r] = s * arp + c * arq
        # 更新 V
        for r in range(n):
            vrp, vrq = V[r][p], V[r][q]
            V[r][p] = c * vrp - s * vrq
            V[r][q] = s * vrp + c * vrq

    vals = [M[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: vals[i], reverse=True)
    vals_sorted = [vals[i] for i in order]
    V_sorted = [[V[r][i] for i in order] for r in range(n)]
    return vals_sorted, V_sorted


def _singular_values(X: list[list[float]]) -> list[float]:
    XtX = _mat_mul(_mat_T(X), X)
    eigs, _ = _jacobi_sym_eig(XtX)
    return [math.sqrt(max(e, 0.0)) for e in eigs]


def _exact_polar_factor(M: list[list[float]]) -> list[list[float]]:
    """计算满秩方阵 M 的精确极分解正交因子 U V^T = M (M^T M)^{-1/2}。"""
    MtM = _mat_mul(_mat_T(M), M)
    eigs, V = _jacobi_sym_eig(MtM)
    inv_sqrt_S = [
        [1.0 / math.sqrt(eigs[i]) if i == j else 0.0 for j in range(len(eigs))]
        for i in range(len(eigs))
    ]
    MtM_inv_sqrt = _mat_mul(_mat_mul(V, inv_sqrt_S), _mat_T(V))
    return _mat_mul(M, MtM_inv_sqrt)


def exp4_muon_newton_schulz(steps: int = 5) -> dict:
    """对病态 3x3 动量矩阵 M 跑 5 步 Muon 五次 Newton-Schulz 迭代。

    使用两个旋转正交阵 U, V 构造真实奇异值为 (10.0, 1.0, 0.05)（条件数 200）的 3x3 动量矩阵 M，
    Frobenius 归一化后初始奇异值约为 (0.9950, 0.0995, 0.0050)，对比：
      - Muon 调优系数 (a=3.4445, b=-4.7750, c=2.0315)
      - 经典基线系数 (a=2.0, b=-1.5, c=0.5)
    """
    # 构造显式正交阵 U (绕 z 轴 30 度 * 绕 x 轴 40 度) 与 V (绕 y 轴 55 度)
    c1, s1 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    c2, s2 = math.cos(math.radians(40.0)), math.sin(math.radians(40.0))
    c3, s3 = math.cos(math.radians(55.0)), math.sin(math.radians(55.0))
    Rz = [[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]]
    Rx = [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]]
    U = _mat_mul(Rz, Rx)
    V = [[c3, 0.0, s3], [0.0, 1.0, 0.0], [-s3, 0.0, c3]]
    S_diag = [[10.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.05]]
    M = _mat_mul(_mat_mul(U, S_diag), _mat_T(V))

    polar_true = _exact_polar_factor(M)
    I3 = _eye(3)

    def run_ns(a: float, b: float, c: float) -> list[dict]:
        norm_M = _frob_norm(M) + 1e-7
        X = [[M[i][j] / norm_M for j in range(3)] for i in range(3)]
        hist = []
        for k in range(steps + 1):
            XtX = _mat_mul(_mat_T(X), X)
            ortho_err = _frob_norm(_mat_add(XtX, I3, 1.0, -1.0))
            polar_err = _frob_norm(_mat_add(X, polar_true, 1.0, -1.0))
            svs = _singular_values(X)
            hist.append(
                {
                    "step": k,
                    "ortho_err": ortho_err,
                    "polar_err": polar_err,
                    "singular_values": svs,
                }
            )
            if k < steps:
                A = _mat_mul(X, _mat_T(X))
                A2 = _mat_mul(A, A)
                B = _mat_add(A, A2, b, c)
                X = _mat_add(X, _mat_mul(B, X), a, 1.0)
        return hist

    return {
        "input_singular_values": _singular_values(M),
        "input_frob_norm": _frob_norm(M),
        "muon_tuned": run_ns(3.4445, -4.7750, 2.0315),
        "baseline_quintic": run_ns(2.0, -1.5, 0.5),
    }


# ---------------------------------------------------------------------------
# 实验 5：Reddi et al. (2018) Adam 1D 凸优化非收敛反例 vs AMSGrad
# ---------------------------------------------------------------------------


def exp5_reddi_adam_counterexample(steps: int = 3000) -> dict:
    """Reddi et al. (ICLR 2018) 周期在线凸优化反例（区间 [-1, 1]，真最优 x* = -1）：
      t % 3 == 1: f_t(x) = 10 * x  (g_t = +10)
      否则       : f_t(x) = -1 * x  (g_t = -1)
    平均损失斜率 = (10 - 1 - 1)/3 = +8/3 > 0，故最优解必为 x* = -1。
    当 beta1 = 0, beta2 = 0.001（快速遗忘历史大梯度）时，标准 Adam 的有效步长在负梯度步被放大，
    每周期净漂移为正，最终收敛到最差边界 x = +1；AMSGrad 锁定历史最大二阶矩，稳健收敛到 x* = -1。
    """
    b2 = 0.001
    eps = 1e-8

    x_adam = 0.0
    v_adam = 0.0
    x_ams = 0.0
    v_ams = 0.0
    v_max = 0.0

    for t in range(1, steps + 1):
        g = 10.0 if (t % 3 == 1) else -1.0
        eta_t = 1.0 / math.sqrt(t)

        # Adam (带偏差修正)
        v_adam = b2 * v_adam + (1.0 - b2) * g * g
        v_adam_hat = v_adam / (1.0 - b2**t)
        x_adam = max(-1.0, min(1.0, x_adam - eta_t * g / (math.sqrt(v_adam_hat) + eps)))

        # AMSGrad: 维护历史最大二阶矩 v_max
        v_ams = b2 * v_ams + (1.0 - b2) * g * g
        v_max = max(v_max, v_ams)
        x_ams = max(-1.0, min(1.0, x_ams - eta_t * g / (math.sqrt(v_max) + eps)))

    return {
        "steps": steps,
        "true_opt": -1.0,
        "adam_final_x": x_adam,
        "amsgrad_final_x": x_ams,
    }


def main() -> None:
    print("=== 实验 1：Robbins-Monro 含噪求根（g(w)=w-3, sigma=1, T=2000, M=100） ===")
    r1 = exp1_robbins_monro()
    for k in ("harmonic_1_over_k", "constant_0.15", "fast_0.5_over_k2"):
        d = r1[k]
        print(
            f"  {k:20s} | mean={d['mean_final']:.4f} | bias={d['bias']:+.4f} "
            f"| std={d['std_final']:.4f} | var={d['var_final']:.5f} | MAE={d['mean_abs_err']:.4f}"
        )
        cp_str = ", ".join(f"k={c}:{d['rmse_cp'][c]:.3f}" for c in [0, 10, 50, 200, 500, 2000])
        print(f"    RMSE checkpoints : {cp_str}")
        t0_str = ", ".join(f"k={c}:{d['trial0_traj'][c]:.3f}" for c in [0, 5, 20, 100, 500, 2000])
        print(f"    trial0 w_k       : {t0_str}")
    th = r1["theory"]
    print(
        f"  [理论] 1/k std(2000)={th['harmonic_std_2000']:.4f}, "
        f"const var={th['constant_steady_var']:.5f} (std={th['constant_steady_std']:.4f}), "
        f"fast det_lim={th['fast_det_limit_2000']:.4f} (Euler inf={th['fast_euler_limit_inf']:.4f})"
    )

    print("\n=== 实验 2：病态二次碗（kappa=50, w0=(-4,1), tol=1e-4） ===")
    r2 = exp2_ill_conditioned_bowl()
    for k, d in r2.items():
        print(f"  {k:26s} | steps={d['steps']} | final_loss={d['final_loss']:.3e}")
        pts = ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in d["traj_head"][:8])
        print(f"    head8: {pts}")

    print("\n=== 实验 3：Adam+L2 vs AdamW 各向异性梯度权重衰减（T=500, eta=0.01, lam=0.1） ===")
    r3 = exp3_adam_l2_vs_adamw()
    print(f"  纯衰减基准 (1 - eta*lam)^500 = {r3['pure_decay_ref']:.4f}")
    print(
        f"  Adam+L2 | w_big={r3['adam_l2_w_big']:.4f} (lam_eff={r3['adam_l2_eff_lam_big']:.4f}) "
        f"| w_small={r3['adam_l2_w_small']:.4f} (lam_eff={r3['adam_l2_eff_lam_small']:.4f})"
    )
    print(
        f"  AdamW   | w_big={r3['adamw_w_big']:.4f} (lam_eff={r3['adamw_eff_lam_big']:.4f}) "
        f"| w_small={r3['adamw_w_small']:.4f} (lam_eff={r3['adamw_eff_lam_small']:.4f})"
    )

    print("\n=== 实验 4：Muon 五次 Newton-Schulz 5 步矩阵正交化（3x3, sigma=(10, 1, 0.05)） ===")
    r4 = exp4_muon_newton_schulz()
    print(
        f"  输入奇异值: {[round(s, 4) for s in r4['input_singular_values']]}, "
        f"||M||_F = {r4['input_frob_norm']:.4f}"
    )
    for scheme in ("muon_tuned", "baseline_quintic"):
        print(f"  [{scheme}]")
        for row in r4[scheme]:
            svs = ", ".join(f"{s:.4f}" for s in row["singular_values"])
            print(
                f"    step {row['step']} | ||X^TX - I||_F={row['ortho_err']:.4f} "
                f"| ||X - UV^T||_F={row['polar_err']:.4f} | sv=[{svs}]"
            )

    print("\n=== 实验 5：Reddi et al. (2018) Adam 非收敛反例 vs AMSGrad（T=3000） ===")
    r5 = exp5_reddi_adam_counterexample()
    print(
        f"  真最优 x*={r5['true_opt']:+.1f} | Adam x_T={r5['adam_final_x']:+.4f} "
        f"| AMSGrad x_T={r5['amsgrad_final_x']:+.4f}"
    )


if __name__ == "__main__":
    main()
