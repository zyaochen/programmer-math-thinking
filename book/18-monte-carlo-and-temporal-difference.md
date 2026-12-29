# MATH-18｜决策与强化学习对齐｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析

> **一句话**：拿掉转移矩阵 $`p(s'|s,a)`$ 后，无模型学习用两条数学底座从交互轨迹反推贝尔曼解：蒙特卡洛以大数定律对完整回报取均值，时序差分（TD(0)、Sarsa 与 Q-learning）以 Robbins-Monro 随机逼近在单步噪声中求贝尔曼方程与最优方程的根。
>
> 🎯 **这篇解决什么问题**：
> - 为什么无模型控制必须估计动作值 $`q_\pi(s,a)`$，以及为何纯贪心（$`\epsilon = 0`$）只需一次霉运采样就会永久错失最优动作；
> - 为什么在五状态随机行走里，初始有偏的 TD(0) 经 100 回合就能把值函数 RMSE 压到 0.0495（$`\alpha=0.05`$ 为 0.0328），比无偏蒙特卡洛（0.1101）低一倍以上；
> - 为什么理论上能学出最短路（-13）的 Q-learning，在 4×12 悬崖行走训练期的在线回报（-49.97）却远逊于 Sarsa（-28.44）和 Expected Sarsa（-20.98）；
> - 为什么 10 个均值均为 -0.1 的噪声动作能让标准 Q-learning 96.0% 误选次优分支，而 Double Q-learning 能把它迅速压回 5% 探索底线。
>
> 阅读路径与实证说明：第 1 章以三个工程困惑建立无模型采样直觉；第 2 章沿 MC Basic → 探索性出发 → $`\epsilon`$-软策略推导蒙特卡洛控制；第 3 章以 Robbins-Monro 统一 TD(0)、$`n`$-step TD、Sarsa、Expected Sarsa、Q-learning 与 Double Q-learning 的四条收敛定理；第 4 章用纯 Python 标准库给出五组实证；第 5–6 章结合公开案例、路由示意与直觉 Q&A。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（动作值与探索覆盖）**：失去转移核 $`p(s'|s,a)`$ 后，仅有状态值 $`v_\pi(s)`$ 无法完成策略改进；无模型控制必须直接估计动作值 $`q_\pi(s,a)`$，并通过 $`\epsilon`$-软策略保障所有 $`(s,a)`$ 无限次访问 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[3]](http://incompleteideas.net/book/the-book-2nd.html)。
- **结论 2（TD 的随机逼近统一）**：TD(0) 是将贝尔曼方程改写为求根方程 $`g(v) = v - \mathbb{E}[R + \gamma v(S')] = 0`$ 后套用 Robbins-Monro 的结果 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[8]](https://doi.org/10.1214/aoms/1177729586)。
  - 五状态随机行走 100 回合内，TD(0) 以极小初偏换取大幅降方差，RMSE 降至 0.0495（$`\alpha=0.10`$）与 0.0328（$`\alpha=0.05`$），大幅领先 MC 的 0.1101（$`\alpha=0.04`$） [[4]](https://doi.org/10.1007/BF00115009)。
- **结论 3（$`n`$-step TD 的 U 形谱系）**：TD(0)（$`n=1`$）与 MC（$`n=\infty`$）构成 $`n`$-step TD 的两端；19 状态随机行走前 10 回合中，$`n=4`$ 以最小 RMSE 0.2624 胜过 $`n=1`$（0.3450）与 MC（0.5125） [[3]](http://incompleteideas.net/book/the-book-2nd.html)。
- **结论 4（同策略安全 vs 异策略最优）**：Sarsa 与 Expected Sarsa 将探索风险编入值表，在 4×12 悬崖行走取得 -28.44 与 -20.98 稳态在线回报（百回合坠崖 5.42 次与 3.73 次）。
  - Q-learning 直解贝尔曼最优方程，30/30 种子学出最优最短路（-13.00），却因贴崖探索百回合坠崖 33.26 次、稳态在线回报跌至 -49.97 [[6]](https://doi.org/10.1007/BF00992698) [[12]](https://doi.org/10.1023/A:1007678930559) [[14]](https://doi.org/10.1109/ADPRL.2009.4927542)。
- **结论 5（最大化偏差与双表解耦）**：对含噪动作值表取最大触发 Jensen 不等式 $`\mathbb{E}[\max_a \hat{Q}] \ge \max_a \mathbb{E}[\hat{Q}]`$，10 个 $`\mathcal{N}(-0.1, 1)`$ 动作的最大值期望达 +1.4430（正偏 +1.5430），令 Q-learning 误选率冲上 96.0% 峰值。
  - Double Q-learning 以双表解耦选动作与估值，将 300 回合均值误选率从 36.5% 压至 11.4% 并逼近 5% 理论底线 [[15]](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)。

本篇位于全书「决策与对齐（Decision & Alignment）」维度，承接 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 的 Robbins-Monro 定理与 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 的贝尔曼方程，系统吸收赵世钰《Mathematical Foundations of Reinforcement Learning》第 5–7 章脉络 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[2]](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)，完成有限状态查表无模型学习的收口，并铺垫 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 的函数逼近与策略梯度。

![去掉转移模型后，从蒙特卡洛走到时序差分与双表解耦](assets/18-monte-carlo-and-temporal-difference/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 拿掉环境模型后哪些直觉失效 | 样本替代期望、探索死角、过估计 | 识别在线风险与噪声幻觉 |
| 第 2 章 | 蒙特卡洛如何无模型评估与控制 | 大数定律、探索性出发、$`\epsilon`$-软策略 | 回合制评估与探索税权衡 |
| 第 3 章 | TD、Sarsa、Q-learning 与 Double Q 为何收敛 | RM 随机逼近、$`\ell_\infty`$ 压缩、GLIE、Jensen | 步长设计、同/异策略与防过估 |
| 第 4 章 | 五组基准的精确数值边界在哪里 | RMSE 曲线、悬崖回报、$`n`$-step U 形谱 | 标准库复现与收敛诊断 |
| 第 5 章 | 查表思想如何延伸至真实系统与深度 RL | 自博弈 TD($`\lambda`$)、目标解耦、风险边界 | TD-Gammon、Double DQN 与路由 |
| 第 6 章 | 高频误区如何澄清、上线查什么 | 隐式 MLE、单步免 IS、稳态噪声球 | 五组 Q&A 与八项自检表 |

---

## 第 1 章 · 动机与直觉：没有模型就必须有数据

[MATH-17](./17-mdp-bellman-equations-and-dp.md) 借助完整环境模型 $`p(s'|s,a)`$ 与 $`p(r|s,a)`$，将 MDP 评估化归为线性系统 $`\mathbf{v}_\pi = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}_\pi`$，并用 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的压缩映射证明最优算子 $`\mathcal{T}^*`$ 必然几何收敛。但在真实世界，这个前提几乎总不成立：双陆棋状态空间约 $`10^{20}`$ 量级 [[17]](https://doi.org/10.1145/203330.203343)，网络链路延迟与用户偏好随时间漂移，转移矩阵既写不出来也存不下。

没有模型，就必须有数据 [[1]](https://doi.org/10.1007/978-981-97-3944-8)。智能体向黑盒环境发送动作，从交互轨迹 $`(s_0, a_0, r_1, s_1, \dots)`$ 中直接逼近值函数与最优策略。把「解析期望」换成「有限噪声样本」后，三个反直觉现象随之显现。

### 1.1 困惑一：一次霉运样本永久锁死纯贪心策略

考虑单状态双动作决策：动作 0 恒得 +1.0；动作 1 以 0.6 概率得 +3.0、0.4 概率得 -1.0，真实期望为 1.4。若冷启动各试一次时，动作 0 拿到 +1.0，动作 1 恰巧摇出 -1.0，此后一旦采用纯贪心（$`\epsilon = 0`$），智能体将永远只选动作 0，动作 1 的访问次数定格在 1，200 组独立实验中识别出最优动作的比例恰好为 0.0%（见第 4.5 节）。无模型场景下，探索是收敛的必要条件。

### 1.2 困惑二：理论最优的算法在线训练回报更低

在 4×12 悬崖网格（起点左下、终点右下、底边中间十格踩空扣 -100 并弹回起点、普通步扣 -1）[[3]](http://incompleteideas.net/book/the-book-2nd.html) 中，紧贴悬崖直行只需 13 步（最优回报 -13）。但只要训练期仍保留 10% 随机探索，沿悬崖走十步就会频频踩空。实测显示，瞄准确定性最优解的 Q-learning 在训练期稳态平均回报仅 -49.97，反而落后主动绕行顶部的 Sarsa（-28.44）和 Expected Sarsa（-20.98）二十多分。

### 1.3 困惑三：十个赔钱动作制造 96% 的幻觉最优

状态 $`A`$ 向右直接结束得 0 分，向左进入状态 $`B`$（0 分）后有 10 个出口，每个出口奖励均独立服从 $`\mathcal{N}(-0.1, 1^2)`$ [[3]](http://incompleteideas.net/book/the-book-2nd.html) [[15]](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)。向左的真实价值 -0.1 严格不如向右的 0。可若对 10 个含噪动作估计取最大值 $`\max_a \hat{Q}(B,a)`$，偶发的正向高斯噪声会被放大成虚假高分倒灌回 $`\hat{Q}(A,\text{left})`$，使标准 Q-learning 在第 22 回合以 96.0% 的比例一头扎进赔钱分支。

这三个困惑标定了本章的五条数学主线：样本替换期望、软策略覆盖、时序差分降方差、同/异策略安全分流与双表消除过估计。

---

## 第 2 章 · 蒙特卡洛家族：从 MC Basic、探索性出发到 $`\epsilon`$-软策略

### 2.1 用样本均值替代期望：为何无模型必须估计动作值

回忆有模型策略迭代的贪心改进步需要一步前瞻 $`q_\pi(s,a) = \sum_r r\,p(r|s,a) + \gamma \sum_{s'} p(s'|s,a) v_\pi(s')`$。失去转移核后，即使已知精确的 $`v_\pi(s)`$，依然无法反推哪个动作能通向高值状态。因此无模型控制必须直接定义并估计动作值期望 [[1]](https://doi.org/10.1007/978-981-97-3944-8)：

$$
q_\pi(s, a) = \mathbb{E}_\pi\bigl[G_t \mid S_t = s,\, A_t = a\bigr], \qquad G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}
$$

有了动作值表 $`\hat{q}_\pi(s,a)`$，策略改进退化为纯本地比较 $`\arg\max_{a} \hat{q}_\pi(s,a)`$。按 [MATH-05](./05-probability-bayes-and-heavy-tails.md) 的大数定律，从 $`(s,a)`$ 出发按策略 $`\pi`$ 独立运行 $`N`$ 条完整回合，收集回报样本 $`g^{(1)}, \dots, g^{(N)}`$，用样本均值估计动作值：

$$
\hat{q}_\pi(s, a) = \frac{1}{N} \sum_{i=1}^{N} g^{(i)}
$$

在方差有限时，$`\hat{q}_\pi(s,a)`$ 严格无偏且随 $`N \to \infty`$ 几乎必然收敛到 $`q_\pi(s,a)`$。把策略迭代的解析评估步替换成这套采样均值，就是最基础的 MC Basic 算法 [[1]](https://doi.org/10.1007/978-981-97-3944-8)。

### 2.2 从 MC Basic 到探索性出发（MC Exploring Starts）

MC Basic 暴露了两处巨大浪费：一是跑完一条长回合只更新起点 $`(s_0, a_0)`$，白白丢弃途中经过的所有子轨迹；二是等所有 $`(s,a)`$ 采够大批样本才改进一次策略。借鉴广义策略迭代（GPI）思路，可以同步做两项改造：

1. **子轨迹复用**：从轨迹末端倒推累加 $`G_t = R_{t+1} + \gamma G_{t+1}`$，一次更新沿途所有 $`(S_t, A_t)`$。同回合重复访问同一 $`(s,a)`$ 时，仅计首访为首次访问 MC（First-Visit MC），全计为每次访问 MC（Every-Visit MC），二者在访问次数趋于无穷时均一致收敛 [[3]](http://incompleteideas.net/book/the-book-2nd.html)。
2. **逐回合乐观改进**：每结束一条回合就立即更新经过状态的均值并做贪心改进。

为避免纯贪心锁死未访问动作，该方案要求每个状态-动作对 $`(s,a)`$ 都能以严格正概率作为回合起点，即 MC Exploring Starts（探索性出发） [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[3]](http://incompleteideas.net/book/the-book-2nd.html)。Tsitsiklis（2002）证明了在满足遍历与步长条件的有限 MDP 上，这类乐观蒙特卡洛策略迭代以概率 1 收敛到最优动作值 $`q^*`$ [[13]](https://jmlr.org/papers/v3/tsitsiklis02a.html)。但物理与线上系统无法凭空把环境状态瞬移到任意 $`(s,a)`$ 开启回合，探索必须从外部重置转移到策略内部。

### 2.3 MC $`\epsilon`$-greedy：软策略覆盖与探索税

去掉探索性出发后，只需限定策略属于 $`\epsilon`$-软策略族 $`\Pi_\epsilon`$（$`\epsilon \in (0, 1]`$），即对一切 $`s \in \mathcal{S}, a \in \mathcal{A}(s)`$ 满足 $`\pi(a|s) \ge \epsilon / |\mathcal{A}(s)| > 0`$。其典型代表是 $`\epsilon`$-greedy 策略：贪心动作概率为 $`1 - \epsilon + \epsilon/|\mathcal{A}|`$，其余非贪心动作各为 $`\epsilon/|\mathcal{A}|`$。

在遍历环境下，任意 $`\epsilon > 0`$ 保障全部 $`(s,a)`$ 无限次访问。同时，策略改进定理在 $`\Pi_\epsilon`$ 内依然严格保持单调提升 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[3]](http://incompleteideas.net/book/the-book-2nd.html)：对 $`\pi \in \Pi_\epsilon`$ 构造关于 $`q_\pi`$ 的 $`\epsilon`$-greedy 策略 $`\pi'`$，在每个状态 $`s`$ 均有

$$
\sum_{a} \pi'(a \mid s)\, q_\pi(s, a)
= \frac{\epsilon}{|\mathcal{A}|} \sum_{a} q_\pi(s,a) + (1-\epsilon)\max_{a} q_\pi(s,a)
\ge \frac{\epsilon}{|\mathcal{A}|} \sum_{a} q_\pi(s,a) + (1-\epsilon)\sum_{a} \frac{\pi(a|s)-\epsilon/|\mathcal{A}|}{1-\epsilon} q_\pi(s,a)
= v_\pi(s)
$$

展开贝尔曼递推即得 $`v_{\pi'}(s) \ge v_\pi(s)`$ 逐状态成立。于是 MC $`\epsilon`$-greedy 在 $`\Pi_\epsilon`$ 内单调逼近 $`\epsilon`$-最优策略。但固定 $`\epsilon > 0`$ 必然付出「探索税」——每步以 $`\epsilon(1 - 1/|\mathcal{A}|)`$ 的概率故意选次优动作（对应 [MATH-16](./16-bandits-online-learning-and-regret.md) 的线性后悔）；要收敛到绝对最优 $`\pi^*`$，必须在后期按 GLIE 条件将 $`\epsilon_k \to 0`$。

即便走通了无模型控制，蒙特卡洛仍受限于两道硬墙：必须等待回合终止才能算 $`G_t`$（无法处理持续任务），且整条轨迹的随机转移与动作噪声叠加使回报方差极高。破局的关键在于用 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 的随机逼近做单步在线自举。

---

## 第 3 章 · 核心定理：时序差分 TD、Sarsa 与 Q-learning 的随机逼近统一

### 3.1 数学统一：TD(0) 是用 Robbins-Monro 求解 Bellman 方程

在赵世钰的框架下，TD(0) 的数学身份极为清晰：它直接把 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 的 Robbins-Monro（RM）求根算法套在状态值贝尔曼方程上 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[8]](https://doi.org/10.1214/aoms/1177729586)。将固定策略 $`\pi`$ 的贝尔曼方程移项写为求根形式：

$$
g\bigl(v(s)\bigr) \triangleq v(s) - \mathbb{E}_\pi\bigl[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s\bigr] = 0
$$

没有模型时，用单步交互样本 $`(s_t, r_{t+1}, s_{t+1})`$ 替代期望、用当前估计 $`v_t(s_{t+1})`$ 暂代未知 $`v_\pi(s_{t+1})`$，得含噪观测 $`\tilde{g}_t = v_t(s_t) - [r_{t+1} + \gamma v_t(s_{t+1})]`$。代入 RM 迭代 $`v_{t+1}(s_t) = v_t(s_t) - \alpha_t \tilde{g}_t`$，直接导出 Richard Sutton（1988）的 TD(0) 更新公式 [[4]](https://doi.org/10.1007/BF00115009)：

$$
v_{t+1}(s_t) = v_t(s_t) + \alpha_t \Bigl[\underbrace{r_{t+1} + \gamma v_t(s_{t+1})}_{\text{TD Target } \bar{v}_t} - v_t(s_t)\Bigr]
$$

其中 $`\delta_t \triangleq r_{t+1} + \gamma v_t(s_{t+1}) - v_t(s_t)`$ 称为时序差分误差（TD Error）。该式集成了三个特性：

- **单步在线**：观测到一步转移立刻更新，不依赖回合终点，适配持续任务；
- **自举（Bootstrapping）**：TD Target $`\bar{v}_t`$ 用当前值表估计后继状态价值。初值不准时存在初始偏差，但只承载单步随机性，方差远低于完整轨迹回报 $`G_t`$；
- **贝尔曼残差归零**：在所有状态上将期望 TD Error 压为零，等价于求得线性方程 $`(\mathbf{I}-\gamma\mathbf{P}_\pi)\mathbf{v} = \mathbf{r}_\pi`$ 的唯一解 $`\mathbf{v}_\pi`$。

### 3.2 定理 1：TD(0) 的几乎必然收敛定理

因为 $`v_t(s_{t+1})`$ 随迭代同步变动，严格收敛证明需联合 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的最大范数压缩性与 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 的随机逼近框架 [[7]](https://doi.org/10.1007/BF00992701) [[9]](https://doi.org/10.1162/neco.1994.6.6.1185)。

**定理 1（查表 TD(0) 几乎必然收敛定理）**

设有限 MDP 在固定策略 $`\pi`$ 下奖励有界、$`\gamma \in [0, 1)`$（必在有限步终止的回合任务允许 $`\gamma = 1`$）。若对每个状态 $`s \in \mathcal{S}`$，其步长序列（未访问 $`s`$ 时取 0）几乎必然满足 Robbins-Monro 条件

$$
\sum_{t=0}^{\infty} \alpha_t(s) = \infty, \qquad \sum_{t=0}^{\infty} \alpha_t^2(s) < \infty
$$

则 TD(0) 生成的值向量 $`\mathbf{v}_t`$ 以概率 1 收敛到 $`\mathbf{v}_\pi`$ [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[9]](https://doi.org/10.1162/neco.1994.6.6.1185)。

**证明思路**

令误差 $`\boldsymbol{\Delta}_t = \mathbf{v}_t - \mathbf{v}_\pi`$，贝尔曼算子 $`(\mathcal{T}_\pi \mathbf{v})(s) = \mathbb{E}_\pi[R_{t+1} + \gamma v(S_{t+1}) \mid S_t = s]`$。将 TD(0) 写成随机逼近分解式：

$$
\Delta_{t+1}(s) = \bigl(1 - \alpha_t(s)\bigr)\Delta_t(s) + \alpha_t(s)\Bigl[\bigl((\mathcal{T}_\pi \mathbf{v}_t)(s) - v_\pi(s)\bigr) + w_t(s)\Bigr]
$$

其中 $`w_t(s) = r_{t+1} + \gamma v_t(s_{t+1}) - (\mathcal{T}_\pi \mathbf{v}_t)(s)`$。方括号内两项满足两项条件：
- 由 $`\mathbf{v}_\pi = \mathcal{T}_\pi \mathbf{v}_\pi`$ 与最大范数压缩性，$`\|\mathcal{T}_\pi \mathbf{v}_t - \mathbf{v}_\pi\|_\infty \le \gamma \|\boldsymbol{\Delta}_t\|_\infty`$；
- 关于历史信息流 $`\mathcal{F}_t`$，$`\mathbb{E}[w_t(s) \mid \mathcal{F}_t] = 0`$ 且条件方差满足 $`\mathrm{Var}(w_t(s) \mid \mathcal{F}_t) \le C(1 + \|\boldsymbol{\Delta}_t\|_\infty^2)`$。

由 Jaakkola-Jordan-Singh（1994）随机动态规划定理 [[9]](https://doi.org/10.1162/neco.1994.6.6.1185)（或 Tsitsiklis 1994 [[10]](https://doi.org/10.1007/BF00993306)），$`\sum \alpha_t^2 < \infty`$ 将鞅差噪声累积压至零，$`\sum \alpha_t = \infty`$ 配合 $`\gamma < 1`$ 使误差上界持续收缩，故 $`\|\boldsymbol{\Delta}_t\|_\infty \to 0`$ 几乎必然成立。证毕。

若采用固定常数步长 $`\alpha \in (0,1)`$，均值 $`\mathbb{E}[\mathbf{v}_t]`$ 仍收敛至 $`\mathbf{v}_\pi`$，但样本路径会停留在真值旁半径 $`O(\sqrt{\alpha})`$ 的稳态噪声球内震荡。

### 3.3 MC vs TD(0) 与 $`n`$-step TD 连续谱系

TD(0) 看 1 步即自举，MC 看到回合结束才停止。在其间定义 $`n`$-step 截断回报 [[3]](http://incompleteideas.net/book/the-book-2nd.html)：

$$
G_{t:t+n} \triangleq \sum_{k=0}^{n-1} \gamma^k R_{t+k+1} + \gamma^n V(S_{t+n}) \qquad (t + n < T)
$$

若 $`t+n \ge T`$ 则取完整回报 $`G_t`$，按 $`V(S_t) \leftarrow V(S_t) + \alpha(G_{t:t+n} - V(S_t))`$ 更新。显然 $`n=1`$ 为 TD(0)，$`n=\infty`$ 为 MC。随着 $`n`$ 增大，条件期望偏差上界 $`\gamma^n \|V - v_\pi\|_\infty`$ 指数衰减且每回合奖励信号向前多传 $`n`$ 格，但前 $`n`$ 步累积采样方差同步上升。

![五状态随机行走里，时序差分误差比蒙特卡洛低一倍多](assets/18-monte-carlo-and-temporal-difference/fig-02.svg)

图 fig-02 给出五状态随机行走（50 种子均值、100 回合）的 RMSE 曲线 [[4]](https://doi.org/10.1007/BF00115009)。TD(0) 在 $`\alpha=0.10`$ 下 30 回合即由 0.2357 降至 0.0495，$`\alpha=0.05`$ 在第 100 回合进一步降至 0.0328；而 MC 在 $`\alpha=0.04`$ 下因高方差滞留在 0.1101（比 TD 高出一倍多），$`\alpha=0.02`$ 也仅达 0.0807。第 4.4 节的 19 状态链条更清楚地显示，$`n=4`$ 以 0.2624 处于偏差-方差 U 形谱底端。

### 3.4 同策略控制：Sarsa、GLIE 条件与 Expected Sarsa

将 RM 施加于动作值贝尔曼方程 $`q_\pi(s,a) = \mathbb{E}_\pi[R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) \mid S_t=s, A_t=a]`$，即得 Rummery 与 Niranjan（1994）提出的 Sarsa 五元组更新 [[11]](https://mi.eng.cam.ac.uk/reports/svr-ftp/auto-pdf/rummery_tr166.pdf)：

$$
Q_{t+1}(S_t, A_t) = Q_t(S_t, A_t) + \alpha_t \Bigl[R_{t+1} + \gamma Q_t(S_{t+1}, A_{t+1}) - Q_t(S_t, A_t)\Bigr]
$$

其中 $`A_{t+1}`$ 为智能体实际采样执行的下步动作，行为策略与目标策略合一，属同策略（On-policy）控制。

**定理 2（Sarsa 在 GLIE 下的几乎必然收敛定理）**

若策略序列 $`\{\pi_t\}`$ 满足 GLIE（Greedy in the Limit with Infinite Exploration：全状态-动作对无限次访问，且以概率 1 渐近贪心，如 $`\epsilon_k = 1/k`$），在有限 MDP、有界奖励与 RM 步长条件下，Sarsa 生成的 $`Q_t`$ 以概率 1 收敛到 $`q^*`$，策略收敛到 $`\pi^*`$ [[12]](https://doi.org/10.1023/A:1007678930559)。

Sarsa 的更新目标受 $`A_{t+1}`$ 抽签随机性影响，大步长下方差偏大。van Seijen 等人（2009）提出 Expected Sarsa，直接用已知策略分布对下步动作求条件期望 [[14]](https://doi.org/10.1109/ADPRL.2009.4927542)：

$$
Q_{t+1}(S_t, A_t) = Q_t(S_t, A_t) + \alpha_t \left[R_{t+1} + \gamma \sum_{a' \in \mathcal{A}} \pi(a' \mid S_{t+1})\, Q_t(S_{t+1}, a') - Q_t(S_t, A_t)\right]
$$

由全方差公式，记两者更新目标为 $`Y_{\text{Sarsa}}`$ 与 $`Y_{\text{Exp}}`$，二者条件期望相同，而方差严格满足：

$$
\mathrm{Var}(Y_{\text{Sarsa}}) = \mathrm{Var}(Y_{\text{Exp}}) + \gamma^2\, \mathbb{E}\Bigl[\mathrm{Var}_{A_{t+1}\sim\pi}\bigl(Q_t(S_{t+1}, A_{t+1}) \mid S_{t+1}\bigr)\Bigr] \ge \mathrm{Var}(Y_{\text{Exp}})
$$

仅花费 $`O(|\mathcal{A}|)`$ 本地算术（无需环境模型），Expected Sarsa 就剥离了下步动作采样方差，因而在大步长下比 Sarsa 稳健得多。

### 3.5 异策略控制：Q-learning 与 Watkins-Dayan 收敛定理

若把 RM 直接瞄准动作值贝尔曼最优方程 $`q^*(s,a) = \mathbb{E}[R_{t+1} + \gamma \max_{a'} q^*(S_{t+1}, a') \mid S_t=s, A_t=a]`$，即得到 Watkins（1989）的 Q-learning 更新式 [[5]](https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf) [[1]](https://doi.org/10.1007/978-981-97-3944-8)：

$$
Q_{t+1}(S_t, A_t) = Q_t(S_t, A_t) + \alpha_t \left[R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q_t(S_{t+1}, a') - Q_t(S_t, A_t)\right]
$$

这里数据收集用的行为策略 $`\pi_b`$（探索或离线日志）与被评估的确定性贪心目标策略 $`\pi_T`$ 彻底解耦，构成异策略（Off-policy）学习。

**定理 3（Watkins-Dayan Q-learning 几乎必然收敛定理）**

在有限 MDP 中，设奖励有界、$`\gamma \in [0,1)`$（必然终止的随机最短路允许 $`\gamma=1`$）。只要行为策略保证每个 $`(s,a)`$ 被访问无限次且步长满足 RM 条件 $`\sum_t \alpha_t(s,a) = \infty, \sum_t \alpha_t^2(s,a) < \infty`$，Q-learning 生成的 $`Q_t`$ 以概率 1 收敛到唯一最优 $`q^*`$ [[6]](https://doi.org/10.1007/BF00992698) [[10]](https://doi.org/10.1007/BF00993306)。

**证明骨架**

记最优算子 $`(\mathcal{T}^* Q)(s,a) = \mathbb{E}[R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a') \mid S_t=s, A_t=a]`$。利用 $`|\max_x f(x) - \max_x g(x)| \le \max_x |f(x)-g(x)|`$，立得 $`\|\mathcal{T}^* Q_1 - \mathcal{T}^* Q_2\|_\infty \le \gamma \|Q_1 - Q_2\|_\infty`$，故 $`\mathcal{T}^*`$ 为 $`\gamma`$-压缩映射。

令 $`\Delta_t = Q_t - q^*`$，更新式分解为确定性压缩项加零均值二次方差界鞅差噪声 $`w_t`$，直接套用异步压缩随机逼近定理 [[9]](https://doi.org/10.1162/neco.1994.6.6.1185) [[10]](https://doi.org/10.1007/BF00993306) 即证 $`\|Q_t - q^*\|_\infty \to 0`$ 几乎必然成立。证毕。

但收敛到 $`q^*`$ 只关乎关闭探索后的离线最优性，不保证训练期在线回报高。图 fig-03 的 4×12 悬崖行走直观展示了这一分野：Q-learning 学出贴崖 13 步最短路（-13），训练期在 $`\epsilon=0.1`$ 下却每百回合坠崖 33.26 次，稳态在线回报仅 -49.97；Sarsa 与 Expected Sarsa 主动绕向顶边，百回合坠崖分别降至 5.42 次与 3.73 次，稳态在线回报升至 -28.44 与 -20.98。

![悬崖行走中，异策略贴崖致在线回报比同策略低二十多](assets/18-monte-carlo-and-temporal-difference/fig-03.svg)

### 3.6 定理 4：最大化过估计偏差与 Double Q-learning 的双表解耦

在有限样本阶段，每个动作估计 $`\hat{Q}(s', a) = q(s', a) + e_a`$ 都含噪声。标准 Q-learning 用同一张表既选最优动作又给该动作估值，触发系统性正向偏差。

**定理 4（Jensen 最大化偏差与 Double Q-learning 解耦定理）**

1. **正向过估计**：设 $`|\mathcal{A}| = K \ge 2`$，各动作估计无偏（$`\mathbb{E}[\hat{Q}(s,a)] = q(s,a)`$）。因 $`f(\mathbf{x}) = \max_a x_a`$ 为凸函数，由 Jensen 不等式恒有
   $$
   \mathbb{E}\Bigl[\max_{a \in \mathcal{A}} \hat{Q}(s, a)\Bigr] \ge \max_{a \in \mathcal{A}} \mathbb{E}\bigl[\hat{Q}(s, a)\bigr] = \max_{a \in \mathcal{A}} q(s, a)
   $$
   当动作分布支撑集重叠导致最优下标随机波动时严格大于；当 $`K`$ 个同均值动作误差为 $`\mathcal{N}(0,\sigma^2)`$ 时，正向过估计随 $`\sigma\sqrt{2\ln K}`$ 增长 [[15]](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)。
2. **双表解耦**：维护两张独立更新的表 $`Q^A, Q^B`$（交互策略基于 $`Q^A + Q^B`$ 做 $`\epsilon`$-greedy）。每条转移样本以 0.5 概率随机选一张表更新，例如更新 $`Q^A`$ 时用 $`Q^A`$ 挑动作、$`Q^B`$ 给估值：
   $$
   Q^A(S_t, A_t) \leftarrow Q^A(S_t, A_t) + \alpha_t \Bigl[R_{t+1} + \gamma Q^B\bigl(S_{t+1}, \arg\max_a Q^A(S_{t+1}, a)\bigr) - Q^A(S_t, A_t)\Bigr]
   $$
   或对称交换 $`A, B`$。在 $`Q^B`$ 无偏且与 $`Q^A`$ 条件独立时，记 $`a^* = \arg\max_a Q^A(s', a)`$，有
   $$
   \mathbb{E}\bigl[Q^B(s', a^*) \mid Q^A\bigr] = q(s', a^*) \le \max_{a \in \mathcal{A}} q(s', a)
   $$
   从而彻底消除系统性正向过估计；在有限 MDP、RM 步长与全覆盖前提下，van Hasselt（NeurIPS 2010）证明 $`Q^A_t, Q^B_t`$ 均以概率 1 收敛到 $`q^*`$ [[15]](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)。

![单表取最大制造正向过估计，双表解耦把误选压回底线](assets/18-monte-carlo-and-temporal-difference/fig-04.svg)

图 fig-04 复现了双状态十动作噪声基准（500 种子 × 300 回合）。状态 $`B`$ 上 10 个 $`\mathcal{N}(-0.1, 1)`$ 样本的最大值期望实测达 +1.4430（Jensen 正偏 +1.5430），令标准 Q-learning 在第 22 回合冲上 96.0% 误选峰值、300 回合均值达 36.5%；Double Q-learning 在第 100 回合已跌至 9.8%，第 200 回合跌至 6.0%，300 回合均值仅 11.4%，快速回归 $`\epsilon/2 = 5.0\%`$ 的最优探索底线。图 fig-05 汇总了本章六类算法的结构差异。

![六类无模型与规划算法在自举、策略耦合与方差上分道](assets/18-monte-carlo-and-temporal-difference/fig-05.svg)

---

## 第 4 章 · Python 数值实证与边界条件拆解

本章五组实验均由零第三方依赖的 Python 标准库脚本固定种子复算。Sarsa、Expected Sarsa 与 Q-learning 的查表内核仅在后继估值一行分化：

```python
def td_control_update(algo, q, r, c, a, nr, nc, rew, done, eps, alpha, gamma, rng):
    """Single-step tabular update unifying Sarsa, Expected Sarsa, and Q-learning."""
    if done:
        q[r][c][a] += alpha * (rew - q[r][c][a])
        return None
    if algo == "Sarsa":
        na = epsilon_greedy(q[nr][nc], eps, rng)
        target = rew + gamma * q[nr][nc][na]
        q[r][c][a] += alpha * (target - q[r][c][a])
        return na
    target = rew + gamma * (
        expected_q_eps_greedy(q[nr][nc], eps) if algo == "Expected Sarsa" else max(q[nr][nc])
    )
    q[r][c][a] += alpha * (target - q[r][c][a])
    return epsilon_greedy(q[nr][nc], eps, rng)
```

### 4.1 实证一：五状态随机行走的 MC vs TD(0)（50 种子 × 100 回合）

状态 $`A\text{–}E`$ 居中起走，左右各 0.5 概率移动，抵右端得 +1，$`\gamma = 1.0`$，精确真值 $`[1/6, 2/6, 3/6, 4/6, 5/6]`$，初值全 0.5（初始 RMSE 0.2357） [[4]](https://doi.org/10.1007/BF00115009) [[3]](http://incompleteideas.net/book/the-book-2nd.html)：

| 算法与步长 | ep 0 | ep 10 | ep 20 | ep 30 | ep 50 | ep 75 | ep 100 | ep 100 估计均值 $`[A, B, C, D, E]`$ |
|---|---|---|---|---|---|---|---|---|
| TD(0) $`\alpha=0.05`$ | 0.2357 | 0.1746 | 0.1281 | 0.0934 | 0.0527 | 0.0357 | 0.0328 | [0.1676, 0.3414, 0.5054, 0.6667, 0.8333] |
| TD(0) $`\alpha=0.10`$ | 0.2357 | 0.1282 | 0.0714 | 0.0495 | 0.0491 | 0.0509 | 0.0495 | [0.1393, 0.3211, 0.5049, 0.6857, 0.8577] |
| TD(0) $`\alpha=0.15`$ | 0.2357 | 0.0942 | 0.0574 | 0.0624 | 0.0674 | 0.0654 | 0.0623 | [0.1258, 0.3106, 0.5053, 0.6974, 0.8693] |
| MC $`\alpha=0.02`$ | 0.2357 | 0.1978 | 0.1695 | 0.1419 | 0.1111 | 0.0908 | 0.0807 | [0.2124, 0.3366, 0.5039, 0.6674, 0.7927] |
| MC $`\alpha=0.04`$ | 0.2357 | 0.1805 | 0.1491 | 0.1199 | 0.1100 | 0.1098 | 0.1101 | [0.1717, 0.3404, 0.5090, 0.6682, 0.8317] |

MC 跨种子均值极贴近真值（印证无偏），但单次轨迹方差令平均 RMSE 卡在 0.1101；TD(0) 借助单步自举压低至 0.0495 与 0.0328。同时可见 TD(0) 在 $`\alpha=0.15`$ 下第 20 回合降到 0.0574 后反弹停在 0.0623，直接印证固定步长的 $`O(\sqrt{\alpha})`$ 稳态噪声球。

### 4.2 实证二：4×12 悬崖行走上的三算法对照（30 种子 × 500 回合）

参数 $`\epsilon = 0.1, \alpha = 0.5, \gamma = 1.0`$，踩入悬崖 (3,1)..(3,10) 罚 -100 并弹回 (3,0) [[3]](http://incompleteideas.net/book/the-book-2nd.html)：

| 算法 | 稳态在线回报（ep 100–499） | 百回合坠崖次数 | 贪心达标种子 | 贪心步长 | 贪心回报 | 种子 0 路线特征 |
|---|---|---|---|---|---|---|
| Expected Sarsa | -20.98 | 3.73 | 30 / 30 | 15.00 | -15.00 | 沿第 1 行稳妥绕行 |
| Sarsa | -28.44 | 5.42 | 25 / 30 | 17.00 | -17.00 | 沿顶边第 0 行绕行 |
| Q-learning | -49.97 | 33.26 | 30 / 30 | 13.00 | -13.00 | 紧贴第 2 行悬崖边 |

部署关闭探索时，Q-learning 以 13 步最短路胜出；需要持续在线探索时，Q-learning 因频繁坠崖落后 Expected Sarsa 近 29 分。此外，固定大步长 $`\alpha=0.5`$ 放大了 Sarsa 下步动作抽签方差，致 5/30 种子末轮贪心快照出现局部两格振荡；Expected Sarsa 通过策略期望备份彻底消除该方差，做到 30/30 达标且稳态回报最高 [[14]](https://doi.org/10.1109/ADPRL.2009.4927542)。

### 4.3 实证三：双状态十动作噪声环境的最大化偏差（500 种子 × 300 回合）

在 Sutton & Barto 例 6.7（$`\epsilon=0.1, \alpha=0.1, \gamma=1.0`$）中，状态 $`B`$ 的 10 个 $`\mathcal{N}(-0.1, 1)`$ 动作经 50,000 次抽样测得 Jensen 缺口 $`1.4430 - (-0.1000) = +1.5430`$：

| 算法（状态 $`A`$ 选左 %） | ep 1 | ep 5 | ep 10 | ep 20 | 峰值（回合） | ep 60 | ep 100 | ep 200 | ep 300 | 300 回合均值 |
|---|---|---|---|---|---|---|---|---|---|---|
| 标准 Q-learning | 46.8% | 69.4% | 87.8% | 95.8% | 96.0%（ep 22） | 75.4% | 44.8% | 12.6% | 11.2% | 36.5% |
| Double Q-learning | 46.8% | 50.6% | 45.8% | 27.6% | 51.6%（ep 2） | 11.6% | 9.8% | 6.0% | 6.8% | 11.4% |

标准 Q-learning 被正向噪声困住上百回合，第 100 回合仍有 44.8% 运行误选次优左分支；Double Q-learning 将 300 回合平均误选率压低三分之二以上，迅速贴近 5.0% 理论探索底线。

### 4.4 实证四：19 状态随机行走上的 $`n`$-step TD U 形谱（100 种子 × 10 回合）

状态 1–19 从中心 10 出发，左右端奖励 -1 / +1，真值 $`v^*(s)=(s-10)/10`$，初值全 0，在相同轨迹上扫描 $`\alpha \in [0.05, 0.80]`$ 统计前 10 回合平均 RMSE [[3]](http://incompleteideas.net/book/the-book-2nd.html)：

| 截断步数 $`n`$ | 最优步长 $`\alpha^*`$ | 最小平均 RMSE | $`\alpha=0.20`$ 时 RMSE | $`\alpha=0.40`$ 时 RMSE |
|---|---|---|---|---|
| 1（TD(0)） | 0.80 | 0.3450 | 0.4711 | 0.4121 |
| 2 | 0.60 | 0.2751 | 0.4058 | 0.3097 |
| 4（U 形谷底） | 0.40 | 0.2624 | 0.3214 | 0.2624 |
| 8 | 0.20 | 0.2762 | 0.2762 | 0.3143 |
| 16 | 0.15 | 0.3091 | 0.3210 | 0.4119 |
| $`\infty`$（MC） | 0.05 | 0.5125 | 0.6518 | 0.7294 |

随 $`n`$ 增大，目标方差迫使最优步长从 0.80 收缩到 0.05；而 $`n=1`$ 在前 10 回合传播末端奖励太慢。$`n=4`$ 以 0.2624 成为偏差-方差折中的最低点。

### 4.5 实证五：MC 探索死锁与 $`\epsilon`$-最优性探索税（200 种子 × 2000 回合）

在冷启动动作 0 得 +1.0、动作 1（真均值 1.4）霉运得 -1.0 的起点上运行 2000 回合增量 MC 控制：

| 探索率 $`\epsilon`$ | 识别最优占比 | 2000 回合在线均值 | 理论 $`\epsilon`$-最优 $`1.4 - 0.2\epsilon`$ | 动作 1 平均访问 | $`\lvert\hat{Q}_1 - 1.4\rvert`$ 均值 |
|---|---|---|---|---|---|
| 0.00（纯贪心） | 0.0% | 1.0000 | 1.4000（不可达） | 1.0 | 2.4000 |
| 0.05 | 90.0% | 1.2772 | 1.3900 | 1380.0 | 0.0867 |
| 0.10 | 96.5% | 1.3211 | 1.3800 | 1593.6 | 0.0554 |
| 0.20 | 100.0% | 1.3336 | 1.3600 | 1665.4 | 0.0368 |
| 0.50 | 100.0% | 1.2924 | 1.3000 | 1464.2 | 0.0399 |

$`\epsilon=0`$ 完全锁死；$`\epsilon=0.20`$ 实现 100% 纠偏并取得最高在线均值 1.3336；$`\epsilon=0.50`$ 则因过度探索把在线收益拖回 1.2924。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】TD-Gammon：自博弈时序差分打破专家棋谱垄断

1995 年，Gerald Tesauro 在《Communications of the ACM》系统总结了双陆棋程序 TD-Gammon [[17]](https://doi.org/10.1145/203330.203343)。双陆棋状态空间约 $`10^{20}`$ 量级，胜负信号只在几十步终盘才揭晓。

TD-Gammon 不导入人类大师棋谱或手工评估规则，仅从随机权重出发自博弈，每步用 TD($`\lambda`$)（混合多步 TD 目标的资格迹算法 [[4]](https://doi.org/10.1007/BF00115009) [[7]](https://doi.org/10.1007/BF00992701)）以相邻局面胜率差 $`\delta_t = V(s_{t+1}) - V(s_t)`$ 实时更新，经数十万至上百万局自博弈后达到人类世界冠军水平，甚至改写了部分开局定式 [[17]](https://doi.org/10.1145/203330.203343)。其成功印证了两点：骰子随机性提供了天然状态覆盖，TD 自举将稀疏终盘胜负拆成每步低方差局部信号。

### 5.2 【公开案例】从查表 Double Q-learning 到 Atari Double DQN

当动作值从有限表格换为深度神经网络（DQN）时，泛化误差会叠加在环境采样噪声之上，放大第 3.6 节的 Jensen 过估计。Hado van Hasselt、Arthur Guez 与 David Silver（AAAI 2016）在 Atari 2600 的 49 个游戏基准上证实，标准 DQN 估算的 $`Q`$ 值在大量游戏中严重高于真实折现回报，且非均匀高估直接扭曲动作排序 [[16]](https://arxiv.org/abs/1509.06461)。Double DQN 零新增参数地把定理 4 嵌入现有在线网络 $`\boldsymbol{\theta}_t`$ 与目标网络 $`\boldsymbol{\theta}_t^-`$：由在线网络挑动作、目标网络给估值：

$$
Y^{\text{DoubleDQN}}_t = R_{t+1} + \gamma\, Q\Bigl(S_{t+1},\, \arg\max_{a} Q(S_{t+1}, a; \boldsymbol{\theta}_t);\, \boldsymbol{\theta}_t^-\Bigr)
$$

仅改一行目标公式，Double DQN 就在论文报告的 Atari 基准上大幅压低价值过估计并显著提高得分 [[16]](https://arxiv.org/abs/1509.06461)，成为连接本章查表理论与 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 深度 RL 的经典桥梁。

### 5.3 【示意】在线流量自适应路由中的无模型算法选型

以下为按机制构造的示意算例。某边缘网关按离散「丢包档位 × 队列水位」（60 个状态）每 100 毫秒在 4 条上游链路间做路由选择，链路抖动不可解析建模，需选定查表无模型算法：

1. **排除 MC**：网关转发永不终止，无自然回合终点，必须用单步在线 TD 家族；
2. **线上学习优先 Expected Sarsa**：低延迟主链路贴近带宽上限，一旦队列溢出就会触发雪崩超时（对应悬崖行走中的 -100 重罚）。保留 5% 在线探索时若用 Q-learning，策略会紧贴饱和边界并反复制造 P99 尖刺；Expected Sarsa 将探索风险计入值表、留出安全余量并消除下步动作方差；
3. **复用离线日志选 Double Q-learning**：历史抓包日志由旧规则产生（异策略），需用 Q-learning 家族；因网络延迟呈重尾噪声（见 [MATH-05](./05-probability-bayes-and-heavy-tails.md)），单表取最大值会把偶发极低延迟误判为常态最优，须用双表解耦。

图 fig-06 将这一选型逻辑归纳为完整决策树。

![按模型可得性、在线风险与噪声选型无模型查表算法](assets/18-monte-carlo-and-temporal-difference/fig-06.svg)

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 高频数学直觉误区 Q&A

**Q1：MC 严格无偏而 TD(0) 初始有偏，为何有限样本下 TD(0) 往往更准？**

均方误差由偏差平方与方差共同决定。Sutton（1988）通过批量版本揭示了更深层的统计差别 [[4]](https://doi.org/10.1007/BF00115009) [[3]](http://incompleteideas.net/book/the-book-2nd.html)：反复遍历同一批有限轨迹直至收敛，批量 MC 求得的是最小化训练集回报平方误差的解，把各状态孤立拟合；批量 TD(0) 求得的则是最大似然马尔可夫模型（Certainty-Equivalence）的精确贝尔曼解，等价于先统计经验转移矩阵 $`\hat{\mathbf{P}}_\pi`$ 与奖励 $`\hat{\mathbf{r}}_\pi`$ 再解 $`\mathbf{v} = \hat{\mathbf{r}}_\pi + \gamma \hat{\mathbf{P}}_\pi \mathbf{v}`$。

只要环境近似满足马尔可夫性，TD(0) 充分榨取了转移结构信息，在未见轨迹上泛化更好；若状态缺失关键历史导致严重非马尔可夫，MC 反而更稳健。

**Q2：Q-learning 属于异策略学习，为何无需像 [MATH-05](./05-probability-bayes-and-heavy-tails.md) 那样乘重要性采样比率 $`\pi_T / \pi_b`$？**

单步最优贝尔曼方程 $`q^*(s,a) = \mathbb{E}_{R,S' \sim p(\cdot|s,a)}[R + \gamma \max_{a'} q^*(S', a')]`$ 的条件期望只对环境转移核求平均。只要把更新锚定在特定 $`(s,a)`$ 上，任意行为策略采集到的单步转移 $`(s,a,r,s')`$ 其后继分布都严格服从真实 $`p(r,s'|s,a)`$，且下步动作由 $`\max_{a'}`$ 确定性取优、与 $`\pi_b`$ 无关。

一旦扩成多步异策略（$`n \ge 2`$ 的 Off-policy $`n`$-step TD），中间步动作受 $`\pi_b`$ 支配，就必须引入连乘重要性采样比率（或 Tree Backup），这也是 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 中 Off-policy Actor-Critic 面临方差爆炸的根源。

**Q3：定理 1–3 要求 RM 衰减步长 $`\sum \alpha_t = \infty, \sum \alpha_t^2 < \infty`$，为何工程代码几乎都写固定小步长？**

RM 衰减步长假设环境完全稳态。在 $`\alpha_t = 1/t`$ 下，后期新样本权重趋零，一旦线上负载或用户偏好发生漂移，智能体会丧失追踪能力。固定小步长 $`\alpha`$ 等价于指数加权移动平均，虽然在稳态下会保留半径 $`O(\sqrt{\alpha})`$ 的噪声球（如第 4.1 节 $`\alpha=0.15`$ 滞留 0.0623），却保留了追踪非稳态环境的响应速度。实践中常采用前期大步长冷启动、后期分阶段降步长的折中策略。

**Q4：Double Q-learning 满足 $`\mathbb{E}[Q^B(s', \arg\max Q^A)] \le \max_a q(s',a)`$，把正向过估换成轻微低估真的更好吗？**

两类偏差对控制策略的危害并不对称 [[15]](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)。正向过估计会形成正反馈陷阱：噪声越大的次优动作越容易摇出极端高分，诱使策略持续把采样预算耗死在烂分支（如第 4.3 节 96.0% 误选）。轻微负向低估不会制造幻觉高分，且随样本积累两表方差趋零，$`Q^A`$ 选准真最优动作的概率趋近 1，低估自然消失并共同以概率 1 收敛到 $`q^*`$。

**Q5：出现什么工程信号时必须放弃查表，转向函数逼近？**

本章全部收敛定理都依赖「每个 $`(s,a)`$ 能被充分重复访问」。一旦状态包含连续物理量、图像或高维特征，表规模 $`|\mathcal{S}||\mathcal{A}|`$ 指数膨胀，多数线上请求命中未见过的冷状态，无法在相似状态间共享泛化信息。此时必须改用参数化逼近 $`\hat{q}(s,a;\mathbf{w})`$ 或策略梯度——而这也将打破 $`\ell_\infty`$ 压缩保障，进入 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 的致命三要素与稳定化设计。

### 6.2 无模型查表强化学习工程师自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 模型可得性 | 转移与奖励分布是否确实无法解析建模 | 明明已知闭式转移却硬上采样浪费算力 |
| 2 | 评估目标 | 无模型控制是否直接估计动作值 $`Q(s,a)`$ | 只学 $`V(s)`$ 却缺少 $`p(s'\mid s,a)`$ 做改进 |
| 3 | 探索覆盖 | 行为策略是否满足 $`\epsilon > 0`$ 或 GLIE | 设 $`\epsilon=0`$ 后单次坏样本锁死次优 |
| 4 | 任务形态 | 持续任务是否误用必须等回合结束的 MC | 回合极长致更新延迟、回报方差失控 |
| 5 | 在线安全 | 探索犯错代价高时是否误用贴边 Q-learning | 贪心离线分高，在线反复触发大额惩罚 |
| 6 | 步长与方差 | 高固定步长下 Sarsa 是否震荡、能否改 Expected Sarsa | 不同随机种子末轮贪心策略频繁翻转 |
| 7 | 过估计核查 | 多动作高噪声环境是否比对预测 $`Q`$ 与实测回报 | 预测 $`Q`$ 持续远高于实测折现回报 |
| 8 | 查表边界 | 状态-动作覆盖率与访问次数是否支撑大数定律 | 线上大量冷态落回初值，须转 MATH-19 |

---

## 延伸阅读

- **随机逼近底座**：[MATH-10｜优化与随机逼近｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md) 完整推导本章依赖的 RM 条件与 Dvoretzky 定理。
- **有模型贝尔曼算子**：[MATH-17｜决策与强化学习对齐｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md) 与 [MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) 给出贝尔曼算子 $`\ell_\infty`$ 压缩性的精确证明。
- **跨出查表边界**：[MATH-19｜决策与强化学习对齐｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md) 剖析函数逼近加自举与异策略为何诱发 Baird 发散，以及 DQN 与 Actor-Critic 如何重建稳定收敛。
- **单步探索极限**：[MATH-16｜决策与强化学习对齐｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md) 在无状态场景严格量化固定 $`\epsilon`$-greedy 探索税与对数后悔下界。

---

## 参考文献

[1] Shiyu Zhao. Mathematical Foundations of Reinforcement Learning (2025) [https://doi.org/10.1007/978-981-97-3944-8](https://doi.org/10.1007/978-981-97-3944-8)

[2] Shiyu Zhao. Book-Mathematical-Foundation-of-Reinforcement-Learning Official Repository (2025) [https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)

[3] Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An Introduction, 2nd Edition (2018) [http://incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)

[4] Richard S. Sutton. Learning to Predict by the Methods of Temporal Differences (1988) [https://doi.org/10.1007/BF00115009](https://doi.org/10.1007/BF00115009)

[5] Christopher J. C. H. Watkins. Learning from Delayed Rewards (1989) [https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf](https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf)

[6] Christopher J. C. H. Watkins and Peter Dayan. Q-learning (1992) [https://doi.org/10.1007/BF00992698](https://doi.org/10.1007/BF00992698)

[7] Peter Dayan. The Convergence of TD(λ) for General λ (1992) [https://doi.org/10.1007/BF00992701](https://doi.org/10.1007/BF00992701)

[8] Herbert Robbins and Sutton Monro. A Stochastic Approximation Method (1951) [https://doi.org/10.1214/aoms/1177729586](https://doi.org/10.1214/aoms/1177729586)

[9] Tommi Jaakkola, Michael I. Jordan, and Satinder P. Singh. On the Convergence of Stochastic Iterative Dynamic Programming Algorithms (1994) [https://doi.org/10.1162/neco.1994.6.6.1185](https://doi.org/10.1162/neco.1994.6.6.1185)

[10] John N. Tsitsiklis. Asynchronous Stochastic Approximation and Q-Learning (1994) [https://doi.org/10.1007/BF00993306](https://doi.org/10.1007/BF00993306)

[11] G. A. Rummery and M. Niranjan. On-Line Q-Learning Using Connectionist Systems, Technical Report CUED/F-INFENG/TR 166 (1994) [https://mi.eng.cam.ac.uk/reports/svr-ftp/auto-pdf/rummery_tr166.pdf](https://mi.eng.cam.ac.uk/reports/svr-ftp/auto-pdf/rummery_tr166.pdf)

[12] Satinder Singh, Tommi Jaakkola, Michael L. Littman, and Csaba Szepesvári. Convergence Results for Single-Step On-Policy Reinforcement-Learning Algorithms (2000) [https://doi.org/10.1023/A:1007678930559](https://doi.org/10.1023/A:1007678930559)

[13] John N. Tsitsiklis. On the Convergence of Optimistic Policy Iteration (2002) [https://jmlr.org/papers/v3/tsitsiklis02a.html](https://jmlr.org/papers/v3/tsitsiklis02a.html)

[14] Harm van Seijen, Hado van Hasselt, Shimon Whiteson, and Marco Wiering. A Theoretical and Empirical Analysis of Expected Sarsa (2009) [https://doi.org/10.1109/ADPRL.2009.4927542](https://doi.org/10.1109/ADPRL.2009.4927542)

[15] Hado van Hasselt. Double Q-learning (2010) [https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)

[16] Hado van Hasselt, Arthur Guez, and David Silver. Deep Reinforcement Learning with Double Q-learning (2016) [https://arxiv.org/abs/1509.06461](https://arxiv.org/abs/1509.06461)

[17] Gerald Tesauro. Temporal Difference Learning and TD-Gammon (1995) [https://doi.org/10.1145/203330.203343](https://doi.org/10.1145/203330.203343)

---

上一篇：[MATH-17｜决策与强化学习对齐｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md) · [目录](./README.md) · 下一篇：[MATH-19｜决策与强化学习对齐｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md)
