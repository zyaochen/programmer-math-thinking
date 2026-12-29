# MATH-17｜决策与强化学习对齐｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代

> **一句话**：一旦当前动作会改变未来状态，单步贪心就会陷入短视陷阱；马尔可夫决策过程用转移矩阵与折现回报把长期后果折算到当下，贝尔曼方程将其化为可逆线性系统，贝尔曼最优算子则借压缩映射锁定全局唯一的最优价值与确定性策略。
>
> 🎯 **这篇解决什么问题**：
> - 为什么多臂老虎机（MATH-16）里最优的「选当下期望最高动作」策略，放到带状态转移的网格导航或资源调度里反而会持续受罚；
> - 为什么左右两边同时出现未知量的贝尔曼方程不会陷入循环定义，且矩阵 $`\mathbf{I} - \gamma \mathbf{P}_\pi`$ 在任意平稳策略下都保证严格可逆；
> - 为什么在 5×5 网格中值迭代（VI）要跑 153 轮、19,125 次备份才达 $`10^{-6}`$ 精度，而截断策略迭代（TPI）仅需 16–31 轮、策略迭代（PI）在第 15 轮就能精确归零；
> - 为什么奖励整体施加正仿射变换 $`r' = 2r + 5`$ 后 25 格最优动作完全不变，而把折现因子 $`\gamma`$ 从 0.90 调至 0.99 却会让安全绕行策略翻转为硬闯禁区。
>
> 阅读路径与实证说明：第 1 章以 5×5 网格世界揭示状态耦合与延迟回报；第 2 章建立 MDP 五元组、值函数与贝尔曼方程矩阵视角，用谱半径证明可逆性；第 3 章衔接压缩映射定理推导贝尔曼最优方程、三大动态规划算法谱系及奖励/折现性质；第 4 章用零依赖 Python 标准库给出五组实证；第 5–6 章剖析公开案例、构造扩缩容示意，并以直觉 Q&A 与自检表收口。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（从无状态到序贯决策）**：多臂老虎机假设动作不改变环境状态，只需估计单步期望；MDP 引入转移核 $`p(s' \mid s, a)`$ 与折现回报 $`G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}`$，把跨时间步的延迟收益与风险统一为长期期望最大化 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[4]](https://doi.org/10.1512/iumj.1957.6.56038)。
- **结论 2（矩阵可逆与非负逆展开）**：固定策略 $`\pi`$ 下的贝尔曼方程即线性系统 $`(\mathbf{I} - \gamma \mathbf{P}_\pi)\mathbf{v}_\pi = \mathbf{r}_\pi`$。
  - 因 $`\mathbf{P}_\pi`$ 为行随机矩阵，$`\rho(\gamma \mathbf{P}_\pi) \le \|\gamma \mathbf{P}_\pi\|_\infty = \gamma < 1`$，故 $`\mathbf{I} - \gamma \mathbf{P}_\pi`$ 必可逆且逆矩阵逐元素非负：$`(\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} = \sum_{k=0}^\infty \gamma^k \mathbf{P}_\pi^k \ge \mathbf{0}`$ [[8]](https://doi.org/10.1002/9780470316887) [[14]](https://doi.org/10.1017/CBO9781139020411)。
- **结论 3（BOE 唯一解与确定性最优策略）**：贝尔曼最优算子 $`\mathcal{T}^*`$ 虽含非线性 $`\max`$，在 $`\ell_\infty`$ 下仍是严格 $`\gamma`$-压缩映射。
  - 由 Banach 不动点定理，存在唯一最优状态值 $`\mathbf{v}^*`$ 与至少一个确定性贪心最优策略 $`\pi^*`$，对一切策略逐元素占优 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[6]](https://doi.org/10.1214/aoms/1177700285) [[13]](https://doi.org/10.4064/fm-3-1-133-181)。
- **结论 4（广义策略迭代统一三大算法）**：值迭代（VI）、截断策略迭代（TPI）与策略迭代（PI）是同一双环框架在不同评估步数 $`j \in \{1, \dots, \infty\}`$ 下的特例 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[7]](https://doi.org/10.1287/mnsc.24.11.1127) [[10]](http://incompleteideas.net/book/the-book-2nd.html)。
  - PI 靠单调改进在固定 $`\gamma`$ 下具强多项式轮数上界 [[5]](https://archive.org/details/dynamicprogrammi0000howa) [[12]](https://doi.org/10.1287/moor.1110.0516)；TPI 用廉价定策略扫描替代 $`O(|\mathcal{S}|^3)`$ 求逆，在 5×5 网格上削减 63.5%–70.7% 总备份量。
- **结论 5（奖励仿射不变，折现率触发相变）**：对所有奖励施加正仿射变换 $`r' = ar + b`$（$`a > 0`$），最优状态值平移为 $`a\mathbf{v}^* + \frac{b}{1-\gamma}\mathbf{1}`$，最优策略不变 [[1]](https://doi.org/10.1007/978-981-97-3944-8)。
  - 改变 $`\gamma`$ 会重排短期罚分与远期复利权重，在 5×5 网格越过临界值 $`\gamma_c \approx 0.971602`$ 时从绕行翻转为穿禁区。

本篇居于全书「决策与强化学习对齐（Decision & Alignment）」枢纽：承接 [MATH-16](./16-bandits-online-learning-and-regret.md) 的无状态在线学习，汇入 [MATH-03](./03-linear-algebra-operators-and-svd.md) 的矩阵谱理论与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的压缩映射定理，系统吸收赵世钰《Mathematical Foundations of Reinforcement Learning》第 1–4 章主线 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[2]](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)，并为下一章 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 摘掉转移矩阵进入无模型采样奠定确定性基准。

![从单步老虎机到动态规划，贝尔曼算子串起序贯决策四级跳](assets/17-mdp-bellman-equations-and-dp/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 单步最优为何在序贯问题失效 | 5×5 网格、轨迹、折现回报 $`G_t`$ | 延迟收益建模、有效视野 $`1/(1-\gamma)`$ |
| 第 2 章 | 如何用矩阵刻画并求解策略价值 | MDP 五元组、$`v_\pi/q_\pi`$、Neumann 级数 | 闭式求逆 $`O(\lvert\mathcal{S}\rvert^3)`$ vs 迭代评估 |
| 第 3 章 | 最优方程为何唯一、三大 DP 如何统一 | BOE、Banach 压缩、策略改进、仿射变换 | VI / TPI / PI 选型、奖励与 $`\gamma`$ 调参 |
| 第 4 章 | 五组核心机制的精确数值边界是什么 | 高斯消元、备份统计、二分临界求解 | 实证 63.5%–70.7% 降本与 $`\gamma_c = 0.971602`$ |
| 第 5 章 | 真实系统与前沿 AI 如何落地动态规划 | 影子竞价、MCTS+价值网、离散资源 MDP | 航空收益管理、AlphaZero、扩缩容示意 |
| 第 6 章 | 高频直觉误区如何澄清、建模查什么 | 确定性最优、吸收态差异、维度灾难 | 五问 Q&A 与八项 MDP/DP 自检表 |

---

## 第 1 章 · 动机与直觉：为什么单步最优策略会在序贯决策里连环撞墙

在 [MATH-16](./16-bandits-online-learning-and-regret.md) 的多臂老虎机里，每轮交互彼此独立：即便带上下文特征，当前动作也不会改变下一轮看到的状态。但真实的控制、博弈与多步推理几乎都存在状态耦合——当前选择决定了明天身处何地，而真正决定胜负的回报延迟在十几步乃至数百步之后。

### 1.1 动机算例一：贯穿全篇的 5×5 Grid World

我们采用赵世钰《Mathematical Foundations of Reinforcement Learning》第 1–4 章的 5×5 网格世界作为全篇统一算例 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[2]](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)：

- **状态空间 $`\mathcal{S}`$**：5×5 共 25 格，坐标 $`(r, c)`$（$`r, c \in \{0..4\}`$），行主序编号 $`s = 5r + c`$。
- **动作空间 $`\mathcal{A}`$**：每格允许 5 个确定性动作——停留 $`\circ`$、上 $`\uparrow`$、右 $`\rightarrow`$、下 $`\downarrow`$、左 $`\leftarrow`$；越界移动会被挡回原地并受罚。
- **目标格与禁区格**：目标格为 $`(3, 2)`$（标 ★）；6 个禁区格为 $`\{(1,1), (1,2), (2,2), (3,1), (3,3), (4,1)\}`$，从上、左、右三面围住目标，仅在下方 $`(4, 2)`$ 留出安全入口。禁区格可以强行穿过，但每次进入都要付出重罚。
- **奖励机制**：进入或停留在目标格奖 $`r_{\text{target}} = +1`$；进入或停留在禁区格罚 $`r_{\text{forb}} = -10`$；撞边界罚 $`r_{\text{bound}} = -1`$；普通格移动为 $`r_{\text{step}} = 0`$。

站在普通格 $`(3, 0)`$ 看，向右直闯禁区 $`(3, 1)`$ 只需 2 步就能抵达目标并开始持续拿 +1，但要挨一次 -10 罚分；向上沿外走廊绕行无伤抵达目标，却足足要走 14 步。单看眼前的即时奖励（向上是 0、停留也是 0），根本无法做出决策。

### 1.2 动机算例二：轨迹、折现回报与有效视野

智能体按策略 $`\pi`$ 持续交互形成轨迹 $`S_t \xrightarrow{A_t} (R_{t+1}, S_{t+1}) \xrightarrow{A_{t+1}} \cdots`$。在无硬终止步数的持续任务里，若直接对未来奖励求和 $`\sum_{k=0}^\infty R_{t+k+1}`$，停在目标格每秒拿 +1 会使总和发散至 $`+\infty`$，无法比较快到达与慢到达。引入折现因子 $`\gamma \in [0, 1)`$，定义折现回报为：

$$
G_t \triangleq R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots = \sum_{k=0}^\infty \gamma^k R_{t+k+1}
$$

当单步奖励有界（$`|R_t| \le R_{\max}`$），几何级数保证 $`|G_t| \le R_{\max}/(1-\gamma)`$ 绝对收敛。在 5×5 网格中，抵达目标格后一直停留的折现回报精确等于 $`1/(1-\gamma)`$：$`\gamma = 0.5`$ 时为 2.00，$`\gamma = 0.9`$ 时为 10.00，$`\gamma = 0.99`$ 时为 100.00。同时，$`\gamma^k \approx e^{-k(1-\gamma)}`$ 决定了有效规划视野约为 $`1/(1-\gamma)`$ 步。

### 1.3 动机算例三：暴力穷举为何在 5×5 网格就彻底破产

每个状态独立选 1 个动作，5×5 网格的确定性策略总数高达 $`|\mathcal{A}|^{|\mathcal{S}|} = 5^{25} \approx 2.98 \times 10^{17}`$，每秒评估十亿个策略也要跑近十年；若扩至 10×10，策略数跃升至 $`5^{100} \approx 7.89 \times 10^{69}`$。Richard Bellman（1957）的最优性原理指明破局之道 [[3]](https://books.google.com/books?id=fyVtp3EMxasC) [[4]](https://doi.org/10.1512/iumj.1957.6.56038)：将折现回报拆成当下奖励与折现后续回报的递归关系，

$$
G_t = R_{t+1} + \gamma G_{t+1}
$$

这一行恒等式把指数级组合搜索坍缩为 25 维向量空间上的线性方程与压缩算子迭代。

---

## 第 2 章 · 形式化定义与矩阵-向量视角：MDP、值函数与 Bellman 方程

### 2.1 马尔可夫决策过程五元组与无记忆性

有限离散时间折现 MDP 由五元组 $`\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)`$ 刻画 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[8]](https://doi.org/10.1002/9780470316887)：

- **有限状态与动作集**：$`\mathcal{S}`$（记 $`n = |\mathcal{S}|`$）与 $`\mathcal{A}`$；
- **状态转移核 $`\mathcal{P}`$**：$`p(s' \mid s, a) = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)`$，满足 $`\sum_{s'} p(s' \mid s, a) = 1`$；
- **奖励机制 $`\mathcal{R}`$**：期望即时奖励 $`r(s, a) = \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a]`$；
- **折现因子**：$`\gamma \in [0, 1)`$。

动力学满足马尔可夫无记忆性：给定 $`(S_t, A_t)`$，下一状态与奖励 $`(S_{t+1}, R_{t+1})`$ 与更早历史条件独立。工程上遇到「历史依赖」时，只需把速度、队列长度或近期窗口并入状态定义，无记忆性便立刻恢复（与 [MATH-01](./01-discrete-logic-and-invariants.md) 用状态机封装历史同源）。平稳策略 $`\pi(a \mid s) = \mathbb{P}(A_t = a \mid S_t = s)`$ 为每状态给出动作概率分布，退化为单点概率 1 时称为确定性策略 $`a = \pi(s)`$。

### 2.2 状态值与动作值：全概率展开下的双生定义

固定策略 $`\pi`$，对随机回报 $`G_t`$ 取条件期望，定义状态值函数与动作值函数 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[10]](http://incompleteideas.net/book/the-book-2nd.html)：

$$
v_\pi(s) \triangleq \mathbb{E}_\pi[G_t \mid S_t = s], \qquad q_\pi(s, a) \triangleq \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a]
$$

由全期望公式（[MATH-05](./05-probability-bayes-and-heavy-tails.md)），二者严格互译：

$$
v_\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, q_\pi(s, a), \qquad q_\pi(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a)\, v_\pi(s')
$$

$`v_\pi(s)`$ 用单个标量刻画状态本身的长期价值，便于做矩阵求解；$`q_\pi(s, a)`$ 把各候选动作的长期收益摊开打分，是策略改进与无模型控制（[MATH-18](./18-monte-carlo-and-temporal-difference.md)）的直接依据。

### 2.3 Bellman 方程的元素形式与矩阵-向量形式

将 $`G_t = R_{t+1} + \gamma G_{t+1}`$ 代入 $`v_\pi(s)`$，由期望线性性与马尔可夫性展开：

$$
\begin{aligned}
v_\pi(s) &= \mathbb{E}_\pi[R_{t+1} \mid S_t = s] + \gamma \mathbb{E}_\pi[G_{t+1} \mid S_t = s] \\
&= \sum_{a \in \mathcal{A}} \pi(a \mid s) \left[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a)\, v_\pi(s') \right], \qquad \forall s \in \mathcal{S}
\end{aligned}
$$

这就是贝尔曼方程的元素形式（$`n`$ 个未知数、$`n`$ 条线性方程）。按赵世钰原书第 2.5 节的矩阵-向量视角 [[1]](https://doi.org/10.1007/978-981-97-3944-8)，定义策略诱导出的期望奖励向量 $`\mathbf{r}_\pi \in \mathbb{R}^n`$ 与转移矩阵 $`\mathbf{P}_\pi \in \mathbb{R}^{n \times n}`$：

$$
[\mathbf{r}_\pi]_i = \sum_{a \in \mathcal{A}} \pi(a \mid s_i)\, r(s_i, a), \qquad [\mathbf{P}_\pi]_{ij} = \sum_{a \in \mathcal{A}} \pi(a \mid s_i)\, p(s_j \mid s_i, a)
$$

将状态值排成列向量 $`\mathbf{v}_\pi \in \mathbb{R}^n`$，上述 $`n`$ 条方程折叠为紧凑线性系统：

$$
\mathbf{v}_\pi = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}_\pi \iff (\mathbf{I} - \gamma \mathbf{P}_\pi)\, \mathbf{v}_\pi = \mathbf{r}_\pi
$$

给定策略后，动作被边缘化消去，求解无限步期望回报等价于解一个 $`n \times n`$ 线性方程组。

### 2.4 谱半径证明可逆性：闭式求逆 vs 迭代策略评估

该线性系统是否永远存在唯一解？结合 [MATH-03](./03-linear-algebra-operators-and-svd.md) 与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的谱理论可给出严格证明 [[8]](https://doi.org/10.1002/9780470316887) [[14]](https://doi.org/10.1017/CBO9781139020411)。

**引理 1（策略矩阵非奇异性与 Neumann 级数非负性）**
对任意有限 MDP、平稳策略 $`\pi`$ 与 $`\gamma \in [0, 1)`$，$`\mathbf{I} - \gamma \mathbf{P}_\pi`$ 必严格可逆，且其逆矩阵满足逐元素非负展开：

$$
(\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} = \sum_{k=0}^\infty \gamma^k \mathbf{P}_\pi^k \ge \mathbf{0}
$$

**证明**

首先，对任意行 $`i`$ 有 $`\sum_{j=1}^n |[\mathbf{P}_\pi]_{ij}| = \sum_a \pi(a \mid s_i) \sum_{s'} p(s' \mid s_i, a) = 1`$，故 $`\mathbf{P}_\pi`$ 为行随机矩阵，算子无穷范数 $`\|\gamma \mathbf{P}_\pi\|_\infty = \gamma < 1`$。

由诱导范数是谱半径上界 [[14]](https://doi.org/10.1017/CBO9781139020411)，有 $`\rho(\gamma \mathbf{P}_\pi) \le \|\gamma \mathbf{P}_\pi\|_\infty = \gamma < 1`$。因此 $`\gamma \mathbf{P}_\pi`$ 的每个特征值 $`\lambda_i`$ 满足 $`|\lambda_i| \le \gamma < 1`$，从而 $`\mathbf{I} - \gamma \mathbf{P}_\pi`$ 的特征值 $`1 - \lambda_i`$ 均非零，行列式非零、矩阵严格可逆。

其次，因 $`\|(\gamma \mathbf{P}_\pi)^k\|_\infty \le \gamma^k \to 0`$，部分和满足 $`(\mathbf{I} - \gamma \mathbf{P}_\pi)\sum_{k=0}^{K-1} \gamma^k \mathbf{P}_\pi^k = \mathbf{I} - \gamma^K \mathbf{P}_\pi^K \to \mathbf{I}`$，取极限即得 $`(\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} = \sum_{k=0}^\infty \gamma^k \mathbf{P}_\pi^k`$。

因为 $`\gamma \ge 0`$ 且 $`\mathbf{P}_\pi`$ 逐元素非负，所有幂次皆逐元素非负（对角线元素至少为 1）。证毕。

引理 1 直接给出两种策略评估路径：

1. **闭式矩阵求逆**：高斯消元直接解 $`\mathbf{v}_\pi = (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} \mathbf{r}_\pi`$，一次性复杂度 $`O(|\mathcal{S}|^3)`$、内存 $`O(|\mathcal{S}|^2)`$，适合 $`|\mathcal{S}| \le 10^3`$ 的中小型问题；
2. **迭代策略评估**：令贝尔曼期望算子 $`\mathcal{T}^\pi(\mathbf{v}) \triangleq \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}`$，从任意 $`\mathbf{v}_0`$ 反复迭代 $`\mathbf{v}_{k+1} = \mathcal{T}^\pi(\mathbf{v}_k)`$。
   - 因 $`\|\mathcal{T}^\pi(\mathbf{u}) - \mathcal{T}^\pi(\mathbf{w})\|_\infty \le \gamma \|\mathbf{u} - \mathbf{w}\|_\infty`$，误差按 $`\gamma^k`$ 几何衰减，跑 $`k`$ 轮开销为 $`O(k|\mathcal{S}|^2)`$（若每状态仅连常数 $`\bar{k}`$ 个后继，稀疏实现仅 $`O(k|\mathcal{S}|\bar{k})`$）。

在进入最优控制前，先通过 fig-02 预览 5×5 网格在 $`\gamma = 0.9`$ 下的全局最优状态值与策略箭头（算法推导见第 3 章）。

![折现率 0.9 下最优值沿安全走廊递减，零普通格踏入禁区](assets/17-mdp-bellman-equations-and-dp/fig-02.svg)

图 fig-02 呈现出规整的几何梯度：目标格 $`(3, 2)`$ 与入口 $`(4, 2)`$ 同为 10.00（从 $`(4, 2)`$ 上跨一步得 +1 加 $`0.9 \times 10 = 9`$），沿顺时针安全走廊每后退一格状态值精确乘 0.9，直至最远格 $`(4, 0)`$ 的 2.29。6 个红框禁区格本身也有正值，是因为 -10 惩罚发生在「踏入」瞬间；若已身处禁区，立即步出走向目标即可脱险。全部 18 个普通格无一踏入禁区。

---

## 第 3 章 · 核心定理推导：Bellman 最优方程、动态规划三算法与奖励/折现性质

### 3.1 Bellman 最优方程（BOE）与 Banach 压缩映射合龙

策略评估只算给定策略的价值，控制目标则是找到同时在所有状态上最大化价值的策略 $`\pi^*`$。把 Bellman 方程右侧替换为逐状态取极大值，即得 Bellman 最优方程（BOE）[[1]](https://doi.org/10.1007/978-981-97-3944-8) [[3]](https://books.google.com/books?id=fyVtp3EMxasC) [[8]](https://doi.org/10.1002/9780470316887)：

$$
v^*(s) = \max_{a \in \mathcal{A}} \left[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a)\, v^*(s') \right], \qquad \mathbf{v}^* = \max_\pi \bigl(\mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}^*\bigr) \triangleq \mathcal{T}^* \mathbf{v}^*
$$

右侧虽含非线性 $`\max`$ 无法线性求逆，但与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的 Banach 压缩映射定理完美合龙 [[13]](https://doi.org/10.4064/fm-3-1-133-181)。

**定理 1（BOE 唯一最优值与确定性贪心最优策略存在性）**
在有限折现 MDP（$`\gamma \in [0, 1)`$）中，完备度量空间 $`(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)`$ 上的算子 $`\mathcal{T}^*`$ 满足：
1. **严格 $`\gamma`$-压缩**：对任意 $`\mathbf{u}, \mathbf{w} \in \mathbb{R}^{|\mathcal{S}|}`$，成立 $`\|\mathcal{T}^* \mathbf{u} - \mathcal{T}^* \mathbf{w}\|_\infty \le \gamma \|\mathbf{u} - \mathbf{w}\|_\infty`$；
2. **唯一不动点与几何收敛**：BOE 有唯一解 $`\mathbf{v}^*`$，任意初值迭代 $`\mathbf{v}_{k+1} = \mathcal{T}^* \mathbf{v}_k`$ 满足 $`\|\mathbf{v}_k - \mathbf{v}^*\|_\infty \le \gamma^k \|\mathbf{v}_0 - \mathbf{v}^*\|_\infty \to 0`$；
3. **全局占优确定性策略**：贪心确定性策略 $`\pi^*(s) \in \arg\max_a [r(s,a) + \gamma \sum_{s'} p(s'|s,a)v^*(s')]`$ 满足 $`\mathbf{v}_{\pi^*} = \mathbf{v}^*`$，且对任意策略 $`\pi`$ 逐元素有 $`\mathbf{v}^* \ge \mathbf{v}_\pi`$ [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[6]](https://doi.org/10.1214/aoms/1177700285) [[8]](https://doi.org/10.1002/9780470316887)。

**证明**

对任意 $`\mathbf{u}, \mathbf{w}`$ 与状态 $`s`$，应用不等式 $`|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|`$：

$$
\bigl|(\mathcal{T}^*\mathbf{u})(s) - (\mathcal{T}^*\mathbf{w})(s)\bigr|
\le \max_{a \in \mathcal{A}} \left| \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a)\,\bigl(u(s') - w(s')\bigr) \right|
\le \gamma \|\mathbf{u} - \mathbf{w}\|_\infty
$$

对所有 $`s`$ 取最大得 $`\|\mathcal{T}^*\mathbf{u} - \mathcal{T}^*\mathbf{w}\|_\infty \le \gamma \|\mathbf{u} - \mathbf{w}\|_\infty`$。由 Banach 不动点定理立即得出唯一解 $`\mathbf{v}^*`$ 与几何收敛。

再证全局占优。按贪心定义，$`\mathbf{r}_{\pi^*} + \gamma \mathbf{P}_{\pi^*} \mathbf{v}^* = \mathcal{T}^* \mathbf{v}^* = \mathbf{v}^*`$，由引理 1 唯一性知 $`\mathbf{v}_{\pi^*} = \mathbf{v}^*`$。任取另一策略 $`\pi`$，其满足 $`\mathbf{v}_\pi = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}_\pi`$，而由极大值定义必有 $`\mathbf{v}^* \ge \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}^*`$。

两式相减得 $`(\mathbf{I} - \gamma \mathbf{P}_\pi)(\mathbf{v}^* - \mathbf{v}_\pi) \ge \mathbf{0}`$，左乘引理 1 的逐元素非负逆矩阵 $`(\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} \ge \mathbf{0}`$ 即得 $`\mathbf{v}^* - \mathbf{v}_\pi \ge \mathbf{0}`$。非负逆矩阵的保序性保证单个确定性策略能在所有状态上同时达到理论极值。证毕。

### 3.2 动态规划三算法与广义策略迭代（GPI）统一谱系

定理 1 与引理 1 催生出三大动态规划算法，并由评估截断步数 $`j \in \{1, \dots, \infty\}`$ 统一串联 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[7]](https://doi.org/10.1287/mnsc.24.11.1127) [[10]](http://incompleteideas.net/book/the-book-2nd.html)。

#### 值迭代（Value Iteration, VI）

直接迭代 $`\mathbf{v}_{k+1} = \mathcal{T}^* \mathbf{v}_k`$。按赵世钰第 4.1 节的分解，每轮包含策略更新 $`\pi_{k+1} = \arg\max_\pi (\mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}_k)`$ 与单步值更新 $`\mathbf{v}_{k+1} = \mathbf{r}_{\pi_{k+1}} + \gamma \mathbf{P}_{\pi_{k+1}} \mathbf{v}_k`$（相当于 $`j = 1`$）。

此时的 $`\mathbf{v}_{k+1}`$ 只是单步期望备份结果，还不等于 $`\pi_{k+1}`$ 的真实状态值；虽然每轮免求逆，但即便最优策略早已锁定，值误差仍受 $`\gamma^k`$ 几何长尾拖累。

#### 策略迭代（Policy Iteration, PI）与单调改进定理

Ronald Howard（1960）提出的策略迭代从任意 $`\pi_0`$ 出发，每轮交替执行精确策略评估（解 $`\mathbf{v}_{\pi_k} = (\mathbf{I} - \gamma \mathbf{P}_{\pi_k})^{-1}\mathbf{r}_{\pi_k}`$，对应 $`j = \infty`$）与贪心策略改进（$`\pi_{k+1} = \arg\max_\pi (\mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}_{\pi_k})`$），直至 $`\pi_{k+1} = \pi_k`$ [[5]](https://archive.org/details/dynamicprogrammi0000howa)。

**定理 2（策略改进定理与有限步收敛）**
策略迭代的每轮更新必满足逐元素单调不减 $`\mathbf{v}_{\pi_{k+1}} \ge \mathbf{v}_{\pi_k}`$；若 $`\pi_k`$ 尚未最优，至少一格严格增大，算法必在有限步内精准停机于 $`(\mathbf{v}^*, \pi^*)`$。

**证明**

由贪心定义有 $`\boldsymbol{\delta}_k \triangleq \mathbf{r}_{\pi_{k+1}} + \gamma \mathbf{P}_{\pi_{k+1}} \mathbf{v}_{\pi_k} - \mathbf{v}_{\pi_k} \ge \mathbf{0}`$。代入新策略的贝尔曼方程 $`\mathbf{v}_{\pi_{k+1}} = \mathbf{r}_{\pi_{k+1}} + \gamma \mathbf{P}_{\pi_{k+1}} \mathbf{v}_{\pi_{k+1}}`$ 作差整理：

$$
\mathbf{v}_{\pi_{k+1}} - \mathbf{v}_{\pi_k} = \gamma \mathbf{P}_{\pi_{k+1}}(\mathbf{v}_{\pi_{k+1}} - \mathbf{v}_{\pi_k}) + \boldsymbol{\delta}_k
\implies \mathbf{v}_{\pi_{k+1}} - \mathbf{v}_{\pi_k} = (\mathbf{I} - \gamma \mathbf{P}_{\pi_{k+1}})^{-1} \boldsymbol{\delta}_k \ge \mathbf{0}
$$

最后一个不等号再次依赖引理 1 的非负逆矩阵。若某状态 $`s`$ 上 $`[\boldsymbol{\delta}_k]_s > 0`$，因逆矩阵对角线恒 $`\ge 1`$，必有 $`v_{\pi_{k+1}}(s) \ge v_{\pi_k}(s) + [\boldsymbol{\delta}_k]_s > v_{\pi_k}(s)`$，策略严格提升且永不回头。

由于确定性策略总数至多 $`|\mathcal{A}|^{|\mathcal{S}|}`$，算法必在有限步停机于 $`\boldsymbol{\delta}_k = \mathbf{0}`$，即 $`\mathbf{v}_{\pi_k} = \mathcal{T}^* \mathbf{v}_{\pi_k} = \mathbf{v}^*`$。证毕。

更进一步，Yinyu Ye（2011）证明了 Howard 策略迭代在固定 $`\gamma`$ 下是强多项式时间算法：对 $`m`$ 状态、每状态 $`k`$ 动作的 MDP，迭代轮数至多为 $`\frac{m^2(k-1)}{1-\gamma}\log\bigl(\frac{m^2}{1-\gamma}\bigr)`$ [[12]](https://doi.org/10.1287/moor.1110.0516)。

#### 截断策略迭代（Truncated PI）与广义策略迭代（GPI）

PI 每轮精确求逆耗 $`O(|\mathcal{S}|^3)`$，VI 每轮便宜但轮数多。Puterman 与 Shin（1978）提出的修正/截断策略迭代（TPI）在两者间架起连续桥梁 [[7]](https://doi.org/10.1287/mnsc.24.11.1127) [[1]](https://doi.org/10.1007/978-981-97-3944-8)：每次贪心选出 $`\pi_{k+1}`$（扫描全部 $`|\mathcal{A}|`$ 个动作并顺带得到第 1 步值 $`\mathbf{v}_k^{(1)} = \mathcal{T}^* \mathbf{v}_k`$）后，再沿选定单动作执行 $`j - 1`$ 步廉价定策略备份：

$$
\mathbf{v}_k^{(m)} = \mathbf{r}_{\pi_{k+1}} + \gamma \mathbf{P}_{\pi_{k+1}} \mathbf{v}_k^{(m-1)} \quad (m = 1, \dots, j), \qquad \mathbf{v}_{k+1} = \mathbf{v}_k^{(j)}
$$

后续每步定策略扫描开销仅为改进步的 $`1/|\mathcal{A}|`$。只要初值满足 $`\mathcal{T}^*\mathbf{v}_0 \ge \mathbf{v}_0`$（如 5×5 网格取 $`\mathbf{v}_0 = \mathbf{0}`$），算子保序性保证逐轮单调夹逼 $`\mathbf{v}_k \le \mathbf{v}_k^{(1)} \le \dots \le \mathbf{v}_{k+1} \le \mathbf{v}^*`$。Sutton 与 Barto 将这套双环交替机制统称为广义策略迭代（GPI）[[10]](http://incompleteideas.net/book/the-book-2nd.html)，如图 fig-03 与 fig-06 所示。

![策略评估与贪心改进交替收紧，逐轮单调抬升直至唯一不动点](assets/17-mdp-bellman-equations-and-dp/fig-03.svg)

![矩阵求逆、VI、TPI 与 PI 在复杂度和规模上各守边界](assets/17-mdp-bellman-equations-and-dp/fig-06.svg)

### 3.3 奖励仿射不变性与折现因子的几何相变

赵世钰原书第 3.5 节对奖励缩放与折现率做了精炼的数学刻画 [[1]](https://doi.org/10.1007/978-981-97-3944-8)。

**定理 3（正仿射奖励变换下的最优策略不变性）**
若对所有状态-动作对统一施加 $`r'(s, a) = a \cdot r(s, a) + b`$（$`a > 0, b \in \mathbb{R}`$），则新 MDP 的唯一最优状态值与动作值精确满足：

$$
\mathbf{v}'^* = a \mathbf{v}^* + \frac{b}{1 - \gamma}\mathbf{1}, \qquad q'^*(s, a) = a q^*(s, a) + \frac{b}{1 - \gamma}
$$

因而新旧 MDP 的最优策略集合完全一致。

**证明**

将 $`\mathbf{w} = a\mathbf{v}^* + \frac{b}{1-\gamma}\mathbf{1}`$ 代入新最优算子 $`\mathcal{T}'^*`$，利用 $`\mathbf{P}_\pi \mathbf{1} = \mathbf{1}`$ 与 $`a > 0`$ 保序：

$$
\mathcal{T}'^* \mathbf{w} = \max_\pi \left[ a\bigl(\mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}^*\bigr) + \left(b + \frac{\gamma b}{1-\gamma}\right)\mathbf{1} \right] = a\mathbf{v}^* + \frac{b}{1-\gamma}\mathbf{1} = \mathbf{w}
$$

由定理 1 唯一性知 $`\mathbf{v}'^* = \mathbf{w}`$。因 $`a > 0`$ 且常数偏移 $`b/(1-\gamma)`$ 不依赖动作 $`a`$，$`\arg\max_a q'^*(s, a) = \arg\max_a q^*(s, a)`$，最优策略严格不变。证毕。

可见在无限视野折现 MDP 中，决定行为的是不同事件间的相对奖励差值而非绝对正负号；若只改单个奖励项则打破仿射结构导致策略翻转。更一般的保策略变换可推广至 Ng、Harada 与 Russell（1999）的势能奖励塑形 $`F(s, a, s') = \gamma \Phi(s') - \Phi(s)`$ [[11]](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)。

相反，折现因子 $`\gamma`$ 会直接重塑路线几何。在 5×5 网格的普通格 $`(3, 0)`$ 与 $`(2, 1)`$，安全绕行需 14 步（回报 $`Q_{\text{safe}} = \gamma^{13}/(1-\gamma)`$），向右硬穿禁区仅需 2 步（回报 $`Q_{\text{risky}} = -10 + \gamma/(1-\gamma)`$）。穿禁区胜出的充要条件为：

$$
Q_{\text{risky}}(\gamma) > Q_{\text{safe}}(\gamma) \iff \frac{\gamma - \gamma^{13}}{1 - \gamma} = \sum_{k=1}^{12} \gamma^k > 10
$$

左侧是早 12 步进目标领 +1 收益的折现机会成本，随 $`\gamma \in [0, 1)`$ 从 0 严格单调增至 12，必然在唯一临界值 $`\gamma_c`$ 跨过罚分 10，引发从安全绕远到硬闯禁区的相变。

---

## 第 4 章 · Python 数值实证与边界条件拆解

用零第三方依赖的纯 Python 标准库在统一 5×5 Grid World 上运行五组实验，逐位验证上述定理与数值边界。

### 4.1 实验一：均匀随机策略的闭式求逆 vs 迭代策略评估

对 25 格等概率选 5 动作的均匀策略（$`\pi_{\text{unif}}(a \mid s) = 0.2, \gamma = 0.9`$），核心求解代码仅十余行：

```python
def exact_policy_evaluation(pi, gamma, next_s, rew):
    P, r_pi = policy_matrices(pi, next_s, rew)
    n = len(r_pi)
    A = [[(1.0 if i == j else 0.0) - gamma * P[i][j] for j in range(n)] for i in range(n)]
    return solve_linear_system(A, r_pi)  # partial-pivoting Gaussian elimination
```

实测结果逐条吻合引理 1：行随机矩阵满足 $`\|\gamma \mathbf{P}_\pi\|_\infty = 0.9000`$；高斯消元闭式解代入原方程的残差仅 $`7.11 \times 10^{-15}`$，全图状态值均落负区间（-32.721198 至 -13.338702），原点 $`(0, 0)`$ 为 -19.452059，目标格 $`(3, 2)`$ 因三面紧贴禁区反而低至 -32.219590。

从 $`\mathbf{v}_0 = \mathbf{0}`$ 跑迭代策略评估，$`\ell_\infty`$ 误差从 32.721198 依次经第 10 轮 9.599158、第 50 轮 0.126453、第 100 轮 0.000648，于第 162 轮跌破 $`10^{-6}`$（$`9.40 \times 10^{-7}`$），第 249 轮跌破 $`10^{-10}`$（$`9.86 \times 10^{-11}`$），与闭式解完全对齐。

### 4.2 实验二：VI、TPI 与 PI 的收敛速度、备份开销与单调性实测

保持 $`\gamma = 0.9`$、从 $`\mathbf{v}_0 = \mathbf{0}`$ 出发（平局优先停留 $`\circ`$ 以排除巧合猜对），对比各算法达到 $`\|\mathbf{v}_k - \mathbf{v}^*\|_\infty < 10^{-6}`$ 的外层轮数与状态-动作备份数（改进步扫 5 动作计 125 次且产出第 1 步评估，后续定策略扫描计 25 次/步）：

| 算法配置 | 评估步数 $`j`$ | 达 $`10^{-6}`$ 轮数 | 锁定 $`\pi^*`$ 轮数 | 状态-动作备份数 | 线性求解次数 | 最终误差 |
|---|---|---|---|---|---|---|
| 值迭代（VI） | 1 | 153 | 15 | 19,125 | 0 | $`9.98 \times 10^{-7}`$ |
| 截断策略迭代（TPI） | 3 | 51 | 15 | 8,925（-53.3%） | 0 | $`9.98 \times 10^{-7}`$ |
| 截断策略迭代（TPI） | 5 | 31 | 15 | 6,975（-63.5%） | 0 | $`8.08 \times 10^{-7}`$ |
| 截断策略迭代（TPI） | 10 | 16 | 15 | 5,600（-70.7%） | 0 | $`4.77 \times 10^{-7}`$ |
| 策略迭代（PI） | $`\infty`$ | 15 | 15 | 1,875 | 15 | 0.00 |

图 fig-04 揭示了第 15 轮的陡峭分化：前 14 轮里最远格 $`(4, 0)`$ 尚未接到目标价值波，主导全局最大误差从 10.00 沿 $`10 \times 0.9^k`$ 降至 2.2877；第 15 轮价值波抵达并同步锁定全部 25 格最优策略 $`\pi^*`$ 后，PI 一次求逆直接将误差归零（从全停留策略出发的经典 Howard PI 同样经 15 次改进且逐轮满足 $`\mathbf{v}_{\pi_{k+1}} \ge \mathbf{v}_{\pi_k}`$）。

同在第 15 轮后，TPI（$`j=5`$）瞬落至 0.0037 并于第 31 轮达标、TPI（$`j=10`$）瞬落至 $`1.37 \times 10^{-6}`$ 并于第 16 轮达标，而 VI 仍被 $`0.9^k`$ 长尾拖至第 153 轮。五个配置的每一轮均通过逐元素单调性断言。

![第 15 轮锁定最优策略后，TPI 与 PI 瞬间甩开值迭代长尾](assets/17-mdp-bellman-equations-and-dp/fig-04.svg)

### 4.3 实验三：奖励仿射变换不变性与非仿射反例

施加正仿射变换 $`r' = 2r + 5`$（目标 +7、禁区 -15、撞墙 +3、普通步 +5）并在 $`\gamma = 0.9`$ 下重解：25/25 格的最优动作与原问题完全一致，无一格子因撞墙变成正奖而去反复撞墙；常数偏移 $`b/(1-\gamma) = 50.0`$，目标格最优值从 10.0000 变为 70.0000、原点从 3.4868 变为 56.9736，全图与预测式 $`2\mathbf{v}^* + 50\mathbf{1}`$ 的最大绝对偏差仅 $`1.42 \times 10^{-14}`$。反观非仿射改动——仅将禁区罚分由 -10 调轻为 -1——全图立刻有 12/25 个格子的最优动作翻转。

### 4.4 实验四：折现因子扫描与临界相变实测

保持原始奖励不变，扫描 $`\gamma \in \{0.5, 0.9, 0.99\}`$ 并用二分法求解临界方程，结果如下：

| 折现因子 $`\gamma`$ | $`v^*(\text{★})`$ | $`v^*(0,0)`$ | 格 $`(3,0)`$ 安全 Q | 格 $`(3,0)`$ 冒险 Q | 绕行代价 | 格 $`(3,0)`$ 动作 | 穿禁区普通格 |
|---|---|---|---|---|---|---|---|
| 0.50 | 2.00 | 0.0020 | 0.0002 | -9.0000 | 0.9998 | $`\uparrow`$ | 0 |
| 0.90 | 10.00 | 3.4868 | 2.5419 | -1.0000 | 6.4581 | $`\uparrow`$ | 0 |
| 0.99 | 100.00 | 90.4382 | 87.7521 | 89.0000 | 11.2479 | $`\rightarrow`$ | 2（$`(2,1),(3,0)`$） |

二分求解锁定临界值 $`\gamma_c = 0.971602`$（误差小于 $`10^{-11}`$）。如图 fig-05 所示，当 $`\gamma`$ 由 0.90 升至 0.99，早 12 步进场领取 +1 收益的折现现值从 6.46 升至 11.25、超过一次性罚分 10，促使两个琥珀色高亮格 $`(3, 0)`$ 与 $`(2, 1)`$ 同时翻转箭头向右硬闯禁区。

![折现率越过临界值 0.9716 后，远视策略改走穿禁区捷径](assets/17-mdp-bellman-equations-and-dp/fig-05.svg)

### 4.5 实验五：千次随机价值向量的压缩率检验

在 5×5 网格（$`\gamma = 0.9`$）上随机抽取 1,000 对价值向量 $`(\mathbf{u}, \mathbf{w}) \in [-20, 20]^{25}`$，实测收缩比 $`\|\mathcal{T}^*\mathbf{u} - \mathcal{T}^*\mathbf{w}\|_\infty / \|\mathbf{u} - \mathbf{w}\|_\infty`$ 全部满足上界且最大值精确触及 0.900000，印证 $`\gamma`$ 是紧确界。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】从 Bellman、Howard 到美国航空的收益管理动态规划

1957 年 Bellman 出版《Dynamic Programming》并发表《A Markovian Decision Process》确立离散序贯决策理论 [[3]](https://books.google.com/books?id=fyVtp3EMxasC) [[4]](https://doi.org/10.1512/iumj.1957.6.56038)，1960 年 Howard 推出策略迭代并将其引入库存与设备更换运筹 [[5]](https://archive.org/details/dynamicprogrammi0000howa)。航空舱位控制是该理论影响最深远的工业应用之一。

Barry Smith、John Leimkuhler 与 Ross Darrow（《Interfaces》1992）系统记录了美国航空的收益管理系统 [[16]](https://doi.org/10.1287/inte.22.1.8)：航班起飞前数月，低价休闲旅客早早预订、高价商务旅客临近起飞才出现。单步贪心「来单就卖」会提前占满机舱，盲目惜售又会浪费空座。把（剩余座位数，剩余决策期）建成离散状态、把「开放或关闭某折扣舱位」建成动作，动态规划方程自动算出每张座位的边际机会成本（竞价影子价格 $`V(t-1, c) - V(t-1, c-1)`$），仅当眼前票价高于未来期望损失时才放票。该公开研究估算，1989–1991 三年间该系统为美国航空带来约 14 亿美元的增量收入 [[16]](https://doi.org/10.1287/inte.22.1.8)。

### 5.2 【公开案例】AlphaZero：超大规模状态空间上的广义策略迭代

当棋类合法局面数远超 $`10^{40}`$ 时，查表与矩阵求逆彻底不可行。David Silver 等人在《Science》（2018）提出的 AlphaZero 展示了广义策略迭代（GPI）如何在超大规模问题上延续生命力 [[15]](https://doi.org/10.1126/science.aar6404)：它用蒙特卡洛树搜索（MCTS）结合当前神经网络 $`f_\theta(s) = (\mathbf{p}, v)`$ 执行局部前向搜索，产出比原始网络更强的搜索策略 $`\boldsymbol{\pi}_{\text{MCTS}}`$（近似策略改进）。

随后以自我对弈的终局胜负 $`z`$ 与搜索分布反向更新网络参数，让价值头逼近新策略的真实胜率、策略头吸收搜索改进（近似策略评估与蒸馏）。在零人类棋谱条件下经 700,000 步自我对弈训练，同一套 GPI 骨架在 24 小时内先后攻克国际象棋（训练 9 小时后对 Stockfish 8 百局取 28 胜 72 和 0 负）、将棋与围棋 [[15]](https://doi.org/10.1126/science.aar6404)。

### 5.3 【示意】弹性计算集群冷热扩缩容的有限状态 MDP 建模

以下为按机制构造的示意算例。在线推理服务常用固定阈值规则「CPU 超 80% 扩容、低于 30% 缩容」，但容器冷启动延迟常导致波峰超时、波谷刚缩容又遇二次脉冲反复抖动。将其建成有限状态 MDP：

1. **状态编码**：$`s = (n_{\text{ready}}, n_{\text{warming}}, \ell)`$，将正在预热的副本数显式写入状态，消化冷启动延迟以恢复马尔可夫无记忆性；
2. **动作与奖励**：动作 $`a \in \{-2, -1, 0, +1, +2\}`$ 调整目标副本，奖励取负的「算力租金 + SLO 违约重罚 + 切换抖动代价」，负载档位 $`\ell`$ 按历史马尔可夫链演进；
3. **求解与边界**：状态数在数千量级时可用 PI 或 TPI 离线秒级解出最优前瞻滞回策略（波峰将至时提前预热、暂缓过早缩容）。但一旦突发热点打破转移矩阵假设，或状态扩为数百维连续指标，就必须放弃依赖显式转移核的 DP，切入 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 的无模型学习与 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 的函数逼近。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

以下五问吸收自赵世钰《Mathematical Foundations of Reinforcement Learning》第 1–4 章的核心讨论 [[1]](https://doi.org/10.1007/978-981-97-3944-8) [[9]](https://web.mit.edu/dimitrib/www/dpbook.html)：

**Q1：$`v_\pi(s)`$ 与 $`q_\pi(s, a)`$ 可以互相推导，为什么还要同时保留两个值函数？**

因为二者对应不同的计算瓶颈。在已知转移核的动态规划里，存储和求解 $`|\mathcal{S}|`$ 维向量 $`\mathbf{v}`$ 比维护 $`|\mathcal{S}||\mathcal{A}|`$ 维表格节省 $`|\mathcal{A}|`$ 倍空间；而做策略改进必须逐个比较各动作的 $`q_\pi(s, a)`$。到下一章 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 模型未知时，没有 $`p(s' \mid s, a)`$ 根本无法从 $`v`$ 还原动作排序，只能直接估计 $`q(s, a)`$。

**Q2：既然定理 1 证明必定存在确定性最优策略，为什么形式化定义里仍要允许随机策略 $`\pi(a \mid s)`$？**

三方面原因：第一，一旦推广到部分可观测（POMDP）、两人零和博弈或约束 MDP，随机策略可严格优于一切确定性策略；第二，无模型学习必须靠随机探索（如 $`\epsilon`$-greedy）覆盖未知状态-动作对；第三，[MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 与 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 的策略梯度要求策略对参数可微，连续分布（如 Softmax）才能传递梯度。

**Q3：折现因子 $`\gamma`$ 越大越有远见，为什么不能直接设成 $`\gamma = 1`$？**

在无必然终止吸收态的持续任务里，$`\gamma = 1`$ 会同时破坏三条支柱：折现回报级数可能发散；$`\mathbf{I} - \mathbf{P}_\pi`$ 因 $`\mathbf{P}_\pi \mathbf{1} = \mathbf{1}`$ 必含零特征值而奇异不可逆；算子 $`\mathcal{T}^*`$ 失去严格压缩性，Banach 不动点定理失效。仅当所有合理策略以概率 1 在有限期望步内进入零奖励吸收态（随机最短路径），或改用平均奖励准则时，才可取消折现 [[8]](https://doi.org/10.1002/9780470316887) [[9]](https://web.mit.edu/dimitrib/www/dpbook.html)。

**Q4：定理 3 说所有奖励加常数 $`+5`$ 不改最优策略，智能体为何不会为了白拿 $`+5`$ 而原地绕圈不进终点？**

关键在于区分持续任务与幕式任务。定理 3 针对无提前截断的同视野无限步折现 MDP（5×5 网格到达目标后仍继续拿 $`+1+5=+6`$ 每步），无论走哪条路每步都固定多拿 $`+5`$，总增量恒为常数 $`5/(1-\gamma)=50`$，绕圈毫无额外收益。若换作进入终止态即立刻停机的幕式任务，只给非终止步加 $`+5`$ 而终止态保持 0 实际上破坏了全轨迹仿射变换，确实会诱发故意拖延绕圈的奖励黑客行为。

**Q5：策略迭代（PI）在 5×5 网格仅 15 轮就精确归零，为什么大规模规划与深度 RL 里很少直接跑精确 PI？**

卡在两个硬瓶颈：一是维度爆炸，PI 每轮求逆耗时 $`O(|\mathcal{S}|^3)`$，状态数达 $`10^6`$ 时完全算不动，工程上需退回 TPI 或采样近似；二是模型前提，VI/TPI/PI 全部要求先掌握精确转移核 $`p(s' \mid s, a)`$ 与奖励表，而现实机器人控制与语言模型环境的动力学无法写死成已知矩阵，必须交给无模型采样方法。

### 6.2 工程师 MDP 建模与动态规划自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 状态充分性 | 当前状态是否已封装影响转移的全部关键历史（如冷启动队列、速度） | 同状态下转移分布剧烈漂移，违背马尔可夫性 |
| 2 | 任务视野 | 任务是持续无限步还是带吸收态的幕式终止；终止态奖励是否恒零 | 幕式任务乱加正步长常数，诱发无限绕圈拖延 |
| 3 | 折现率 $`\gamma`$ | 有效视野 $`1/(1-\gamma)`$ 是否匹配业务周期，有无临界相变风险 | 调高 $`\gamma`$ 后策略突然为抢速度频繁硬踩红线 |
| 4 | 奖励比值 | 罚分与目标奖的相对比例是否真实反映代价，而非纠结正负号 | 违规罚分设得过轻，被算法当成廉价过路费 |
| 5 | 概率核合法 | 任意 $`(s, a)`$ 的转移概率是否非负且精确归一为 1 | $`\mathbf{P}_\pi`$ 行和大于 1 引发迭代发散 |
| 6 | 求解器选型 | 按 $`\lvert\mathcal{S}\rvert`$ 与稀疏度选 PI（小）、TPI（中大稀疏）或无模型 | 百万状态硬做稠密消元，或高 $`\gamma`$ 死等纯 VI 长尾 |
| 7 | 停机误差界 | VI 阈值 $`\epsilon`$ 是否已换算为最终策略误差上界 $`\frac{2\gamma\epsilon}{1-\gamma}`$ | $`\gamma=0.99`$ 时取大 $`\epsilon`$ 过早截断，抽出次优策略 |
| 8 | 模型漂移 | 转移矩阵 $`\mathbf{P}`$ 上线后是否非平稳；漂移时有无重估或无模型备用方案 | 离线 DP 纸面最优，遇线上流量突变系统性失效 |

---

## 延伸阅读

- **矩阵谱理论与压缩映射**：[MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md) 与 [MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) 提供了引理 1 与定理 1 的前置证明工具。
- **从无状态学习到序贯决策**：[MATH-16｜决策与强化学习对齐｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md) 可视作本章退化到单状态、$`\gamma = 0`$ 时的特例。
- **进入无模型学习与深度 RL**：[MATH-18｜决策与强化学习对齐｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md) 用采样轨迹与 Robbins-Monro 随机逼近求解本章方程；[MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 与 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 将广义策略迭代推展至神经网络与大模型对齐。
- **图论最短路与动态规划的统一松弛视角**：[MATH-24｜日常系统与算法工程｜图论、依赖调度与网络流：拓扑排序、最短路、最小割与二分图匹配](./24-graph-theory-scheduling-and-network-flows.md) 剖析 Dijkstra、Bellman-Ford 最短路松弛与最大流最小割，可与本篇贝尔曼最优方程对照理解确定性图最短路与随机动态规划的共通结构。
- **经典专著**：赵世钰《Mathematical Foundations of Reinforcement Learning》第 1–4 章 [[1]](https://doi.org/10.1007/978-981-97-3944-8)、Puterman《Markov Decision Processes》第 6 章 [[8]](https://doi.org/10.1002/9780470316887) 与 Bertsekas《Dynamic Programming and Optimal Control》[[9]](https://web.mit.edu/dimitrib/www/dpbook.html)。

---

## 参考文献

[1] Shiyu Zhao. Mathematical Foundations of Reinforcement Learning (2025) [https://doi.org/10.1007/978-981-97-3944-8](https://doi.org/10.1007/978-981-97-3944-8)

[2] Shiyu Zhao. Book-Mathematical-Foundation-of-Reinforcement-Learning Open Repository (2025) [https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)

[3] Richard Bellman. Dynamic Programming (1957) [https://books.google.com/books?id=fyVtp3EMxasC](https://books.google.com/books?id=fyVtp3EMxasC)

[4] Richard Bellman. A Markovian Decision Process (1957) [https://doi.org/10.1512/iumj.1957.6.56038](https://doi.org/10.1512/iumj.1957.6.56038)

[5] Ronald A. Howard. Dynamic Programming and Markov Processes (1960) [https://archive.org/details/dynamicprogrammi0000howa](https://archive.org/details/dynamicprogrammi0000howa)

[6] David Blackwell. Discounted Dynamic Programming (1965) [https://doi.org/10.1214/aoms/1177700285](https://doi.org/10.1214/aoms/1177700285)

[7] Martin L. Puterman and Moon Chirl Shin. Modified Policy Iteration Algorithms for Discounted Markov Decision Problems (1978) [https://doi.org/10.1287/mnsc.24.11.1127](https://doi.org/10.1287/mnsc.24.11.1127)

[8] Martin L. Puterman. Markov Decision Processes: Discrete Stochastic Dynamic Programming (1994) [https://doi.org/10.1002/9780470316887](https://doi.org/10.1002/9780470316887)

[9] Dimitri P. Bertsekas. Dynamic Programming and Optimal Control (2017) [https://web.mit.edu/dimitrib/www/dpbook.html](https://web.mit.edu/dimitrib/www/dpbook.html)

[10] Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An Introduction, 2nd ed. (2018) [http://incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)

[11] Andrew Y. Ng, Daishi Harada, and Stuart Russell. Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping (1999) [https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)

[12] Yinyu Ye. The Simplex and Policy-Iteration Methods Are Strongly Polynomial for the Markov Decision Problem with a Fixed Discount Rate (2011) [https://doi.org/10.1287/moor.1110.0516](https://doi.org/10.1287/moor.1110.0516)

[13] Stefan Banach. Sur les opérations dans les ensembles abstraits et leur application aux équations intégrales (1922) [https://doi.org/10.4064/fm-3-1-133-181](https://doi.org/10.4064/fm-3-1-133-181)

[14] Roger A. Horn and Charles R. Johnson. Matrix Analysis, 2nd ed. (2012) [https://doi.org/10.1017/CBO9781139020411](https://doi.org/10.1017/CBO9781139020411)

[15] David Silver, Thomas Hubert, Julian Schrittwieser, Ioannis Antonoglou, et al. A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (2018) [https://doi.org/10.1126/science.aar6404](https://doi.org/10.1126/science.aar6404)

[16] Barry C. Smith, John F. Leimkuhler, and Ross M. Darrow. Yield Management at American Airlines (1992) [https://doi.org/10.1287/inte.22.1.8](https://doi.org/10.1287/inte.22.1.8)

---

上一篇：[MATH-16｜决策与强化学习对齐｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md) · [目录](./README.md) · 下一篇：[MATH-18｜决策与强化学习对齐｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md)
