# MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛

> **一句话**：把方程求解改写为迭代 $`x_{k+1} = T(x_k)`$ 后，决定系统必然收敛还是发散失控的数学开关只有一个——算子 $`T`$ 在某个完备度量空间与匹配范数下，是否满足严格压缩条件 $`d(T(x), T(y)) \le \gamma d(x, y)`$（$`\gamma \in [0, 1)`$）。
>
> 🎯 **这篇解决什么问题**：
> - 为什么计算器输入任意实数反复按 cos 键都会锁死在 0.739085，而线性迭代 $`x_{k+1} = 1.2 x_k - 0.2`$ 离解仅差 0.05 却会逐轮逃逸；
> - 为什么 Google PageRank 必须加入阻尼因子 $`d = 0.85`$，从而在十亿级网页图上仅跑几十轮就能锁定唯一排序；
> - 为什么矩阵范数 $`\|\mathbf{M}\|_\infty = 4.5 > 1`$ 时线性迭代 $`\mathbf{x}_{k+1} = \mathbf{M}\mathbf{x}_k + \mathbf{b}`$ 仍可能收敛，真正充要的判据为何是谱半径 $`\rho(\mathbf{M}) < 1`$；
> - 为什么强化学习中「最优价值依赖下一步最优价值」的贝尔曼最优方程不会陷入死循环，且只需在 $`\ell_\infty`$ 范数下三步即可证出值迭代必然收敛到唯一最优值 $`\mathbf{v}^*`$。
>
> 阅读路径与实证说明：第 1 章以三个跨领域现象引出不动点视角；第 2–3 章建立完备度量空间、蛛网几何、谱半径判据与 Banach 不动点定理完整证明，并严格推导贝尔曼期望与最优算子的 $`\ell_\infty`$ 压缩性；第 4 章用纯 Python 标准库给出五组数值实证；第 5–6 章剖析公开案例、构造分布式反馈震荡示意，并以直觉 Q&A 与自检表收口。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（Banach 压缩映射的四个确定性红利）**：在完备度量空间 $`(\mathcal{X}, d)`$ 上，只要自映射 $`T: \mathcal{X} \to \mathcal{X}`$ 满足统一压缩率 $`\gamma \in [0, 1)`$，Banach 不动点定理一次性担保存在性、唯一性、任意初值出发的 $`\gamma^k`$ 几何收敛速度，以及可直接计算的先验与后验误差界 [[1]](https://doi.org/10.4064/fm-3-1-133-181) [[4]](https://www.wiley.com/en-us/Introductory+Functional+Analysis+with+Applications-p-9780471504597)。
- **结论 2（完备性与严格小于 1 缺一不可）**：把压缩条件放宽为 $`d(T(x), T(y)) < d(x, y)`$（缺少统一上界 $`\gamma < 1`$），或去掉完备性（如有理数域 $`\mathbb{Q}`$ 逼近 $`\sqrt{2}`$ 的柯西列），不动点存在性都会失效 [[5]](https://books.google.com/books?id=kwqzPAAACAAJ)。
- **结论 3（线性迭代的充要判据是谱半径而非单一范数）**：线性迭代 $`\mathbf{x}_{k+1} = \mathbf{M}\mathbf{x}_k + \mathbf{b}`$ 对任意初值收敛的充要条件是谱半径 $`\rho(\mathbf{M}) < 1`$ [[6]](https://doi.org/10.1007/978-3-642-05156-2) [[7]](https://doi.org/10.1137/1.9780898718003)。
  - 非正规阵即便 $`\|\mathbf{M}\|_\infty = 4.5 > 1`$，只要 $`\rho(\mathbf{M}) = 0.5 < 1`$，仍存在适配范数使其严格压缩并在短暂抬升后指数衰减 [[16]](https://doi.org/10.1017/CBO9781139020411)。
- **结论 4（PageRank 与 Bellman 算子共享压缩结构）**：PageRank 靠阻尼 $`d = 0.85`$ 在概率单纯形 $`\ell_1`$ 下成 $`d`$-压缩 [[8]](https://doi.org/10.1016/S0169-7552%2898%2900110-X) [[9]](https://doi.org/10.1515/9781400830329)；Bellman 算子 $`\mathcal{T}^\pi, \mathcal{T}^*`$ 靠折现 $`\gamma \in [0, 1)`$ 在 $`\ell_\infty`$ 下成 $`\gamma`$-压缩 [[2]](https://doi.org/10.1007/978-981-97-3944-8) [[10]](https://doi.org/10.1002/9780470316887)。
- **结论 5（后验误差界远紧于先验界，隐式网络同样受压缩条件约束）**：实测中 Banach 后验界可比先验界紧出三到七个数量级；前沿深度平衡模型（DEQ）一旦失去局部压缩或单调性约束，前向求根器即出现训练失稳 [[13]](https://arxiv.org/abs/1909.01377) [[14]](https://arxiv.org/abs/2006.08591)。

本篇位于全书「收敛与优化（Convergence & Optimization）」维度中段：承接 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 的确定性凸优化，将收敛分析升维至一般度量空间与非线性算子，既为 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 的含噪随机逼近提供确定性骨架，又深度吸收赵世钰《Mathematical Foundations of Reinforcement Learning》第 3 章与附录 C 的证明框架 [[2]](https://doi.org/10.1007/978-981-97-3944-8) [[3]](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)，直通 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 的动态规划算法。

![从不动点迭代到深度平衡，四大核心算法共享压缩收敛地基](assets/09-fixed-points-and-contraction-mapping/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 看似无关的迭代为何共享收敛开关 | 迭代动力学、阻尼、递归方程 | cos 求根、PageRank、RL 价值估计 |
| 第 2 章 | 如何定义完备空间、压缩与范数匹配 | 度量空间、柯西列、蛛网图、谱半径 | 识别非正规阵假警报、选对收敛范数 |
| 第 3 章 | Banach 与 Bellman 压缩如何严密证出 | 三角不等式、Gelfand 公式、$`\max`$ 非扩张 | 先验/后验停机界、$`\mathcal{T}^*`$ 唯一最优解 |
| 第 4 章 | 五组核心机制的精确数值边界是什么 | 1D/牛顿、4 节点图、3×3 阵、4 状态 MDP | 实证后验界紧度、有理数非完备反例 |
| 第 5 章 | 真实系统与前沿 AI 如何落地或踩坑 | 谷歌矩阵、隐函数定理、单调算子、松弛法 | PageRank、DEQ/MON、分布式反馈防震荡 |
| 第 6 章 | 高频直觉误区如何澄清、上线查什么 | 弱压缩反例、$`\ell_\infty`$ vs $`\ell_2`$、噪点边界 | 五问 Q&A 与八项迭代收敛诊断自检表 |

---

## 第 1 章 · 动机与直觉：为什么同一个迭代循环，换个系数就会彻底失控

工程与算法代码里最常见的一类求解骨架往往只有三行：选一个初值 $`x`$，反复执行 `x = step(x)`，直到前后两步变化小于阈值 eps。求平方根、解稀疏线性方程、算网页排序、估计强化学习状态价值乃至推理隐式深度网络，底层都是同一个不动点循环。工程师真正关心的三个问题是：循环必然停机吗，换初值会不会停到另一个解上，以及迭代过慢或发散时该改哪个参数。

### 1.1 动机算例一：计算器反复按 cos 与一步逃逸的线性迭代

在弧度制计算器上任输一个实数（0、1 或 -100），连续按 cos 键：从 0 出发的轨迹为 0 -> 1 -> 0.540302 -> 0.857553 -> 0.654290 -> 0.793480，大约 30 步后屏幕锁死在 0.739085（Dottie 数），满足 $`\cos(x^*) = x^*`$。换任何一个初始实数，最终都汇聚到这同一个数。

对比结构简单得多的线性映射 $`f_2(x) = 1.2 x - 0.2`$。它显然有精确解 $`x^* = 1.0`$。可只要初值 $`x_0 = 1.05`$（离真解仅差 0.05），跑十步就一路逃逸：1.05 -> 1.06 -> 1.072 -> ... -> 1.309587，每步偏差精确放大 1.2 倍。同样存在精确解，仅仅因为交点斜率绝对值从 $`\sin(x^*) \approx 0.674 < 1`$ 跨过 1 变成 1.2，结果就从全局锁定反转为指数发散。

### 1.2 动机算例二：十亿网页的 PageRank 为何硬加阻尼 0.85

用随机游走刻画 $`n`$ 个网页的权威度，平稳分布应满足 $`\mathbf{r} = \mathbf{H}\mathbf{r}`$（$`\mathbf{H}`$ 为列随机链接矩阵）。但真实网页图有三处硬伤：十亿维矩阵做 $`O(n^3)`$ 消元物理上不可行；无出链的悬挂节点与孤立互指环使特征值 1 出现多重根，平稳分布不唯一；周期环会让幂迭代永久震荡。Brin 与 Page（1998）引入阻尼因子 $`d = 0.85`$ [[8]](https://doi.org/10.1016/S0169-7552%2898%2900110-X)，以 0.85 概率沿超链接跳转、0.15 概率均匀随机传送。这一改动将迭代算子强制变成严格压缩映射，数十轮稀疏矩阵向量乘即可锁定唯一排序 [[9]](https://doi.org/10.1515/9781400830329)。

### 1.3 动机算例三：强化学习中「价值定义价值」的递归方程

在折现马尔可夫决策过程中，Bellman（1957）给出最优状态价值 $`v^*(s)`$ 满足的递归关系 [[11]](https://books.google.com/books?id=fyVtp3EMxasC)：

$$
v^*(s) = \max_{a \in \mathcal{A}} \left[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, v^*(s') \right], \qquad \forall s \in \mathcal{S}
$$

等号两边同时出现未知量 $`v^*`$，且右侧带有非线性 $`\max`$，无法套用 [MATH-03](./03-linear-algebra-operators-and-svd.md) 的线性求逆。把等号右边当作更新算子反复覆写左边，凭什么保证它从任意初始猜测出发都会收敛到唯一的全局最优解？这三个跨领域问题共享同一块数学基石——Stefan Banach 在 1922 年建立的压缩映射定理 [[1]](https://doi.org/10.4064/fm-3-1-133-181)。

---

## 第 2 章 · 形式化定义与几何/谱半径视角：度量空间、完备性与压缩映射

### 2.1 度量空间、柯西列与完备性

要刻画「任意两点在一次迭代后距离是否缩短」，先将距离公理化，以统一涵盖标量、高维向量与函数空间。

**定义 1（度量空间，Metric Space）**
设 $`\mathcal{X}`$ 非空，若二元函数 $`d: \mathcal{X} \times \mathcal{X} \to [0, +\infty)`$ 对一切 $`x, y, z \in \mathcal{X}`$ 满足 [[4]](https://www.wiley.com/en-us/Introductory+Functional+Analysis+with+Applications-p-9780471504597) [[5]](https://books.google.com/books?id=kwqzPAAACAAJ)：

1. **正定性**：$`d(x, y) \ge 0`$，且 $`d(x, y) = 0 \iff x = y`$；
2. **对称性**：$`d(x, y) = d(y, x)`$；
3. **三角不等式**：$`d(x, z) \le d(x, y) + d(y, z)`$。

则称 $`(\mathcal{X}, d)`$ 为度量空间。在 $`\mathbb{R}^n`$ 中，任意范数诱导度量 $`d(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|`$，本章核心依赖三把尺子：

$$
\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i|, \qquad \|\mathbf{x}\|_2 = \left(\sum_{i=1}^n x_i^2\right)^{1/2}, \qquad \|\mathbf{x}\|_\infty = \max_{1 \le i \le n} |x_i|
$$

**定义 2（柯西列与完备性）**
若序列 $`\{x_k\}`$ 满足：对任意 $`\varepsilon > 0`$ 存在 $`N`$ 使一切 $`m, n \ge N`$ 均有 $`d(x_m, x_n) < \varepsilon`$，称其为柯西列。若 $`\mathcal{X}`$ 中每个柯西列都在 $`\mathcal{X}`$ 内部收敛于某点 $`x^* \in \mathcal{X}`$，则称 $`(\mathcal{X}, d)`$ 为完备度量空间 [[5]](https://books.google.com/books?id=kwqzPAAACAAJ)。

完备性的工程直觉是「空间没有针眼空洞、且包含自身边界」。实数轴 $`\mathbb{R}`$、$`(\mathbb{R}^n, \|\cdot\|_p)`$ 及其闭子集（闭区间 $`[0, 1]`$、概率单纯形 $`\Delta_n`$）均完备；开区间 $`(0, 1)`$ 漏掉边界 0，有理数域 $`\mathbb{Q}`$ 漏掉所有无理数（第 4.5 节将用牛顿法逼近 $`\sqrt{2}`$ 演示有理柯西列「无处落脚」的反例），因此都不完备。

### 2.2 不动点与 $`\gamma`$-压缩映射

**定义 3（不动点与压缩映射）**
设 $`T: \mathcal{X} \to \mathcal{X}`$ 为自映射。满足 $`T(x^*) = x^*`$ 的点 $`x^*`$ 称为不动点 [[2]](https://doi.org/10.1007/978-981-97-3944-8)。若存在与 $`x, y`$ 无关的统一常数 $`\gamma \in [0, 1)`$，使得对一切 $`x, y \in \mathcal{X}`$ 都有

$$
d\bigl(T(x), T(y)\bigr) \le \gamma\, d(x, y)
$$

则称 $`T`$ 为 $`\gamma`$-压缩映射 [[1]](https://doi.org/10.4064/fm-3-1-133-181)。

求根方程 $`g(x) = 0`$ 可改写为 $`x = x - \alpha g(x)`$，线性方程 $`\mathbf{A}\mathbf{x} = \mathbf{b}`$ 可按分裂改写为 $`\mathbf{x} = \mathbf{M}\mathbf{x} + \mathbf{b}'`$，微分方程初值问题可化为积分不动点方程 [[4]](https://www.wiley.com/en-us/Introductory+Functional+Analysis+with+Applications-p-9780471504597)，因此不动点是迭代计算的通用标准型。使用定义 3 时必须守住两条硬边界：

1. **必须存在统一常数 $`\gamma < 1`$**：仅要求 $`d(T(x), T(y)) < d(x, y)`$（弱压缩）不够。
   - 反例：完备空间 $`\mathbb{R}`$ 上 $`T(x) = \ln(1 + e^x)`$ 导数 $`T'(x) = \frac{e^x}{1 + e^x} \in (0, 1)`$ 处处缩短距离，但因 $`T(x) > x`$ 恒成立且 $`x \to +\infty`$ 时斜率逼近 1，方程无解。
2. **必须是自映射 $`T(\mathcal{X}) \subseteq \mathcal{X}`$**：闭区间 $`[0, 1]`$ 上 $`\cos([0, 1]) \subseteq [0.5403, 1] \subseteq [0, 1]`$ 且 $`|\sin(x)| \le \sin(1) \approx 0.8415 < 1`$，两条缺一不可。

### 2.3 一维蛛网几何：斜率与 45 度线的较量

在一维平面上，不动点即曲线 $`y = f(x)`$ 与恒等线 $`y = x`$ 的交点。迭代 $`x_{k+1} = f(x_k)`$ 形成交替折返的蛛网（Cobweb）：

- **竖直求值步**：从 $`(x_k, x_k)`$ 竖移至 $`(x_k, f(x_k))`$ 完成函数计算；
- **水平反馈步**：从 $`(x_k, x_{k+1})`$ 横移回 $`(x_{k+1}, x_{k+1})`$ 作为下轮输入。

![斜率小于一的蛛网必向交点螺旋坍缩，大于一则逐轮逃逸](assets/09-fixed-points-and-contraction-mapping/fig-02.svg)

图 fig-02 直观对比了第 1.1 节的两个映射：余弦曲线在 $`x^* \approx 0.7391`$ 处比 45 度线更平缓（$`|f_1'(x^*)| \approx 0.6736 < 1`$），绿色蛛网顺时针向内坍缩；扩张直线 $`f_2(x) = 1.2x - 0.2`$ 比 45 度线更陡峭，从 1.05 出发的琥珀色阶梯十步即逃至 1.3096。若曲线在交点处切线水平（$`f'(x^*) = 0`$），靠近真解时折返几乎一步贴合，这正是牛顿法二次收敛的几何根源。

### 2.4 矩阵与谱半径视角：范数选错为何会误判压缩性

升维到线性仿射迭代 $`T(\mathbf{x}) = \mathbf{M}\mathbf{x} + \mathbf{b}`$，两轨迹之差满足 $`T(\mathbf{u}) - T(\mathbf{v}) = \mathbf{M}(\mathbf{u} - \mathbf{v})`$。只要在某诱导矩阵范数下 $`\|\mathbf{M}\| < 1`$，系统即构成压缩。但同一矩阵在不同范数下的数值大相径庭。考察 $`2 \times 2`$ 非正规上三角矩阵：

$$
\mathbf{M} = \begin{pmatrix} 0.5 & 4 \\ 0 & 0.5 \end{pmatrix}, \qquad \mathbf{M}^k = \begin{pmatrix} 0.5^k & 4 k \cdot 0.5^{k-1} \\ 0 & 0.5^k \end{pmatrix}
$$

常规范数会给出误导性警报：$`\|\mathbf{M}\|_\infty = 4.5 > 1`$，$`\|\mathbf{M}\|_2 \approx 4.062 > 1`$。然而解析幂表明，尽管前五步因非对角剪切出现短暂抬升（$`\|\mathbf{M}^2\|_\infty = 4.25`$，$`\|\mathbf{M}^5\|_\infty = 1.28125`$），到第 8 步已跌至 0.2539，第 15 步跌至 0.003693，极限严格归零。决定 $`\mathbf{M}^k \to \mathbf{0}`$ 的本质不变量是谱半径（Spectral Radius）：

$$
\rho(\mathbf{M}) = \max_{1 \le i \le n} |\lambda_i(\mathbf{M})|
$$

上例两个特征值均为 0.5，故 $`\rho(\mathbf{M}) = 0.5 < 1`$。对任意诱导范数都有 $`\rho(\mathbf{M}) \le \|\mathbf{M}\|`$，且 Householder 引理保证对任意 $`\varepsilon > 0`$ 存在适配范数 $`\|\cdot\|_*`$ 使 $`\|\mathbf{M}\|_* \le \rho(\mathbf{M}) + \varepsilon`$ [[16]](https://doi.org/10.1017/CBO9781139020411)。

例如取缩放阵 $`\mathbf{D} = \mathrm{diag}(1, 16)`$ 定义 $`\|\mathbf{x}\|_* = \|\mathbf{D}\mathbf{x}\|_\infty`$，立得 $`\|\mathbf{D}\mathbf{M}\mathbf{D}^{-1}\|_\infty = 0.5 + 4/16 = 0.75 < 1`$，还原出严格压缩本质。

![四类典型迭代算子对照：范数选错就会漏判真正的压缩性](assets/09-fixed-points-and-contraction-mapping/fig-04.svg)

图 fig-04 总结了四类典型迭代算子各自匹配的度量与边界：PageRank 矩阵列随机，匹配 $`\ell_1`$；Bellman 算子行随机且含逐状态 $`\max`$，匹配 $`\ell_\infty`$；一般线性求解器则以谱半径 $`\rho(\mathbf{M}) < 1`$ 为最终判据。

---

## 第 3 章 · 收敛性、稳定性与核心定理推导

以下四条定理采用构造性证明，每条结论都直接对应可计算的误差界或停机判据。

### 3.1 定理 1：Banach 不动点定理的完整构造性证明

**定理 1（Banach 压缩映射定理，1922）**
设 $`(\mathcal{X}, d)`$ 为非空完备度量空间，$`T: \mathcal{X} \to \mathcal{X}`$ 为压缩系数 $`\gamma \in [0, 1)`$ 的压缩映射，则 [[1]](https://doi.org/10.4064/fm-3-1-133-181) [[4]](https://www.wiley.com/en-us/Introductory+Functional+Analysis+with+Applications-p-9780471504597) [[2]](https://doi.org/10.1007/978-981-97-3944-8)：

1. **存在唯一性**：$`T`$ 在 $`\mathcal{X}`$ 中存在唯一不动点 $`x^* = T(x^*)`$；
2. **全局收敛**：对任意初值 $`x_0 \in \mathcal{X}`$，序列 $`x_{k+1} = T(x_k)`$ 必收敛到 $`x^*`$；
3. **几何收敛速度与误差界**：对一切 $`k \ge 1`$，有

$$
d(x_k, x^*) \le \gamma^k\, d(x_0, x^*), \qquad d(x_k, x^*) \le \frac{\gamma}{1 - \gamma}\, d(x_k, x_{k-1}) \le \frac{\gamma^k}{1 - \gamma}\, d(x_1, x_0)
$$

上式右侧两项依次称为后验误差界（由当前步距实时计算）与先验误差界（第 1 步后预估总步数）。

**证明**

第一步（相邻步距几何衰减）：任取 $`x_0`$，由压缩性递推得 $`d(x_{k+1}, x_k) = d(T(x_k), T(x_{k-1})) \le \gamma d(x_k, x_{k-1}) \le \cdots \le \gamma^k d(x_1, x_0)`$。

第二步（证明柯西列并导出极限）：对任意 $`m > n \ge 0`$，连用三角不等式与几何级数求和：

$$
d(x_m, x_n) \le \sum_{j=n}^{m-1} d(x_{j+1}, x_j) \le \sum_{j=n}^{m-1} \gamma^j\, d(x_1, x_0) = \gamma^n \frac{1 - \gamma^{m-n}}{1 - \gamma}\, d(x_1, x_0) < \frac{\gamma^n}{1 - \gamma}\, d(x_1, x_0)
$$

因 $`\gamma \in [0, 1)`$，$`n \to \infty`$ 时右端趋于 0，故 $`\{x_k\}`$ 是柯西列。由空间完备性，存在极限 $`x^* \in \mathcal{X}`$ 满足 $`\lim_{k\to\infty} d(x_k, x^*) = 0`$。

第三步（极限即不动点）：利用三角不等式与压缩性，对一切 $`k`$ 有

$$
d\bigl(T(x^*), x^*\bigr) \le d\bigl(T(x^*), T(x_k)\bigr) + d(x_{k+1}, x^*) \le \gamma\, d(x^*, x_k) + d(x_{k+1}, x^*) \xrightarrow{k \to \infty} 0
$$

由正定性得 $`T(x^*) = x^*`$。

第四步（唯一性）：若存在两不动点 $`x^*, y^*`$，则 $`d(x^*, y^*) = d(T(x^*), T(y^*)) \le \gamma d(x^*, y^*)`$，即 $`(1 - \gamma) d(x^*, y^*) \le 0`$。因 $`1 - \gamma > 0`$，必有 $`x^* = y^*`$。

第五步（三条误差界）：由 $`T(x^*) = x^*`$ 递推立得 $`d(x_k, x^*) \le \gamma^k d(x_0, x^*)`$。在第二步对 $`m > k`$ 的不等式中固定 $`k`$ 令 $`m \to \infty`$，得先验界 $`d(x_k, x^*) \le \frac{\gamma^k}{1 - \gamma} d(x_1, x_0)`$。把起点平移至 $`x_{k-1}`$（此时 $`x_k`$ 为新序列第 1 步），立即得到后验界 $`d(x_k, x^*) \le \frac{\gamma}{1 - \gamma} d(x_k, x_{k-1}) \le \frac{\gamma^k}{1 - \gamma} d(x_1, x_0)`$。证毕。

由 $`\gamma^k \le \varepsilon`$ 取对数，可得把误差压至初始值 $`\varepsilon`$ 倍的步数门槛：

$$
k \ge \frac{\ln(1/\varepsilon)}{\ln(1/\gamma)} \approx \frac{\ln(1/\varepsilon)}{1 - \gamma} \qquad (\gamma \to 1^-)
$$

![压缩率 γ 越接近 1 收敛越慢，一旦跨过 1 立刻发散](assets/09-fixed-points-and-contraction-mapping/fig-03.svg)

图 fig-03 定量展现了 $`1 / (1 - \gamma)`$ 的陡峭代价：把相对误差压破 0.05，$`\gamma = 0.60`$ 只需 6 步（0.0467），$`\gamma = 0.85`$ 需 19 步（0.0456），$`\gamma = 0.95`$ 增至 59 步（0.0485），$`\gamma = 0.99`$ 则要 299 步；一旦越过 1 至 1.05，误差便按指数反向扩张。

### 3.2 定理 2：一维局部收敛判据与牛顿法二次收敛

**定理 2（一维局部压缩与牛顿法二次收敛）**
设 $`f \in C^1`$ 在不动点 $`x^* = f(x^*)`$ 的某邻域内连续可微 [[15]](https://doi.org/10.1007/978-0-387-21738-3)：

1. **局部吸引与排斥**：若 $`|f'(x^*)| < 1`$，则存在闭邻域 $`I = [x^* - \delta, x^* + \delta]`$ 使 $`f`$ 在 $`I`$ 上为严格压缩，渐近误差比为 $`|f'(x^*)|`$；若 $`|f'(x^*)| > 1`$，近邻初值必逃离。
2. **牛顿法二次收敛**：求单根 $`g(x) = 0`$（$`g \in C^2,\; g'(x^*) \neq 0`$）的牛顿迭代等价于 $`T_N(x) = x - \frac{g(x)}{g'(x)}`$。因 $`T_N'(x^*) = 0`$，误差满足

$$
\lim_{k \to \infty} \frac{|x_{k+1} - x^*|}{|x_k - x^*|^2} = \left|\frac{g''(x^*)}{2 g'(x^*)}\right|
$$

**证明**

对结论 1，令 $`\gamma = \frac{1 + |f'(x^*)|}{2} < 1`$，由 $`f'`$ 连续性存在 $`\delta > 0`$ 使 $`I`$ 上处处有 $`|f'(x)| \le \gamma`$。由中值定理，$`|f(x) - f(y)| \le \gamma |x - y|`$，且取 $`y = x^*`$ 得 $`f(I) \subseteq I`$，套用定理 1 即证。

对结论 2，因 $`g \in C^2`$，将 $`g(x^*) = 0`$ 在 $`x_k`$ 处作带拉格朗日余项的二阶泰勒展开（记 $`e_k = x_k - x^*`$）：$`0 = g(x^*) = g(x_k) - g'(x_k) e_k + \frac{1}{2} g''(\xi_k) e_k^2`$（$`\xi_k`$ 介于 $`x_k`$ 与 $`x^*`$ 之间）。

两边除以 $`g'(x_k)`$ 并移项，结合 $`e_{k+1} = x_{k+1} - x^* = e_k - \frac{g(x_k)}{g'(x_k)}`$，直接得 $`e_{k+1} = \frac{g''(\xi_k)}{2 g'(x_k)} e_k^2`$。两边取绝对值并除以 $`e_k^2`$，令 $`k \to \infty`$ 由 $`g', g''`$ 连续性即得证。证毕。

二次收敛的直觉极为鲜明：误差一旦小于 0.1，每多算一步有效数字位就翻倍（1 → 2 → 4 → 8 → 16 位）。若 $`x^*`$ 为重根（$`g'(x^*) = 0`$），$`T_N'(x^*)`$ 不再归零，牛顿法退化回线性收敛。

### 3.3 定理 3：线性迭代的谱半径充要条件与 PageRank 的 $`\ell_1`$ 压缩

**定理 3（线性迭代充要判据与 PageRank 压缩性）**
1. **谱半径充要条件**：线性迭代 $`\mathbf{x}_{k+1} = \mathbf{M}\mathbf{x}_k + \mathbf{b}`$ 对任意初值与右端项收敛至唯一解 $`\mathbf{x}^* = (\mathbf{I} - \mathbf{M})^{-1}\mathbf{b}`$，当且仅当 $`\rho(\mathbf{M}) < 1`$ [[6]](https://doi.org/10.1007/978-3-642-05156-2) [[7]](https://doi.org/10.1137/1.9780898718003)。
2. **PageRank $`\ell_1`$ 压缩**：设 $`\mathbf{H}`$ 为列随机矩阵，阻尼因子 $`d \in [0, 1)`$，则 $`T_{\mathrm{PR}}(\mathbf{r}) = d\mathbf{H}\mathbf{r} + \frac{1-d}{n}\mathbf{1}`$ 是 $`(\Delta_n, \|\cdot\|_1)`$ 上的严格 $`d`$-压缩映射 [[8]](https://doi.org/10.1016/S0169-7552%2898%2900110-X) [[9]](https://doi.org/10.1515/9781400830329)。

**证明**

先证结论 1 必要性：若误差 $`\mathbf{e}_k = \mathbf{M}^k \mathbf{e}_0 \to \mathbf{0}`$ 对一切 $`\mathbf{e}_0`$ 成立，取任意特征对 $`(\lambda, \mathbf{v})`$ 令 $`\mathbf{e}_0 = \mathbf{v}`$，则 $`\lambda^k \mathbf{v} \to \mathbf{0}`$，必有 $`|\lambda| < 1`$，故 $`\rho(\mathbf{M}) < 1`$。

再证充分性：若 $`\rho(\mathbf{M}) < 1`$，取 $`\varepsilon = \frac{1 - \rho(\mathbf{M})}{2}`$。将 $`\mathbf{M}`$ 做舒尔三角化并用对角缩放阵压小非对角元 [[16]](https://doi.org/10.1017/CBO9781139020411)，可构造诱导范数 $`\|\cdot\|_*`$ 使 $`\|\mathbf{M}\|_* \le \rho(\mathbf{M}) + \varepsilon < 1`$。

同时特征值 1 不在谱中，$`\mathbf{I} - \mathbf{M}`$ 可逆（逆阵等于收敛的 Neumann 级数 $`\sum_{k=0}^\infty \mathbf{M}^k`$）。由定理 1 得线性映射在 $`(\mathbb{R}^n, \|\cdot\|_*)`$ 上唯一收敛，且由 Gelfand 公式 $`\rho(\mathbf{M}) = \lim_{k\to\infty} \|\mathbf{M}^k\|^{1/k}`$，渐近衰减率精确等于 $`\rho(\mathbf{M})`$。

再证结论 2：对任意 $`\mathbf{r} \in \Delta_n`$，$`T_{\mathrm{PR}}(\mathbf{r})`$ 非负且分量和为 $`d + (1 - d) = 1`$，故为闭单纯形自映射。由列随机性 $`\sum_i H_{ij} = 1`$：

$$
\|T_{\mathrm{PR}}(\mathbf{u}) - T_{\mathrm{PR}}(\mathbf{v})\|_1 = d \sum_{i=1}^n \left|\sum_{j=1}^n H_{ij}(u_j - v_j)\right| \le d \sum_{j=1}^n \left(\sum_{i=1}^n H_{ij}\right) |u_j - v_j| = d\, \|\mathbf{u} - \mathbf{v}\|_1
$$

因 $`d < 1`$，压缩性得证。证毕。

按 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) 将稀疏矩阵分裂为 $`\mathbf{A} = \mathbf{D} + \mathbf{L} + \mathbf{U}`$，Jacobi 迭代取 $`\mathbf{M}_J = -\mathbf{D}^{-1}(\mathbf{L} + \mathbf{U})`$（全旧值并行更新），Gauss-Seidel 取 $`\mathbf{M}_{GS} = -(\mathbf{D} + \mathbf{L})^{-1}\mathbf{U}`$（原地消费新值）。对三对角等对称正定一致性有序阵，Varga 证明 $`\rho(\mathbf{M}_{GS}) = \rho(\mathbf{M}_J)^2`$ [[6]](https://doi.org/10.1007/978-3-642-05156-2)，迭代步数直接减半。

### 3.4 定理 4：桥接强化学习——Bellman 期望与最优算子的 $`\ell_\infty`$ 压缩证明

吸收赵世钰《Mathematical Foundations of Reinforcement Learning》第 2–3 章与附录 C 的算子化讲法 [[2]](https://doi.org/10.1007/978-981-97-3944-8) [[3]](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning) 及 Puterman、Blackwell 的经典框架 [[10]](https://doi.org/10.1002/9780470316887) [[12]](https://doi.org/10.1214/aoms/1177700285)，下面把强化学习最核心的两类方程直接接入定理 1。

考虑有限状态集 $`\mathcal{S}`$（$`|\mathcal{S}| = n`$）、有限动作集 $`\mathcal{A}`$、有界奖励 $`r(s, a)`$、行随机转移概率 $`P(s' \mid s, a)`$ 与折现因子 $`\gamma \in [0, 1)`$。对给定平稳策略 $`\pi(a \mid s)`$，定义策略奖励向量 $`[\mathbf{r}_\pi]_s = \sum_a \pi(a\mid s) r(s, a)`$ 与行随机转移矩阵 $`[\mathbf{P}_\pi]_{s, s'} = \sum_a \pi(a\mid s) P(s'\mid s, a)`$，进而定义价值向量空间 $`\mathbb{R}^n`$ 上的两个算子：

$$
\mathcal{T}^\pi(\mathbf{v}) = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}, \qquad \bigl(\mathcal{T}^* \mathbf{v}\bigr)(s) = \max_{a \in \mathcal{A}} \left[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, v(s') \right]
$$

**定理 4（Bellman 算子的 $`\ell_\infty`$ 压缩与最优值唯一存在定理）**
当 $`\gamma \in [0, 1)`$ 时，在完备空间 $`(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)`$ 上 [[2]](https://doi.org/10.1007/978-981-97-3944-8) [[10]](https://doi.org/10.1002/9780470316887)：

1. **严格 $`\gamma`$-压缩**：对任意 $`\mathbf{u}, \mathbf{v} \in \mathbb{R}^{|\mathcal{S}|}`$，$`\mathcal{T}^\pi`$ 与 $`\mathcal{T}^*`$ 均满足压缩界。
   - 即 $`\|\mathcal{T}^\pi(\mathbf{u}) - \mathcal{T}^\pi(\mathbf{v})\|_\infty \le \gamma \|\mathbf{u} - \mathbf{v}\|_\infty`$ 与 $`\|\mathcal{T}^*(\mathbf{u}) - \mathcal{T}^*(\mathbf{v})\|_\infty \le \gamma \|\mathbf{u} - \mathbf{v}\|_\infty`$。
2. **存在唯一与值迭代收敛**：$`\mathcal{T}^\pi`$ 有唯一不动点 $`\mathbf{v}_\pi = (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}\mathbf{r}_\pi`$，$`\mathcal{T}^*`$ 有唯一不动点 $`\mathbf{v}^*`$。
   - 任意初值 $`\mathbf{v}^{(0)}`$ 出发的值迭代 $`\mathbf{v}^{(k+1)} = \mathcal{T}^*(\mathbf{v}^{(k)})`$ 满足 $`\|\mathbf{v}^{(k)} - \mathbf{v}^*\|_\infty \le \gamma^k \|\mathbf{v}^{(0)} - \mathbf{v}^*\|_\infty`$。
3. **单调性与贪心最优策略**：两算子逐分量保序单调（$`\mathbf{u} \le \mathbf{v} \implies \mathcal{T}^* \mathbf{u} \le \mathcal{T}^* \mathbf{v}`$）；由 $`\mathbf{v}^*`$ 提取的贪心策略 $`\pi^*`$ 满足 $`\mathbf{v}_{\pi^*} = \mathbf{v}^* \ge \mathbf{v}_\pi`$。

**证明**

对线性算子 $`\mathcal{T}^\pi`$，因 $`\mathbf{P}_\pi`$ 非负且行和恒为 1，有 $`\|\mathbf{P}_\pi\|_\infty = 1`$，立得 $`\|\mathcal{T}^\pi(\mathbf{u}) - \mathcal{T}^\pi(\mathbf{v})\|_\infty = \gamma \|\mathbf{P}_\pi(\mathbf{u} - \mathbf{v})\|_\infty \le \gamma \|\mathbf{u} - \mathbf{v}\|_\infty`$。

由此同时推知 $`\rho(\gamma\mathbf{P}_\pi) \le \gamma < 1`$，故 $`\mathbf{I} - \gamma\mathbf{P}_\pi`$ 必可逆。

对非线性算子 $`\mathcal{T}^*`$，先证 $`\max`$ 非扩张引理：$`|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|`$。不妨设 $`\max_a f(a) \ge \max_a g(a)`$ 并取 $`a_f^* = \arg\max_a f(a)`$，则 $`0 \le \max_a f(a) - \max_a g(a) = f(a_f^*) - \max_a g(a) \le f(a_f^*) - g(a_f^*) \le \max_a |f(a) - g(a)|`$，对称情形同理。

固定任意状态 $`s`$，记 $`f_s(a) = r(s, a) + \gamma \sum_{s'} P(s'\mid s, a) u(s')`$ 与 $`g_s(a) = r(s, a) + \gamma \sum_{s'} P(s'\mid s, a) v(s')`$。应用引理消去 $`r(s, a)`$，再结合行随机性 $`\sum_{s'} P(s'\mid s, a) = 1`$：

$$
\begin{aligned}
\bigl|(\mathcal{T}^* \mathbf{u})(s) - (\mathcal{T}^* \mathbf{v})(s)\bigr| &\le \max_{a \in \mathcal{A}} \left|\gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\,\bigl(u(s') - v(s')\bigr)\right| \\
&\le \gamma \max_{a \in \mathcal{A}} \left(\sum_{s' \in \mathcal{S}} P(s' \mid s, a)\right) \|\mathbf{u} - \mathbf{v}\|_\infty = \gamma\, \|\mathbf{u} - \mathbf{v}\|_\infty
\end{aligned}
$$

对左端关于全部状态 $`s`$ 取最大值，得 $`\|\mathcal{T}^*(\mathbf{u}) - \mathcal{T}^*(\mathbf{v})\|_\infty \le \gamma \|\mathbf{u} - \mathbf{v}\|_\infty`$。套用定理 1 即证结论 1 与 2。

最后证结论 3：由概率非负与 $`\gamma \ge 0`$ 直接得保序单调性。对贪心策略 $`\pi^*`$，定义即给出 $`\mathcal{T}^{\pi^*}(\mathbf{v}^*) = \mathcal{T}^*(\mathbf{v}^*) = \mathbf{v}^*`$，故 $`\mathbf{v}_{\pi^*} = \mathbf{v}^*`$。对任意策略 $`\pi`$，每步有 $`\mathcal{T}^\pi(\mathbf{v}) \le \mathcal{T}^*(\mathbf{v})`$，从 $`\mathbf{v}^*`$ 起反复施加单调算子 $`\mathcal{T}^\pi`$：

$$
\mathbf{v}^* = \mathcal{T}^*(\mathbf{v}^*) \ge \mathcal{T}^\pi(\mathbf{v}^*) \ge (\mathcal{T}^\pi)^2(\mathbf{v}^*) \ge \cdots \ge \lim_{k\to\infty} (\mathcal{T}^\pi)^k(\mathbf{v}^*) = \mathbf{v}_\pi
$$

由此确证不存在任何策略在任一状态上超越 $`\mathbf{v}^*`$ [[2]](https://doi.org/10.1007/978-981-97-3944-8) [[12]](https://doi.org/10.1214/aoms/1177700285)。证毕。

这一推导直接回答了第 1.3 节的问题：贝尔曼最优方程既无循环论证，也不惧任意初值，完整的值迭代与策略迭代算法族将在 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 继续展开。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下五组实验全部使用 Python 标准库（零第三方依赖）复算，逐项核对误差界紧度与理论边界。

### 4.1 实验一：一维映射对比、后验界紧度与牛顿法二次收敛

取 $`f_1(x) = \cos(x)`$（在 $`[0, 1]`$ 上全局压缩率 $`\gamma = \sin(1) \approx 0.841471`$，不动点处斜率 $`\sin(x^*) \approx 0.673612`$）从 $`x_0 = 0.0`$ 迭代 30 步，同步对比线性收缩 $`g_1(x) = 0.6x + 0.4`$、线性发散 $`f_2(x) = 1.2x - 0.2`$（$`x_0 = 1.05`$）与牛顿法求 $`\sqrt{2}`$（$`T_N(x) = \frac{1}{2}(x + 2/x),\; x_0 = 2.0`$）：

```python
import math

def verify_1d_and_newton():
    x_star = 0.5
    for _ in range(120):
        x_star = math.cos(x_star)
    gamma = math.sin(1.0)
    x_prev, x_curr = 0.0, math.cos(0.0)
    d10 = abs(x_curr - x_prev)
    for k in range(1, 31):
        err = abs(x_curr - x_star)
        post = (gamma / (1.0 - gamma)) * abs(x_curr - x_prev)
        prior = (gamma**k / (1.0 - gamma)) * d10
        assert err <= post <= prior + 1e-15
        x_prev, x_curr = x_curr, math.cos(x_curr)
```

实测数据汇总如下：

| 轮数 $`k`$ | $`\cos(x)`$ 值 $`x_k`$ | 真实误差 $`\lvert x_k - x^*\rvert`$ | 后验界 $`\frac{\gamma}{1-\gamma}\lvert x_k - x_{k-1}\rvert`$ | 先验界 $`\frac{\gamma^k}{1-\gamma}\lvert x_1 - x_0\rvert`$ | 牛顿法 $`\sqrt{2}`$ 误差 |
|---|---|---|---|---|---|
| 1 | 1.000000 | 2.609e-01 | 5.308e+00 | 5.308e+00 | 8.579e-02 |
| 5 | 0.793480 | 5.440e-02 | 7.388e-01 | 2.661e+00 | 2.220e-16 |
| 10 | 0.731404 | 7.681e-03 | 1.009e-01 | 1.123e+00 | — |
| 15 | 0.740147 | 1.062e-03 | 1.402e-02 | 4.737e-01 | — |
| 20 | 0.738938 | 1.474e-04 | 1.943e-03 | 1.998e-01 | — |
| 30 | 0.739082 | 2.835e-06 | 3.738e-05 | 3.557e-02 | — |

两个数值特征尤为醒目：第一，$`k = 30`$ 时后验界（3.738e-05）比先验界（3.557e-02）紧出近 1,000 倍，因为先验界全程按最坏斜率 0.8415 累乘，后验界则吸收了迭代已落入更平缓局部区域的收益；第二，牛顿法仅 5 步就把误差从 5.858e-01 压到 2.220e-16（依次经历 8.579e-02、2.453e-03、2.124e-06、1.595e-12、2.220e-16），精准贴合二次收敛。相反，$`f_2(x) = 1.2x - 0.2`$ 从 1.05 出发 10 步即扩至 1.309587（误差扩大 6.192 倍）。

### 4.2 实验二：PageRank（$`d = 0.85`$）4 节点网络 40 步 $`\ell_1`$ 压缩实测

取 4 节点有向图（0→1,2；1→2；2→0；3→0,2），列随机转移阵为

$$
\mathbf{H} = \begin{pmatrix} 0 & 0 & 1 & 0.5 \\ 0.5 & 0 & 0 & 0 \\ 0.5 & 1 & 0 & 0.5 \\ 0 & 0 & 0 & 0 \end{pmatrix}
$$

阻尼因子 $`d = 0.85`$。高斯消元解 $`(\mathbf{I} - d\mathbf{H})\mathbf{r}^* = \frac{1-d}{4}\mathbf{1}`$ 得唯一平稳分布 $`\mathbf{r}^* = (0.379734,\; 0.198887,\; 0.383879,\; 0.037500)^\top`$（无入链的节点 3 恰获传送底薪 0.0375）。从单点初值 $`\mathbf{r}_0 = (1, 0, 0, 0)^\top`$ 出发（初始误差 1.240531，首步位移 1.925000）跑 40 步：

| 轮数 $`k`$ | 实测 $`\ell_1`$ 误差 | 理论包络 $`0.85^k e_0`$ | Banach 后验界 | Banach 先验界 |
|---|---|---|---|---|
| 1 | 6.845e-01 | 1.054e+00 | 1.091e+01 | 1.091e+01 |
| 5 | 8.932e-02 | 5.504e-01 | 1.424e+00 | 5.694e+00 |
| 10 | 4.954e-03 | 2.442e-01 | 7.895e-02 | 2.527e+00 |
| 15 | 4.233e-04 | 1.084e-01 | 4.379e-03 | 1.121e+00 |
| 20 | 4.696e-05 | 4.808e-02 | 4.858e-04 | 4.974e-01 |
| 30 | 1.875e-07 | 9.466e-03 | 2.989e-06 | 9.793e-02 |
| 40 | 1.777e-09 | 1.864e-03 | 1.839e-08 | 1.928e-02 |

全程满足实测误差 $`\le`$ 后验界 $`\le`$ 先验界，单步最大压缩比恰好触达 0.850000；从均匀初值 $`(0.25, 0.25, 0.25, 0.25)^\top`$ 出发 40 步后与单点轨迹差小于 $`10^{-9}`$。第 40 步时后验界（1.839e-08）仅比真实误差宽约 10 倍，而先验界（1.928e-02）宽出七个数量级，说明生产环境停机应依赖后验界。

### 4.3 实验三：Jacobi vs Gauss-Seidel 与非正规阵的先扬后抑

在 $`3 \times 3`$ 三对角对称正定系统（主对角 4、次对角 -1，右端项 $`(15, 10, 10)^\top`$，精确解 $`(4.910714,\; 4.642857,\; 3.660714)^\top`$）上实测：

- **Jacobi 迭代**：谱半径 $`\rho(\mathbf{M}_J) = \sqrt{2}/4 \approx 0.353553`$，零初值压破 $`10^{-8}`$ 需 20 步；
- **Gauss-Seidel 迭代**：谱半径精确等于 $`\rho(\mathbf{M}_{GS}) = 1/8 = 0.125000`$，同等精度仅需 11 步。

同时对第 2.4 节的非正规矩阵 $`\mathbf{M} = \begin{pmatrix} 0.5 & 4 \\ 0 & 0.5 \end{pmatrix}`$（$`\rho = 0.5`$），实测 $`\|\mathbf{M}^k\|_\infty`$ 在 $`k = 1, 2, 3, 5, 8, 12, 15`$ 依次为 4.5000、4.2500、3.1250、1.2813、0.2539、0.0237、0.0037，清晰呈现先扬后抑的瞬态抬升窗口。

### 4.4 实验四：4 状态 MDP 贝尔曼最优算子 $`\mathcal{T}^*`$（$`\gamma = 0.9`$）实测

构造 4 状态（$`s_0 \dots s_3`$）、2 动作（$`a_0`$ 稳健奖励 $`(1.0, 2.0, 3.0, 5.0)`$、$`a_1`$ 激进奖励 $`(0.5, 1.2, 4.0, 6.2)`$，其中 $`a_1`$ 在 $`s_3`$ 有 0.5 概率退回 $`s_0`$）的折现 MDP（$`\gamma = 0.9`$）：

```python
def bellman_optimality_step(v, P, R, gamma=0.9):
    return [
        max(
            R[a][s] + gamma * sum(P[a][s][sp] * v[sp] for sp in range(len(v)))
            for a in (0, 1)
        )
        for s in range(len(v))
    ]
```

两项验算全部通过：第一，在 $`[-50, 50]^4`$ 随机抽取 1,000 对向量，实测最大压缩比对 $`\mathcal{T}^*`$ 为 0.898521、对均匀策略算子 $`\mathcal{T}^\pi`$ 为 0.896571，无一越过理论上限 0.9；第二，令 $`\mathbf{v}^{(0)} = (0, 0, 0, 0)^\top`$、$`\mathbf{u}^{(0)} = (10, -5, 8, -2)^\top`$（初始两轨迹间距 10.0，零初值距真解 40.665669），跑 50 步如下表与图 fig-05：

| 轮数 $`k`$ | 双轨迹距 $`\lVert\mathbf{u}^{(k)} - \mathbf{v}^{(k)}\rVert_\infty`$ | 上界 $`10 \times 0.9^k`$ | 零初值误差 $`\lVert\mathbf{v}^{(k)} - \mathbf{v}^*\rVert_\infty`$ | 上界 $`0.9^k d_0`$ |
|---|---|---|---|---|
| 0 | 1.000e+01 | 1.000e+01 | 4.067e+01 | 4.067e+01 |
| 1 | 4.140e+00 | 9.000e+00 | 3.611e+01 | 3.660e+01 |
| 5 | 2.221e+00 | 5.905e+00 | 2.287e+01 | 2.401e+01 |
| 10 | 1.304e+00 | 3.487e+00 | 1.350e+01 | 1.418e+01 |
| 20 | 4.546e-01 | 1.216e+00 | 4.708e+00 | 4.944e+00 |
| 30 | 1.585e-01 | 4.239e-01 | 1.641e+00 | 1.724e+00 |
| 40 | 5.527e-02 | 1.478e-01 | 5.723e-01 | 6.011e-01 |
| 50 | 1.927e-02 | 5.154e-02 | 1.996e-01 | 2.096e-01 |

![Bellman 与 PageRank 实测误差全程压在 γ^k 理论包络下](assets/09-fixed-points-and-contraction-mapping/fig-05.svg)

图 fig-05 凸显两类算子的衰减差异：Bellman 零初值误差紧贴红虚线 $`0.9^k`$ 下滑（转移阵行和恒 1 使常数偏移恰好按 0.9 收缩），而 PageRank 差向量分量和为零，由更小的次主特征值主导而远快于 $`0.85^k`$。

最终唯一最优值为 $`\mathbf{v}^* = (35.759135,\; 37.349913,\; 40.107257,\; 40.665669)^\top`$（高于均匀策略的 $`(33.062905,\; 35.211747,\; 37.639033,\; 38.496895)^\top`$），最优策略为 $`\pi^* = (a_1, a_1, a_1, a_0)`$——在 $`s_3`$ 自动放弃高即时奖励 6.2 改选稳健动作 $`a_0`$ 以免被打回起点。

### 4.5 实验五：非完备空间反例——有理数域 $`\mathbb{Q}`$ 里的柯西列

在非完备子集 $`\mathcal{X} = \{q \in \mathbb{Q} : 1 \le q \le 2\}`$ 上定义 $`T(x) = \frac{1}{2}(x + 2/x)`$。区间内处处满足 $`|T'(x)| \le \frac{1}{2}`$ 且映回自身。用 Python `fractions.Fraction` 从 $`x_0 = 2/1`$ 精确迭代 5 步：

| 轮数 $`k`$ | 精确分数 $`p_k / q_k`$ | 精确残差 $`x_k^2 - 2`$ | 距 $`\sqrt{2}`$ 真实误差 |
|---|---|---|---|
| 0 | 2 / 1 | 2 / 1 | 5.858e-01 |
| 1 | 3 / 2 | 1 / 4 | 8.579e-02 |
| 2 | 17 / 12 | 1 / 144 | 2.453e-03 |
| 3 | 577 / 408 | 1 / 166464 | 2.124e-06 |
| 4 | 665857 / 470832 | 1 / 221682772224 | 1.595e-12 |
| 5 | 886731088897 / 627013566048 | 1 / 393146012008229658338304 | 8.993e-25 |

步距 $`|x_5 - x_4| = 1.595 \times 10^{-12}`$，序列无疑是紧致柯西列，且自 $`k \ge 1`$ 起每项恰满足 Pell 方程 $`p_k^2 - 2 q_k^2 = 1`$ 因而 $`x_k^2 - 2 > 0`$；因 $`\sqrt{2} \notin \mathbb{Q}`$，空间内根本没有不动点。工程中忘记投影回闭约束域、把开区间端点设为目标，或低精度网格离散化产生最小周期震荡（见 [MATH-14](./14-floating-point-precision-and-numerical-stability.md)），正是完备性缺口的现实投影。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】Banach (1922) 到 Shiyu Zhao (2025)：百年统一的收敛骨架

1922 年，Stefan Banach 在博士论文发表稿中，为统一求解积分方程与微分方程存在唯一性问题，首次把压缩映射抽象为不依赖维度和微积分的度量空间公理定理 [[1]](https://doi.org/10.4064/fm-3-1-133-181)。随后 Bellman（1957）建立动态规划 [[11]](https://books.google.com/books?id=fyVtp3EMxasC)，Blackwell（1965）与 Puterman（1994）系统地用 Banach 定理夯实了折现 MDP 理论 [[12]](https://doi.org/10.1214/aoms/1177700285) [[10]](https://doi.org/10.1002/9780470316887)。

赵世钰在 2025 年 Springer 教材《Mathematical Foundations of Reinforcement Learning》第 3 章 3.3.3 节与附录 C 中，将值迭代直接界定为对贝尔曼最优算子 $`\mathcal{T}^*`$ 执行 Banach 迭代的必然推论 [[2]](https://doi.org/10.1007/978-981-97-3944-8) [[3]](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)，使有模型动态规划与后续含噪 TD 学习被归入同一条不动点主线。

### 5.2 【公开案例】PageRank 阻尼因子 0.85 的谱边界权衡

Brin 与 Page（1998）在早期 Google 架构论文中采用阻尼因子 $`d = 0.85`$ [[8]](https://doi.org/10.1016/S0169-7552%2898%2900110-X)。Langville 与 Meyer（2006）对谷歌矩阵 $`\mathbf{G} = d\mathbf{S} + (1 - d)\frac{1}{n}\mathbf{1}\mathbf{1}^\top`$ 的谱分析揭示了其严格数学作用：最大特征值精确为 1，次主特征值模长满足 $`|\lambda_2(\mathbf{G})| \le d`$ [[9]](https://doi.org/10.1515/9781400830329)。

因此 $`d`$ 同时控制两端的拉锯：$`d`$ 越接近 1，网页链接结构保真度越高，但达到 $`10^{-6}`$ 相对精度所需迭代轮数从 $`d = 0.85`$ 时的约 86 步拉长到 $`d = 0.99`$ 时的约 1,375 步，条件数也按 $`1/(1 - d)`$ 同步恶化。0.85 由此成为信号保真度与 Banach 压缩步数之间的精确平衡点。

### 5.3 【公开案例】深度平衡模型 DEQ 与单调算子平衡网络 MON

传统 $`L`$ 层深度网络反向传播需缓存全部中间激活，显存开销为 $`O(L)`$。Bai、Kolter 与 Koltun（NeurIPS 2019）提出深度平衡模型（DEQ）[[13]](https://arxiv.org/abs/1909.01377)，直接将权重共享的无限深度前向过程等价为求解不动点方程 $`\mathbf{z}^* = f_{\boldsymbol{\theta}}(\mathbf{z}^*, \mathbf{x})`$，前向由拟牛顿或 Anderson 加速求根器完成，反向则对不动点恒等式求隐函数微分：

$$
\frac{\partial \mathcal{L}}{\partial \boldsymbol{\theta}} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^*} \left(\mathbf{I} - \frac{\partial f_{\boldsymbol{\theta}}(\mathbf{z}^*, \mathbf{x})}{\partial \mathbf{z}^*}\right)^{-1} \frac{\partial f_{\boldsymbol{\theta}}(\mathbf{z}^*, \mathbf{x})}{\partial \boldsymbol{\theta}}
$$

反向传播化为解另一个线性不动点方程，从而以 $`O(1)`$ 常数显存模拟无限深度。但自由参数化的 $`f_{\boldsymbol{\theta}}`$ 在训练中常出现雅可比谱半径逼近或越过 1，导致求根不收敛或解不唯一。针对这一失稳问题，Winston 与 Kolter（NeurIPS 2020）提出单调算子平衡网络（MON）[[14]](https://arxiv.org/abs/2006.08591)，从权重参数化层面强制构造强单调算子，结构化锁死了平衡点的全局存在唯一性与算子分裂迭代的必然收敛。

### 5.4 【示意】微服务容量均衡器的循环依赖震荡

以下为按机制构造的示意算例。设 3 区域容量调度器每分钟按线性反馈 $`\mathbf{x}_{k+1} = \mathbf{M}\mathbf{x}_k + \mathbf{b}`$ 调整各区预留缓冲，每区按权重 0.6 吸收另两区过载信号：

$$
\mathbf{M} = \begin{pmatrix} 0 & -0.6 & -0.6 \\ -0.6 & 0 & -0.6 \\ -0.6 & -0.6 & 0 \end{pmatrix}
$$

单看每个元素绝对值 0.6 都小于 1，团队容易误以为稳定；但全 1 向量满足 $`\mathbf{M}\mathbf{1} = -1.2\,\mathbf{1}`$，谱半径 $`\rho(\mathbf{M}) = 1.2 > 1`$，扰动按 $`(-1.2)^k`$ 剧烈交替震荡。

引入欠松弛阻尼算子 $`T_\omega(\mathbf{x}) = (1 - \omega)\mathbf{x} + \omega(\mathbf{M}\mathbf{x} + \mathbf{b})`$ 后，不动点完全不变，而特征值从 $`\{-1.2, 0.6, 0.6\}`$ 变为 $`1 - \omega + \omega\lambda`$；取 $`\omega = 0.5`$ 即得新特征值 $`\{-0.1, 0.8, 0.8\}`$，谱半径压回 0.8，系统在不改稳态目标的前提下恢复收敛。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

仿照《Mathematical Foundations of Reinforcement Learning》的章末 Q&A 传统 [[2]](https://doi.org/10.1007/978-981-97-3944-8)，以下澄清五个高频直觉误区。

### Q1：满足 $`d(T(x), T(y)) < d(x, y)`$（每步都在拉近），是否必然存在不动点？

不一定。缺少统一常数 $`\gamma < 1`$ 时，无界完备空间上的 $`T(x) = \ln(1 + e^x)`$ 处处缩短距离却无解。不过只要不动点恰好存在，唯一性仍成立；若将定义域收紧为紧致度量空间（如 $`\mathbb{R}^n`$ 有界闭集），则严格收缩即可保证存在唯一解（Edelstein 定理）。

### Q2：既然 $`\|\mathbf{M}\|_2 > 1`$ 也可能收敛，平时计算矩阵范数还有何用？

$`\|\mathbf{M}\| < 1`$ 是充分条件，$`\rho(\mathbf{M}) < 1`$ 才是充要条件。计算 $`\|\mathbf{M}\|_1`$（最大列和）或 $`\|\mathbf{M}\|_\infty`$（最大行和）只需线性扫描矩阵，远快于求特征值；一旦低成本范数已经小于 1，即可立即确认收敛且单步严格下降；只有当常见范数不小于 1 时，才需进一步检查谱半径以免误杀非正规收敛阵。

### Q3：为什么 Bellman 算子选用 $`\ell_\infty`$ 范数而不是常见的欧几里得 $`\ell_2`$ 范数？

原因有二：其一，行随机转移阵天然满足 $`\|\mathbf{P}_\pi\|_\infty = 1`$，但在 $`\ell_2`$ 下非对称转移阵的奇异值可能高达 $`\sqrt{n}`$，导致 $`\gamma \|\mathbf{P}_\pi\|_2 > 1`$；其二，$`\mathcal{T}^*`$ 含逐状态 $`\max_a`$，与 $`\ell_\infty`$ 的「全状态取最大」在代数上直接兼容。这也预示了 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 的「致命三要素」：把 $`\ell_\infty`$ 压缩的 Bellman 算子与 $`\ell_2`$ 正交投影的线性函数逼近复合后，整体未必仍是压缩。

### Q4：循环停机直接写 `norm(x_new - x_old) < tol` 安全吗？

当 $`\gamma`$ 接近 1 时极易早停。由后验误差界 $`d(x_k, x^*) \le \frac{\gamma}{1 - \gamma} d(x_k, x_{k-1})`$，在 $`\gamma = 0.99`$ 的 MDP 中放大系数高达 99，相邻步距压到 $`10^{-3}`$ 时真实误差仍可达 0.1。严谨写法应把缩放系数纳入判停条件：

$$
\|x_k - x_{k-1}\| < \frac{1 - \gamma}{\gamma}\, \varepsilon
$$

未知 $`\gamma`$ 时，可在线估算经验收缩比 $`\hat{\gamma}_k = \|x_k - x_{k-1}\| / \|x_{k-1} - x_{k-2}\|`$ 修正余量。

### Q5：如果只能拿到带随机噪声的采样估计 $`\tilde{T}(x_k)`$，压缩映射还管用吗？

这正是迈向 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 与 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 的关口。若直接覆写 $`x_{k+1} = \tilde{T}(x_k)`$，噪声不会衰减，迭代只能在稳态球内晃动。引入衰减步长做凸组合 $`x_{k+1} = (1 - \alpha_k) x_k + \alpha_k \tilde{T}(x_k)`$，只要底层 $`T`$ 保持压缩（或单调）且步长满足 $`\sum \alpha_k = \infty`$、$`\sum \alpha_k^2 < \infty`$，随机逼近仍以概率 1 收敛至同一不动点 $`x^*`$。

![迭代收敛诊断与加速选型：先查谱半径与完备性，再换算子](assets/09-fixed-points-and-contraction-mapping/fig-06.svg)

### 工程师迭代收敛评审自检表

| 检查项 | 核心验证问题 | 推荐动作 / 判据 |
|---|---|---|
| 1. 完备闭集自映射 | 迭代是否可能越出定义域或落入开区间边界？ | 显式投影、裁剪或检查概率单纯形归一化 |
| 2. 匹配范数选择 | 是否按矩阵结构选对了 $`\ell_1`$ / $`\ell_\infty`$ / 加权范数？ | 列随机查 $`\ell_1`$，行随机与 $`\max`$ 查 $`\ell_\infty`$ |
| 3. 谱半径复核 | 常见范数大于 1 时，是否确认了 $`\rho(\mathbf{M}) < 1`$？ | 检查特征值模长，勿因非正规阵首步抬头误判 |
| 4. 阻尼与松弛 | 谱半径逼近或超过 1 时，能否引入欠松弛？ | 改写为 $`(1-\omega)\mathbf{x} + \omega T(\mathbf{x})`$ 或加阻尼 $`d<1`$ |
| 5. 后验界停机 | 停机阈值是否乘入了 $`\frac{1-\gamma}{\gamma}`$ 缩放系数？ | 按 $`\lVert x_k - x_{k-1}\rVert < \frac{1-\gamma}{\gamma}\varepsilon`$ 判停 |
| 6. 数值精度极限 | 容差是否低于当前浮点格式机器精度？ | FP64 容差不低于 $`10^{-14}`$，FP32 不低于 $`10^{-6}`$ |
| 7. 加速路线匹配 | 线性收敛偏慢时，算子是否具备可微或策略结构？ | 光滑求根换牛顿 / Anderson 加速，Bellman 换策略迭代 |
| 8. 含噪场景切换 | 算子输出是否含蒙特卡洛采样噪声？ | 切入衰减步长 Robbins-Monro 更新，而非直接覆写 |

---

## 延伸阅读

- **前置稀疏与线性求解**：[MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md) 详述条件数与预处理共轭梯度，与本篇定理 3 互补。
- **离散负反馈控制与相位稳定性**：[MATH-26｜日常系统与算法工程｜反馈控制、时间序列与资源调度：EWMA、PID 阻尼、频域直觉与装箱优化](./26-feedback-control-timeseries-and-scheduling.md) 将本篇的欠松弛阻尼与谱半径收敛延伸至离散负反馈控制与相位稳定性。
- **前置凸优化步长界**：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) 的 $`\eta < 2/L`$ 阈值实质上即令梯度步映射成为 $`\ell_2`$ 压缩。
- **后继随机逼近与优化器**：[MATH-10｜优化与随机逼近｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md) 将不动点迭代推广至含噪求根。
- **后继动态规划与函数逼近**：[MATH-17｜决策与强化学习对齐｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md) 与 [MATH-19｜决策与强化学习对齐｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md) 展开 Bellman 算子在查表与函数逼近下的完整理论。

---

## 参考文献

[1] Stefan Banach. Sur les opérations dans les ensembles abstraits et leur application aux équations intégrales (1922) [https://doi.org/10.4064/fm-3-1-133-181](https://doi.org/10.4064/fm-3-1-133-181)

[2] Shiyu Zhao. Mathematical Foundations of Reinforcement Learning (2025) [https://doi.org/10.1007/978-981-97-3944-8](https://doi.org/10.1007/978-981-97-3944-8)

[3] Shiyu Zhao. Book-Mathematical-Foundation-of-Reinforcement-Learning (2025) [https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)

[4] Erwin Kreyszig. Introductory Functional Analysis with Applications (1978) [https://www.wiley.com/en-us/Introductory+Functional+Analysis+with+Applications-p-9780471504597](https://www.wiley.com/en-us/Introductory+Functional+Analysis+with+Applications-p-9780471504597)

[5] Walter Rudin. Principles of Mathematical Analysis, 3rd ed. (1976) [https://books.google.com/books?id=kwqzPAAACAAJ](https://books.google.com/books?id=kwqzPAAACAAJ)

[6] Richard S. Varga. Matrix Iterative Analysis, 2nd ed. (2000) [https://doi.org/10.1007/978-3-642-05156-2](https://doi.org/10.1007/978-3-642-05156-2)

[7] Yousef Saad. Iterative Methods for Sparse Linear Systems, 2nd ed. (2003) [https://doi.org/10.1137/1.9780898718003](https://doi.org/10.1137/1.9780898718003)

[8] Sergey Brin & Lawrence Page. The anatomy of a large-scale hypertextual Web search engine (1998) [https://doi.org/10.1016/S0169-7552%2898%2900110-X](https://doi.org/10.1016/S0169-7552%2898%2900110-X)

[9] Amy N. Langville & Carl D. Meyer. Google's PageRank and Beyond: The Science of Search Engine Rankings (2006) [https://doi.org/10.1515/9781400830329](https://doi.org/10.1515/9781400830329)

[10] Martin L. Puterman. Markov Decision Processes: Discrete Stochastic Dynamic Programming (1994) [https://doi.org/10.1002/9780470316887](https://doi.org/10.1002/9780470316887)

[11] Richard Bellman. Dynamic Programming (1957) [https://books.google.com/books?id=fyVtp3EMxasC](https://books.google.com/books?id=fyVtp3EMxasC)

[12] David Blackwell. Discounted Dynamic Programming (1965) [https://doi.org/10.1214/aoms/1177700285](https://doi.org/10.1214/aoms/1177700285)

[13] Shaojie Bai, J. Zico Kolter & Vladlen Koltun. Deep Equilibrium Models (2019) [https://arxiv.org/abs/1909.01377](https://arxiv.org/abs/1909.01377)

[14] Ezra Winston & J. Zico Kolter. Monotone Operator Equilibrium Networks (2020) [https://arxiv.org/abs/2006.08591](https://arxiv.org/abs/2006.08591)

[15] Josef Stoer & Roland Bulirsch. Introduction to Numerical Analysis, 3rd ed. (2002) [https://doi.org/10.1007/978-0-387-21738-3](https://doi.org/10.1007/978-0-387-21738-3)

[16] Roger A. Horn & Charles R. Johnson. Matrix Analysis, 2nd ed. (2012) [https://doi.org/10.1017/CBO9781139020411](https://doi.org/10.1017/CBO9781139020411)

---

上一篇：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) · [目录](./README.md) · 下一篇：[MATH-10｜优化与随机逼近｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md)
