# MATH-05｜工程数学底座｜概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱

> 概率论在不确定性下给出度量信念更新、风险聚合与采样误差的严格尺度，而非对单次结果的确定预言；一旦工程系统进入并行扇出或幂律重尾区间，脱离前提套用平均值与正态直觉就会系统性失真。（数值复算见 `calc/05.py`）

## 核心结论

- **结论 1（基率决定后验下界）**：由贝叶斯定理 [[3]](https://doi.org/10.1098/rstl.1763.0053) [[5]](https://doi.org/10.1017/CBO9780511790423)，低基率事件下的告警精确率由假阳性率主导；先验 0.1%、灵敏度 99%、假阳性 1% 时单次阳性后验仅 9.016%，必须通过压低假阳性率或串联条件独立的二次验证（将后验拉升至 90.750%）破局 [[7]](https://doi.org/10.1145/357830.357849)。
- **结论 2（线性性免费，独立性昂贵）**：期望线性性 $`\mathbb{E}[\sum X_i] = \sum \mathbb{E}[X_i]`$ 完全不要求随机变量相互独立 [[4]](https://doi.org/10.1016/C2017-0-01324-1)，而方差求和受半正定协方差矩阵 $`\boldsymbol{\Sigma}`$ 的非对角项支配；零相关（$`\rho = 0`$）只排除线性关联，无法推导出统计独立。
- **结论 3（有限方差是高斯直觉的成立边界）**：切比雪夫不等式与经典中心极限定理均以二阶矩有限（$`\sigma^2 < \infty`$）为前提；一旦观测服从帕累托重尾且尾指数 $`\alpha \le 2`$，方差发散导致样本均值呈阶跃式剧烈跳动，单次极大值即可占据样本总和过半 [[9]](https://doi.org/10.1080/00107510500052444) [[10]](https://doi.org/10.1007/978-3-642-33483-2) [[11]](https://arxiv.org/abs/2001.10488)。
- **结论 4（并行扇出把尾部概率放大为极值）**：同步等待 $`N`$ 路独立叶子节点返回测量的是最大值 $`\max_{i \le N} T_i`$，命中慢尾的概率按 $`1 - (1 - p)^N`$ 攀升；单点 P99（$`p = 0.01`$）在 $`N = 100`$ 时放大到 63.40%，而在 P95 处触发双副本对冲请求可将单路慢尾压成 $`p^2`$，以约 2%–5% 额外流量换取数量级尾延迟收益 [[1]](https://doi.org/10.1145/2408776.2408794)。
- **结论 5（重要性采样用分布平移换方差缩减）**：常规蒙特卡洛误差按 $`O(1/\sqrt{n})`$ 衰减且维度无关 [[13]](https://doi.org/10.1080/01621459.1949.10483310)，但在稀有尾区极度低效；重要性采样改由提案 $`q(x)`$ 采样并乘似然比 $`p(x)/q(x)`$ 保持无偏 [[14]](https://doi.org/10.1287/opre.1.5.263)，在 $`P(Z>4)`$ 上将理论方差缩减近七千倍，但要求提案尾部覆盖目标尾部以防权重方差爆炸 [[15]](https://doi.org/10.1080/01621459.2000.10473909) [[16]](https://doi.org/10.1007/978-981-97-3944-8)。

本篇是全书六大核心维度中「不确定性与信息（Uncertainty & Information）」的起点。前两篇 [MATH-03](./03-linear-algebra-operators-and-svd.md) 与 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) 处理的是确定性向量空间与矩阵求解，本篇在此之上引入随机测度与协方差矩阵，把信念校准、尾风险放大与采样方差缩减纳入统一框架；本文建立的概率分布与贝叶斯工具将直接输送给 [MATH-06](./06-information-theory-entropy-and-kl.md) 的香农熵与 KL 散度、[MATH-15](./15-causal-inference-and-counterfactuals.md) 的因果混杂分析，而重要性采样与有效样本量（ESS）更是 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 无模型蒙特卡洛与 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 异策略强化学习的直接理论铺垫。

![先判尾部厚薄与方差是否有限，再选估计与采样器](assets/05-probability-bayes-and-heavy-tails/fig-01.svg)

---

## 第 1 章 · 动机与直觉：为什么工程系统总在概率直觉里翻车

确定性代码训练出的习惯，让人下意识用「单点典型值」代表整个系统：看性能先看平均耗时，看检测器先看召回率，估容量先算单机均值。进入高并发扇出、低基率异常和随机采样后，三个反直觉现象会反复把工程判断拉偏。

### 1.1 动机算例一：99% 检出率的告警，为什么九成以上都是误报

某监控链路负责捕获静默数据损坏或入侵事件，真实故障的自然发生率（基率）为 0.1%，即每 100,000 条流量里只有 100 条真故障。检测模型的离线指标看似优异：灵敏度 99%（真故障检出 99%），假阳性率 1%（正常流量误报 1%）。

值班工程师收到告警时容易以为真故障概率接近 99%。但拆开 100,000 条流量一算：100 条真故障抓住 99 条，99,900 条正常流量却按 1% 误报率喷出 999 条假告警。全部 1,098 条告警中，真故障只占 $`99 / 1098 \approx 9.02\%`$。直觉悄悄把 $`P(\text{告警} \mid \text{故障}) = 99\%`$ 当成了 $`P(\text{故障} \mid \text{告警}) = 9.02\%`$，忽略了正常样本比故障样本大了近千倍。

### 1.2 动机算例二：单节点 99% 达标，为何网关上线后一半以上请求超时

某聚合网关收到用户请求后，并行向 100 台独立叶子节点发起 RPC 查询，等待全部返回再汇总。单台节点看似很稳：绝大多数请求 10 ms 内返回，只有 1% 因垃圾回收停顿、刷盘或队列排队超过 1 秒（单节点 P99 = 1 秒）。

网关等待的是 100 路里最慢的那一台。只要各节点延迟近似独立，全部 100 路都躲开慢尾的概率仅为 $`0.99^{100} \approx 0.3660`$，高达 63.40% 的整单请求都会超过 1 秒 [[1]](https://doi.org/10.1145/2408776.2408794)。单机体面的 P99 在百路扇出下退化成了比中位数还差的常态。

### 1.3 动机算例三：理论均值相同，为什么换个分布就让监控均值反复跳变

假设两个接口的理论平均耗时均为 3.0 单位：接口 A 服从轻尾正态 $`\mathcal{N}(3.0, 1.0)`$，接口 B 服从帕累托重尾 $`\mathrm{Pareto}(x_m = 1.0, \alpha = 1.5)`$。工程师按每 100 条请求算一次窗口均值并设 3.5 为告警线。

接口 A 的百样本标准误仅 $`1.0 / \sqrt{100} = 0.1`$，绝大多数窗口落在 $`[2.8, 3.2]`$；接口 B 在第 4 章的固定种子实验里，前 100 条就撞出一条耗时 603.4 的极端请求，独吞整批总和的 65.32%，将均值直接推到 9.24。即便扩到 10,000 条，不同窗口均值仍在 2.69 到 4.57 间摇摆——因为 $`\alpha = 1.5`$ 的理论方差为无穷大，中心极限定理的收缩前提已经失效。

这三个工程困境共指同一条数学主线：用公理概率与贝叶斯厘清条件方向，用协方差矩阵约束多维波动，用矩存在性与极值分布划定统计量边界，再用重要性采样把有限预算精准投向尾部风险区。

---

## 第 2 章 · 形式化定义与矩阵/分布视角：从公理空间到协方差半正定性

### 2.1 Kolmogorov 概率空间、条件概率与全概率公式

1933 年，Andrey Kolmogorov 在《概率论基础》中以测度论确立了现代概率论的公理体系，使不确定性推理脱离了古典等可能性的狭隘框架 [[2]](https://doi.org/10.1007/978-3-642-49888-6)。一个概率空间由三元组 $`(\Omega, \mathcal{F}, P)`$ 构成：

- **样本空间 $`\Omega`$**：一次随机试验所有可能基本结果的集合；
- **事件域 $`\mathcal{F}`$**：由 $`\Omega`$ 的部分子集组成的 $`\sigma`$-代数（包含 $`\Omega`$，且对补集与可数并封闭），界定所有可被严格赋值的可测事件；
- **概率测度 $`P: \mathcal{F} \to [0, 1]`$**：满足三条公理：（1）非负性 $`P(A) \ge 0`$；（2）规范性 $`P(\Omega) = 1`$；（3）对两两互斥事件序列 $`\{A_i\}_{i=1}^\infty`$ 满足可数可加性 $`P\bigl(\bigcup_{i=1}^{\infty} A_i\bigr) = \sum_{i=1}^{\infty} P(A_i)`$。

从这三条公理可直接导出单调性（$`A \subseteq B \implies P(A) \le P(B)`$）与布尔并集上界（$`P\bigl(\bigcup_{i=1}^N A_i\bigr) \le \sum_{i=1}^N P(A_i)`$）：即便 $`N`$ 个故障事件存在未知相关性，只要单点出错概率为 $`p`$，总出错概率也绝不超过 $`Np`$。

当事件 $`B`$ 发生（$`P(B) > 0`$）时，样本空间收缩至 $`B`$，事件 $`A`$ 的归一化条件概率定义为

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

由对称性得乘法法则 $`P(A \cap B) = P(A \mid B)P(B) = P(B \mid A)P(A)`$。若互斥事件族 $`\{H_1, \dots, H_m\}`$ 划分 $`\Omega`$，则证据 $`E`$ 满足全概率公式：

$$
P(E) = \sum_{i=1}^{m} P(E \mid H_i)\, P(H_i)
$$

工程排障常混淆 $`P(A \mid B)`$ 与 $`P(B \mid A)`$：二者分子相同，分母却分别是 $`P(B)`$ 与 $`P(A)`$，两项相差几个量级时结果必然悬殊。

### 2.2 贝叶斯定理、几率更新与 Beta-Binomial 共轭族

合并乘法法则与全概率公式，即得 Thomas Bayes（1763）奠基、Richard Price 整理发表的贝叶斯定理 [[3]](https://doi.org/10.1098/rstl.1763.0053)：

$$
P(H_k \mid E) = \frac{P(E \mid H_k)\, P(H_k)}{\sum_{i=1}^{m} P(E \mid H_i)\, P(H_i)}
$$

在 E. T. Jaynes 的「扩展逻辑」视角下 [[5]](https://doi.org/10.1017/CBO9780511790423)，先验 $`P(H_k)`$ 编码观测前信念，似然 $`P(E \mid H_k)`$ 度量证据解释力，后验 $`P(H_k \mid E)`$ 则是校准后的信念。对二元假设 $`D`$（故障）与 $`\neg D`$（正常），记基率 $`\pi = P(D)`$、灵敏度 $`\mathrm{TPR} = P(+ \mid D)`$、假阳性率 $`\mathrm{FPR} = P(+ \mid \neg D)`$，告警精确率精确等于

$$
\mathrm{Precision} = P(D \mid +) = \frac{\pi \cdot \mathrm{TPR}}{\pi \cdot \mathrm{TPR} + (1 - \pi)\cdot \mathrm{FPR}} = \frac{1}{1 + \dfrac{1 - \pi}{\pi}\cdot \dfrac{\mathrm{FPR}}{\mathrm{TPR}}}
$$

低基率（$`\pi \ll 1`$）下，$`(1 - \pi)/\pi`$ 是巨大的惩罚因子，因此压低 $`\mathrm{FPR}`$ 比小幅拔高 $`\mathrm{TPR}`$ 有效得多。将其改写为几率（Odds）形式：

$$
\frac{P(D \mid E)}{P(\neg D \mid E)} = \frac{P(E \mid D)}{P(E \mid \neg D)} \cdot \frac{P(D)}{P(\neg D)}
$$

似然比 $`\mathrm{LR}(E) = P(E \mid D) / P(E \mid \neg D)`$ 把多轮条件独立证据融合变成连乘，且流式顺序更新与一次性批更新等价。

当未知概率 $`\theta \in (0, 1)`$ 连续取值时，选用 Beta 先验配二项似然可保持后验封闭在同一分布族内（Beta-Binomial 共轭对）[[6]](https://doi.org/10.1201/b16018)。先验密度为 $`p(\theta) = \frac{\Gamma(\alpha + \beta)}{\Gamma(\alpha)\Gamma(\beta)}\theta^{\alpha - 1}(1 - \theta)^{\beta - 1}`$，观测到 $`n`$ 次独立试验中 $`k`$ 次成功后，似然正比于 $`\theta^k(1 - \theta)^{n - k}`$，相乘立得后验 $`\mathrm{Beta}(\alpha + k,\; \beta + n - k)`$，后验均值与方差解析可得：

$$
\mathbb{E}[\theta \mid k, n] = \frac{\alpha + k}{\alpha + \beta + n} = \frac{\alpha + \beta}{\alpha + \beta + n}\cdot \frac{\alpha}{\alpha + \beta} + \frac{n}{\alpha + \beta + n}\cdot \frac{k}{n}, \qquad \mathrm{Var}(\theta \mid k, n) = \frac{(\alpha + k)(\beta + n - k)}{(\alpha + \beta + n)^2(\alpha + \beta + n + 1)}
$$

超参数 $`\alpha, \beta`$ 充当「伪计数」：小样本冷启动时后验被先验收缩拉住，避免极少样本诱发剧烈抖动；大样本后先验权重趋零，后验均值平滑收拢向样本频率 $`k/n`$ 且方差按 $`O(1/n)`$ 缩小。这一机制也将在 [MATH-16](./16-bandits-online-learning-and-regret.md) 中驱动 Thompson 采样。

![观测数据越多，Beta 后验越向真实频率收窄](assets/05-probability-bayes-and-heavy-tails/fig-02.svg)

图 fig-02 展示先验 $`\mathrm{Beta}(2, 18)`$（均值 0.100、标准差 0.0655）在观测 4/10 后更新为 $`\mathrm{Beta}(6, 24)`$（均值 0.200），观测 30/100 后收窄为 $`\mathrm{Beta}(32, 88)`$（均值 0.2667、标准差 0.0402）。

### 2.3 期望线性性：不依赖独立性的拆解利器

随机变量 $`X`$ 的期望定义为 $`\mathbb{E}[X] = \sum_x x P(X = x)`$ 或 $`\int_{-\infty}^{\infty} x f_X(x)\,dx`$（要求绝对收敛 $`\mathbb{E}[|X|] < \infty`$）。对任意常数 $`a_i`$ 与存在有限期望的变量 $`X_i`$，期望线性性

$$
\mathbb{E}\!\left[\sum_{i=1}^{n} a_i X_i\right] = \sum_{i=1}^{n} a_i\, \mathbb{E}[X_i]
$$

**完全不要求变量相互独立** [[4]](https://doi.org/10.1016/C2017-0-01324-1)：将积分拆入和式后，每一项对其余变量积分会自动边缘化回单变量边际分布，联合耦合在求和阶段消失。

把全局计数拆成指示变量 $`I_i \in \{0, 1\}`$ 之和能化繁为简。例如随机配对问题：将 $`n`$ 个任务随机洗牌派发给 $`n`$ 个槽位，各指示变量 $`I_i`$（第 $`i`$ 个任务落回原位）高度相关，但每个位置的边际命中概率均为 $`1/n`$，故期望固定点数恒为 $`\mathbb{E}[\sum_{i=1}^n I_i] = \sum_{i=1}^n \frac{1}{n} = 1`$。这一工具同样支撑快速排序期望复杂度分析，以及 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 中贝尔曼方程对轨迹回报期望的线性拆解。

### 2.4 方差、协方差矩阵半正定性与「相关性 ≠ 独立性」

二阶波动由方差 $`\mathrm{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2]`$ 与协方差 $`\mathrm{Cov}(X, Y) = \mathbb{E}[(X - \mathbb{E}[X])(Y - \mathbb{E}[Y])]`$ 刻画。不同于期望，方差求和必须保留全部交叉项：

$$
\mathrm{Var}\!\left(\sum_{i=1}^{n} X_i\right) = \sum_{i=1}^{n} \mathrm{Var}(X_i) + 2\sum_{1 \le i < j \le n} \mathrm{Cov}(X_i, X_j)
$$

对 $`d`$ 维随机向量 $`\mathbf{X}`$（均值 $`\boldsymbol{\mu}`$），其协方差矩阵定义为 $`\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top]`$（$`\Sigma_{ij} = \mathrm{Cov}(X_i, X_j)`$）。

承接 [MATH-03](./03-linear-algebra-operators-and-svd.md) 的谱分解视角，$`\boldsymbol{\Sigma}`$ 具备两条硬性质：实对称（$`\boldsymbol{\Sigma} = \boldsymbol{\Sigma}^\top`$，拥有正交主轴特征向量）与半正定性（PSD）——对任意投影方向 $`\mathbf{a} \in \mathbb{R}^d`$，

$$
\mathbf{a}^\top \boldsymbol{\Sigma} \mathbf{a} = \mathbb{E}\bigl[\bigl(\mathbf{a}^\top(\mathbf{X} - \boldsymbol{\mu})\bigr)^2\bigr] = \mathrm{Var}(\mathbf{a}^\top \mathbf{X}) \ge 0
$$

因此全部特征值 $`\lambda_i \ge 0`$、行列式 $`\det(\boldsymbol{\Sigma}) \ge 0`$。当 $`n`$ 台同构服务节点的负载方差均为 $`\sigma^2`$ 且两两共享正相关系数 $`\rho > 0`$ 时，取 $`\mathbf{a} = \frac{1}{n}\mathbf{1}`$ 得平均负载方差

$$
\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} + \frac{n - 1}{n}\rho\sigma^2 \xrightarrow{\;n \to \infty\;} \rho\sigma^2 > 0
$$

**正相关性会摧毁水平扩容的分散化收益**，均值波动卡死在底噪 $`\rho\sigma^2`$ 上。这正是跨可用区、跨电源平面去相关隔离的数学根因。

还须警惕「零相关等于独立」的误区：皮尔逊相关系数 $`\rho(X, Y) = \mathrm{Cov}(X, Y) / (\sigma_X\sigma_Y)`$ 仅度量线性关联。令 $`X \in \{-2, -1, 0, 1, 2\}`$ 等概率取值、$`Y = X^2`$，虽 $`Y`$ 由 $`X`$ 唯一确定，却因对称性使 $`\mathbb{E}[X] = \mathbb{E}[X^3] = 0`$，导致 $`\rho(X, Y) = 0`$。非线性依赖须交由 [MATH-06](./06-information-theory-entropy-and-kl.md) 的互信息 $`I(X; Y)`$ 捕获。

---

## 第 3 章 · 收敛性、稳定性与核心定理推导

理清基本公理与二阶矩阵结构后，本节深入四条决定工程成败的收敛与风险定理：有限方差如何支撑均值收敛、帕累托尾指数如何划定矩发散相变、扇出极值如何放大尾概率，以及重要性采样如何用似然比实现数千倍方差缩减。

### 3.1 大数定律、集中不等式与中心极限定理的有限方差边界

对任意均值 $`\mu`$、有限方差 $`\sigma^2 < \infty`$ 的随机变量 $`X`$，将马尔可夫不等式（$`Z \ge 0 \implies P(Z \ge t) \le \mathbb{E}[Z]/t`$）施加于 $`(X - \mu)^2`$，立得切比雪夫不等式：

$$
P\bigl(|X - \mu| \ge \epsilon\bigr) = P\bigl((X - \mu)^2 \ge \epsilon^2\bigr) \le \frac{\sigma^2}{\epsilon^2}
$$

**定理 1（弱大数定律，WLLN）**
设 $`X_1, \dots, X_n`$ 独立同分布（i.i.d.），均值 $`\mu`$、有限方差 $`\sigma^2 < \infty`$，样本均值 $`\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i`$。则对任意 $`\epsilon > 0`$，有 $`\lim_{n\to\infty} P(|\bar{X}_n - \mu| \ge \epsilon) = 0`$。

**证明**

由期望线性性得 $`\mathbb{E}[\bar{X}_n] = \mu`$；由独立性交叉协方差全零，故 $`\mathrm{Var}(\bar{X}_n) = \sigma^2 / n`$。对 $`\bar{X}_n`$ 施加切比雪夫不等式得

$$
P\bigl(|\bar{X}_n - \mu| \ge \epsilon\bigr) \le \frac{\sigma^2}{n\epsilon^2} \xrightarrow{\;n\to\infty\;} 0
$$

证毕。（Khinchin 与 Kolmogorov 进一步将大数定律放宽至仅需一阶绝对矩有限 $`\mathbb{E}[|X_1|] < \infty`$ [[4]](https://doi.org/10.1016/C2017-0-01324-1) [[16]](https://doi.org/10.1007/978-981-97-3944-8)，但失去有限方差后不再享有 $`O(1/\sqrt{n})`$ 速率；若变量有界于 $`[a, b]`$，Hoeffding 不等式将多项式尾界强化为指数集中 $`2\exp(-2n\epsilon^2/(b-a)^2)`$，该界将在 [MATH-16](./16-bandits-online-learning-and-regret.md) 直接导出 UCB1 置信半径。）

进一步刻画误差形态的是经典 Lindeberg-Lévy 中心极限定理（CLT）：在 i.i.d. 与**有限正方差** $`0 < \sigma^2 < \infty`$ 前提下，

$$
\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{\;d\;} \mathcal{N}(0, 1) \qquad (n \to \infty)
$$

从特征函数 $`\varphi_X(t) = \mathbb{E}[e^{itX}]`$ 看，二阶矩有限允许在原点写出展开 $`\varphi_{(X-\mu)/\sigma}(t/\sqrt{n}) = 1 - t^2/(2n) + o(1/n)`$，连乘 $`n`$ 次即趋向正态特征函数 $`e^{-t^2/2}`$。一旦二阶矩发散，该二次项不复存在，正态吸引域彻底破裂。

### 3.2 帕累托重尾分布：矩发散相变、对数正态与「单次大跳跃原则」

当右尾不再像高斯（$`e^{-x^2/2}`$）或指数分布（$`e^{-\lambda x}`$）那样指数衰减，而是按幂律拖尾时，系统进入重尾区间 [[8]](https://doi.org/10.1086/294632) [[9]](https://doi.org/10.1080/00107510500052444)。帕累托分布 $`\mathrm{Pareto}(x_m, \alpha)`$（$`x_m > 0, \alpha > 0`$）的生存函数与密度为

$$
P(X > x) = \left(\frac{x_m}{x}\right)^{\alpha}, \qquad f(x) = \frac{\alpha\, x_m^{\alpha}}{x^{\alpha + 1}} \qquad (x \ge x_m)
$$

取对数得 $`\ln P(X > x) = \alpha\ln x_m - \alpha\ln x`$，在双对数坐标下呈斜率 $`-\alpha`$ 的直线，这是实测识别幂律重尾的直接判据。对 $`k`$ 阶原矩积分立见相变门槛：

$$
\mathbb{E}[X^k] = \alpha\, x_m^{\alpha}\int_{x_m}^{\infty} x^{k - \alpha - 1}\,dx =
\begin{cases}
\dfrac{\alpha\, x_m^k}{\alpha - k}, & \alpha > k \\
+\infty, & \alpha \le k
\end{cases}
$$

按 $`k = 1, 2`$ 切分，帕累托族分为三段 [[9]](https://doi.org/10.1080/00107510500052444)：$`\alpha > 2`$ 时均值与方差皆有限，但逼近 2 时高阶矩发散、正态收敛极慢 [[11]](https://arxiv.org/abs/2001.10488)；$`1 < \alpha \le 2`$ 时均值有限而方差无穷（如 $`x_m = 1, \alpha = 1.5`$ 均值精确为 3.0，方差发散），经典 CLT 失效，样本均值偏差仅按 $`O(n^{1/\alpha - 1})`$ 缓慢衰减，经该尺度标准化后收敛于重尾 $`\alpha`$-稳定分布 [[8]](https://doi.org/10.1086/294632)。

当 $`\alpha \le 1`$ 时连均值都发散，样本均值永不收敛。介于二者之间的对数正态分布（$`\ln X \sim \mathcal{N}(\mu, \sigma^2)`$）虽各阶矩有限，但大 $`\sigma`$ 下高阶矩按 $`e^{k^2\sigma^2/2}`$ 剧增，在有限样本内同属次指数族。

Embrechts 等人将次指数重尾的核心机理凝练为「单次大跳跃原则」[[10]](https://doi.org/10.1007/978-3-642-33483-2)：独立同分布次指数变量的和越过极大阈值 $`x`$ 的概率，渐近等价于单个最大值越过该阈值的概率：

$$
\lim_{x \to \infty} \frac{P(X_1 + \dots + X_n > x)}{P\bigl(\max(X_1, \dots, X_n) > x\bigr)} = 1
$$

![同均值下帕累托尾部幂律衰减，极端值概率远超高斯](assets/05-probability-bayes-and-heavy-tails/fig-03.svg)

图 fig-03 将理论均值同为 3.0 的轻尾高斯 $`\mathcal{N}(3.0, 1.0)`$ 与重尾帕累托 $`\mathrm{Pareto}(1.0, 1.5)`$ 叠在同一坐标系下：在均值右移 $`3\sigma`$ 的 $`x = 6`$ 之外，高斯右尾仅 0.135%，帕累托斜线区仍保有 $`6^{-1.5} = 6.804\%`$（超过高斯 50 倍）。

### 3.3 并行扇出尾部放大定理与对冲请求的平方降尾机制

即便单机延迟尚未落入无穷方差区，分布式「扇出-汇聚」同步调用也会借由极值分布把微小尾概率放大成系统故障。

**定理 2（并行扇出极值放大与独立对冲降尾）**
设聚合请求同步扇出至 $`N`$ 个响应时间独立同分布的叶子节点 $`T_1, \dots, T_N`$，单点超阈值 $`L`$ 的尾概率为 $`p = P(T_i > L)`$，端到端延迟为 $`T_{\text{total}} = \max_{1 \le i \le N} T_i`$。则：
1. 整单超阈值的精确概率与单机反推预算分别为

$$
P(T_{\text{total}} > L) = 1 - (1 - p)^N \approx 1 - e^{-N p}, \qquad p \le 1 - (1 - P_{\text{target}})^{1/N} \approx \frac{P_{\text{target}}}{N}
$$

2. 若对每路查询实施独立副本延迟对冲（主请求超过 $`d \ll L`$ 未返时发第二路查询，取 $`T_i^{\text{hedge}} = \min(T_{i,1},\; d + T_{i,2})`$），则单路慢尾概率受控于

$$
P\bigl(T_i^{\text{hedge}} > L\bigr) = P(T_{i,1} > L)\cdot P(T_{i,2} > L - d) \approx p^2
$$

整单慢尾随之压低至 $`1 - (1 - p^2)^N \approx Np^2`$，而额外冗余流量比例锁定在 $`P(T_{i,1} > d)`$。

**证明**

最大值不超 $`L`$ 等价于全部 $`N`$ 路均不超 $`L`$，由独立性得 $`P(T_{\text{total}} \le L) = (1 - p)^N`$，取补集并利用 $`\ln(1 - p) = -p + O(p^2)`$ 得第一式及反推预算（如 $`N = 100`$ 扇出下保整单 P99 需单点 $`p \le 1 - 0.99^{1/100} \approx 1.005 \times 10^{-4}`$）。对第二式，$`\min(T_{i,1}, d + T_{i,2}) > L`$ 当且仅当两路同时超过阈值，独立副本下联合概率直接拆成乘积；当 $`d`$ 取在单节点 P95（如十几毫秒，远小于秒级 $`L`$）时，额外流量约 5%，单路慢尾则平方压缩为近似 $`p^2`$。证毕。

![扇出到百台节点时，单点 P99 被放大到 63.4%](assets/05-probability-bayes-and-heavy-tails/fig-04.svg)

图 fig-04 标出了三条曲线的分化：在 $`N = 100`$ 处，单点 P99（红线，$`p = 1\%`$）放大到 63.4%，单点 P999（蓝线）在 $`N = 500`$ 时仍达 39.4%；启用独立双副本对冲（绿虚线，$`p^2 = 0.01\%`$）后，$`N = 100`$ 的整单慢尾压回 0.995%。需注意该结论依赖副本故障独立——若慢尾源自共享数据库锁或网络拥塞，盲目对冲反而放大重试风暴。

### 3.4 蒙特卡洛积分与重要性采样：从 $`O(1/\sqrt{n})`$ 到方差缩减

高维随机积分里，常规网格求积随维度按 $`m^d`$ 指数爆炸。Metropolis 与 Ulam（1949）确立的蒙特卡洛方法 [[13]](https://doi.org/10.1080/01621459.1949.10483310) 用独立样本均值 $`\hat{I}_n = \frac{1}{n}\sum_{i=1}^n f(X_i)`$ 估计 $`I = \mathbb{E}_p[f(X)]`$，只要方差 $`\sigma_f^2 < \infty`$，标准误 $`\mathrm{SE}(\hat{I}_n) = \sigma_f/\sqrt{n}`$ 与维度 $`d`$ 无关。

但估计稀有事件概率 $`p = \mathbb{E}[\mathbf{1}_A(X)]`$ 时，相对标准误 $`\sqrt{p(1 - p)/n} / p \approx 1/\sqrt{np}`$ 居高不下（$`p \approx 3.17 \times 10^{-5}, n = 10,000`$ 时相对误差高达 178%）。

Kahn 与 Marshall（1953）提出的重要性采样 [[14]](https://doi.org/10.1287/opre.1.5.263) 改从对准关键尾区的提案分布 $`q(x)`$ 抽样，再乘似然比权重 $`w(x) = p(x)/q(x)`$ 保持无偏：

**定理 3（重要性采样的无偏性、方差公式与尾部覆盖边界）**
设支集覆盖条件成立（凡 $`f(x)p(x) \neq 0`$ 处必有 $`q(x) > 0`$），由 $`X_i \stackrel{\text{i.i.d.}}{\sim} q`$ 构造 $`\hat{I}_n^{\mathrm{IS}} = \frac{1}{n}\sum_{i=1}^n f(X_i)\frac{p(X_i)}{q(X_i)}`$。则：
1. **无偏与方差**：$`\mathbb{E}_q[\hat{I}_n^{\mathrm{IS}}] = I`$，且

$$
\mathrm{Var}_q\bigl(\hat{I}_n^{\mathrm{IS}}\bigr) = \frac{1}{n}\left(\int \frac{f(x)^2 p(x)^2}{q(x)}\,dx - I^2\right)
$$

2. **最优提案与轻尾发散**：当 $`f(x) \ge 0`$ 时，$`q^*(x) = f(x)p(x)/I`$ 使方差严格为 0；反之若 $`q`$ 尾部比 $`p`$ 更轻，则积分 $`\int f^2 (p^2/q)\,dx = +\infty`$，方差无穷大 [[15]](https://doi.org/10.1080/01621459.2000.10473909)。

**证明**

由测度替换直接得 $`\mathbb{E}_q[f(X)p(X)/q(X)] = \int f(x)p(x)\,dx = I`$；二阶矩减期望平方并除以 $`n`$ 得方差公式。由柯西-施瓦茨不等式 $`\bigl(\int f^2 p^2/q\,dx\bigr)\bigl(\int q\,dx\bigr) \ge \bigl(\int |f|p\,dx\bigr)^2`$，当 $`q \propto |f|p`$ 时取等号。

对于零均值正态 $`p = \mathcal{N}(0, \sigma_p^2)`$ 与提案 $`q = \mathcal{N}(0, \sigma_q^2)`$，纯权重二阶矩积分 $`\int \exp(-x^2(\sigma_p^{-2} - (2\sigma_q^2)^{-1}))\,dx`$ 收敛当且仅当 $`\sigma_q > \sigma_p/\sqrt{2}`$——提案标准差稍瘦于目标的 0.707 倍，权重方差立刻发散。证毕。

若 $`p, q`$ 的归一化常数不可算，可用自归一化重要性采样 $`\hat{I}_n^{\mathrm{SNIS}} = \frac{\sum \tilde{w}_i f(X_i)}{\sum \tilde{w}_i}`$（带 $`O(1/n)`$ 渐近消逝偏差）[[15]](https://doi.org/10.1080/01621459.2000.10473909)。工程上用 Kish 有效样本量监控权重退化：

$$
\mathrm{ESS} = \frac{\left(\sum_{i=1}^{n} w_i\right)^2}{\sum_{i=1}^{n} w_i^2} \in [1, n]
$$

对全空间高斯平移 $`p = \mathcal{N}(0, 1), q = \mathcal{N}(\mu, 1)`$，解析可得 $`\mathrm{ESS}/n \approx e^{-\mu^2}`$。这一指数衰减定律直接为 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 无模型蒙特卡洛与 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 异策略强化学习（用行为策略 $`\beta`$ 采样并乘比率 $`\pi/\beta`$）埋下伏笔 [[16]](https://doi.org/10.1007/978-981-97-3944-8)。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下五组实验全部使用纯 Python 标准库（`math`、`random`、`statistics`）编写，零第三方依赖，固定随机种子以保证文中每一个数字都可逐位复现。

### 4.1 实证一：基率谬误精确后验与 Beta-Binomial 共轭更新

按第 1.1 节设置先验故障率 $`P(D) = 0.001`$（0.1%）、灵敏度 $`P(+ \mid D) = 0.99`$、假阳性率 $`P(+ \mid \neg D) = 0.01`$，对连续一次、二次与三次条件独立的阳性检测计算精确贝叶斯后验：

| 观测阶段 | 似然比乘子 | 精确后验 $`P(D \mid \text{阳性序列})`$ | 工程处置判断 |
|---|---|---|---|
| 检测前（先验） | 基率几率 $`1 : 999`$ | 0.100% | 每千条流量平均仅约 1 条真故障 |
| 第 1 次阳性 | $`\times 99`$ | 9.016%（精确分数 $`11/122`$） | 超九成为误报，不宜直接触发高风险自动止损 |
| 连续第 2 次独立阳性 | $`\times 99`$ | 90.750% | 双独立防线交叉印证，后验越过九成可信线 |
| 连续第 3 次独立阳性 | $`\times 99`$ | 99.897% | 误报概率压低至千分之一量级 |

同期复算 Stefan Axelsson（2000）的经典入侵检测算例 [[7]](https://doi.org/10.1145/357830.357849)：每日 1,000,000 条网络事件中混入 20 条真实入侵事件（基率 $`2 \times 10^{-5}`$），在 100% 检出率与 0.1% 假阳性率下，单条告警为真入侵的精确后验概率仅为 1.961%。

对连续参数 $`\theta`$ 的 Beta-Binomial 共轭更新，设定先验 $`\mathrm{Beta}(2, 18)`$（伪样本量 20，先验均值 0.1000），追踪新观测到达后的解析后验演变：

| 观测阶段 | 后验分布 | 样本频率 $`k/n`$ | 后验均值 | 后验标准差 | 后验众数 |
|---|---|---|---|---|---|
| 初始先验 | $`\mathrm{Beta}(2, 18)`$ | — | 0.1000 | 0.0655 | 0.0556 |
| 新增 10 次中 4 次 | $`\mathrm{Beta}(6, 24)`$ | 0.4000 | 0.2000 | 0.0718 | 0.1786 |
| 新增 100 次中 30 次 | $`\mathrm{Beta}(32, 88)`$ | 0.3000 | 0.2667 | 0.0402 | 0.2627 |

小样本阶段（$`n = 10`$）先验占三分之二权重，成功缓冲了 0.4000 的剧烈波动；大样本阶段（$`n = 100`$）数据占六分之五权重，后验均值平滑贴近 0.3000 且标准差收窄至 0.0402。

### 4.2 实证二：零相关依赖、期望线性性与协方差矩阵半正定性

在离散均匀变量 $`X \in \{-2, -1, 0, 1, 2\}`$ 上构造完全确定性函数 $`Y = X^2`$，逐点求矩得 $`\mathbb{E}[X] = 0.0`$、$`\mathbb{E}[Y] = 2.0`$、$`\mathrm{Var}(X) = 2.00`$、$`\mathrm{Var}(Y) = 2.80`$，协方差 $`\mathrm{Cov}(X, Y) = 0.000000`$、皮尔逊相关系数 $`\rho = 0.000000`$；然而 $`P(Y = 4 \mid X = 2) = 1 \neq P(Y = 4) = 0.4`$，直接证伪了「零相关推导出独立」。

对 $`n = 50`$ 的随机配对问题跑 20,000 次固定种子洗牌仿真，实测固定点样本均值为 1.0037、样本方差为 1.0072，与期望线性性给出精确期望 1.0（以及精确方差 1.0）一致。

对正相关二维向量（$`\sigma_1 = 2, \sigma_2 = 3, \rho = 0.6`$），协方差矩阵 $`\boldsymbol{\Sigma} = \bigl[\begin{smallmatrix}4 & 3.6 \\ 3.6 & 9\end{smallmatrix}\bigr]`$ 的迹为 13.00、行列式为 23.04，两个特征值为 10.8829 与 2.1171（全正，验证半正定性）；两分量之和的方差达 20.20，比误套独立公式算出的 13.00 高出 55.4%。

### 4.3 实证三：微服务扇出 P99 放大与 Hedged Requests 对冲收益

按定理 2 精确复算单节点 P99（$`p = 0.01`$）与 P999（$`p = 0.001`$）在五档并行扇出度 $`N`$ 下的整单慢尾命中概率：

| 并行扇出叶子数 $`N`$ | 单节点 P99 放大 $`1 - 0.99^N`$ | 单节点 P999 放大 $`1 - 0.999^N`$ |
|---|---|---|
| 1 | 1.00% | 0.10% |
| 10 | 9.56% | 1.00% |
| 50 | 39.50% | 4.88% |
| 100 | 63.40% | 9.52% |
| 500 | 99.34% | 39.36% |

接着用标准库构造一个源自 Dean & Barroso（2013）机制的单节点双峰延迟模型（以下为按机制构造的示意仿真）：99% 正常请求服从中心约 10 ms 的对数正态分布 $`\exp(\mathcal{N}(\ln 10, 0.25^2))`$，1% 慢尾请求均匀分布在 1,000–1,500 ms。在 $`N = 100`$ 扇出下运行 10,000 次完整聚合请求（累计 100 万次主 RPC），对比无对冲与「主请求超过 16.0 ms 未返则发第二路独立副本对冲」两种策略：

| 策略（$`N = 100`$ 扇出，10,000 次模拟） | 额外 RPC 占比 | 整单 P50 | 整单 P95 | 整单 P99 | 超 1 秒请求占比 |
|---|---|---|---|---|---|
| 无对冲（Plain） | 0.00% | 1,154.34 ms | 1,473.82 ms | 1,494.68 ms | 64.04%（解析 63.40%） |
| 16.0 ms 触发对冲（Hedged） | 3.97% | 24.95 ms | 31.45 ms | 1,019.93 ms | 1.07%（解析 0.995%） |

仿真结果与定理 2 严密对齐：仅付出 3.97% 的额外读流量，就把百路扇出的整单 P50 从 1,154.34 ms 压回 24.95 ms、P95 从 1,473.82 ms 压回 31.45 ms；整单超 1 秒比例由 64.04% 降至 1.07%（紧贴独立双副本解析值 $`1 - (1 - 0.01^2)^{100} = 0.995\%`$，恰好擦在 P99 门槛边沿）。

### 4.4 实证四：高斯 vs 帕累托重尾（$`\alpha = 1.5`$ 与 $`\alpha = 0.8`$）的均值收敛对比

固定随机种子生成长度为 50,000 的独立样本流，对比理论均值同为 3.0 的轻尾高斯 $`\mathcal{N}(3.0, 1.0)`$ 与重尾帕累托 $`\mathrm{Pareto}(x_m = 1.0, \alpha = 1.5)`$（均值有限、方差无穷），并同步对照连均值都发散的 $`\mathrm{Pareto}(1.0, 0.8)`$：

| 样本量 $`n`$ | 高斯 $`\mathcal{N}(3,1)`$ 样本均值 | 帕累托 $`\alpha=1.5`$ 样本均值 | 帕累托 $`\alpha=1.5`$ 最大单样本 | 最大单样本占总和比例 | 帕累托 $`\alpha=0.8`$ 样本均值 |
|---|---|---|---|---|---|
| 100 | 3.1524 | 9.2372 | 603.4 | 65.32% | 7.24 |
| 500 | 3.0645 | 3.8703 | 603.4 | 31.18% | 32.33 |
| 1,000 | 3.0554 | 3.3351 | 603.4 | 18.09% | 31.00 |
| 5,000 | 3.0193 | 2.9527 | 603.4 | 4.09% | 41.54 |
| 10,000 | 3.0079 | 2.9795 | 603.4 | 2.03% | 36.60 |
| 20,000 | 3.0125 | 2.8709 | 603.4 | 1.05% | 95.54 |
| 50,000 | 3.0017 | 2.9406 | 1,879.3 | 1.28% | 65.87 |

表格把「单次大跳跃原则」暴露无遗：在前 100 条观测中，仅靠一条 603.4 的帕累托极端值就吞掉整批总和的 65.32%，将窗口均值推至 9.2372；跑到第 50,000 条样本时又冒出一条 1,879.3 的新极值，单条贡献全量总和的 1.28%；至于 $`\alpha = 0.8`$，样本均值从 7.24 一路跃升至 95.54，毫无收敛迹象。

为了排除单条随机路径的偶然性，另跑 200 组独立重复实验（每组 $`n = 10,000`$）：高斯样本均值在 200 组中的标准差为 0.0097（精确对齐理论值 $`1/\sqrt{10000} = 0.01`$），100.0% 全部落入真值 $`3.0 \pm 0.1`$ 区间；而帕累托 $`\alpha = 1.5`$ 的 200 组样本均值标准差高达 0.2243（超过同均值高斯的 23 倍），分布区间横跨 $`[2.687, 4.568]`$，仅有 45.0% 的实验落在 $`[2.9, 3.1]`$ 以内。

![轻尾、对数正态与帕累托重尾四维对照：均值何时失效](assets/05-probability-bayes-and-heavy-tails/fig-05.svg)

图 fig-05 将轻尾高斯/指数族、中度右偏对数正态、无穷方差帕累托（$`1 < \alpha \le 2`$）与无穷均值帕累托（$`\alpha \le 1`$）四类分布并排对照，清楚标出了常规样本均值与高斯置信区间从可靠、偏慢到失效的完整光谱。

### 4.5 实证五：稀有事件 $`P(Z > 4)`$ 的朴素蒙特卡洛 vs 平移提案重要性采样

考察标准正态分布的四倍标准差稀有右尾概率 $`P(Z > 4)`$，由互补误差函数给出精确真值：

$$
p_{\text{exact}} = \frac{1}{2}\operatorname{erfc}\!\left(\frac{4}{\sqrt{2}}\right) = 3.167124 \times 10^{-5}
$$

将提案分布中心平移至阈值处，取 $`q = \mathcal{N}(\mu = 4, 1)`$，此时似然比权重化简为 $`w(x) = \phi(x)/\phi(x - 4) = \exp(-4x + 8)`$。我们可以闭式求出重要性采样单样本二阶矩的精确解析值：

$$
\mathbb{E}_q\bigl[\mathbf{1}_{X > 4}\, w(X)^2\bigr] = \int_{4}^{\infty} \frac{\phi(x)^2}{\phi(x - 4)}\,dx = e^{16}\int_{4}^{\infty} \phi(x + 4)\,dx = e^{16}\, P(Z > 8)
$$

在每组 $`n = 10,000`$ 样本、独立重复 200 组的固定种子对照试验中，核心采样循环与精确统计输出如下：

```python
# Core importance-sampling loop for P(Z > 4) with shifted proposal q = N(4, 1)
mu_q, threshold = 4.0, 4.0
w_sum = 0.0
for _ in range(10_000):
    x = rng.gauss(mu_q, 1.0)
    if x > threshold:
        w_sum += math.exp(-mu_q * x + 0.5 * mu_q * mu_q)
p_hat_is = w_sum / 10_000
```

| 估计器（$`n = 10,000`$，200 组重复） | 理论标准误（相对误差） | 200 组实测均值 | 200 组实测标准误 | 零命中试验占比 | 方差缩减倍率 |
|---|---|---|---|---|---|
| 朴素蒙特卡洛 $`p = \mathcal{N}(0, 1)`$ | $`5.628 \times 10^{-5}`$（177.69%） | $`2.550 \times 10^{-5}`$ | $`4.911 \times 10^{-5}`$ | 77.0% | 1.0×（基线） |
| 平移重要性采样 $`q = \mathcal{N}(4, 1)`$ | $`6.727 \times 10^{-7}`$（2.12%） | $`3.163 \times 10^{-5}`$ | $`6.690 \times 10^{-7}`$ | 0.0% | 理论 6,999.0× / 实测 5,388.1× |

朴素蒙特卡洛在 200 组独立试验中有 154 组（77.0%）一次命中都没有撞见，直接输出 0；而平移提案把近一半的采样预算精准送进 $`x > 4`$ 关键尾区（单组诊断实测命中 4,935 次，活跃样本有效样本量 $`\mathrm{ESS} = 1,785.2`$），把相对标准误从 177.69% 压缩至 2.12%，实测方差缩减达 5,388.1 倍（理论精确倍率 6,999.0 倍）。

同时校验全空间无截断高斯平移（用 $`q = \mathcal{N}(\mu, 1)`$ 覆盖 $`p = \mathcal{N}(0, 1)`$）的理论有效样本比例 $`\mathrm{ESS}/n = e^{-\mu^2}`$：当偏移量 $`\mu`$ 依次取 0.5、1.0、1.5、2.0 时，有效样本比迅速跌落为 77.88%、36.79%、10.54% 与 1.83%。一旦提案与目标整体偏移超过两个标准差，超过 98% 的样本权重就会失效——这为 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 异策略强化学习的步长限制提供了最直观的数值证据。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】Google《The Tail at Scale》的扇出实测与对冲请求基准

2013 年，Jeffrey Dean 与 Luiz André Barroso 在《Communications of the ACM》发表《The Tail at Scale》[[1]](https://doi.org/10.1145/2408776.2408794)。除了用「单机常规 10 ms、P99 为 1 秒时，扇出 100 节点会使 63% 请求超过 1 秒」揭示极值放大规律外，论文披露了两份来自 Google 的一手数据：

1. **真实叶子扇出服务的尾延迟分化**：在论文 Table 1 的 Google 大规模扇出服务中，单次随机叶子请求 P99 仅 10 ms，等待全部叶子返回的整单 P99 却升至 140 ms（95% 整单在 70 ms 内完成，最后 5% 长尾节点占去一半的整单 P99 延迟）。
2. **100 节点 BigTable 对冲请求基准**：跨 100 台服务器、单次读取 1,000 个键的基准测试中，主请求等待 10 ms 未返即向另一副本发对冲请求并取消慢返者，将全部 1,000 键读取的 P99.9 延迟从 1,800 ms 压低到 74 ms，集群额外请求仅增加 2%。

论文指出共享资源竞争、垃圾回收、排队与硬件抖动令「单机零长尾」不切实际；借 Hedged Requests、Tied Requests 与 Canary Requests 在架构层将单路慢尾从 $`p`$ 压成 $`p^2`$，是应对极值分布 $`\max_{i \le N} T_i`$ 的工程正道。

### 5.2 【公开案例】入侵检测与安全告警中的基率谬误实证

2000 年，Stefan Axelsson 在《ACM Transactions on Information and System Security》发表《The Base-Rate Fallacy and the Difficulty of Intrusion Detection》[[7]](https://doi.org/10.1145/357830.357849)，用贝叶斯框架证明：当真实入侵占总流量比例极低时，制约告警精确率的瓶颈是假阳性率（FPR）而非召回率的细微差别。

在他的经典算例里，每日 1,000,000 条网络事件含 20 条真实入侵事件（2 次攻击各 10 条），即便检测器达到 100% 检出率且假阳性率低至 0.1%，每天仍产生约 1,000 条误报，真阳性后验不足 2%（精确值 1.961%）。因此高召回规则只宜作一级粗筛，进入自动处置前须串联数据源正交的独立核验，靠似然比连乘抬升后验精确率。

### 5.3 【公开案例】互联网流量重尾实证与【示意】大模型推理与对齐中的尾风险

Mark Crovella 与 Azer Bestavros（1997）对真实 Web 传输文件大小与传输耗时做经验拟合，证实其分布遵循尾指数 $`1 < \alpha < 2`$ 的帕累托重尾规律，单流重尾叠加直接诱发网络流量的自相似长程突发 [[12]](https://doi.org/10.1109/90.650143)，这也成为数据中心大小流隔离与 SRPT 调度的统计根基。

以下为按机制构造的前沿 AI 示意算例。将重尾极值与重要性采样投射到大语言模型（LLM）推理与后训练管线，三条机制尤为清晰：

1. **生成长度重尾下的批处理极值瓶颈**：在线推理输出长度高度右偏（多数问答不足 200 tokens，长代码与推理链可达 8,000 tokens），静态批处理耗时卡死在 $`\max_{i \le B} L_i`$；连续批处理（Continuous Batching）与 Prefill/Decode 分离靠单步释放槽位切断慢尾拖累。
2. **投机采样中的无偏似然比校正**：草稿模型充当提案 $`q`$、目标模型为 $`p`$，按似然比 $`p(x)/q(x)`$ 做接受-拒绝校验，既加速解码又保住目标分布无偏。
3. **后训练异策略对齐与概率比截断**：强化学习与大模型对齐（PPO / GRPO）用旧策略 $`\pi_{\text{old}}`$ 采样并乘比率 $`\rho_t = \pi_\theta(a_t \mid s_t)/\pi_{\text{old}}(a_t \mid s_t)`$ [[16]](https://doi.org/10.1007/978-981-97-3944-8)；第 4.5 节 $`\mathrm{ESS}/n = e^{-\mu^2}`$ 坍缩直接解释了为何必须对概率比加截断与 KL 惩罚（见 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 与 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md)）。

![从古典概率到重要性采样：每代演进都为驯服随机方差](assets/05-probability-bayes-and-heavy-tails/fig-06.svg)

图 fig-06 串起三代演进：公理概率与贝叶斯更新厘清条件方向，蒙特卡洛以 $`O(1/\sqrt{n})`$ 突破高维积分，重要性采样以提案平移与似然比驯服稀有尾事件及异策略方差。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：中心极限定理说大样本均值近似正态，为什么重尾接口跑完一万次请求，窗口均值还是剧烈跳动？**

经典中心极限定理有一个硬前提：方差有限（$`\sigma^2 < \infty`$）。帕累托重尾在 $`1 < \alpha \le 2`$ 时二阶矩发散，标准化尺度 $`\sigma/\sqrt{n}`$ 不存在，样本均值被极少数极端值主导。第 4.4 节中，即便每组跑满 10,000 次，200 组独立实验的均值标准差仍是同均值高斯的 23 倍以上，仅 45.0% 落入 $`3.0 \pm 0.1`$；哪怕方差有限的对数正态，在有限样本下也远未进入正态渐近区 [[11]](https://arxiv.org/abs/2001.10488)。

**Q2：单节点 P99 是 50 ms，把 100 个子节点的 P99 求平均或直接相加，能不能当成整单 P99？**

两种做法都不成立。串行调用总耗时是和 $`T_1 + \dots + T_N`$，只有均值可加，分位数不具可加性，各段 P99 直接相加通常会高估整单 P99。并行扇出总耗时是最大值 $`\max(T_1, \dots, T_N)`$，对单点 P99 取平均会严重低估风险：100 路并行下至少命中一次单点 P99 的概率达 63.40%，单点 P99 连整单中位数都守不住。正确做法是端到端采集直方图草图（HDR Histogram / DDSketch），并在设计期用 $`1 - (1 - p)^N`$ 反推单点目标。

**Q3：既然两次独立检测能把 9.02% 拉到 90.75%，为什么把同一告警连续触发两次再发，误报率还是居高不下？**

似然比连乘 $`99 \times 99`$ 依赖给定正常状态下的条件独立性 $`P(E_1, E_2 \mid \neg D) = P(E_1 \mid \neg D)P(E_2 \mid \neg D)`$。同一规则隔 5 秒复查同一股异常流量时，诱发首次误报的脏数据或定时任务仍在，条件概率 $`P(E_2 \mid E_1, \neg D)`$ 接近 1 而非 0.01，几乎不提供额外信息。有效的二次核验必须来自故障模式正交的独立数据源。

**Q4：理论说帕累托 $`\alpha = 1.5`$ 方差无穷大，可 Python 对一万条样本算 `statistics.variance` 明明返回有限数字，是不是矛盾？**

任意有限实数集合算出的样本方差 $`s_n^2 = \frac{1}{n-1}\sum(x_i - \bar{x})^2`$ 必然是有限浮点数，但这不意味着总体方差有限。方差无穷在有限样本上的表现是样本方差没有收敛极限：随着 $`n`$ 从 1,000 扩到 100,000，每撞见一条更大的极端值，样本方差就台阶式跃升，永不收拢到常数。

**Q5：重要性采样把 $`P(Z > 4)`$ 方差压低了五千多倍，为什么在异策略强化学习里不能无限复用旧策略数据？**

方差缩减要求提案 $`q`$ 贴合目标区域 $`|f(x)|p(x)`$ 且尾部覆盖充分。异策略强化学习中，目标策略 $`\pi`$ 与旧行为策略 $`\beta`$ 的偏移不断扩大，长轨迹连乘比率 $`\prod_{t=1}^T \frac{\pi(a_t \mid s_t)}{\beta(a_t \mid s_t)}`$ 随步数指数分化；如第 4.5 节 $`\mathrm{ESS}/n = e^{-\mu^2}`$ 所示，绝大多数历史轨迹权重归零，极少数高权样本主导梯度并诱发发散（详见 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 与 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md)）。

### 6.2 工程师概率与尾风险自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 条件方向与基率 | 告警验收看的是检出率 $`P(+\mid D)`$ 还是精确率 $`P(D\mid +)`$ | 低基率下误报刷屏、值班麻木 |
| 2 | 二次核验独立性 | 复核防线与主告警是否共享同一数据源或根因 | 同源连报两次穿透降噪门控 |
| 3 | 小样本冷启动 | 新灰度或低流量指标是否引入合理 Beta 先验收缩 | 少数偶然报错触发剧烈回滚 |
| 4 | 相关性与协方差 | 聚合容量或风控估算是否计入非对角正协方差项 | 共享热点引发多节点同频过载 |
| 5 | 尾部厚薄诊断 | 延迟、体量与长度分布是否做过双对数生存曲线检验 | 用均值加 3σ 阈值监控重尾指标 |
| 6 | 扇出极值预算 | $`N`$ 路并行调用是否按 $`1 - (1 - p)^N`$ 反推单节点 SLO | 单机 P99 绿灯但整单超时过半 |
| 7 | 对冲与熔断边界 | 对冲副本是否物理隔离、设 P95 触发阈值与额外流量上限 | 共享瓶颈期冗余请求放大雪崩 |
| 8 | 采样方差与 ESS | 稀有事件仿真或异策略评估是否监控有效样本量与尾部覆盖 | 估计值全零或单条高权样本主导 |

---

## 延伸阅读

- **排队论与系统尾延迟极点**：[MATH-21｜日常系统与算法工程｜排队论与系统性能数学：利特尔法则、M/M/c、可扩展定律与限流](./21-queueing-theory-and-performance.md) 把本篇的尾延迟与分布规律落到到达过程、利用率极点与限流建模。
- **生日悖论与概率数据结构**：[MATH-22｜日常系统与算法工程｜组合计数、哈希与概率数据结构：生日悖论、Bloom Filter 与 HyperLogLog](./22-combinatorics-hashing-and-probabilistic-ds.md) 展开哈希冲突概率、布隆过滤器误判率与流式基数估计草图。
- **从概率分布走向信息度量**：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) 将本篇的分布差异量化为 KL 散度，并用互信息彻底捕捉零相关下的非线性依赖。
- **从条件概率走向干预与反事实**：[MATH-15｜现代AI架构与生成｜因果推断与反事实思维：结构因果模型、do-演算与 A/B 实验的混杂陷阱](./15-causal-inference-and-counterfactuals.md) 接续条件分布，辨析关联概率 $`P(Y \mid X)`$ 与干预概率 $`P(Y \mid \mathrm{do}(X))`$ 的根本鸿沟。
- **共轭贝叶斯在在线决策中的落地**：[MATH-16｜决策与强化学习对齐｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md) 直接把本篇 Beta-Binomial 共轭后验与 Hoeffding 集中界转化为在线探索策略。
- **强化学习中的蒙特卡洛与重要性采样**：[MATH-18｜决策与强化学习对齐｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md) 与 [MATH-19｜决策与强化学习对齐｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md) 在马尔可夫轨迹上展开无模型估计与异策略采样。

---

## 参考文献

[1] Jeffrey Dean and Luiz André Barroso. The Tail at Scale (2013) [https://doi.org/10.1145/2408776.2408794](https://doi.org/10.1145/2408776.2408794)

[2] A. N. Kolmogorov. Grundbegriffe der Wahrscheinlichkeitsrechnung / Foundations of the Theory of Probability (1933) [https://doi.org/10.1007/978-3-642-49888-6](https://doi.org/10.1007/978-3-642-49888-6)

[3] Thomas Bayes. An Essay towards solving a Problem in the Doctrine of Chances (1763) [https://doi.org/10.1098/rstl.1763.0053](https://doi.org/10.1098/rstl.1763.0053)

[4] Sheldon M. Ross. Introduction to Probability Models (2019) [https://doi.org/10.1016/C2017-0-01324-1](https://doi.org/10.1016/C2017-0-01324-1)

[5] E. T. Jaynes. Probability Theory: The Logic of Science (2003) [https://doi.org/10.1017/CBO9780511790423](https://doi.org/10.1017/CBO9780511790423)

[6] Andrew Gelman, John B. Carlin, Hal S. Stern, David B. Dunson, Aki Vehtari, and Donald B. Rubin. Bayesian Data Analysis (2013) [https://doi.org/10.1201/b16018](https://doi.org/10.1201/b16018)

[7] Stefan Axelsson. The Base-Rate Fallacy and the Difficulty of Intrusion Detection (2000) [https://doi.org/10.1145/357830.357849](https://doi.org/10.1145/357830.357849)

[8] Benoit Mandelbrot. The Variation of Certain Speculative Prices (1963) [https://doi.org/10.1086/294632](https://doi.org/10.1086/294632)

[9] M. E. J. Newman. Power laws, Pareto distributions and Zipf's law (2005) [https://doi.org/10.1080/00107510500052444](https://doi.org/10.1080/00107510500052444)

[10] Paul Embrechts, Claudia Klüppelberg, and Thomas Mikosch. Modelling Extremal Events for Insurance and Finance (1997) [https://doi.org/10.1007/978-3-642-33483-2](https://doi.org/10.1007/978-3-642-33483-2)

[11] Nassim Nicholas Taleb. Statistical Consequences of Fat Tails: Real World Preasymptotics, Epistemology, and Applications (2020) [https://arxiv.org/abs/2001.10488](https://arxiv.org/abs/2001.10488)

[12] Mark E. Crovella and Azer Bestavros. Self-Similarity in World Wide Web Traffic: Evidence and Possible Causes (1997) [https://doi.org/10.1109/90.650143](https://doi.org/10.1109/90.650143)

[13] Nicholas Metropolis and S. Ulam. The Monte Carlo Method (1949) [https://doi.org/10.1080/01621459.1949.10483310](https://doi.org/10.1080/01621459.1949.10483310)

[14] Herman Kahn and Andy W. Marshall. Methods of Reducing Sample Size in Monte Carlo Computations (1953) [https://doi.org/10.1287/opre.1.5.263](https://doi.org/10.1287/opre.1.5.263)

[15] Art B. Owen and Yi Zhou. Safe and Effective Importance Sampling (2000) [https://doi.org/10.1080/01621459.2000.10473909](https://doi.org/10.1080/01621459.2000.10473909)

[16] Shiyu Zhao. Mathematical Foundations of Reinforcement Learning (2025) [https://doi.org/10.1007/978-981-97-3944-8](https://doi.org/10.1007/978-981-97-3944-8)

---

上一篇：[MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md) · [目录](./README.md) · 下一篇：[MATH-21｜日常系统与算法工程｜排队论与系统性能数学：利特尔法则、M/M/c、可扩展定律与限流](./21-queueing-theory-and-performance.md)
