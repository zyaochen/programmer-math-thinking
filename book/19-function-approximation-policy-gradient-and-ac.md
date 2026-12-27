# MATH-19｜决策与强化学习对齐｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样

> **一句话**：走出查表后，值函数逼近将贝尔曼求解压缩进参数子空间，却在函数逼近、自举与 Off-policy 叠加时破坏算子压缩性；策略梯度借对数导数技巧绕开未知环境模型，再用基线、Critic 与重要性采样划定偏差、方差与样本复用的数学边界。
>
> 🎯 **这篇解决什么问题**：
> - 为什么查表版 TD(0) 与 Q-learning 在有限 MDP 中严格收敛，换上 8 维线性逼近后却会在 Baird 7 状态星型图里权重指数发散；
> - 为什么 DQN 必须同时配备经验回放与目标网络，拆掉哪一个都会重新触发样本相关或移动靶失稳；
> - 为什么给所有动作奖励同时加常数 100 不改变最优策略，却能让无基线 REINFORCE 梯度方差放大逾一万倍；
> - 为什么 Off-policy 重要性采样在策略偏移或长轨迹连乘下会触发有效样本量指数坍缩，直接倒逼出下一章的 PPO 截断与 KL 约束。
>
> 阅读路径与实证说明：第 1 章从三个深度强化学习失稳困惑切入；第 2 章拆解值函数逼近的三类目标函数、半梯度投影不动点、致命三要素与 DQN 稳定器；第 3 章完整证明策略梯度定理、基线不变性与最优基线，并串起 QAC、A2C、Off-policy AC 与 DPG 谱系；第 4 章以纯 Python 标准库复现四组实证；第 5–6 章剖析公开案例、工程示意、直觉 Q&A 与自检清单。文中数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（半梯度 TD 的投影不动点）**：线性值逼近下，半梯度 TD(0) 并非任何标量损失的真梯度，其驻点是投影贝尔曼误差（PBE）的零点 $`\mathbf{v}_{\mathrm{TD}} = \Pi_{\mathbf{D}}\mathcal{T}^\pi\mathbf{v}_{\mathrm{TD}}`$ [[1]](https://doi.org/10.1007/978-981-97-3944-8)；Tsitsiklis 与 Van Roy（1997）证明 On-policy 稳态加权下 $`\Pi_{\mathbf{D}_\pi}\mathcal{T}^\pi`$ 仍是 $`\gamma`$-压缩映射，线性 On-policy TD 必收敛 [[4]](https://doi.org/10.1109/9.580874)。
- **结论 2（致命三要素与 Baird 发散）**：函数逼近、自举与 Off-policy 同框时，行为分布加权 $`\mathbf{D}_\beta \neq \mathbf{D}_\pi`$ 破坏投影非扩张性；Baird 7 状态星型反例中 [[3]](https://doi.org/10.1016/B978-1-55860-377-6.50013-X)，更新矩阵 $`\mathbf{A}_{\mathrm{off}}`$ 出现正特征值 $`+0.2393`$，使权重范数 1,000 步内由 10.34 膨至 436.86，而 On-policy TD 与真梯度法 TDC 均保持有界 [[7]](https://doi.org/10.1145/1553374.1553501)。
- **结论 3（策略梯度绕开转移核导数）**：策略梯度定理结合对数导数技巧 $`\nabla_\theta\pi = \pi\nabla_\theta\log\pi`$，彻底消去状态分布导数与环境转移概率 $`p(s'|s,a)`$ 的求导依赖，打通无模型策略优化 [[10]](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)。
- **结论 4（基线零偏差降方差与 A2C）**：减去任意仅依赖状态的基线 $`b(s)`$ 严格不改变期望梯度 [[9]](https://doi.org/10.1007/BF00992696)；含 +100 偏置的 Softmax 实测中，状态值基线 $`v_\pi`$ 将总方差压低 12,447 倍，理论最优基线 $`b^*`$ 压低 12,721 倍 [[11]](https://jmlr.org/papers/v5/greensmith04a.html)。A2C 用单步 TD 误差 $`\delta_t`$ 近似优势 $`A_\pi(s,a)`$，合一完成自举降方差与基线中心化 [[12]](https://proceedings.neurips.cc/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) [[13]](https://proceedings.mlr.press/v48/mniha16.html)。
- **结论 5（重要性采样与 ESS 坍缩）**：Off-policy AC 借单步比率 $`\rho_t = \pi(a_t|s_t)/\beta(a_t|s_t)`$ 复用旧数据 [[14]](https://arxiv.org/abs/1205.4839)，但在高斯偏移 $`\Delta`$ 下 Kish 有效样本占比按 $`\exp(-\Delta^2) = \exp(-2 D_{\mathrm{KL}})`$ 衰减，40 步二元轨迹连乘下跌至 0.26% [[16]](https://arxiv.org/abs/1809.04129)，直接引出下一章 PPO 比率截断与 KL 约束。

本篇位居「决策与强化学习对齐」中枢，完整吸收赵世钰《Mathematical Foundations of Reinforcement Learning》第 8–10 章数学主线 [[1]](https://doi.org/10.1007/978-981-97-3944-8)，承接 [MATH-03](./03-linear-algebra-operators-and-svd.md) 正交投影、[MATH-05](./05-probability-bayes-and-heavy-tails.md) 重要性采样、[MATH-09](./09-fixed-points-and-contraction-mapping.md) 压缩映射与 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 无模型 TD/MC，为收官章 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 的 RLHF、PPO、DPO 与 GRPO 备齐全部数学组件。

![从查表到 Actor-Critic：每次破局都逼出新数学约束](assets/19-function-approximation-policy-gradient-and-ac/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 走出查表后为何频频发散与停滞 | 维数灾难、参数耦合、奖励偏置方差 | 深度 RL 训练失稳诊断 |
| 第 2 章 | 值逼近的投影不动点与发散机理是什么 | $`\Pi_{\mathbf{D}}`$ 投影、PBE、特征谱、致命三要素 | 线性 TD、TDC、DQN 经验回放与目标网络 |
| 第 3 章 | 策略如何直接求导、降方差与复用旧样本 | 对数导数、基线不变性、TD 优势、IS、DPG | REINFORCE、QAC、A2C、Off-policy AC、DDPG |
| 第 4 章 | 四组机制的精确数值边界如何复算 | 谱半径、迹方差、Kish ESS、Chain MDP | Baird 发散、基线降噪、ESS 坍缩、A2C 实测 |
| 第 5 章 | 理论边界在经典系统与线上路由中如何落地 | 经验回放、并行去相关、ESS 熔断 | Atari DQN、A3C/DPG、大模型路由示意 |
| 第 6 章 | 高频直觉误区如何澄清、选型查什么 | 零空间投影、状态基线约束、单步比率 | 选型决策树与八项深度 RL 自检清单 |

---

## 第 1 章 · 动机与直觉：为什么走出查表后，强化学习突然变得脆弱

在 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 与 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 中，有限状态空间可排成数组逐格更新，满足 Robbins-Monro 条件即可保证 TD(0)、Sarsa 与 Q-learning 收敛。然而面对 84×84 灰度像素画面、连续关节机器人或十万词表大语言模型，查表法立刻撞上三堵硬墙。

### 1.1 维数灾难与参数耦合引发的正反馈

一幅 84×84 的 8 位灰度图像有 $`256^{7056}`$ 种组合，连续物理状态更是不可数无穷集合，查表既存不下，也无法跨状态泛化。引入维度 $`d \ll |\mathcal{S}|`$ 的参数向量 $`\mathbf{w} \in \mathbb{R}^d`$ 构造 $`\hat{v}(s;\mathbf{w})`$ 带来了泛化能力，也打破了状态间的坐标独立性：查表里改 $`v(s_1)`$ 不影响 $`v(s_7)`$；参数共享后，按 $`s_1`$ 的 TD 误差调大共享权重可能把 $`s_7`$ 估值推得更高，而 $`s_1`$ 下一步自举又把偏高的 $`s_7`$ 吸回当目标，催生权重雪崩。

### 1.2 值方法面对连续动作与随机策略的短板

即便值函数逼近稳定下来，隐式贪心策略 $`\pi(s) = \arg\max_a \hat{q}(s,a;\mathbf{w})`$ 在连续动作空间中每步都要求解非凸全局极大化，在线开销极高；而且微小的 $`\hat{q}`$ 估计波动就能令贪心动作剧烈跳变，且永远无法自然输出随机混合策略。更直接的路线是显式参数化可微策略 $`\pi(a|s;\boldsymbol{\theta})`$，沿目标函数梯度平滑爬升。

### 1.3 奖励平移为何让无基线策略梯度瘫痪

给 4 个动作的真实回报 `(0.0, 0.8, 1.5, 2.5)` 统一加上恒定底薪 100，最优策略毫无变化。但在无基线蒙特卡洛策略梯度里，抽到最差动作也会带着 +100 的正权重把自身概率往上推，只能靠不同样本间的微弱差值相互抵消。第 4.2 节实证显示，这 100 的恒定偏置会把梯度总方差从 1.54 推高至 7,545.27，放大近五千倍。

三条困惑连成全章因果链（见 fig-01）：先用投影几何与谱分析拆穿值逼近发散机理，再用对数导数与基线不变性建立策略梯度，最后借 Actor-Critic 融合价值与策略，并标出 Off-policy 重要性采样的有效样本量红线。

---

## 第 2 章 · 值函数逼近与 DQN：投影不动点、致命三要素与工程稳定器

本节吸收赵世钰教材第 8 章的矩阵与优化视角 [[1]](https://doi.org/10.1007/978-981-97-3944-8)，解剖值函数进入低维参数空间后的收敛条件与失稳根源。

### 2.1 线性函数逼近与加权正交投影

设特征映射 $`\boldsymbol{\phi}: \mathcal{S} \to \mathbb{R}^d`$，按行堆叠成特征矩阵 $`\mathbf{\Phi} \in \mathbb{R}^{|\mathcal{S}| \times d}`$。线性逼近将状态值限制在列空间 $`\mathcal{V}_{\mathbf{\Phi}} \triangleq \mathrm{col}(\mathbf{\Phi})`$ 内：

$$
\hat{v}(s;\mathbf{w}) = \boldsymbol{\phi}(s)^\top \mathbf{w}, \qquad \hat{\mathbf{v}}(\mathbf{w}) = \mathbf{\Phi}\mathbf{w} \in \mathcal{V}_{\mathbf{\Phi}}
$$

查表法是 $`\mathbf{\Phi} = \mathbf{I}`$ 的特例。当 $`d < |\mathcal{S}|`$ 时，真值 $`\mathbf{v}_\pi`$ 通常落在 $`\mathcal{V}_{\mathbf{\Phi}}`$ 外，必须按状态访问分布 $`d(s)>0`$（对角矩阵 $`\mathbf{D} = \mathrm{diag}(d)`$）定义加权内积 $`\langle\mathbf{x},\mathbf{y}\rangle_{\mathbf{D}} = \mathbf{x}^\top\mathbf{D}\mathbf{y}`$ 与加权范数 $`\|\mathbf{x}\|_{\mathbf{D}} = \sqrt{\mathbf{x}^\top\mathbf{D}\mathbf{x}}`$。承接 [MATH-03](./03-linear-algebra-operators-and-svd.md) 的最小二乘推导，当 $`\mathbf{\Phi}`$ 列满秩时，加权正交投影矩阵为：

$$
\Pi_{\mathbf{D}} \triangleq \mathbf{\Phi}\bigl(\mathbf{\Phi}^\top\mathbf{D}\mathbf{\Phi}\bigr)^{-1}\mathbf{\Phi}^\top\mathbf{D}
$$

它满足幂等性 $`\Pi_{\mathbf{D}}^2 = \Pi_{\mathbf{D}}`$ 与 $`\mathbf{D}`$-正交性 $`\langle\mathbf{x}-\Pi_{\mathbf{D}}\mathbf{x},\,\Pi_{\mathbf{D}}\mathbf{x}\rangle_{\mathbf{D}}=0`$。由勾股定理立即得出**加权正交投影在自身诱导范数下严格非扩张**：$`\|\Pi_{\mathbf{D}}\mathbf{x}\|_{\mathbf{D}} \le \|\mathbf{x}\|_{\mathbf{D}}`$。若换用不同权重 $`\mathbf{D}' \neq \mathbf{D}`$ 度量 $`\Pi_{\mathbf{D}}`$，非扩张性立刻失效，这正是 Off-policy 失稳的几何伏笔。

### 2.2 三种目标函数与半梯度 TD 的真实身份

赵世钰教材第 8 章对比了三类由浅入深的目标函数 [[1]](https://doi.org/10.1007/978-981-97-3944-8)（记贝尔曼算子 $`\mathcal{T}^\pi\mathbf{v} = \mathbf{r}_\pi + \gamma\mathbf{P}_\pi\mathbf{v}`$）：

1. **加权值误差（Value Error, VE）**：$`J_E(\mathbf{w}) = \frac{1}{2}\|\mathbf{\Phi}\mathbf{w} - \mathbf{v}_\pi\|_{\mathbf{D}}^2`$，唯一最小点是正交投影 $`\Pi_{\mathbf{D}}\mathbf{v}_\pi`$。无模型时用完整回合回报 $`G_t`$ 替代 $`v_\pi(S_t)`$ 即得 Gradient MC：$`\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha_t(G_t - \hat{v}(S_t;\mathbf{w}_t))\nabla_{\mathbf{w}}\hat{v}(S_t;\mathbf{w}_t)`$。因为 $`G_t`$ 不依赖 $`\mathbf{w}_t`$，它是真随机梯度下降，线性时必收敛至 $`\Pi_{\mathbf{D}}\mathbf{v}_\pi`$，但方差高且无法在线单步更新。
2. **贝尔曼误差（Bellman Error, BE）**：$`J_{\mathrm{BE}}(\mathbf{w}) = \frac{1}{2}\|\hat{\mathbf{v}}(\mathbf{w}) - \mathcal{T}^\pi\hat{\mathbf{v}}(\mathbf{w})\|_{\mathbf{D}}^2`$。当 $`\mathcal{T}^\pi\hat{\mathbf{v}}`$ 落出子空间时 $`J_{\mathrm{BE}}`$ 无法归零；更麻烦的是其真梯度含条件期望乘积 $`\mathbb{E}[\delta_t|s]\,\mathbb{E}[\nabla_{\mathbf{w}}\delta_t|s]`$，无模型下需从同一状态独立采样两次后继状态（双采样难题 [[3]](https://doi.org/10.1016/B978-1-55860-377-6.50013-X)），真实环境中不可行。
3. **投影贝尔曼误差（Projected Bellman Error, PBE）**：先把 $`\mathcal{T}^\pi\hat{\mathbf{v}}(\mathbf{w})`$ 投影回子空间，再要求残差为零：
   $$
   J_{\mathrm{PBE}}(\mathbf{w}) = \frac{1}{2}\|\hat{\mathbf{v}}(\mathbf{w}) - \Pi_{\mathbf{D}}\mathcal{T}^\pi\hat{\mathbf{v}}(\mathbf{w})\|_{\mathbf{D}}^2 = \frac{1}{2}(\mathbf{A}\mathbf{w}+\mathbf{b})^\top\mathbf{C}^{-1}(\mathbf{A}\mathbf{w}+\mathbf{b})
   $$
   其中 $`\mathbf{C} = \mathbf{\Phi}^\top\mathbf{D}\mathbf{\Phi}`$、$`\mathbf{A} = \mathbf{\Phi}^\top\mathbf{D}(\gamma\mathbf{P}_\pi-\mathbf{I})\mathbf{\Phi}`$、$`\mathbf{b} = \mathbf{\Phi}^\top\mathbf{D}\mathbf{r}_\pi`$。只要 $`\mathbf{A}`$ 可逆，子空间内存在精确零点 $`\mathbf{w}^* = -\mathbf{A}^{-1}\mathbf{b}`$。

把 Gradient MC 的 $`G_t`$ 换为一步自举目标 $`R_{t+1} + \gamma\boldsymbol{\phi}(S_{t+1})^\top\mathbf{w}_t`$，求导时故意冻结目标项中的 $`\mathbf{w}_t`$，即得线性半梯度 TD(0)：

$$
\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha_t\underbrace{\bigl(R_{t+1} + \gamma\boldsymbol{\phi}(S_{t+1})^\top\mathbf{w}_t - \boldsymbol{\phi}(S_t)^\top\mathbf{w}_t\bigr)}_{\delta_t}\boldsymbol{\phi}(S_t), \qquad \mathbb{E}[\Delta\mathbf{w}_t|\mathbf{w}_t] = \alpha_t(\mathbf{A}\mathbf{w}_t + \mathbf{b})
$$

因 $`\mathbf{A}`$ 通常不对称，半梯度 TD(0) 不是任何标量损失的梯度下降；但它以每步 $`O(d)`$ 的极低代价绕开双采样，一旦收敛，其唯一驻点 $`\mathbf{A}\mathbf{w}^*+\mathbf{b}=\mathbf{0}`$ 恰恰满足投影贝尔曼方程 $`\mathbf{\Phi}\mathbf{w}^* = \Pi_{\mathbf{D}}\mathcal{T}^\pi(\mathbf{\Phi}\mathbf{w}^*)`$，即 PBE 的零点。

### 2.3 On-policy 压缩性定理与 Off-policy 致命三要素

按 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 与 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 的随机逼近稳定性理论，线性迭代 $`\mathbf{w}_{k+1} = \mathbf{w}_k + \alpha_k(\mathbf{A}\mathbf{w}_k+\mathbf{b})`$ 收敛的充要支柱是 $`\mathbf{A}`$ 为 Hurwitz 矩阵（所有特征值实部严格为负；当其对称部分负定时充分成立）。Tsitsiklis 与 Van Roy（1997）证明：当采样分布 $`d`$ 等于目标策略的稳态分布 $`d_\pi`$（即 On-policy，满足 $`\mathbf{d}_\pi^\top\mathbf{P}_\pi = \mathbf{d}_\pi^\top`$）时，复合算子 $`\Pi_{\mathbf{D}_\pi}\mathcal{T}^\pi`$ 在 $`\|\cdot\|_{\mathbf{D}_\pi}`$ 下仍是 $`\gamma`$-压缩映射，且 $`\mathbf{A}_{\mathrm{on}}`$ 满足对称部分严格负定（列满秩时，否则在有效子空间 $`\ker(\mathbf{\Phi})^\perp`$ 上负定）[[4]](https://doi.org/10.1109/9.580874)。

证明只需两步：由琴生不等式与稳态恒等式，对任意 $`\mathbf{x}`$ 有

$$
\|\mathbf{P}_\pi\mathbf{x}\|_{\mathbf{D}_\pi}^2 \le \sum_s d_\pi(s)\sum_{s'} P_\pi(s'|s)x(s')^2 = \sum_{s'}\Bigl(\sum_s d_\pi(s)P_\pi(s'|s)\Bigr)x(s')^2 = \|\mathbf{x}\|_{\mathbf{D}_\pi}^2
$$

结合投影非扩张性得 $`\|\Pi_{\mathbf{D}_\pi}\mathcal{T}^\pi\mathbf{u} - \Pi_{\mathbf{D}_\pi}\mathcal{T}^\pi\mathbf{v}\|_{\mathbf{D}_\pi} \le \gamma\|\mathbf{u}-\mathbf{v}\|_{\mathbf{D}_\pi}`$；令 $`\mathbf{x}=\mathbf{\Phi}\mathbf{w}`$ 并施柯西-施瓦茨不等式，即得负定性：

$$
\mathbf{w}^\top\mathbf{A}_{\mathrm{on}}\mathbf{w} = \gamma\langle\mathbf{x},\mathbf{P}_\pi\mathbf{x}\rangle_{\mathbf{D}_\pi} - \|\mathbf{x}\|_{\mathbf{D}_\pi}^2 \le -(1-\gamma)\|\mathbf{x}\|_{\mathbf{D}_\pi}^2 < 0
$$

两人同时给出 TD 不动点相对最佳值投影点的误差界 $`\|\mathbf{v}_{\mathrm{TD}}-\mathbf{v}_\pi\|_{\mathbf{D}_\pi} \le \frac{1}{\sqrt{1-\gamma^2}}\|\Pi_{\mathbf{D}_\pi}\mathbf{v}_\pi-\mathbf{v}_\pi\|_{\mathbf{D}_\pi}`$（$`\gamma=0.99`$ 时放大因子达 7.09）。

一旦把采样换为另一行为策略 $`\beta \neq \pi`$，稳态条件 $`\mathbf{d}_\beta^\top\mathbf{P}_\pi = \mathbf{d}_\beta^\top`$ 破裂，$`\|\mathbf{P}_\pi\mathbf{x}\|_{\mathbf{D}_\beta}`$ 可大于 $`\|\mathbf{x}\|_{\mathbf{D}_\beta}`$，破坏 $`\Pi_{\mathbf{D}_\beta}\mathcal{T}^\pi`$ 的压缩性。Sutton 与 Barto 将同时凑齐以下三项的失稳现象命名为致命三要素（Deadly Triad）[[2]](http://incompleteideas.net/book/the-book-2nd.html)：

1. **函数逼近**：参数在状态间共享，更新局部会撬动全局；
2. **自举**：拿当前估计构造回归目标，形成自我引用；
3. **Off-policy**：训练分布 $`d_\beta`$ 与目标策略分布 $`d_\pi`$ 失配。

三者任去其一即可恢复收敛（查表 Q-learning 在 $`\ell_\infty`$ 下压缩；MC 无自举是真梯度；On-policy 线性 TD 矩阵负定），三者同框则哪怕最简线性逼近也会发散。

Leemon Baird（1995）的 7 状态星型反例直观演示了这一崩溃 [[3]](https://doi.org/10.1016/B978-1-55860-377-6.50013-X) [[2]](http://incompleteideas.net/book/the-book-2nd.html)：6 个上方态 $`s_1,\dots,s_6`$ 与 1 个下方态 $`s_7`$，奖励恒为 0（真值 $`v_\pi \equiv 0`$）；虚线动作均匀跳向上方 6 态，实线动作确定性跳向 $`s_7`$；目标策略 $`\pi`$ 恒选实线，行为策略 $`\beta`$ 以 6/7 选虚线、1/7 选实线（稳态均匀 $`d_\beta(s_i)=1/7`$）。8 维线性参数化设为 $`\hat{v}(s_i;\mathbf{w})=2w_i+w_8`$（$`i\le 6`$）与 $`\hat{v}(s_7;\mathbf{w})=w_7+2w_8`$，取 $`\gamma=0.99, \alpha=0.01`$ 与初值 $`\mathbf{w}_0=(1,1,1,1,1,1,10,1)^\top`$。上方 6 态在自举时不断把偏高的 $`\gamma\hat{v}(s_7)`$ 吸回并拉升共享权重 $`w_8`$，反手以 2 倍系数进一步抬高 $`\hat{v}(s_7)`$，触发指数发散。

![Baird 反例中 Off-policy TD 发散，On-policy 与 TDC 有界](assets/19-function-approximation-policy-gradient-and-ac/fig-02.svg)

图 fig-02（第 4.1 节复算）显示：Off-policy 半梯度 TD 的关键矩阵 $`\mathbf{A}_{\mathrm{off}}`$ 出现正特征值 $`+0.2393`$，推动权重范数 1,000 步内由 10.34 膨胀至 436.86（$`w_8`$ 升至 335.00）。同特征下两条对照均保持有界：On-policy TD 矩阵对称部分半负定（除 1 维零空间特征值 0 外，有效子空间最大非零特征值为 $`-0.016150 < 0`$），范数收敛至 8.71；Sutton 等人（2009）的真梯度法 TDC（对 MSPBE 做双时间尺度随机梯度下降，以辅助向量 $`\mathbf{u}`$ 补上修正项 $`-\gamma(\boldsymbol{\phi}^\top\mathbf{u})\boldsymbol{\phi}'`$ [[7]](https://doi.org/10.1145/1553374.1553501)）在相同 Off-policy 设定下稳定锁定在 8.76（Sutton 等人 2016 的 Emphatic TD 则通过动态强调权重把分布拉回负定域 [[8]](https://jmlr.org/papers/v17/14-488.html)）。

### 2.4 DQN 的两大工程稳定器：经验回放与目标网络

深度 Q-learning 用卷积网络逼近 $`\hat{q}(s,a;\mathbf{w})`$，同样集齐了致命三要素。Mnih 等人（2015）的 Deep Q-Network（DQN）通过两项机制将其工程化驯服 [[6]](https://doi.org/10.1038/nature14236)：

1. **经验回放（Experience Replay）**：源出 Long-Ji Lin（1992）[[5]](https://doi.org/10.1007/BF00992699)。将转移 $`(s_t,a_t,r_{t+1},s_{t+1})`$ 存入循环缓冲池 $`\mathcal{D}`$ 并均匀随机抽样组成小批次，既打破连续帧的强时序相关性以逼近独立同分布假设，又反复复用昂贵交互数据、平滑行为分布漂移。
2. **目标网络（Target Network）**：保留实时更新的主网络 $`\mathbf{w}`$ 与每隔 $`C`$ 步冻结拷贝一次的目标网络 $`\mathbf{w}^-`$，最小化：
   $$
   L_{\mathrm{DQN}}(\mathbf{w}) = \mathbb{E}_{(S,A,R,S')\sim\mathcal{U}(\mathcal{D})}\left[\Bigl(R + \gamma\max_{a'\in\mathcal{A}}\hat{q}(S',a';\mathbf{w}^-) - \hat{q}(S,A;\mathbf{w})\Bigr)^2\right]
   $$
   在两次同步间隔的 $`C`$ 步内，目标标签与 $`\mathbf{w}`$ 完全解耦，把每步逃逸的「移动靶」半梯度更新拆成串联的固定标签监督回归，切断短期正反馈自激。

---

## 第 3 章 · 策略梯度、基线不变性与 Actor-Critic 谱系

赵世钰教材第 9–10 章将优化对象从值函数切换为显式参数化策略 $`\pi(a|s;\boldsymbol{\theta})`$（如离散 Softmax 或连续高斯分布），沿标量性能目标梯度直接更新 $`\boldsymbol{\theta}_{k+1} = \boldsymbol{\theta}_k + \alpha_k\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}_k)`$ [[1]](https://doi.org/10.1007/978-981-97-3944-8)。

### 3.1 策略优化的两种标量目标度量

将各状态值聚合为标量目标主要有两类度量 [[1]](https://doi.org/10.1007/978-981-97-3944-8)：

- **平均状态值**：给定加权分布 $`d(s)`$（回合任务取初始分布 $`d_0`$，持续任务可取稳态分布 $`d_\pi`$），定义 $`\bar{v}_\pi = \sum_s d(s)v_\pi(s) = \mathbb{E}_{S\sim d}[v_\pi(S)]`$；取 $`d=d_0`$ 时即期望折现总回报 $`\mathbb{E}[\sum_{t=0}^\infty \gamma^t R_{t+1} \mid S_0 \sim d_0]`$。
- **平均奖励**：在无折现持续任务中，借稳态分布 $`d_\pi(s)`$ 定义长期单步均值 $`\bar{r}_\pi = \lim_{n\to\infty}\frac{1}{n}\mathbb{E}[\sum_{t=1}^n R_t] = \sum_s d_\pi(s)\sum_a \pi(a|s;\boldsymbol{\theta})r(s,a)`$。在稳态加权 $`d=d_\pi`$ 且 $`\gamma<1`$ 下，二者满足精确换算 $`\bar{r}_\pi = (1-\gamma)\bar{v}_\pi`$。

### 3.2 策略梯度定理完整推导与对数导数技巧

改动 $`\boldsymbol{\theta}`$ 不仅改变动作概率，还会借未知转移核 $`p(s'|s,a)`$ 改变未来状态分布。Sutton 等人（1999）的策略梯度定理彻底消去了状态分布导数项 [[10]](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)。

**定理 1（策略梯度定理 / Policy Gradient Theorem）**
设 $`\pi(a|s;\boldsymbol{\theta}) > 0`$ 关于 $`\boldsymbol{\theta}`$ 可微。对折现初始状态目标 $`J(\boldsymbol{\theta}) = \sum_{s\in\mathcal{S}} d_0(s)v_\pi(s)`$，其精确梯度为：

$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \sum_{s\in\mathcal{S}} \rho_\pi(s)\sum_{a\in\mathcal{A}} q_\pi(s,a)\nabla_{\boldsymbol{\theta}}\pi(a|s;\boldsymbol{\theta}) = \frac{1}{1-\gamma}\,\mathbb{E}_{S\sim\eta_\pi,\,A\sim\pi(\cdot|S;\boldsymbol{\theta})}\Bigl[q_\pi(S,A)\nabla_{\boldsymbol{\theta}}\log\pi(A|S;\boldsymbol{\theta})\Bigr]
$$

其中 $`\rho_\pi(s) \triangleq \sum_{t=0}^\infty \gamma^t \Pr(S_t=s \mid S_0\sim d_0,\pi)`$ 为折现访问测度，$`\eta_\pi(s) \triangleq (1-\gamma)\rho_\pi(s)`$ 为归一化折现状态分布（平均奖励目标 $`\bar{r}_\pi`$ 下形式相同，仅将 $`\eta_\pi`$ 换为 $`d_\pi`$ 并去掉前系数 $`1/(1-\gamma)`$）。

**证明**

对 $`v_\pi(s) = \sum_a \pi(a|s;\boldsymbol{\theta})q_\pi(s,a)`$ 求梯度并应用乘积法则：

$$
\nabla_{\boldsymbol{\theta}} v_\pi(s) = \sum_{a\in\mathcal{A}} \Bigl[q_\pi(s,a)\nabla_{\boldsymbol{\theta}}\pi(a|s;\boldsymbol{\theta}) + \pi(a|s;\boldsymbol{\theta})\nabla_{\boldsymbol{\theta}} q_\pi(s,a)\Bigr]
$$

展开 $`q_\pi(s,a) = r(s,a) + \gamma\sum_{s'} p(s'|s,a)v_\pi(s')`$。因为环境期望奖励 $`r(s,a)`$ 与转移概率 $`p(s'|s,a)`$ 均与 $`\boldsymbol{\theta}`$ 无关，求导直接穿过它们落到后继状态值上，得 $`\nabla_{\boldsymbol{\theta}} q_\pi(s,a) = \gamma\sum_{s'} p(s'|s,a)\nabla_{\boldsymbol{\theta}} v_\pi(s')`$。记短手 $`\psi(s) \triangleq \sum_a q_\pi(s,a)\nabla_{\boldsymbol{\theta}}\pi(a|s;\boldsymbol{\theta})`$ 与一步转移核 $`P_\pi(s'|s) = \sum_a \pi(a|s;\boldsymbol{\theta})p(s'|s,a)`$，代回即得自相似递推：

$$
\nabla_{\boldsymbol{\theta}} v_\pi(s) = \psi(s) + \gamma\sum_{s'\in\mathcal{S}} P_\pi(s'|s)\nabla_{\boldsymbol{\theta}} v_\pi(s')
$$

反复向前展开右端递推项（矩阵形式等价于诺依曼级数 $`(\mathbf{I}-\gamma\mathbf{P}_\pi)^{-1} = \sum_{k=0}^\infty \gamma^k\mathbf{P}_\pi^k`$），再按 $`d_0(s)`$ 加权并交换求和次序：

$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \sum_s d_0(s)\sum_{k=0}^\infty \gamma^k\sum_x \Pr(S_k=x\mid S_0=s,\pi)\psi(x) = \sum_{x\in\mathcal{S}} \rho_\pi(x)\sum_{a\in\mathcal{A}} q_\pi(x,a)\nabla_{\boldsymbol{\theta}}\pi(a|x;\boldsymbol{\theta})
$$

最后施展对数导数技巧（Log-Derivative Trick）$`\nabla_{\boldsymbol{\theta}}\pi = \pi\nabla_{\boldsymbol{\theta}}\log\pi`$ 并代入 $`\rho_\pi(x) = \frac{1}{1-\gamma}\eta_\pi(x)`$，即得期望形式，全程未出现 $`\nabla_{\boldsymbol{\theta}} p(s'|s,a)`$ 与 $`\nabla_{\boldsymbol{\theta}}\eta_\pi(x)`$。证毕。

用完整轨迹的无偏蒙特卡洛回报 $`G_t`$ 替代 $`q_\pi(S_t,A_t)`$，即得到 Ronald Williams（1992）的 REINFORCE 随机梯度上升算法 [[9]](https://doi.org/10.1007/BF00992696)：

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \alpha_t\,\gamma^t G_t\,\nabla_{\boldsymbol{\theta}}\log\pi(A_t|S_t;\boldsymbol{\theta}_t)
$$

其中 $`\nabla_{\boldsymbol{\theta}}\log\pi = \frac{\nabla_{\boldsymbol{\theta}}\pi}{\pi}`$ 兼具方向与采样均衡双重含义：分子按回报推升好动作、压低坏动作，分母 $`\pi`$ 自动对低频被抽中却拿高回报的稀有动作放大推力，保证期望更新严格无偏。

### 3.3 基线不变性定理与最小方差最优基线

纯 REINFORCE 承受整条轨迹的累积噪声与恒定奖励偏置。Williams（1992）提出减去状态基线 $`b(s)`$ [[9]](https://doi.org/10.1007/BF00992696)，Greensmith、Bartlett 与 Baxter（2004）导出方差最小的解析最优基线 [[11]](https://jmlr.org/papers/v5/greensmith04a.html)。

**定理 2（基线不变性与最小方差最优基线定理）**
设 $`b: \mathcal{S}\to\mathbb{R}`$ 为任意仅依赖状态 $`s`$（与动作 $`a`$ 无关）的标量函数，记 $`\mathbf{g}(S,A;b) \triangleq (q_\pi(S,A)-b(S))\nabla_{\boldsymbol{\theta}}\log\pi(A|S;\boldsymbol{\theta})`$。则：
1. **期望不变性**：对任意 $`b(s)`$ 均有 $`\mathbb{E}_{S\sim\eta_\pi,A\sim\pi}[\mathbf{g}(S,A;b)] = (1-\gamma)\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})`$；
2. **最小方差最优基线**：使条件总方差 $`\mathrm{Tr}(\mathrm{Cov}(\mathbf{g}\mid S=s))`$ 最小的唯一基线为：
   $$
   b^*(s) = \frac{\mathbb{E}_{A\sim\pi(\cdot|s)}\bigl[\|\nabla_{\boldsymbol{\theta}}\log\pi(A|s;\boldsymbol{\theta})\|_2^2\, q_\pi(s,A)\bigr]}{\mathbb{E}_{A\sim\pi(\cdot|s)}\bigl[\|\nabla_{\boldsymbol{\theta}}\log\pi(A|s;\boldsymbol{\theta})\|_2^2\bigr]}
   $$

**证明**

固定状态 $`s`$，因 $`b(s)`$ 不依赖动作 $`a`$ 可提至求和号外，计算基线项条件期望：

$$
\mathbb{E}_{A\sim\pi(\cdot|s)}\bigl[b(s)\nabla_{\boldsymbol{\theta}}\log\pi(A|s;\boldsymbol{\theta})\bigr] = b(s)\sum_{a\in\mathcal{A}}\pi(a|s;\boldsymbol{\theta})\frac{\nabla_{\boldsymbol{\theta}}\pi(a|s;\boldsymbol{\theta})}{\pi(a|s;\boldsymbol{\theta})} = b(s)\nabla_{\boldsymbol{\theta}}\Bigl(\sum_{a\in\mathcal{A}}\pi(a|s;\boldsymbol{\theta})\Bigr) = b(s)\nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}
$$

故期望梯度严格不变。再记 $`\mathbf{s}(a) \triangleq \nabla_{\boldsymbol{\theta}}\log\pi(a|s;\boldsymbol{\theta})`$。因方差分解 $`\mathrm{Tr}(\mathrm{Cov}(\mathbf{g}\mid s)) = \mathbb{E}[\|\mathbf{g}\|_2^2] - \|\mathbb{E}[\mathbf{g}]\|_2^2`$ 中第二项与 $`b`$ 无关，最小化总方差等价于最小化关于 $`b`$ 的严格凸二次函数 $`f(b) = \mathbb{E}[(q_\pi(s,A)-b)^2\|\mathbf{s}(A)\|_2^2]`$。令 $`\frac{\mathrm{d}f}{\mathrm{d}b} = -2\,\mathbb{E}[(q_\pi(s,A)-b)\|\mathbf{s}(A)\|_2^2] = 0`$，解得唯一极小点即为 $`b^*(s)`$。证毕。

在大规模神经网络中逐动作计算全参数梯度范数平方 $`\|\mathbf{s}(a)\|_2^2`$ 开销过高，工程上常将其近似为常权 1，此时 $`b^*(s)`$ 自然退化为状态值函数 $`v_\pi(s) = \mathbb{E}_{A\sim\pi}[q_\pi(s,A)]`$。

![减去状态值基线使梯度方差降四个数量级，学习平稳收敛](assets/19-function-approximation-policy-gradient-and-ac/fig-03.svg)

图 fig-03（第 4.2 节复算）表明：在含 +100 偏置的 4 动作任务上，状态值基线将总方差由 7,545.27 压至 0.6062（降 12,447 倍），已拿走理论最优基线（0.5931，降 12,721 倍）绝大部分收益，两条学习曲线几乎贴合着平稳攀至 2.39（逼近上限 2.50）。

### 3.4 Actor-Critic 演进谱系：QAC → A2C → Off-policy AC → DPG

用参数化值函数逼近器（Critic）借 TD 自举在线估价，驱动策略网络（Actor）单步更新，构成了 Konda 与 Tsitsiklis（1999）奠基的双时间尺度 Actor-Critic 框架 [[12]](https://proceedings.neurips.cc/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)（Sutton 等人 1999 证明当 Critic 特征满足兼容条件 $`\nabla_{\mathbf{w}}\hat{q} = \nabla_{\boldsymbol{\theta}}\log\pi`$ 时，Critic 逼近不引入额外策略梯度偏差 [[10]](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)）。沿赵世钰教材第 10 章脉络，它演化出四类代表算法 [[1]](https://doi.org/10.1007/978-981-97-3944-8)。

#### 3.4.1 QAC（Action-Value Actor-Critic）

最简原型：Critic 用 Sarsa 式单步 TD 更新动作值 $`\hat{q}(s,a;\mathbf{w})`$，Actor 直接乘以 $`\hat{q}`$ 更新策略：

$$
\delta_t = r_{t+1} + \gamma\hat{q}(s_{t+1},a_{t+1};\mathbf{w}_t) - \hat{q}(s_t,a_t;\mathbf{w}_t), \qquad \mathbf{w}_{t+1} = \mathbf{w}_t + \alpha_w\delta_t\nabla_{\mathbf{w}}\hat{q}, \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \alpha_\theta\hat{q}(s_t,a_t;\mathbf{w}_t)\nabla_{\boldsymbol{\theta}}\log\pi
$$

QAC 实现了在线单步更新并借自举压低方差，但未扣除状态基线，整体偏置仍会放大梯度方差。

#### 3.4.2 A2C（Advantage Actor-Critic）

将定理 2 的状态值基线写入 Actor-Critic，定义优势函数 $`A_\pi(s,a) \triangleq q_\pi(s,a) - v_\pi(s)`$。利用一步贝尔曼关系，基于状态值的单步 TD 误差 $`\delta_t \triangleq R_{t+1} + \gamma v_\pi(S_{t+1}) - v_\pi(S_t)`$ 满足条件无偏恒等式：

$$
\mathbb{E}\bigl[\delta_t \mid S_t=s,\, A_t=a\bigr] = \mathbb{E}\bigl[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t=s,\, A_t=a\bigr] - v_\pi(s) = q_\pi(s,a) - v_\pi(s) = A_\pi(s,a)
$$

因此整个 A2C 只需维护一套状态值 Critic 网络 $`\hat{v}(s;\mathbf{w})`$，同一份单步 TD 误差 $`\delta_t = r_{t+1} + \gamma\hat{v}(s_{t+1};\mathbf{w}_t) - \hat{v}(s_t;\mathbf{w}_t)`$ 同时驱动 Critic 与 Actor 更新：

$$
\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha_w\delta_t\nabla_{\mathbf{w}}\hat{v}(s_t;\mathbf{w}_t), \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \alpha_\theta\delta_t\nabla_{\boldsymbol{\theta}}\log\pi(a_t|s_t;\boldsymbol{\theta}_t)
$$

#### 3.4.3 Off-policy Actor-Critic 与重要性采样 ESS 红线

A2C 严格要求在线新鲜采样。为复用由行为策略 $`\beta(a|s)`$（满足支撑覆盖 $`\pi>0 \implies \beta>0`$）采集的数据，Degris、White 与 Sutton（2012）承接 [MATH-05](./05-probability-bayes-and-heavy-tails.md) 的重要性采样恒等式提出 Off-policy Actor-Critic（Off-PAC）[[14]](https://arxiv.org/abs/1205.4839)，在动作层乘入单步比率 $`\rho_t = \frac{\pi(a_t|s_t;\boldsymbol{\theta}_t)}{\beta(a_t|s_t)}`$：

$$
\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha_w\rho_t\delta_t\nabla_{\mathbf{w}}\hat{v}(s_t;\mathbf{w}_t), \qquad \boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t + \alpha_\theta\rho_t\delta_t\nabla_{\boldsymbol{\theta}}\log\pi(a_t|s_t;\boldsymbol{\theta}_t)
$$

用单步比率 $`\rho_t`$ 替代整轨连乘 $`\prod_{k=0}^t\rho_k`$ 虽避开了多步爆炸，但重要性权重自身对策略偏移极为敏感。衡量加权样本实际等效独立样本数的标准指标是 Kish 有效样本量（ESS）[[16]](https://arxiv.org/abs/1809.04129)：

$$
\widehat{\mathrm{ESS}} = \frac{(\sum_{i=1}^N w_i)^2}{\sum_{i=1}^N w_i^2}, \qquad \frac{\mathrm{ESS}_{\mathrm{asymp}}}{N} = \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1+\mathrm{Var}_q(w)}
$$

在一维高斯偏移 $`p=\mathcal{N}(\Delta,1)`$、$`q=\mathcal{N}(0,1)`$ 下，有 $`D_{\mathrm{KL}}(p\|q)=\frac{1}{2}\Delta^2`$ 与 $`\mathbb{E}_q[w^2]=\exp(\Delta^2)`$，故理论有效样本占比满足闭式指数衰减律 $`\mathrm{ESS}_{\mathrm{asymp}}/N = \exp(-\Delta^2) = \exp(-2 D_{\mathrm{KL}}(p\|q))`$。

![分布偏移增大时，重要性采样有效样本量按指数坍缩](assets/19-function-approximation-policy-gradient-and-ac/fig-04.svg)

图 fig-04 揭示了这条红线：偏移仅达 $`\Delta=1.0`$（KL = 0.5），有效样本就跌去六成多（剩 36.8%）；到 $`\Delta=2.0`$ 时理论仅剩 1.8%。若对 $`T`$ 步轨迹连乘比率，ESS 更按单步二阶矩 $`m_2^{-T}`$ 迅速归零。这正是下一章 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 中 PPO 对 $`\rho_t`$ 施加硬截断与 KL 惩罚的直接数学前因。

#### 3.4.4 确定性策略梯度（DPG）

针对高维连续动作空间，Silver 等人（2014）将策略写为确定性可微映射 $`a = \mu(s;\boldsymbol{\theta})`$（随机策略方差趋零的极限），证明 On-policy 状态分布 $`\rho_\mu`$ 下的精确梯度由链式法则直接穿过 Critic 的动作输入求得；在 Off-policy 行为分布 $`\rho_\beta`$ 下沿用 Degris 等人（2012）忽略 $`\nabla_{\boldsymbol{\theta}}q_\mu`$ 项的近似形式，写作 [[15]](https://proceedings.mlr.press/v32/silver14.html)：

$$
\nabla_{\boldsymbol{\theta}} J_\beta(\boldsymbol{\theta}) \approx \mathbb{E}_{S\sim\rho_\beta}\Bigl[\nabla_{\boldsymbol{\theta}}\mu(S;\boldsymbol{\theta})\,\nabla_a q_\mu(S,a)\big|_{a=\mu(S;\boldsymbol{\theta})}\Bigr]
$$

期望不再对高维动作空间积分，不仅方差大降，且天然兼容加噪探索的 Off-policy 经验回放而无需重要性比率 $`\rho_t`$，结合深度网络与软更新目标网络即演化为 DDPG 与 TD3。

![六大深度强化学习核心范式五维对照：方差与偏移的权衡](assets/19-function-approximation-policy-gradient-and-ac/fig-05.svg)

图 fig-05 将六大范式放在五维坐标下逐项对齐，每条路线的结构短板恰好对应下一条路线的破局点。

---

## 第 4 章 · Python 数值实证与边界条件拆解

本节全部数值均由零第三方依赖的纯 Python 标准库脚本复算，精确检验第 2–3 章的四组机制。

### 4.1 实证一：Baird 7 状态星型反例的谱分析与三路对照

按第 2.3 节构造 7×8 特征矩阵 $`\mathbf{\Phi}`$、初值 $`\mathbf{w}_0=(1,1,1,1,1,1,10,1)^\top`$（$`\|\mathbf{w}_0\|_2 = 10.3441`$，初始 RMSVE = 5.3184）、$`\gamma=0.99, \alpha=0.01`$（TDC 取 $`\alpha_{\mathrm{tdc}}=0.005, \beta_{\mathrm{tdc}}=0.05`$）：

```python
# Expected Off-policy semi-gradient TD: A_off = Phi^T D_b (gamma P_pi - I) Phi
for i in range(7):
    for r in range(8):
        for c in range(8):
            A_off[r][c] += (1.0 / 7.0) * phi[i][r] * (gamma * phi[6][c] - phi[i][c])
```

| 步数 $`k`$ | Off-TD $`\lVert\mathbf{w}_k\rVert_2`$ | Off-TD RMSVE | Off $`w_8`$ | On-TD $`\lVert\mathbf{w}_k\rVert_2`$ | On-TD RMSVE | TDC $`\lVert\mathbf{w}_k\rVert_2`$ | TDC RMSVE |
|---|---|---|---|---|---|---|---|
| 0 | 10.3441 | 5.3184 | 1.0000 | 10.3441 | 5.3184 | 10.3441 | 5.3184 |
| 100 | 16.8263 | 19.5455 | 9.6271 | 9.5999 | 4.2042 | 9.0168 | 3.3230 |
| 200 | 29.6495 | 38.6052 | 20.7497 | 9.1894 | 3.4134 | 8.7924 | 2.2833 |
| 400 | 70.9503 | 94.8160 | 53.3746 | 8.8499 | 2.4587 | 8.7623 | 1.9483 |
| 600 | 140.0455 | 187.0337 | 106.7986 | 8.7524 | 1.9779 | 8.7610 | 1.9350 |
| 800 | 253.0969 | 337.3321 | 193.8028 | 8.7221 | 1.7242 | 8.7610 | 1.9354 |
| 1,000 | 436.8560 | 581.3551 | 335.0012 | 8.7102 | 1.5774 | 8.7610 | 1.9355 |

三项线性代数检验结果与理论严丝合缝：
- **谱半径越界**：收敛幂迭代算得 $`\lambda_{\max}(\mathbf{A}_{\mathrm{off}}) = +0.239250`$，使 $`\mathbf{I}+0.01\mathbf{A}_{\mathrm{off}}`$ 谱半径达 1.002393（> 1 触发指数发散）；而 On-policy 对称部分经 Jacobi 特征分解精确检验为半负定，除 1 维零空间特征值 0 外，有效子空间 $`\ker(\mathbf{\Phi})^\perp`$ 上最大非零特征值为 $`-0.016150 < 0`$。
- **零空间投影下界 8.63**：$`\mathbf{\Phi}\in\mathbb{R}^{7\times 8}`$ 存在 1 维零空间 $`\ker(\mathbf{\Phi}) = \mathrm{span}\{(-1,-1,-1,-1,-1,-1,-4,2)^\top\}`$，所有梯度更新与之正交，故初值零空间投影范数 $`44/\sqrt{26} \approx 8.6291`$ 永不改变；On-policy TD 与 TDC 只需把值误差 RMSVE 压向 0，范数自然收束在 8.63 上方。
- **TDC 慢模态边界**：TDC 在 1,000 步内将 RMSVE 从 5.3184 降至 1.9355 并根除发散，但在全 1 常值方向上 MSPBE 曲率按 $`(1-\gamma)^2 = 10^{-4}`$ 缩放，因此后期收敛极慢（与 Sutton & Barto 第 11.7 节一致 [[2]](http://incompleteideas.net/book/the-book-2nd.html)）。

### 4.2 实证二：Softmax 策略梯度基线不变性与四数量级降方差

4 动作 Softmax 策略初参 $`\boldsymbol{\theta}=(0.3, 0.1, -0.1, -0.3)^\top`$（$`\boldsymbol{\pi}=(0.3292, 0.2695, 0.2207, 0.1807)`$），含 +100 偏置均值 $`\mathbf{q}=(100.0, 100.8, 101.5, 102.5)`$ 并叠加高斯噪声 $`\sigma=0.5`$，精确解析梯度为 $`(-0.328597, -0.053425, 0.110718, 0.271305)^\top`$。以 $`N=50,000`$ 采样对比三种基线：

| 基线配置 | 基线 $`b`$ | 解析总方差 | 降方差倍率 | 50,000 次 MC 样本均值 | 50,000 次 MC 方差 |
|---|---|---|---|---|---|
| 无基线（+100 偏置） | 0.0000 | 7,545.2674 | 1.0× | `(-0.1860, 0.0054, 0.0796, 0.1010)` | 7,539.4639 |
| 状态值基线 $`v_\pi`$ | 100.9982 | 0.6062 | 12,446.7× | `(-0.3255, -0.0523, 0.1094, 0.2684)` | 0.5995 |
| 理论最优基线 $`b^*`$ | 101.1314 | 0.5931 | 12,721.2× | `(-0.3257, -0.0523, 0.1094, 0.2686)` | 0.5874 |
| 无基线（零偏置对照） | 0.0000 | 1.5374 | 1.0×（零偏置） | 期望真值同上 | — |

即便样本数达 50,000，无基线均值标准误仍有 $`\sqrt{7545/50000} \approx 0.39`$，第一分量 `-0.1860` 偏离真值逾四成；状态值基线与最优基线则全部精准命中真值。零偏置对照下，状态值基线仍降方差 2.54 倍，最优基线 $`b^*=1.1314`$ 再低约 2%。50 种子、250 步 REINFORCE 实测（fig-03）中，无基线被迫缩步长至 0.002，250 步仅挪至 1.0288；两种基线以步长 0.05 稳步攀升至 2.3942（上限 2.5000）。

### 4.3 实证三：重要性采样 Kish ESS 随偏移与步长的指数坍缩

每组采样 $`N=20,000`$，Part A 测高斯偏移 $`\mathcal{N}(\Delta,1)/\mathcal{N}(0,1)`$，Part B 测 $`T`$ 步二元轨迹 $`\pi(1)=0.7`$ vs $`\beta(1)=0.5`$（单步二阶矩 $`\mathbb{E}_\beta[\rho_t^2]=1.16`$）：

| Part A：偏移 $`\Delta`$ | $`D_{\mathrm{KL}}`$ | 理论 $`e^{-\Delta^2}`$ | 实测 $`\widehat{\mathrm{ESS}}/N`$ | 最大权重占比 | Part B：步长 $`T`$ | 理论 $`1.16^{-T}`$ | 实测 $`\widehat{\mathrm{ESS}}/N`$ | 最大权重占比 |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 1.0000 | 1.0000 | 0.005% | 1 | 0.8621 | 0.8621 | 0.007% |
| 0.5 | 0.125 | 0.7788 | 0.7773 | 0.048% | 5 | 0.4761 | 0.4715 | 0.027% |
| 1.0 | 0.500 | 0.3679 | 0.3629 | 0.128% | 10 | 0.2267 | 0.2308 | 0.148% |
| 1.5 | 1.125 | 0.1054 | 0.0958 | 0.695% | 20 | 0.0514 | 0.0501 | 1.795% |
| 2.0 | 2.000 | 0.0183 | 0.0296 | 1.757% | 40 | 0.0026 | 0.0037 | 8.926% |
| 2.5 | 3.125 | 0.0019 | 0.0081 | 5.434% | — | — | — | — |

注意在 $`\Delta=2.5`$ 与 $`T=40`$ 的深偏移区，经验 Kish 估计（0.0081 与 0.0037）反高于理论值（0.0019 与 0.0026）：因为重尾权重下 20,000 个有限样本尚未抽到真正支配二阶矩的罕见尾部事件，经验 ESS 会乐观高估残余样本量，却已显示单条样本独占 5.43% 至 8.93% 总权重。

### 4.4 实证四：4 状态随机链 MDP 上 A2C 与 REINFORCE 收敛对比

4 状态链状 MDP（非终止态 $`s_0,s_1,s_2`$ 与终止态 $`s_3`$，10% 反向滑移，步费 -0.1，终点奖 +10.0，$`\gamma=0.95`$）精确最优值 $`\mathbf{v}^*=(8.5230, 9.1384, 9.8581, 0.0)^\top`$。将初态策略故意偏向错误方向（初始 $`v_{\pi_0}(s_0)=0.0953`$），在 40 种子、300 回合上对比在线单步 A2C（$`\alpha_w=0.20, \alpha_\theta=0.15`$）与无基线 REINFORCE（$`\alpha=0.02`$）：

```python
# One-step online A2C: Critic TD(0) error drives both Critic and Actor
delta = r + gamma * (0.0 if done else w_v[ns]) - w_v[s]
w_v[s] += alpha_w * delta
for act_i in (0, 1):
    theta[s][act_i] += alpha_th * I_disc * delta * ((1.0 if act_i == a else 0.0) - p[act_i])
```

| 回合数 | A2C $`v_\pi(s_0)`$ | REINFORCE $`v_\pi(s_0)`$ | 距最优值 8.5230 差距（A2C / REINFORCE） |
|---|---|---|---|
| 0 | 0.0953 | 0.0953 | 8.4277 / 8.4277 |
| 25 | 8.3300 | 3.5530 | 0.1930 / 4.9700 |
| 50 | 8.4070 | 6.0380 | 0.1160 / 2.4850 |
| 100 | 8.4474 | 7.4961 | 0.0756 / 1.0269 |
| 200 | 8.4795 | 7.9857 | 0.0435 / 0.5373 |
| 300 | 8.4933 ± 0.0060 | 8.1190 ± 0.4686 | 0.0297 / 0.4040 |

A2C 仅 25 回合便冲至最优值的 97.7%（8.3300），收官跨种子标准差低至 0.0060；无基线 REINFORCE 在 300 回合后均值仍落后且标准差高达 0.4686，稳定性相差近 78 倍。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】DeepMind DQN（Nature 2015）工程驯服 Atari 49 款游戏的致命三要素

2015 年，Mnih 等人在《Nature》发表的 DQN 用同一套卷积网络与超参数，仅凭 84×84 原始像素与得分在 49 款 Atari 2600 游戏上接受统一评测，逾半数游戏达到或超过人类专业测试员基线的 75% [[6]](https://doi.org/10.1038/nature14236)。论文消融实验清晰印证了第 2 章的理论判断：在 Breakout、Seaquest、Space Invaders 等多款游戏上，一旦同时移除经验回放（100 万条转移缓冲池）与目标网络（定期同步冻结参数），深度 Q-learning 得分明显退化甚至陷入崩溃；仅移除目标网络也会在长程高折现任务上引发显著失稳。面对致命三要素，打破样本相关性与冻结短期自举标签远比盲目堆大网络更关键。

### 5.2 【公开案例】从 A3C 并行去相关（ICML 2016）到 DPG 连续控制（ICML 2014）

仅隔一年，Mnih 等人在 ICML 2016 提出异步优势 Actor-Critic（A3C）[[13]](https://proceedings.mlr.press/v48/mniha16.html)，彻底抛弃吃内存的经验回放池，改为在多核 CPU 上启动多个异步工作线程（Actor-Learners）分别与独立环境副本交互，借不同轨迹阶段天然冲散样本时序相关性，让严格 On-policy 的优势 Actor-Critic 在仅用一半 CPU 训练墙钟时间的情况下超越依赖 GPU 的经典 DQN 变体（同步批量版即现代 A2C）。而在高维连续控制赛道，Silver 等人在 ICML 2014 推出的确定性策略梯度（DPG）[[15]](https://proceedings.mlr.press/v32/silver14.html) 在 20 至 50 维连续动作任务中沿 Critic 的动作偏导 $`\nabla_a\hat{q}`$ 链式反传，省去高维动作积分并原生支持 Off-policy 经验回放，大幅超越随机策略梯度，直接催生了 DDPG 与 TD3。

### 5.3 【示意】在线大模型推理路由中的 Off-policy 策略梯度评估与 ESS 熔断

以下为按机制构造的示意算例。设想一个大模型推理流量路由服务：面对不同复杂度的请求状态 $`s`$，路由策略 $`\pi(a|s;\boldsymbol{\theta})`$ 在四个模型档位（轻量、均衡、深度推理、旗舰）间分配概率，最大化「任务正确率 − 延迟与算力成本」。团队希望基于上一版日志策略 $`\beta`$ 每日采集的 100 万条交互日志做 Off-policy 离线策略迭代。

本章数学原理可直接沉淀为三条上线护栏：
1. **状态值基线扣除请求难易度偏置**：简单问答平均分接近 95，复杂代码只有 40；必须先拟合状态值基线 $`\hat{v}(s;\mathbf{w})`$ 扣除基础分，按优势 $`r-\hat{v}(s;\mathbf{w})`$ 算梯度，避免简单高分流量淹没复杂请求的真实档位优劣。
2. **Kish ESS 实时熔断拦截过冲**：每轮更新前在验证集统计单步比率 $`w_i = \pi(a_i|s_i;\boldsymbol{\theta})/\beta(a_i|s_i)`$，一旦 $`\widehat{\mathrm{ESS}}/N`$ 跌破 20% 或单条最大权重超过 1%，立刻触发早停，防止策略在少数离群权重主导下跑偏。
3. **多轮调用链禁用无约束连乘比率**：若决策扩展为 $`T=10`$ 轮工具调用链，整轨连乘比率会使 ESS 迅速滑向个位数百分比，必须切换为单步 TD 优势配合比率截断（PPO Clip）或参考策略 KL 惩罚。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：半梯度 TD(0) 丢掉了目标项导数，为什么不干脆用真梯度下降去最小化贝尔曼误差 $`J_{\mathrm{BE}}(\mathbf{w})`$？**

有三个硬障碍：第一，对 $`J_{\mathrm{BE}}`$ 求真梯度含两个条件期望乘积，需要同状态两次独立采样后继状态（双采样难题），真实环境无法提供；第二，受限函数空间里 $`J_{\mathrm{BE}}`$ 往往无零点，且其解在值误差意义下常不如投影贝尔曼不动点；第三，特征重叠时贝尔曼误差本身可能无法从数据唯一辨识，而 PBE 在特征空间内完全可辨识。因此 Off-policy 理论修正走的是最小化 MSPBE 的 TDC/GTD2 路线 [[7]](https://doi.org/10.1145/1553374.1553501)。

**Q2：第 4.1 节 Baird 反例中真值全是 0，为何收敛的 On-policy TD 和 TDC 权重范数停在 8.71 和 8.76 而非 0？**

Baird 反例用 8 个权重表示 7 个状态，$`\mathbf{\Phi}\in\mathbb{R}^{7\times 8}`$ 存在 1 维零空间 $`\ker(\mathbf{\Phi})=\mathrm{span}\{(-1,-1,-1,-1,-1,-1,-4,2)^\top\}`$，零空间内任意向量均满足 $`\mathbf{\Phi}\mathbf{z}=\mathbf{0}`$。线性 TD 与 TDC 的每次更新都严格正交于零空间，初值零空间分量（范数 8.6291）永远不变。检验函数逼近收敛性应看值误差 RMSVE $`\|\mathbf{\Phi}\mathbf{w}\|_{\mathbf{D}}`$，或检查加 $`\ell_2`$ 衰减后的权重。

**Q3：既然减去状态基线 $`b(s)`$ 零偏差，若减去动作相关基线 $`b(s,a)`$（如 $`\hat{q}(s,a)`$）岂不降方差更狠？**

会直接引入系统偏差。定理 2 把 $`b`$ 提出对动作 $`a`$ 的求和号，唯一依据是 $`b`$ 不依赖 $`a`$，才得到 $`\sum_a\nabla_{\boldsymbol{\theta}}\pi = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}`$。一旦 $`b(s,a)`$ 依赖动作 $`a`$，偏移项 $`\sum_a b(s,a)\nabla_{\boldsymbol{\theta}}\pi`$ 一般不为零——极端地取 $`b(s,a)=q_\pi(s,a)`$ 会把方差和真实梯度一并归零。使用动作相关控制变量必须解析补回该期望项。

**Q4：A2C 用单步 TD 误差 $`\delta_t`$ 估优势，既然在真值 $`v_\pi`$ 下无偏，A2C 梯度就是完全无偏的吗？**

仅当 Critic 完美等于当前策略的真实状态值 $`\hat{v}\equiv v_\pi`$ 时才无偏。训练中 Critic 始终带着函数逼近误差与跟踪滞后，后继状态估值偏差会直接灌入 Actor 更新方向。A2C 的本质是用可控小偏差换取大幅方差下降；下一章 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 的广义优势估计（GAE）将在单步 TD 与整轨 MC 之间做指数加权折中。

**Q5：经验回放让 DQN 如此成功，为什么不能直接给 A2C 套个经验回放池？**

A2C 的推导严格依赖 On-policy 前提：状态分布 $`\eta_\pi`$、动作采样 $`\pi`$ 与 Critic 估值对象均为当前最新策略。直接抽旧策略轨迹喂给 A2C 会同时破坏分布权重与优势符号。安全复用旧样本必须乘上重要性比率 $`\rho_t = \pi/\beta`$ 并加截断约束（Off-policy AC、V-trace 或 PPO），或改走原生 Off-policy 的 DPG/DDPG 与 SAC。

### 6.2 深度强化学习选型决策树与工程师自检清单

![深度强化学习选型三问：先定动作空间，再控采样方差](assets/19-function-approximation-policy-gradient-and-ac/fig-06.svg)

结合图 fig-06 的选型路径，上线或排查深度强化学习任务前建议逐项核对以下八条边界：

| 序号 | 检查维度 | 必问自检问题 | 典型失稳信号 |
|---|---|---|---|
| 1 | 致命三要素 | 是否同时叠加了函数逼近、自举与 Off-policy | 权重范数与 Q 值无界膨胀 |
| 2 | 去相关与冻结 | 值方法是否启用经验回放与定期同步的目标网络 | Loss 周期尖峰、策略退化 |
| 3 | 特征与零空间 | 特征是否归一化，评估是否看值误差而非裸权重范数 | 步长极敏感、误判未收敛 |
| 4 | 奖励偏置与基线 | 策略梯度是否减去仅依赖状态的基线或做优势标准化 | 正偏置下梯度方差淹没信号 |
| 5 | 基线动作无关性 | 自定义基线是否混入了当前动作 $`a`$ 的信息 | 梯度系统性跑偏、早熟坍缩 |
| 6 | 双时间尺度配比 | Actor 与 Critic 学习率是否匹配（Critic 略快或同级） | Critic 滞后拖垮 Actor 方向 |
| 7 | 重要性比率与 ESS | Off-policy 复用旧样本时是否监控 $`\rho_t`$ 与 Kish ESS | 少数离群权重主导整批梯度 |
| 8 | 连续动作范式 | 高维连续动作是否误用离散 `argmax` 或无约束高方差探索 | 推理极慢、动作方差过高 |

---

## 延伸阅读

- **投影几何与特征谱底座**：[MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md) 深入展开了本章 $`\Pi_{\mathbf{D}}`$ 正交投影与特征谱稳定性的几何直觉。
- **重要性采样与概率方差**：[MATH-05｜工程数学底座｜概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱](./05-probability-bayes-and-heavy-tails.md) 铺垫了 Off-policy AC 与 Kish ESS 分析所依赖的重要性采样理论。
- **压缩映射与无模型基础**：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md)、[MATH-10｜优化与随机逼近｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md) 与 [MATH-18｜决策与强化学习对齐｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md) 构成了本章直接承接的前置三部曲。
- **收官压轴——大模型后训练对齐**：[MATH-20｜决策与强化学习对齐｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md) 将接过本章的策略梯度、优势基线与重要性比率，推导 PPO Clip、GAE、DPO 闭式解与砍掉 Critic 网络的 GRPO。

---

## 参考文献

[1] Shiyu Zhao. Mathematical Foundations of Reinforcement Learning (2025) [https://doi.org/10.1007/978-981-97-3944-8](https://doi.org/10.1007/978-981-97-3944-8)

[2] Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An Introduction (2018) [http://incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)

[3] Leemon Baird. Residual Algorithms: Reinforcement Learning with Function Approximation (1995) [https://doi.org/10.1016/B978-1-55860-377-6.50013-X](https://doi.org/10.1016/B978-1-55860-377-6.50013-X)

[4] John N. Tsitsiklis and Benjamin Van Roy. An Analysis of Temporal-Difference Learning with Function Approximation (1997) [https://doi.org/10.1109/9.580874](https://doi.org/10.1109/9.580874)

[5] Long-Ji Lin. Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching (1992) [https://doi.org/10.1007/BF00992699](https://doi.org/10.1007/BF00992699)

[6] Volodymyr Mnih et al. Human-level control through deep reinforcement learning (2015) [https://doi.org/10.1038/nature14236](https://doi.org/10.1038/nature14236)

[7] Richard S. Sutton, Hamid Reza Maei, Doina Precup, Shalabh Bhatnagar, David Silver, Csaba Szepesvári, and Eric Wiewiora. Fast Gradient-Descent Methods for Temporal-Difference Learning with Linear Function Approximation (2009) [https://doi.org/10.1145/1553374.1553501](https://doi.org/10.1145/1553374.1553501)

[8] Richard S. Sutton, A. Rupam Mahmood, and Martha White. An Emphatic Approach to the Problem of Off-policy Temporal-Difference Learning (2016) [https://jmlr.org/papers/v17/14-488.html](https://jmlr.org/papers/v17/14-488.html)

[9] Ronald J. Williams. Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning (1992) [https://doi.org/10.1007/BF00992696](https://doi.org/10.1007/BF00992696)

[10] Richard S. Sutton, David McAllester, Satinder Singh, and Yishay Mansour. Policy Gradient Methods for Reinforcement Learning with Function Approximation (1999) [https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)

[11] Evan Greensmith, Peter L. Bartlett, and Jonathan Baxter. Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning (2004) [https://jmlr.org/papers/v5/greensmith04a.html](https://jmlr.org/papers/v5/greensmith04a.html)

[12] Vijay R. Konda and John N. Tsitsiklis. Actor-Critic Algorithms (1999) [https://proceedings.neurips.cc/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html](https://proceedings.neurips.cc/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

[13] Volodymyr Mnih et al. Asynchronous Methods for Deep Reinforcement Learning (2016) [https://proceedings.mlr.press/v48/mniha16.html](https://proceedings.mlr.press/v48/mniha16.html)

[14] Thomas Degris, Martha White, and Richard S. Sutton. Off-Policy Actor-Critic (2012) [https://arxiv.org/abs/1205.4839](https://arxiv.org/abs/1205.4839)

[15] David Silver, Guy Lever, Nicolas Heess, Thomas Degris, Daan Wierstra, and Martin Riedmiller. Deterministic Policy Gradient Algorithms (2014) [https://proceedings.mlr.press/v32/silver14.html](https://proceedings.mlr.press/v32/silver14.html)

[16] Víctor Elvira, Luca Martino, and Christian P. Robert. Rethinking the Effective Sample Size (2018) [https://arxiv.org/abs/1809.04129](https://arxiv.org/abs/1809.04129)

---

上一篇：[MATH-18｜决策与强化学习对齐｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md) · [目录](./README.md) · 下一篇：[MATH-20｜决策与强化学习对齐｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md)
