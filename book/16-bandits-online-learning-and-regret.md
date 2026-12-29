# MATH-16｜决策与强化学习对齐｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界

> **一句话**：多臂老虎机把「边试错边赚钱」抽象为单步序贯决策，信息论中的 KL 散度钉死了识别劣臂的速度上限，而乐观置信界、贝叶斯后验采样与指数乘法权重分别从频率、贝叶斯与博弈三条路径逼近这一极限。
>
> 🎯 **这篇解决什么问题**：
> - 为什么经典的 50/50 静态 A/B 实验虽能无偏估计效应，却会在短流量窗口里把一半流量送给劣策略，承受线性 $`\Omega(T)`$ 机会成本；
> - 为什么固定 $`\epsilon=0.1`$-greedy 在长周期持续累加线性后悔，而按 $`5/t`$ 快速衰减探索又会在部分运行中锁死次优臂；
> - 为什么 5 臂有限时间实测里 UCB1 绝对后悔高于 Thompson Sampling，以及 Hoeffding 常数系数和延迟反馈分别扮演什么角色；
> - 为什么平稳环境极稳的 UCB1 一遇三段式奖励翻转便在后半程锁死（最优臂占比跌至 5.00%），而随机化 EXP3 如何守住极小极大界。
>
> 阅读路径与实证说明：第 1 章从三个在线切流困惑切入探索-利用矛盾；第 2–3 章建立伪后悔、置信上界、Beta 后验与脊回归椭球视角并推导四条核心定理；第 4 章用纯 Python 标准库复算四组实证；第 5–6 章剖析公开工业案例、LLM 路由示意与直觉 Q&A。所有数值经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（后悔分解与信息论下界）**：期望伪后悔满足 $`R_T = \sum_{a=1}^{K}\Delta_a \mathbb{E}[N_T(a)]`$；Lai 与 Robbins（1985）证明任何一致优良策略都受限于 $`\liminf_{T\to\infty}\frac{R_T}{\ln T} \ge \sum_{\Delta_a>0}\frac{\Delta_a}{D_{\mathrm{KL}}(\mu_a\|\mu^*)}`$ [[2]](https://doi.org/10.1016/0196-8858%2885%2990002-8)。
  - 这一极限将最优决策速度与 [MATH-06](./06-information-theory-entropy-and-kl.md) 的 KL 散度直接相连。
- **结论 2（固定探索的线性代价）**：固定 $`\epsilon`$-greedy 必付 $`R_T \ge \frac{\epsilon}{K}(\sum_a \Delta_a)(T-K) = \Omega(T)`$ 线性代价；而衰减过快的 $`\epsilon_t=\min(1,5/t)`$ 在 5 臂 30 种子下标准差高达 136.39，存在锁死次优臂的高方差风险。
- **结论 3（UCB1 与 Thompson 采样互补）**：由 Hoeffding 不等式 [[3]](https://doi.org/10.1080/01621459.1963.10500830) 导出的 UCB1 保证有限时间对数界 $`O(\sum \frac{\ln T}{\Delta_a})`$ [[4]](https://doi.org/10.1023/A:1013689704352) 且方差最低。
  - Beta-Bernoulli Thompson Sampling [[6]](https://doi.org/10.1093/biomet/25.3-4.285) 在有限时间大幅降低后悔、抗延迟批量反馈 [[7]](https://proceedings.neurips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html)，并渐近达到 Lai-Robbins 下界 [[8]](https://proceedings.mlr.press/v23/agrawal12.html) [[9]](https://arxiv.org/abs/1205.4217)。
- **结论 4（上下文特征突破全局上限）**：人群异质时，全局 Bandit 只能收敛到折中大众臂；LinUCB 维护脊回归置信椭球 [[10]](https://doi.org/10.1145/1772690.1772758) [[11]](https://proceedings.neurips.cc/paper/2011/hash/e1d5be1c7f2f456670de3d53c7b54f4a-Abstract.html)，在 Yahoo! 超过 3,300 万条新闻事件上取得 12.5% 点击率提升，本文 2 维实证相对提升 42.13%。
- **结论 5（非平稳对抗必须随机化）**：分布突变下，确定性历史均值算法易被大样本旧均值锁死；EXP3 结合 Hedge 乘法权重 [[12]](https://doi.org/10.1006/jcss.1997.1504) 与重要性加权估计，对任意有界序列守住 $`O(\sqrt{TK\ln K})`$ 极小极大界 [[5]](https://doi.org/10.1137/S0097539701398375)。

本篇是卷五「决策与强化学习对齐」的开篇：它承接 [MATH-05](./05-probability-bayes-and-heavy-tails.md) 的 Beta 共轭与重要性采样、[MATH-06](./06-information-theory-entropy-and-kl.md) 的 KL 散度以及 [MATH-15](./15-causal-inference-and-counterfactuals.md) 的静态 A/B 因果实验，将固定分流升级为自适应在线决策，也为下一章 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 引入状态转移与贝尔曼方程做好铺垫。

![从静态 A/B 到在线决策，每步跃迁都在放宽环境假设](assets/16-bandits-online-learning-and-regret/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 静态分流、固定探索与静态置信界为何失灵 | 机会成本、探索-利用权衡 | 促销切流、冷启推荐、热点翻转 |
| 第 2 章 | 如何用统一几何刻画 UCB、TS、LinUCB 与 EXP3 | 伪后悔、置信半径、Beta 后验、椭球 | 算法直觉建模与参数语义 |
| 第 3 章 | 极限在哪里、四条核心定理如何严谨推导 | KL 下界、Hoeffding、脊回归、势函数 | 后悔界核算与超参标定 |
| 第 4 章 | 四组机制的精确数值边界与交叉拐点是什么 | 30 种子仿真、2×2 求逆、三段翻转 | 复现 TS 胜出、UCB1 死锁与 LinUCB |
| 第 5 章 | 这些定理如何在工业推荐与 LLM 路由中落地 | Replay 评测、延迟反馈、特征路由 | Yahoo! 新闻、延迟广告与模型网关 |
| 第 6 章 | 高频直觉误区怎么破、上线前逐项核查什么 | 渐近 vs 有限时间、单步 vs MDP | 选型决策树与八项自检清单 |

---

## 第 1 章 · 动机与直觉：为什么工程上会在探索与利用之间反复踩坑

[MATH-15](./15-causal-inference-and-counterfactuals.md) 用随机对照 A/B 实验消除了混杂偏倚，得到平均处理效应的无偏估计。但在真实的在线业务与 AI 路由里，每一次把流量分给劣策略都会直接损失当下的点击、成交或服务质量，实验本身带着高昂的机会成本。

### 1.1 动机算例一：静态均分在短周期窗口里白烧机会成本

设大促前 48 小时上线 5 套候选落地页，真实转化率分别为 50%、45%、40%、30% 和 20%。若采用静态均分实验，每页固定分配 20% 流量跑满 5,000 次曝光再切全量，虽能精确估计各页均值，但实验期内有 4,000 次曝光落在了次优页上，白白损失的期望转化达 $`1000\times(0.05+0.10+0.20+0.30) = 650`$ 次。静态 A/B 测试把「收集数据」和「兑现收益」硬切为两段；在线决策则要求在总预算 $`T`$ 轮内边测边切流，在**利用**当前最优臂与**探索**低样本潜力臂之间持续权衡。

### 1.2 动机算例二：固定 $`\epsilon`$-greedy 长期失血，快速衰减却易锁死

一线最常写的切流策略是固定 $`\epsilon=0.10`$-greedy：90% 流量给当前最高均值臂，10% 均匀随机探索。即便跑到百万级请求、臂 0 已领先臂 4 整整 30 个百分点，它依然会把 2% 流量持续喂给转化率 20% 的劣臂，累积损失随 $`T`$ 线性增长。

若直接改成快速衰减 $`\epsilon_t = \min(1, 5/t)`$，隐患又转向另一端：一旦真正最优的臂 0 在前 10 次恰好遭遇低谷、经验均值低于次优臂 1，待 $`t > 500`$ 后单臂探索概率跌破千分之二，臂 0 几乎丧失翻盘机会。第 4 章的 30 种子实测显示，衰减 $`5/t`$ 的标准差高达 136.39（大于其均值 101.26），说明这种凭经验设定的衰减速率极不稳定。

### 1.3 动机算例三：忽略上下文异质性与假设平稳的两重盲区

即便换上置信上界算法（UCB1），生产环境仍有两类高频失效：
- **人群异质性**：若一半科技读者偏爱科技专题（点击率 0.75 vs 0.15）、一半体育读者偏好相反，而大众泛娱乐对两类人群均是 0.48，上下文无关算法只看全局边际均值 [0.45, 0.45, 0.48]，便会收敛到全站推泛娱乐，把两类读者的 0.75 个性化上限压低到 0.48 以下。
- **分布突变与对手操纵**：当某条臂在中期被拉取了大量低分，历史大样本均值会把它的置信半径压得极扁；一旦后期热点翻转令它重新成为全场最优，死守历史全量均值的 UCB1 便会彻底拒绝回头。

从静态分流到随机老虎机、再到上下文路由与对抗在线学习，每一步都在放宽环境假设，同时换取严格可证的数学后悔界（见 fig-01）。

---

## 第 2 章 · 形式化定义与置信区间、后验及椭球的几何视角

### 2.1 随机多臂老虎机与后悔分解

Herbert Robbins（1952）最早以序贯试验设计形式提出多臂老虎机 [[1]](https://doi.org/10.1090/S0002-9904-1952-09620-8)。一个 $`K`$ 臂随机老虎机包含动作集 $`\mathcal{A}=\{1,\dots,K\}`$ 及对应未知有界分布 $`\{\nu_1,\dots,\nu_K\}`$（支撑在 $`[0,1]`$，均值 $`\mu_a=\mathbb{E}_{X\sim\nu_a}[X]`$）。每轮 $`t=1,\dots,T`$ 中，决策器基于历史 $`\mathcal{H}_{t-1}`$ 选臂 $`A_t`$，仅观测到所选臂的独立奖励 $`X_t\sim\nu_{A_t}`$（部分反馈约束，其余 $`K-1`$ 臂的反事实奖励不可见）。

记最优均值 $`\mu^*=\max_a \mu_a`$、次优差距 $`\Delta_a=\mu^*-\mu_a\ge 0`$ 及截至第 $`T`$ 轮的拉取次数 $`N_T(a)=\sum_{t=1}^T \mathbb{I}[A_t=a]`$。定义期望伪后悔（Expected Pseudo-Regret）并应用期望线性性，立刻得到后悔分解引理 [[15]](https://doi.org/10.1017/9781108571401)：

$$
R_T = T\mu^* - \mathbb{E}\!\left[\sum_{t=1}^{T} X_t\right] = \sum_{a=1}^{K} \Delta_a \, \mathbb{E}\!\left[N_T(a)\right]
$$

这条恒等式把整个在线学习问题归约成一件事：精准控制每条劣臂（$`\Delta_a>0`$）的期望拉取次数 $`\mathbb{E}[N_T(a)]`$。只要次优臂仅拉 $`O(\ln T)`$ 次，平均每轮遗憾 $`R_T/T \to 0`$；反之任意劣臂被拉 $`\Omega(T)`$ 次，后悔即线性发散。

### 2.2 频率几何视角：面对不确定性的乐观主义（OFU）

频率派不直接比较有噪的点估计 $`\hat{\mu}_{a, N_t(a)}`$，而是在其周围构造高概率包含真值 $`\mu_a`$ 的置信区间 $`[\hat{\mu}_a - r_t(a),\, \hat{\mu}_a + r_t(a)]`$，其中 UCB1 取 Hoeffding 半径 $`r_t(a)=\sqrt{\frac{2\ln t}{N_t(a)}}`$，每轮选择区间右端点最大的臂：

$$
A_t = \arg\max_{a \in \mathcal{A}} \left(\hat{\mu}_{a, N_{t-1}(a)} + \sqrt{\frac{2\ln t}{N_{t-1}(a)}}\right)
$$

几何上，一条臂胜出仅有两种可能：经验均值真高（利用），或拉取次数少、半径宽到反超领跑者（探索）。一旦因后者被拉取，分母 $`N_t(a)`$ 增大使半径按 $`1/\sqrt{N}`$ 收缩：若是隐藏优臂，均值会爬升留住流量；若是真劣臂，一旦半径缩至小于 $`\Delta_a`$，右端点便跌回最优臂下方，算法自动停拉。

![Hoeffding 置信半径按 1/√N 收缩，驱动 UCB1 自主反超探索](assets/16-bandits-online-learning-and-regret/fig-03.svg)

如图 fig-03 所示，在 $`t=1000`$（单侧 Hoeffding 越界上界 $`t^{-4}=10^{-12}`$）下，臂 A（$`\hat{\mu}_A=0.50, N_A=400`$）的 UCB1 基准为 0.6858；臂 B（$`\hat{\mu}_B=0.35`$）在 $`N_B=20`$ 时半径宽达 0.8311，总分 1.1811 反超臂 A 触发探索；补拉至 $`N_B=200`$ 时半径缩至 0.2628，总分 0.6128 跌回臂 A 下方，探索自然终止。

### 2.3 贝叶斯几何视角：Beta 后验分布与概率匹配

William R. Thompson（1933）提出了贝叶斯随机化方案 [[6]](https://doi.org/10.1093/biomet/25.3-4.285)：承接 [MATH-05](./05-probability-bayes-and-heavy-tails.md) 的 Beta-Binomial 共轭，给每条伯努利臂赋均匀先验 $`\mathrm{Beta}(1,1)`$，观测 $`S_a`$ 次成功与 $`F_a`$ 次失败后，后验闭式更新为 $`\mathrm{Beta}(1+S_a,\, 1+F_a)`$。每轮从各臂当前后验独立采样 $`\tilde{\theta}_a \sim \mathrm{Beta}(1+S_a, 1+F_a)`$ 并拉取 $`A_t = \arg\max_a \tilde{\theta}_a`$。

这一机制等价于后验概率匹配：臂 $`a`$ 被选中的概率恰好等于当前后验信念下它是最优臂的概率：

$$
\mathbb{P}(A_t = a \mid \mathcal{H}_{t-1}) = \mathbb{P}\!\left(\theta_a = \max_{j \in \mathcal{A}} \theta_j \;\middle|\; \mathcal{H}_{t-1}\right)
$$

![Thompson 采样靠 Beta 后验自然收窄，无须手工调探索系数](assets/16-bandits-online-learning-and-regret/fig-04.svg)

图 fig-04 展示了 5 臂实证中 seed=0 的密度演化：早期 $`t=40`$ 时臂 0 呈宽胖的 $`\mathrm{Beta}(6,5)`$（均值 0.5455，标准差 0.1437），与其余臂大面积交叠。

至 $`t=600`$ 时，最优臂 0 累计拉取 276 次收窄为尖峰 $`\mathrm{Beta}(142,136)`$（均值 0.5108，标准差 0.0299），次优臂 2（$`\mathrm{Beta}(48,73)`$，均值 0.3967）逐步错开，而劣臂 4 仅拉 16 次便停在 $`\mathrm{Beta}(4,14)`$（均值 0.2222），其右尾越过 0.5108 绿峰的概率几乎归零，算法无须任何手工超参便自然止损。

### 2.4 拓展几何：脊回归置信椭球与对抗单纯形

放宽「无特征」与「平稳随机」两条假设后，几何对象随之升级（六类算法横向对照见 fig-05）：
1. **上下文脊回归椭球（LinUCB）**：每轮观测特征 $`\mathbf{x}_{t,a}\in\mathbb{R}^d`$，假设 $`\mathbb{E}[X_t\mid\mathbf{x}_{t,a}] = \mathbf{x}_{t,a}^\top\boldsymbol{\theta}_a^*`$。
   - 一维置信区间升维为以脊回归估计 $`\hat{\boldsymbol{\theta}}_a`$ 为中心、设计矩阵 $`\mathbf{A}_a=\lambda\mathbf{I}_d+\sum\mathbf{x}\mathbf{x}^\top`$ 定义的置信椭球 $`\{\boldsymbol{\theta}: (\boldsymbol{\theta}-\hat{\boldsymbol{\theta}}_a)^\top\mathbf{A}_a(\boldsymbol{\theta}-\hat{\boldsymbol{\theta}}_a)\le \alpha^2\}`$，沿历史高频方向极窄（利用），沿冷启动新方向宽阔（定向探索）。
2. **对抗概率单纯形（EXP3）**：抛弃所有概率分布前提，由对手指定任意有界奖励序列 $`r_t(a)\in[0,1]`$。决策器必须在概率单纯形 $`\Delta_{K-1}`$ 上维护动态分布 $`\mathbf{p}_t`$，按乘法权重平滑演化并保留均匀探索底座，防止被对手锁定。

![六类在线学习算法在后悔界、环境假设与工程代价上的边界](assets/16-bandits-online-learning-and-regret/fig-05.svg)

---

## 第 3 章 · 收敛性、稳定性与核心定理推导

### 3.1 定理 1：固定 $`\epsilon`$-greedy 的线性后悔下界

**定理 1（固定探索率线性下界）**
对任意含次优臂（$`\sum_a \Delta_a > 0`$）的 $`K`$ 臂随机老虎机，若 $`t > K`$ 每轮以固定概率 $`\epsilon\in(0,1]`$ 均匀探索，则对任意 $`T > K`$ 有：

$$
R_T \ge \frac{\epsilon}{K}\left(\sum_{a=1}^{K} \Delta_a\right)(T - K) + \sum_{a=1}^{K} \Delta_a = \Omega(T)
$$

**证明**

前 $`K`$ 轮各臂拉一次，期望伪后悔为 $`\sum_a \Delta_a`$。对 $`t > K`$，不论利用分支选中的经验最优臂 $`\hat{a}_t`$ 是否真正最优，探索分支均以概率 $`\epsilon/K`$ 选到每条臂 $`a`$。

因此每轮条件期望后悔满足 $`\mathbb{E}[\mu^*-\mu_{A_t}\mid\mathcal{H}_{t-1}] = (1-\epsilon)\Delta_{\hat{a}_t} + \frac{\epsilon}{K}\sum_a \Delta_a \ge \frac{\epsilon}{K}\sum_a \Delta_a`$。对 $`t=K+1,\dots,T`$ 取全期望求和并加上前 $`K`$ 轮即证。证毕。

即便利用分支百发百中，固定探索本身仍按常数斜率 $`\frac{\epsilon}{K}\sum_a \Delta_a`$ 持续累加损失。在本文 5 臂实证（$`\epsilon=0.10, \sum\Delta_a=0.65`$）中，斜率下界为 0.0130/步，5,000 步仅纯随机探索就注定损失 65.00 次转化。

### 3.2 定理 2：Lai-Robbins (1985) 信息论渐近下界——与 KL 散度合龙

称一条策略是一致优良（Consistent）的，若对任意合法环境 $`\boldsymbol{\nu}`$ 及任意 $`\alpha>0`$ 均满足 $`R_T(\boldsymbol{\nu})=o(T^\alpha)`$（排除只硬赌固定某臂的作弊策略）。

**定理 2（Lai-Robbins 渐近下界）**
对任意一致优良策略与任意伯努利老虎机 $`\boldsymbol{\mu}\in(0,1)^K`$，每条次优臂 $`a`$（$`\Delta_a>0`$）及总伪后悔满足 [[2]](https://doi.org/10.1016/0196-8858%2885%2990002-8)：

$$
\liminf_{T \to \infty} \frac{\mathbb{E}[N_T(a)]}{\ln T} \ge \frac{1}{D_{\mathrm{KL}}(\mu_a \| \mu^*)}, \qquad \liminf_{T \to \infty} \frac{R_T}{\ln T} \ge \sum_{a : \Delta_a > 0} \frac{\Delta_a}{D_{\mathrm{KL}}(\mu_a \| \mu^*)}
$$

其中 $`D_{\mathrm{KL}}(p\|q)=p\ln\frac{p}{q}+(1-p)\ln\frac{1-p}{1-q}`$ 即 [MATH-06](./06-information-theory-entropy-and-kl.md) 的伯努利相对熵（单位 nats）。

**证明主干（测度变换视角）**

采用反事实替代环境论证 [[15]](https://doi.org/10.1017/9781108571401)：

1. **构造替代环境 $`\boldsymbol{\nu}'`$**：固定原环境 $`\boldsymbol{\nu}`$ 中的次优臂 $`a`$（$`\mu_a<\mu^*`$），保持其余臂不变，把臂 $`a`$ 均值拉高至 $`\mu'_a = \mu^*+\delta`$（$`\delta>0`$ 极小），使臂 $`a`$ 成为 $`\boldsymbol{\nu}'`$ 唯一最优臂。
2. **相对熵链式分解**：两个世界仅臂 $`a`$ 输出分布不同，因此 $`T`$ 轮轨迹分布满足 $`D_{\mathrm{KL}}(\mathbb{P}_{\boldsymbol{\nu}}\|\mathbb{P}_{\boldsymbol{\nu}'}) = \mathbb{E}_{\boldsymbol{\nu}}[N_T(a)]\cdot D_{\mathrm{KL}}(\mu_a\|\mu^*+\delta)`$。
3. **Bretagnolle-Huber 锁死误判下界**：令 $`E=\{N_T(a)\ge T/2\}`$，则 $`R_T(\boldsymbol{\nu})\ge \Delta_a\frac{T}{2}\mathbb{P}_{\boldsymbol{\nu}}(E)`$ 且 $`R_T(\boldsymbol{\nu}')\ge \delta\frac{T}{2}\mathbb{P}_{\boldsymbol{\nu}'}(E^c)`$。
   - 代入 Bretagnolle-Huber 不等式 $`\mathbb{P}_{\boldsymbol{\nu}}(E)+\mathbb{P}_{\boldsymbol{\nu}'}(E^c)\ge \frac{1}{2}\exp(-D_{\mathrm{KL}}(\mathbb{P}_{\boldsymbol{\nu}}\|\mathbb{P}_{\boldsymbol{\nu}'}))`$ 并取对数：
   $$
   \mathbb{E}_{\boldsymbol{\nu}}[N_T(a)]\cdot D_{\mathrm{KL}}(\mu_a\|\mu^*+\delta) \ge \ln\!\left(\frac{T}{4\bigl(R_T(\boldsymbol{\nu})/\Delta_a + R_T(\boldsymbol{\nu}')/\delta\bigr)}\right)
   $$
4. **取极限**：由一致优良性，分母后悔至多 $`o(T^\alpha)`$，两侧同除 $`\ln T`$ 后令 $`T\to\infty`$、$`\alpha\to 0^+`$、$`\delta\to 0^+`$，结合 KL 连续性即得结论。证毕。

每拉一次劣臂 $`a`$ 最多提供 $`D_{\mathrm{KL}}(\mu_a\|\mu^*)`$ 奈特证据去排除「它实际优于 $`\mu^*`$」的替代假设；欲将误判概率压至 $`1/T`$ 量级，至少需累积 $`\ln T`$ 奈特证据，因而至少须拉 $`\frac{\ln T}{D_{\mathrm{KL}}(\mu_a\|\mu^*)}`$ 次。由二阶近似 $`D_{\mathrm{KL}}(\mu_a\|\mu^*)\approx \frac{\Delta_a^2}{2\mu^*(1-\mu^*)}`$，单臂后悔贡献反比于 $`\Delta_a`$：真正吞掉预算的是紧贴最优臂的「老二」，最差的臂反而极快被淘汰。

### 3.3 定理 3：Hoeffding 集中界与 UCB1 有限时间对数后悔定理

Wassily Hoeffding（1963）证明：对 $`n`$ 个取值于 $`[0,1]`$ 的独立随机变量均值 $`\bar{X}_n`$，单侧偏差满足 $`\mathbb{P}(\bar{X}_n-\mu\ge r)\le \exp(-2nr^2)`$ 与 $`\mathbb{P}(\bar{X}_n-\mu\le -r)\le \exp(-2nr^2)`$ [[3]](https://doi.org/10.1080/01621459.1963.10500830)。令单侧越界概率为 $`t^{-4}`$，即 $`\exp(-2nr^2)=t^{-4}`$，直接解出 UCB1 半径 $`r=\sqrt{\frac{2\ln t}{n}}`$。

**定理 3（UCB1 有限时间对数上界，Auer et al. 2002）**
在奖励有界于 $`[0,1]`$ 的 $`K`$ 臂随机老虎机上，UCB1 前 $`K`$ 轮各拉一次，此后选 $`A_t=\arg\max_a\bigl(\hat{\mu}_{a,N_{t-1}(a)}+\sqrt{\frac{2\ln t}{N_{t-1}(a)}}\bigr)`$，则对任意有限 $`T\ge K`$ 有 [[4]](https://doi.org/10.1023/A:1013689704352)：

$$
R_T \le 8 \sum_{a : \Delta_a > 0} \frac{\ln T}{\Delta_a} + \left(1 + \frac{\pi^2}{3}\right)\sum_{a=1}^{K} \Delta_a
$$

**证明主干**

固定次优臂 $`a`$，取整数阈值 $`\ell = \lceil \frac{8\ln T}{\Delta_a^2}\rceil`$，拆分拉取计数 $`N_T(a) \le \ell + \sum_{t=K+1}^T \mathbb{I}[A_t=a,\, N_{t-1}(a)\ge \ell]`$。当 $`s_a=N_{t-1}(a)\ge \ell`$ 且 $`t\le T`$ 时，必有 $`2\sqrt{\frac{2\ln t}{s_a}}\le 2\sqrt{\frac{2\ln T}{8\ln T/\Delta_a^2}} = \Delta_a = \mu^*-\mu_a`$。

若第 $`t`$ 轮同时没有发生「最优臂低估」（$`\hat{\mu}_{a^*,s^*}+\sqrt{\frac{2\ln t}{s^*}} > \mu^*`$）与「劣臂高估」（$`\hat{\mu}_{a,s_a} < \mu_a + \sqrt{\frac{2\ln t}{s_a}}`$），串联三式得：

$$
\hat{\mu}_{a^*,s^*} + \sqrt{\frac{2\ln t}{s^*}} > \mu^* \ge \mu_a + 2\sqrt{\frac{2\ln t}{s_a}} > \hat{\mu}_{a,s_a} + \sqrt{\frac{2\ln t}{s_a}}
$$

此时臂 $`a`$ 绝不可能被选中。因此一旦发生 $`\{A_t=a,\, s_a\ge\ell\}`$，必然至少触发上述两个坏事件之一。对所有样本量组合 $`(s^*, s_a)`$ 施加并界与 Hoeffding 不等式：

$$
\mathbb{P}(A_t=a,\, N_{t-1}(a)\ge \ell) \le \sum_{s^*=1}^{t-1}\sum_{s_a=\ell}^{t-1} (t^{-4}+t^{-4}) \le \frac{2}{t^2}
$$

由巴塞尔级数 $`\sum_{t=1}^\infty t^{-2}=\frac{\pi^2}{6}`$ 得 $`\mathbb{E}[N_T(a)]\le \frac{8\ln T}{\Delta_a^2} + 1 + \frac{\pi^2}{3}`$，代入后悔分解引理即证。证毕。

这一推导也暴露了 UCB1 有限时间偏保守的原因：Hoeffding 对所有 $`[0,1]`$ 分布统一按最坏方差 $`1/4`$ 放缩，使常数 8 远宽于伯努利真实 KL 倒数。Garivier 与 Cappé（2011）用伯努利 KL 置信界替换 Hoeffding 半径构造 KL-UCB [[13]](https://proceedings.mlr.press/v19/garivier11a.html)，紧贴 Lai-Robbins 下界；Agrawal 与 Goyal（2012）[[8]](https://proceedings.mlr.press/v23/agrawal12.html) 及 Kaufmann、Korda 与 Munos（2012）[[9]](https://arxiv.org/abs/1205.4217) 则相继证明 Beta-Bernoulli Thompson Sampling 同样具有有限时间对数界并渐近达到 Lai-Robbins 最优速率。

### 3.4 上下文线性老虎机：LinUCB 脊回归置信椭球

每轮观测上下文特征 $`\mathbf{x}_{t,a}\in\mathbb{R}^d`$ 时，LinUCB [[10]](https://doi.org/10.1145/1772690.1772758) 为每条臂维护正则化设计矩阵 $`\mathbf{A}_a = \lambda\mathbf{I}_d + \sum_{\tau<t,\, A_\tau=a}\mathbf{x}_{\tau,a}\mathbf{x}_{\tau,a}^\top`$ 与奖励投影 $`\mathbf{b}_a = \sum_{\tau<t,\, A_\tau=a} X_\tau \mathbf{x}_{\tau,a}`$。

对应的脊回归参数估计为 $`\hat{\boldsymbol{\theta}}_a=\mathbf{A}_a^{-1}\mathbf{b}_a`$。

在亚高斯噪声线性模型下，Abbasi-Yadkori 等人（2011）用自归一化向量鞅尾界证明参数误差以高概率一致落在椭球 $`\|\hat{\boldsymbol{\theta}}_a-\boldsymbol{\theta}_a^*\|_{\mathbf{A}_a}\le \beta_t(\delta)`$ 内 [[11]](https://proceedings.neurips.cc/paper/2011/hash/e1d5be1c7f2f456670de3d53c7b54f4a-Abstract.html)。由加权柯西-施瓦茨不等式：

$$
\left|\mathbf{x}_{t,a}^\top(\hat{\boldsymbol{\theta}}_a-\boldsymbol{\theta}_a^*)\right| \le \beta_t(\delta)\sqrt{\mathbf{x}_{t,a}^\top \mathbf{A}_a^{-1}\mathbf{x}_{t,a}}
$$

故每轮选臂 $`A_t = \arg\max_a \bigl(\mathbf{x}_{t,a}^\top \hat{\boldsymbol{\theta}}_a + \alpha\sqrt{\mathbf{x}_{t,a}^\top \mathbf{A}_a^{-1}\mathbf{x}_{t,a}}\bigr)`$。增量更新可用 Sherman-Morrison 公式在 $`O(d^2)`$ 内直接维护 $`\mathbf{A}_a^{-1}`$：

$$
(\mathbf{A}+\mathbf{x}\mathbf{x}^\top)^{-1} = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{x}\mathbf{x}^\top\mathbf{A}^{-1}}{1+\mathbf{x}^\top\mathbf{A}^{-1}\mathbf{x}}
$$

借助椭圆势引理，LinUCB/OFUL 取得 $`\tilde{O}(d\sqrt{T})`$ 上下文后悔，摆脱了对候选臂总数 $`K`$ 的线性依赖。

### 3.5 定理 4：对抗在线学习——从全信息 Hedge 到部分反馈 EXP3

撤掉平稳分布假设，设盲对手预先写定有界奖励矩阵 $`\{r_t(a)\in[0,1]\}`$，目标变为控制相对于最佳固定单臂的期望静态对抗后悔 $`R_T^{\mathrm{adv}} = \max_{a^*}\sum_{t=1}^T r_t(a^*) - \mathbb{E}[\sum_{t=1}^T r_t(A_t)]`$。

在全信息场景（每轮可见全部 $`K`$ 臂奖励）中，Freund 与 Schapire（1997）的 Hedge 算法按 $`q_t(a)=w_t(a)/W_t`$ 抽样并以 $`w_{t+1}(a)=w_t(a)\exp(\eta r_t(a))`$ 更新 [[12]](https://doi.org/10.1006/jcss.1997.1504)。对势函数 $`\ln(W_{T+1}/W_1)`$ 做双边夹逼：下界有 $`\ln(W_{T+1}/W_1)\ge \eta\sum_t r_t(a^*)-\ln K`$；上界在 $`\eta r_t(a)\in[0,1]`$ 时应用 $`e^z\le 1+z+(e-2)z^2`$ 与 $`\ln(1+u)\le u`$，累加得：

$$
\sum_{t=1}^T r_t(a^*) - \mathbb{E}\!\left[\sum_{t=1}^T r_t(A_t)\right] \le \frac{\ln K}{\eta} + (e-2)\eta T
$$

取 $`\eta=\sqrt{\frac{\ln K}{(e-2)T}}`$ 立即导出全信息界 $`O(\sqrt{T\ln K})`$。

回到仅见所选臂奖励的部分反馈场景，Auer 等人（2002）提出 EXP3 [[5]](https://doi.org/10.1137/S0097539701398375)：先将权重分布与均匀探索混合为 $`p_t(a)=(1-\gamma)\frac{w_t(a)}{W_t}+\frac{\gamma}{K}`$，再构造重要性加权无偏估计器（承接 [MATH-05](./05-probability-bayes-and-heavy-tails.md)）$`\hat{r}_t(a)=\frac{r_t(a)}{p_t(a)}\mathbb{I}[A_t=a]`$（满足 $`\mathbb{E}[\hat{r}_t(a)]=r_t(a)`$ 与二阶矩和 $`\le \frac{K}{1-\gamma}`$）。

令 $`\eta=\gamma/K`$（恰好保证 $`\eta\hat{r}_t(a)\le 1`$），在 log 空间减最大值执行指数乘法更新 $`w_{t+1}(a)=w_t(a)\exp(\eta\hat{r}_t(a))`$（与 [MATH-14](./14-floating-point-precision-and-numerical-stability.md) 的 Safe Softmax 同源）。

**定理 4（EXP3 极小极大对抗后悔界，Auer et al. 2002）**
取 $`\gamma=\min\!\bigl(1, \sqrt{\frac{K\ln K}{(e-1)T}}\bigr)`$、$`\eta=\gamma/K`$，则对任意有界对抗奖励序列有 [[5]](https://doi.org/10.1137/S0097539701398375) [[14]](https://doi.org/10.1561/2200000024)：

$$
R_T^{\mathrm{adv}} \le 2\sqrt{(e-1)\,T K \ln K} = O\!\left(\sqrt{T K \ln K}\right)
$$

相对全信息 Hedge 多出的因子 $`\sqrt{K}`$，正是「每轮只观测一臂」必须付出的信息论代价。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下四组实验全部仅使用 Python 标准库复算，数据与配套验算脚本输出逐位一致。

### 4.1 实证一：5 臂伯努利老虎机（$`T=5000`$ 30 种子）与 Lai-Robbins 拆解

在 5 臂伯努利实例 $`\boldsymbol{\mu}=[0.50, 0.45, 0.40, 0.30, 0.20]`$（$`\mu^*=0.50`$）上，先按定理 2 计算每条臂的精确信息论贡献：

| 臂编号 | 真均值 $`\mu_a`$ | 差距 $`\Delta_a`$ | $`D_{\mathrm{KL}}(\mu_a \Vert \mu^*)`$（nats） | Lai-Robbins 斜率贡献 $`\Delta_a/D_{\mathrm{KL}}`$ | 占比 |
|---|---|---|---|---|---|
| Arm 0 | 0.50 | 0.00 | 0.000000 | 0.0000 | 0.0% |
| Arm 1 | 0.45 | 0.05 | 0.005008 | 9.9833 | 52.7% |
| Arm 2 | 0.40 | 0.10 | 0.020136 | 4.9663 | 26.2% |
| Arm 3 | 0.30 | 0.20 | 0.082283 | 2.4306 | 12.8% |
| Arm 4 | 0.20 | 0.30 | 0.192745 | 1.5565 | 8.2% |
| 合计 | — | — | — | 18.9367 | 100.0% |

紧贴最优臂的 Arm 1（$`\Delta_1=0.05`$）独自扛走了 52.7% 的信息论后悔斜率，最差的 Arm 4 反倒只占 8.2%。总斜率 $`C_{\mathrm{LR}}=18.9367`$，在 $`T=5000`$（$`\ln 5000=8.5172`$）时的渐近基准为 $`C_{\mathrm{LR}}\ln 5000 = 161.29`$。

![五臂老虎机上 TS 紧贴对数曲线，固定 ε-greedy 线性发散](assets/16-bandits-online-learning-and-regret/fig-02.svg)

30 组共享奖励矩阵种子在 $`T=5000`$（及 15 种子 $`T=20000`$ 长程校验）下的对比如下：

| 策略 | $`T=5000`$ 后悔（均值 ± 标准差） | $`T=5000`$ 最优臂占比 | $`T=5000`$ 五臂平均拉取次数 | $`T=20000`$ 后悔 | $`T=20000`$ 最优臂占比 |
|---|---|---|---|---|---|
| 固定 $`\epsilon=0.10`$-greedy | 111.26 ± 69.51 | 75.06% | [3752.9, 905.7, 125.7, 112.8, 102.8] | 313.24 | 86.99% |
| 衰减 $`\epsilon_t=5/t`$ | 101.26 ± 136.39 | 65.27% | [3263.4, 1503.3, 215.0, 9.1, 9.3] | 192.28 | 81.68% |
| UCB1 | 187.43 ± 21.12 | 61.03% | [3051.6, 1060.4, 548.0, 223.9, 116.1] | 363.71 | 78.62% |
| Thompson Sampling | 56.46 ± 28.49 | 86.10% | [4304.8, 463.9, 155.8, 49.7, 25.8] | 75.15 | 95.43% |

四条核心规律一目了然：
1. **Thompson Sampling 有限时间领跑**：$`T=5000`$ 时后悔仅 56.46，视界翻四倍至 $`T=20000`$ 时也只多涨 18.69（达 75.15，最优臂占比 95.43%），与理论对数增量 $`C_{\mathrm{LR}}\ln 4 = 26.25`$ 高度吻合。
2. **固定 $`\epsilon=0.10`$ 线性攀升**：fig-02 中 $`t=2000\to 3000\to 4000\to 5000`$ 每千步增量恒在 16.67–21.25（始终高于理论探索下界 13.00/千步），$`T=20000`$ 时达 313.24 且永不走平。
3. **衰减 $`5/t`$ 高方差锁死**：跨种子标准差 136.39 超过均值，Arm 1 平均被拉 1,503.3 次，暴露了过快衰减的锁死风险。
4. **UCB1 低方差但保守**：跨种子标准差仅 21.12（全组最稳），每千步增量从 67.16 递减至 21.30 呈典型对数变缓，但 Hoeffding 常数 2 在 $`\Delta_1=0.05`$ 上过于宽裕，抬高了有限时间绝对值。

### 4.2 实证二：Hoeffding 置信半径收缩与 UCB1 反超

固定 $`t=1000`$（$`\ln 1000=6.907755`$，单侧 Hoeffding 越界上界恒为 $`t^{-4}=1.00\times 10^{-12}`$），置信半径随拉取次数收缩如下：

| 拉取次数 $`N`$ | 5 | 10 | 20 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| 置信半径 $`r(N, 1000)`$ | 1.6623 | 1.1754 | 0.8311 | 0.5257 | 0.3717 | 0.2628 | 0.1662 | 0.1175 |

$`N\le 10`$ 时半径甚至超过 1，再次印证了 Hoeffding 界在极小样本时的保守性。在 fig-03 的反超算例中：臂 A（$`\hat{\mu}_A=0.50, N_A=400`$）半径 0.1858、UCB1 为 0.6858；臂 B（$`\hat{\mu}_B=0.35`$）在 $`N_B=20`$ 时半径 0.8311、UCB1 达 1.1811 成功反超；补拉至 $`N_B=200`$ 时半径缩至 0.2628、UCB1 跌回 0.6128，自动停止探索。

### 4.3 实证三：4 臂盲对手三段式翻转——UCB1 死锁 vs EXP3 极小极大恢复

构造 4 臂盲对手三段翻转环境（$`T=4000`$，20 种子平均）：阶段一（$`1\le t\le 250`$）均值 [0.15, 0.10, 0.10, 0.90]，阶段二（$`251\le t\le 1200`$）切至 [0.42, 0.10, 0.10, 0.00]，阶段三（$`1201\le t\le 4000`$）翻转为 [0.75, 0.10, 0.10, 1.00]。

全周期 4 条静态单臂期望总收益为 [2536.5, 400.0, 400.0, 3025.0]（最佳固定臂为臂 3，3025.0；动态先知 3424.0）。使用标准理论参数的 EXP3（$`\gamma=0.0284, \eta=0.0071`$，理论极小极大界 390.45）对测 UCB1：

| 算法 | 静态对抗后悔 $`R_T^{\mathrm{adv}}`$ | EXP3 理论极小极大上界 | 动态先知后悔 | 阶段三（后 2800 步）最优臂 3 占比 |
|---|---|---|---|---|
| UCB1 | 441.39（击穿理论界） | 390.45 | 840.39 | 5.00% |
| EXP3 | 232.05（稳居界内） | 390.45 | 631.05 | 64.59% |

阶段二给臂 3 攒下了大样本低均值的沉重历史，阶段三其置信半径过窄无法反超臂 0 的 0.75，导致 UCB1 在后 2,800 步几乎完全死锁（占比仅 5.00%），静态后悔 441.39 直接击穿 390.45；而 EXP3 靠 $`\gamma/K\approx 0.71\%`$ 探索底座持续抽检，阶段三迅速翻盘至 64.59%，后悔压在 232.05。

### 4.4 实证四：2 维上下文 LinUCB vs 上下文无关 UCB1

两类用户上下文 $`\mathbf{x}_t\in\mathbb{R}^2`$ 等概率围绕 [0.90, 0.10] 与 [0.10, 0.90] 加 $`\mathrm{Uniform}(-0.08, 0.08)`$ 扰动，3 条臂真参数分别为 $`[0.75, 0.15]^\top`$、$`[0.15, 0.75]^\top`$ 与 $`[0.48, 0.48]^\top`$。标准库用 2×2 闭式求逆实现 LinUCB（$`\lambda=1.0, \alpha=0.8`$）：

```python
def _inv_2x2(m: list[list[float]]) -> list[list[float]]:
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]

A_inv = _inv_2x2(A_mats[a])
theta_hat = _matvec_2(A_inv, b_vecs[a])
score_a = _dot_2(theta_hat, x) + alpha * math.sqrt(max(0.0, _dot_2(x, _matvec_2(A_inv, x))))
```

在 $`T=3000`$ 步、20 种子平均下：

| 策略 | 平均点击率（CTR） | 相对上下文先知（0.6901）后悔 | 个性化最优臂占比 | 相对提升 |
|---|---|---|---|---|
| 上下文先知（Oracle） | 0.6901 | 0.00 | 100.00% | — |
| 上下文无关 UCB1 | 0.4640 | 678.27 | 26.81% | 基线 |
| 2 维 LinUCB（$`\alpha=0.8, \lambda=1.0`$） | 0.6595 | 91.73 | 85.76% | +42.13% |

上下文无关 UCB1 被困在边际最高的泛娱乐臂，CTR 仅 0.4640；LinUCB 将个性化命中率拉升至 85.76%、CTR 升至 0.6595（相对提升 42.13%），上下文后悔压缩近九成至 91.73。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】Yahoo! Today Module 新闻推荐：LinUCB 与无偏离线回放

Lihong Li、Wei Chu、John Langford 与 Robert E. Schapire（WWW 2010）将 Yahoo! 首页 Today Module 的毫秒级动态新闻推荐建模为上下文多臂老虎机 [[10]](https://doi.org/10.1145/1772690.1772758)。该场景候选文章每小时频繁更替，传统协同过滤因冷启动几乎失效；团队提出 Disjoint 与 Hybrid 两类 LinUCB 算法，借助脊回归置信椭球兼顾个性化点击率预测与新文章探索。

论文的另一项工程基石是无偏离线回放评测（Offline Replay）：预先从线上切出一小部分均匀随机曝光日志，离线评估任意新策略时，仅保留新策略所选文章恰好匹配历史随机曝光的样本并更新状态。在超过 3,300 万条真实事件的数据集上，LinUCB 相比上下文无关的标准老虎机算法取得了 12.5% 的点击率提升，且在数据更稀疏时相对优势进一步扩大 [[10]](https://doi.org/10.1145/1772690.1772758)。

### 5.2 【公开案例】Chapelle & Li（NeurIPS 2011）Thompson Sampling 实证与延迟反馈

尽管 Thompson 采样早于 UCB 近七十年提出 [[6]](https://doi.org/10.1093/biomet/25.3-4.285)，直到 Olivier Chapelle 与 Lihong Li（NeurIPS 2011）在合成数据、展示广告与新闻推荐基准上系统对测后，工业界才广泛将其设为默认基线 [[7]](https://proceedings.neurips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html)。

实证揭示两大核心工程优势：一是有限时间经验后悔持续优于或追平调优后的 UCB 且免精细调参；二是面对生产常见的十分钟至小时级批量日志延迟（如点击到下单转化滞后），确定性 UCB 会在延迟窗口内把全部并发请求死死砸向同一条臂，而 Thompson 采样每次独立后验抽样，天然按各臂胜率分散流量。次年 Agrawal 与 Goyal（COLT 2012）[[8]](https://proceedings.mlr.press/v23/agrawal12.html) 及 Kaufmann、Korda 与 Munos（ALT 2012）[[9]](https://arxiv.org/abs/1205.4217) 先后给出有限时间对数界与 Lai-Robbins 渐近最优证明，补齐了全部理论拼图。

### 5.3 【示意】大语言模型线上多模型与 Prompt 路由网关

以下为按机制构造的示意算例。设 AI 网关后端挂接 4 套模型与提示词组合（轻量快模型、中等推理模型、代码专精模型与高成本旗舰模型），每次请求抽取轻量上下文特征 $`\mathbf{x}_t`$（输入长度分桶、任务分类、是否含代码块），奖励定义为成本折算效用 $`r_t = \mathrm{quality}_t - \lambda_{\text{cost}}\cdot\mathrm{cost}_t \in [0,1]`$（质量来自采纳率或异步裁判模型打分）。

该架构直接串联起本章四条机制：用 LinUCB 或线性 Thompson 采样按 $`\mathbf{x}_t`$ 分流异质请求，避免全局路由退化为「全发中等模型」；利用后验随机抽样承受秒级至分钟级的异步裁判反馈延迟，防止并发瞬间打满单一限流池。

同时，对脊回归矩阵 $`\mathbf{A}_a`$ 施加指数折扣遗忘（$`\mathbf{A}_a \leftarrow \gamma_{\text{disc}}\mathbf{A}_a + \mathbf{x}\mathbf{x}^\top`$）或保留 EXP3 风格探索底薪，防范模型版本静默更新引发的静态锁死；在每条日志中落盘当次选臂的真实抽样概率 $`p_t(A_t)`$，供离线逆倾向加权（IPS）无偏回放评估新路由策略。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

![按平稳性、上下文维度与反馈延迟逐层筛选在线决策算法](assets/16-bandits-online-learning-and-regret/fig-06.svg)

### 6.1 直觉 Q&A

**Q1：第 4.1 节中 $`T=5000`$ 时 Thompson Sampling 后悔（56.46）低于 Lai-Robbins 基准（161.29），是否打破了定理 2？**

没有。Lai-Robbins 约束的是 $`T\to\infty`$ 时 $`R_T/\ln T`$ 的渐近斜率下限，并不禁止有限时间内存在负常数截距（例如 $`t=50`$ 时最大可能后悔仅 15，而渐近项 $`18.94\ln 50`$ 已达 74.08）。观察 $`T=5000\to 20000`$ 的增量：Thompson Sampling 仅增 18.69，逼近理论对数增量 26.25，完全服从信息论极限。

**Q2：Thompson Sampling 有限时间后悔远低于 UCB1，工程上是否可以彻底淘汰 UCB1？**

不能。Thompson Sampling 的优异表现依赖先验族与真实分布匹配；若奖励高度偏态、多峰或分布未知（如截断客单价），错误先验会削弱收敛性。UCB1 只需有界 $`[0,1]`$ 即可无条件成立，且完全确定性、跨种子方差极低（第 4.1 节仅 21.12），在风控合规等需可审计复现的场景仍具不可替代价值；伯努利场景下亦可折中选用 KL-UCB [[13]](https://proceedings.mlr.press/v19/garivier11a.html)。

**Q3：既然 Bandit 更省流量，能否直接全面替代传统静态 A/B 实验？**

不能，二者数学目标不同。静态 A/B 追求最小方差的因果效应估值与假设检验（[MATH-15](./15-causal-inference-and-counterfactuals.md)）；Bandit 追求累积收益最大化，会主动削减劣臂样本并引入自适应选择偏倚，导致事后估计方差扩大。核心产品长期改版用 A/B 沉淀因果结论；短期素材、资讯冷启动与实时模型路由用 Bandit 压低机会成本。

**Q4：EXP3 既能抗对抗，为何不在平稳随机环境里默认使用 EXP3？**

最坏情况保护需要支付速率代价。平稳随机极限是对数级 $`O(\frac{K\ln T}{\Delta})`$（$`T=20000`$ 时 TS 仅 75.15）；EXP3 为防随时翻转必须保留 $`\Theta(1/\sqrt{T})`$ 探索，导致平稳期也要承受 $`O(\sqrt{T})`$ 后悔。仅在分布突变、竞品博弈或刷量对抗下才切换至 EXP3、滑窗折扣策略或 Best-of-Both-Worlds 算法 [[15]](https://doi.org/10.1017/9781108571401)。

**Q5：多臂老虎机和下一章的完整强化学习（MDP）本质差在哪一步？**

差在状态转移。上下文老虎机每轮虽有特征 $`\mathbf{x}_t`$，但当前动作 $`A_t`$ 不会改变下一轮上下文 $`\mathbf{x}_{t+1}`$，也没有跨步延迟奖励；一旦动作影响未来状态（如多轮对话走向、标题党伤害长期留存、机器人移动坐标），单步贪心就会陷入短视陷阱，必须引入状态转移矩阵 $`\mathbf{P}`$、折扣因子 $`\gamma`$ 与贝尔曼方程——这正是下一章 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 的核心。

### 6.2 工程师在线决策与路由自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 目标对齐 | 本次上线要因果精准估值（A/B）还是窗口收益最大化（Bandit） | 用 Bandit 跑完直接拿朴素均值写结论，带入选择偏倚 |
| 2 | 探索衰减 | 是否误用固定常数 $`\epsilon`$ 或凭经验设定的快速衰减 $`c/t`$ | 长周期线性失血，或部分批次永久锁死次优臂 |
| 3 | 反馈延迟 | 奖励回流是实时单步，还是分钟/小时级批量延迟 | 延迟窗口内运行确定性 UCB，全部并发砸向单臂 |
| 4 | 奖励尺度 | 奖励是否已可靠归一化到 $`[0,1]`$ 或具备亚高斯界 | 未截断的极端大单直接击穿 Hoeffding 置信界 |
| 5 | 上下文异质 | 不同人群或请求类型的最优臂是否发生反转 | 丢弃特征用全局 Bandit，收敛到对所有人皆次优的臂 |
| 6 | 分布漂移 | 热点切换、模型静默更新或对手操纵是否打破平稳性 | 静态 UCB1 因历史大样本旧均值死锁 |
| 7 | 倾向落盘 | 线上日志是否记录当次选臂的真实抽样概率 $`p_t(A_t)`$ | 事后无法做无偏 IPS 离线回放，每次改策略只能盲发 |
| 8 | 长期耦合 | 当前动作是否改变未来状态（留存、库存、对话走向） | 用单步 Bandit 优化长期指标，诱发短视退化 |

---

## 延伸阅读

- **贝叶斯共轭与重要性采样**：[MATH-05｜工程数学底座｜概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱](./05-probability-bayes-and-heavy-tails.md) 提供了 Beta 更新与重要性采样的直接部件。
- **相对熵与统计可区分度**：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) 给出 KL 散度性质，直接闭合 Lai-Robbins 下界。
- **静态因果实验与混杂控制**：[MATH-15｜现代AI架构与生成｜因果推断与反事实思维：结构因果模型、do-演算与 A/B 实验的混杂陷阱](./15-causal-inference-and-counterfactuals.md) 与本章自适应实验形成完整实验方法论对照。
- **迈向完整序贯决策**：[MATH-17｜决策与强化学习对齐｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md) 引入状态转移与贝尔曼算子，进入完整强化学习。
- **专著与综述**：Lattimore 与 Szepesvári《Bandit Algorithms》[[15]](https://doi.org/10.1017/9781108571401) 与 Bubeck、Cesa-Bianchi 长篇综述 [[14]](https://doi.org/10.1561/2200000024) 系统覆盖随机、对抗与线性上下文后悔界证明。

---

## 参考文献

[1] Herbert Robbins. Some aspects of the sequential design of experiments (1952) [https://doi.org/10.1090/S0002-9904-1952-09620-8](https://doi.org/10.1090/S0002-9904-1952-09620-8)

[2] T. L. Lai and Herbert Robbins. Asymptotically efficient adaptive allocation rules (1985) [https://doi.org/10.1016/0196-8858%2885%2990002-8](https://doi.org/10.1016/0196-8858%2885%2990002-8)

[3] Wassily Hoeffding. Probability Inequalities for Sums of Bounded Random Variables (1963) [https://doi.org/10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)

[4] Peter Auer, Nicolò Cesa-Bianchi, and Paul Fischer. Finite-time Analysis of the Multiarmed Bandit Problem (2002) [https://doi.org/10.1023/A:1013689704352](https://doi.org/10.1023/A:1013689704352)

[5] Peter Auer, Nicolò Cesa-Bianchi, Yoav Freund, and Robert E. Schapire. The Nonstochastic Multiarmed Bandit Problem (2002) [https://doi.org/10.1137/S0097539701398375](https://doi.org/10.1137/S0097539701398375)

[6] William R. Thompson. On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples (1933) [https://doi.org/10.1093/biomet/25.3-4.285](https://doi.org/10.1093/biomet/25.3-4.285)

[7] Olivier Chapelle and Lihong Li. An Empirical Evaluation of Thompson Sampling (2011) [https://proceedings.neurips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html](https://proceedings.neurips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html)

[8] Shipra Agrawal and Navin Goyal. Analysis of Thompson Sampling for the Multi-armed Bandit Problem (2012) [https://proceedings.mlr.press/v23/agrawal12.html](https://proceedings.mlr.press/v23/agrawal12.html)

[9] Emilie Kaufmann, Nathaniel Korda, and Rémi Munos. Thompson Sampling: An Asymptotically Optimal Finite-Time Analysis (2012) [https://arxiv.org/abs/1205.4217](https://arxiv.org/abs/1205.4217)

[10] Lihong Li, Wei Chu, John Langford, and Robert E. Schapire. A Contextual-Bandit Approach to Personalized News Article Recommendation (2010) [https://doi.org/10.1145/1772690.1772758](https://doi.org/10.1145/1772690.1772758)

[11] Yasin Abbasi-Yadkori, Dávid Pál, and Csaba Szepesvári. Improved Algorithms for Linear Stochastic Bandits (2011) [https://proceedings.neurips.cc/paper/2011/hash/e1d5be1c7f2f456670de3d53c7b54f4a-Abstract.html](https://proceedings.neurips.cc/paper/2011/hash/e1d5be1c7f2f456670de3d53c7b54f4a-Abstract.html)

[12] Yoav Freund and Robert E. Schapire. A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting (1997) [https://doi.org/10.1006/jcss.1997.1504](https://doi.org/10.1006/jcss.1997.1504)

[13] Aurélien Garivier and Olivier Cappé. The KL-UCB Algorithm for Bounded Stochastic Bandits and Beyond (2011) [https://proceedings.mlr.press/v19/garivier11a.html](https://proceedings.mlr.press/v19/garivier11a.html)

[14] Sébastien Bubeck and Nicolò Cesa-Bianchi. Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems (2012) [https://doi.org/10.1561/2200000024](https://doi.org/10.1561/2200000024)

[15] Tor Lattimore and Csaba Szepesvári. Bandit Algorithms (2020) [https://doi.org/10.1017/9781108571401](https://doi.org/10.1017/9781108571401)

---

上一篇：[MATH-15｜现代AI架构与生成｜因果推断与反事实思维：结构因果模型、do-演算与 A/B 实验的混杂陷阱](./15-causal-inference-and-counterfactuals.md) · [目录](./README.md) · 下一篇：[MATH-17｜决策与强化学习对齐｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md)
