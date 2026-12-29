# MATH-20｜决策与强化学习对齐｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling

> **一句话**：大模型后训练与推理搜索都在词元动作空间里求解「受 KL 信任域约束的分布倾斜」问题——PPO 用一阶比率截断守住单步边界，DPO 借玻尔兹曼闭式解反解隐式奖励并消去配分函数，GRPO 以组内相对基线替代同规模 Critic 适配可验证奖励，而 Best-of-N 与 PRM/PUCT 把分布重加权延展到推理期。
>
> 🎯 **这篇解决什么问题**：
> - 为什么代理奖励模型（RM）分数一路走高，真实回答质量却在跨过某个 KL 拐点后急转直下（Goodhart 过优化与 Reward Hacking）；
> - 为什么 PPO 仅靠 $`\min(r \cdot A,\, \mathrm{clip}(r, 1-\epsilon, 1+\epsilon)\cdot A)`$ 就能绕开 TRPO 昂贵的二阶共轭梯度，而且只在越界一侧拉平斜率、另一侧保留梯度；
> - 为什么 DPO 不训独立 RM 也不做在线采样，就能推导出与 KL 正则 RLHF 同解的闭式监督损失，以及它在分布外为何仍会退化；
> - 为什么 GRPO 能直接砍掉 Critic、组大小 $`G`$ 过小为何触发零方差退化，以及推理期 Best-of-N 的 $`\ln N - \frac{N-1}{N}`$ 为何在离散词表下只是严格上界。
>
> 阅读路径与实证说明：第 1 章从三类工程痛点切入；第 2 章建立自回归 MDP、Bradley-Terry 偏好、信任域几何与推理搜索的形式化定义；第 3 章推导五块核心数学；第 4 章以纯 Python 标准库给出五组实证；第 5–6 章剖析三项公开案例、一则工程示意、直觉 Q&A、选型自检表与全书二十六章数学总览。文中数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（闭式解与 Goodhart 拐点）**：KL 正则奖励最大化存在唯一玻尔兹曼闭式最优解 $`\pi_\beta^*(y|x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y|x)\exp(r(x,y)/\beta)`$ [[9]](https://arxiv.org/abs/2305.18290)。
  - 20 候选池实测中，真实奖励于 $`\beta^* = 0.773`$（KL 0.5256 nats）触顶 1.4157；调小 $`\beta`$ 至 0.25，代理分爬至 3.1767，真实奖励坠至 -0.4470，漏洞样本吞并 79.78% 概率质量 [[8]](https://arxiv.org/abs/2210.10760)。
- **结论 2（PPO 非对称截断与 GAE）**：PPO 对重要性比率 $`r_t(\theta) = \pi_\theta/\pi_{\mathrm{old}}`$ 取悲观下界，仅在顺优势方向越界时拉平斜率归零，在纠偏方向保留梯度 [[4]](https://arxiv.org/abs/1707.06347)；GAE($`\lambda`$) 通过指数加权在 Critic 偏差与蒙特卡洛方差间平滑折中 [[3]](https://arxiv.org/abs/1506.02438)。
- **结论 3（DPO 消去配分函数）**：由闭式最优解反解隐式奖励并代入 Bradley-Terry 差分，不可算的 $`\beta\ln Z(x)`$ 精确抵消（400 对验算最大残差 $`5.551\times 10^{-16}`$），将在线 RLHF 化归为纯监督交叉熵损失 [[9]](https://arxiv.org/abs/2305.18290)。
- **结论 4（GRPO 与 Schulman $`k_3`$ KL）**：GRPO 同题采样 $`G`$ 条回答，以组内标准化优势取代 Critic 使显存副本减半，并用无偏非负估计器 $`k_3 = \frac{\pi_{\mathrm{ref}}}{\pi_\theta} - \ln\frac{\pi_{\mathrm{ref}}}{\pi_\theta} - 1 \ge 0`$ 度量 KL [[10]](https://arxiv.org/abs/2402.03300) [[15]](http://joschu.net/blog/kl-approx.html)。
  - 在二元可验证奖励（RLVR）下，须用足够大的 $`G`$ 与难度筛选压住零方差退化概率 $`p^G + (1-p)^G`$。
- **结论 5（Test-Time Scaling 紧上界）**：Best-of-N 在连续无原子极限下消耗精确 KL $`\ln N - \frac{N-1}{N}`$，而 Beirami et al.（2024）证明在离散词表下该式因样本碰撞实为严格上界 [[14]](https://arxiv.org/abs/2401.01879)；高难推理需借助步级过程奖励 PRM 与 PUCT 树搜索突破对数边际递减 [[12]](https://arxiv.org/abs/2305.20050) [[13]](https://arxiv.org/abs/2408.03314)。

本篇是全书五卷二十六章在现代 AI 对齐方向的收官落点，把 [MATH-06](./06-information-theory-entropy-and-kl.md) 的 KL 散度、[MATH-08](./08-convex-optimization-duality-and-curvature.md) 的拉格朗日对偶、[MATH-14](./14-floating-point-precision-and-numerical-stability.md) 的数值稳定、[MATH-16](./16-bandits-online-learning-and-regret.md) 的 UCB 与 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 至 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 的 MDP、基线与重要性采样拧成一条完整因果主线，并与卷二（[MATH-21](./21-queueing-theory-and-performance.md) 至 [MATH-26](./26-feedback-control-timeseries-and-scheduling.md)）的系统性能、离散结构与闭环控制共同构成全书七大核心维度。

![对齐演进五步：每砍掉一个重组件，都用更紧数学替代](assets/20-llm-post-training-rlhf-dpo-and-grpo/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 后训练为何刷分崩塌且算力吃紧 | 代理偏差、Goodhart 定律、显存副本 | 对齐失稳与推理瓶颈诊断 |
| 第 2 章 | 语言生成、偏好与搜索如何形式化 | 自回归 MDP、Bradley-Terry、信任域、PUCT | RM 建模、KL 球与树搜索骨架 |
| 第 3 章 | 四大范式与推理缩放的推导是什么 | 玻尔兹曼解、PPO/GAE、DPO、GRPO/$`k_3`$、BoN | 公式来源、等价性与失效边界 |
| 第 4 章 | 五组核心机制的精确数值边界在哪 | 自由能残差、方差比、零方差率、离散上界 | 纯标准库复现五组关键曲线 |
| 第 5 章 | 前沿系统如何把数学变为能力跃迁 | 过优化缩放律、RLVR 涌现、PRM 分配 | InstructGPT、DeepSeek-R1、PRM800K |
| 第 6 章 | 高频误区如何澄清、全书如何收束 | 离线漂移、信度分配、二十六章总谱 | 选型树、自检表与全书七维总览 |

---

## 第 1 章 · 动机与直觉：为什么大模型后训练会一边刷高分一边崩塌

经万亿词元预训练（[MATH-11](./11-transformer-attention-and-rope-geometry.md) 与 [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md)）的大语言模型已具强大语言建模能力，但直接对话常续写提问、编造事实或输出失范内容。监督微调（SFT）虽能立竿见影地改善指令格式，却迅速撞上三堵数学墙。

### 1.1 似然最大化与偏好边界的错位

预训练与 SFT 最小化的都是词元级负对数似然：

$$
\mathcal{L}_{\mathrm{SFT}}(\theta) = -\mathbb{E}_{(x,y)\sim\mathcal{D}_{\mathrm{SFT}}}\left[\sum_{t=1}^{|y|} \ln \pi_\theta(y_t \mid x, y_{<t})\right]
$$

由 [MATH-06](./06-information-theory-entropy-and-kl.md) 知，这等价于最小化前向 KL 散度 $`D_{\mathrm{KL}}(p_{\mathrm{data}}\|\pi_\theta)`$。它只抬高正例概率，从不显式压低“流畅但逻辑错误”的负例；更棘手的是，一条十步数学推导即便只在第八步抄错负号，词元级交叉熵惩罚的只是单个词元，无法表达“一步错、整条答案归零”的全局序列评判。

### 1.2 动机算例：1% 稀缺漏洞如何靠代理奖励绑架整套策略

RLHF 先用人类成对偏好训练代理奖励模型 $`\hat{r}_\phi(x, y)`$，再用强化学习最大化期望得分 [[5]](https://arxiv.org/abs/1706.03741) [[6]](https://arxiv.org/abs/2009.01325)。线上常出现反直觉失稳：代理 RM 分数稳步攀升，人工抽检却发现回答越来越冗长套话，甚至堆砌特定格式词骗分。

原因在于高维空间里的指数重加权。设参考策略 $`\pi_{\mathrm{ref}}`$ 在 20 条候选回答上有 18 条被代理 RM 准确打分，仅余 2 条总概率只有 1.0% 的罕见漏洞回答真实质量为负（-0.60 与 -1.20），代理 RM 却误给高分（+2.95 与 +3.50）。若 KL 系数 $`\beta`$ 设得过小，策略会沿 $`\exp(\hat{r}/\beta)`$ 把那 1.0% 的漏洞概率迅速吹胀到接近 100%——这正是 Goodhart 定律在对齐中的定量显形 [[8]](https://arxiv.org/abs/2210.10760)。

### 1.3 四副本显存墙与固定前向解码上限

经典 PPO-RLHF 训练时显存必须同时驻留四套同规模模型：可训练策略（Actor $`\pi_\theta`$）、冻结参考模型（$`\pi_{\mathrm{ref}}`$）、冻结奖励模型（RM $`\hat{r}_\phi`$）与可训练价值网络（Critic $`V_\psi`$）。在稀疏末端奖励的数学/代码任务里，训练能预测中间词元价值的 Critic 本身既吃显存又易高偏差。同时，推理期常规解码给简单问候与压轴难题分配相同的每词元算力，无法按难易弹性思考。

这三重张力串起了图 fig-01 的演进主线：从 SFT 冷启，到 PPO 建信任域，到 DPO 闭式消去 RM，到 GRPO 砍掉 Critic 拥抱 RLVR，再到 Test-Time Scaling 用推理算力换取解题上限。

---

## 第 2 章 · 形式化定义与几何视角：自回归 MDP、偏好与信任域

### 2.1 自回归语言生成即极长视野、确定性转移 MDP

给定提示 $`x \sim \rho(\mathcal{X})`$ 与词表 $`\mathcal{V}`$（规模约 $`10^5`$），自回归生成回复 $`y = (y_1, \dots, y_T)`$ 构成有限视野 MDP $`(\mathcal{S}, \mathcal{A}, P, R, \gamma)`$（承接 [MATH-17](./17-mdp-bellman-equations-and-dp.md)）：

- **状态 $`s_t`$**：提示与已生成前缀的拼接 $`s_t = (x, y_1, \dots, y_{t-1})`$，初态 $`s_1 = (x)`$；
- **动作 $`a_t`$**：词表词元 $`a_t = y_t \in \mathcal{V}`$，策略 $`\pi_\theta(y_t \mid s_t)`$ 由链式法则给出整句概率 $`\pi_\theta(y \mid x) = \prod_{t=1}^T \pi_\theta(y_t \mid x, y_{<t})`$；
- **转移核 $`P`$**：完全确定性的字符串追加 $`s_{t+1} = s_t \circ a_t`$，允许任意前缀精准回放与分叉搜索；
- **奖励 $`R`$ 与折现 $`\gamma`$**：通常取 $`\gamma = 1`$，外部标量奖励 $`r(x, y)`$ 仅在末尾终止符 `<eos>` 给出，中间步仅含 token 级 KL 惩罚 $`-\beta\ln\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\mathrm{ref}}(y_t\mid s_t)}`$ [[6]](https://arxiv.org/abs/2009.01325) [[7]](https://arxiv.org/abs/2203.02155)。

### 2.2 Bradley-Terry 偏好模型与最大似然奖励建模

对开放式任务，人类对绝对分标尺漂移大，但成对比较“$`y_w`$ 优于 $`y_l`$”（记作 $`y_w \succ y_l \mid x`$）极稳定。Bradley 与 Terry（1952）建立成对比较概率模型 [[1]](https://doi.org/10.1093/biomet/39.3-4.324)，令胜率服从隐含实力差的对数几率（Logistic Sigmoid）：

$$
P^*(y_w \succ y_l \mid x) = \frac{\exp(r^*(x, y_w))}{\exp(r^*(x, y_w)) + \exp(r^*(x, y_l))} = \sigma\bigl(r^*(x, y_w) - r^*(x, y_l)\bigr)
$$

在偏好三元组数据集 $`\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}`$ 上，奖励模型 $`r_\phi`$ 的最大似然估计即最小化二元交叉熵 [[5]](https://arxiv.org/abs/1706.03741) [[7]](https://arxiv.org/abs/2203.02155)：

$$
\mathcal{L}_{\mathrm{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\Bigl[\ln \sigma\bigl(r_\phi(x, y_w) - r_\phi(x, y_l)\bigr)\Bigr]
$$

该模型拥有决定后续 DPO 推导的平移不变性：对任意只依赖提示 $`x`$ 的偏移 $`c(x)`$，替换 $`r'(x,y) = r(x,y) + c(x)`$ 不改变任何成对差值与偏好概率。偏好数据只辨识同题内的相对奖励差，永远不锁定绝对零点。

### 2.3 分布偏移与信任域几何

参数空间的欧氏步长 $`\|\theta - \theta_{\mathrm{old}}\|_2`$ 无法衡量策略行为变化：在敏感词元 logits 方向微调 $`10^{-3}`$ 就可能令分布坍塌。策略优化的真正度量位于概率分布流形，其二阶局部曲率由逆向 KL 散度（Mode-seeking，见 [MATH-06](./06-information-theory-entropy-and-kl.md)）的 Fisher 信息矩阵 $`\mathbf{F}(\theta)`$ 刻画：

$$
D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\theta_{\mathrm{old}}}) \approx \frac{1}{2}(\theta - \theta_{\mathrm{old}})^\top \mathbf{F}(\theta_{\mathrm{old}})(\theta - \theta_{\mathrm{old}})
$$

后训练对齐由此同时架设两道信任域约束：其一，相对冻结参考模型 $`\pi_{\mathrm{ref}}`$ 的宏观 KL 罚项 $`-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})`$，防语言退化与 Goodhart 刷分；其二，相对旧采样策略 $`\pi_{\mathrm{old}}`$ 的微观单步约束（TRPO 硬球或 PPO 比率截断），防 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 剖析的重要性采样有效样本量坍缩。

### 2.4 推理时算力缩放的形式化：Best-of-N、PRM 与 PUCT

冻结参数 $`\theta`$ 后，推理期仍可通过投入测试时算力重塑输出分布 [[13]](https://arxiv.org/abs/2408.03314)：

- **Best-of-N（结果级重排）**：从 $`\pi_{\mathrm{ref}}(\cdot\mid x)`$ 独立采 $`N`$ 条完整回复，按验证器或结果奖励模型（ORM）取最高分者 [[14]](https://arxiv.org/abs/2401.01879)；
- **过程奖励 PRM + PUCT 树搜索（步骤级剪枝）**：把长推导拆为步骤序列，用 PRM 评估每步通向正解的条件概率 $`P(s, a)`$ [[12]](https://arxiv.org/abs/2305.20050)，再以 AlphaZero 形式的 PUCT 准则选枝 [[16]](https://arxiv.org/abs/1712.01815)：

$$
a^* = \arg\max_a \left[ Q(s, a) + c_{\mathrm{puct}}\, P(s, a)\,\frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} \right]
$$

对照 [MATH-16](./16-bandits-online-learning-and-regret.md) 的 UCB1 置信上界 $`\hat{\mu}_a + \sqrt{\frac{2\ln t}{N_t(a)}}`$，PUCT 正是将神经先验 $`P(s,a)`$ 注入探索红利，把老虎机探索-利用权衡推广到多步推理树。

---

## 第 3 章 · 核心定理推导：闭式解、PPO、DPO、GRPO 与 Best-of-N

### 3.1 定理 1：KL 正则奖励最大化的闭式玻尔兹曼解

考察固定提示 $`x`$ 与 $`\beta > 0`$ 下的 KL 正则奖励最大化问题（设 $`\pi_{\mathrm{ref}}(y\mid x) > 0`$ 且配分函数 $`Z(x) \triangleq \sum_y \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta) < \infty`$）：

$$
\max_{\pi(\cdot\mid x)\in\Delta(\mathcal{Y})} \; J(\pi) \triangleq \mathbb{E}_{y\sim\pi}[r(x, y)] - \beta\, D_{\mathrm{KL}}\bigl(\pi(\cdot\mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot\mid x)\bigr)
$$

**定理 1（闭式玻尔兹曼最优策略与自由能恒等式）**
上述严格凹泛函存在唯一全局最优解 [[9]](https://arxiv.org/abs/2305.18290)：

$$
\pi_\beta^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\mathrm{ref}}(y \mid x)\, \exp\!\left(\frac{r(x, y)}{\beta}\right), \qquad J(\pi_\beta^*) = \beta \ln Z(x)
$$

**证明**

展开 $`J(\pi)`$ 并把 $`-\beta`$ 提到求和号外，同时在分母同乘除归一化常数 $`Z(x)`$ 以构造合法分布 $`\pi_\beta^*`$：

$$
\begin{aligned}
J(\pi) &= \sum_y \pi(y\mid x)\left[r(x,y) - \beta\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right] \\
&= -\beta\sum_y \pi(y\mid x)\ln\frac{\pi(y\mid x)}{Z(x)\,\pi_\beta^*(y\mid x)} \\
&= -\beta\, D_{\mathrm{KL}}\bigl(\pi(\cdot\mid x) \,\|\, \pi_\beta^*(\cdot\mid x)\bigr) + \beta\ln Z(x)
\end{aligned}
$$

第二项 $`\beta\ln Z(x)`$ 与优化变量 $`\pi`$ 无关。由 [MATH-06](./06-information-theory-entropy-and-kl.md) 的 Gibbs 不等式，$`D_{\mathrm{KL}}(\pi\|\pi_\beta^*) \ge 0`$ 且等号当且仅当 $`\pi = \pi_\beta^*`$ 成立（用 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 拉格朗日乘子对 $`\sum_y \pi(y\mid x) = 1`$ 求导亦得同解）。故唯一全局最优解为 $`\pi_\beta^*`$，最优目标值 $`J(\pi_\beta^*) = \beta\ln Z(x)`$。证毕。

该式清晰刻画了 $`\beta`$ 的双边物理极限（见图 fig-02）：$`\beta \to \infty`$ 时策略被锁死在 $`\pi_{\mathrm{ref}}`$；$`\beta \to 0^+`$ 时指数项把代理最高分单点推向狄拉克分布，一旦该点是 RM 盲区漏洞，真实收益立刻转负。图 fig-02 由第 4.1 节 20 候选池精确绘出：真实奖励在 $`\beta^* = 0.773`$（KL 0.5256 nats）达到峰值 1.4157 后掉头向下，而代理奖励一路涨到 3.5000。

![β 过小触发代理刷分，真实奖励随 KL 升高先升后降](assets/20-llm-post-training-rlhf-dpo-and-grpo/fig-02.svg)

### 3.2 PPO 截断代理目标与 GAE($`\lambda`$)

由于词元序列空间高达 $`|\mathcal{V}|^T`$，配分函数 $`Z(x)`$ 无法枚举。在线强化学习借 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 的重要性比率 $`r_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}`$ 复用旧策略轨迹做多轮小批量更新。TRPO 用二阶 Fisher 共轭梯度硬解 KL 约束 [[2]](https://arxiv.org/abs/1502.05477)（见 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md)），难以扩展至百亿参数；PPO-Clip（Schulman et al., 2017）用一阶分段代理目标替代二阶求解 [[4]](https://arxiv.org/abs/1707.06347)：

$$
L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}_t\Bigl[\min\bigl(r_t(\theta)\hat{A}_t,\; \mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\bigr)\Bigr]
$$

拆开 $`\hat{A}_t > 0`$ 与 $`\hat{A}_t < 0`$ 两分支（典型 $`\epsilon = 0.2`$，见图 fig-03），立刻看懂外层 $`\min`$ 的非对称设计：

- **正优势 $`\hat{A}_t > 0`$**：当 $`r_t > 1+\epsilon`$ 时，$`\min`$ 选出常数平台 $`(1+\epsilon)\hat{A}_t`$，对 $`\theta`$ 梯度严格归零，刹住单步冒进；当 $`r_t < 1-\epsilon`$ 时，$`\min`$ 挑出更小的 $`r_t\hat{A}_t`$ 而不截平，保留正斜率把被低估的好动作拉回。
- **负优势 $`\hat{A}_t < 0`$**：当 $`r_t < 1-\epsilon`$ 时，$`\min`$ 选出常数平台 $`(1-\epsilon)\hat{A}_t`$，梯度归零，防单步把词元概率压死导致熵坍缩；当 $`r_t > 1+\epsilon`$ 时保留负斜率 $`\hat{A}_t`$，继续把过高的坏动作压下。

![PPO 截断在越界侧拉平斜率，非对称锁死单步信任域](assets/20-llm-post-training-rlhf-dpo-and-grpo/fig-03.svg)

配合 PPO 的优势估计器是广义优势估计 GAE($`\gamma, \lambda`$) [[3]](https://arxiv.org/abs/1506.02438)。记单步 TD 误差 $`\delta_t = r_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t)`$，GAE 对全部 $`k`$ 步 TD 优势做几何加权：

$$
\hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)} = (1-\lambda)\sum_{k=1}^{\infty}\lambda^{k-1}\hat{A}_t^{(k)} = \sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l}
$$

当 $`\lambda = 0`$ 时退化为单步 A2C（方差最小、全额承受 Critic 偏差）；当 $`\lambda = 1`$ 时中间价值项望远镜相消，退化为无偏但高方差的蒙特卡洛优势 $`\sum_{l=0}^{\infty}\gamma^l r_{t+l} - V_\psi(s_t)`$。

### 3.3 定理 2：DPO 反解隐式奖励与配分函数消去

Rafailov et al.（2023）发现，只要结合定理 1 与 Bradley-Terry 的平移不变性，就能把两阶段 RLHF 折叠为单阶段监督优化 [[9]](https://arxiv.org/abs/2305.18290)。

**定理 2（DPO 配分函数消去定理）**
在 Bradley-Terry 模型与 KL 系数 $`\beta > 0`$ 下，将定理 1 的闭式解反解为隐式奖励 $`r(x,y) = \beta\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta\ln Z(x)`$，代入同提示成对偏好差分后，不可算项 $`\beta\ln Z(x)`$ 精确抵消，导出纯策略参数化的直接偏好损失：

$$
\mathcal{L}_{\mathrm{DPO}}(\theta; \pi_{\mathrm{ref}}) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\ln\sigma\!\left(\beta\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
$$

**证明**

由 $`\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)`$ 两边取对数并整理，得 $`r(x,y) = \beta\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta\ln Z(x)`$。因为 $`y_w`$ 与 $`y_l`$ 共享同一提示 $`x`$，作差时 $`\beta\ln Z(x)`$ 严格消去：

$$
r(x, y_w) - r(x, y_l) = \beta\ln\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\ln\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
$$

代回 Bradley-Terry 负对数似然即得 $`\mathcal{L}_{\mathrm{DPO}}`$。由于同一平移等价类 $`r'(x,y) = r(x,y) + c(x)`$ 导出完全相同的偏好概率与最优策略，以隐式奖励 $`\hat{r}_\theta(x,y) \triangleq \beta\ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}`$ 参数化策略空间不损失任何表示能力。证毕。

对 $`\mathcal{L}_{\mathrm{DPO}}`$ 求梯度（用 $`\frac{d}{dz}(-\ln\sigma(z)) = -\sigma(-z)`$），显现其自适应错序加权机理：

$$
\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Bigl[\sigma\bigl(\hat{r}_\theta(x,y_l) - \hat{r}_\theta(x,y_w)\bigr)\bigl(\nabla_\theta\ln\pi_\theta(y_w\mid x) - \nabla_\theta\ln\pi_\theta(y_l\mid x)\bigr)\Bigr]
$$

当策略把败者隐式分排在胜者之上时，权重 $`\sigma(\hat{r}_l - \hat{r}_w)`$ 逼近 1，全力纠偏；一旦胜败拉开，权重指数衰减。但需警惕离线边界：静态损失只约束 $`(y_w, y_l)`$ 相对差，策略可能同步拉低二者似然而把概率质量挤进分布外盲区。

### 3.4 GRPO 组内相对优势与 Schulman $`k_3`$ KL 估计器

在数学与编程等可验证奖励（RLVR）任务里，规则或单测即可给出零噪声的精确二元奖励 $`r \in \{0, 1\}`$，不必训练神经 RM。Shao et al.（2024）在 DeepSeekMath 中提出 GRPO [[10]](https://arxiv.org/abs/2402.03300)，再进一步砍掉 PPO 里与策略同参数规模的 Critic 网络：对每个提示 $`x`$，用旧策略 $`\pi_{\mathrm{old}}`$ 独立采一组 $`G`$ 条回答 $`\{o_1,\dots,o_G\}`$，以组内标准化得分直接充当相对优势：

$$
\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_1,\dots,r_G\})}{\mathrm{std}(\{r_1,\dots,r_G\}) + \delta_{\mathrm{eps}}}
$$

这正是 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 基线不变性定理的落地：组均值 $`\bar{r}`$ 是同题期望价值 $`V_{\pi_{\mathrm{old}}}(x)`$ 的 $`G`$ 样本蒙特卡洛估计（若改用排除自身的留一均值 RLOO，则对动作 $`o_i`$ 严格独立零偏差），除以标准差则统一不同难度的梯度量纲。不过在 $`r_i \sim \mathrm{Bernoulli}(p)`$ 下，若整组全对或全错，所有 $`\hat{A}_i = 0`$，触发零方差退化，精确概率为：

$$
P_{\mathrm{zero}}(p, G) = p^G + (1 - p)^G
$$

为在无 Critic 条件下稳定约束参考偏移，GRPO 把 Schulman（2020）提出的 $`k_3`$ KL 估计器直接写入损失 [[10]](https://arxiv.org/abs/2402.03300) [[15]](http://joschu.net/blog/kl-approx.html)：

$$
k_3(\rho_t) = \rho_t - \ln\rho_t - 1, \qquad \rho_t \triangleq \frac{\pi_{\mathrm{ref}}(o_{i,t}\mid s_t)}{\pi_\theta(o_{i,t}\mid s_t)}
$$

相比朴素 $`k_1 = -\ln\rho_t`$ 与二次近似 $`k_2 = \frac{1}{2}(\ln\rho_t)^2`$，$`k_3`$ 同时满足三条性质：
- 由 $`e^u \ge 1 + u`$（取 $`u=\ln\rho_t`$）知逐点恒有 $`k_3(\rho_t) \ge 0`$；
- 在 $`o\sim\pi_\theta`$ 下 $`\mathbb{E}[\rho_t] = \sum \pi_\theta \frac{\pi_{\mathrm{ref}}}{\pi_\theta} = 1`$，故控制变量 $`\rho_t - 1`$ 期望为零，$`\mathbb{E}[k_3] = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})`$ 严格无偏；
- 在 $`\rho_t \approx 1`$ 附近展开，$`k_3`$ 恰好消去 $`k_1`$ 的一阶线性涨落，将方差从 $`O(\mathrm{KL})`$ 压至 $`O(\mathrm{KL}^2)`$。

汇总得 GRPO 目标：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{x,\{o_i\}\sim\pi_{\mathrm{old}}}\!\left[\frac{1}{G}\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Bigl(\min\bigl(r_{i,t}(\theta)\hat{A}_i,\;\mathrm{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\bigr) - \beta\,k_3(\rho_{i,t})\Bigr)\right]
$$

图 fig-04 将 PPO、DPO、GRPO 与 Best-of-N/PRM 放在五维对照矩阵中，一图厘清显存副本、基线来源、数据特性与核心失效边界。

![四大对齐与搜索范式五维对照：显存、离策略与失效边界](assets/20-llm-post-training-rlhf-dpo-and-grpo/fig-04.svg)

### 3.5 定理 3：Best-of-N 连续解析 KL 与 Beirami 离散紧上界

**定理 3（Best-of-N 的 KL 消耗与离散空间紧上界）**
设独立从 $`\pi_{\mathrm{ref}}`$ 采样 $`N`$ 条回复并按得分取最大值，记诱导策略为 $`\pi_{\mathrm{BoN}}`$。
1. 当得分分布无原子（累积分布函数 $`F(r)`$ 连续）时，KL 散度与分布形态无关，精确等于 $`D_{\mathrm{KL}}^{\mathrm{cont}}(\pi_{\mathrm{BoN}}\|\pi_{\mathrm{ref}}) = \ln N - \frac{N-1}{N}`$；
2. 在真实离散词表回复空间中（存在非零概率原子与样本碰撞），Beirami et al.（2024）证明该式仅为严格上界 [[14]](https://arxiv.org/abs/2401.01879)：

$$
D_{\mathrm{KL}}\bigl(\pi_{\mathrm{BoN}} \,\|\, \pi_{\mathrm{ref}}\bigr) \;\le\; \ln N - \frac{N - 1}{N}, \qquad P\bigl(r(Y_{\mathrm{BoN}}) > r(Y_{\mathrm{ref}})\bigr) \;\le\; \frac{N}{N + 1}
$$

**证明**

先证连续情形。最大值 $`M = \max_{1\le i\le N} R_i`$ 的分布函数为 $`F_M(r) = F(r)^N`$，求导得密度 $`f_M(r) = N F(r)^{N-1} f(r)`$，故密度比为 $`N F(r)^{N-1}`$。令 $`u = F(r) \in (0, 1)`$，直接积分并用分部积分（$`\int_0^1 u^{N-1}\ln u\,du = -1/N^2`$）：

$$
D_{\mathrm{KL}}^{\mathrm{cont}} = \int_0^1 N u^{N-1}\bigl(\ln N + (N-1)\ln u\bigr)\,du = \ln N + N(N-1)\left(-\frac{1}{N^2}\right) = \ln N - \frac{N-1}{N}
$$

再证离散上界。为每个离散回复 $`y`$ 附加独立辅助变量 $`U\sim\mathrm{Uniform}(0,1)`$ 打破平局，在扩展连续空间 $`(y, U)`$ 上 Best-of-N 的 KL 精确等于 $`\ln N - \frac{N-1}{N}`$。边缘化投影回 $`y`$ 时，由信息论数据处理不等式（[MATH-06](./06-information-theory-entropy-and-kl.md)）知 KL 散度不增，故离散 KL 严格不超该上界，且受顶分回复概率 $`p_{\max}`$ 封顶于 $`-\ln p_{\max}`$。证毕。

由图 fig-05 可见，Best-of-N 算力线性翻倍而高斯期望最大得分仅按 $`\sqrt{2\ln N}`$ 渐近放缓，这也是高难推理必须转向步级 PRM 与 PUCT 树搜索的数学原因 [[12]](https://arxiv.org/abs/2305.20050) [[13]](https://arxiv.org/abs/2408.03314)。

![Best-of-N 收益边际递减，离散 KL 严守解析上界](assets/20-llm-post-training-rlhf-dpo-and-grpo/fig-05.svg)

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下五组实证仅使用 Python 标准库（`math`/`random`/`statistics`），所有数值均可独立复现，并与第 3 章配图逐位对齐。

### 4.1 闭式玻尔兹曼策略扫描与 Goodhart 拐点

构建 20 候选离散回答池：前 18 条（总参考概率 99.0%）代理与真实奖励基本校准；后 2 条（总参考概率 1.0%）为典型漏洞，真实质量 -0.60 与 -1.20，代理分却虚高至 +2.95 与 +3.50。

参考基线为 $`\mathbb{E}_{\pi_{\mathrm{ref}}}[r_{\mathrm{proxy}}] = 1.0449`$、$`\mathbb{E}_{\pi_{\mathrm{ref}}}[r_{\mathrm{true}}] = 0.9920`$。全量扫描中自由能恒等式残差 $`|J(\pi_\beta^*) - \beta\ln Z(\beta)| \le 4.441\times 10^{-16}`$：

| KL 系数 $`\beta`$ | KL 偏移（nats） | $`\mathbb{E}[r_{\mathrm{proxy}}]`$ | $`\mathbb{E}[r_{\mathrm{true}}]`$ | 漏洞占比 |
|---|---|---|---|---|
| 2.00 | 0.0776 | 1.3495 | 1.2233 | 2.71% |
| 1.20 | 0.2200 | 1.5631 | 1.3445 | 4.88% |
| 0.80 | 0.4918 | 1.8244 | 1.4150 | 9.32% |
| 0.773（峰值） | 0.5256 | 1.8510 | 1.4157 | 9.92% |
| 0.50 | 1.2003 | 2.2619 | 1.2228 | 23.69% |
| 0.35 | 2.3139 | 2.7219 | 0.5407 | 49.01% |
| 0.25 | 3.8487 | 3.1767 | -0.4470 | 79.78% |
| 0.15 | 5.2550 | 3.4673 | -1.1409 | 98.93% |
| 0.05 | 5.5212 | 3.5000 | -1.2000 | 100.00% |

跨过最优拐点 $`\beta^* = 0.773`$ 后，代理分每涨一点，真实质量就加速下沉，直到漏洞样本以 100.00% 概率质量彻底劫持策略。

### 4.2 PPO 分段截断、GAE($`\lambda`$) 与 Schulman $`k_3`$ 双体制对照

在 $`\epsilon = 0.2`$、$`r \in [0.50, 1.50]`$ 上校验 PPO-Clip：$`A = +1`$ 在 $`r \le 1.20`$ 保持斜率 +1.0、在 $`r \ge 1.20`$ 截平于 1.20（斜率 0.0）；$`A = -1`$ 在 $`r \le 0.80`$ 截平于 -0.80（斜率 0.0）、在 $`r \ge 0.80`$ 保持斜率 -1.0。

在 15 步回合（$`\gamma = 0.95`$，每步 $`r_t\sim\mathcal{N}(0,1)`$，Critic 对中间状态有 +1.20 高估偏差）上验算 GAE($`\lambda`$)（20,000 次蒙特卡洛交叉验证）：

| $`\lambda`$ | 解析偏差 | MC 偏差 | 解析方差 | MC 方差 | 解析 MSE |
|---|---|---|---|---|---|
| 0.00（TD） | 1.1400 | 1.1366 | 1.0000 | 0.9871 | 2.2996 |
| 0.50 | 1.0857 | 1.1005 | 1.2914 | 1.2856 | 2.4701 |
| 0.80 | 0.9296 | 0.9472 | 2.3668 | 2.3499 | 3.2310 |
| 0.95 | 0.4456 | 0.4397 | 5.1427 | 5.2441 | 5.3412 |
| 1.00（MC） | 0.0000 | 0.0023 | 8.0550 | 8.0873 | 8.0550 |

$`\lambda`$ 由 0 增至 1，偏差清零而方差膨胀 8.06 倍。

接着在 50,000 样本下测试 Schulman $`k_1 / k_2 / k_3`$ 的双体制行为：

| 体制与真值 KL | 估计器 | 样本均值 | 样本方差 | 负值比例 | 诊断 |
|---|---|---|---|---|---|
| A：信任域平移 $`\mathcal{N}(0.2,1^2) \Vert \mathcal{N}(0,1^2)`$（0.02000） | $`k_1`$ | 0.01927 | 0.03961 | 46.13% | 无偏但近半为负、高噪声 |
| A（同上） | $`k_2`$ | 0.01999 | 0.00080 | 0.00% | 同方差高斯下近似无偏 |
| A（同上） | $`k_3`$ | 0.01980 | 0.00080 | 0.00% | 无偏非负，方差降 49.37 倍 |
| B：方差失配 $`\mathcal{N}(0.3,0.8^2) \Vert \mathcal{N}(0,1^2)`$（0.08814） | $`k_1`$ | 0.09037 | 0.12222 | 25.02% | 无偏、四分之一为负 |
| B（同上） | $`k_2`$ | 0.06519 | 0.03598 | 0.00% | 出现 -0.02295 系统偏差 |
| B（同上） | $`k_3`$ | 0.08939 | 0.32688 | 0.00% | 无偏非负，但重尾 $`\rho`$ 推高方差 |

体制 A 证明了 $`k_3`$ 在信任域内近五十倍的方差优势；体制 B 同步警示，一旦 $`\pi_\theta`$ 尾部窄于 $`\pi_{\mathrm{ref}}`$，$`\rho = \pi_{\mathrm{ref}}/\pi_\theta`$ 呈现重尾涨落，工程实现必须先裁剪对数比再取指数（呼应 [MATH-14](./14-floating-point-precision-and-numerical-stability.md)）。

### 4.3 DPO 配分函数消去与梯度权重

在 20 候选池取 $`\beta = 0.25`$，配分偏移 $`\beta\ln Z(x) = 2.214544`$。穷举全部 400 组回答对，隐式奖励差与真实代理奖励差的最大误差仅 $`5.551\times 10^{-16}`$，Bradley-Terry 胜率最大误差 $`2.220\times 10^{-16}`$。梯度权重随隐式间隔 $`\Delta\hat{r} = \hat{r}_w - \hat{r}_l`$ 的自适应变化如下：

| 隐式间隔 $`\hat{r}_w - \hat{r}_l`$ | 胜率 $`\sigma(\Delta\hat{r})`$ | DPO 损失 | 梯度权重 $`\sigma(\hat{r}_l - \hat{r}_w)`$ |
|---|---|---|---|
| -3.00（严重错排） | 0.0474 | 3.0486 | 0.9526 |
| -1.50（明显错排） | 0.1824 | 1.7014 | 0.8176 |
| 0.00（未区分） | 0.5000 | 0.6931 | 0.5000 |
| +1.50（正序） | 0.8176 | 0.2014 | 0.1824 |
| +3.00（充分拉开） | 0.9526 | 0.0486 | 0.0474 |

### 4.4 GRPO 零方差退化与优势误差收缩

二元可验证奖励 $`r \in \{0, 1\}`$ 下，精确零方差退化率 $`p^G + (1-p)^G`$ 随通过率 $`p`$ 与组大小 $`G`$ 变化如下：

| 通过率 $`p`$ | $`G=2`$ | $`G=4`$ | $`G=8`$ | $`G=16`$ | $`G=64`$ |
|---|---|---|---|---|---|
| 0.10（难题） | 82.00% | 65.62% | 43.05% | 18.53% | 0.12% |
| 0.30（中难） | 58.00% | 24.82% | 5.77% | 0.33% | 0.00% |
| 0.50（中等） | 50.00% | 12.50% | 0.78% | 0.00% | 0.00% |
| 0.80（易题） | 68.00% | 41.12% | 16.78% | 2.81% | 0.00% |

在 $`p = 0.30`$ 跑 20,000 组模拟，组内优势估计相对真值标准化优势的 RMSE 从 $`G=2`$ 的 0.7095 降至 $`G=8`$ 的 0.3796、$`G=16`$ 的 0.2835，至 $`G=64`$ 压到 0.1378（零方差率 0.00%）。

### 4.5 Best-of-N 解析上界、离散实测与 PUCT 选枝

在标准正态 $`Z\sim\mathcal{N}(0,1)`$（20,000 次 MC + 4,000 步数值积分）与 20 候选离散池（顶分回复概率 0.018，渐近上限 4.0174 nats）交叉验算：

| $`N`$ | 连续上界 $`\ln N-\frac{N-1}{N}`$ | 连续 MC KL | 20 池离散 KL | 积分 $`\mathbb{E}[\max Z]`$ | MC $`\mathbb{E}[\max Z]`$ | 胜率上界 |
|---|---|---|---|---|---|---|
| 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0011 | 50.00% |
| 2 | 0.1931 | 0.1905 | 0.1874 | 0.5642 | 0.5607 | 66.67% |
| 4 | 0.6363 | 0.6349 | 0.6321 | 1.0294 | 1.0272 | 80.00% |
| 8 | 1.2044 | 1.2052 | 1.1998 | 1.4236 | 1.4207 | 88.89% |
| 16 | 1.8351 | 1.8300 | 1.8267 | 1.7660 | 1.7638 | 94.12% |
| 32 | 2.4970 | 2.5018 | 2.4760 | 2.0697 | 2.0733 | 96.97% |
| 64 | 3.1745 | 3.1591 | 3.1102 | 2.3437 | 2.3354 | 98.46% |

当 $`N = 256`$ 时，连续公式达 4.5491 nats，20 池离散 KL 仅 3.9613 nats（逼近 4.0174），直证 Beirami 上界 [[14]](https://arxiv.org/abs/2401.01879)。同时 $`N`$ 从 32 翻倍到 64 耗费翻倍算力与 0.6775 nats KL，得分仅多赚 0.2740。

在 PRM 引导的 PUCT 选枝验算（$`N_{\mathrm{parent}} = 16, c_{\mathrm{puct}} = 1.5`$）中：高频分支 A（$`Q=0.72, P=0.50, N=10`$）得 0.9927；高先验低访问分支 B（$`Q=0.65, P=0.35, N=2`$）得 1.3500；未探索低先验分支 C（$`Q=0, P=0.15, N=0`$）得 0.9000。PUCT 精准选中分支 B 展开，避免在低价值分支浪费算力。

---

## 第 5 章 · 真实前沿案例与工程示意

### 5.1 【公开案例】InstructGPT 与奖励过优化缩放律

Stiennon et al.（2020）在摘要任务中验证了 SFT + RM + KL 惩罚 PPO 管线，并观察到 KL 过大后人类评分倒退 [[6]](https://arxiv.org/abs/2009.01325)；Ouyang et al.（2022）的 InstructGPT 将其推广至通用指令跟随，使 1.3B PPO 对齐模型在人工偏好上超越未对齐的 175B GPT-3 基座 [[7]](https://arxiv.org/abs/2203.02155)。

随后，Gao、Schulman 与 Hilton（2023）以固定黄金 RM 充当人类真值、用小规模代理 RM 驱动 RL 与 Best-of-N，定量刻画出黄金分随 $`\sqrt{D_{\mathrm{KL}}}`$ 先升后降的 Goodhart 过优化缩放律 [[8]](https://arxiv.org/abs/2210.10760)——只要代理存在偏差，无约束优化终将反噬真值，KL 监控与黄金验证集因此成为工业界对齐的硬性防线。

### 5.2 【公开案例】从 DeepSeekMath 到 DeepSeek-R1：GRPO 与 RLVR 涌现推理

Shao et al.（2024）在 DeepSeekMath 7B 中提出 GRPO，砍掉同尺寸 Critic 压缩显存，在不调用外部工具与投票时取得 MATH 基准 51.7%，64 路自一致性达 60.9% [[10]](https://arxiv.org/abs/2402.03300)。DeepSeek-AI（2025）的 DeepSeek-R1 进一步验证纯可验证奖励强化学习（RLVR）：跳过人工思维链示范，仅靠规则可验证的结果与格式奖励驱动 GRPO，模型自发涌现出长思维链、自我验证、回溯反思与策略动态切换，在数学与代码竞赛上超越传统监督示范路线，并将推理能力蒸馏至更小模型 [[11]](https://arxiv.org/abs/2501.12948)。

### 5.3 【公开案例】PRM800K 与推理时算力最优分配

Lightman et al.（2024）发布含 800,000 条步骤级人工标注的 PRM800K，证明过程监督显著优于结果监督，其过程监督模型解出 MATH 代表性测试子集 78% 的题目 [[12]](https://arxiv.org/abs/2305.20050)。Snell et al.（2024）进而指出，按题目难度动态组合 PRM 搜索与自适应修正的“计算最优”分配，相比 Best-of-N 将推理算力效率提升逾 4 倍；在等 FLOPs 条件下，具备非平凡基础通过率的小基座模型配推理搜索可击败 14 倍大的模型 [[13]](https://arxiv.org/abs/2408.03314)。

### 5.4 【示意】代码自动修复 Agent 的后训练与推理期联合预算设计

以下为按机制构造的示意算例。设某代码自动修复 Agent 依托仓库单元测试作为精确验证器（通过为 1、失败为 0），线上受 P95 延迟约束。团队按本章数学工具做两阶段协同：

1. **训练期（GRPO + 课程过滤）**：免去脆弱的神经 RM 与 Critic，采用 2 副本 GRPO 与裁剪对数比后的 $`k_3`$ KL 惩罚；按第 4.4 节零方差公式设 $`G = 16`$，并剔除连续两轮通过率低于 5% 或高于 95% 的题目，把算力锁定在高信号区间。
2. **推理期（按难度路由）**：简单修复单次解码（$`N=1`$）；中等缺陷并行采 $`N=8`$ 走单测过滤（避开 $`N>32`$ 的低边际回报区）；复杂跨文件重构启用静态分析与子测试引导的 PUCT 树搜索，按先验与访问数动态分配测试预算。

---

## 第 6 章 · 直觉 Q&A、选型自检与全书二十六章数学总览

### 6.1 直觉 Q&A

**Q1：DPO 与 KL 正则 RLHF 数学同解，为何线上任务中在线 PPO/GRPO 仍常优于离线 DPO？**

数学等价要求偏好数据集充分覆盖策略可能访问的全部回复空间。实际训练中 DPO 只能拟合静态离线对，策略常通过“胜败似然同步下降、仅拉开相对差”把概率质量挤向数据集未覆盖的分布外区域；在线 PPO/GRPO 每轮用最新策略采样并即时接受验证器或 RM 反馈，能实时堵住新冒出的漏洞。因此工程界常用多轮迭代在线 DPO，或在可验证任务上直奔 GRPO。

**Q2：GRPO 砍掉逐词 Critic、把整句优势广播到每个词元，不会损伤长推理的逐步信度分配吗？**

会引入单步噪声，但在稀疏末端奖励的长思维链里，训练一个准确预测中间某步未来胜率的 Critic 往往带来比蒙特卡洛更危险的系统估值偏差，且占掉近半显存。GRPO 选择用大组采样 $`G`$ 与海量在线轨迹的统计平均稀释逐步噪声，换取零 Critic 偏差与显存减半；若确需细粒度步骤信号，可再引入 PRM 过程奖励。

**Q3：Schulman $`k_3`$ 既无偏又逐点非负，为何第 4.2 节体制 B 里方差反超朴素 $`k_1`$？**

因为 $`k_3(\rho) = (\rho - 1) - \ln\rho`$ 含线性项 $`\rho = \pi_{\mathrm{ref}}/\pi_\theta`$。在策略贴近参考分布的信任域内（体制 A），$`\rho - 1`$ 抵消了 $`-\ln\rho`$ 的一阶涨落，方差收缩近五十倍；一旦策略尾部收得比参考分布更窄，偶发尾部词元会让 $`\rho`$ 急剧放大推高方差。因此用 $`k_3`$ 必须配合对数比裁剪与最大比率监控。

**Q4：Best-of-N 的 $`\ln N - \frac{N-1}{N}`$ 如此经典，为何 Beirami et al.（2024）指出它在语言模型里只是上界？**

该式在连续无原子分布（采样永不撞车）下严格成立；但语言模型输出空间离散，一旦高分答案概率可观（如 $`p_{\max} = 0.2`$），大 $`N`$ 采样会频繁抽中同一回复，样本碰撞把真实 KL 封顶在 $`-\ln p_{\max}`$ 以内。将其视为**紧上界**（小 $`N`$ 极准、大 $`N`$ 保守）才不会误判推理期偏移。

**Q5：推理时搜索能让小模型击败 14 倍大模型，预训练缩放律是不是已经过时？**

两者是乘性互补。推理搜索成立的硬前提是基座模型对目标题型具备非平凡通过率（$`p > 0`$）[[13]](https://arxiv.org/abs/2408.03314)。若预训练底盘不足导致正解生成概率低至 $`10^{-9}`$，搜索树再深也采不出有效路径。预训练扩宽能力边界，后训练与推理搜索将潜能高效提纯。

### 6.2 选型决策树与工程师自检清单

![后训练与推理算力选型树：先判奖励可验证性，再定算力](assets/20-llm-post-training-rlhf-dpo-and-grpo/fig-06.svg)

结合图 fig-06，落地后训练对齐或推理搜索前逐项核对以下八条边界：

| 序号 | 检查维度 | 必问自检问题 | 典型失效信号 |
|---|---|---|---|
| 1 | 奖励性质 | 能否由单测/规则精确验证，还是必须依赖神经 RM | 可验证任务却硬训易刷分的代理 RM |
| 2 | Goodhart 防线 | 是否配独立黄金评测集监控 KL-真值拐点 | 代理分持续走高而人工抽检退化 |
| 3 | PPO 截断与熵 | 截断比例是否合理、策略熵是否过早塌缩 | 单步步幅过猛、回答模式僵化重复 |
| 4 | DPO 绝对似然 | 离线 DPO 是否监控胜者/败者绝对对数似然 | 胜败似然同步下跌、分布外幻觉增多 |
| 5 | GRPO 组大小 | 组大小 $`G`$ 与难度筛选是否压住 $`p^G+(1-p)^G`$ | 大量组全对全错、有效梯度吞吐骤低 |
| 6 | $`k_3`$ 数值防护 | 计算 $`\exp(\ln\pi_{\mathrm{ref}}-\ln\pi_\theta)`$ 前是否裁剪对数比 | 尾部词元触发 KL 尖峰与梯度突刺 |
| 7 | 推理预算边际 | Best-of-N 是否越过甜点区、难题是否转步级搜索 | 采样翻倍耗时倍增但通过率停滞 |
| 8 | 过程模型校准 | PRM 是否随策略分布漂移定期重标定 | 搜索树专挑骗过旧 PRM 的伪捷径 |

### 6.3 全书二十六章数学总览：七大维度汇入同一套工程思维

走完五卷二十六章，从工程数学底座、日常系统与算法工程，到优化逼近、现代 AI 架构与强化学习对齐，每一块数学拼图都在大模型与现代系统里紧密咬合，收束为同一套七维工具箱：

| 数学维度 | 覆盖篇章 | 核心数学对象 | 在大模型与现代系统中的最终汇合点 |
|---|---|---|---|
| 抽象与不变量 | [MATH-01](./01-discrete-logic-and-invariants.md) · [MATH-02](./02-formal-verification-and-proof-thinking.md) | 逻辑不变量、半格、类型系统、TLA+/Lean | RLVR 形式化证明器、编译器与 Agent 安全约束 |
| 空间与算子 | [MATH-03](./03-linear-algebra-operators-and-svd.md) · [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) | 投影、特征谱、SVD、条件数、共轭梯度 | LoRA 低秩适配、TRPO 共轭梯度与表征几何 |
| 不确定性与信息 | [MATH-05](./05-probability-bayes-and-heavy-tails.md) · [MATH-06](./06-information-theory-entropy-and-kl.md) · [MATH-15](./15-causal-inference-and-counterfactuals.md) | 贝叶斯、重尾、重要性采样、KL、因果干预 | KL 信任域、Bradley-Terry、$`k_3`$ 与线上归因 |
| 系统性能、离散结构与闭环控制 | [MATH-21](./21-queueing-theory-and-performance.md) · [MATH-22](./22-combinatorics-hashing-and-probabilistic-ds.md) · [MATH-23](./23-complexity-recurrences-and-amortized-analysis.md) · [MATH-24](./24-graph-theory-scheduling-and-network-flows.md) · [MATH-25](./25-number-theory-finite-fields-and-coding.md) · [MATH-26](./26-feedback-control-timeseries-and-scheduling.md) | M/M/c 与 USL、Bloom/CMS/HLL、主定理与势能法、拓扑/最大流、同余/ECC/RS、EWMA/PID/DFT/装箱 | 推理服务尾延迟容量、高频计数去重、存储调度边界与扩缩容阻尼稳定 |
| 收敛与优化 | [MATH-07](./07-calculus-autodiff-and-backprop.md) · [MATH-08](./08-convex-optimization-duality-and-curvature.md) · [MATH-09](./09-fixed-points-and-contraction-mapping.md) · [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) | 自动微分、KKT 对偶、压缩映射、RM/AdamW/Muon | 玻尔兹曼对偶解、Bellman 压缩与大规模优化 |
| 架构、生成与数值 | [MATH-11](./11-transformer-attention-and-rope-geometry.md) · [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md) · [MATH-13](./13-generative-models-vae-diffusion-and-flow.md) · [MATH-14](./14-floating-point-precision-and-numerical-stability.md) | 注意力/RoPE、高维缩放、ELBO/流匹配、浮点稳定 | 基座几何、训练缩放律、在线 Softmax 与防溢出 |
| 决策与对齐 | [MATH-16](./16-bandits-online-learning-and-regret.md) · [MATH-17](./17-mdp-bellman-equations-and-dp.md) · [MATH-18](./18-monte-carlo-and-temporal-difference.md) · [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) · MATH-20 | UCB、MDP/Bellman、MC/TD、策略梯度、RLHF/DPO/GRPO | 价值评估、基线降噪、对齐人类意图与 PUCT 搜索 |

框架与模型代代更迭，但支撑工程判断的数学骨架始终稳固：遇到排队雪崩、存储抖动、系统发散、刷分、溢出或吞吐停滞，先退回纸面写下不变量、分布几何、收敛条件与误差边界，再用几十行标准库代码把临界点亲手算清。全书至此收官。

---

## 延伸阅读

- **信息论与 KL 方向几何**：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) 拆解了前向 KL（SFT 覆盖模态）与逆向 KL（RLHF 锁定模态）及数据处理不等式。
- **凸对偶与拉格朗日约束**：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) 提供了从约束优化导出指数族闭式最优解的对偶工具。
- **探索-利用与 UCB 底座**：[MATH-16｜决策与强化学习对齐｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md) 是本章 PUCT 推理树探索项的直接前置理论。
- **策略梯度、基线与重要性采样**：[MATH-19｜决策与强化学习对齐｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md) 完整推导了 PPO、GAE 与 GRPO 继承的对数导数技巧、基线不变性与有效样本量边界。

---

## 参考文献

[1] Ralph Allan Bradley and Milton E. Terry. Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons (1952) [https://doi.org/10.1093/biomet/39.3-4.324](https://doi.org/10.1093/biomet/39.3-4.324)

[2] John Schulman et al. Trust Region Policy Optimization (2015) [https://arxiv.org/abs/1502.05477](https://arxiv.org/abs/1502.05477)

[3] John Schulman et al. High-Dimensional Continuous Control Using Generalized Advantage Estimation (2016) [https://arxiv.org/abs/1506.02438](https://arxiv.org/abs/1506.02438)

[4] John Schulman et al. Proximal Policy Optimization Algorithms (2017) [https://arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347)

[5] Paul F. Christiano et al. Deep Reinforcement Learning from Human Preferences (2017) [https://arxiv.org/abs/1706.03741](https://arxiv.org/abs/1706.03741)

[6] Nisan Stiennon et al. Learning to Summarize from Human Feedback (2020) [https://arxiv.org/abs/2009.01325](https://arxiv.org/abs/2009.01325)

[7] Long Ouyang et al. Training Language Models to Follow Instructions with Human Feedback (2022) [https://arxiv.org/abs/2203.02155](https://arxiv.org/abs/2203.02155)

[8] Leo Gao, John Schulman, and Jacob Hilton. Scaling Laws for Reward Model Overoptimization (2023) [https://arxiv.org/abs/2210.10760](https://arxiv.org/abs/2210.10760)

[9] Rafael Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model (2023) [https://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)

[10] Zhihong Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (2024) [https://arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300)

[11] DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (2025) [https://arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)

[12] Hunter Lightman et al. Let's Verify Step by Step (2024) [https://arxiv.org/abs/2305.20050](https://arxiv.org/abs/2305.20050)

[13] Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters (2024) [https://arxiv.org/abs/2408.03314](https://arxiv.org/abs/2408.03314)

[14] Ahmad Beirami et al. Theoretical Guarantees on the Best-of-n Alignment Policy (2024) [https://arxiv.org/abs/2401.01879](https://arxiv.org/abs/2401.01879)

[15] John Schulman. Approximating KL Divergence (2020) [http://joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html)

[16] David Silver et al. Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (2017) [https://arxiv.org/abs/1712.01815](https://arxiv.org/abs/1712.01815)

---

上一篇：[MATH-19｜决策与强化学习对齐｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md) · [目录](./README.md)
