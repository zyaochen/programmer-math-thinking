# 速查手册：线上症状反查与全书统一符号表

> 本手册把《程序员的数学思维》五卷二十六章浓缩为两张日常查阅工具表：第一部分从线上故障与模型训练症状反查背后的数学定理、对应章节与本地复算命令；第二部分汇总全书统一使用的数学符号、量纲与首次展开位置，便于跨卷对照阅读。

---

## 一、线上症状 → 数学机理与验算入口

### 1.1 后端、存储与并发性能（6 条）

| 线上症状 | 核心数学机理与公式 | 对应章节 | 本地验算命令 |
|---|---|---|---|
| 平均 CPU 仅 75%，但接口 P99 尾延迟成倍飙升 | 排队论非线性爆炸与方差放大：M/M/1 响应时间 $`W = \frac{1}{\mu(1-\rho)}`$，一般到达与服务满足 Kingman 近似 $`W_q \approx \frac{c_a^2+c_s^2}{2}\cdot\frac{\rho}{1-\rho}\cdot\frac{1}{\mu}`$；微服务 $`N`$ 路并行扇出时尾延迟放大至 $`1-(1-p)^N`$ | [MATH-21](./21-queueing-theory-and-performance.md)、[MATH-05](./05-probability-bayes-and-heavy-tails.md) | `python3 tools/math_lab.py 21 05` |
| 扩容更多 CPU 核心或增加集群节点，总 QPS 不升反降 | Gunther 通用可扩展定律（USL）：$`C(N) = \frac{N}{1 + \alpha(N-1) + \beta N(N-1)}`$；当缓存一致性同步开销 $`\beta > 0`$ 时存在吞吐拐点 $`N^* = \sqrt{(1-\alpha)/\beta}`$，超过 $`N^*`$ 进入负扩展区 | [MATH-21](./21-queueing-theory-and-performance.md) | `python3 tools/math_lab.py 21` |
| 短链、Trace ID 或 64 位随机数何时开始出现碰撞 | 生日悖论碰撞近似：空间大小为 $`M`$ 时，生成 $`n`$ 个均匀随机 ID 的碰撞概率 $`p(n) \approx 1 - \exp\!\left(-\frac{n(n-1)}{2M}\right)`$，安全阈值按平方根规模 $`n \approx \sqrt{-2M\ln(1-p)}`$ 增长 | [MATH-22](./22-combinatorics-hashing-and-probabilistic-ds.md) | `python3 tools/math_lab.py 22` |
| 去重与基数估算中 Bloom Filter、HyperLogLog 的内存与精度权衡 | Bloom Filter 给定键数 $`n`$ 与误判率 $`p`$，最优哈希数 $`k^* = \frac{m}{n}\ln 2 \approx -\log_2 p`$，位宽下界 $`\frac{m}{n} = \frac{-\ln p}{(\ln 2)^2} \approx 1.4427\log_2(1/p)`$；HyperLogLog 用 $`m`$ 个桶的调和平均把相对标准误压到 $`\sigma \approx 1.04/\sqrt{m}`$ | [MATH-22](./22-combinatorics-hashing-and-probabilistic-ds.md) | `python3 tools/math_lab.py 22` |
| B+Tree 随机写吞吐受限，改用 LSM-Tree 后又出现写放大与读放大 | 外存块模型与 RUM 权衡：B+Tree 单次随机写触发 $`O(\log_B N)`$ 次页更新；LSM-Tree 将随机写转为顺序追加，摊还写代价降至 $`O\!\left(\frac{T}{B}\log_T N\right)`$，但分层合并带来 $`O(T\cdot L)`$ 写放大或 $`O(L)`$ 点查读放大 | [MATH-23](./23-complexity-recurrences-and-amortized-analysis.md) | `python3 tools/math_lab.py 23` |
| 数据库事务死锁频发，或跨机房加粗某条链路带宽后同步吞吐无提升 | 事务锁依赖构成有向图，Kahn 拓扑排序剩余节点或 Tarjan 强连通分量可直接定位死锁环；跨区传输受最大流最小割定理 $`\max |f| = \min c(S, T)`$ 约束，未扩在最小割边上的带宽零收益 | [MATH-24](./24-graph-theory-scheduling-and-network-flows.md) | `python3 tools/math_lab.py 24` |

### 1.2 容错、安全与闭环调度（4 条）

| 线上症状 | 核心数学机理与公式 | 对应章节 | 本地验算命令 |
|---|---|---|---|
| 三副本存储成本过高，切换 Reed-Solomon 纠删码后的空间与修复权衡 | 有限域 $`\mathrm{GF}(2^8)`$ 上的柯西 $`\mathrm{RS}(k, m)`$ 码把存储空间放大从 $`3\times`$ 降到 $`(k+m)/k`$，可容忍任意 $`m`$ 块丢失，但单块失效修复需跨节点读取 $`k`$ 个存活分片重构 | [MATH-25](./25-number-theory-finite-fields-and-coding.md) | `python3 tools/math_lab.py 25` |
| TLS 1.3 握手为何普遍选 256 位 X25519 而不再依赖 3072 位 RSA | 群上难题复杂度鸿沟：椭圆曲线离散对数最优通用攻击 Pollard-rho 复杂度为全指数 $`O(2^{n/2})`$，而大整数分解存在亚指数数域筛；同达 128 位安全强度时，X25519 密钥与计算开销小一个数量级 | [MATH-25](./25-number-theory-finite-fields-and-coding.md) | `python3 tools/math_lab.py 25` |
| HPA 自动扩缩容在目标水位上下反复拉锯震荡 | 指标采集、聚合窗口与容器冷启动构成纯延迟环节 $`e^{-j\omega\tau}`$，引入相位滞后 $`\Delta\phi = \omega\tau`$；当流量波动周期逼近 $`T_{\text{crit}} = 2\tau`$ 时，滞后达 $`\pi`$ 弧度，负反馈翻转为正反馈 | [MATH-26](./26-feedback-control-timeseries-and-scheduling.md) | `python3 tools/math_lab.py 26` |
| 多维 CPU 与内存容器装箱碎片率高，集群总余量充足却调度失败 | 多维向量装箱属于强 NP-hard 组合优化问题，短板资源先耗尽导致其余维度锁死；降序首次适应（FFD）在一维可保证 $`\mathrm{FFD}(I) \le \frac{11}{9}\mathrm{OPT}(I) + \frac{6}{9}`$，多维需按归一化主资源权重排序 | [MATH-26](./26-feedback-control-timeseries-and-scheduling.md) | `python3 tools/math_lab.py 26` |

### 1.3 数值计算与在线实验（4 条）

| 线上症状 | 核心数学机理与公式 | 对应章节 | 本地验算命令 |
|---|---|---|---|
| 线性方程组输入观测仅有微扰，求出的解却剧烈漂移 | 矩阵谱条件数 $`\kappa_2(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})`$ 决定误差放大上限：$`\frac{\|\delta\mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \kappa_2(\mathbf{A})\frac{\|\delta\mathbf{b}\|_2}{\|\mathbf{b}\|_2}`$，病态系统需改用正则化、预处理共轭梯度或 QR/SVD 分解 | [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) | `python3 tools/math_lab.py 04` |
| 混合精度 FP16 训练中途出现 NaN 或小梯度下溢归零 | IEEE 754 FP16 仅 5 位指数，最大正规数 $`65504`$、最小正次正规数 $`2^{-24}`$，极易在 Softmax 指数或反向梯度上溢出；需配合动态 Loss Scaling、Online Softmax 平移最大值或改用 8 位指数的 BF16 | [MATH-14](./14-floating-point-precision-and-numerical-stability.md) | `python3 tools/math_lab.py 14` |
| A/B 实验每天盯盘看 p 值，上线后大量显著结论无法复现 | 固定样本 t 检验的显著性水平 $`\alpha = 0.05`$ 仅对单次查看成立；连续多次偷看使累计假阳性率膨胀至数倍，应改用序贯检验边界、CUPED 协变量降方差与 Benjamini-Hochberg FDR 控制 | [MATH-15](./15-causal-inference-and-counterfactuals.md) | `python3 tools/math_lab.py 15` |
| 每个细分人群的转化率都在上涨，总体汇总指标反而下跌 | 辛普森悖论源于混杂变量 $`Z`$ 同时影响分流比例与结果，直接加总混淆了结构变化与真实因果效应；需按因果图识别后门集合并做调整 $`P(Y\mid\mathrm{do}(X)) = \sum_z P(Y\mid X, z)P(z)`$ | [MATH-15](./15-causal-inference-and-counterfactuals.md) | `python3 tools/math_lab.py 15` |

### 1.4 深度学习与大模型对齐（4 条）

| 线上症状 | 核心数学机理与公式 | 对应章节 | 本地验算命令 |
|---|---|---|---|
| 高维自注意力未做缩放导致权重塌缩为近似 one-hot、梯度消失 | 若 $`\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}`$ 各分量独立且均值 0、方差 1，则点积方差 $`\mathrm{Var}(\mathbf{q}^\top\mathbf{k}) = d_k`$，直接送入 Softmax 会使分布熵坍缩且雅可比接近零；除以 $`\sqrt{d_k}`$ 将 logit 方差归一至 1 | [MATH-11](./11-transformer-attention-and-rope-geometry.md) | `python3 tools/math_lab.py 11` |
| 病态损失山谷中 SGD 沿陡壁剧烈震荡、沿谷底推进极慢 | $`L`$-光滑 $`\mu`$-强凸目标的梯度下降稳定上限为 $`\eta < 2/L`$，最优固定步长 $`\eta^* = \frac{2}{L+\mu}`$ 的收缩率仍受条件数 $`\kappa = L/\mu`$ 限制为 $`\frac{\kappa-1}{\kappa+1}`$；动量与自适应预条件可将其压至 $`\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}`$ | [MATH-08](./08-convex-optimization-duality-and-curvature.md)、[MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) | `python3 tools/math_lab.py 08 10` |
| 固定训练算力预算下，不知该如何分配模型参数量与训练数据量 | Chinchilla 幂律缩放模型 $`L(N, D) = E + A N^{-\alpha} + B D^{-\beta}`$ 在算力约束 $`C \approx 6ND`$ 下求拉格朗日极值，给出最优幂律配比 $`N^*(C) \propto C^{\beta/(\alpha+\beta)}`$ 与 $`D^*(C) \propto C^{\alpha/(\alpha+\beta)}`$ | [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md) | `python3 tools/math_lab.py 12` |
| RLHF 训练中奖励模型分数一路走高，但真实人工评测质量反降 | Goodhart 代理过优化：策略相对参考分布 $`\pi_{\text{ref}}`$ 的 KL 偏离过大后进入奖励模型分布外区域；KL 正则化闭式最优策略为 $`\pi^*(y\mid x) \propto \pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)`$，需控制 $`\beta`$ 与 KL 预算或改用 DPO/GRPO | [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) | `python3 tools/math_lab.py 20` |

---

## 二、全书统一数学符号与量纲速查表

### 2.1 基础记号、线性代数与概率（卷一）

| 符号 | 含义 | 单位 / 取值范围 | 首次展开章节 |
|---|---|---|---|
| $`\preceq, \sqcup`$ | 偏序关系与并半格的最小上界（join）运算 | 满足交换、结合、幂等 | [MATH-01](./01-discrete-logic-and-invariants.md) |
| $`\|T\|, A+B, A\times B`$ | 代数数据类型的状态基数、和类型与积类型 | 非负整数 | [MATH-02](./02-formal-verification-and-proof-thinking.md) |
| $`\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top`$ | 实矩阵的奇异值分解（SVD） | $`\sigma_1 \ge \sigma_2 \ge \dots \ge 0`$ | [MATH-03](./03-linear-algebra-operators-and-svd.md) |
| $`\|\mathbf{A}\|_F, \|\mathbf{A}\|_2`$ | 矩阵的 Frobenius 范数与谱范数（最大奇异值） | 非负实数 | [MATH-03](./03-linear-algebra-operators-and-svd.md) |
| $`\kappa_2(\mathbf{A})`$ | 矩阵 2-范数条件数 $`\sigma_{\max}/\sigma_{\min}`$ | $`[1, +\infty)`$，无量纲 | [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) |
| $`\mathbf{L} = \mathbf{D} - \mathbf{W}`$ | 无向图的组合拉普拉斯矩阵 | 半正定实对称矩阵 | [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) |
| $`\mathbb{E}[X], \mathrm{Var}(X)`$ | 随机变量的期望与方差 | 与 $`X`$、$`X^2`$ 同量纲 | [MATH-05](./05-probability-bayes-and-heavy-tails.md) |
| $`P(H\mid E)`$ | 观测证据 $`E`$ 下的贝叶斯后验概率 | $`[0, 1]`$，无量纲 | [MATH-05](./05-probability-bayes-and-heavy-tails.md) |

### 2.2 系统性能、离散结构与闭环控制（卷二）

| 符号 | 含义 | 单位 / 取值范围 | 首次展开章节 |
|---|---|---|---|
| $`\lambda, \mu, \rho`$ | 到达率、单服务台服务率与利用率 $`\rho = \lambda/(c\mu)`$ | req/s、req/s、$`[0, 1)`$ | [MATH-21](./21-queueing-theory-and-performance.md) |
| $`L, W, W_q`$ | 系统平均在途数、平均响应时间与平均排队等待时间 | 个、s（或 ms） | [MATH-21](./21-queueing-theory-and-performance.md) |
| $`C(N), \alpha, \beta`$ | USL 相对吞吐加速比、串行争用系数与一致性同步系数 | 无量纲，$`\alpha, \beta \ge 0`$ | [MATH-21](./21-queueing-theory-and-performance.md) |
| $`m, n, k, p`$ | Bloom Filter 位宽、元素数、哈希函数个数与理论误判率 | bits、个、正整数、$`(0, 1)`$ | [MATH-22](./22-combinatorics-hashing-and-probabilistic-ds.md) |
| $`\Phi(D), B, T`$ | 势能函数、外存块大小与 LSM 层间容量倍率 | 无量纲、字节/条、$`T \ge 2`$ | [MATH-23](./23-complexity-recurrences-and-amortized-analysis.md) |
| $`G = (V, E), c(S, T)`$ | 有向或无向图及割 $`(S, T)`$ 的总容量 | 顶点数、边容量单位 | [MATH-24](./24-graph-theory-scheduling-and-network-flows.md) |
| $`\mathbb{Z}/n\mathbb{Z}, \mathrm{GF}(2^8)`$ | 模 $`n`$ 同余环与 256 元有限域 | 有限代数结构 | [MATH-25](./25-number-theory-finite-fields-and-coding.md) |
| $`\mathrm{RS}(k, m)`$ | 含 $`k`$ 个数据块与 $`m`$ 个校验块的 Reed-Solomon 码 | 正整数，$`k+m \le 256`$ | [MATH-25](./25-number-theory-finite-fields-and-coding.md) |
| $`K_p, K_i, K_d, \tau`$ | PID 比例/积分/微分增益与观测执行纯延迟 | 控制增益、s | [MATH-26](./26-feedback-control-timeseries-and-scheduling.md) |

### 2.3 信息论、微积分、凸优化与随机逼近（卷三）

| 符号 | 含义 | 单位 / 取值范围 | 首次展开章节 |
|---|---|---|---|
| $`H(p), H(p, q)`$ | 香农熵与交叉熵 | bits（$`\log_2`$）或 nats（$`\ln`$） | [MATH-06](./06-information-theory-entropy-and-kl.md) |
| $`D_{\mathrm{KL}}(p \| q)`$ | 分布 $`p`$ 相对 $`q`$ 的 KL 散度 | $`[0, +\infty)`$，bits 或 nats | [MATH-06](./06-information-theory-entropy-and-kl.md) |
| $`\mathrm{PPL}, \mathrm{BPB}`$ | 语言模型困惑度 $`e^L`$ 与每字节比特数 $`L/(\rho\ln 2)`$ | 无量纲、bits/byte | [MATH-06](./06-information-theory-entropy-and-kl.md) |
| $`\mathbf{J}_f(\mathbf{x}), \mathbf{H}_f(\mathbf{x})`$ | 向量函数的雅可比矩阵与标量函数的海森矩阵 | $`\mathbb{R}^{m\times n}`$、$`\mathbb{R}^{n\times n}`$ | [MATH-07](./07-calculus-autodiff-and-backprop.md) |
| $`L, \mu, \eta`$ | 梯度 Lipschitz 光滑常数、强凸系数与学习率步长 | 正实数 | [MATH-08](./08-convex-optimization-duality-and-curvature.md) |
| $`T, \gamma, \rho(\mathbf{A})`$ | 压缩算子、压缩系数与矩阵谱半径 | $`\gamma \in [0, 1)`$，无量纲 | [MATH-09](./09-fixed-points-and-contraction-mapping.md) |
| $`a_k, \beta_1, \beta_2`$ | Robbins-Monro 衰减步长序列与 Adam 一阶/二阶矩衰减系数 | $`a_k > 0`$、$`\beta_1,\beta_2 \in (0, 1)`$ | [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) |

### 2.4 现代 AI 架构、低精度与因果推断（卷四）

| 符号 | 含义 | 单位 / 取值范围 | 首次展开章节 |
|---|---|---|---|
| $`\mathbf{Q}, \mathbf{K}, \mathbf{V}, d_k`$ | 注意力查询/键/值矩阵与单头键维度 | 张量、正整数（常取 64 或 128） | [MATH-11](./11-transformer-attention-and-rope-geometry.md) |
| $`n_q, n_{kv}, \mathbf{R}_\theta`$ | 查询头数、键值头数（MHA/GQA）与 RoPE 二维旋转矩阵 | 正整数、正交矩阵 | [MATH-11](./11-transformer-attention-and-rope-geometry.md) |
| $`C, N, D`$ | 预训练总计算量、模型参数量与训练 token 数量 | FLOPs、参数数、tokens | [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md) |
| $`\mathcal{L}_{\text{ELBO}}, \mathbf{s}_\theta, \mathbf{v}_\theta`$ | 变分证据下界、对数密度得分函数与流匹配速度场 | nats、向量场 | [MATH-13](./13-generative-models-vae-diffusion-and-flow.md) |
| $`\epsilon_{\text{mach}}, \Delta, \mathrm{SQNR}`$ | 机器精度、均匀量化步长与信号量化噪声比 | 无量纲、与权重同量纲、dB | [MATH-14](./14-floating-point-precision-and-numerical-stability.md) |
| $`\mathrm{do}(X = x), \mathrm{ATE}`$ | 因果干预算子与平均处理效应 $`\mathbb{E}[Y\mid\mathrm{do}(1)] - \mathbb{E}[Y\mid\mathrm{do}(0)]`$ | 概率分布、结果量纲 | [MATH-15](./15-causal-inference-and-counterfactuals.md) |

### 2.5 决策优化与大模型对齐（卷五）

| 符号 | 含义 | 单位 / 取值范围 | 首次展开章节 |
|---|---|---|---|
| $`R_T, \Delta_a, N_a(t)`$ | $`T`$ 轮累计后悔、次优臂期望间隙与臂 $`a`$ 累计拉动次数 | 奖励量纲、非负实数、正整数 | [MATH-16](./16-bandits-online-learning-and-regret.md) |
| $`\mathcal{S}, \mathcal{A}, \mathbf{P}_\pi, \gamma`$ | MDP 状态空间、动作空间、转移概率矩阵与折现因子 | 集合、行随机矩阵、$`\gamma \in [0, 1)`$ | [MATH-17](./17-mdp-bellman-equations-and-dp.md) |
| $`v_\pi(s), q_\pi(s, a), \delta_t`$ | 状态价值函数、动作价值函数与时序差分误差（TD Error） | 折现累计回报量纲 | [MATH-17](./17-mdp-bellman-equations-and-dp.md)、[MATH-18](./18-monte-carlo-and-temporal-difference.md) |
| $`\pi_\theta(a\mid s), A^\pi(s, a), \mathrm{ESS}`$ | 参数化随机策略、优势函数与重要性采样有效样本数 | 概率、回报量纲、$`[1, N]`$ | [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) |
| $`\pi_{\text{ref}}, r_\phi, \beta, Z(x)`$ | 参考策略、奖励模型、KL 正则化温度系数与配分函数 | 概率、无量纲标量、$`\beta > 0`$ | [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) |

---

[返回全书目录](./README.md) · [五卷工程实战算题](./exercises.md) · [手绘交互实验室](./playground/index.html)
