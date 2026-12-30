# MATH-00｜索引｜程序员的数学思维

> 写给做后端、分布式系统与 AI 工程的程序员。不按大学数学教材分科，只挑线上排障、容量估算和读现代 AI 论文时真正绕不开的数学推导；每个关键结论都配一份零第三方依赖的 Python 验算脚本，直接跑出数字。

---

## 精选互动长文（从这 5 篇开始读）

把程序员最常撞墙的五个具体问题拆透，文字推导与可拖拽的实时图形融在同一条阅读流里：

1. **[为什么 CPU 才 75%，接口 P99 已经超时](./essays/why-75-percent-cpu-breaks-p99.html)**
   在真实请求流水线里拖动到达率，亲眼看队列如何在 $`\rho \to 1`$ 处堆积、8 条分片队列为何比共享池慢 14 倍，以及多核机器为何越过 USL 拐点后越加核越慢。
2. **[64 位 ID 什么时候撞车，Bloom Filter 为什么不是哈希越多越准](./essays/bloom-filters-and-id-collisions.html)**
   把生日悖论压进可视化槽位网格；在可点击的 48 位位数组里亲手插键、制造一次假阳性，看清误报率为什么在半满时触底；再拖虚拟节点数观察一致性哈希环的负载收敛。
3. **[为什么自动扩缩容一调就抖，而 TCP 却能自己跑向公平](./essays/why-autoscaling-oscillates.html)**
   拖大观测延迟亲手把 HPA 调成剧烈震荡再用微分阻尼救回来；在双流相平面上单步步进，看清 AIMD 如何在没有中心协调的情况下把两条流推向公平点。
4. **[Attention 为什么要除以 √dₖ，以及 RoPE 怎么用旋转编码位置](./essays/attention-temperature-and-rope.html)**
   拉高维度看未缩放点积如何瞬间把 Softmax 压成独裁 one-hot、梯度归零；整体平移 $`m`$ 与 $`n`$，看两根二维旋转指针如何保持夹角不变。
5. **[为什么 A/B 实验天天看 p 值必翻车，以及辛普森悖论怎么骗过总盘](./essays/ab-testing-peeking-and-simpson.html)**
   在 200 组 A/A 空实验里观察每日偷看如何把 5% 假阳性吹到 22%+；拖动分群权重当场触发「每组都涨、总盘反跌」的辛普森反转；再在 1,000 格贝叶斯矩阵里算出低基率下的真实假发现率。

---

## 工程工具

- **[线上症状反查与符号表](./quickref.md)**：按 18 种线上/训练症状反向查对应定理、公式与验算命令，附全书统一数学符号表。
- **[极简交互计算台](./playground/index.html)**：覆盖五卷 10 组常用模型（SVD、贝叶斯、M/M/c、Bloom、PID/AIMD、优化器、Banach、Attention/RoPE、老虎机、Bellman/RLHF）的纯原生 SVG 参数计算器。
- **[工程实战算题](./exercises.md)**：15 道给真实业务参数手算边界的练习题，全部精确答案由 `python3 tools/verify_exercises.py` 复算。

---

## 完整笔记目录

本地可随时按章运行对应纯标准库脚本复现正文中的全部计算结果：

```bash
python3 tools/math_lab.py list      # 列出全部脚本
python3 tools/math_lab.py 21        # 运行指定章节验算
python3 tools/verify_exercises.py   # 复算 15 道工程算题
```

### 一、工程数学底座

- [01｜离散逻辑、状态机与不变量：为什么程序正确性是数学归纳](./01-discrete-logic-and-invariants.md)（`calc/01.py`）
- [02｜形式化证明与类型系统：从 Curry-Howard 同构到 TLA+ 与 Lean](./02-formal-verification-and-proof-thinking.md)（`calc/02.py`）
- [03｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md)（`calc/03.py`）
- [04｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md)（`calc/04.py`）
- [05｜概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱](./05-probability-bayes-and-heavy-tails.md)（`calc/05.py`）

### 二、日常系统与算法工程

- [21｜排队论与系统性能数学：利特尔法则、M/M/c、可扩展定律与限流](./21-queueing-theory-and-performance.md)（`calc/21.py`）
- [22｜组合计数、哈希与概率数据结构：生日悖论、Bloom Filter 与 HyperLogLog](./22-combinatorics-hashing-and-probabilistic-ds.md)（`calc/22.py`）
- [23｜算法复杂度、递推与摊还分析：主定理、势能法与 B+Tree/LSM 权衡](./23-complexity-recurrences-and-amortized-analysis.md)（`calc/23.py`）
- [24｜图论、依赖调度与网络流：拓扑排序、最短路、最小割与二分图匹配](./24-graph-theory-scheduling-and-network-flows.md)（`calc/24.py`）
- [25｜数论、有限域与密码学纠删码：同余、RSA/ECC、CRC32 与 Reed-Solomon](./25-number-theory-finite-fields-and-coding.md)（`calc/25.py`）
- [26｜反馈控制、时间序列与资源调度：EWMA、PID 阻尼、频域直觉与装箱优化](./26-feedback-control-timeseries-and-scheduling.md)（`calc/26.py`）

### 三、优化与随机逼近

- [06｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md)（`calc/06.py`）
- [07｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md)（`calc/07.py`）
- [08｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md)（`calc/08.py`）
- [09｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md)（`calc/09.py`）
- [10｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md)（`calc/10.py`）

### 四、现代 AI 架构与生成

- [11｜注意力机制与 Transformer 几何：核视角、Softmax 温度、RoPE 与低秩 KV](./11-transformer-attention-and-rope-geometry.md)（`calc/11.py`）
- [12｜高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md)（`calc/12.py`）
- [13｜生成式模型的数学：从变分下界 ELBO、得分匹配到扩散与流匹配](./13-generative-models-vae-diffusion-and-flow.md)（`calc/13.py`）
- [14｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md)（`calc/14.py`）
- [15｜因果推断与反事实思维：结构因果模型、do-演算与 A/B 实验的混杂陷阱](./15-causal-inference-and-counterfactuals.md)（`calc/15.py`）

### 五、决策与强化学习对齐

- [16｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md)（`calc/16.py`）
- [17｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md)（`calc/17.py`）
- [18｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md)（`calc/18.py`）
- [19｜函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md)（`calc/19.py`）
- [20｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md)（`calc/20.py`）

---

注：强化学习与随机逼近部分（MATH-09、10、17–19）参考了赵世钰《Mathematical Foundations of Reinforcement Learning》（Springer, 2025）的讲法脉络。
