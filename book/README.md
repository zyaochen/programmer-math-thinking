# MATH-00｜索引｜程序员的数学思维：地图、篇目与阅读路径

> **一句话**：把程序员在日常编码、系统排障与现代 AI 研发里绕不开的数学，按「动机算例 → 形式化定义 → 矩阵与几何直觉 → 收敛或稳定性定理 → Python 标准库复算 → 直觉 Q&A」写成一条贯通二十章的因果主线。
>
> 🎯 **这本书解决什么问题**：
> - 很多数学教材按学科切块，读完线性代数、概率论和凸优化后，仍看不出它们如何共同驱动一条微服务 P99 尾延迟告警、一次 FP16 梯度溢出或一次 GRPO 大模型对齐；
> - 很多工程博客只讲调包与经验口诀，遇到条件数发散、重要采样权重坍缩、KL 惩罚失衡或奖励过优化时只能盲目试参；
> - 本书用 20 篇独立成章又前后咬合的长文、121 张统一手绘涂鸦风纯 SVG 配图（含逻辑概念图与数学坐标/向量/等高线/分布/热力图）以及 20 份零第三方依赖 Python 验算脚本，让每个定理都能看见几何形态并跑出精确数字。

![四卷二十章用一条因果链串起程序正确性与前沿大模型数学](assets/00-overview/fig-01.svg)

## 全书六大核心维度

| 维度 | 回答的工程与 AI 问题 | 关键数学工具 | 所在篇章 |
|---|---|---|---|
| 抽象与不变量 | 状态空间如何建模，正确性为何在任意步后保持 | 德摩根律、偏序与并半格、归纳法、Curry-Howard、TLA+ / Lean | MATH-01、02 |
| 空间与算子 | 高维数据与矩阵映射如何投影、压缩、稳定求解 | 正交投影、特征谱、SVD、条件数 $`\kappa(\mathbf{A})`$、共轭梯度、图拉普拉斯 | MATH-03、04 |
| 不确定性与信息 | 噪声下如何更新信念、量化信息差与识别因果 | 贝叶斯共轭、重尾分布、蒙特卡洛、香农熵、KL 散度、do-演算 | MATH-05、06、15 |
| 收敛与优化 | 迭代何时收敛、为何震荡，步长与曲率如何定界 | 自动微分 VJP/JVP、凸对偶 KKT、Banach 压缩映射、Robbins-Monro、AdamW/Muon | MATH-07、08、09、10 |
| 架构、生成与数值 | 现代神经网络为何能学、怎么生成、低精度为何不崩 | 核注意力、RoPE、MLA、高维测度集中、Scaling Laws、ELBO/Score/Flow、BF16/FP8 | MATH-11、12、13、14 |
| 决策与对齐 | 长期回报如何折现、无模型如何学习、大模型如何对齐 | 后悔界、MDP 与 Bellman 算子、MC/TD、Policy Gradient、A2C、PPO/DPO/GRPO | MATH-16、17、18、19、20 |

---

## 全书篇目（4 卷 · 20 章 · 121 张手绘 SVG · 316 条一手引用）

### 卷一 · 工程数学底座（MATH-01 – MATH-05）

| 编号 | 篇章 | 核心机制与实证亮点 | 验算脚本 |
|---|---|---|---|
| MATH-01 | [离散逻辑、状态机与不变量：为什么程序正确性是数学归纳](./01-discrete-logic-and-invariants.md) | 空真、偏序布尔矩阵与 Hasse 边、向量时钟、JDK 二分溢出、并半格 CRDT | `calc/01.py` |
| MATH-02 | [形式化证明与类型系统：从 Curry-Howard 同构到 TLA+ 与 Lean](./02-formal-verification-and-proof-thinking.md) | 命题即类型、代数类型基数消非法态、双线程 BFS 模型检测、对称约简与 Lean 4 | `calc/02.py` |
| MATH-03 | [线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md) | 四大基本子空间、正交投影、幂迭代 PageRank、SVD 单位圆变椭圆、LoRA 低秩 | `calc/03.py` |
| MATH-04 | [数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md) | Hilbert 病态放大、共轭梯度法加速、CSR SpMV 压缩比、Fiedler 谱聚类与 GNN 过平滑 | `calc/04.py` |
| MATH-05 | [概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱](./05-probability-bayes-and-heavy-tails.md) | 基率谬误、期望线性性、重尾帕累托均值抖动、微服务扇出 P99 放大、重要性采样 | `calc/05.py` |

### 卷二 · 优化与随机逼近（MATH-06 – MATH-10）

| 编号 | 篇章 | 核心机制与实证亮点 | 验算脚本 |
|---|---|---|---|
| MATH-06 | [信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) | Kraft-McMillan 与 Huffman 编码、Gibbs 不等式、Forward vs Reverse KL、Wasserstein 与 BPB | `calc/06.py` |
| MATH-07 | [微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md) | 有限差分 U 形误差拐点、对偶数 JVP vs 反向 VJP 引擎、Hessian 向量积、Checkpointing | `calc/07.py` |
| MATH-08 | [凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) | 光滑与强凸步长阈值 $`2/L`$、条件数之字震荡、拉格朗日对偶与 KKT、高维鞍点主导 | `calc/08.py` |
| MATH-09 | [不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) | 完备度量空间、Banach 构造性证明与先/后验界、谱半径 $`\rho<1`$、Bellman 算子 $`\ell_\infty`$ 压缩 | `calc/09.py` |
| MATH-10 | [随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md) | RM 收敛三条件、Dvoretzky 统一框架、动量与 AdamW 解耦衰减、Muon 五步 Newton-Schulz 正交化 | `calc/10.py` |

### 卷三 · 现代 AI 架构与生成（MATH-11 – MATH-15）

| 编号 | 篇章 | 核心机制与实证亮点 | 验算脚本 |
|---|---|---|---|
| MATH-11 | [注意力机制与 Transformer 几何：核视角、Softmax 温度、RoPE 与低秩 KV](./11-transformer-attention-and-rope-geometry.md) | $`1/\sqrt{d_k}`$ 防熵坍缩、Nadaraya-Watson 核视角、RoPE 旋转群与 YaRN、GQA/MLA 权重吸收 | `calc/11.py` |
| MATH-12 | [高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md) | 高维薄壳与近正交容量、JL 引理、ResNet/Pre-LN/RMSNorm 梯度流、Chinchilla 拉格朗日最优配比 | `calc/12.py` |
| MATH-13 | [生成式模型的数学：从变分下界 ELBO、得分匹配到扩散与流匹配](./13-generative-models-vae-diffusion-and-flow.md) | ELBO 恒等式与重参数化、得分匹配消去 $`Z`$、DDPM 与 SDE/ODE、Flow Matching 与 Reflow 拉直 | `calc/13.py` |
| MATH-14 | [低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md) | FP32/FP16/BF16/FP8 界、Kahan 求和与 Welford 方差、FlashAttention 在线 Softmax、SmoothQuant/GPTQ | `calc/14.py` |
| MATH-15 | [因果推断与反事实思维：结构因果模型、do-演算与 A/B 实验的混杂陷阱](./15-causal-inference-and-counterfactuals.md) | 辛普森悖论、因果三阶梯与链/叉/对撞、后门调整、A/B 偷看假阳性膨胀、CUPED 与 BH-FDR | `calc/15.py` |

### 卷四 · 决策与强化学习对齐（MATH-16 – MATH-20）

| 编号 | 篇章 | 核心机制与实证亮点 | 验算脚本 |
|---|---|---|---|
| MATH-16 | [多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md) | Lai-Robbins KL 下界、Hoeffding 与 UCB1、Beta 后验 Thompson 采样、LinUCB 与对抗 EXP3 | `calc/16.py` |
| MATH-17 | [MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md) | 5×5 Grid World 闭式矩阵求逆、BOE 压缩唯一解、VI/PI/TPI 广义策略迭代、折现率相变临界点 | `calc/17.py` |
| MATH-18 | [无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md) | MC Exploring Starts 与 $`\epsilon`$-软策略、TD 作为 RM 求解器、悬崖行走 Sarsa vs Q-learning、Double Q | `calc/18.py` |
| MATH-19 | [函数逼近、策略梯度与 Actor-Critic：DQN、REINFORCE、Baseline 与重要性采样](./19-function-approximation-policy-gradient-and-ac.md) | 投影贝尔曼误差、Baird 反例致命三要素、DQN 稳定器、策略梯度定理、Baseline 降万倍方差与 ESS | `calc/19.py` |
| MATH-20 | [大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md) | Bradley-Terry 与 KL 玻尔兹曼闭式解、Goodhart 拐点、PPO Clip、DPO 消去 $`Z`$、GRPO 与 Best-of-N | `calc/20.py` |

---

## 与《Mathematical Foundations of Reinforcement Learning》的呼应地图

本书在写作结构与强化学习理论脉络上深度参考了赵世钰《Mathematical Foundations of Reinforcement Learning》（Springer, 2025）：

- **方法论呼应**：全书每一章都保留了「动机算例先行 → 矩阵/几何统一视角 → 严密收敛定理 → Q&A 拆解直觉误区」的讲解节奏；
- **数学前置打通**：原书附录的概率、序列收敛、压缩映射与梯度下降，以及第 6 章的 Robbins-Monro 与 Dvoretzky 随机逼近，被前移并扩充到本书 MATH-05、MATH-08、MATH-09 与 MATH-10，服务于更广泛的程序与深度学习问题；
- **强化学习完整承接与前沿延伸**：原书第 1–10 章的核心理论被完整沉淀在 MATH-17（Ch.1–4）、MATH-18（Ch.5–7）与 MATH-19（Ch.8–10），并在 MATH-20 顺着同一套数学语言推演至现代大模型的 RLHF/PPO、DPO、GRPO 与推理时搜索。

---

## 按背景选择的四条阅读路径

- **从头系统通读（全书主线）**：按 `MATH-01 → MATH-20` 顺序推进，前置定理与后续应用全部严丝合缝。
- **后端 / 分布式 / 基础设施工程师**：`01 → 02 → 04 → 05 → 09 → 14 → 15`，直接覆盖并发不变量、形式化验证、稀疏求解、重尾 P99、反馈收敛、浮点稳定性与线上 A/B 因果边界。
- **深度学习与大模型算法工程师**：`03 → 06 → 07 → 08 → 10 → 11 → 12 → 13 → 14`，打通 SVD/LoRA、KL/BPB、自动微分、AdamW/Muon、RoPE/MLA、缩放律、Flow Matching 与量化数学。
- **强化学习与大模型后训练实践者**：`05 → 06 → 09 → 10 → 16 → 17 → 18 → 19 → 20`，用最短路径把重要性采样、KL 散度、Banach 压缩与 Robbins-Monro 一直贯通到 PPO、DPO、GRPO 与 Test-Time Scaling。

---

## 本地运行全部验算脚本

仓库 `calc/` 目录收录了全部 20 章的纯 Python 标准库验算脚本（零第三方依赖），可通过统一入口按章复现正文与配图里的每一个数值：

```bash
python3 tools/math_lab.py list      # 列出全部 20 章验算脚本
python3 tools/math_lab.py 17        # 运行 MATH-17 的 5×5 Grid World 与折现率相变验算
python3 tools/math_lab.py 01 09 20  # 依次运行指定章节
python3 tools/math_lab.py --all     # 运行全书 20 份脚本并汇总退出状态
```
