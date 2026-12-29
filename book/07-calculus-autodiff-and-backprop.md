# MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播

> **一句话**：自动微分不靠步长近似，也不靠暴力展开公式，而是将多元链式法则改写为计算图上的雅可比矩阵左乘（VJP）或右乘（JVP），使亿级参数标量损失的全部偏导在一次反向遍历、至多五倍前向算力内精确求得。
>
> 🎯 **这篇解决什么问题**：
> - 为什么把有限差分步长 $`h`$ 从 $`10^{-8}`$ 继续缩小到 $`10^{-14}`$，导数误差反而反弹六个数量级，永远触不到双精度机器精度；
> - 为什么三行代码的 Logistic 递推做符号微分后，十步即膨胀至三万余个算子，而自动微分在计算图上始终只占线性代价；
> - 为什么训练含数十亿参数的神经网络时，反向传播只需一次额外遍历即可求齐全部偏导，而前向自动微分与有限差分都要跑几十亿次；
> - 为什么反向传播常先撞上激活显存墙，以及 Gradient Checkpointing 如何用约一次额外前向重算将显存压至根号级 $`O(\sqrt{L})`$。
>
> 阅读路径与实证说明：第 1 章以三个工程困惑切入；第 2–3 章建立梯度、雅可比、海森、对偶数与计算图伴随量框架并推导四条核心定理；第 4 章以纯 Python 标准库给出约五十行反向引擎与六组实证；第 5–6 章剖析经典论文、PyTorch/JAX 架构、示意场景与直觉 Q&A。所有数值均经标准库脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（有限差分的 U 形地板）**：前向与中心差分受截断误差（$`O(h)`$、$`O(h^2)`$）与舍入误差（$`O(u/h)`$）夹击 [[10]](https://doi.org/10.1007/978-0-387-40065-5) [[11]](https://doi.org/10.1137/1.9780898718027)；双精度最优步长落在 $`\epsilon^{1/2}`$ 与 $`\epsilon^{1/3}`$，最佳误差止步于 $`3.39 \times 10^{-8}`$ 与 $`6.87 \times 10^{-11}`$，且需 $`O(N)`$ 次前向，仅适合低维抽检。
- **结论 2（矩阵结合律分化 JVP 与 VJP）**：对 $`\mathbf{f}:\mathbb{R}^N \to \mathbb{R}^M`$，前向对偶数（JVP）右乘雅可比按列求导，耗 $`O(N \cdot W(\mathbf{f}))`$ [[9]](https://doi.org/10.1145/355586.364791)；反向伴随传播（VJP）左乘按行求导，耗 $`O(M \cdot W(\mathbf{f}))`$ [[1]](https://doi.org/10.1007/BF01931367) [[4]](https://doi.org/10.1137/1.9780898717761)。
- **结论 3（Baur-Strassen 廉价梯度界）**：对任意标量程序 $`f:\mathbb{R}^N \to \mathbb{R}`$，反向 AD 计算 $`(f, \nabla f)`$ 的总操作数满足 $`W(f, \nabla f) \le 5 W(f)`$ [[2]](https://doi.org/10.1016/0304-3975%2883%2990110-X) [[4]](https://doi.org/10.1137/1.9780898717761)，常数与 $`N`$ 无关，构成深度学习训练的复杂度基石 [[3]](https://doi.org/10.1038/323533a0)。
- **结论 4（无矩阵海森向量积）**：Pearlmutter（1994）在反向梯度图上嵌套前向模式，以 $`O(W(f))`$ 代价精确算出 $`\mathbf{H}\mathbf{v}`$，避开 $`O(N^2)`$ 显式海森 [[8]](https://doi.org/10.1162/neco.1994.6.1.147)。
- **结论 5（激活显存亚线性权衡）**：Gradient Checkpointing 按 $`\sqrt{L}`$ 分段重算，将峰值显存压至 $`2\sqrt{L}-1`$ 且至多增加一次额外前向 [[6]](https://arxiv.org/abs/1604.06174)；Revolve 二项调度可进一步压至 $`O(\log L)`$ [[7]](https://doi.org/10.1145/347837.347846)。

本篇是全书「收敛与优化」维度的起点：它承接 [MATH-06](./06-information-theory-entropy-and-kl.md) 中交叉熵与 KL 散度作为标量损失目标的定义，回答「如何以机器精度和线性代价算出亿级参数梯度」；导出的梯度与海森曲率将直接送入下一篇 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 的凸优化与病态山谷分析，并在 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 驱动 SGD、AdamW 与 Muon 优化器。

![四种求导范式中，唯有自动微分兼顾机器精度与线性代价](assets/07-calculus-autodiff-and-backprop/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程落点 |
|---|---|---|---|
| 第 1 章 | 数值、符号与手推为何在高维撞墙 | 截断/舍入、AST 膨胀、维度墙 | 抽检失效、算力瓶颈 |
| 第 2 章 | 如何统一梯度、雅可比、对偶数与伴随量 | 泰勒、$`\mathbf{J}`$/$`\mathbf{H}`$、$`\varepsilon^2=0`$、DAG | JVP/VJP、共享累加 |
| 第 3 章 | 四条核心误差与复杂度定理如何推导 | U 形极小、Baur-Strassen、HVP、$`\sqrt{L}`$ | 最优步长、$`\le 5\times`$、重算 |
| 第 4 章 | 纯 Python 如何逐位复现六组实证 | 50 行 `Val`、`Dual`、Revolve DP | $`<10^{-15}`$ 校验、百/千层 |
| 第 5 章 | 理论如何塑造经典论文与现代框架 | 动态 Tape、一等变换、子线性显存 | Nature 1986、PyTorch/JAX |
| 第 6 章 | 高频误区如何澄清、线上怎么排障 | 次梯度、原地修改冲突、选型树 | 抽检口径与八项自检 |

---

## 第 1 章 · 动机与直觉：为什么工程上会在求导这件事上反复撞墙

学过微积分的程序员都背过导数极限 $`f'(x) = \lim_{h \to 0} \frac{f(x+h)-f(x)}{h}`$，也手推过链式法则。但当对象从单变量黑板公式变成含条件分支、共享中间量与亿级参数的程序时，有限差分、符号微分与手工解析会在三条完全不同的路径上同时失效。

### 1.1 动机算例一：步长缩到 $`10^{-14}`$，有限差分反而越算越歪

为自定义算子 $`g(x) = e^x \tanh(x)`$ 验证反向实现时，在 $`x = 1.1`$ 处用前向差分 $`(g(x+h)-g(x))/h`$ 探测导数。若按极限直觉把 $`h`$ 设小到 $`10^{-12}`$，绝对误差高达 $`3.92 \times 10^{-4}`$；继续压到 $`10^{-14}`$，误差反弹至 $`2.44 \times 10^{-2}`$。

即便调到最优点 $`h = 10^{-8}`$，误差 $`3.39 \times 10^{-8}`$ 仍比双精度机器精度（$`2^{-52} \approx 2.22 \times 10^{-16}`$）差八个数量级。原因在于双精度仅有 53 位二进制尾数 [[11]](https://doi.org/10.1137/1.9780898718027)：$`h`$ 过小时 $`g(x+h)`$ 与 $`g(x)`$ 高位几乎重合，相减引发灾难性抵消，残余舍入噪声再除以 $`h`$ 被按 $`1/h`$ 放大 [[10]](https://doi.org/10.1007/978-0-387-40065-5)。

### 1.2 动机算例二：三行 Logistic 迭代，符号微分膨胀出三万个算子

Baydin 等人在自动微分综述中用离散 Logistic 映射 $`l_{k+1} = 4 l_k (1 - l_k)`$（$`l_0 = x`$）揭示了符号微分的表达瓶颈 [[5]](https://jmlr.org/papers/v18/17-468.html)。循环 10 步前向仅 30 次算术运算；可若把递推展开成代数树再反复套用乘积法则 $`4A'(1-A) - 4AA'`$，每步都会复制子树，10 步后朴素符号导数膨胀到 30,720 个算子（即便因式分解而不做公共子式消除也有 3,079 个）。加上真实代码充斥 if/else 与 while 循环，静态符号公式根本无法直接覆盖控制流。

### 1.3 动机算例三：十亿参数标量损失，维度之墙淘汰 $`O(N)`$ 方案

神经网络训练的核心映射高度不对称：输入参数 $`\boldsymbol{\theta} \in \mathbb{R}^N`$ 动辄数百万乃至千亿维，输出损失 $`L(\boldsymbol{\theta}) \in \mathbb{R}`$ 却只有 1 维。有限差分与前向自动微分每次遍历只能沿一个基向量算出 1 个偏导，求满全量梯度需要跑 $`N`$ 遍前向——对单次前向 100 毫秒的十亿参数模型，一步更新耗时超过三年。突破维度之墙的钥匙不在近似，而在把链式法则的矩阵连乘顺序从右向左翻转为从左向右。

---

## 第 2 章 · 形式化定义与矩阵/计算图视角：梯度、雅可比、海森与对偶数

为了将多元微积分与自动微分框架实现统一衔接，本节将导数、矩阵算子与有向无环计算图统一到同一套符号口径下。

### 2.1 梯度、方向导数与多元泰勒一阶/二阶展开

设标量函数 $`f: \mathbb{R}^N \to \mathbb{R}`$ 连续可微，沿非零方向 $`\mathbf{v} \in \mathbb{R}^N`$ 的方向导数满足：

$$
D_{\mathbf{v}} f(\mathbf{x}) = \lim_{t \to 0} \frac{f(\mathbf{x} + t\mathbf{v}) - f(\mathbf{x})}{t} = \nabla f(\mathbf{x})^\top \mathbf{v}
$$

其中列向量 $`\nabla f(\mathbf{x}) = \bigl[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_N}\bigr]^\top`$ 称为梯度。由 Cauchy-Schwarz 不等式，单位球面 $`\|\mathbf{v}\|_2 = 1`$ 上 $`|\nabla f(\mathbf{x})^\top \mathbf{v}| \le \|\nabla f(\mathbf{x})\|_2`$，等号在梯度同向与反向取到极值。因此梯度指向局部最快上升方向，负梯度指向最速下降方向，且垂直于过 $`\mathbf{x}`$ 的等值面。

若 $`f`$ 二阶连续可微，对一元切片 $`\phi(t) = f(\mathbf{x} + t\mathbf{p})`$ 在 $`t = 0`$ 作二阶泰勒展开并取 $`t = 1`$，得多元泰勒二阶展开：

$$
f(\mathbf{x} + \mathbf{p}) = f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{p} + \frac{1}{2}\mathbf{p}^\top \mathbf{H}_f(\mathbf{x})\,\mathbf{p} + o\bigl(\|\mathbf{p}\|_2^2\bigr)
$$

其中海森矩阵 $`\mathbf{H}_f(\mathbf{x}) \in \mathbb{R}^{N \times N}`$ 的元素为 $`[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}`$。二阶偏导连续时由 Schwarz 定理知 $`\mathbf{H}_f = \mathbf{H}_f^\top`$ 为实对称矩阵，必有全实特征值与正交特征基；其最大特征值与条件数将在 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 直接决定梯度下降的步长稳定性与收敛速率。

### 2.2 雅可比矩阵与链式法则的矩阵复合

对向量值映射 $`\mathbf{f}: \mathbb{R}^N \to \mathbb{R}^M`$，其在 $`\mathbf{x}`$ 处的最佳局部线性逼近是 $`M \times N`$ 雅可比矩阵：

$$
\mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \frac{\partial \mathbf{f}}{\partial \mathbf{x}} =
\begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_N} \\
\vdots & \ddots & \vdots \\
\frac{\partial f_M}{\partial x_1} & \cdots & \frac{\partial f_M}{\partial x_N}
\end{bmatrix} \in \mathbb{R}^{M \times N}
$$

满足 $`\mathbf{f}(\mathbf{x} + \Delta\mathbf{x}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\Delta\mathbf{x} + o(\|\Delta\mathbf{x}\|_2)`$。雅可比的第 $`i`$ 行是输出分量 $`f_i`$ 的梯度转置 $`\nabla f_i^\top`$，第 $`j`$ 列是全部输出对输入 $`x_j`$ 的偏导。

当 $`M = 1`$ 时退化为行向量 $`\nabla f(\mathbf{x})^\top`$；对梯度映射 $`\nabla f: \mathbb{R}^N \to \mathbb{R}^N`$ 再取雅可比即得海森矩阵 $`\mathbf{H}_f = \mathbf{J}_{\nabla f}`$。

对两段可微复合 $`\mathbf{h} = \mathbf{g} \circ \mathbf{f}`$（$`\mathbf{f}:\mathbb{R}^N \to \mathbb{R}^K`$，$`\mathbf{g}:\mathbb{R}^K \to \mathbb{R}^M`$），局部线性映射的复合即矩阵相乘，导出多变量链式法则：

$$
\mathbf{J}_{\mathbf{g}\circ\mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}\bigl(\mathbf{f}(\mathbf{x})\bigr)\,\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{M \times N}
$$

推广到 $`L`$ 层深度网络，整体雅可比就是连乘 $`\mathbf{J} = \mathbf{J}_L \mathbf{J}_{L-1} \cdots \mathbf{J}_1`$。工程上不显式拼装高维局部矩阵，而是抽象出两种无矩阵线性算子 [[4]](https://doi.org/10.1137/1.9780898717761) [[14]](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html)：

1. **雅可比-向量积（JVP，Forward Mode）**：给定切向量 $`\mathbf{v} \in \mathbb{R}^N`$，计算 $`\mathbf{J}\mathbf{v} \in \mathbb{R}^M`$；取 $`\mathbf{v} = \mathbf{e}_j`$ 即得雅可比第 $`j`$ 列。
2. **向量-雅可比积（VJP，Reverse Mode）**：给定余切向量 $`\mathbf{u} \in \mathbb{R}^M`$，计算 $`\mathbf{u}^\top \mathbf{J} \in \mathbb{R}^{1 \times N}`$（列向量形式为 $`\mathbf{J}^\top \mathbf{u}`$）；取 $`\mathbf{u} = \mathbf{e}_i`$ 即得雅可比第 $`i`$ 行。
   - 对线性层 $`\mathbf{y} = \mathbf{W}\mathbf{x}`$，VJP 直接归结为 $`\bar{\mathbf{x}} = \mathbf{W}^\top \bar{\mathbf{y}}`$ 与 $`\bar{\mathbf{W}} = \bar{\mathbf{y}}\mathbf{x}^\top`$，全程只做稠密矩阵乘。

### 2.3 计算图与前向模式对偶数（Dual Numbers）

程序在给定输入下执行的基本算子构成一张有向无环计算图（Wengert Trace / DAG）[[9]](https://doi.org/10.1145/355586.364791) [[4]](https://doi.org/10.1137/1.9780898717761)。与 [MATH-01](./01-discrete-logic-and-invariants.md) 中的依赖偏序一致，所有节点可按拓扑顺序排成 $`v_1, \dots, v_K`$（前 $`N`$ 个输入、后 $`M`$ 个输出），使父节点先于子节点求值。

前向模式自动微分可用对偶数（Dual Numbers）精确定义 [[5]](https://jmlr.org/papers/v18/17-468.html)：引入满足 $`\varepsilon^2 = 0`$（$`\varepsilon \neq 0`$）的符号 $`\varepsilon`$，将实数扩充为 $`a + \dot{a}\varepsilon`$（原值 $`a`$ 携带切向导数 $`\dot{a}`$）。按多项式运算并消去 $`\varepsilon^2`$ 项，四则与初等函数自动满足求导律：

$$
(a + \dot{a}\varepsilon)(b + \dot{b}\varepsilon) = ab + (\dot{a}b + a\dot{b})\varepsilon, \qquad \phi(a + \dot{a}\varepsilon) = \phi(a) + \phi'(a)\dot{a}\,\varepsilon
$$

因为所有二阶及以上高阶项在商环 $`\mathbb{R}[\varepsilon]/(\varepsilon^2)`$ 里严格归零，所以对偶数没有截断误差。输入端注入 $`x_i + v_i\varepsilon`$ 后按原程序流（包括 if 与 for）执行一遍，输出端的 $`\varepsilon`$ 系数就是精确的 $`\mathbf{J}\mathbf{v}`$，且无需保留历史激活，额外显存仅为 $`O(1)`$ 倍。

### 2.4 反向伴随量（Adjoint）与计算图拓扑逆序累加

反向模式（Reverse-Mode AD）分两阶段执行 [[1]](https://doi.org/10.1007/BF01931367) [[5]](https://jmlr.org/papers/v18/17-468.html)：

- **第一阶段（前向求值并录制 Tape）**：按拓扑正序计算每个节点值 $`v_k`$，并将反向局部导数所需的局部激活存入缓存（乘法 $`xy`$ 需存 $`x, y`$，$`\tanh(u)`$ 仅存输出 $`t`$ 以复用 $`1 - t^2`$ [[13]](https://docs.pytorch.org/docs/stable/notes/autograd.html)，加法无需缓存输入）。
- **第二阶段（逆序传播伴随量）**：对标量输出 $`y = v_K`$，定义伴随量 $`\bar{v}_j \triangleq \partial y / \partial v_j`$。初始化 $`\bar{v}_K = 1`$、其余为 0，再按拓扑逆序访问每个节点 $`v_k`$，将其梯度按局部偏导累加回全部父节点 $`j \in \mathrm{Pa}(k)`$：

$$
\bar{v}_j \mathrel{+}= \bar{v}_k \cdot \frac{\partial \phi_k}{\partial v_j}
$$

全微分法则要求：当节点 $`v_j`$ 被多条下游分支共享时，总伴随量等于各下游分支贡献之和 $`\sum_{k \in \mathrm{Ch}(j)} \bar{v}_k \frac{\partial v_k}{\partial v_j}`$。

![计算图前向缓存局部激活，反向按拓扑逆序累加伴随梯度](assets/07-calculus-autodiff-and-backprop/fig-04.svg)

图 fig-04 与下表完整追踪了共享节点函数 $`f(x, y) = \tanh(xy + e^x) + (xy)^2 - 0.5 y^3`$ 在 $`(0.7, -1.2)`$ 处的前向值与反向伴随量：

| 拓扑序 | 节点 | 前向值 | 反向伴随量 $`\bar{v}_k = \partial f / \partial v_k`$ |
|---|---|---|---|
| 1–2 | $`x=0.7,\; y=-1.2`$ | 0.7000, -1.2000 | $`\bar{x} = \bar{p}y + \bar{e}e^x = 2.275259,\; \bar{y} = \bar{p}x - 1.5y^2 = -3.112982`$ |
| 3 | $`p = xy`$（共享） | -0.840000 | $`\bar{p} = \bar{u} + 2p = 0.318597 - 1.680000 = -1.361403`$ |
| 4 | $`e = \exp(x)`$ | 2.013753 | $`\bar{e} = \bar{u} = 0.318597`$ |
| 5–6 | $`u = p + e,\; t = \tanh(u)`$ | 1.173753, 0.825471 | $`\bar{t} = 1,\; \bar{u} = \bar{t}(1 - t^2) = 0.318597`$ |
| 7–9 | $`p^2,\; -0.5y^3,\; f`$ | 0.7056, 0.8640, 2.3951 | 种子 $`\bar{f} = 1.000000`$ |

共享节点 $`p`$ 同时流向 $`u = p + e`$ 与 $`p^2`$，反向必须先按拓扑逆序收齐两条支路并用 `+=` 累加得到 $`\bar{p} = -1.361403`$，再向上传回 $`x, y`$；漏做拓扑排序或误用直接赋值覆盖都会造成静默错梯度。

---

## 第 3 章 · 核心定理推导：误差拐点、Baur-Strassen 复杂度界与梯度检查点

本章给出支撑自动微分选型与显存调度的四条核心定量定理及严格推导。

### 3.1 定理 1：有限差分的截断-舍入 U 形权衡与最优步长

**定理 1（有限差分最优步长与精度地板）**
设 $`g: \mathbb{R} \to \mathbb{R}`$ 三阶连续可微，在单位舍入误差为 $`u = \epsilon_{\text{mach}}/2`$（双精度 $`u = 2^{-53} \approx 1.11 \times 10^{-16}`$）的 IEEE 754 算术下求值，满足 $`|\tilde{g}(x) - g(x)| \le u |g(x)|`$ [[10]](https://doi.org/10.1007/978-0-387-40065-5) [[11]](https://doi.org/10.1137/1.9780898718027)。则：

1. **前向差分** $`(\tilde{g}(x+h)-\tilde{g}(x))/h`$：最优步长为 $`h^*_{\text{fwd}} = 2\sqrt{u|g(x)|/|g''(x)|} \sim \epsilon_{\text{mach}}^{1/2}`$。
   - 最小误差上界 $`E^*_{\text{fwd}} = 2\sqrt{u|g(x)||g''(x)|} \sim O(\epsilon_{\text{mach}}^{1/2})`$。
2. **中心差分** $`(\tilde{g}(x+h)-\tilde{g}(x-h))/(2h)`$：最优步长为 $`h^*_{\text{ctr}} = \bigl(3u|g(x)|/|g'''(x)|\bigr)^{1/3} \sim \epsilon_{\text{mach}}^{1/3}`$。
   - 最小误差上界 $`E^*_{\text{ctr}} = \frac{1}{2}\bigl(9u^2|g(x)|^2|g'''(x)|\bigr)^{1/3} \sim O(\epsilon_{\text{mach}}^{2/3})`$。

**证明**

前向差分展开 $`g(x+h) = g(x) + h g'(x) + \frac{h^2}{2}g''(x) + O(h^3)`$，移项除以 $`h`$ 得截断误差主项 $`\frac{h}{2}|g''(x)|`$；分子两次浮点求值最多引入 $`2u|g(x)|`$ 舍入误差，除以 $`h`$ 得舍入上界 $`\frac{2u|g(x)|}{h}`$：

$$
E^+(h) = \frac{|g''(x)|}{2}\,h + \frac{2 u |g(x)|}{h}
$$

令 $`\frac{dE^+}{dh} = \frac{|g''(x)|}{2} - \frac{2u|g(x)|}{h^2} = 0`$（二阶导严格为正），解得 $`h^*_{\text{fwd}} = 2\sqrt{u|g(x)|/|g''(x)|}`$ 及 $`E^*_{\text{fwd}}`$。

中心差分将 $`g(x+h)`$ 与 $`g(x-h)`$ 展开至三阶相减，偶次项精确抵消，除以 $`2h`$ 得截断主项 $`\frac{h^2}{6}|g'''(x)|`$ 与舍入上界 $`\frac{u|g(x)|}{h}`$：

$$
E^0(h) = \frac{|g'''(x)|}{6}\,h^2 + \frac{u|g(x)|}{h}
$$

令 $`\frac{dE^0}{dh} = \frac{|g'''(x)|}{3}h - \frac{u|g(x)|}{h^2} = 0`$（二阶导恒正），解得 $`h^*_{\text{ctr}} = \bigl(3u|g(x)|/|g'''(x)|\bigr)^{1/3}`$，回代得 $`E^*_{\text{ctr}} \propto u^{2/3}`$。证毕。

![步长缩小时有限差分呈 U 形拐点，无法触及机器精度](assets/07-calculus-autodiff-and-backprop/fig-02.svg)

图 fig-02 展示了 $`g(x) = e^x \tanh(x)`$ 在 $`x = 1.1`$ 处的实测 U 形曲线：左侧截断斜率精确为 -1（前向）与 -2（中心），越过理论谷底（$`h^*_{\text{fwd}} \approx 1.94 \times 10^{-8}`$、$`h^*_{\text{ctr}} \approx 6.89 \times 10^{-6}`$）后双双沿 +1 斜率回升；自动微分无步长 $`h`$，稳定贴在 $`4.44 \times 10^{-16}`$。

在训练常用的 BF16（尾数仅 7 位，$`u \approx 3.9 \times 10^{-3}`$）下，$`\sqrt{u} \approx 0.06`$，有限差分甚至保不住两位有效数字（详见 [MATH-14](./14-floating-point-precision-and-numerical-stability.md)）。

### 3.2 定理 2：矩阵结合律与 Baur-Strassen 反向复杂度界

考察三段复合标量损失 $`L(\boldsymbol{\theta}) = f_3(f_2(f_1(\boldsymbol{\theta})))`$，其中 $`\boldsymbol{\theta} \in \mathbb{R}^N`$、隐藏维数 $`d`$、输出 $`M = 1`$。局部雅可比维数依次为 $`\mathbf{J}_3 (1\times d)`$、$`\mathbf{J}_2 (d\times d)`$、$`\mathbf{J}_1 (d\times N)`$。矩阵乘法满足结合律，但不同加括号方向的算力悬殊：
- **右结合（前向 JVP）**：沿基向量 $`\mathbf{e}_i`$ 右乘 $`\mathbf{J}_3(\mathbf{J}_2(\mathbf{J}_1 \mathbf{e}_i))`$ 每次耗 $`O(d^2)`$，求满 $`N`$ 个偏导总计 $`O(Nd^2)`$；
- **左结合（反向 VJP）**：从 $`u^\top = 1`$ 起按 $`((u^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1`$ 左乘，每步中间结果始终保持 $`1 \times d`$ 行向量，总代价仅 $`O(d^2 + dN)`$，从未构造任何 $`d \times N`$ 大矩阵。

![反向模式左乘雅可比保持行向量，单次遍历拿下全部梯度](assets/07-calculus-autodiff-and-backprop/fig-03.svg)

图 fig-03 呈现了这种行向量收缩。对于任意含共享分支的计算图，Baur 与 Strassen（1983）锁定了严格的常数倍率上界 [[2]](https://doi.org/10.1016/0304-3975%2883%2990110-X)，Griewank 与 Walther（2008）将其系统化为廉价梯度原理 [[4]](https://doi.org/10.1137/1.9780898717761)。

**定理 2（Baur-Strassen 反向复杂度定理）**
设标量函数 $`f: \mathbb{R}^N \to \mathbb{R}`$ 由基本算术（$`+, -, \times, /`$）与可微初等一元算子构成的 DAG 给出，前向操作数为 $`W(f)`$。则反向伴随算法在一次前向加一次反向内同时算出 $`f(\mathbf{x})`$ 与全量梯度 $`\nabla f(\mathbf{x})`$，总算术操作数满足：

$$
W\bigl(f, \nabla f\bigr) \le 5\,W(f)
$$

其中常数 5 与输入维数 $`N`$ 完全无关（将基本操作统一计权时，实用算术比常紧缩在 $`\omega_R \in [3, 4]`$ [[4]](https://doi.org/10.1137/1.9780898717761)）。

**证明**

记前向轨迹含 $`P = W(f)`$ 个非输入节点。反向按拓扑逆序对每个节点精确访问一次，统计四类算子的反向开销：
1. **加减** $`v_k = v_i \pm v_j`$：执行 $`\bar{v}_i \mathrel{+}= \bar{v}_k`$、$`\bar{v}_j \mathrel{+}= \pm \bar{v}_k`$，计 2 次操作；
2. **乘法** $`v_k = v_i v_j`$：算 $`\bar{v}_k v_j, \bar{v}_k v_i`$ 并累加，计 2 乘 + 2 加 = 4 次操作；
3. **除法** $`v_k = v_i / v_j`$：先算 $`r = \bar{v}_k / v_j`$，再 $`\bar{v}_i \mathrel{+}= r`$、$`\bar{v}_j \mathrel{-}= r v_k`$（复用前向缓存的商 $`v_k`$），计 4 次操作；
4. **初等一元函数** $`v_k = \phi(v_i)`$：复用前向缓存算出 $`\phi'(v_i)`$（如 $`\exp'`$ 复用 $`v_k`$ 零额外调用，$`\tanh'`$ 为 $`1-v_k^2`$），乘 $`\bar{v}_k`$ 后累加，至多 4 次操作。

因此每 1 次前向操作在反向阶段至多触发 4 次操作，总计 $`W(f, \nabla f) \le P + 4P = 5 W(f)`$。对一般映射 $`\mathbf{f}:\mathbb{R}^N \to \mathbb{R}^M`$，反向跑 $`M`$ 遍耗 $`\le 5M \cdot W(\mathbf{f})`$，前向跑 $`N`$ 遍耗 $`O(N \cdot W(\mathbf{f}))`$。证毕。

结论非常干脆：$`N \gg M`$（如神经网络训练）选反向 VJP；$`M \gg N`$（如少量参数驱动百万网格物理仿真）选前向 JVP。

### 3.3 定理 3：Pearlmutter 前向套反向海森向量积（HVP）

二阶优化（牛顿-共轭梯度、TRPO）与曲率诊断无需显式构造 $`O(N^2)`$ 空间的海森矩阵 $`\mathbf{H}`$，只需计算海森向量积 $`\mathbf{H}\mathbf{v}`$。Pearlmutter（1994）提出在梯度计算图上嵌套前向模式 [[8]](https://doi.org/10.1162/neco.1994.6.1.147)。

**定理 3（Pearlmutter 精确海森向量积）**
设 $`f:\mathbb{R}^N \to \mathbb{R}`$ 二阶连续可微，记梯度映射 $`\mathbf{g}(\mathbf{x}) = \nabla f(\mathbf{x})`$。对任意向量 $`\mathbf{v} \in \mathbb{R}^N`$，有：

$$
\mathbf{H}_f(\mathbf{x})\,\mathbf{v} = \left.\frac{d}{dt}\,\nabla f(\mathbf{x} + t\mathbf{v})\right|_{t=0} = \mathbf{J}_{\mathbf{g}}(\mathbf{x})\,\mathbf{v}
$$

将反向 AD 产生的梯度程序视为普通函数，输入对偶数 $`\mathbf{x} + \mathbf{v}\varepsilon`$ 执行一次前向 JVP，即可在 $`O(W(f))`$ 时间与显存内精确算出 $`\mathbf{H}\mathbf{v}`$。

**证明**

取第 $`i`$ 个分量即见恒等式：

$$
\bigl[\mathbf{H}_f(\mathbf{x})\mathbf{v}\bigr]_i = \sum_{j=1}^{N} \frac{\partial^2 f}{\partial x_i \partial x_j}\,v_j = \sum_{j=1}^{N} \frac{\partial g_i}{\partial x_j}\,v_j = \bigl[\mathbf{J}_{\mathbf{g}}(\mathbf{x})\mathbf{v}\bigr]_i
$$

由定理 2 知梯度图规模 $`\le 5 W(f)`$，外层套一次前向对偶数仅把每个标量算子扩为常数倍对偶数运算且不再新建第二张 Tape，故总复杂度仍严格线性于 $`W(f)`$ 且零截断误差。证毕。

### 3.4 定理 4：Gradient Checkpointing 的 $`O(\sqrt{L})`$ 显存与重算权衡

反向模式的时间红利用空间换来：对深度 $`L`$ 的顺序网络，保留全部局部激活占 $`O(L)`$ 显存。若走另一个极端——只留输入 $`\mathbf{x}_0`$、每层反向都从头重算——显存降至 $`O(1)`$，但额外前向层数高达 $`\sum_{i=1}^{L-1} i = \frac{L(L-1)}{2} = O(L^2)`$。Chen 等人（2016）用均匀分段检查点锁定了黄金平衡点 [[6]](https://arxiv.org/abs/1604.06174)。

**定理 4（均匀分段检查点 $`O(\sqrt{L})`$ 最优权衡）**
将 $`L`$ 层顺序网络均分为 $`m = \lceil L / k \rceil`$ 段，每段长 $`k`$。前向只留段首检查点 $`\mathbf{x}_0, \mathbf{x}_k, \dots, \mathbf{x}_{(m-1)k}`$；反向进入某段时从段首重算该段 $`k-1`$ 个内部激活，反向完毕即释放。则：

1. 峰值激活显存 $`M(k) = \frac{L}{k} + (k - 1)`$ 在 $`k^* = \sqrt{L}`$ 处取极小值 $`2\sqrt{L} - 1 = O(\sqrt{L})`$；
2. 全网额外前向层数不超过 $`L`$（复用末段已存激活时为 $`L - \sqrt{L}`$），即至多增加 1 倍前向代价；按标准反向约 2 倍前向耗时计，总步耗时仅从 $`3F`$ 增至 $`4F`$（约 +30%–33%）。

**证明**

显存峰值等于同时驻留的 $`m = L/k`$ 个全局检查点加活跃段临时恢复的 $`k-1`$ 个内部激活，由均值不等式 $`\frac{L}{k} + k \ge 2\sqrt{L}`$ 在 $`k^* = \sqrt{L}`$ 取等得最小峰值 $`2\sqrt{L} - 1`$。因各分段互不重叠，每段在反向时至多从段首重跑一次前向（末段前向刚结束无需重跑），总重算层数为 $`L - \sqrt{L} < L`$。证毕。

![梯度检查点将激活显存压至根号级，仅增约一次前向算力](assets/07-calculus-autodiff-and-backprop/fig-05.svg)

若显存预算更苛刻，可递归嵌套检查点：Griewank 与 Walther（2000）的 Revolve 二项调度证明，给定 $`c`$ 个槽位与至多 $`t`$ 次重算轮次可覆盖最多 $`\binom{c+t}{t}`$ 步，将显存进一步压至 $`O(\log L)`$ 时额外前向仅升至 $`O(\log L)`$ 倍（如图 fig-05 蓝色虚线）[[7]](https://doi.org/10.1145/347837.347846)。

---

## 第 4 章 · Python 数值实证与边界条件拆解

本节以零第三方依赖的纯 Python 标准库代码，对上述六个机制给出逐位可复现的实证结果。

### 4.1 五十行纯 Python 反向自动微分引擎与共享 DAG 校验

下面这个极简 `Val` 类完整实现了动态计算图录制、基本算子局部反向闭包与 DFS 拓扑逆序传播：

```python
import math

class Val:
    def __init__(self, data, children=(), op=""):
        self.data, self.grad = float(data), 0.0
        self._backward = lambda: None
        self._prev, self._op = set(children), op

    def __add__(self, other):
        o = other if isinstance(other, Val) else Val(other)
        out = Val(self.data + o.data, (self, o), "+")
        def _bw():
            self.grad += out.grad; o.grad += out.grad
        out._backward = _bw; return out

    def __mul__(self, other):
        o = other if isinstance(other, Val) else Val(other)
        out = Val(self.data * o.data, (self, o), "*")
        def _bw():
            self.grad += o.data * out.grad; o.grad += self.data * out.grad
        out._backward = _bw; return out

    def __pow__(self, p):
        out = Val(self.data ** p, (self,), f"**{p}")
        def _bw(): self.grad += p * (self.data ** (p - 1.0)) * out.grad
        out._backward = _bw; return out

    def exp(self):
        e = math.exp(self.data); out = Val(e, (self,), "exp")
        def _bw(): self.grad += e * out.grad
        out._backward = _bw; return out

    def tanh(self):
        t = math.tanh(self.data); out = Val(t, (self,), "tanh")
        def _bw(): self.grad += (1.0 - t * t) * out.grad
        out._backward = _bw; return out

    def backward(self):
        topo, vis = [], set()
        def dfs(v):
            if v not in vis:
                vis.add(v)
                for c in v._prev: dfs(c)
                topo.append(v)
        dfs(self); self.grad = 1.0
        for n in reversed(topo): n._backward()
```

三个核心细节直接决定正确性：所有闭包必须用 `+=` 累加共享分支；必须先按后序 DFS 排定拓扑序再逆序消费；闭包词法捕获的 `e`、`t`、`self.data`、`o.data` 正是真实框架激活显存占用的微观原型。

在共享节点函数 $`f(x, y) = \tanh(xy + e^x) + (xy)^2 - 0.5 y^3`$ 于 $`(0.7, -1.2)`$ 处验算：

| 计算方式 | $`f(0.7, -1.2)`$ | $`\partial f / \partial x`$ | $`\partial f / \partial y`$ | 最大绝对误差 |
|---|---|---|---|---|
| 精确解析闭式解 | 2.395071480600 | 2.275259036841 | -3.112982215699 | 基准（0） |
| 反向 `Val`（1 次反向） | 2.395071480600 | 2.275259036841 | -3.112982215699 | $`4.441 \times 10^{-16}`$ |
| 前向 `Dual`（2 次前向） | 2.395071480600 | 2.275259036841 | -3.112982215699 | $`4.441 \times 10^{-16}`$ |

误差仅为双精度 2 ULP（$`< 10^{-15}`$），且反向模式单次遍历即输出全部分量。

### 4.2 对偶数前向模式与 $`\mathbb{R}^2 \to \mathbb{R}^3`$ 雅可比校验

对偶数实现无需建图与拓扑排序：只需在 `Dual(val, dot)` 上重载加法 $`(a+b, a'+b')`$、乘法 $`(ab, a'b+ab')`$、幂函数与 exp/tanh 即可沿原程序流同步前传切向量。在向量映射 $`\mathbf{F}(x, y) = [xy,\; e^x + y^2,\; \tanh(x - y)]^\top`$ 于 $`(0.7, -1.2)`$ 处检验 $`3 \times 2`$ 雅可比矩阵：`Dual` 喂入 $`(1,0)`$ 与 $`(0,1)`$ 仅需 2 次前向按列算齐，`Val` 对 3 个输出分量分别 `backward()` 需 3 次反向按行算齐，两者与解析矩阵的 6 个元素比特级全等（最大误差 0.0）。

沿 $`\mathbf{v} = (0.6, 0.8)^\top`$ 做单次 JVP 得 $`[-0.160000,\; -0.711748,\; -0.017122]^\top`$，沿 $`\mathbf{u} = (1.0, -0.5, 2.0)^\top`$ 做单次 VJP 得 $`[-2.035657,\; 1.728780]^\top`$，误差均低于 $`10^{-15}`$。

### 4.3 有限差分 U 形误差曲线与最优步长实测

对 $`g(x) = e^x \tanh(x)`$ 在 $`x = 1.1`$ 处，精确导数 $`g'(1.1) = 3.4839323531`$、$`g''(1.1) = 2.8353951301`$、$`g'''(1.1) = 2.4499361718`$。定理 1 给出双精度理论最优步长 $`h^*_{\text{fwd}} = 1.941 \times 10^{-8}`$ 与 $`h^*_{\text{ctr}} = 6.889 \times 10^{-6}`$。扫描 $`h = 10^{-k}`$ 实测误差如下（对应图 fig-02）：

| 步长 $`h`$ | 前向差分误差 | 中心差分误差 | 主导机制 |
|---|---|---|---|
| $`10^{-1}`$ | $`1.461\times 10^{-1}`$ | $`4.084\times 10^{-3}`$ | 截断误差主导（前向 $`O(h)`$，中心 $`O(h^2)`$） |
| $`10^{-2}`$ | $`1.422\times 10^{-2}`$ | $`4.083\times 10^{-5}`$ | 前向降 1 阶，中心降 2 阶 |
| $`10^{-4}`$ | $`1.418\times 10^{-4}`$ | $`4.081\times 10^{-9}`$ | 仍处截断斜坡 |
| $`10^{-5}`$ | $`1.418\times 10^{-5}`$ | $`6.869\times 10^{-11}`$ | 中心差分谷底（近 $`h^*_{\text{ctr}}`$） |
| $`10^{-6}`$ | $`1.418\times 10^{-6}`$ | $`8.674\times 10^{-11}`$ | 中心差分开始受舍入牵引 |
| $`10^{-8}`$ | $`3.389\times 10^{-8}`$ | $`1.052\times 10^{-8}`$ | 前向差分谷底（近 $`h^*_{\text{fwd}}`$） |
| $`10^{-10}`$ | $`7.888\times 10^{-7}`$ | $`1.432\times 10^{-6}`$ | 灾难性抵消接管，误差反弹 |
| $`10^{-12}`$ | $`3.916\times 10^{-4}`$ | $`1.695\times 10^{-4}`$ | 有效尾数损失逾十位 |
| $`10^{-14}`$ | $`2.437\times 10^{-2}`$ | $`2.168\times 10^{-3}`$ | 仅剩约两位有效数字 |
| 自动微分 | $`4.441\times 10^{-16}`$ | $`4.441\times 10^{-16}`$ | 无步长 $`h`$，直达机器精度 |

工程中编写梯度单测（如 PyTorch `gradcheck`）必须使用双精度 float64 配中心差分，步长取 $`10^{-6}`$ 附近、容差设在 $`10^{-6}`$ 至 $`10^{-5}`$，切忌把步长设成 $`10^{-12}`$。

### 4.4 符号微分表达式膨胀 vs 计算图自动微分

在迭代 Logistic 映射 $`l_{k+1} = 4 l_k (1 - l_k)`$ 上统计随步数 $`k`$ 增长的算术操作数：

| 步数 $`k`$ | 展开原式算子数 | 朴素乘积律符号导数 | 因式分解无 CSE 导数 | 反向 AD 计算图总算子（前向+反向） |
|---|---|---|---|---|
| 1 | 3 | 6 | 4 | 6 |
| 3 | 21 | 72 | 24 | 18 |
| 5 | 93 | 480 | 98 | 30 |
| 7 | 381 | 2,688 | 388 | 42 |
| 10 | 3,069 | 30,720 | 3,079 | 60 |

仅 10 步迭代，朴素符号导数算子数即达计算图自动微分的 512 倍（30,720 vs 60），而自动微分严格维持在 $`6k`$（前向 $`3k`$ 的 2 倍，远低于 Baur-Strassen 上界 5 倍）。一旦对符号微分加上完备公共子式消除并在图上求值，它就退化成了自动微分 [[5]](https://jmlr.org/papers/v18/17-468.html)。

### 4.5 Pearlmutter 精确海森向量积验证

在三元函数 $`h(x, y, z) = e^{xy} + \tanh(y + z) + 0.5(xz)^2`$ 上取点 $`(0.5, -0.4, 0.9)`$ 与方向 $`\mathbf{v} = (1.0, -2.0, 0.5)^\top`$。先用 `Val` 校验梯度为 $`[0.07750770,\; 1.19581311,\; 1.01144773]^\top`$。

再对梯度算子直接用 `Dual` 执行一次前向套反向，产出 $`\mathbf{H}\mathbf{v} = [0.081027715568,\; 1.335912197999,\; 2.115292972075]^\top`$，与显式构造 $`3 \times 3`$ 解析海森矩阵再右乘 $`\mathbf{v}`$ 对比，最大绝对误差仅 $`5.551 \times 10^{-17}`$。

### 4.6 百层与千层网络的梯度检查点显存-算力实证

在 $`L = 100`$ 层顺序网络上对比四种激活缓存策略（单层激活计 1 单位，步耗时按反向 $`B \approx 2F`$ 估算）：

| 策略（$`L = 100`$ 层） | 峰值激活显存 | 显存压缩比 | 额外前向层数 | 总前向倍率 | 估算总步耗时倍率 |
|---|---|---|---|---|---|
| 常规全缓存 | 100 | 1.00× | 0 | 1.00× | 1.000× |
| 均匀 $`\sqrt{L}`$ 检查点（$`k=10`$，复用末段） | 19 | 5.26× | 90 | 1.90× | 1.300× |
| 均匀 $`\sqrt{L}`$ 检查点（$`k=10`$，统一重算） | 19 | 5.26× | 100 | 2.00× | 1.333× |
| Revolve 最优二项调度（$`c = 10`$ 槽） | 10 | 10.00× | 149 | 2.49× | 1.497× |
| Revolve 对数槽位（$`c = 7 \approx \lceil\log_2 100\rceil`$） | 7 | 14.29× | 200 | 3.00× | 1.667× |
| 零缓存全重算（仅留 $`\mathbf{x}_0`$） | 2 | 50.00× | 4,950 | 50.50× | 17.500× |

深度扩至 $`L = 1,000`$ 层时（见图 fig-05）：常规全缓存占 1,000 单位，均匀 $`\sqrt{L}`$ 检查点压至 63 单位（省 15.87× 显存）且额外前向仍不超过 1×；而零缓存全重算的额外前向高达 499,500 层，彻底失去可用性。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】从 Linnainmaa 到 Nature 1986：反向传播的数学源流

反向传播常被视作 1986 年的新发明，实则是反向模式自动微分在多层网络上的特例 [[5]](https://jmlr.org/papers/v18/17-468.html)。最早系统提出计算图反向伴随累积的是 Seppo Linnainmaa（1970 年硕士论文，1976 年发表于 *BIT*）[[1]](https://doi.org/10.1007/BF01931367)；Baur 与 Strassen（1983）证明了标量有理函数全偏导的五倍算术上界 [[2]](https://doi.org/10.1016/0304-3975%2883%2990110-X)。

1986 年，Rumelhart、Hinton 与 Williams 在 *Nature* 发表《Learning representations by back-propagating errors》[[3]](https://doi.org/10.1038/323533a0)，面向多层感知机给出误差反向传播规则，并展示网络能借此自发学出对称性、家族关系等隐藏表征。数值分析、代数复杂度与神经计算三个社区相隔十六年的探索，最终在自动微分框架下合流。

### 5.2 【公开案例】PyTorch 动态 Tape 与 JAX 一等 JVP/VJP 设计分化

自动微分落地主流框架时演化出两种代表性抽象：

- **PyTorch Autograd（Define-by-Run 动态 Tape）** [[12]](https://arxiv.org/abs/1912.01703) [[13]](https://docs.pytorch.org/docs/stable/notes/autograd.html)：Paszke 等人在 NeurIPS 2019 论文中强调命令式动态构图——原生 Python 控制流每执行一次张量算子，C++ 引擎同步挂出 `grad_fn` 并记录父引用与 `saved_tensors`（如 $`x \mapsto x^2`$ 自动保存 $`x`$ [[13]](https://docs.pytorch.org/docs/stable/notes/autograd.html)）。
  - `.backward()` 按依赖计数逆拓扑调度，将上游 `grad_output`（余切向量 $`\mathbf{u}`$）喂给各算子 VJP，与第 4.1 节的 `Val` 同构。
- **JAX（可组合的一等 JVP/VJP 变换）** [[14]](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) [[15]](https://github.com/jax-ml/jax)：直接将纯函数的 `jax.jvp` 与 `jax.vjp` 暴露为一等变换。
  - `jax.grad` 即 `vjp` 喂入种子 1.0，`jacfwd`/`jacrev` 即在 `jvp`/`vjp` 上套 `vmap`，Pearlmutter 海森向量积只需两行嵌套 `jvp(grad(f), (x,), (v,))`，与高阶导数及 XLA 编译天然贯通。

### 5.3 【公开案例】Chen 等人（2016）Gradient Checkpointing：千层 ResNet 显存从 48 GB 压至 7 GB

Tianqi Chen、Bing Xu、Chiyuan Zhang 与 Carlos Guestrin 在《Training Deep Nets with Sublinear Memory Cost》中将计算图生命周期分析、内存共享与 $`O(\sqrt{L})`$ 分段重算结合 [[6]](https://arxiv.org/abs/1604.06174)。论文在 ImageNet 上报告：对于 1,000 层深度残差网络，训练显存占用从 48 GB 降至 7 GB（压缩近 6.9 倍），端到端运行时间仅增加 30% [[6]](https://arxiv.org/abs/1604.06174)，与第 4.6 节按 $`(1.9F+2F)/(3F) = 1.300\times`$ 算出的理论预期高度一致。

今天，PyTorch `torch.utils.checkpoint`、JAX `jax.checkpoint` 及大语言模型长上下文预训练普遍采用「选择性激活重算」，仅重算计算快、显存大的归一化与注意力权重，保留昂贵的线性投影，以更小算力代价换取显存释放。

### 5.4 【示意】自定义算子上线前的梯度验算、显存预算与二阶曲率诊断

以下为按机制构造的示意算例。假设团队在 64 层定制序列模型中用底层融合核重写了一个门控残差块，上线前可按自动微分原理完成三步排雷：

1. **双精度中心差分梯度抽检**：在小尺寸随机输入上切至 float64，取步长 $`h = 10^{-6}`$ 用中心差分构造雅可比矩阵，与自定义手写 VJP 逐元素比对（容差 $`10^{-6}`$），即时暴露转置写反、漏乘系数或共享分支覆盖等缺陷。
2. **分段检查点显存规划**：若单层激活占 0.6 GB，64 层全缓存需 38.4 GB 激活显存；按定理 4 每 $`\sqrt{64} = 8`$ 层放一处检查点，峰值激活降至 $`(8 + 7) \times 0.6 = 9.0`$ GB（压缩 4.27 倍），空出近 30 GB 显存扩大微批或上下文长度，步耗时仅增约三成。
3. **无矩阵 Pearlmutter 曲率探针**：训练初期若损失震荡，不必构造 $`N \times N`$ 海森矩阵，用前向套反向 HVP 跑 15 轮幂迭代（参见 [MATH-03](./03-linear-algebra-operators-and-svd.md)）估出最大特征值 $`\lambda_{\max}`$，核查当前学习率是否越过稳定性红线 $`2 / \lambda_{\max}`$（见 [MATH-08](./08-convex-optimization-duality-and-curvature.md)）。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

![按输入输出维度与阶数选型，避开有限差分与显式海森](assets/07-calculus-autodiff-and-backprop/fig-06.svg)

图 fig-06 总结了工程选型路径：一阶按维度比 $`N/M`$ 分流 JVP 与 VJP，显存告急时挂接分段重算，二阶一律走无矩阵 HVP，把有限差分与显式海森挡在训练主循环外。

### 6.1 直觉 Q&A

**Q1：反向传播（Backpropagation）和反向模式自动微分（Reverse-Mode AD）是一回事吗？**

反向传播是反向模式自动微分在「标量损失的多层神经网络」上的特例 [[5]](https://jmlr.org/papers/v18/17-468.html)。反向模式 AD 更通用：支持任意有向无环计算图、动态控制流、向量输出的通用 VJP 算子，以及与前向模式嵌套求高阶导数（如 Pearlmutter HVP）。只要站到计算图 VJP 逆拓扑累加的视角，残差连接、权重共享与多头分支的梯度规则都自动成立。

**Q2：为什么 PyTorch 每步训练都要显式调用 `optimizer.zero_grad()`，框架为何不默认覆盖旧梯度？**

这是共享节点累加律的直接延伸。同一权重可能被多处复用（如时间步展开、词嵌入与输出层共享，或用微批累加模拟大 batch）。反向传播天然要求对所有流入梯度执行 `+=` 累加；框架无法猜测下一次 `backward()` 是「同一批的下一微批累加」还是「新一轮参数更新清零」，故将清零权交给显式的 `zero_grad()`。遗漏清零会让历史梯度跨步叠加，引发失控更新。

**Q3：ReLU 在 $`x = 0`$、$`|x|`$ 在原点处不可导，自动微分到底算出了什么？**

分段光滑函数在折点处的经典导数不存在，自动微分引擎在此按约定返回次梯度（Subgradient）集合中的某个元素（如约定 $`\mathrm{ReLU}'(0) = 0`$、$`|x|'`$ 在 0 点取 0）。在连续浮点空间里精确落入折点的概率测度为零；但若遇到 $`\sqrt{x}`$ 在 $`x = 0`$ 或 $`\|\mathbf{v}\|`$ 在零向量处（导数发散至无穷大），前向虽正常返回 0，反向会瞬间炸出 NaN/Inf，工程上必须用 $`\sqrt{x + \epsilon}`$ 保护奇点。

**Q4：为什么计算图里的原地修改（in-place，如 `x += 1`）经常触发反向传播报错？**

因为反向局部导数依赖前向保存在 Tape 里的张量引用 [[13]](https://docs.pytorch.org/docs/stable/notes/autograd.html)。例如 $`y = x^2`$ 保存了 $`x`$，若后续原地覆盖 $`x`$ 内存，反向算 $`2x\bar{y}`$ 时读到的就已不再是前向原值。PyTorch 通过张量版本号（`_version`）拦截这类破坏，发现已存张量被修改即抛出异常；只有仅靠输出即可定导数的算子（如某些场景下的 ReLU）才能安全复用内存。

**Q5：既然自动微分精度高又快，有限差分是不是彻底没用了？**

仍保有两类不可替代用途。第一是梯度单元测试：当你用 C++/CUDA/Triton 手写了融合算子的自定义前向与反向核时，唯一独立于手写反向代码的第三方裁判就是双精度中心差分（$`h \approx 10^{-6}`$）。第二是黑盒无梯度场景：目标函数若包着不可微物理仿真器、外部二进制或离散环境采样，没有可追踪计算图，只能退回有限差分或零阶随机扰动估计（参见 [MATH-19](./19-function-approximation-policy-gradient-and-ac.md) 的策略梯度对数导数技巧）。

### 6.2 工程师自动微分与计算图自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 维度与模式选型 | $`\mathbb{R}^N \to \mathbb{R}^M`$ 是 $`N \gg M`$ 还是 $`M \gg N`$ | 窄进宽出硬跑 VJP 导致耗时上升 |
| 2 | 梯度累加与清零 | 共享节点是否 `+=` 累加；新迭代步是否 `zero_grad()` | 共享权重梯度漏算或跨步累积失控 |
| 3 | 原地修改与版本 | 被 Tape 保存用于反向的张量是否遭 in-place 覆盖 | 报 version counter 错或梯度失真 |
| 4 | 奇点与边界导数 | sqrt / log / norm 零点附近是否加 $`\epsilon`$ 平滑保护 | 前向正常、反向瞬间出现 NaN/Inf |
| 5 | 计算图断开清理 | 日志统计或历史列表是否误留带梯度张量未 `.detach()` | 显存随训练步数线性泄漏直至 OOM |
| 6 | 梯度抽检口径 | 自定义反向核是否用 float64 + 中心差分 + $`h \approx 10^{-6}`$ | 在 float32 或 $`h=10^{-12}`$ 误报失败 |
| 7 | 显存与检查点 | 激活显存是否远超权重；是否启用 $`\sqrt{L}`$ 或选择性重算 | 显存打满被迫把 batch 压到 1 |
| 8 | 高阶导数实现 | 求曲率/二阶项是否用无矩阵 HVP 替代显式 $`N \times N`$ 海森 | 万维参数直接 OOM 或耗时失控 |

---

## 延伸阅读

- **把梯度与海森曲率送入优化器**：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) 利用本篇二阶泰勒展开与海森谱，证明步长上界 $`2/L`$ 及病态山谷震荡机制。
- **无矩阵算子与共轭梯度**：[MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md) 展示了如何将本篇 Pearlmutter HVP 直接送入共轭梯度求解高维牛顿步。
- **深网雅可比连乘退化**：[MATH-12｜现代AI架构与生成｜高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md) 沿着 $`\mathbf{J}_L \cdots \mathbf{J}_1`$ 分析梯度消失与残差连接的谱保护作用。
- **低精度浮点舍入误差**：[MATH-14｜现代AI架构与生成｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md) 延续本篇 IEEE 754 单位舍入分析，拆解 BF16/FP8 与在线 Softmax 数值保护。

---

## 参考文献

[1] Seppo Linnainmaa. Taylor expansion of the accumulated rounding error (1976) [https://doi.org/10.1007/BF01931367](https://doi.org/10.1007/BF01931367)

[2] Walter Baur and Volker Strassen. The complexity of partial derivatives (1983) [https://doi.org/10.1016/0304-3975%2883%2990110-X](https://doi.org/10.1016/0304-3975%2883%2990110-X)

[3] David E. Rumelhart, Geoffrey E. Hinton, and Ronald J. Williams. Learning representations by back-propagating errors (1986) [https://doi.org/10.1038/323533a0](https://doi.org/10.1038/323533a0)

[4] Andreas Griewank and Andrea Walther. Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation (2008) [https://doi.org/10.1137/1.9780898717761](https://doi.org/10.1137/1.9780898717761)

[5] Atilim Gunes Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul, and Jeffrey Mark Siskind. Automatic Differentiation in Machine Learning: a Survey (2018) [https://jmlr.org/papers/v18/17-468.html](https://jmlr.org/papers/v18/17-468.html)

[6] Tianqi Chen, Bing Xu, Chiyuan Zhang, and Carlos Guestrin. Training Deep Nets with Sublinear Memory Cost (2016) [https://arxiv.org/abs/1604.06174](https://arxiv.org/abs/1604.06174)

[7] Andreas Griewank and Andrea Walther. Algorithm 799: Revolve: An Implementation of Checkpointing for the Reverse or Adjoint Mode of Computational Differentiation (2000) [https://doi.org/10.1145/347837.347846](https://doi.org/10.1145/347837.347846)

[8] Barak A. Pearlmutter. Fast Exact Multiplication by the Hessian (1994) [https://doi.org/10.1162/neco.1994.6.1.147](https://doi.org/10.1162/neco.1994.6.1.147)

[9] R. E. Wengert. A simple automatic derivative evaluation program (1964) [https://doi.org/10.1145/355586.364791](https://doi.org/10.1145/355586.364791)

[10] Jorge Nocedal and Stephen J. Wright. Numerical Optimization (2006) [https://doi.org/10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5)

[11] Nicholas J. Higham. Accuracy and Stability of Numerical Algorithms (2002) [https://doi.org/10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)

[12] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library (2019) [https://arxiv.org/abs/1912.01703](https://arxiv.org/abs/1912.01703)

[13] PyTorch Contributors. Autograd mechanics (2026) [https://docs.pytorch.org/docs/stable/notes/autograd.html](https://docs.pytorch.org/docs/stable/notes/autograd.html)

[14] JAX Contributors. The Autodiff Cookbook (2026) [https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html)

[15] James Bradbury, Roy Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, and Qiao Zhang. JAX: composable transformations of Python+NumPy programs (2018) [https://github.com/jax-ml/jax](https://github.com/jax-ml/jax)

---

上一篇：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) · [目录](./README.md) · 下一篇：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md)
