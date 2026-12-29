# MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷

> **一句话**：梯度只描绘目标函数在当前点的一阶切平面，真正决定迭代能否收敛、走得多快以及能否越过约束边界与高维平台的，是海森矩阵的曲率谱与对偶乘子的法向平衡。
>
> 🎯 **这篇解决什么问题**：
> - 为什么把学习率从 0.04 仅仅上调 2.5% 到 0.041，原本等幅震荡的梯度下降会在 200 步内把损失放大到 $`4.78 \times 10^9`$；
> - 为什么在狭长二次山谷中，收敛最快的最优步长 $`\eta^* = 2/(L+\mu)`$ 反而会在陡峭方向上剧烈反弹，而完全不震荡的保守步长却多花近四倍步数；
> - 为什么面对线性不等式约束时，先求无约束解再按坐标裁剪常会落偏，而拉格朗日对偶与 KKT 互补松弛性可将边界问题化为共线方程，并从 SVM 对偶自然导出核技巧；
> - 为什么高维深度网络训练停在梯度近零的平坦区域时，拦路者几乎总是严格鞍点，以及加一行 $`\ell_2`$ 正则化为何能把条件数压缩百倍。
>
> 阅读路径与实证说明：第 1 章以三个工程困惑引出步长、约束与鞍点问题；第 2 章建立凸性、光滑性、强凸性、对偶与 KKT 几何框架；第 3 章严格推导稳定性阈值 $`\eta < 2/L`$、最优线性收敛率、强对偶与鞍点逃离定理；第 4 章以纯 Python 标准库复算四组数值实证；第 5–6 章剖析公开案例、曲率诊断示意、直觉 Q&A 与自检清单。全部数值均经标准库脚本复算，公开文献核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（凸性把局部最优升级为全局最优）**：可微函数为凸当且仅当一阶切平面处处构成全局下界，二阶可微时等价于海森半正定 $`\nabla^2 f(\mathbf{w}) \succeq \mathbf{0}`$；满足凸性时，任何一阶驻点必为全局极小点，若进一步 $`\mu`$-强凸则全局极小点唯一 [[1]](https://doi.org/10.1017/CBO9780511804441)。
- **结论 2（曲率上界 $`L`$ 定死红线，条件数 $`\kappa`$ 决定速度）**：对 $`L`$-光滑 $`\mu`$-强凸目标，梯度下降稳定门槛锁死在 $`0 < \eta < 2/L`$；最优步长 $`\eta^* = 2/(L+\mu)`$ 给出线性收缩率 $`(\kappa-1)/(\kappa+1)`$ [[2]](https://doi.org/10.1007/978-3-319-91578-4)。
  - Nesterov 加速与 Polyak 重球动量可将复杂度对 $`\kappa`$ 的依赖从 $`O(\kappa)`$ 降至 $`O(\sqrt{\kappa})`$ [[3]](https://www.mathnet.ru/eng/dan46009) [[5]](https://doi.org/10.1016/0041-5553%2864%2990137-5)。
- **结论 3（弱对偶普适，Slater 条件下强对偶与 KKT 充要）**：无论原问题是否凸，拉格朗日对偶函数恒为凹函数且给出可靠下界 $`d^* \le p^*`$；对凸问题，只要存在严格可行内点（Slater 条件），对偶间隙归零且 KKT 四条件成为最优解充要判据 [[1]](https://doi.org/10.1017/CBO9780511804441) [[6]](https://doi.org/10.1007/978-3-0348-0439-4_10) [[7]](https://doi.org/10.1525/9780520411586-036) [[8]](https://doi.org/10.1007/978-3-0348-0439-4_14)。
- **结论 4（高维非凸景观由严格鞍点主导）**：受随机对称海森特征值排斥影响，维度达 10 以上时随机驻点为纯局部极小的概率近乎归零，拖慢训练的是鞍点周围平坦高地；噪声扰动或负曲率步可在多对数维度依赖的步数内逃离严格鞍点 [[10]](https://arxiv.org/abs/1406.2572) [[11]](https://arxiv.org/abs/1503.02101) [[12]](https://arxiv.org/abs/1703.00887)。
- **结论 5（$`\ell_2`$ 正则化即海森谱整体平移）**：追加 $`\frac{\gamma}{2}\|\mathbf{w}\|_2^2`$ 将海森全部特征值抬高 $`\gamma`$，条件数从 $`\lambda_{\max}/\lambda_{\min}`$ 缩为 $`(\lambda_{\max}+\gamma)/(\lambda_{\min}+\gamma)`$，以可控收缩偏差换取数量级提速 [[15]](https://doi.org/10.1080/00401706.1970.10488634)。

本篇位于全书「收敛与优化（Convergence & Optimization）」维度的核心节点：承接 [MATH-07](./07-calculus-autodiff-and-backprop.md) 的自动微分与反向传播，阐明拿到梯度后确定性优化的曲率、约束与非凸边界，并为 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的 Banach 压缩映射不动点定理与 [MATH-10](./10-stochastic-approximation-and-modern-optimizers.md) 的随机逼近及现代优化器（SGD/AdamW/Muon）奠基。

![从一阶梯度到对偶与曲率，每道优化障碍逼出新工具](assets/08-convex-optimization-duality-and-curvature/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 步长微调爆炸、裁剪失准与平台停滞的共性根因 | 特征缩放、法向投影、驻点分类 | 学习率越界排障、约束投影 |
| 第 2 章 | 如何统一刻画凸性、曲率、对偶与非凸二阶几何 | 一阶支撑、海森谱、拉格朗日、KKT | 光滑/强凸建模、互补松弛稀疏性 |
| 第 3 章 | 稳定红线、线性速率、零间隙与逃鞍的定理证明 | 下降引理、谱半径、Slater、稳定流形 | 步长阈值设定、加速法、扰动逃鞍 |
| 第 4 章 | 四组机制的精确数值边界与演化曲线如何复算 | 二次碗、对偶上升、Jacobi 谱、岭平移 | 验证 2/L 红线、零间隙与降 κ |
| 第 5 章 | 凸对偶与非凸曲率如何在经典与前沿模型落地 | Nesterov 加速、SVM 核对偶、鞍点逃离 | 核方法、深度网络与特征预处理 |
| 第 6 章 | 五个高频直觉误区如何澄清、工程上线查什么 | 梯度几何、弱对偶证书、正则双面性 | 优化选型决策树与八项自检清单 |

---

## 第 1 章 · 动机与直觉：为什么梯度下降会在峡谷、约束和平台里同时失速

拿到反向传播算出的精确梯度后，许多工程师以为剩下的只是一行 `w = w - eta * grad` 循环。生产建模与训练却常在三处反复撞墙：步长微调就溢出、加了业务约束就求偏、损失在半山腰长期停滞。这三个现场共享同一个数学根因——只看一阶梯度方向，忽略了二阶海森曲率谱与约束边界的法向几何。

### 1.1 动机算例一：把学习率微调 2.5%，损失为何从震荡变成指数爆炸

考察二维二次损失 $`L(w_1, w_2) = \frac{1}{2}(w_1^2 + 50 w_2^2)`$，唯一极小点在原点，两轴曲率相差 50 倍。从 $`\mathbf{w}_0 = (4.0, 0.8)`$（初始损失 24.0）出发执行定步长梯度下降：
- 取保守步长 $`\eta = 0.01`$ 时，陡轴 $`w_2`$ 每步减半，迅速落入谷底，但慢轴 $`w_1`$ 每步只收缩 1%，需要 791 步才将损失压至 $`10^{-6}`$；
- 取 $`\eta^* = 2/51 \approx 0.039216`$ 时，虽然 $`w_2`$ 每步按 $`-49/51`$ 剧烈反跳，达标却只需 213 步，反而快了 3.71 倍；
- 取临界步长 $`\eta = 0.04`$ 时，$`w_2`$ 永久在 $`\pm 0.8`$ 来回翻转，损失卡死在 16.0；再上调 2.5% 到 0.041，陡轴缩放因子变为 $`-1.05`$，第 200 步损失直接冲上 $`4.78 \times 10^9`$。

只要存在哪怕一个曲率为 $`L`$ 的陡峭方向，步长跨过 $`2/L`$ 就会立刻引发符号翻转并逐轮放大。

### 1.2 动机算例二：硬约束面前，先求无约束解再按坐标裁剪为何出错

假设要寻找距目标配额 $`\mathbf{c} = (3, 2)`$ 最近的参数 $`\mathbf{w}`$（最小化 $`\frac{1}{2}\|\mathbf{w}-\mathbf{c}\|_2^2`$），但总开销受限于 $`w_1 + 2w_2 \le 2`$。无约束解 $`(3, 2)`$ 消耗 7 远超预算。

若按坐标粗暴裁剪，固定 $`w_1=3`$ 压低 $`w_2`$ 得 $`(3, -0.5)`$（目标 3.125）；固定 $`w_2=2`$ 压低 $`w_1`$ 得 $`(-2, 2)`$（目标 12.5）。真正的约束最优解是沿边界法向量 $`\mathbf{a} = (1, 2)`$ 垂直投影得到的 $`\mathbf{w}^* = (2, 0)`$，目标值仅 2.5。拉格朗日乘子与 KKT 条件正是将「等高线与约束墙相切」翻译为普适代数方程的工具。

### 1.3 动机算例三：高维非凸训练停在平台时，拦路的是局部极小还是鞍点

进入深度学习等非凸空间后，三维直觉常让人担心梯度下降被困在坏局部极小值里。然而驻点成为局部极小需要全部 $`d`$ 个海森特征值同时为正：哪怕视作独立抛硬币，概率也只有 $`2^{-d}`$；受对称随机矩阵特征值排斥影响，真实概率衰减得更快。第 4.3 节蒙特卡洛验算表明，仅在 $`d = 5`$ 时 2,000 次随机海森采样中局部极小就为 0 次、严格鞍点占 99.95%；到 $`d = 10`$ 以上则 100% 为严格鞍点。高维平台背后几乎全是带着下坡逃生通道的鞍点。

---

## 第 2 章 · 形式化定义与几何/海森曲率视角：凸性、光滑性、对偶与鞍点

### 2.1 凸集与凸函数：一阶支撑超平面与二阶海森半正定

按 Boyd 与 Vandenberghe 的标准定义 [[1]](https://doi.org/10.1017/CBO9780511804441)，集合 $`\mathcal{C} \subseteq \mathbb{R}^d`$ 为凸集，当且仅当任意两点连线段皆落于其内：$`\forall \mathbf{x}, \mathbf{y} \in \mathcal{C}, \theta \in [0, 1],\; \theta\mathbf{x} + (1-\theta)\mathbf{y} \in \mathcal{C}`$。半空间、仿射子空间、欧氏球与半正定锥均为凸集，且任意多个凸集的交集仍为凸集。

定义在凸集 $`\mathcal{C}`$ 上的函数 $`f: \mathcal{C} \to \mathbb{R}`$ 称为凸函数，若任意两点间的割线皆位于图像上方：

$$
f\bigl(\theta\mathbf{x} + (1-\theta)\mathbf{y}\bigr) \le \theta f(\mathbf{x}) + (1-\theta) f(\mathbf{y})
$$

等价地，$`f`$ 为凸当且仅当其上方图 $`\mathrm{epi}(f) = \{(\mathbf{w}, t) : f(\mathbf{w}) \le t\}`$ 为凸集。由凸集交集封闭性立刻推出：任意凸函数族的逐点上确界仍为凸函数，任意凹函数族的逐点下确界仍为凹函数。

工程中最常用两条等价微积分判据 [[1]](https://doi.org/10.1017/CBO9780511804441)：
1. **一阶全局支撑条件**：可微函数 $`f`$ 为凸当且仅当对任意 $`\mathbf{x}, \mathbf{y} \in \mathcal{C}`$ 有

$$
f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})
$$

几何上，任意点处的切超平面都从下方托住整张曲面。只要某点满足 $`\nabla f(\mathbf{w}^*) = \mathbf{0}`$，代入立得对一切 $`\mathbf{y}`$ 有 $`f(\mathbf{y}) \ge f(\mathbf{w}^*)`$——局部驻点自动成为全局极小点。在闭凸约束集 $`\mathcal{C}`$ 上，最优充要条件则推广为一阶变分不等式 $`\nabla f(\mathbf{w}^*)^\top(\mathbf{y}-\mathbf{w}^*) \ge 0`$（从 $`\mathbf{w}^*`$ 指向可行域内任意方向皆不能与负梯度成锐角）。

2. **二阶海森半正定条件**：二阶可微函数 $`f`$ 为凸当且仅当海森矩阵处处对称半正定：

$$
\nabla^2 f(\mathbf{x}) \succeq \mathbf{0} \iff \forall \mathbf{v} \in \mathbb{R}^d,\quad \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0
$$

经对称谱分解 $`\nabla^2 f(\mathbf{x}) = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top`$（承接 [MATH-03](./03-linear-algebra-operators-and-svd.md)），半正定等价于全部特征值 $`\lambda_i \ge 0`$，曲面沿任意切面方向都不会向下弯折。

### 2.2 $`L`$-光滑性与 $`\mu`$-强凸性：用两个二次碗夹住目标曲面

普通凸函数可能出现尖角（如 $`|w|`$，曲率无上界）或极平谷底（如 $`w^4`$，曲率趋零）。要为梯度下降定量刻画步长红线与收敛速度，需要同时约束海森曲率的上界与下界 [[2]](https://doi.org/10.1007/978-3-319-91578-4) [[14]](https://arxiv.org/abs/1405.4980)。

**定义 1（$`L`$-光滑性）**
若可微函数 $`f`$ 满足梯度 Lipschitz 连续 $`\|\nabla f(\mathbf{y}) - \nabla f(\mathbf{x})\|_2 \le L \|\mathbf{y} - \mathbf{x}\|_2`$（$`L > 0`$），称 $`f`$ 为 $`L`$-光滑。它等价于在任意点存在曲率为 $`L`$ 的二次上界碗（Descent Lemma）：

$$
f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|_2^2
$$

**定义 2（$`\mu`$-强凸性）**
若 $`f(\mathbf{x}) - \frac{\mu}{2}\|\mathbf{x}\|_2^2`$（$`\mu > 0`$）仍为凸函数，称 $`f`$ 为 $`\mu`$-强凸，等价于在任意点存在曲率为 $`\mu`$ 的二次下界碗：

$$
f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \frac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|_2^2
$$

强凸直接保证全局极小点唯一：在驻点 $`\mathbf{w}^*`$ 处有 $`f(\mathbf{y}) - f(\mathbf{w}^*) \ge \frac{\mu}{2}\|\mathbf{y}-\mathbf{w}^*\|_2^2`$，损失趋零必然迫使参数欧氏距离唯一收敛到 $`\mathbf{w}^*`$。二阶可微时两条定义合并为海森谱夹逼：

$$
\mu \mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L \mathbf{I}, \qquad \kappa = \frac{L}{\mu} \ge 1
$$

条件数 $`\kappa`$ 与 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) 中的对称正定矩阵条件数完全同源。几何上，二次等高椭球的长短半轴比为 $`\sqrt{\kappa}`$：$`\kappa = 1`$ 时等高线为同心圆，负梯度直指圆心；$`\kappa = 50`$ 时长短轴比达 $`\sqrt{50} \approx 7.07`$，除主轴外绝大多数点的负梯度都几乎垂直于谷底中轴、直指对面峭壁，这正是病态山谷之字震荡的几何成因。

### 2.3 约束优化与拉格朗日对偶：为何对偶函数天生是凹的

考察标准约束优化原问题（Primal Problem）[[1]](https://doi.org/10.1017/CBO9780511804441)：

$$
\min_{\mathbf{w} \in \mathbb{R}^d} \; f_0(\mathbf{w}) \qquad \text{s.t.} \quad f_i(\mathbf{w}) \le 0\; (i=1,\dots,m),\quad h_j(\mathbf{w}) = 0\; (j=1,\dots,p)
$$

记最优值为 $`p^*`$。引入非负乘子 $`\boldsymbol{\lambda} \in \mathbb{R}_+^m`$（违约影子价格）与自由乘子 $`\boldsymbol{\nu} \in \mathbb{R}^p`$，构造拉格朗日函数：

$$
\mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f_0(\mathbf{w}) + \sum_{i=1}^m \lambda_i f_i(\mathbf{w}) + \sum_{j=1}^p \nu_j h_j(\mathbf{w})
$$

在可行域外，内层极大化可把违约项乘子推向无穷大打出 $`+\infty`$ 罚分；在可行域内，内层极大化自动令严格满足 $`f_i(\mathbf{w}) < 0`$ 的乘子归零而还原 $`f_0(\mathbf{w})`$。故原问题等价于极大极小博弈 $`p^* = \min_{\mathbf{w}} \max_{\boldsymbol{\lambda} \ge \mathbf{0},\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu})`$。交换 $`\min`$ 与 $`\max`$ 顺序即得拉格朗日对偶函数与对偶问题：

$$
g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{w}} \mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu}), \qquad d^* = \max_{\boldsymbol{\lambda} \ge \mathbf{0},\, \boldsymbol{\nu}} g(\boldsymbol{\lambda}, \boldsymbol{\nu})
$$

无论原问题凸与否，固定任意 $`\mathbf{w}`$ 后 $`\mathcal{L}`$ 都是关于乘子的仿射函数，其逐点下确界 $`g(\boldsymbol{\lambda}, \boldsymbol{\nu})`$ 恒为凹函数。因此对偶问题（最大化凹函数）永远是凸优化问题。

### 2.4 KKT 条件与互补松弛性的几何直觉

William Karush（1939）[[6]](https://doi.org/10.1007/978-3-0348-0439-4_10) 与 Harold Kuhn、Albert Tucker（1951）[[7]](https://doi.org/10.1525/9780520411586-036) 给出了可微不等式约束问题的四组一阶最优性条件（KKT 条件）：
1. **原始可行性**：$`f_i(\mathbf{w}^*) \le 0,\; h_j(\mathbf{w}^*) = 0`$；
2. **对偶可行性**：$`\lambda_i^* \ge 0`$；
3. **互补松弛性**：$`\lambda_i^* f_i(\mathbf{w}^*) = 0`$；
4. **平稳性**：$`\nabla f_0(\mathbf{w}^*) + \sum_i \lambda_i^* \nabla f_i(\mathbf{w}^*) + \sum_j \nu_j^* \nabla h_j(\mathbf{w}^*) = \mathbf{0}`$。

![约束激活时负梯度与法向量精确共线，对偶乘子就是倍率](assets/08-convex-optimization-duality-and-curvature/fig-04.svg)

图 fig-04 以半空间二次规划 $`\min \frac{1}{2}\|\mathbf{w}-\mathbf{c}\|_2^2`$ s.t. $`w_1 + 2w_2 - 2 \le 0`$ 将 KKT 还原为力学平衡：
- **情形 A（激活，左图）**：无约束中心 $`\mathbf{c} = (3, 2)`$ 在墙外，势能碗把小球沿负梯度拉向墙面并顶在切点 $`\mathbf{w}^* = (2, 0)`$，拉力 $`-\nabla f_0(\mathbf{w}^*) = (1, 2)`$ 与外法向量 $`\mathbf{a} = (1, 2)`$ 精确共线同向。
  - 墙面支撑反力沿内法向 $`-\lambda^*\mathbf{a} = (-1, -2)`$（$`\lambda^* = 1.0`$）精准抵消拉力（$`\nabla f_0(\mathbf{w}^*) + \lambda^*\mathbf{a} = \mathbf{0}`$）；单侧墙只能挡不能吸，对应 $`\lambda^* \ge 0`$。
- **情形 B（松弛，右图）**：无约束中心 $`\mathbf{c} = (0.5, 0.5)`$ 已在可行半空间内（余量 $`-0.5 < 0`$），小球不触墙，墙面零反力，互补松弛强制 $`\lambda^* = 0`$，退化回 $`\nabla f_0(\mathbf{w}^*) = \mathbf{0}`$。

互补松弛性同时催生了稀疏性：凡在最优解处留有严格余量的约束，其乘子必精确为零，删去亦不影响最优解。

### 2.5 非凸二阶驻点分类与四类问题对照

离开凸性后，一阶驻点（$`\nabla f(\mathbf{w}) = \mathbf{0}`$）按海森谱符号分为四类 [[10]](https://arxiv.org/abs/1406.2572) [[11]](https://arxiv.org/abs/1503.02101)：局部极小（$`\nabla^2 f \succeq \mathbf{0}`$）、局部极大（$`\nabla^2 f \preceq \mathbf{0}`$）、严格鞍点（至少一个负特征值 $`\lambda_{\min}(\nabla^2 f) < 0`$，沿该方向存在二阶下坡逃生通道）以及退化高阶鞍点（$`\lambda_{\min} = 0`$）。

现代非凸优化常以寻找 $`(\epsilon, \gamma)`$-二阶驻点（$`\|\nabla f\|_2 \le \epsilon,\; \lambda_{\min}(\nabla^2 f) \ge -\gamma`$）作为可证明目标：在严格鞍函数上，一切二阶驻点皆为局部极小 [[12]](https://arxiv.org/abs/1703.00887)。图 fig-05 汇总了四类优化问题的理论边界与主力算法。

![四类优化问题复杂度与保证对照：凸性决定能否全局寻优](assets/08-convex-optimization-duality-and-curvature/fig-05.svg)

---

## 第 3 章 · 核心定理推导：步长红线、最优线性收敛、强对偶与鞍点逃离

### 3.1 定理 1：$`L`$-光滑性下降引理与步长稳定性边界 $`\eta < 2/L`$

**定理 1（梯度下降的 $`L`$-光滑单步下降与稳定阈值）**
设 $`f: \mathbb{R}^d \to \mathbb{R}`$ 为 $`L`$-光滑可微函数（无需凸性）。执行一步梯度下降 $`\mathbf{w}_{k+1} = \mathbf{w}_k - \eta \nabla f(\mathbf{w}_k)`$，必有：

$$
f(\mathbf{w}_{k+1}) \le f(\mathbf{w}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{w}_k)\|_2^2
$$

当 $`0 < \eta < 2/L`$ 时每步严格单调下降；上界在 $`\eta = 1/L`$ 处取最大单步保证 $`\frac{1}{2L}\|\nabla f(\mathbf{w}_k)\|_2^2`$；而当 $`\eta \ge 2/L`$ 时，曲率为 $`L`$ 的二次方向将停止下降并在 $`\eta > 2/L`$ 时指数发散。

**证明**

将 $`\mathbf{y} = \mathbf{w}_k - \eta \nabla f(\mathbf{w}_k)`$ 代入定义 1 的二次上界不等式：

$$
\begin{aligned}
f(\mathbf{w}_{k+1}) &\le f(\mathbf{w}_k) + \nabla f(\mathbf{w}_k)^\top(-\eta\nabla f(\mathbf{w}_k)) + \frac{L}{2}\|-\eta\nabla f(\mathbf{w}_k)\|_2^2 \\
&= f(\mathbf{w}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{w}_k)\|_2^2
\end{aligned}
$$

二次系数 $`\phi(\eta) = \eta(1 - L\eta/2)`$ 在 $`(0, 2/L)`$ 上严格为正且在 $`\eta = 1/L`$ 达峰 $`1/(2L)`$。反观一维二次目标 $`f(w) = \frac{L}{2}w^2`$，迭代为 $`w_{k+1} = (1 - \eta L)w_k`$：$`\eta = 2/L`$ 时因子为 $`-1`$，序列在 $`\pm w_0`$ 永续震荡；$`\eta > 2/L`$ 时 $`|1 - \eta L| > 1`$，损失按 $`(1-\eta L)^{2k}`$ 指数爆炸。证毕。

几何上，单步梯度下降等价于极小化曲率为 $`1/\eta`$ 的代理二次碗 $`f(\mathbf{w}_k) + \nabla f(\mathbf{w}_k)^\top(\mathbf{w}-\mathbf{w}_k) + \frac{1}{2\eta}\|\mathbf{w}-\mathbf{w}_k\|_2^2`$。一旦 $`\eta > 2/L`$，代理碗比真实地形过度平坦，一步越过谷底落到对岸更高的山坡上，从此越跳越高。

将 $`\eta = 1/L`$ 的单步下降做望远镜求和，可得一般光滑非凸函数寻 $`\epsilon`$-一阶驻点需 $`O(L/\epsilon^2)`$ 步；对一般光滑凸函数则得次线性速率 $`f(\mathbf{w}_T) - f^* \le \frac{L\|\mathbf{w}_0-\mathbf{w}^*\|_2^2}{2T}`$，即 $`O(1/\epsilon)`$ 步 [[2]](https://doi.org/10.1007/978-3-319-91578-4) [[14]](https://arxiv.org/abs/1405.4980)。

### 3.2 定理 2：$`\mu`$-强凸 $`L`$-光滑的最优步长、线性收敛率与 Nesterov 加速

**定理 2（强凸光滑函数的最优步长与线性收敛率）**
设 $`f`$ 是 $`\mu`$-强凸且 $`L`$-光滑函数，条件数 $`\kappa = L/\mu`$，唯一全局极小点为 $`\mathbf{w}^*`$：
1. 取最优步长 $`\eta^* = \frac{2}{L+\mu}`$，有精确线性距离收缩 [[2]](https://doi.org/10.1007/978-3-319-91578-4)：

$$
\|\mathbf{w}_k - \mathbf{w}^*\|_2 \le \left(\frac{\kappa - 1}{\kappa + 1}\right)^k \|\mathbf{w}_0 - \mathbf{w}^*\|_2
$$

2. 取保守步长 $`\eta = 1/L`$，函数值满足 $`f(\mathbf{w}_k) - f(\mathbf{w}^*) \le \left(1 - \frac{1}{\kappa}\right)^k (f(\mathbf{w}_0) - f(\mathbf{w}^*))`$。

**证明**

先看二次型 $`f(\mathbf{w}) = \frac{1}{2}(\mathbf{w}-\mathbf{w}^*)^\top \mathbf{H}(\mathbf{w}-\mathbf{w}^*)`$（$`\mathbf{H} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top`$，特征值 $`\mu = \lambda_1 \le \dots \le \lambda_d = L`$）。

令误差 $`\mathbf{e}_k = \mathbf{w}_k - \mathbf{w}^*`$，在特征坐标 $`\tilde{\mathbf{e}}_k = \mathbf{Q}^\top \mathbf{e}_k`$ 下各维解耦为 $`\tilde{e}_{k+1,i} = (1 - \eta \lambda_i)\tilde{e}_{k,i}`$，整体收敛由迭代矩阵 $`\mathbf{I} - \eta\mathbf{H}`$ 的谱半径主导（将在 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 汇入 Banach 线性压缩算子框架）：

$$
\rho(\eta) = \max_{1 \le i \le d} |1 - \eta \lambda_i| = \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)
$$

令慢轴正向残余与陡轴反向过冲相等：$`1 - \eta\mu = \eta L - 1`$，立解最优步长 $`\eta^* = \frac{2}{L+\mu}`$ 与最小谱半径 $`\rho(\eta^*) = \frac{L-\mu}{L+\mu} = \frac{\kappa-1}{\kappa+1}`$。

对一般非二次强凸光滑函数，调用强凸光滑强制性不等式（Nesterov 定理 2.1.12 [[2]](https://doi.org/10.1007/978-3-319-91578-4)）：

$$
\nabla f(\mathbf{w})^\top(\mathbf{w}-\mathbf{w}^*) \ge \frac{\mu L}{\mu + L}\|\mathbf{w}-\mathbf{w}^*\|_2^2 + \frac{1}{\mu + L}\|\nabla f(\mathbf{w})\|_2^2
$$

代入 $`\|\mathbf{w}_{k+1}-\mathbf{w}^*\|_2^2 = \|\mathbf{w}_k-\mathbf{w}^*\|_2^2 - 2\eta\nabla f(\mathbf{w}_k)^\top(\mathbf{w}_k-\mathbf{w}^*) + \eta^2\|\nabla f(\mathbf{w}_k)\|_2^2`$。取 $`\eta = \frac{2}{L+\mu}`$ 恰好消去梯度平方项，得 $`\|\mathbf{w}_{k+1}-\mathbf{w}^*\|_2^2 \le \left(\frac{L-\mu}{L+\mu}\right)^2\|\mathbf{w}_k-\mathbf{w}^*\|_2^2`$，开方递推即证第 1 条。

对第 2 条，在强凸下界右端关于 $`\mathbf{y}`$ 取全局极小立得 Polyak-Łojasiewicz（PL）不等式 $`\|\nabla f(\mathbf{w})\|_2^2 \ge 2\mu(f(\mathbf{w}) - f(\mathbf{w}^*))`$，代入定理 1 在 $`\eta = 1/L`$ 处的下降式即得衰减因子 $`1 - \mu/L = 1 - 1/\kappa`$。证毕。

Boris Polyak（1963）[[4]](https://doi.org/10.1016/0041-5553%2863%2990382-3) 发现第 2 条证明根本不要求函数凸，只要满足 PL 梯度主导条件即可线性收敛，这后来成为解释过参数化神经网络快速收敛的关键理论之一。

![病态峡谷里步长超 2/L 即发散，最优步长反跳却最快](assets/08-convex-optimization-duality-and-curvature/fig-02.svg)

图 fig-02 呈现了定理 2 在 $`\kappa = 50`$ 二次碗上的前 8 步实测轨迹：最优步长 $`2/51`$ 在陡轴以 $`-49/51`$ 剧烈反跳，却因慢轴单步步幅接近保守步长的四倍，最终仅用 213 步就击穿 $`10^{-6}`$，远胜保守步长的 791 步。

然而最优梯度下降仍受限于 $`O(\kappa \log(1/\epsilon))`$。打破这一壁垒依靠引入历史速度惯性：
- **Polyak 重球动量（1964）** [[5]](https://doi.org/10.1016/0041-5553%2864%2990137-5)：更新式为 $`\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})`$，使陡轴正负梯度抵消、慢轴同号梯度叠加。
  - 强凸二次型取 $`\eta = \frac{4}{(\sqrt{L}+\sqrt{\mu})^2}`$、$`\beta = \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^2`$，渐近收缩率降至 $`\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}`$。
- **Nesterov 加速梯度（NAG, 1983/2018）** [[3]](https://www.mathnet.ru/eng/dan46009) [[2]](https://doi.org/10.1007/978-3-319-91578-4)：先惯性外推 $`\mathbf{y}_k = \mathbf{w}_k + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})`$，再在前瞻点求梯度 $`\mathbf{w}_{k+1} = \mathbf{y}_k - \frac{1}{L}\nabla f(\mathbf{y}_k)`$。
  - 一般光滑凸问题全局达 $`O(1/k^2)`$，强凸光滑取 $`\beta = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}`$ 达 $`O(\sqrt{\kappa}\log(1/\epsilon))`$，触及一阶黑盒预言机信息论下界 [[14]](https://arxiv.org/abs/1405.4980)。

### 3.3 定理 3：弱对偶、Slater 条件下的强对偶与 KKT 充要性

**定理 3（弱对偶、Slater 强对偶与 KKT 充要性）**
1. **弱对偶**：对任意优化问题（无需凸性），恒有 $`d^* \le p^*`$；
2. **Slater 强对偶**：对凸优化问题（$`f_0, f_i`$ 凸、$`h_j`$ 仿射），若存在严格可行内点 $`\tilde{\mathbf{w}}`$ 满足对非仿射约束 $`f_i(\tilde{\mathbf{w}}) < 0`$（仿射约束 $`\le 0`$）且 $`h_j(\tilde{\mathbf{w}}) = 0`$，则强对偶成立 $`d^* = p^*`$ [[8]](https://doi.org/10.1007/978-3-0348-0439-4_14)；
3. **KKT 充要性**：对可微凸问题，强对偶下 $`(\mathbf{w}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)`$ 原始-对偶同时最优当且仅当满足四条 KKT 条件 [[1]](https://doi.org/10.1017/CBO9780511804441) [[6]](https://doi.org/10.1007/978-3-0348-0439-4_10) [[7]](https://doi.org/10.1525/9780520411586-036)。

**证明**

任取原始可行点 $`\mathbf{w}`$ 与对偶可行点 $`(\boldsymbol{\lambda} \ge \mathbf{0}, \boldsymbol{\nu})`$，因 $`\lambda_i f_i(\mathbf{w}) \le 0`$ 且 $`h_j(\mathbf{w}) = 0`$，有 $`g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le f_0(\mathbf{w})`$。

两边分别取上确界与下确界，立得弱对偶 $`d^* \le p^*`$。

当强对偶成立且 $`(\mathbf{w}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)`$ 最优时，将最优对代入上链得首尾相等：

$$
f_0(\mathbf{w}^*) = g(\boldsymbol{\lambda}^*, \boldsymbol{\nu}^*) = \inf_{\mathbf{w}}\mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*) \le \mathcal{L}(\mathbf{w}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*) = f_0(\mathbf{w}^*) + \sum_{i=1}^m \lambda_i^* f_i(\mathbf{w}^*) \le f_0(\mathbf{w}^*)
$$

中间所有不等号皆取等：末项取等结合每项非正逼出逐项互补松弛 $`\lambda_i^* f_i(\mathbf{w}^*) = 0`$；首项取等表明 $`\mathbf{w}^*`$ 极小化无约束拉格朗日函数，可微时必满足平稳性 $`\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{0}`$。

反之，若凸问题满足全部 KKT 条件，因 $`\mathbf{w} \mapsto \mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)`$ 为凸函数，平稳性保证 $`g(\boldsymbol{\lambda}^*, \boldsymbol{\nu}^*) = \mathcal{L}(\mathbf{w}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*) = f_0(\mathbf{w}^*)`$，再由弱对偶立刻锁定零间隙与双向最优。证毕。

Slater 条件的几何作用在于通过超平面分离定理防止目标-约束空间里的支撑超平面竖直退化（详证见 Boyd & Vandenberghe 第 5.3.2 节 [[1]](https://doi.org/10.1017/CBO9780511804441)）。若缺少严格内点，即便纯凸问题也会失效：如最小化 $`f_0(w) = w`$ 受凸约束 $`w^2 \le 0`$，可行域缩成单点 $`w^* = 0`$，平稳性方程 $`1 + 2\lambda \cdot 0 = 0`$ 无解。

### 3.4 定理 4：高维随机海森谱与严格鞍点逃离机制

Yann Dauphin 等人（NeurIPS 2014）[[10]](https://arxiv.org/abs/1406.2572) 综合自旋玻璃物理与随机矩阵理论指出：典型高维非凸驻点的海森近似服从高斯正交系综（GOE），特征值因 Vandermonde 因子 $`\prod_{i<j}|\lambda_i - \lambda_j|`$ 强烈排斥并按关于零点对称的 Wigner 半圆律展开，全部特征值同为正的概率按 $`\exp(-c d^2)`$ 塌缩，比独立抛硬币 $`2^{-d}`$ 更极端。因此高维中高误差驻点几乎清一色是严格鞍点。

既然鞍点密布，一阶梯度法为何能有效逃逸？三项定理构成了完整答案：
1. **几乎必然避鞍性（Lee et al., COLT 2016）** [[13]](https://arxiv.org/abs/1602.04915)：步长 $`0 < \eta < 1/L`$ 时，映射 $`T(\mathbf{w}) = \mathbf{w} - \eta\nabla f(\mathbf{w})`$ 在严格鞍点处的雅可比 $`\mathbf{I} - \eta\nabla^2 f(\mathbf{w}_s)`$ 必有特征值 $`1 - \eta\lambda_{\min} > 1`$。
   - 由稳定流形定理，被吸进鞍点的初值落在零测度低维流形上，随机初始化几乎必然避开严格鞍点。
2. **多项式与多对数维度逃逸速度（Ge et al., 2015；Jin et al., 2017）** [[11]](https://arxiv.org/abs/1503.02101) [[12]](https://arxiv.org/abs/1703.00887)：纯确定性梯度贴近稳定流形起步仍可能指数拖延，Ge 等人证明含各向同性噪声的 SGD 可在多项式步内逃出。
   - Jin 等人进一步证明，梯度极小时注入微小均匀球面扰动（PGD），寻获 $`(\epsilon, \sqrt{\rho\epsilon})`$-二阶驻点仅需 $`\tilde{O}(L(f(\mathbf{w}_0)-f^*)/\epsilon^2)`$ 步，对维度 $`d`$ 仅呈 $`O(\log^4 d)`$ 依赖。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下四组实证全由零依赖 Python 标准库复算，所有数字与图中坐标逐位对齐。

### 4.1 实证一：$`\kappa = 50`$ 病态二次碗的四步长分岔与加速方法对照

对 $`L(w_1, w_2) = \frac{1}{2}(w_1^2 + 50 w_2^2)`$（$`\mu=1, L=50, 2/L=0.04`$），从 $`\mathbf{w}_0 = (4.0, 0.8)`$（初始损失 24.0）出发：

```python
def run_gd_quadratic(eta: float, w0=(4.0, 0.8), mu=1.0, L=50.0, max_steps=1200, tol=1e-6):
    w1, w2 = w0
    hit = None
    for k in range(1, max_steps + 1):
        w1 -= eta * (mu * w1)
        w2 -= eta * (L * w2)
        loss = 0.5 * (mu * w1 * w1 + L * w2 * w2)
        if hit is None and loss <= tol:
            hit = k
        if loss >= 1e12:
            return hit, k, loss
    return hit, max_steps, 0.5 * (mu * w1 * w1 + L * w2 * w2)
```

四种定步长 GD 与 Polyak 最优重球（$`\eta \approx 0.061404, \beta \approx 0.565807`$）、Nesterov 加速（$`\eta = 0.02, \beta \approx 0.752201`$）的精确对照如下：

| 方法与步长设置 | 慢轴因子 $`r_1`$ | 陡轴因子 $`r_2`$ | 谱半径 $`\rho`$ | 达 $`L \le 10^{-6}`$ 步数 | 观测终点损失 |
|---|---|---|---|---|---|
| 保守 GD（$`\eta = 0.01 = 0.5/L`$） | $`+0.990000`$ | $`+0.500000`$ | 0.990000 | 791 | $`2.68 \times 10^{-10}`$（$`k=1200`$） |
| 最优 GD（$`\eta^* = 2/51 \approx 0.039216`$） | $`+0.960784`$ | $`-0.960784`$ | 0.960784 | 213 | $`1.01 \times 10^{-16}`$（$`k=500`$） |
| 临界 GD（$`\eta = 0.04 = 2/L`$） | $`+0.960000`$ | $`-1.000000`$ | 1.000000 | 永不收敛 | 16.000000（$`k=200`$） |
| 越界 GD（$`\eta = 0.041 > 2/L`$） | $`+0.959000`$ | $`-1.050000`$ | 1.050000 | 指数发散 | $`4.78 \times 10^{9}`$（$`k=200`$） |
| Nesterov 加速（$`\eta = 0.02, \beta = 0.7522`$） | — | — | 理论率 0.8586 | 68 | $`< 10^{-6}`$（$`k=68`$） |
| Polyak 重球动量（$`\eta = 0.0614, \beta = 0.5658`$） | — | — | 渐近 0.7522 | 45 | $`< 10^{-6}`$（$`k=45`$） |

![对数误差曲线揭开步长红线：越过 0.04 立即指数爆炸](assets/08-convex-optimization-duality-and-curvature/fig-03.svg)

对照 fig-03 的半对数曲线：保守步长前 10 步清空陡轴后被慢轴拖至 791 步；最优步长保持均匀斜率 213 步收官（提速 3.71 倍）；临界值 0.04 将损失锁死在 16.0（$`\log_{10} 16 \approx 1.204`$）；微增 0.001 到 0.041 后对数直线立刻翻正，第 140 步达 $`1.37 \times 10^7`$、第 200 步达 $`4.78 \times 10^9`$；Nesterov 与 Polyak 重球则分别压缩至 68 步与 45 步，精准验证 $`O(\kappa) \to O(\sqrt{\kappa})`$。

### 4.2 实证二：半空间二次规划的 KKT 解析、对偶上升与弱对偶校验

对 $`\min \frac{1}{2}\|\mathbf{w}-\mathbf{c}\|_2^2`$ s.t. $`w_1 + 2w_2 \le 2`$（$`\mathbf{a}=(1,2), \|\mathbf{a}\|_2^2=5`$），由 $`\mathbf{w}(\lambda) = \mathbf{c} - \lambda\mathbf{a}`$ 得闭式凹对偶函数 $`g(\lambda) = -\frac{5}{2}\lambda^2 + (\mathbf{a}^\top \mathbf{c} - 2)\lambda`$ 与闭式解 $`\lambda^* = \max(0, (\mathbf{a}^\top \mathbf{c}-2)/5)`$。

同时跑 200 步投影对偶上升 $`\lambda_{t+1} = \max(0, \lambda_t + 0.1 g'(\lambda_t))`$ 交叉校验：

| 测试情形 | 中心 $`\mathbf{c}`$ | 约束状态 | $`\lambda^*`$（解析 / 上升） | 原始解 $`\mathbf{w}^*`$ | 互补松弛 | $`p^*`$ / $`d^*`$ | 对偶间隙 |
|---|---|---|---|---|---|---|---|
| 情形 A（墙外） | $`(3.0, 2.0)`$ | 紧激活（slack = 0.0） | 1.000000 / 1.000000 | $`(2.0, 0.0)`$ | 0.00e+00 | 2.500 / 2.500 | 0.00e+00 |
| 情形 B（墙内） | $`(0.5, 0.5)`$ | 松弛（slack = -0.5） | 0.000000 / 0.000000 | $`(0.5, 0.5)`$ | 0.00e+00 | 0.000 / 0.000 | 0.00e+00 |

在情形 A 沿 $`\lambda \in \{0.0, 0.5, 1.0, 1.5, 2.0\}`$ 抽样验证弱对偶：$`g(\lambda)`$ 依次为 0.000、1.875、2.500、1.875、0.000，全部严格不超 $`p^* = 2.500`$，且在唯一极值 $`\lambda^* = 1.0`$ 处零间隙闭合、平稳性残差严格为 0.0。

### 4.3 实证三：高维 GOE 随机对称海森的特征值符号蒙特卡洛

脚本内置纯 Python 循环 Jacobi 正交旋转实对称特征值求解器（通过 $`\begin{bmatrix}3 & 1\\1 & 3\end{bmatrix} \to \{2, 4\}`$ 精度断言）。在 $`d \in \{2, 5, 10, 20\}`$ 各采样 2,000 个 GOE 对称海森（对角元 $`\mathcal{N}(0, 2/d)`$，非对角元 $`\mathcal{N}(0, 1/d)`$，固定种子 20261227）：

```python
def jacobi_eigenvalues_symmetric(A, tol=1e-10, max_sweeps=80):
    n, M = len(A), [row[:] for row in A]
    for _ in range(max_sweeps):
        off_max = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = M[p][q]
                off_max = max(off_max, abs(apq))
                if abs(apq) <= tol:
                    continue
                tau = (M[q][q] - M[p][p]) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1 + tau * tau))) if tau >= 0 else (-1.0 / (-tau + math.sqrt(1 + tau * tau)))
                c = 1.0 / math.sqrt(1 + t * t)
                s = t * c
                M[p][p] -= t * apq
                M[q][q] += t * apq
                M[p][q] = M[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        mkp, mkq = M[k][p], M[k][q]
                        M[k][p] = M[p][k] = c * mkp - s * mkq
                        M[k][q] = M[q][k] = s * mkp + c * mkq
        if off_max <= tol:
            break
    return sorted(M[i][i] for i in range(n))
```

| 空间维度 $`d`$ | 采样数 | 局部极小（全正） | 局部极大（全负） | 严格鞍点（异号） | 独立基准 $`2^{-d}`$ | 负特征值占比（均值 ± 标准差） |
|---|---|---|---|---|---|---|
| 2 | 2,000 | 274（13.70%） | 311（15.55%） | 1,415（70.75%） | 25.0000% | $`0.5092 \pm 0.2703`$ |
| 5 | 2,000 | 0（0.00%） | 1（0.05%） | 1,999（99.95%） | 3.1250% | $`0.4999 \pm 0.1262`$ |
| 10 | 2,000 | 0（0.00%） | 0（0.00%） | 2,000（100.00%） | 0.0977% | $`0.5026 \pm 0.0681`$ |
| 20 | 2,000 | 0（0.00%） | 0（0.00%） | 2,000（100.00%） | 0.0001% | $`0.5002 \pm 0.0358`$ |

早在 $`d = 2`$ 时，GOE 极小值占比（13.70%，与极大值均值 14.63%，紧贴理论值 $`(2-\sqrt{2})/4 \approx 14.64\%`$）就远低于独立抛硬币 25%，直接证实特征值排斥；从 $`d = 10`$ 起 100% 全部为严格鞍点，且负特征值比例标准差收缩至 0.0358，近半数方向可供逃逸。

### 4.4 实证四：$`\ell_2`$ 正则化（岭回归 / 权重衰减）的谱平移与偏差权衡

考察四维病态最小二乘 $`\mathbf{H}_0 = \mathrm{diag}(100.0, 10.0, 1.0, 0.01)`$（$`\kappa_0 = 10{,}000`$），真解 $`\mathbf{w}_0^* = (1, 1, 1, 1)`$。附加 $`\frac{\gamma}{2}\|\mathbf{w}\|_2^2`$ 后海森变为 $`\mathbf{H}_0 + \gamma\mathbf{I}`$，新最优解第 $`i`$ 维按 $`\lambda_i/(\lambda_i+\gamma)`$ 收缩 [[15]](https://doi.org/10.1080/00401706.1970.10488634)：

| 正则系数 $`\gamma`$ | $`\mu_\gamma`$ | $`L_\gamma`$ | 新条件数 $`\kappa(\gamma)`$ | 改善倍率 | 最优 GD 达 $`10^{-6}`$ 步数 | 解偏移偏差 $`\lVert\mathbf{w}^*_\gamma - \mathbf{w}^*_0\rVert_2`$ |
|---|---|---|---|---|---|---|
| 0.00 | 0.01 | 100.00 | 10,000.00 | 1.00× | 34,539 | 0.000000 |
| 0.01 | 0.02 | 100.01 | 5,000.50 | 2.00× | 17,272 | 0.500099 |
| 0.10 | 0.11 | 100.10 | 910.00 | 10.99× | 3,144 | 0.913679 |
| 1.00 | 1.01 | 101.00 | 100.00 | 100.00× | 346 | 1.112950 |
| 10.00 | 10.01 | 110.00 | 10.99 | 910.00× | 38 | 1.443161 |

加入 $`\gamma = 1.0`$ 仅让最大曲率增 1%，却将最小曲率抬高 101 倍，条件数精确压缩 100 倍、步数从 34,539 降至 346；代价是最小特征方向权重被压至 $`0.01/1.01 \approx 0.0099`$，欧氏偏移达 1.112950。$`\ell_2`$ 惩罚清晰呈现了优化速度与拟合偏差之间的定量交易。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】Boyd & Vandenberghe 凸建模范式与 Nesterov 加速一阶下界

Boyd & Vandenberghe（2004）强调，现代优化工程最重要的分水岭在于凸与非凸，而非线性与非线性 [[1]](https://doi.org/10.1017/CBO9780511804441)。一旦将资源分配、模型预测控制（MPC）或信号重构写为规范凸锥规划（LP/QP/SOCP/SDP），内点法即可在多项式时间内给出附带对偶间隙证书的全局最优解。

而在百万至十亿维机器学习里，每步 $`O(d^3)`$ 的二阶法算力与内存皆告枯竭，只能依赖 $`O(d)`$ 一阶方法。Yurii Nesterov（1983/2018）提出的加速梯度法与黑盒预言机下界证明 [[3]](https://www.mathnet.ru/eng/dan46009) [[2]](https://doi.org/10.1007/978-3-319-91578-4) [[14]](https://arxiv.org/abs/1405.4980)，将一般光滑凸速率从 $`O(1/k)`$ 提至 $`O(1/k^2)`$、强凸复杂度从 $`O(\kappa)`$ 降至最优的 $`O(\sqrt{\kappa})`$，直接催生了 FISTA 与深度学习中的 Nesterov 动量优化器。

### 5.2 【公开案例】Cortes & Vapnik 支持向量机：拉格朗日对偶导出核技巧与稀疏解

Cortes 与 Vapnik（1995）[[9]](https://doi.org/10.1007/BF00994018) 将最大间隔分类写成强凸二次规划：

$$
\min_{\mathbf{w}, b} \; \frac{1}{2}\|\mathbf{w}\|_2^2 \qquad \text{s.t.} \quad 1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b) \le 0,\quad i = 1, \dots, n
$$

由仿射约束强对偶与 KKT 平稳性得 $`\mathbf{w} = \sum_i \alpha_i y_i \mathbf{x}_i`$ 与 $`\sum_i \alpha_i y_i = 0`$，回代消去原始变量后得到纯对偶问题：

$$
\max_{\boldsymbol{\alpha} \ge \mathbf{0},\, \sum \alpha_i y_i = 0} \; \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j (\mathbf{x}_i^\top \mathbf{x}_j)
$$

这一对偶形式同时造就两项突破：其一，训练目标与推理判别式只依赖样本内积 $`\mathbf{x}_i^\top \mathbf{x}_j`$，将其替换为半正定核函数 $`K(\mathbf{x}_i, \mathbf{x}_j)`$ 即可隐式在无限维空间求最大间隔超平面（核技巧）；其二，互补松弛性 $`\alpha_i^*(1 - y_i(\mathbf{w}^{*\top}\mathbf{x}_i + b^*)) = 0`$ 令所有远离边界的样本乘子精确归零，仅保留少数支持向量。

在本文脚本的 4 点二维算例 $`\mathbf{x}_1=(1,1,+1), \mathbf{x}_2=(3,3,+1), \mathbf{x}_3=(-1,-1,-1), \mathbf{x}_4=(-3,-2,-1)`$ 上，成对坐标对偶上升求得 $`\boldsymbol{\alpha}^* = (0.25, 0.0, 0.25, 0.0)`$，仅靠 $`\mathbf{x}_1, \mathbf{x}_3`$ 还原 $`\mathbf{w}^*=(0.5,0.5), b^*=0`$，几何间隔 $`\sqrt{2} \approx 1.414214`$，原始与对偶最优值同为 0.250000，间隙 0.0。

### 5.3 【公开案例】Dauphin et al.（NeurIPS 2014）与深度网络鞍点逃离实践

深度网络训练曲线常在初段下滑后陷入漫长水平平台，随后再突然下降。Dauphin 等人（NeurIPS 2014）[[10]](https://arxiv.org/abs/1406.2572) 实测多层网络临界点海森谱，证实中高误差驻点的负特征值比例与误差高度正相关——平台背后是严格鞍点而非坏局部极小。他们同时指出经典牛顿法 $`-\mathbf{H}^{-1}\nabla f`$ 在负特征值方向因 $`-1/\lambda_i > 0`$ 反转成上坡，反而会被鞍点吸住；为此提出将特征值取绝对值的无鞍牛顿法（Saddle-Free Newton）。

随后的 Ge 等人（2015）[[11]](https://arxiv.org/abs/1503.02101)、Lee 等人（2016）[[13]](https://arxiv.org/abs/1602.04915) 与 Jin 等人（2017）[[12]](https://arxiv.org/abs/1703.00887) 证明，仅靠随机梯度噪声或微小扰动，一阶方法就能在多对数维度依赖的步数内冲出严格鞍点，为现代大规模训练坚持一阶优化提供了理论背书。

### 5.4 【示意】在线特征回归管线中的量纲失衡与 $`\ell_2`$ 正则曲率诊断

以下为按机制构造的示意算例。某在线延迟预测线性模型拼接了四类未归一化特征：毫秒耗时（量级 $`10^1`$）、批量大小（$`10^0`$）、缓存命中率（$`10^{-1}`$）与错误率（$`10^{-2}`$）。格拉姆矩阵 $`\mathbf{X}^\top\mathbf{X}`$ 按特征尺度平方拉开，形成类似第 4.4 节 $`\mathrm{diag}(100.0, 10.0, 1.0, 0.01)`$ 的海森谱，条件数达 10,000。

直接跑梯度下降时，稳定步长被 $`2/100 = 0.02`$ 锁死，小尺度特征方向每步仅移不足万分之二，需 34,539 步才能收敛。治本处方分两步：第一，先对输入做 Z-score 标准化（等价于双侧对角预处理 $`\mathbf{D}^{-1}\mathbf{H}\mathbf{D}^{-1}`$），零偏差压低量纲条件数；第二，若特征间仍高度共线导致极小特征值残留，再以交叉验证选定温和的 $`\ell_2`$ 系数 $`\gamma`$ 托举谱下界，兼顾收敛速度与验证精度。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

仿照赵世钰《强化学习的数学原理》的问答体例 [[16]](https://doi.org/10.1007/978-981-97-3944-8)，以下五组 Q&A 集中澄清优化与曲率的高频误区。

### 6.1 五个高频直觉 Q&A

- **Q1：既然负梯度是局部下降最快的方向，为什么沿它走还会在峡谷里反复折返？**
  答：「下降最快」仅在无穷小邻域球面 $`\|\Delta\mathbf{w}\|_2 \to 0`$ 上成立，对几步外的曲率毫无视野。狭长椭圆上梯度处处垂直于等高线，绝大多数点的负梯度斜指向对面峭壁，与谷底方向夹角接近 90 度。迈出有限步长极易跨过谷底撞上对岸，引发来回反弹；解决之道是靠特征标准化/预处理把椭圆拉圆，或用动量抵消横向震荡。

- **Q2：最优步长 $`\eta^* = 2/(L+\mu)`$ 在陡轴上来回反跳，为何不定在 $`1/L`$ 消除震荡？**
  答：选 $`\eta = 1/L`$ 虽能一步把陡轴清零，但慢轴每步仅收缩 $`1 - 1/\kappa`$。在 $`\kappa = 50`$ 的二次碗上，$`\eta = 1/50 = 0.02`$ 需 394 步才达 $`10^{-6}`$；最优步长 $`2/51 \approx 0.0392`$ 故意容忍陡轴按 $`-49/51`$ 反跳，将慢轴推进近乎翻倍，把全局谱半径从 0.98 压低至 0.9608，仅用 213 步收官。衡量步长优劣的唯一指标是全局谱半径，而非单轴曲线是否光滑。

- **Q3：非凸问题不满足强对偶，算拉格朗日对偶还有用吗？**
  答：很有用，因为弱对偶 $`d^* \le p^*`$ 无条件成立，且对偶问题永远是凸优化。在组合调度与分支定界求解器里，启发式可行解给出上界 $`f_0(\hat{\mathbf{w}})`$、对偶解给出严格下界 $`d^*`$：只要相对间隙 $`(f_0(\hat{\mathbf{w}})-d^*)/|d^*|`$ 小于 0.5%，无需穷举全局即可凭数学证书放心停机交付。

- **Q4：梯度范数降到 $`10^{-5}`$ 且损失连走几百步水平线，能断定收敛到局部极小吗？**
  答：在非凸任务上不能。一阶梯度近零只表明接近驻点，高维非凸驻点绝大多数是带负曲率的严格鞍点。可通过幂迭代配合反向模式 Hessian-向量积（见 [MATH-07](./07-calculus-autodiff-and-backprop.md)）估算最小特征值是否显著为负，或向参数注入一次受控微扰：真极小盆地会在短暂抬升后迅速回落，严格鞍点则会滑进负曲率通道开启新一轮下降。

- **Q5：加 $`\ell_2`$ 正则（Weight Decay）到底是在防过拟合，还是在加速优化？**
  答：二者是同一机制的一体两面。统计上它等价于零均值高斯先验（MAP 估计）以压低方差；几何上它给海森加上 $`\gamma\mathbf{I}`$，强行赋予 $`\gamma`$-强凸性并大幅压缩条件数。正如第 4.4 节所示，过大的 $`\gamma`$ 会压扁真实信号权重引发欠拟合，必须在验证偏差与条件数之间权衡。

### 6.2 优化问题选型决策树与八项工程师自检清单

![优化问题选型三问：先判凸性与约束，再按曲率挑求解器](assets/08-convex-optimization-duality-and-curvature/fig-06.svg)

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 凸性判别 | 目标函数与全部约束是否构成凸集与凸函数 | 把非凸当全局最优，换初值结果大幅漂移 |
| 2 | 尺度曲率 | 输入特征是否标准化、是否存在强共线特征 | 条件数 $`\kappa > 10^4`$，梯度下降长期卡死 |
| 3 | 步长红线 | 学习率是否结合局部曲率严守 $`\eta < 2/L`$ | 损失先剧烈震荡随后迅速溢出为 NaN |
| 4 | 加速选型 | 病态凸问题是否优先启用动量、NAG 或 L-BFGS | 纯 GD 步数按 $`O(\kappa)`$ 线性膨胀 |
| 5 | 约束建模 | 硬约束是否走对偶/投影求解而非事后坐标裁剪 | 解落在边界次优点，偏离正交切点 |
| 6 | 对偶证书 | 凸约束问题是否核查 Slater 内点与对偶间隙 | 缺严格可行点致乘子发散或停机判据失灵 |
| 7 | 鞍点诊断 | 非凸损失长平台时是否排查负曲率或微扰验证 | 误把高维鞍点高地当收敛提前中止训练 |
| 8 | 正则权衡 | $`\ell_2`$ 系数是否兼顾条件数改善与验证偏差 | 正则过大加速收敛却导致明显欠拟合 |

---

## 延伸阅读

- **条件数与线性迭代地基**：[MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md) 深入展开了对称正定矩阵条件数、共轭梯度法与预处理。
- **线性规划松弛与容器装箱调度**：[MATH-26｜日常系统与算法工程｜反馈控制、时间序列与资源调度：EWMA、PID 阻尼、频域直觉与装箱优化](./26-feedback-control-timeseries-and-scheduling.md) 将本篇的约束优化与线性规划松弛应用到集群资源分配与多维容器装箱。
- **自动微分与梯度获取**：[MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md) 阐明了反向模式 AD 高效计算梯度与 Hessian-向量积的机制。
- **抽象不动点与压缩映射**：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) 将梯度线性收缩推广至一般完备度量空间与 Bellman 算子。
- **含噪梯度与现代优化器**：[MATH-10｜优化与随机逼近｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md) 接续本篇，展开 Robbins-Monro、AdamW 与矩阵正交化 Muon。
- **拉格朗日乘子在大模型中的复用**：[MATH-12｜现代AI架构与生成｜高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md) 与 [MATH-20｜决策与强化学习对齐｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md) 直接用拉格朗日约束优化推导 Chinchilla 算力配比与 KL 约束 RLHF 闭式策略。

---

## 参考文献

[1] Stephen Boyd and Lieven Vandenberghe. Convex Optimization (2004) [https://doi.org/10.1017/CBO9780511804441](https://doi.org/10.1017/CBO9780511804441)

[2] Yurii Nesterov. Lectures on Convex Optimization (2018) [https://doi.org/10.1007/978-3-319-91578-4](https://doi.org/10.1007/978-3-319-91578-4)

[3] Yu. E. Nesterov. A method of solving a convex programming problem with convergence rate O(1/k^2) (1983) [https://www.mathnet.ru/eng/dan46009](https://www.mathnet.ru/eng/dan46009)

[4] B. T. Polyak. Gradient methods for the minimisation of functionals (1963) [https://doi.org/10.1016/0041-5553%2863%2990382-3](https://doi.org/10.1016/0041-5553%2863%2990382-3)

[5] B. T. Polyak. Some methods of speeding up the convergence of iteration methods (1964) [https://doi.org/10.1016/0041-5553%2864%2990137-5](https://doi.org/10.1016/0041-5553%2864%2990137-5)

[6] William Karush. Minima of Functions of Several Variables with Inequalities as Side Conditions (2014) [https://doi.org/10.1007/978-3-0348-0439-4_10](https://doi.org/10.1007/978-3-0348-0439-4_10)

[7] H. W. Kuhn and A. W. Tucker. Nonlinear Programming (1951) [https://doi.org/10.1525/9780520411586-036](https://doi.org/10.1525/9780520411586-036)

[8] Morton Slater. Lagrange Multipliers Revisited (2014) [https://doi.org/10.1007/978-3-0348-0439-4_14](https://doi.org/10.1007/978-3-0348-0439-4_14)

[9] Corinna Cortes and Vladimir Vapnik. Support-Vector Networks (1995) [https://doi.org/10.1007/BF00994018](https://doi.org/10.1007/BF00994018)

[10] Yann N. Dauphin, Razvan Pascanu, Caglar Gulcehre, Kyunghyun Cho, Surya Ganguli, and Yoshua Bengio. Identifying and Attacking the Saddle Point Problem in High-Dimensional Non-Convex Optimization (2014) [https://arxiv.org/abs/1406.2572](https://arxiv.org/abs/1406.2572)

[11] Rong Ge, Furong Huang, Chi Jin, and Yang Yuan. Escaping From Saddle Points — Online Stochastic Gradient for Tensor Decomposition (2015) [https://arxiv.org/abs/1503.02101](https://arxiv.org/abs/1503.02101)

[12] Chi Jin, Rong Ge, Praneeth Netrapalli, Sham M. Kakade, and Michael I. Jordan. How to Escape Saddle Points Efficiently (2017) [https://arxiv.org/abs/1703.00887](https://arxiv.org/abs/1703.00887)

[13] Jason D. Lee, Max Simchowitz, Michael I. Jordan, and Benjamin Recht. Gradient Descent Converges to Minimizers (2016) [https://arxiv.org/abs/1602.04915](https://arxiv.org/abs/1602.04915)

[14] Sébastien Bubeck. Convex Optimization: Algorithms and Complexity (2015) [https://arxiv.org/abs/1405.4980](https://arxiv.org/abs/1405.4980)

[15] Arthur E. Hoerl and Robert W. Kennard. Ridge Regression: Biased Estimation for Nonorthogonal Problems (1970) [https://doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)

[16] Shiyu Zhao. Mathematical Foundations of Reinforcement Learning (2025) [https://doi.org/10.1007/978-981-97-3944-8](https://doi.org/10.1007/978-981-97-3944-8)

---

上一篇：[MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md) · [目录](./README.md) · 下一篇：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md)
