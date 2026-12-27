# MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解

> **一句话**：矩阵的本质是跨空间运动的线性算子；一切回归拟合都是向量向列空间的正交投影，一切稳态演化都受制于方阵的特征谱，而高维压缩、去噪与低秩微调都统一在奇异值分解 $`\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top`$ 之下。
>
> 🎯 **这篇解决什么问题**：
> - 为什么把矩阵背成「二维数组加点积规则」会在读论文和调模型时处处碰壁，切换成「基变换 + 线性算子」视角后公式立刻透明；
> - 为什么最小二乘正规方程 $`\mathbf{A}^\top \mathbf{A} \hat{\mathbf{x}} = \mathbf{A}^\top \mathbf{b}`$ 不用求导也能直接写出，以及为何显式计算 $`(\mathbf{A}^\top \mathbf{A})^{-1}`$ 往往是数值陷阱；
> - 为什么非对称矩阵的特征向量常常既不正交甚至不够用，却总能用 SVD 把任意形状矩阵拆成「正交旋转 → 按轴缩放 → 再正交旋转」；
> - 为什么 PageRank 几十轮稀疏乘法即可收敛、PCA 降维与 SVD 右奇异基严格等价、而 LoRA 用秩 8 双窄矩阵就能把 4096 维大模型权重更新压缩 256 倍且零推理延迟。
>
> 阅读路径与实证说明：第 1 章以三个工程困惑引出问题；第 2 章建立线性算子、四大基本子空间、正交投影与分解的形式化视角；第 3 章推导最小二乘、实对称谱定理、幂迭代、SVD 存在性与 Eckart-Young-Mirsky 定理，并打通 PCA 与 LoRA 的数学统一；第 4 章用纯 Python 标准库给出五组复算；第 5–6 章剖析 PageRank、Netflix Prize、LoRA 三大公开案例、遥测异常检测示意与直觉 Q&A。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（矩阵即算子与四大子空间）**：任意 $`m \times n`$ 矩阵把输入空间正交拆为行空间与零空间、把输出空间正交拆为列空间与左零空间，并在同为 $`r`$ 维的行空间与列空间间建立可逆双射 [[1]](https://math.mit.edu/~gs/linearalgebra/)。
- **结论 2（正交投影即最小二乘）**：超定方程 $`\mathbf{A}\mathbf{x}=\mathbf{b}`$ 无精确解时，使欧氏误差最小的充要条件是残差垂直于列空间，直接导出正规方程 $`\mathbf{A}^\top \mathbf{A}\hat{\mathbf{x}}=\mathbf{A}^\top\mathbf{b}`$ 与对称幂等投影阵 $`\mathbf{P}^2=\mathbf{P}`$ [[1]](https://math.mit.edu/~gs/linearalgebra/) [[5]](https://doi.org/10.1137/1.9781611971484)。
- **结论 3（谱定理与幂迭代收敛率）**：实对称矩阵必有完备标准正交特征基 [[2]](https://linear.axler.net/)；对正随机矩阵如 PageRank 的 Google 矩阵，Perron 定理锁定唯一正稳态，幂迭代误差按次大特征值模长 $`|\lambda_2|^k \le d^k`$ 几何衰减 [[11]](https://doi.org/10.1007/BF01449896) [[13]](https://doi.org/10.1515/9781400830329)。
- **结论 4（SVD 与最佳低秩近似）**：任何实矩阵皆存在 $`\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top`$，把单位球面拉成半轴为奇异值的超椭球 [[4]](https://doi.org/10.1137/1.9780898719574)；截断前 $`k`$ 项在所有秩不超 $`k`$ 的矩阵中同时使 Frobenius 与谱范数误差达理论下界 [[6]](https://doi.org/10.1007/BF02288367) [[7]](https://doi.org/10.1093/qmath/11.1.50)。
- **结论 5（PCA 与 LoRA 的低秩统一）**：中心化数据矩阵的 SVD 右奇异基与奇异值平方严格给出 PCA 主成分与方差 [[9]](https://doi.org/10.1080/14786440109462720) [[10]](https://doi.org/10.1037/h0071325)；LoRA 将低秩假设施加到冻结权重增量 $`\Delta\mathbf{W}=(\alpha/r)\mathbf{B}\mathbf{A}`$ 上，实现 $`d/(2r)`$ 倍参数压缩与部署零延迟合并 [[15]](https://arxiv.org/abs/2012.13255) [[16]](https://arxiv.org/abs/2106.09685)。

本篇开启全书「空间与算子（Space & Operator）」维度，从 [MATH-01](./01-discrete-logic-and-invariants.md) 与 [MATH-02](./02-formal-verification-and-proof-thinking.md) 的离散状态空间跨入连续向量空间，为 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) 条件数与图拉普拉斯、[MATH-07](./07-calculus-autodiff-and-backprop.md) 雅可比矩阵、[MATH-11](./11-transformer-attention-and-rope-geometry.md) 注意力投影与 RoPE 以及 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 贝尔曼方程矩阵解奠定统一语言。

![矩阵问题先判任务形态，再选投影、谱迭代或 SVD](assets/03-linear-algebra-operators-and-svd/fig-06.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 为何数组视角总在工程里受阻 | 算子视角、列空间、秩 | 回归拟合、网页排序、显存压缩 |
| 第 2 章 | 四大子空间如何划分，EVD 与 SVD 何别 | 正交补、投影阵、QR、SVD | 最小二乘几何、正交基存在边界 |
| 第 3 章 | 投影、谱迭代与截断 SVD 最优如何证明 | 正规方程、谱定理、Weyl 不等式 | 收敛率、PCA-SVD 等价、LoRA |
| 第 4 章 | 五组核心机制的精确数值如何复算 | 解析 2×2 SVD、消元、Jacobi | 单位圆椭圆、PageRank、能量曲线 |
| 第 5 章 | 特征谱与低秩如何驱动工业与 AI 系统 | Google 矩阵、潜因子、内在维度 | PageRank、Netflix Prize、LoRA |
| 第 6 章 | 高频直觉误区与上线评审查什么 | 特征值 vs 奇异值、求逆 vs QR | 八项线性代数工程自检表 |

---

## 第 1 章 · 动机与直觉：为什么把矩阵当二维数组会在工程里反复撞墙

多数程序员早年学线性代数时，留下的记忆往往是「行乘列点积」「按行展开行列式」「套公式求伴随矩阵」。这种机械记法在写普通代码时似乎够用，一旦涉足回归建模、搜索引擎、推荐系统或大模型微调，三个真实困惑就会迎面撞来。

### 1.1 动机算例一：方程远多于未知数时，为何「无解」才是常态

假设你压测一套 RPC 服务，测得 5 组负载与延迟样本：(1, 2.1)、(2, 3.9)、(3, 6.2)、(4, 8.1)、(5, 9.8)，想拟合直线 $`b \approx x_0 + x_1 t`$。写成 $`\mathbf{A}\mathbf{x}=\mathbf{b}`$，系数矩阵 5 行 2 列，观测向量落在五维空间里。噪声让 5 个点绝不可能严格共线，方程组在经典代数意义下无解。

若把矩阵当系数表，「无解」就是绝路；切换成几何视角，$`\mathbf{A}\mathbf{x}`$ 是两根列向量在五维空间张成的二维平面，观测向量悬在平面之外，我们要找平面上离它最近的投影点。点到平面的最短连线必垂直于平面——这一条几何直觉，直接撑起了最小二乘回归与信号滤波。

### 1.2 动机算例二：矩阵连乘几十轮后，为何系统会坍缩到单一稳态

在网页排序中，若把随机访客沿链接跳转的概率排成列随机矩阵 $`\mathbf{G}`$，每点一次链接分布向量就左乘一次 $`\mathbf{G}`$，点击 $`k`$ 次后分布变为 $`\mathbf{G}^k \boldsymbol{\pi}^{(0)}`$。同样地，深度神经网络的前向信号和反向梯度也在反复穿越线性权重矩阵。连乘之后究竟会发散、归零还是收敛到唯一稳态？要迭代多少轮误差才能跌破 $`10^{-6}`$？直接展开矩阵元素乘法毫无头绪，只有把初始状态拆到算子的特征方向上，复杂的连乘才瞬间退化为标量幂次 $`\lambda_i^k`$。

### 1.3 动机算例三：百亿参数模型微调，为何只改 0.39% 参数即可见效

Transformer 中一块 4096×4096 的投影权重就含 16,777,216 个参数；为十个垂直业务做全参数微调，意味着十套完整权重与庞大的 Adam 优化器状态。Hu 等人（2022）在 LoRA 中冻结主权重，只训练 4096×8 与 8×4096 两块窄矩阵表达增量 [[16]](https://arxiv.org/abs/2106.09685)，可训练参数降至 65,536（压缩 256 倍）却保住下游质量。背后依靠的正是奇异值分解与最佳低秩近似的几何红利：有结构的矩阵增量，绝大部分能量都挤在极少数主方向里。

---

## 第 2 章 · 形式化定义与几何视角：算子、四大子空间、投影与分解

### 2.1 向量空间、基变换与线性算子

实数域上的有限维向量空间由一组线性无关且能张成全空间的基所刻画，基的向量个数即空间维度 [[2]](https://linear.axler.net/)。映射 $`T: \mathbb{R}^n \to \mathbb{R}^m`$ 称为线性算子，当且仅当对任意向量与标量保持线性组合：

$$
T(\alpha \mathbf{x} + \beta \mathbf{y}) = \alpha T(\mathbf{x}) + \beta T(\mathbf{y})
$$

线性算子最关键的性质是「基定全局」：把 $`n`$ 个标准基向量的像竖着排成列，就唯一决定 $`m \times n`$ 矩阵 $`\mathbf{A} = [\mathbf{a}_1, \dots, \mathbf{a}_n]`$。矩阵乘法由此获得三种直观读法：

- **列组合视图**：$`\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j`$ 是用输入坐标线性组合矩阵各列；
- **算子复合视图**：$`\mathbf{B}\mathbf{A}`$ 表示先做算子 A 再做算子 B 的复合变换，因此满足结合律但一般不交换；
- **外积和视图**：$`\mathbf{B}\mathbf{A} = \sum_{k=1}^r \mathbf{b}_k \mathbf{a}_k^\top`$ 是 $`r`$ 个秩-1 外积矩阵的叠加，这正是截断 SVD 与 LoRA 的共同代数形态。

几何上，方阵行列式绝对值 $`|\det(\mathbf{A})|`$ 衡量体积缩放倍率，行列式为零意味着至少一个维度被压扁。同一个方阵算子更换到可逆新基 $`\mathbf{Q}`$ 后，矩阵按相似变换更新为 $`\tilde{\mathbf{A}} = \mathbf{Q}^{-1}\mathbf{A}\mathbf{Q}`$。线性代数几乎所有分解都指向同一个目标：**换到贴合算子的坐标系，把耦合的稠密矩阵变成彼此独立的对角或三角形式**。当新基标准正交（$`\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}`$）时，求逆退化为转置，且严格保持长度 $`\|\mathbf{Q}\mathbf{x}\|_2 = \|\mathbf{x}\|_2`$ 与夹角不变，只做刚体旋转或镜像，在浮点运算中绝不放大舍入误差 [[3]](https://doi.org/10.56021/9781421407944) [[4]](https://doi.org/10.1137/1.9780898719574)。

### 2.2 矩阵的秩与 Strang 四大基本子空间

任意秩为 $`r`$ 的 $`m \times n`$ 矩阵把输入与输出空间各切为两个互为正交补的子空间，即 Strang 总结的四大基本子空间 [[1]](https://math.mit.edu/~gs/linearalgebra/)：

1. **列空间** $`\mathcal{C}(\mathbf{A}) = \{\mathbf{A}\mathbf{x}\} \subseteq \mathbb{R}^m`$（维度 $`r`$）：所有可达输出，方程有精确解当且仅当目标落入其中。
2. **零空间** $`\mathcal{N}(\mathbf{A}) = \{\mathbf{x} : \mathbf{A}\mathbf{x}=\mathbf{0}\} \subseteq \mathbb{R}^n`$（维度 $`n-r`$）：被算子压扁为零的输入方向；解唯一当且仅当零空间仅含零向量（列满秩）。
3. **行空间** $`\mathcal{C}(\mathbf{A}^\top) \subseteq \mathbb{R}^n`$（维度 $`r`$）：由各行张成的有效输入子空间。
4. **左零空间** $`\mathcal{N}(\mathbf{A}^\top) = \{\mathbf{y} : \mathbf{A}^\top\mathbf{y}=\mathbf{0}\} \subseteq \mathbb{R}^m`$（维度 $`m-r`$）：与所有列都垂直的输出方向。

它们满足严格的正交直和分解：

$$
\mathbb{R}^n = \mathcal{C}(\mathbf{A}^\top) \oplus^{\perp} \mathcal{N}(\mathbf{A}), \qquad \mathbb{R}^m = \mathcal{C}(\mathbf{A}) \oplus^{\perp} \mathcal{N}(\mathbf{A}^\top)
$$

证明一步到位：$`\mathbf{A}\mathbf{x}=\mathbf{0}`$ 逐行展开就是「x 与矩阵每一行内积均为 0」，故零空间垂直于行空间；对转置矩阵同理得左零空间垂直于列空间。由此，矩阵 A 丢弃输入的零空间分量，在行空间与列空间间建立一一可逆双射；而落在列空间外的观测目标，则唯一拆为列空间投影分量与左零空间残差分量。

### 2.3 内积、正交投影矩阵与 QR 正交化

欧氏内积 $`\mathbf{u}^\top \mathbf{v}`$ 诱导长度 $`\|\mathbf{u}\|_2 = \sqrt{\mathbf{u}^\top \mathbf{u}}`$；两向量正交（$`\mathbf{u}^\top \mathbf{v}=0`$）时高维勾股定理 $`\|\mathbf{u}+\mathbf{v}\|_2^2 = \|\mathbf{u}\|_2^2 + \|\mathbf{v}\|_2^2`$ 成立。把目标向量垂直投到列空间上，对应投影矩阵 $`\mathbf{P}`$ 必然同时满足两条几何定律：再投影一次结果不变（幂等律 $`\mathbf{P}^2=\mathbf{P}`$）与沿垂线落影（对称性 $`\mathbf{P}^\top=\mathbf{P}`$）。

若已通过 Gram-Schmidt 或 Householder 反射求出列空间的列正交基 $`\mathbf{Q}`$（即经济型 QR 分解 $`\mathbf{A}=\mathbf{Q}\mathbf{R}`$，满足 $`\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}_n`$）[[3]](https://doi.org/10.56021/9781421407944)，投影公式立刻化简为免求逆的优雅形式：

$$
\mathbf{p} = \mathbf{Q}\mathbf{Q}^\top \mathbf{b}, \qquad \mathbf{P} = \mathbf{Q}\mathbf{Q}^\top
$$

![最小二乘解使残差向量严格正交于矩阵列空间](assets/03-linear-algebra-operators-and-svd/fig-02.svg)

图 fig-02 在 1:1 等比例平面中绘出了将目标 $`\mathbf{b}=(1, 3)^\top`$ 投影到 $`\mathbf{a}=(2, 1)^\top`$ 张成的直线上的几何关系：系数 $`\hat{x} = (\mathbf{a}^\top\mathbf{b})/(\mathbf{a}^\top\mathbf{a}) = 1`$，垂足 $`\mathbf{p}=(2, 1)^\top`$，残差 $`\mathbf{r}=(-1, 2)^\top`$ 与列空间严格成直角（$`\mathbf{a}^\top\mathbf{r}=0`$），且满足勾股恒等式 $`5 + 5 = 10 = \|\mathbf{b}\|_2^2`$。

### 2.4 特征谱 vs 奇异值：为何一般矩阵需要两组正交基

对 $`n \times n`$ 方阵，满足 $`\mathbf{A}\mathbf{q}=\lambda\mathbf{q}`$ 的非零向量与标量称为特征向量与特征值。当存在 $`n`$ 个线性无关特征向量时，特征分解 $`\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^{-1}`$ 把矩阵连乘解耦为 $`\mathbf{A}^k=\mathbf{Q}\boldsymbol{\Lambda}^k\mathbf{Q}^{-1}`$。但工程中特征分解有三重硬局限：

1. **仅限方阵**：评分表、特征表与跨维度神经网络层大多是长方形矩阵。
2. **非对称方阵特征基未必正交，甚至无法对角化**：如剪切缩放阵 $`\begin{bmatrix}2 & 1 \\ 0 & 1\end{bmatrix}`$ 的特征值为 2 和 1，两条特征向量夹角却达 135°；纯剪切阵 $`\begin{bmatrix}1 & 1 \\ 0 & 1\end{bmatrix}`$ 则根本缺一根特征向量。
3. **实矩阵可能只有复特征值**：90° 旋转矩阵在实平面上无不变直线，特征值为 $`\pm i`$。

奇异值分解（SVD）——由 Beltrami、Jordan、Sylvester 与 Schmidt 等人独立奠基 [[8]](https://doi.org/10.1137/1035134)——松绑了「输入输出共用同一组基」的苛刻约束，允许输入与输出空间各自选用标准正交基 $`\mathbf{V}`$ 与 $`\mathbf{U}`$：

$$
\mathbf{A}\mathbf{v}_i = \sigma_i \mathbf{u}_i \quad (i = 1, \dots, r), \qquad \mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

其中非负实数 $`\sigma_1 \ge \cdots \ge \sigma_r > 0`$ 为奇异值。几何上，任何矩阵动作都等价于三步串联：输入旋转 $`\mathbf{V}^\top`$ → 按奇异值独立缩放 $`\boldsymbol{\Sigma}`$ → 输出旋转 $`\mathbf{U}`$，从而将输入单位球面精确拉伸为输出空间的超椭球 [[4]](https://doi.org/10.1137/1.9780898719574)。

![非对称矩阵 A 把单位圆拉伸为半轴 σ₁、σ₂ 的正交椭圆](assets/03-linear-algebra-operators-and-svd/fig-01.svg)

图 fig-01 以非对称矩阵 $`\mathbf{A}=\begin{bmatrix}2 & 1 \\ 0 & 1\end{bmatrix}`$ 展示了这一几何过程：输入单位圆上倾角 31.72° 的正交右奇异基，经映射后恰好落在倾角 13.28° 的椭圆长短半轴上（$`\sigma_1 \approx 2.2882, \sigma_2 \approx 0.8740`$），在输出空间依然保持严格直角。

![特征分解、SVD、PCA 与 LoRA 同源，差异在作用空间](assets/03-linear-algebra-operators-and-svd/fig-05.svg)

图 fig-05 将 EVD、SVD、PCA 与 LoRA 排成统一谱系：SVD 是核心枢纽——对称半正定方阵时退化为正交特征分解，作用于中心化样本即得 PCA，把低秩外积和改为可训练双因子即得 LoRA。

---

## 第 3 章 · 核心定理推导：正交投影、谱定理、幂迭代与最佳低秩近似

### 3.1 定理 1（最小二乘正交投影定理与正规方程）

**定理 1**
设列满秩矩阵 $`\mathbf{A} \in \mathbb{R}^{m \times n}`$（$`m \ge n`$）与目标 $`\mathbf{b} \in \mathbb{R}^m`$。向量 $`\hat{\mathbf{x}}`$ 使平方误差 $`\|\mathbf{b}-\mathbf{A}\mathbf{x}\|_2^2`$ 达到全局唯一极小，当且仅当残差 $`\mathbf{r}=\mathbf{b}-\mathbf{A}\hat{\mathbf{x}}`$ 正交于列空间，即满足正规方程：

$$
\mathbf{A}^\top \mathbf{A} \hat{\mathbf{x}} = \mathbf{A}^\top \mathbf{b}
$$

**纯几何证明**
假设 $`\mathbf{A}^\top \mathbf{r} = \mathbf{0}`$。对任意候选解 $`\mathbf{x}`$，拆写误差为 $`\mathbf{b}-\mathbf{A}\mathbf{x} = \mathbf{r} + \mathbf{w}`$，其中 $`\mathbf{w} = \mathbf{A}(\hat{\mathbf{x}}-\mathbf{x}) \in \mathcal{C}(\mathbf{A})`$。由于 $`\mathbf{w}^\top\mathbf{r} = (\hat{\mathbf{x}}-\mathbf{x})^\top(\mathbf{A}^\top\mathbf{r}) = 0`$，由高维勾股定理立得：

$$
\|\mathbf{b} - \mathbf{A}\mathbf{x}\|_2^2 = \|\mathbf{r}\|_2^2 + \|\mathbf{w}\|_2^2 \ge \|\mathbf{r}\|_2^2
$$

等号成立当且仅当 $`\mathbf{w}=\mathbf{0}`$；由列满秩知零空间平凡，故 $`\mathbf{x}=\hat{\mathbf{x}}`$ 全局唯一。进一步，对任意非零向量 $`\mathbf{z}`$ 有 $`\mathbf{z}^\top\mathbf{A}^\top\mathbf{A}\mathbf{z} = \|\mathbf{A}\mathbf{z}\|_2^2 > 0`$，说明对称阵 $`\mathbf{A}^\top\mathbf{A}`$ 严格正定可逆，投影矩阵 $`\mathbf{P} = \mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top`$ 满足对称、幂等且迹等于自由度 $`\mathrm{tr}(\mathbf{P}) = \mathrm{tr}(\mathbf{I}_n) = n = \mathrm{rank}(\mathbf{A})`$。证毕。

工程求解时，将经济型 QR 分解 $`\mathbf{A}=\mathbf{Q}\mathbf{R}`$ 代入正规方程可消去 $`\mathbf{R}^\top`$，直接化为上三角回代 $`\mathbf{R}\hat{\mathbf{x}} = \mathbf{Q}^\top\mathbf{b}`$，从而绕开显式计算 $`\mathbf{A}^\top\mathbf{A}`$ 引发的条件数平方陷阱 [[4]](https://doi.org/10.1137/1.9780898719574) [[5]](https://doi.org/10.1137/1.9781611971484)。

### 3.2 定理 2（实对称矩阵谱定理与 Rayleigh 商）

**定理 2（实对称矩阵谱定理）**
任意实对称矩阵 $`\mathbf{S}=\mathbf{S}^\top \in \mathbb{R}^{n \times n}`$ 的所有特征值均为实数，不同特征值对应的特征向量正交，且存在正交矩阵 $`\mathbf{Q}`$ 与实对角阵 $`\boldsymbol{\Lambda}`$ 满足 [[2]](https://linear.axler.net/) [[3]](https://doi.org/10.56021/9781421407944)：

$$
\mathbf{S} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top = \sum_{i=1}^n \lambda_i \mathbf{q}_i \mathbf{q}_i^\top
$$

**证明**
1. **实谱性**：设复特征对 $`\mathbf{S}\mathbf{v}=\lambda\mathbf{v}`$（$`\mathbf{v}\neq\mathbf{0}`$）。利用实对称性 $`\mathbf{S}^*=\mathbf{S}`$，有 $`\lambda\|\mathbf{v}\|_2^2 = \mathbf{v}^*\mathbf{S}\mathbf{v} = (\mathbf{v}^*\mathbf{S}\mathbf{v})^* = \bar{\lambda}\|\mathbf{v}\|_2^2`$，故 $`\lambda=\bar{\lambda}\in\mathbb{R}`$，对应实齐次方程必有实特征向量。
2. **异谱正交性**：若 $`\lambda_i \neq \lambda_j`$，则 $`\lambda_i \mathbf{q}_i^\top\mathbf{q}_j = (\mathbf{S}\mathbf{q}_i)^\top\mathbf{q}_j = \mathbf{q}_i^\top\mathbf{S}\mathbf{q}_j = \lambda_j \mathbf{q}_i^\top\mathbf{q}_j`$，故 $`\mathbf{q}_i^\top\mathbf{q}_j = 0`$。
3. **正交补归纳**：取单位实特征向量 $`\mathbf{q}_1`$，其正交补 $`W = \mathrm{span}(\mathbf{q}_1)^\perp`$ 满足 $`\mathbf{q}_1^\top(\mathbf{S}\mathbf{w}) = \lambda_1\mathbf{q}_1^\top\mathbf{w} = 0`$，因而是 $`(n-1)`$ 维不变子空间且限制其上仍对称。按维数归纳即得完备标准正交特征基。证毕。

由此立得 Rayleigh 商变分原理：对特征值降序的实对称阵，任意非零向量写成 $`\mathbf{x}=\sum c_i\mathbf{q}_i`$，则

$$
R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{S}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \frac{\sum_{i=1}^n \lambda_i c_i^2}{\sum_{i=1}^n c_i^2} \in [\lambda_n, \lambda_1]
$$

极大值在主特征方向 $`\mathbf{q}_1`$ 处取到，极小值在 $`\mathbf{q}_n`$ 处取到；对称阵半正定当且仅当全部特征值非负。

### 3.3 定理 3（幂迭代收敛率与 Perron 唯一稳态）

大规模稀疏图无法承受 $`O(n^3)`$ 全谱分解，只求主特征方向时可采用幂迭代 $`\mathbf{v}^{(k+1)} = \mathbf{A}\mathbf{v}^{(k)} / \|\mathbf{A}\mathbf{v}^{(k)}\|`$。

**定理 3（幂迭代收敛定理）**
设可对角化方阵特征值满足严格主间隙 $`|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|`$，初值展开中主分量 $`c_1 \neq 0`$，则连乘展开为：

$$
\mathbf{A}^k \mathbf{v}^{(0)} = \lambda_1^k \left( c_1 \mathbf{q}_1 + \sum_{i=2}^n c_i \left(\frac{\lambda_i}{\lambda_1}\right)^k \mathbf{q}_i \right)
$$

归一化后方向误差按谱隙比率 $`|\lambda_2 / \lambda_1|^k`$ 几何衰减 [[3]](https://doi.org/10.56021/9781421407944)。

在 PageRank 中，原始网页链接阵存在无出链的悬挂节点和孤立子环，可能制造多个 $`\lambda=1`$ 或单位圆周期特征值。先把悬挂列替换为均匀向量恢复列随机阵 $`\mathbf{H}`$，再按 Brin 与 Page（1998）引入阻尼因子 $`d=0.85`$ 构造 Google 矩阵 [[12]](https://doi.org/10.1016/S0169-7552%2898%2900110-X)：

$$
\mathbf{G} = d\mathbf{H} + (1 - d)\frac{1}{n}\mathbf{1}\mathbf{1}^\top
$$

因每个元素严格大于零，Oskar Perron（1907）正矩阵定理保证主特征值 $`\lambda_1=1`$ 单重且稳态分布 $`\boldsymbol{\pi}^*`$ 唯一严格为正 [[11]](https://doi.org/10.1007/BF01449896)。Langville 与 Meyer（2006）进一步证明其余所有特征值按阻尼系数精确缩放为 $`d\mu_i`$，故必有 $`|\lambda_2(\mathbf{G})| \le d`$ [[13]](https://doi.org/10.1515/9781400830329)。阻尼因子 $`d=0.85`$ 在直觉上代表 15% 随机跳转概率，在数学上则直接把最坏收敛速率钉死在 $`0.85^k`$（50 轮误差即压低于 $`2.96 \times 10^{-4}`$），与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 压缩映射遥相呼应。

### 3.4 定理 4（SVD 存在性）与定理 5（Eckart-Young-Mirsky 最佳低秩近似定理）

**定理 4（SVD 存在定理）**
任意秩为 $`r`$ 的实矩阵 $`\mathbf{A} \in \mathbb{R}^{m \times n}`$ 均可分解为 $`\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top`$，其中 $`\mathbf{U}, \mathbf{V}`$ 正交，$`\boldsymbol{\Sigma}`$ 对角线上依次排列 $`\sigma_1 \ge \cdots \ge \sigma_r > 0`$ [[3]](https://doi.org/10.56021/9781421407944)。

**构造证明**
矩阵 $`\mathbf{S} = \mathbf{A}^\top\mathbf{A}`$ 实对称且半正定（$`\mathbf{x}^\top\mathbf{S}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|_2^2 \ge 0`$）。由定理 2 得标准正交特征基 $`\mathbf{v}_1, \dots, \mathbf{v}_n`$ 与非负特征值 $`\lambda_1 \ge \cdots \ge \lambda_r > 0 = \lambda_{r+1} = \cdots = \lambda_n`$。令 $`\sigma_i = \sqrt{\lambda_i}`$，对 $`i \le r`$ 定义 $`\mathbf{u}_i = \mathbf{A}\mathbf{v}_i / \sigma_i`$，验证内积：

$$
\mathbf{u}_i^\top \mathbf{u}_j = \frac{1}{\sigma_i\sigma_j}\mathbf{v}_i^\top(\mathbf{A}^\top\mathbf{A})\mathbf{v}_j = \frac{\lambda_j}{\sigma_i\sigma_j}\delta_{ij} = \delta_{ij}
$$

将其经 Gram-Schmidt 扩充为输出空间完整正交基 $`\mathbf{U}`$；对 $`i > r`$ 有 $`\|\mathbf{A}\mathbf{v}_i\|_2^2 = \lambda_i = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}`$。合并得 $`\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}`$，右乘 $`\mathbf{V}^\top`$ 证毕。

SVD 同时给出三份关键副产品：一是在四大基本子空间各自装上标准正交基（前 $`r`$ 与后 $`n-r`$ 列 $`\mathbf{v}_i`$ 对应行空间与零空间，前 $`r`$ 与后 $`m-r`$ 列 $`\mathbf{u}_i`$ 对应列空间与左零空间）；二是范数恒等式 $`\|\mathbf{A}\|_2 = \sigma_1`$ 与能量守恒 $`\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2`$；三是 Moore-Penrose 伪逆 $`\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top`$（非零奇异值取倒数），对任意超定、欠定或秩亏系统统一给出残差最小且自身范数最小的唯一解 $`\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}`$。

**定理 5（Eckart-Young-Mirsky 最佳低秩近似定理）**
记 $`p=\min(m,n)`$，截断秩-$`k`$ 矩阵为 $`\mathbf{A}_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^\top`$（$`k < r`$）。则对任意满足 $`\mathrm{rank}(\mathbf{B}) \le k`$ 的矩阵，同时成立谱范数最优界 [[7]](https://doi.org/10.1093/qmath/11.1.50) 与 Frobenius 范数最优界 [[6]](https://doi.org/10.1007/BF02288367)：

$$
\|\mathbf{A} - \mathbf{B}\|_2 \ge \|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}, \qquad \|\mathbf{A} - \mathbf{B}\|_F \ge \|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sum_{i=k+1}^p \sigma_i^2}
$$

**证明**
1. **谱范数下界**：因 $`\mathrm{rank}(\mathbf{B}) \le k`$，零空间维度 $`\dim\mathcal{N}(\mathbf{B}) \ge n-k`$；前 $`k+1`$ 个右奇异向量张成的子空间 $`W`$ 维度为 $`k+1`$。两者维数之和超过 $`n`$，必有公共单位向量 $`\mathbf{z} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i \in \mathcal{N}(\mathbf{B}) \cap W`$。由 $`\mathbf{B}\mathbf{z}=\mathbf{0}`$ 得：

$$
\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|(\mathbf{A}-\mathbf{B})\mathbf{z}\|_2^2 = \|\mathbf{A}\mathbf{z}\|_2^2 = \sum_{i=1}^{k+1} \sigma_i^2 c_i^2 \ge \sigma_{k+1}^2
$$

而 $`\|\mathbf{A}-\mathbf{A}_k\|_2 = \sigma_{k+1}`$ 精确取等。
2. **Frobenius 范数下界**：令 $`\mathbf{E}=\mathbf{A}-\mathbf{B}`$。对每个 $`i \in \{1,\dots,p-k\}`$，取 $`\mathcal{N}(\mathbf{B})`$、$`\mathbf{E}`$ 的后 $`n-i+1`$ 个右奇异向量子空间与 $`\mathbf{A}`$ 的前 $`i+k`$ 个右奇异向量子空间，三者余维之和为 $`k + (i-1) + (n-i-k) = n-1 < n`$，必存在公共单位向量 $`\mathbf{z}`$ 满足 Weyl 奇异值不等式 $`\sigma_{i+k}(\mathbf{A}) \le \|\mathbf{A}\mathbf{z}\|_2 = \|\mathbf{E}\mathbf{z}\|_2 \le \sigma_i(\mathbf{E})`$。两边平方并对 $`i=1,\dots,p-k`$ 求和：

$$
\|\mathbf{A}-\mathbf{B}\|_F^2 = \sum_{i=1}^p \sigma_i(\mathbf{E})^2 \ge \sum_{j=k+1}^p \sigma_j(\mathbf{A})^2 = \|\mathbf{A}-\mathbf{A}_k\|_F^2
$$

证毕。定义累积能量保留率 $`E(k) = \sum_{i=1}^k \sigma_i^2 / \sum_{i=1}^p \sigma_i^2`$，即可按奇异值衰减曲线精确裁定压缩秩。

### 3.5 从 SVD 到 PCA 与 LoRA 的数学统一

**1. PCA 即中心化样本矩阵的 SVD**
对 $`m \times d`$ 样本矩阵按列减均值得到中心化矩阵 $`\mathbf{X}_c`$。Hotelling（1933）最大化投影方差 $`\mathbf{w}^\top\mathbf{C}\mathbf{w}`$（协方差阵 $`\mathbf{C} = \frac{1}{m-1}\mathbf{X}_c^\top\mathbf{X}_c`$）[[10]](https://doi.org/10.1037/h0071325)；Pearson（1901）最小化点到子空间的正交重构平方误差 [[9]](https://doi.org/10.1080/14786440109462720)。代入 $`\mathbf{X}_c = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top`$ 后两者立刻合流：

$$
\mathbf{C} = \frac{1}{m-1}\mathbf{X}_c^\top\mathbf{X}_c = \mathbf{V}\left(\frac{1}{m-1}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\right)\mathbf{V}^\top
$$

协方差特征向量正是右奇异基 $`\mathbf{V}`$，特征值正是 $`\sigma_i^2/(m-1)`$；由定理 5，保留前 $`k`$ 个主成分同时最优。实际库直接对中心化矩阵做 SVD 而不显式算协方差，同样是为了避开条件数平方。

**2. LoRA：把低秩假设从数据表迁到权重增量**
Aghajanyan 等人（2021）发现预训练语言模型微调的有效内在维度极低 [[15]](https://arxiv.org/abs/2012.13255)。Hu 等人（2022）据此在训练期直接将权重增量参数化为低秩双因子 [[16]](https://arxiv.org/abs/2106.09685)：

$$
\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}, \qquad \mathbf{B} \in \mathbb{R}^{d_{\text{out}} \times r},\; \mathbf{A} \in \mathbb{R}^{r \times d_{\text{in}}}
$$

缩放常数 $`\alpha/r`$ 稳定不同秩下的更新量级；初始化取 A 高斯随机、B 全零，保证第 0 步增量为零且首步对 B 有非零梯度；部署前合并为单矩阵 $`\mathbf{W}' = \mathbf{W}_0 + (\alpha/r)\mathbf{B}\mathbf{A}`$，实现零额外推理延迟。

![秩 8 低秩分解把 4096 维权重更新压缩 256 倍](assets/03-linear-algebra-operators-and-svd/fig-04.svg)

图 fig-04 标出了 $`d=4096, r=8`$ 时的维度对照：冻结主权重 16,777,216 参数，双窄矩阵各 32,768 参数，压缩比严格为 $`d/(2r) = 256\times`$。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下五组实验全部使用零第三方依赖的 Python 标准库（高斯消元、实对称 Jacobi 正交旋转特征解与幂迭代）完成精确复算。

### 4.1 实验一：2×2 非对称矩阵解析 SVD 与单位圆椭圆验算

对非对称阵 $`\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix}`$，对称阵 $`\mathbf{A}^\top\mathbf{A} = \begin{bmatrix} 4 & 2 \\ 2 & 2 \end{bmatrix}`$ 的特征值为 $`3 \pm \sqrt{5}`$。核心验算片段如下：

```python
import math

lam1, lam2 = 3.0 + math.sqrt(5.0), 3.0 - math.sqrt(5.0)
s1, s2 = math.sqrt(lam1), math.sqrt(lam2)
v1_raw = [2.0, lam1 - 4.0]
n1 = math.hypot(*v1_raw)
v1 = [v1_raw[0] / n1, v1_raw[1] / n1]
v2 = [-v1[1], v1[0]]
av1 = [2.0 * v1[0] + v1[1], v1[1]]
av2 = [2.0 * v2[0] + v2[1], v2[1]]
u1, u2 = [x / s1 for x in av1], [x / s2 for x in av2]
```

在单位圆均匀采样 720 点验证椭圆方程 $`(\mathbf{u}_1^\top\mathbf{y}/\sigma_1)^2 + (\mathbf{u}_2^\top\mathbf{y}/\sigma_2)^2 = 1`$，结果汇总如下：

| 检验量 | 理论解析值 | 脚本实测结果 | 数学意义 |
|---|---|---|---|
| 主奇异值 $`\sigma_1, \sigma_2`$ | $`\sqrt{3\pm\sqrt{5}}`$ | 2.288246, 0.874032 | 椭圆长短半轴长 |
| 奇异值乘积与平方和 | $`\lvert\det\rvert=2,\; \lVert\mathbf{A}\rVert_F^2=6`$ | 2.000000, 6.000000 | 面积与总能量守恒 |
| 右奇异向量 $`\mathbf{v}_1`$ 倾角 | 黄金角 $`\arctan(\phi^{-1})`$ | 31.72° (0.8507, 0.5257) | 最大拉伸输入方向 |
| 左奇异向量 $`\mathbf{u}_1`$ 倾角 | — | 13.28° (0.9732, 0.2298) | 输出椭圆长轴朝向 |
| 自身特征向量夹角 | $`\arccos(-1/\sqrt{2})`$ | 135.0°（非正交） | 凸显 SVD 正交优势 |
| 重构误差与 720 点椭圆偏差 | 0, 0 | $`5.09 \times 10^{-16}`$, $`8.88 \times 10^{-16}`$ | 双精度机器零误差 |

### 4.2 实验二：最小二乘正交投影与正规方程精度实测

二维单线投影（$`\mathbf{a}=(2,1)^\top, \mathbf{b}=(1,3)^\top`$）求得精确解 $`\hat{x}=1.0000`$、$`\mathbf{p}=(2,1)^\top`$、$`\mathbf{r}=(-1,2)^\top`$，内积严格为 0，勾股平方和 5 + 5 = 10 零误差。

对第 1.1 节 5×2 超定线性回归算例求解正规方程（$`\mathbf{A}^\top\mathbf{A} = \begin{bmatrix}5 & 15 \\ 15 & 55\end{bmatrix}`$，$`\mathbf{A}^\top\mathbf{b} = (30.1, 109.9)^\top`$）：

- **最优系数与全局最优性**：截距 0.1400、斜率 1.9600，最小残差范数 0.303315，严格低于 500 组随机扰动解；
- **正交与勾股断言**：$`\|\mathbf{A}^\top\mathbf{r}\|_2 = 5.49 \times 10^{-15}`$，勾股分解误差 $`2.84 \times 10^{-14}`$；
- **投影矩阵三不变量**：幂等误差 $`7.20 \times 10^{-16}`$，对称误差 $`6.33 \times 10^{-16}`$，迹精确等于 2.0000（即矩阵秩）。

### 4.3 实验三：4 节点有向图 PageRank 幂迭代收敛曲线

构造 4 节点图：`0 (Home) -> 1, 2`、`1 (Docs) -> 2`、`2 (Blog) -> 0`、`3 (API) -> 0, 1, 2`（节点 3 无入链）。按 $`d=0.85`$ 建 Google 矩阵，节点 0、1、2 子块的特征多项式 $`\lambda^3 - 0.5\lambda - 0.5 = (\lambda-1)(\lambda^2+\lambda+0.5)`$ 给出非主特征值模长 $`1/\sqrt{2}`$，故理论渐近收敛率 $`|\lambda_2(\mathbf{G})| = 0.85/\sqrt{2} \approx 0.601041`$。精确稳态为 (0.373248, 0.206755, 0.382497, 0.037500)（残差 $`1.04 \times 10^{-16}`$），均匀初值幂迭代结果如下：

| 轮数 $`k`$ | $`\ell_1`$ 误差 $`\lVert\boldsymbol{\pi}^{(k)}-\boldsymbol{\pi}^*\rVert_1`$ | 四节点权重 $`(\pi_0, \pi_1, \pi_2, \pi_3)`$ | 观察 |
|---|---|---|---|
| 0 | $`5.1149 \times 10^{-1}`$ | (0.2500, 0.2500, 0.2500, 0.2500) | 均匀初值 |
| 1 | $`1.0483 \times 10^{-1}`$ | (0.3208, 0.2146, 0.4271, 0.0375) | 无入链节点 3 一步落至保底 0.0375 |
| 5 | $`1.3680 \times 10^{-2}`$ | (0.3801, 0.2057, 0.3767, 0.0375) | 5 轮即确立最终排序 2 > 0 > 1 > 3 |
| 10 | $`1.2909 \times 10^{-3}`$ | (0.3739, 0.2064, 0.3822, 0.0375) | 误差跌破千分之一 |
| 20 | $`4.6681 \times 10^{-6}`$ | (0.3732, 0.2068, 0.3825, 0.0375) | 四位有效小数锁定 |
| 30 | $`4.8861 \times 10^{-8}`$ | (0.3732, 0.2068, 0.3825, 0.0375) | 误差低于 $`10^{-7}`$ |
| 40 | $`1.7669 \times 10^{-10}`$ | (0.3732, 0.2068, 0.3825, 0.0375) | 十位有效精度 |

测算第 10 至 30 轮的平均单步收缩率恰好为 0.601041，与解析预测六位吻合；改从集中初值 (1, 0, 0, 0) 迭代 50 轮后与稳态偏差仅 $`6.96 \times 10^{-12}`$，验证了 Perron 唯一稳态与初值无关。

### 4.4 实验四：8×8 矩阵截断 SVD 能量、Eckart-Young-Mirsky 与 PCA 等价性

构造由 2 阶主潜因子、1 阶弱因子与高斯噪声叠加的 8×8 矩阵（总能量 390.9569），以纯 Python Jacobi 求解器算出完整 SVD（重构误差 $`1.91 \times 10^{-14}`$）：

![前两阶奇异值捕获 97.8% 能量，截断误差达最优下界](assets/03-linear-algebra-operators-and-svd/fig-03.svg)

| 保留秩 $`r`$ | 奇异值 $`\sigma_r`$ | 累积保留能量 $`E(r)`$ | Frobenius 误差 | 谱误差（$`=\sigma_{r+1}`$） |
|---|---|---|---|---|
| 1 | 18.0549 | 83.38% | 8.0608 | 7.5027 |
| 2 | 7.5027 | 97.78% | 2.9473 | 2.5617 |
| 3 | 2.5617 | 99.46% | 1.4575 | 1.1595 |
| 4 | 1.1595 | 99.80% | 0.8831 | 0.6670 |
| 5 | 0.6670 | 99.91% | 0.5788 | 0.5274 |
| 6 | 0.5274 | 99.99% | 0.2385 | 0.2190 |
| 7 | 0.2190 | 100.00% | 0.0944 | 0.0944 |
| 8 | 0.0944 | 100.00% | 0.0000 | 0.0000 |

每阶误差均与定理 5 解析界吻合（误差低于 $`10^{-11}`$）；在 $`r=2`$ 处对比 200 次随机正交秩-2 投影，随机最好误差高达 9.3002，远逊于 SVD 的 2.9473。在 20×4 合成样本集上，协方差特征分解给出特征值 5.5488、1.2441、0.0230、0.0033，与中心化 SVD 的 $`\sigma_i^2/19`$ 最大差值仅 $`1.78 \times 10^{-15}`$，方向对齐偏差仅 $`4.44 \times 10^{-16}`$。

### 4.5 实验五：LoRA 压缩比与零延迟合并验算

对 4096×4096（16,777,216 参数）投影矩阵，不同秩 $`r`$ 的参数压缩对照如下：

| 秩 $`r`$ | LoRA 可训练参数（$`2dr`$） | 占比 | 压缩倍率 $`d/(2r)`$ |
|---|---|---|---|
| 1 | 8,192 | 0.0488% | 2,048.0× |
| 4 | 32,768 | 0.1953% | 512.0× |
| 8 | 65,536 | 0.3906% | 256.0× |
| 16 | 131,072 | 0.7812% | 128.0× |
| 32 | 262,144 | 1.5625% | 64.0× |
| 64 | 524,288 | 3.1250% | 32.0× |

按 GPT-3 175B 架构（96 层、隐藏维 12288）仅在每层 $`\mathbf{W}_q, \mathbf{W}_v`$ 挂接 $`r=4`$ 适配器，总可训练参数为 $`96 \times 2 \times (2 \times 12288 \times 4) = 18,874,368`$，相对 175B 全参压缩 9,271.8×，与 Hu 等人报告的约万倍量级一致 [[16]](https://arxiv.org/abs/2106.09685)。16 维矩阵测试确认 B 全零初始化时增量偏差严格为 0.0，权重合并后单矩阵输出与双分支输出偏差仅 $`6.48 \times 10^{-16}`$。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】PageRank：把全网超链接化为超大规模主特征向量

1998 年，Sergey Brin 与 Lawrence Page 在 WWW7 论文中披露 Google 原型，将网页权威度定义为全局线性不动点——即超大规模列随机矩阵主特征值 1 对应的主特征向量 [[12]](https://doi.org/10.1016/S0169-7552%2898%2900110-X)。工业界放弃直接求逆而选用「幂迭代 + $`d=0.85`$ 阻尼因子」，源于三条线性代数硬约束：其一，千万至十亿级网页链接矩阵极度稀疏，直接求逆会填成装不进内存的稠密阵，幂迭代每轮只需一次线性边数级稀疏矩阵-向量乘；其二，补齐悬挂列并叠加 15% 全局随机跳转后矩阵元素严格为正，由 Perron 定理保证稳态唯一且全正 [[11]](https://doi.org/10.1007/BF01449896) [[13]](https://doi.org/10.1515/9781400830329)；其三，$`|\lambda_2(\mathbf{G})| \le 0.85`$ 将全网收敛锁在数十轮内，同时避免 $`d`$ 逼近 1 时排名对微小链接抖动过度敏感。

### 5.2 【公开案例】Netflix Prize：从经典 SVD 到带偏置的稀疏潜因子分解

2006–2009 年 Netflix Prize 公开了逾 1 亿条 1–5 星评分、覆盖约 1.7 万部电影的稀疏评分矩阵。Yehuda Koren、Robert Bell 与 Chris Volinsky（2009）总结道，低秩矩阵分解在精度与可扩展性上全面超越传统近邻协同过滤 [[14]](https://doi.org/10.1109/MC.2009.263)。

因为超 98% 的用户-电影评分缺失，直接补零跑经典 SVD 会把「未看过」扭曲为差评并摧毁稀疏性。Koren 等人保留低秩内积骨架，加入全局均值与用户/物品偏置 $`\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{q}_i^\top \mathbf{p}_u`$，仅在**已观测评分集合** $`\mathcal{K}`$ 上做带正则最小化：

$$
\min_{\mathbf{p}_*, \mathbf{q}_*, b_*} \sum_{(u, i) \in \mathcal{K}} \bigl(r_{ui} - \mu - b_u - b_i - \mathbf{q}_i^\top \mathbf{p}_u\bigr)^2 + \lambda \bigl(\|\mathbf{p}_u\|_2^2 + \|\mathbf{q}_i\|_2^2 + b_u^2 + b_i^2\bigr)
$$

该目标可用 SGD 或交替最小二乘（ALS）求解（每轮固定一方即退化为第 3.1 节的可并行岭回归投影）。论文报告的 Netflix 测试集 RMSE 显示：基础矩阵分解（潜维 40–200）约 0.910–0.899；叠加偏置（潜维 50–200）降至约 0.898–0.892；再融合隐式反馈（潜维 50–500）降至约 0.890–0.884，成为夺冠集成的核心支柱 [[14]](https://doi.org/10.1109/MC.2009.263)。

### 5.3 【公开案例】LoRA：用低秩增量算子重塑大模型微调

Aghajanyan 等人（2021）在 ACL 2021 实证发现预训练语言模型微调的内在维度极低：在 RoBERTa 上仅优化 200 个随机投影参数，即可在 MRPC 任务上达到全量微调 90% 的表现，且模型越大、预训练越充分，内在维度反而越低 [[15]](https://arxiv.org/abs/2012.13255)。

基于这一洞察，Hu 等人（2022）在 ICLR 2022 提出 LoRA，冻结预训练权重并注入低秩适配器 $`\Delta\mathbf{W}=(\alpha/r)\mathbf{B}\mathbf{A}`$ [[16]](https://arxiv.org/abs/2106.09685)。与使用 Adam 全参微调 GPT-3 175B 相比，LoRA 将可训练参数缩减约 10,000 倍、GPU 显存需求降低约 3 倍，在 RoBERTa、DeBERTa、GPT-2 与 GPT-3 上取得持平或更优质量，并经权重合并实现零额外推理延迟。论文的奇异子空间分析进一步表明，秩 4 或秩 8 学出的主奇异方向与秩 64 高度重合，且增量精准放大了预训练权重中原本较弱、却对下游任务关键的方向。

### 5.4 【示意】云服务多维遥测指标的 PCA 正交残差异常检测

以下为按机制构造的示意算例。设想高吞吐网关集群每分钟采集 8 项耦合指标（QPS、CPU、内存、P50/P99 延迟、连接池、磁盘写与 5xx 率）。正常流量潮汐下，中心化指标矩阵的奇异值谱像第 4.4 节一样陡降，前 2 个右奇异向量即可捕获超 97% 正常方差。

监控引擎不给 8 项指标硬写静态阈值，而是构建正常子空间投影阵 $`\mathbf{P}_2 = \mathbf{V}_2\mathbf{V}_2^\top`$，把每分钟新抵达的中心化指标拆为正常投影 $`\mathbf{P}_2\mathbf{x}_t`$ 与正交残差 $`\mathbf{r}_t = (\mathbf{I}-\mathbf{P}_2)\mathbf{x}_t`$。大促流量整体翻倍时，向量沿正常平面伸长，残差范数平稳不误报；一旦节点出现连接泄漏或慢查询，指标打破正常线性比例关系并戳出二维平面，残差范数迅速越界触发精准告警。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：特征值和奇异值究竟是什么关系，何时二者相等？**

特征值刻画方阵在同一空间里的自不变伸缩（可正可负甚至为复数，非对称时特征基不正交）；奇异值刻画任意矩阵把单位球面拉成椭球的半轴长（恒为非负实数，输入输出基各自严格正交）。只有当矩阵是**对称半正定方阵**（如协方差阵或 $`\mathbf{A}^\top\mathbf{A}`$）时两者逐一相等；对称但不半正定时满足 $`\sigma_i = |\lambda_i|`$；一般非对称阵如第 4.1 节算例，特征值 2 和 1 与奇异值 2.2882 和 0.8740 截然不同（恒有 $`|\lambda_{\max}| \le \sigma_1`$）。

**Q2：正规方程已有闭式解 $`(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top\mathbf{b}`$，为何数值库警告不要直接这样算？**

两重风险叠加：一是显式求逆比直接消元慢且舍入误差更大；二是构造 $`\mathbf{A}^\top\mathbf{A}`$ 会把所有奇异值平方，条件数从 $`\kappa(\mathbf{A})`$ 放大成 $`\kappa(\mathbf{A})^2`$ [[4]](https://doi.org/10.1137/1.9780898719574) [[5]](https://doi.org/10.1137/1.9781611971484)。若共线性特征使 $`\kappa(\mathbf{A})=10^8`$，双精度下直接 QR/SVD 仍能保留约 8 位有效精度，一旦平方至 $`10^{16}`$ 就会彻底淹没小奇异值信息。

**Q3：做 PCA 降维前忘了按列减去均值（中心化），会发生什么？**

不去均值直接对原始矩阵做 SVD，第一右奇异向量会指向「原点到数据质心的平均方向」，而非「数据云内部伸展最宽的方差方向」。只要某列带有大常数偏移（如毫秒时间戳），第一主成分就会被常量均值垄断，扭曲后续全部方差方向；跨量纲特征还应先做方差标准化。

**Q4：LoRA 为何必须一侧高斯随机、一侧全零初始化？**

若两侧全零，前向输出与两边的链式梯度均为零，参数永远死锁在零点（详 [MATH-07](./07-calculus-autodiff-and-backprop.md)）；若两侧全随机，第 0 步就会给预训练主权重叠加不可控噪声破坏表征。仅令 B 全零、A 高斯随机，同时满足起点零扰动与第一步对 B 非零梯度 [[16]](https://arxiv.org/abs/2106.09685)。

**Q5：低秩压缩是否对所有高维矩阵都有效，边界在哪里？**

有效的前提是奇异值谱明显衰减。对奇异值平坦的满秩矩阵——如单位矩阵、高斯白噪声矩阵、密码学哈希或熵编码密文——砍掉任意比例奇异值都会按比例损失有效能量，定理 5 反过来证明不存在保真低秩方案。因此大模型不能把预训练主权重粗暴压成极低秩，只能对单一任务的微调增量或冗余键值缓存施加低秩约束（见 [MATH-11](./11-transformer-attention-and-rope-geometry.md)）。

### 6.2 工程师线性代数自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 维度与空间语义 | 矩阵行列各对应哪两个空间，输入输出轴是否一致 | 转置错位、隐式广播算错轴 |
| 2 | 秩与共线性 | 特征矩阵是否列满秩，是否存在完全或近乎共线列 | 正规方程奇异、权重剧烈抖动 |
| 3 | 避免显式求逆 | 代码里是否把解方程写成显式 `inv(A)` 或 `inv(A.T @ A)` | 病态系统精度坍塌、算力浪费 |
| 4 | 对称性核验 | 调实特征分解前是否确认对称；非对称阵莫假设实正交基 | 冒出复特征值或特征基失正交 |
| 5 | 幂迭代前提 | 求稳态前是否确认主谱隙 $`\lvert\lambda_2/\lambda_1\rvert<1`$ 并修补悬挂节点 | 周期震荡或概率质量泄漏归零 |
| 6 | PCA 预处理 | 做 PCA 前是否按列去均值；跨量纲列是否标准化方差 | 第一主成分被大均值列垄断 |
| 7 | 低秩能量审计 | 截断 SVD 或选 LoRA 秩前是否看过奇异值衰减与能量曲线 | 秩过小欠拟合、过大浪费显存 |
| 8 | 初始化与合并 | 低秩适配是否单侧零初始化；上线前是否合并进主权重 | 训练初期发散或线上徒增延迟 |

---

## 延伸阅读

- **条件数、迭代求解器与图拉普拉斯**：[MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md) 承接本篇条件数平方与稀疏乘法伏笔，深入 Hilbert 病态系统、QR/Cholesky、共轭梯度法与图谱聚类。
- **局部线性算子与大模型架构**：[MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md) 将线性算子推广到雅可比矩阵；[MATH-11｜现代AI架构与生成｜注意力机制与 Transformer 几何：核视角、Softmax 温度、RoPE 与低秩 KV](./11-transformer-attention-and-rope-geometry.md) 将正交旋转群与低秩投影落到 RoPE 与 DeepSeek MLA。
- **谱半径与压缩映射的统一**：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) 将把 PageRank 阻尼因子背后的收敛机制纳入完备度量空间与 Banach 不动点定理的统一证明。

---

## 参考文献

[1] Gilbert Strang. Introduction to Linear Algebra, 6th ed. (2023) [https://math.mit.edu/~gs/linearalgebra/](https://math.mit.edu/~gs/linearalgebra/)

[2] Sheldon Axler. Linear Algebra Done Right, 4th ed. (2024) [https://linear.axler.net/](https://linear.axler.net/)

[3] Gene H. Golub and Charles F. Van Loan. Matrix Computations, 4th ed. (2013) [https://doi.org/10.56021/9781421407944](https://doi.org/10.56021/9781421407944)

[4] Lloyd N. Trefethen and David Bau III. Numerical Linear Algebra (1997) [https://doi.org/10.1137/1.9780898719574](https://doi.org/10.1137/1.9780898719574)

[5] Åke Björck. Numerical Methods for Least Squares Problems (1996) [https://doi.org/10.1137/1.9781611971484](https://doi.org/10.1137/1.9781611971484)

[6] Carl Eckart and Gale Young. The Approximation of One Matrix by Another of Lower Rank (1936) [https://doi.org/10.1007/BF02288367](https://doi.org/10.1007/BF02288367)

[7] Leon Mirsky. Symmetric Gauge Functions and Unitarily Invariant Norms (1960) [https://doi.org/10.1093/qmath/11.1.50](https://doi.org/10.1093/qmath/11.1.50)

[8] G. W. Stewart. On the Early History of the Singular Value Decomposition (1993) [https://doi.org/10.1137/1035134](https://doi.org/10.1137/1035134)

[9] Karl Pearson. On Lines and Planes of Closest Fit to Systems of Points in Space (1901) [https://doi.org/10.1080/14786440109462720](https://doi.org/10.1080/14786440109462720)

[10] Harold Hotelling. Analysis of a Complex of Statistical Variables into Principal Components (1933) [https://doi.org/10.1037/h0071325](https://doi.org/10.1037/h0071325)

[11] Oskar Perron. Zur Theorie der Matrices (1907) [https://doi.org/10.1007/BF01449896](https://doi.org/10.1007/BF01449896)

[12] Sergey Brin and Lawrence Page. The Anatomy of a Large-Scale Hypertextual Web Search Engine (1998) [https://doi.org/10.1016/S0169-7552%2898%2900110-X](https://doi.org/10.1016/S0169-7552%2898%2900110-X)

[13] Amy N. Langville and Carl D. Meyer. Google's PageRank and Beyond: The Science of Search Engine Rankings (2006) [https://doi.org/10.1515/9781400830329](https://doi.org/10.1515/9781400830329)

[14] Yehuda Koren, Robert M. Bell, and Chris Volinsky. Matrix Factorization Techniques for Recommender Systems (2009) [https://doi.org/10.1109/MC.2009.263](https://doi.org/10.1109/MC.2009.263)

[15] Armen Aghajanyan, Luke Zettlemoyer, and Sonal Gupta. Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning (2021) [https://arxiv.org/abs/2012.13255](https://arxiv.org/abs/2012.13255)

[16] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-Rank Adaptation of Large Language Models (2022) [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)

---

上一篇：[MATH-02｜工程数学底座｜形式化证明与类型系统：从 Curry-Howard 同构到 TLA+ 与 Lean](./02-formal-verification-and-proof-thinking.md) · [目录](./README.md) · 下一篇：[MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md)
