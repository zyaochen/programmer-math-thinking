# MATH-10｜优化与随机逼近｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon

> **一句话**：现代优化器七十余年的演进，可拆为两条正交主线——用 Robbins-Monro 与 Dvoretzky 随机逼近守住含噪迭代的收敛边界，再按参数张量的几何形态为梯度匹配对偶范数（从欧氏 $`\ell_2`$ 到对角 $`\ell_\infty`$ 再到 2D 矩阵谱范数）。
>
> 🎯 **这篇解决什么问题**：
> - 为什么含噪梯度下常数学习率永远停在最优点附近震荡，而 $`1/k^2`$ 快速衰减反而把迭代提前冻死在真解之外；
> - 为什么条件数 50 的二维二次碗就能让纯 SGD 走出锯齿折线，而 Polyak 动量与 Nesterov 前瞻步长能将步数直接减半以上；
> - 为什么对 Adam 直接加 L2 正则会让大梯度与小梯度参数的实际衰减率相差数十倍，而 AdamW 只靠解耦一行就修平；
> - 为什么 Muon 只存一份动量、跑 5 步五次 Newton-Schulz 矩阵乘就能提升大模型训练算效，却必须把 Embedding 与输出头留给 AdamW。
>
> 阅读路径与实证说明：第 1 章从增量求均值与三条工程困惑切入；第 2–3 章建立含噪求根、批噪声、模块化对偶与五大核心推导；第 4 章用纯 Python 标准库给出五组数值实证；第 5–6 章剖析公开案例、混合优化器示意与直觉 Q&A。所有数值均经脚本复算，文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（随机逼近双条件）**：Robbins 与 Monro（1951）证明 [[1]](https://doi.org/10.1214/aoms/1177729586)，含噪求根 $`g(w)=0`$ 几乎必然收敛的步长充要骨架是 $`\sum a_k = \infty`$ 且 $`\sum a_k^2 < \infty`$；缺前者会提前冻结，缺后者则永久滞留在稳态噪声球内。
- **结论 2（Dvoretzky 统一框架）**：Dvoretzky（1956）定理 [[2]](https://projecteuclid.org/euclid.bsmsp/1200501645) 将增量求均值、Robbins-Monro、SGD 以及强化学习时序差分（TD）统一到递归 $`\Delta_{k+1} = (1-\alpha_k)\Delta_k + \beta_k\eta_k`$ 之下 [[3]](https://doi.org/10.1007/978-981-97-3944-8)。
- **结论 3（曲率瓶颈与惯性加速）**：高条件数 $`\kappa = L/\mu`$ 将纯梯度下降收敛率锁在 $`(\kappa-1)/(\kappa+1)`$；Polyak 重球 [[5]](https://doi.org/10.1016/0041-5553%2864%2990137-5) 与 Nesterov 前瞻 [[6]](https://proceedings.mlr.press/v28/sutskever13.html) 通过抵消陡壁交替震荡，把速率改善至 $`(\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)`$。
- **结论 4（自适应预条件与解耦衰减）**：Adam [[9]](https://arxiv.org/abs/1412.6980) 借一二阶指数平均与偏差修正实现对角缩放不变性，但短期二阶矩遗忘存在非收敛反例 [[10]](https://arxiv.org/abs/1904.09237)，且 L2 正则会被分母扭曲；AdamW 解耦权重衰减，恢复跨坐标均匀收缩 [[11]](https://arxiv.org/abs/1711.05101)。
- **结论 5（谱范数与 Muon）**：按模块化对偶视角 [[13]](https://arxiv.org/abs/2409.20325) [[14]](https://arxiv.org/abs/2410.21265)，SGD 对应 $`\ell_2`$ 球，无动量 Adam 逼近 $`\ell_\infty`$ 立方体。
  - Muon [[15]](https://kellerjordan.github.io/posts/muon/) 对 2D 动量矩阵做 5 步五次 Newton-Schulz 迭代近似极分解 $`\mathbf{U}\mathbf{V}^\top`$；补齐权重衰减与更新尺度对齐后，在万亿 token MoE 训练中取得约两倍计算最优效率 [[16]](https://arxiv.org/abs/2502.16982)。

本篇为全书「收敛与优化」维度的收官章：承接 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 的确定性曲率与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的压缩映射，将迭代理论推入含噪随机世界，并为 [MATH-11](./11-transformer-attention-and-rope-geometry.md) 的 Transformer 几何与 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 的 TD/Q-learning 收敛分析奠基。

![优化器七十年演进，本质是给梯度换更适配的几何范数](assets/10-stochastic-approximation-and-modern-optimizers/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 含噪迭代为何既乱晃又会提前冻结 | 增量均值、噪声方差、尺度失配 | 学习率退火、L2 畸变、显存瓶颈 |
| 第 2 章 | 如何统一 RM、SGD 与现代优化器 | 含噪求根、批方差、对偶范数映射 | BGD/MBGD/SGD、层几何匹配 |
| 第 3 章 | 收敛条件、动量与极分解如何推导 | RM/Dvoretzky、伴随谱、Newton-Schulz | 步长法则、AdamW 修正、Muon 迭代 |
| 第 4 章 | 五组机制的精确数值边界是什么 | 蒙特卡洛、Jacobi SVD、反例复现 | 噪声球、70.7 倍畸变、奇异值压缩 |
| 第 5 章 | 真实大模型训练中如何落地排障 | Warmup/Cosine、RMS 对齐、混合分组 | AdamW 标配、Moonlight MoE |
| 第 6 章 | 高频误区如何澄清、选型查什么 | 常数步长 vs $`1/k`$、非收敛边界 | 选型决策树与八项自检清单 |

---

## 第 1 章 · 动机与直觉：为什么含噪迭代既会乱晃也会提前冻住

确定性优化中（见 [MATH-08](./08-convex-optimization-duality-and-curvature.md)），$`L`$-光滑目标取步长 $`\eta < 2/L`$ 即可保证每步严格下降。然而真实系统与模型训练拿不到精确梯度，只有单样本、小批量或环境交互给出的含噪观测。把确定性直觉直接套入随机世界，会撞上三堵墙。

### 1.1 动机算例一：没有总体分布时如何增量求均值

遵循赵世钰《Mathematical Foundations of Reinforcement Learning》第 6 章的切入方式 [[3]](https://doi.org/10.1007/978-981-97-3944-8)，设系统持续收到随机变量 $`X`$ 的独立采样 $`x_1, \dots, x_k`$，要求用 $`O(1)`$ 内存维护样本均值 $`w_{k+1} = \frac{1}{k}\sum_{i=1}^k x_i`$。拆出末项即得增量递归：

$$
w_{k+1} = \frac{k-1}{k} w_k + \frac{1}{k} x_k = w_k - \frac{1}{k}(w_k - x_k)
$$

将 $`1/k`$ 推广为一般正步长 $`a_k`$，写作 $`w_{k+1} = w_k - a_k(w_k - x_k)`$。令零均值噪声 $`\eta_k = \mathbb{E}[X] - x_k`$，括号内恰好是「真偏差加噪声」$`(w_k - \mathbb{E}[X]) + \eta_k`$。每步都在把 $`w_k`$ 拉回真均值，而 $`a_k`$ 决定对新样本的信任度：若 $`a_k`$ 固定为常数（如 0.15），估计值永远围着真均值抖动；若 $`a_k`$ 衰减过快（如 $`0.5/k^2`$），新样本权重迅速归零，初值偏差还没走完就彻底冻结。

### 1.2 动机算例二：病态曲率与学习率的两难

进入高维训练，各向异性曲率叠加进来。对二维二次碗 $`L(w_1, w_2) = \frac{1}{2}(w_1^2 + 50 w_2^2)`$，陡峭轴曲率是平缓轴的 50 倍。纯梯度下降为防发散，步长被锁死在 $`\eta < 2/50 = 0.04`$。取 $`\eta = 0.038`$ 时，平缓轴每步仅缩 3.8%，陡峭轴却以 -0.90 反复折返，零噪声下从 $`(-4, 1)`$ 出发仍要 146 步才压到 $`10^{-4}`$ 以下；叠加小批量噪声后，步长大则发散、小则停滞。

### 1.3 动机算例三：L2 正则的隐形畸变与 2D 权重矩阵的几何浪费

自适应优化器 Adam 试图为每个标量参数分别拉平梯度尺度，却引发两处反直觉问题：

1. **同名不同效的权重衰减**：在 SGD 中，损失加 $`\frac{\lambda}{2}\|\mathbf{w}\|_2^2`$ 与每步乘 $`(1-\eta\lambda)`$ 代数等价。
   - 在 Adam 中，惩罚梯度 $`\lambda w_i`$ 先进入动量再除以 $`\sqrt{\hat{v}_{t,i}} + \epsilon`$ [[11]](https://arxiv.org/abs/1711.05101)，导致大梯度参数几乎不受正则、小梯度参数被过度压扁（第 4.3 节实测畸变高达 70.7 倍）。
2. **把矩阵拆成独立标量的浪费**：Transformer 隐藏层主力参数是二维矩阵 $`\mathbf{W} \in \mathbb{R}^{m \times n}`$。AdamW 为每个元素存两份 FP32 状态（显存翻倍），却无视矩阵的奇异谱结构——梯度能量常集中在少数大奇异方向。Muon 直接对 2D 动量矩阵做快速近似正交化，抬升弱奇异方向并砍半状态显存 [[15]](https://kellerjordan.github.io/posts/muon/) [[16]](https://arxiv.org/abs/2502.16982)。

---

## 第 2 章 · 形式化定义与几何/范数视角：含噪求根、批噪声与模块化对偶

### 2.1 含噪求根问题与 Robbins-Monro 算法

设光滑函数 $`g: \mathbb{R} \to \mathbb{R}`$ 存在唯一根 $`g(w^*) = 0`$，但函数本身不可直接读取，每次输入 $`w_k`$ 仅返回含噪观测 $`\tilde{g}(w_k, \eta_k) = g(w_k) + \eta_k`$。Robbins 与 Monro（1951）[[1]](https://doi.org/10.1214/aoms/1177729586) 提出随机逼近（SA）递推：

$$
w_{k+1} = w_k - a_k \tilde{g}(w_k, \eta_k), \qquad k = 1, 2, 3, \dots
$$

当 $`g(w)`$ 单调递增时，$`w_k > w^*`$ 给出正向信号把点往左拉，$`w_k < w^*`$ 给出负向信号把点往右推；只要步长序列 $`\{a_k\}`$ 衰减恰当，零均值噪声 $`\eta_k`$ 会在长期平均中相互抵消。令 $`g(w) = w - \mathbb{E}[X]`$、观测 $`\tilde{g} = w_k - x_k`$，第 1.1 节的增量求均值立刻成为 RM 取 $`a_k = 1/k`$ 的特例 [[3]](https://doi.org/10.1007/978-981-97-3944-8)。

### 2.2 统一视角：从 RM 到 BGD、MBGD 与 SGD 的批噪声尺度

将求根推广到 $`d`$ 维期望风险最小化 $`\min_{\mathbf{w}} J(\mathbf{w}) = \mathbb{E}_{X}[f(\mathbf{w}, X)]`$：一阶必要条件即向量求根方程 $`\mathbf{g}(\mathbf{w}) = \nabla J(\mathbf{w}) = \mathbf{0}`$ [[3]](https://doi.org/10.1007/978-981-97-3944-8)。在 $`N`$ 条样本上按批量大小 $`B`$ 形成三档谱系：

- **全批量 BGD（$`B=N`$）**：遍历全集得无采样噪声的经验梯度，单步耗时 $`O(N)`$ 且样本高度冗余；
- **单样本 SGD（$`B=1`$）**：每步取单条梯度 $`\nabla f(\mathbf{w}_k, x_k)`$，令 $`\boldsymbol{\eta}_k = \nabla f(\mathbf{w}_k, x_k) - \nabla J(\mathbf{w}_k)`$，单步 $`O(1)`$ 直接归入 RM；
- **小批量 MBGD（$`1 < B < N`$）**：独立均匀抽 $`B`$ 条样本取均值梯度 $`\bar{\mathbf{g}}_k = \frac{1}{B}\sum_{x\in\mathcal{B}_k}\nabla f(\mathbf{w}_k, x)`$。

设单样本梯度协方差为 $`\boldsymbol{\Sigma}(\mathbf{w})`$，有放回抽样下小批量梯度保持无偏且协方差严格按 $`1/B`$ 缩放 [[4]](https://doi.org/10.1137/16M1080173)：

$$
\mathbb{E}[\bar{\mathbf{g}}_k \mid \mathbf{w}_k] = \nabla J(\mathbf{w}_k), \qquad \mathrm{Cov}(\bar{\mathbf{g}}_k \mid \mathbf{w}_k) = \frac{1}{B}\boldsymbol{\Sigma}(\mathbf{w}_k)
$$

代入 $`L`$-光滑二阶上界 $`\mathbb{E}[J(\mathbf{w}_{k+1}) - J(\mathbf{w}_k)] \le -\eta\|\nabla J\|_2^2 + \frac{L\eta^2}{2}\bigl(\|\nabla J\|_2^2 + \frac{1}{B}\mathrm{tr}(\boldsymbol{\Sigma})\bigr)`$，可立刻读出两条工程边界。其一，存在临界批量 $`B_{\mathrm{crit}} = \mathrm{tr}(\boldsymbol{\Sigma})/\|\nabla J\|_2^2`$：超过此拐点后继续加倍 $`B`$ 几乎不再减少收敛步数。

其二，固定步长下的扩散强度正比于「噪声温度」$`\eta / B`$——适度噪声提供隐式正则化，将轨迹推出尖锐极小坑，落进更平坦、泛化更好的宽盆地。

### 2.3 曲率与几何范数视角：对偶映射统一 SGD、Adam 与 Muon

如 Bernstein 与 Newhouse（2024）指出 [[13]](https://arxiv.org/abs/2409.20325) [[14]](https://arxiv.org/abs/2410.21265)，权重 $`\mathbf{w}`$ 住在原空间，梯度 $`\mathbf{g} = \nabla L(\mathbf{w})`$ 是作用于位移的线性泛函 $`\Delta L \approx \langle \mathbf{g}, \Delta\mathbf{w}\rangle`$，住在对偶空间。把梯度直接减到权重上暗含了欧氏 $`\ell_2`$ 度规假设。若改写为一般范数球内的最速下降：

$$
\Delta \mathbf{w}^* = \arg\min_{\|\boldsymbol{\delta}\| \le \eta} \langle \mathbf{m}, \boldsymbol{\delta} \rangle = -\eta \,\mathrm{dualize}_{\|\cdot\|}(\mathbf{m})
$$

其中 $`\mathbf{m}`$ 是当前梯度或动量。仅仅更换单位球 $`\|\cdot\|`$，三代优化器便自然长出：

1. **欧氏 $`\ell_2`$ 球（$`\|\boldsymbol{\delta}\|_2 \le \eta`$）**：由 Cauchy-Schwarz 不等式，极小方向沿 $`-\mathbf{m}`$，对应 SGD 与动量 SGD；各向同性假设使其在狭长峡谷中反复碰壁。
2. **最大模 $`\ell_\infty`$ 立方体（$`\|\boldsymbol{\delta}\|_\infty \le \eta`$）**：每坐标顶到边界 $`\delta_i = -\eta\,\mathrm{sign}(m_i)`$，即 SignSGD。
   - 关闭指数平均（$`\beta_1=\beta_2=0`$）且忽略 $`\epsilon`$ 时，Adam 精确退化为 $`\ell_\infty`$ 最速下降 [[13]](https://arxiv.org/abs/2409.20325)，免疫单坐标梯度爆炸，但无视矩阵行列耦合。
3. **2D 矩阵谱范数球（$`\|\boldsymbol{\Delta}\|_2 = \sigma_{\max}(\boldsymbol{\Delta}) \le \eta`$）**：线性层 $`\mathbf{y} = \mathbf{W}\mathbf{x}`$ 满足 $`\|\Delta\mathbf{y}\|_2 \le \|\Delta\mathbf{W}\|_2\|\mathbf{x}\|_2`$，控制前向激活扰动的是谱范数 [[14]](https://arxiv.org/abs/2410.21265)。
   - 在谱范数球内最小化 $`\mathrm{tr}(\mathbf{M}^\top\boldsymbol{\Delta})`$，唯一最优方向是将 $`\mathbf{M} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top`$ 全部非零奇异值拉齐为 1 的极分解正交因子 $`-\eta \mathbf{U}\mathbf{V}^\top`$，构成 Muon 的几何底座 [[15]](https://kellerjordan.github.io/posts/muon/)。

---

## 第 3 章 · 核心定理推导：Robbins-Monro、Dvoretzky、动量加速、AdamW 与 Muon

### 3.1 Robbins-Monro 收敛定理与三种步长命运

**定理 1（Robbins-Monro 收敛定理，1951）**

考虑 $`w_{k+1} = w_k - a_k(g(w_k) + \eta_k)`$ 且 $`g(w^*) = 0`$。若同时满足 [[1]](https://doi.org/10.1214/aoms/1177729586) [[3]](https://doi.org/10.1007/978-981-97-3944-8)：

1. **梯度单调有界**：存在常数 $`0 < c_1 \le c_2 < \infty`$，使对所有 $`w`$ 有 $`c_1 \le g'(w) \le c_2`$；
2. **步长双条件**：$`a_k > 0`$，且
   $$
   \sum_{k=1}^{\infty} a_k = \infty, \qquad \sum_{k=1}^{\infty} a_k^2 < \infty
   $$
3. **零均值有界方差噪声**：记历史信息流 $`\mathcal{H}_k = \{w_1, \eta_1, \dots, \eta_{k-1}\}`$，满足 $`\mathbb{E}[\eta_k \mid \mathcal{H}_k] = 0`$ 且 $`\mathbb{E}[\eta_k^2 \mid \mathcal{H}_k] \le \sigma^2 < \infty`$。

则 $`w_k \to w^*`$ 几乎必然成立且均方收敛。

**均方收敛推导与双条件剖析**

记 $`e_k = w_k - w^*`$。由中值定理存在 $`\xi_k`$ 满足 $`g(w_k) = g'(\xi_k)e_k`$ 且 $`c_1 \le g'(\xi_k) \le c_2`$，误差递归为 $`e_{k+1} = (1 - a_k g'(\xi_k))e_k - a_k\eta_k`$。两端平方取条件期望，交叉项因零均值噪声消失：

$$
\mathbb{E}[e_{k+1}^2 \mid \mathcal{H}_k] = \bigl(1 - a_k g'(\xi_k)\bigr)^2 e_k^2 + a_k^2 \mathbb{E}[\eta_k^2 \mid \mathcal{H}_k]
$$

因 $`\sum a_k^2 < \infty`$ 蕴含 $`a_k \to 0`$，存在下标 $`K`$ 使 $`k \ge K`$ 时 $`a_k c_2 < 1`$，于是取全期望得：

$$
\mathbb{E}[e_{k+1}^2] \le (1 - a_k c_1)\mathbb{E}[e_k^2] + a_k^2 \sigma^2
$$

记尾积 $`P_{j,N} = \prod_{i=j}^N (1 - a_i c_1)`$，从 $`K`$ 展开到 $`N`$ 得 $`\mathbb{E}[e_{N+1}^2] \le P_{K,N}\mathbb{E}[e_K^2] + \sigma^2\sum_{k=K}^N P_{k+1,N}a_k^2`$。两项分别解释了双条件的不可替代性：

- **为何必须 $`\sum a_k = \infty`$**：由 $`1-x \le e^{-x}`$ 得 $`P_{K,N} \le \exp(-c_1\sum_{k=K}^N a_k)`$，只有总路程发散才能洗净任意初值误差。若取过快衰减的 $`a_k = 0.5/k^2`$（总和仅为 $`\pi^2/12 \approx 0.8225`$），对 $`g(w)=w-3, w_1=0`$ 即使无噪，欧拉正弦无穷乘积也给出精确冻结极限：
  $$
  w_\infty = 3\left(1 - \prod_{k=1}^{\infty}\left(1 - \frac{1/2}{k^2}\right)\right) = 3\left(1 - \frac{\sin(\pi/\sqrt{2})}{\pi/\sqrt{2}}\right) \approx 1.9254
  $$
  迭代距真解 3.0 仍差 1.0746 便永久止步。
- **为何必须 $`\sum a_k^2 < \infty`$**：将噪声累积项从中间下标 $`M`$ 切为两段，后段受限于级数余项 $`\sigma^2\sum_{k>M} a_k^2`$，前段乘以趋零尾积 $`P_{M+1,N}`$，合推均方误差趋零；套用 Robbins-Siegmund 几乎超鞅引理（$`\sum a_k e_k^2 < \infty`$ a.s. 结合 $`\sum a_k = \infty`$）即得概率 1 收敛。
  - **调和步长对照**：对 $`a_k = 1/k`$ 与 $`g(w)=w-3, w_1=0`$，展开得 $`e_{k+1} = -\frac{1}{k}\sum_{j=1}^k \eta_j`$，理论标准差为 $`\sigma/\sqrt{k}`$（$`k=2000, \sigma=1`$ 时为 0.0224）。
  - **常数步长稳态球**：若取常数步长 $`a \in (0, 2)`$，由稳态方程 $`V = (1-a)^2 V + a^2\sigma^2`$ 解得 [[4]](https://doi.org/10.1137/16M1080173)：
    $$
    \mathrm{Var}(w_\infty) = \frac{a \sigma^2}{2 - a}
    $$
    代入 $`a = 0.15, \sigma = 1`$ 得稳态方差 0.08108、标准差 0.2847，误差永不归零。

![调和步长让误差趋零，常数陷噪声球，过快衰减提前冻结](assets/10-stochastic-approximation-and-modern-optimizers/fig-02.svg)

图 fig-02 清晰呈现这三种命运：调和步长均方根误差一路滑向 0（500 步降至 0.043，2000 步降至 0.021）；常数 0.15 落入理论稳态线 0.285 附近长期震荡；过快衰减 $`0.5/k^2`$ 第 10 步后即锁死在 1.15 左右。

### 3.2 Dvoretzky 统一收敛定理：统一均值、SGD 与强化学习 TD

Robbins-Monro 依赖光滑单调函数 $`g(w)`$，而强化学习时序差分（TD）中的收缩因子本身是随机的。Dvoretzky（1956）[[2]](https://projecteuclid.org/euclid.bsmsp/1200501645) 将证明抽象为不依赖梯度形式的统一框架（赵世钰第 6 章以简化版串联全书无模型算法 [[3]](https://doi.org/10.1007/978-981-97-3944-8)）。

**定理 2（Dvoretzky 收敛定理，1956 简化版）**

考虑随机递推 $`\Delta_{k+1} = (1 - \alpha_k)\Delta_k + \beta_k \eta_k`$，历史信息流为 $`\mathcal{H}_k`$。若：

1. $`\alpha_k, \beta_k \ge 0`$，几乎必然满足 $`\sum \alpha_k = \infty`$、$`\sum \alpha_k^2 < \infty`$ 与 $`\sum \beta_k^2 < \infty`$；
2. 零均值条件：$`\mathbb{E}[\eta_k \mid \mathcal{H}_k] = 0`$；
3. 方差线性增长界：存在 $`C > 0`$ 使 $`\mathbb{E}[\eta_k^2 \mid \mathcal{H}_k] \le C(1 + \Delta_k^2)`$。

则 $`\Delta_k \to 0`$ 几乎必然成立且均方收敛。

**证明要点**

对 $`\Delta_{k+1}^2`$ 取条件期望并消去交叉项，得：

$$
\mathbb{E}[\Delta_{k+1}^2 \mid \mathcal{H}_k] \le (1 - 2\alpha_k + \alpha_k^2 + C\beta_k^2)\Delta_k^2 + C\beta_k^2
$$

因 $`\sum(\alpha_k^2 + C\beta_k^2) < \infty`$，乘性膨胀连乘有界且加性噪声可和，由几乎超鞅收敛定理知 $`\Delta_k^2`$ 几乎必然收敛且 $`\sum \alpha_k \Delta_k^2 < \infty`$；再结合 $`\sum \alpha_k = \infty`$ 推出极限必为 0。

一把钥匙同时打开四类核心算法：

- **增量求均值**：$`\Delta_k = w_k - \mathbb{E}[X]`$，$`\alpha_k = \beta_k = a_k`$，$`\eta_k = x_k - \mathbb{E}[X]`$；
- **Robbins-Monro**：$`\Delta_k = w_k - w^*`$，$`\alpha_k = a_k g'(\xi_k)`$，$`\beta_k = a_k`$，直接推出定理 1；
- **期望风险 SGD**：条件 3 允许随机梯度方差随 $`\|\Delta_k\|^2`$ 增长，比一致有界方差更贴合真实目标；
- **强化学习 TD(0) 与 Q-learning**：将 $`1-\alpha_k`$ 推广为 $`\ell_\infty`$ 范数随机压缩算子，即可直接证明 [MATH-18](./18-monte-carlo-and-temporal-difference.md) 的无模型 TD/Q-learning 几乎必然收敛 [[3]](https://doi.org/10.1007/978-981-97-3944-8)。

### 3.3 动量与加速：Polyak 重球法与 Nesterov 前瞻的谱收缩推导

对 $`\mu`$-强凸、$`L`$-光滑二次目标 $`f(\mathbf{w}) = \frac{1}{2}\mathbf{w}^\top \mathbf{H}\mathbf{w}`$（特征值 $`\lambda \in [\mu, L]`$，条件数 $`\kappa = L/\mu`$），特征基下纯梯度下降最优步长 $`\eta^* = 2/(L+\mu)`$ 的最坏收缩率为 $`\rho_{\mathrm{GD}} = (\kappa - 1)/(\kappa + 1)`$（$`\kappa=50`$ 时为 0.9608），需 $`O(\kappa)`$ 步收敛。

Polyak（1964）[[5]](https://doi.org/10.1016/0041-5553%2864%2990137-5) 引入重球动量：

$$
\mathbf{v}_{k+1} = \beta \mathbf{v}_k + \nabla f(\mathbf{w}_k), \qquad \mathbf{w}_{k+1} = \mathbf{w}_k - \eta \mathbf{v}_{k+1}
$$

在单特征模 $`\lambda`$ 上等价于二阶递推 $`w_{k+1} = (1 + \beta - \eta\lambda)w_k - \beta w_{k-1}`$，伴随矩阵为：

$$
\mathbf{T}(\lambda) = \begin{pmatrix} 1 + \beta - \eta\lambda & -\beta \\ 1 & 0 \end{pmatrix}
$$

特征方程 $`r^2 - (1+\beta-\eta\lambda)r + \beta = 0`$ 的核心性质在于：只要判别式非正，即 $`(1+\beta-\eta\lambda)^2 \le 4\beta`$，两个复共轭根的模长精确等于 $`\sqrt{\beta}`$。令区间端点恰好贴合 $`\mu`$ 与 $`L`$（即 $`1+\beta-\eta\mu = 2\sqrt{\beta}`$ 且 $`1+\beta-\eta L = -2\sqrt{\beta}`$），立得最优超参与谱半径 [[5]](https://doi.org/10.1016/0041-5553%2864%2990137-5)：

$$
\eta^* = \frac{4}{(\sqrt{L}+\sqrt{\mu})^2}, \qquad \beta^* = \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^2, \qquad \rho_{\mathrm{HB}} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}
$$

在 $`\kappa = 50`$ 下，最优参数 $`\eta^* \approx 0.0614, \beta^* \approx 0.5658`$ 将收缩率从 0.9608 压至 0.7522，步数复杂度从 $`O(\kappa)`$ 降至 $`O(\sqrt{\kappa})`$。

当 $`\beta`$ 取工程常见的 0.9 时，重球法在陡峭方向易过冲。Sutskever 等人（2013）[[6]](https://proceedings.mlr.press/v28/sutskever13.html) 将 Nesterov 加速改写为前瞻动量（NAG）：

$$
\mathbf{v}_{k+1} = \beta \mathbf{v}_k + \nabla f(\mathbf{w}_k - \eta\beta \mathbf{v}_k), \qquad \mathbf{w}_{k+1} = \mathbf{w}_k - \eta \mathbf{v}_{k+1}
$$

先沿惯性迈出前瞻步再测梯度，使特征方程常数项变为 $`\beta(1-\eta\lambda)`$：越陡峭的大特征值方向阻尼越强，提前刹车抑制反弹。第 4.2 节实测中，同为 $`\beta=0.9, \eta=0.015`$ 时，NAG 仅用 46 步达标，比 Polyak（73 步）少用近四成步数。

### 3.4 自适应预条件器谱系：AdaGrad → RMSProp → Adam → AMSGrad 与 AdamW

面对梯度量级跨越数个数量级的稀疏与深度网络，自适应方法为每个坐标单独缩放步长：

1. **AdaGrad（Duchi 等, 2011）** [[7]](https://jmlr.org/papers/v12/duchi11a.html)：累积全部历史梯度平方 $`\mathbf{G}_t = \sum_{\tau=1}^t \mathbf{g}_\tau^{\odot 2}`$ 并除以 $`\sqrt{\mathbf{G}_t}+\epsilon`$；稀疏凸优化理论最优，但非凸深网中分母单调增长导致步长过早归零。
2. **RMSProp（Tieleman & Hinton, 2012）** [[8]](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)：改用指数移动平均 $`\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^{\odot 2}`$，只记近期梯度能量，防止步长熄火。
3. **Adam（Kingma & Ba, 2015）** [[9]](https://arxiv.org/abs/1412.6980)：合并一阶动量 $`\mathbf{m}_t`$ 与二阶矩 $`\mathbf{v}_t`$。由于零初始化 $`\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}`$，期望满足 $`\mathbb{E}[\mathbf{v}_t] \approx (1-\beta_2^t)\mathbb{E}[\mathbf{g}_t^{\odot 2}]`$，第 1 步在 $`\beta_2 = 0.999`$ 下被低估千倍，因此引入偏差修正：
   $$
   \hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
   $$
   - 对梯度左乘任意正对角阵 $`\mathbf{D}`$ 时分子分母同比例抵消，因此 Adam 对逐坐标梯度重缩放天然不变 [[9]](https://arxiv.org/abs/1412.6980)。

但二阶矩指数平均埋下了两处经典陷阱：

- **非收敛反例与 AMSGrad（Reddi 等, ICLR 2018）** [[10]](https://arxiv.org/abs/1904.09237)：收敛证明要求逆步长增量 $`\frac{\sqrt{\mathbf{v}_t}}{\eta_t} - \frac{\sqrt{\mathbf{v}_{t-1}}}{\eta_{t-1}}`$ 始终半正定。
  - 在周期性「罕见大梯度 + 多次反向小梯度」序列下（如 $`+10, -1, -1`$ 循环，真最优 $`x^* = -1`$），小 $`\beta_2`$ 令 $`v_t`$ 快速遗忘大梯度，反将迭代推向最差端点 $`x = +1`$；AMSGrad 维护历史最大值 $`\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)`$ 恢复了凸收敛保证。
- **L2 与权重衰减不等价及 AdamW（Loshchilov & Hutter, ICLR 2019）** [[11]](https://arxiv.org/abs/1711.05101)：SGD 中 L2 惩罚与权重衰减等价（$`\mathbf{w}_{t+1} = (1-\eta\lambda)\mathbf{w}_t - \eta\mathbf{g}_t`$），但 Adam 将 $`\lambda\mathbf{w}_t`$ 混入梯度再除以 $`\sqrt{\hat{\mathbf{v}}_t}+\epsilon`$，实际衰减率被扭曲为 $`\lambda_{\mathrm{eff},i} \approx \lambda / (\sqrt{\hat{v}_{t,i}}+\epsilon)`$——大梯度参数正则缩水、小梯度参数被过度压缩。
  - AdamW 将权重衰减彻底解耦出梯度计算：
    $$
    \mathbf{w}_{t+1} = (1 - \eta_t \lambda)\mathbf{w}_t - \eta_t \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
    $$
    搭配 Cosine Annealing 学习率调度 [[12]](https://arxiv.org/abs/1608.03983) 后，AdamW 成为大型 Transformer 预训练的通用基座。

### 3.5 前沿突破：Muon 优化器与 5 步五次 Newton-Schulz 极分解

对二维隐藏层权重矩阵 $`\mathbf{W} \in \mathbb{R}^{m \times n}`$，设动量矩阵 $`\mathbf{M}_t = \beta\mathbf{M}_{t-1} + \mathbf{G}_t`$ 的精简 SVD 为 $`\mathbf{M}_t = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top`$。考察谱范数约束最速下降 $`\min_{\|\boldsymbol{\Delta}\|_2 \le \eta} \mathrm{tr}(\mathbf{M}_t^\top \boldsymbol{\Delta})`$：由核范数与谱范数的对偶关系（von Neumann 迹不等式），有

$$
\bigl|\mathrm{tr}(\mathbf{M}_t^\top \boldsymbol{\Delta})\bigr| \le \|\mathbf{M}_t\|_* \|\boldsymbol{\Delta}\|_2 \le \eta \sum_{i=1}^r \sigma_i
$$

当且仅当取极分解半正交因子 $`\boldsymbol{\Delta}^* = -\eta \mathbf{U}\mathbf{V}^\top`$ 时取等号。等价地，$`\mathbf{O}_t = \mathbf{U}\mathbf{V}^\top`$ 也是与 $`\mathbf{M}_t`$ 的 Frobenius 距离最近的半正交矩阵 [[15]](https://kellerjordan.github.io/posts/muon/)：它把动量矩阵所有非零奇异值拉齐为 1，让原本被主导奇异方向掩盖的弱子空间同步获得有效更新。

直接每步跑精确 SVD 在 GPU 上串行瓶颈重。Muon（Keller Jordan 等, 2024）[[15]](https://kellerjordan.github.io/posts/muon/) 先按 Frobenius 范数归一化 $`\mathbf{X}_0 = \mathbf{M}_t / (\|\mathbf{M}_t\|_F + \epsilon)`$（确保奇异值落入 $`(0, 1]`$），再执行 5 步五次奇数矩阵多项式 Newton-Schulz 迭代（设 $`m \le n`$，否则先转置）：

$$
\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top, \qquad \mathbf{B}_k = b \mathbf{A}_k + c \mathbf{A}_k^2, \qquad \mathbf{X}_{k+1} = a \mathbf{X}_k + \mathbf{B}_k \mathbf{X}_k
$$

将 $`\mathbf{X}_k = \mathbf{U}\boldsymbol{\Sigma}_k\mathbf{V}^\top`$ 代入，立即看到奇异向量全程不变，矩阵递归退化为对每个奇异值逐项迭代标量奇函数：

$$
\varphi(\mathbf{X}_k) = \mathbf{U}\bigl(a\boldsymbol{\Sigma}_k + b\boldsymbol{\Sigma}_k^3 + c\boldsymbol{\Sigma}_k^5\bigr)\mathbf{V}^\top
$$

经典精确收敛至 1 的基线系数 $`(2, -1.5, 0.5)`$ 原点斜率仅为 2，面对极小奇异值（如 0.005）5 步最多放大 32 倍。Keller Jordan 等人放宽渐近精确度，在不动点区间 $`\lim_{N\to\infty}\varphi^N(x) \in [0.7, 1.3]`$ 约束下最大化原点斜率，求出调优系数 $`(a, b, c) = (3.4445, -4.7750, 2.0315)`$ [[15]](https://kellerjordan.github.io/posts/muon/)：5 步理论线性增益高达 $`3.4445^5 \approx 485`$ 倍，全流程由规整 bfloat16 GEMM 构成。

计算与显存开销同样直观：对 $`n \times m`$（$`m \le n`$）矩阵，单步耗时 $`2(2nm^2 + m^3)`$ FLOPs（方阵上界 $`6nm^2`$），5 步上界 $`30nm^2`$；相对单层在总批量 $`B_{\mathrm{tok}}`$ 个 token 上前反向总算力 $`6 B_{\mathrm{tok}} n m`$，额外计算占比至多 $`5m / B_{\mathrm{tok}}`$（百万级批量下低于 1%），而因省去二阶矩缓存，2D 权重的优化器状态显存直接比 AdamW 减半。

![五代主流优化器在显存、缩放不变性与适用层上各有边界](assets/10-stochastic-approximation-and-modern-optimizers/fig-05.svg)

图 fig-05 横向对比了五代优化器的几何范数、显存与适用边界：没有放之四海皆准的单体算法，只有与参数张量形态匹配的组合。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下五组实验全部使用纯 Python 标准库复算（随机种子 202610），正文数字与脚本输出逐位一致。

### 4.1 实验一：Robbins-Monro 含噪求根三种步长实测

求解 $`g(w) = w - 3 = 0`$（初值 $`w_1 = 0`$，观测噪声 $`\eta_k \sim \mathcal{N}(0, 1)`$），在共享噪声上运行 2000 步 × 100 次独立试验：

| 步长策略 | RM 双条件状态 | 2000 步均值 | 偏差 | 2000 步标准差 | 理论标准差 / 极限 | MAE |
|---|---|---|---|---|---|---|
| 调和 $`a_k = 1/k`$ | 同时满足 | 3.0005 | +0.0005 | 0.0212 | 0.0224 | 0.0170 |
| 常数 $`a_k = 0.15`$ | 违反 $`\sum a_k^2 < \infty`$ | 2.9762 | -0.0238 | 0.2547 | 0.2847 | 0.2034 |
| 过快 $`a_k = 0.5/k^2`$ | 违反 $`\sum a_k = \infty`$ | 1.9171 | -1.0829 | 0.3753 | 无噪冻结 1.9254 | 1.0829 |

调和步长标准差 0.0212 紧贴理论值 0.0224；常数步长 0.15 从第 50 步（RMSE 0.330）到第 2000 步（0.255）陷在理论稳态球 0.2847 内；过快衰减均值 1.9171 精确吻合欧拉正弦乘积冻结极限 1.9254。

### 4.2 实验二：$`\kappa = 50`$ 病态二次碗上 SGD、动量与 AdamW 轨迹对比

对 $`L(w_1, w_2) = \frac{1}{2}(w_1^2 + 50 w_2^2)`$，从 $`\mathbf{w}_0 = (-4.0, 1.0)`$（初损 33.0）出发，追踪首次跌破 $`10^{-4}`$ 的步数与前期轨迹：

| 优化器与超参 | 达标步数 | 达标损失 | 轨迹特征 |
|---|---|---|---|
| 纯 SGD / GD（$`\eta = 0.038`$） | 146 | $`9.777 \times 10^{-5}`$ | 沿 $`w_2`$ 以 -0.90 剧烈反弹，平缓轴缓行 |
| 纯 SGD / GD（极小极大 $`\eta = 2/51`$） | 159 | $`9.853 \times 10^{-5}`$ | 两轴最坏收缩率同为 0.9608 |
| Polyak 动量（$`\beta = 0.9, \eta = 0.015`$） | 73 | $`5.168 \times 10^{-5}`$ | 步数减半，摆动后沿谷底收拢 |
| Polyak 动量（理论最优 $`\beta^* = 0.5658, \eta^* = 0.0614`$） | 37 | $`7.706 \times 10^{-5}`$ | 近 4 倍加速，验证 $`O(\sqrt{\kappa})`$ 谱收缩 |
| Nesterov 前瞻（$`\beta = 0.9, \eta = 0.015`$） | 46 | $`9.216 \times 10^{-5}`$ | 6 步内将 $`w_2`$ 从 1.00 压至 0.01，几乎零过冲 |
| AdamW（$`\eta = 0.25, \beta_1=0.9, \beta_2=0.999, \lambda=0`$） | 93 | $`9.728 \times 10^{-5}`$ | 两轴首步步幅均为 0.25，直切谷底 |

![病态峡谷令纯 SGD 剧烈震荡，动量与 AdamW 快速切向谷底](assets/10-stochastic-approximation-and-modern-optimizers/fig-03.svg)

图 fig-03 显示，纯 SGD 前 13 步在峡谷南北壁间剧烈反弹、横坐标仅走到 -2.417；Polyak 动量与 AdamW 分别用惯性抵消和对角等步幅甩开纯 SGD。

### 4.3 实验三：各向异性梯度下 Adam+L2 与 AdamW 的 70.7 倍衰减畸变

两个初始值为 1.0 的权重承受零均值交替梯度：$`w_{\mathrm{big}}`$ 承受 $`\pm 10.0`$，$`w_{\mathrm{small}}`$ 承受 $`\pm 0.1`$。取 $`\eta = 0.01, \lambda = 0.1, \beta_1 = 0.9, \beta_2 = 0.999`$ 跑满 500 步，纯衰减基准 $`0.999^{500} = 0.6064`$：

| 算法 | $`w_{\mathrm{big}}`$ 终点 | $`w_{\mathrm{big}}`$ 等效 $`\lambda_{\mathrm{eff}}`$ | $`w_{\mathrm{small}}`$ 终点 | $`w_{\mathrm{small}}`$ 等效 $`\lambda_{\mathrm{eff}}`$ | 畸变比 |
|---|---|---|---|---|---|
| Adam + L2 正则 | 0.9346 | 0.0135（削弱 7.4 倍） | 0.0082 | 0.9550（放大 9.6 倍） | 70.7 倍 |
| AdamW 解耦衰减 | 0.5958 | 0.1035 | 0.5958 | 0.1035 | 1.00 倍 |

梯度差 100 倍令 Adam+L2 产生 70.7 倍有效衰减畸变，而 AdamW 两坐标完全一致地落到 0.5958，对梯度尺度零敏感。

### 4.4 实验四：纯 Python 3×3 病态动量矩阵的 5 步 Muon Newton-Schulz 实测

构造真实奇异值为 $`(10.0, 1.0, 0.05)`$（条件数 200，$`\|\mathbf{M}\|_F = 10.0500`$）的非正交 3×3 矩阵 $`\mathbf{M}`$，归一化后初始奇异值 $`[0.9950, 0.0995, 0.0050]`$。纯 Python 单步递归如下：

```python
def newton_schulz5_step(X, a=3.4445, b=-4.7750, c=2.0315):
    A = mat_mul(X, mat_T(X))                 # A = X X^T
    B = mat_add(A, mat_mul(A, A), b, c)      # B = b A + c A^2
    return mat_add(X, mat_mul(B, X), a, 1.0) # X <- a X + B X
```

| 步数 $`k`$ | Muon 正交误差 $`\lVert\mathbf{X}^\top\mathbf{X}-\mathbf{I}\rVert_F`$ | Muon 极因子误差 $`\lVert\mathbf{X}-\mathbf{U}\mathbf{V}^\top\rVert_F`$ | Muon 奇异值 $`[\sigma_1, \sigma_2, \sigma_3]`$ | 基线正交误差 | 基线 $`\sigma_3`$ |
|---|---|---|---|---|---|
| 0 | 1.4072 | 1.3420 | [0.9950, 0.0995, 0.0050] | 1.4072 | 0.0050 |
| 1 | 1.4273 | 1.2212 | [0.7047, 0.3381, 0.0171] | 1.3868 | 0.0100 |
| 2 | 1.0231 | 0.9474 | [1.1093, 0.9889, 0.0590] | 1.3140 | 0.0199 |
| 3 | 1.1852 | 0.8954 | [0.7153, 0.7097, 0.2023] | 1.1296 | 0.0398 |
| 4 | 0.6405 | 0.3703 | [1.1034, 1.0967, 0.6578] | 0.9962 | 0.0795 |
| 5 | 0.7870 | 0.4453 | [1.1568, 0.7087, 0.7020] | 0.9750 | 0.1582 |

![五步 Newton-Schulz 把两百倍奇异值跨度压进近正交带](assets/10-stochastic-approximation-and-modern-optimizers/fig-04.svg)

图 fig-04 与表格清楚印证了系数调优的取舍：基线 $`(2, -1.5, 0.5)`$ 虽将前两奇异值压到 1.0005 与 1.0000，第 5 步最小奇异值仅爬至 0.1582（极因子误差 0.8418）；Muon 调优系数用 [0.7, 1.3] 轻微抖动换取将极小奇异值 0.0050 猛抬 140 倍至 0.7020，把 200 倍条件数一举压到 1.65（极因子误差 0.4453）。

### 4.5 实验五：Reddi et al. (2018) Adam 非收敛反例复现

在区间 $`[-1, 1]`$ 上运行周期线性损失（$`t \equiv 1 \pmod 3`$ 梯度 +10，余下两步 -1，真最优 $`x^* = -1.0`$），取 $`\eta_t = 1/\sqrt{t}, \beta_1 = 0, \beta_2 = 0.001`$ 迭代 3000 步：标准 Adam 因短期遗忘大梯度滑向最差边界 $`x_{3000} = +1.0000`$，而锁定历史最大二阶矩的 AMSGrad 收敛至 $`x_{3000} = -0.9963`$。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】从 Adam 到 AdamW 与 Cosine Annealing：大语言模型训练底座

Kingma 与 Ba 在 ICLR 2015 提出 Adam [[9]](https://arxiv.org/abs/1412.6980) 后，视觉任务长期存在「Adam 训得快但泛化弱于 SGD+Momentum」的困惑。Loshchilov 与 Hutter 在 ICLR 2019 [[11]](https://arxiv.org/abs/1711.05101) 指出根源在于主流库把 L2 惩罚混入 Adam 梯度，令最优正则系数随学习率与梯度方差耦合漂移。改为解耦的 AdamW 并结合 Cosine Annealing 退火 [[12]](https://arxiv.org/abs/1608.03983) 后，泛化缺口大幅收窄。现代大模型预训练进一步形成两项基于随机逼近的惯例：前期线性 Warmup 抵御冷启动高曲率与二阶矩冷样本震荡；将 $`\beta_2`$ 从 0.999 调低至 0.95，以加快梯度尖峰后的曲率重适配。

### 5.2 【公开案例】从 NanoGPT 竞速到 Moonlight MoE：Muon 跨越规模门槛的两处修正

2024 年末，Keller Jordan 等人发布 Muon 并在 NanoGPT 与 CIFAR-10 竞速中刷新纪录 [[15]](https://kellerjordan.github.io/posts/muon/)，但早期版本未加权重衰减、尚未经大规模预训练验证。2025 年初，Liu 等人（Moonshot AI）在《Muon is Scalable for LLM Training》[[16]](https://arxiv.org/abs/2502.16982) 中定位了两处扩展瓶颈并给出解法：（1）显式补齐解耦权重衰减以防长周期权重范数漂移；（2）按矩阵尺寸对齐每参数更新的 RMS 尺度，使学习率与权重衰减可直接从已验证的 AdamW 配方迁移。

凭借这两项修正与通信高效实现，作者用 Muon 训练了 3B 激活 / 16B 总参数的 MoE 模型 Moonlight（5.7T tokens），在计算最优缩放实验中展现约两倍于 AdamW 的算力效率 [[16]](https://arxiv.org/abs/2502.16982)。同时，两项工作均严格遵守模块化对偶边界 [[14]](https://arxiv.org/abs/2410.21265)：只对隐藏层 2D 权重用 Muon，词表 Embedding、输出分类头与 1D 归一化层全部留给 AdamW。

### 5.3 【示意】十亿参数 Transformer 的混合优化器切分与排障

以下为按机制构造的示意算例。设某 1.5B 解码器 Transformer 含 1.24B 的 2D 隐藏矩阵参数与 0.26B 的 Embedding/输出头/1D RMSNorm 参数。全网 FP32 状态 AdamW 需存两份矩缓存，共占用 $`1.5 \times 10^9 \times 2 \times 4 = 12.0\text{ GB}`$；按模块化对偶切分为「1.24B 走 Muon + 0.26B 走 AdamW」后，优化器状态显存降至 $`(1.24 \times 1 + 0.26 \times 2) \times 4 = 7.04\text{ GB}`$，直接省下 4.96 GB（41.3%）。

训练排障也可直接对号入座：若中后期损失横盘大幅抖动、梯度范数稳而不降，属于常数步长稳态噪声球现象，应启动退火阶段压缩步长而非拉长平台期；若切换 Muon 后低频词困惑度恶化，多半是参数分组误将稀疏查表型的 `embed_tokens` 或 `lm_head` 划进 Muon，将其退回 AdamW 组即可消除全局正交串扰。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：Robbins-Monro 要求步长持续趋零，为何大模型训练却长期保持高学习率、仅在末期退火？**

$`1/k`$ 是单峰凸目标无限步渐近收敛的充分条件；有限预算的非凸深网若开局猛砍步长，还没越过鞍点与高损高原就会停滞。Warmup + 高平台 + 末期退火（Cosine 或 WSD）是分阶段运用 RM 机理：前中期借大步长迅速洗掉初值偏差、借噪声球逃出尖锐局部坑；末期再衰减步长，把噪声球半径压扁落入宽盆地谷底。

**Q2：既然小批量方差按 $`1/B`$ 衰减，为何不把 batch size 拉到硬件极限？**

一是临界批量制约：一旦批量噪声已远小于真梯度模长平方，继续翻倍 $`B`$ 几乎不再减少收敛步数，算力回报断崖下降；二是隐式正则化退化：噪声温度 $`\eta / B`$ 过低会削弱逃离尖锐极小值的能力，造成训练损失低而验证集泛化变差。

**Q3：Adam 在极简凸反例里都能发散到最差解，为何工业界仍用 AdamW 而不是 AMSGrad？**

第 4.5 节反例依赖极小 $`\beta_2 = 0.001`$ 的瞬间遗忘，而工程标配 $`\beta_2 \in [0.95, 0.999]`$ 具备数十至上千步记忆窗口。AMSGrad 永久锁死历史最大二阶矩，非凸深网初期偶发一次梯度尖峰就会把后续几十万步的有效学习率永久压死；工业界更倾向用 Warmup + 梯度裁剪 + 解耦衰减的 AdamW 换取非平稳适应性。

**Q4：Muon 仅用 5 步矩阵乘就近似极分解，为何不能接管词表 Embedding 与输出头？**

由模块化对偶决定 [[14]](https://arxiv.org/abs/2410.21265) [[15]](https://kellerjordan.github.io/posts/muon/)：隐藏矩阵把稠密向量映到稠密向量，控制激活变化的恰是谱范数；而词表 Embedding 接收 one-hot 索引，相当于 $`V`$ 个稀疏词向量的独立查表，高频词与生僻词更新频次悬殊，天然需要 AdamW 的逐行自适应缩放。输出头直连 Softmax 概率分布，几何亦异于隐藏线性层，硬套 Muon 必然串扰掉点。

**Q5：本章的 Robbins-Monro、Dvoretzky 与后续强化学习的 TD、Q-learning 是什么关系？**

前者是抽象收敛定理，后者是具体实例化 [[3]](https://doi.org/10.1007/978-981-97-3944-8)。求解贝尔曼方程 $`v_\pi(s) = \mathbb{E}[R + \gamma v_\pi(S') \mid s]`$ 等价于求 $`g(v) = v - \mathbb{E}[R + \gamma v(S')] = 0`$ 的根；单步采样 TD 误差 $`r + \gamma v(s') - v(s)`$ 正是 $`-g(v)`$ 的含噪观测，代入 RM 递归即得 TD(0)。[MATH-18](./18-monte-carlo-and-temporal-difference.md) 将把 Dvoretzky 定理与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 压缩映射合龙，完成无模型 RL 收敛证明。

### 6.2 优化器选型决策树与工程师自检清单

![按张量形态与梯度稀疏度，三步选定优化器与调度策略](assets/10-stochastic-approximation-and-modern-optimizers/fig-06.svg)

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 步长与退火 | 末期是否安排衰减以压缩稳态噪声球 | 损失进平台后长期大幅震荡不降 |
| 2 | 冷启动保护 | 初期是否配线性 Warmup 与梯度裁剪 | 前几百步出现 NaN 或损失尖峰 |
| 3 | 解耦权重衰减 | 自适应优化器是否确认用 AdamW 而非 L2 | 调学习率时正则强度同步漂移 |
| 4 | 免衰减豁免 | Bias 与 1D Norm 权重是否排除权重衰减 | 归一化缩放因子被不当压小 |
| 5 | 批大小与步长 | 扩大全局 batch 后是否同步校正学习率与预热 | 吞吐翻倍但同 epoch 精度掉点 |
| 6 | 二阶矩窗口 | 非平稳大模型训练中 $`\beta_2`$ 是否适配（如 0.95） | 遇梯度尖峰后恢复极慢或震荡 |
| 7 | Muon 张量分组 | 是否严格隔离 2D 隐藏矩阵与词表/输出头/1D 层 | 词表嵌入串扰、困惑度劣于基线 |
| 8 | Muon 缩放扩展 | 大规模用 Muon 是否补齐衰减与 RMS 尺度对齐 | 长周期权重范数膨胀、超参难迁 |

---

## 延伸阅读

- **确定性曲率与强凸边界**：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) 给出无噪下 $`\eta < 2/L`$ 阈值与对偶推导。
- **确定性不动点与压缩算子**：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) 与本章 Dvoretzky 定理合构成强化学习收敛理论双支柱。
- **Transformer 层级几何**：[MATH-11｜现代AI架构与生成｜注意力机制与 Transformer 几何：核视角、Softmax 温度、RoPE 与低秩 KV](./11-transformer-attention-and-rope-geometry.md) 接续剖析注意力投影与旋转位置编码的矩阵几何。
- **随机逼近的强化学习落地**：[MATH-18｜决策与强化学习对齐｜无模型学习：蒙特卡洛、时序差分 TD、Sarsa 与 Q-learning 的收敛分析](./18-monte-carlo-and-temporal-difference.md) 直接调用本章 RM 与 Dvoretzky 框架证明 TD/Q-learning 收敛。

---

## 参考文献

[1] Herbert Robbins and Sutton Monro. A Stochastic Approximation Method (1951) [https://doi.org/10.1214/aoms/1177729586](https://doi.org/10.1214/aoms/1177729586)

[2] Aryeh Dvoretzky. On Stochastic Approximation (1956) [https://projecteuclid.org/euclid.bsmsp/1200501645](https://projecteuclid.org/euclid.bsmsp/1200501645)

[3] Shiyu Zhao. Mathematical Foundations of Reinforcement Learning (2025) [https://doi.org/10.1007/978-981-97-3944-8](https://doi.org/10.1007/978-981-97-3944-8)

[4] Léon Bottou, Frank E. Curtis, and Jorge Nocedal. Optimization Methods for Large-Scale Machine Learning (2018) [https://doi.org/10.1137/16M1080173](https://doi.org/10.1137/16M1080173)

[5] Boris T. Polyak. Some methods of speeding up the convergence of iteration methods (1964) [https://doi.org/10.1016/0041-5553%2864%2990137-5](https://doi.org/10.1016/0041-5553%2864%2990137-5)

[6] Ilya Sutskever, James Martens, George Dahl, and Geoffrey Hinton. On the importance of initialization and momentum in deep learning (2013) [https://proceedings.mlr.press/v28/sutskever13.html](https://proceedings.mlr.press/v28/sutskever13.html)

[7] John Duchi, Elad Hazan, and Yoram Singer. Adaptive Subgradient Methods for Online Learning and Stochastic Optimization (2011) [https://jmlr.org/papers/v12/duchi11a.html](https://jmlr.org/papers/v12/duchi11a.html)

[8] Tijmen Tieleman and Geoffrey Hinton. Lecture 6.5-rmsprop: Divide the gradient by a running average of its recent magnitude (2012) [https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)

[9] Diederik P. Kingma and Jimmy Ba. Adam: A Method for Stochastic Optimization (2015) [https://arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980)

[10] Sashank J. Reddi, Satyen Kale, and Sanjiv Kumar. On the Convergence of Adam and Beyond (2018) [https://arxiv.org/abs/1904.09237](https://arxiv.org/abs/1904.09237)

[11] Ilya Loshchilov and Frank Hutter. Decoupled Weight Decay Regularization (2019) [https://arxiv.org/abs/1711.05101](https://arxiv.org/abs/1711.05101)

[12] Ilya Loshchilov and Frank Hutter. SGDR: Stochastic Gradient Descent with Warm Restarts (2017) [https://arxiv.org/abs/1608.03983](https://arxiv.org/abs/1608.03983)

[13] Jeremy Bernstein and Laker Newhouse. Old Optimizer, New Norm: An Anthology (2024) [https://arxiv.org/abs/2409.20325](https://arxiv.org/abs/2409.20325)

[14] Jeremy Bernstein and Laker Newhouse. Modular Duality in Deep Learning (2024) [https://arxiv.org/abs/2410.21265](https://arxiv.org/abs/2410.21265)

[15] Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks (2024) [https://kellerjordan.github.io/posts/muon/](https://kellerjordan.github.io/posts/muon/)

[16] Jingyuan Liu et al. Muon is Scalable for LLM Training (2025) [https://arxiv.org/abs/2502.16982](https://arxiv.org/abs/2502.16982)

---

上一篇：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) · [目录](./README.md) · 下一篇：[MATH-11｜现代AI架构与生成｜注意力机制与 Transformer 几何：核视角、Softmax 温度、RoPE 与低秩 KV](./11-transformer-attention-and-rope-geometry.md)
