# MATH-11｜现代AI架构与生成｜注意力机制与 Transformer 几何：核视角、Softmax 温度、RoPE 与低秩 KV

> **一句话**：Transformer 的注意力层是以内积核为权重、以 Softmax 温度控制熵的动态非参数回归器；位置信息靠 $`SO(2)`$ 块对角旋转群（RoPE）写入相对夹角，而长上下文显存墙靠低秩潜空间与矩阵结合律（GQA / MLA）化解。
>
> 🎯 **这篇解决什么问题**：
> - 为什么缩放点积注意力必须除以 $`\sqrt{d_k}`$ 而非 $`d_k`$ 或不除，去掉这一项后高维内积如何让 Softmax 熵坍缩、梯度断流；
> - 为什么从 Nadaraya-Watson 核回归出发，调换一次矩阵乘法结合顺序就能把复杂度从 $`O(N^2 d)`$ 压到 $`O(N d^2)`$，以及线性注意力在长序列上付出的容量代价；
> - 为什么 RoPE 仅对各位置做绝对旋转却让内积严格只依赖相对距离 $`n-m`$，以及直接外推为何失灵、PI / NTK / YaRN 如何按频谱修复；
> - 为什么 32 层 4096 维模型在 128K 上下文下仅 KV Cache 就占 64.00 GiB，以及 DeepSeek MLA 为何既能压至 4.50 GiB 又必须解耦 RoPE。
>
> 阅读路径与实证说明：第 1 章给出三个工程卡点；第 2–3 章建立核回归、Boltzmann 温度、多头子空间形式化模型并证明三条核心定理；第 4 章以纯 Python 标准库给出五组实证；第 5–6 章剖析公开论文案例、长上下文示意与 Q&A。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（方差守恒与梯度存活）**：若查询与键分量独立服从标准正态分布，内积 $`\mathbf{q}^\top\mathbf{k}`$ 方差严格等于 $`d_k`$；不除以 $`\sqrt{d_k}`$ 会将 Softmax 推入 one-hot 饱和区，令雅可比矩阵 $`\mathbf{J}=\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top`$ 趋近零矩阵 [[1]](https://arxiv.org/abs/1706.03762)。
  - 在 $`N=64, d_k=4096`$ 实测中，未缩放使平均香农熵由 3.6968 塌缩至 0.0699 nats，$`\|\mathbf{J}\|_F`$ 跌为缩放版的五分之一。
- **结论 2（温度控熵与核回归结合律）**：温度 $`\tau`$ 下的 Softmax 即能级为 $`-z_j`$ 的 Boltzmann 分布，满足 $`\mathrm{d}H/\mathrm{d}\tau = \mathrm{Var}_p(z)/\tau^3 \ge 0`$。
  - 将指数核替换为显式正特征映射 $`\phi(\mathbf{q})^\top\phi(\mathbf{k})`$，即可把 Nadaraya-Watson 核回归 [[3]](https://doi.org/10.1137/1109020) [[4]](https://arxiv.org/abs/1908.11775) 由 $`O(N^2 d)`$ 降为 $`O(N d^2)`$ 递归形式 [[5]](https://arxiv.org/abs/2006.16236)。
- **结论 3（多头拆分的低秩瓶颈）**：多头注意力把检索拆入 $`n_h`$ 个 $`d_h`$ 维子空间，但单头打分矩阵 $`\mathbf{Q}_i\mathbf{K}_i^\top`$ 的秩被锁死在 $`d_h`$，当 $`d_h < N`$ 时存在表达瓶颈 [[7]](https://arxiv.org/abs/2002.07028)。
- **结论 4（RoPE 旋转群与频谱外推）**：RoPE 借 $`SO(2)`$ 分块正交矩阵实现 $`\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}`$，在绝对旋转接口下严格保证相对内积不变（8 维实测最大误差 $`8.882 \times 10^{-16}`$）[[8]](https://arxiv.org/abs/2104.09864)。
  - 扩窗时 YaRN 保留高频外推、内插低频，并配温度缩放 $`\sqrt{1/t}=0.1\ln(s)+1`$ [[11]](https://arxiv.org/abs/2309.00071)。
- **结论 5（低秩 KV 与非交换解耦）**：32 层、$`d_{\text{model}}=4096`$、BF16、128K 口径下，MHA / GQA-8 / MQA / MLA（$`d_c=512, d_R=64`$）的 KV Cache 分别为 64.00 / 16.00 / 2.00 / 4.50 GiB。
  - MLA 在推理期将 $`\mathbf{W}^{UK}`$ 吸收进 $`\mathbf{W}^Q`$、$`\mathbf{W}^{UV}`$ 吸收进 $`\mathbf{W}^O`$，且因 $`\mathbf{R}_{n-m}`$ 与 $`\mathbf{W}^{UK}`$ 不可交换而必须解耦 RoPE [[14]](https://arxiv.org/abs/2405.04434)。

本篇开启第三卷「现代 AI 架构与生成」，串联 [MATH-03](./03-linear-algebra-operators-and-svd.md) 的正交旋转与低秩分解、[MATH-06](./06-information-theory-entropy-and-kl.md) 的香农熵、[MATH-07](./07-calculus-autodiff-and-backprop.md) 的雅可比反向传播与 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 的凸共轭对偶，并铺垫 [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md) 的高维残差流与 [MATH-14](./14-floating-point-precision-and-numerical-stability.md) 的 FlashAttention 在线 Softmax。

![未缩放点积令高维注意力熵坍缩，除以 √dₖ 稳住梯度](assets/11-transformer-attention-and-rope-geometry/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 缩放、位置与显存为何成为三大硬墙 | 内积方差、置换等变、带宽模型 | 梯度消失、扩窗失效、128K 显存墙 |
| 第 2 章 | 如何从核回归与统计力学看懂注意力 | Boltzmann 分布、凸共轭、核平滑、矩阵秩 | 温度调参、线性注意力、头宽选择 |
| 第 3 章 | 三大核心机制的严格定理与证明是什么 | Softmax 雅可比、$`SO(2)`$ 群、权重吸收 | $`1/\sqrt{d_k}`$、RoPE/YaRN、MLA 解耦 |
| 第 4 章 | 五组纯 Python 实证如何复算精确边界 | 方差统计、中心差分、正交群与矩阵误差 | 熵坍缩、$`10^{-16}`$ 误差、14.22× 压缩 |
| 第 5 章 | 真实论文突破与并发规划如何落地 | 基准对比、频谱缩放、单卡容量模型 | Transformer、YaRN、GQA/MLA 实战 |
| 第 6 章 | 高频误区如何澄清、评审检查什么 | 缩放阶次、非交换性、预填充 vs 解码 | 六问 Q&A 与八项自检清单 |

---

## 第 1 章 · 动机与直觉：为什么工程上会在缩放、位置与显存三处撞墙

注意力层写成矩阵乘法只有几行代码，线上却反复在三个位置暴露失效：训练初期梯度停滞、输入超出训练长度后输出混乱、上下文拉到 128K 时显存先于算力耗尽。这三个现象共享同一套概率与线性代数根源。

### 1.1 动机算例一：删掉 $`1/\sqrt{d_k}`$ 后，高维点积为何锁死梯度

设两个 4096 维向量 $`\mathbf{q}, \mathbf{k}`$ 的每个坐标独立抽自标准正态分布 $`\mathcal{N}(0,1)`$。虽然每项均值为 0，但 4096 项独立随机变量求和的典型幅度由标准差决定，恰好为 $`\sqrt{4096} = 64`$。当 64 个候选键的打分散布在 $`[-150, +150]`$ 区间，经指数函数放大后，前两名只要相差 20 分，权重比就高达 $`e^{20} \approx 4.85 \times 10^8`$。Softmax 瞬间退化为近似 one-hot 的硬开关：最大项吃掉几乎全部概率，其余归零。硬开关局部斜率为零，反向传播的梯度就在这里中断。

### 1.2 动机算例二：纯注意力分不清语序，位置外推为何一越界就失灵

将「猫、追、狗」与打乱后的「狗、追、猫」输入无位置编码的双向自注意力，输出只会跟着发生同样的行置换——自注意力天生是无序集合算子（置换等变性）。早期在词向量上叠加绝对位置向量 $`\mathbf{p}_m`$：一旦推理长度超出训练窗口（如 4K 推到 8K），网络就会撞上从未训练过的绝对坐标或未闭合的低频相位，导致长程打分剧烈失真 [[10]](https://arxiv.org/abs/2306.15595) [[11]](https://arxiv.org/abs/2309.00071)。

### 1.3 动机算例三：权重装得下，KV Cache 先一步撑爆显存与带宽

自回归解码每生成一个新 token，都要用当前查询去检索全部历史键和值，因此历史 K/V 必须常驻显存。以 32 层、$`d_{\text{model}}=4096`$、32 头（$`d_h=128`$）、BF16（2 字节）计算：单 token 单层占 $`2 \times 32 \times 128 \times 2 = 16`$ KiB，32 层合计 512 KiB/token。上下文拉到 128K（131,072 tokens）时，单条请求的 KV Cache 就占 64.00 GiB。80 GiB 加速器装完权重后连单路满窗并发都塞不下，且每吐 1 个 token 都要把这 64 GiB 完整搬过 HBM，硬件全程卡死在显存带宽墙上 [[12]](https://arxiv.org/abs/1911.02150)。

---

## 第 2 章 · 形式化定义与几何/核函数视角

### 2.1 缩放点积注意力、凸包约束与置换等变性

早期 RNN 编码器试图将整句源文本压进单个定长向量，Bahdanau 等人（2015）提出软对齐注意力打破这一瓶颈 [[2]](https://arxiv.org/abs/1409.0473)。Vaswani 等人（2017）进一步彻底去除循环与卷积，定义缩放点积注意力 [[1]](https://arxiv.org/abs/1706.03762)。给定输入 $`\mathbf{X} \in \mathbb{R}^{N \times d_{\text{model}}}`$ 及投影矩阵 $`\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V`$，令 $`\mathbf{Q}=\mathbf{X}\mathbf{W}_Q`$、$`\mathbf{K}=\mathbf{X}\mathbf{W}_K`$、$`\mathbf{V}=\mathbf{X}\mathbf{W}_V`$：

$$
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

其中因果掩码 $`\mathbf{M}`$ 在 $`j > i`$ 处取 $`-\infty`$。注意力权重矩阵 $`\mathbf{A}`$ 是行随机矩阵（每行落在概率单纯形 $`\Delta^{N-1}`$ 内），直接带来两条几何性质：

1. **凸包约束**：输出 $`\mathbf{o}_i = \sum_j A_{ij}\mathbf{v}_j`$ 必落在值向量集 $`\{\mathbf{v}_j\}`$ 的凸包内，满足 $`\|\mathbf{o}_i\|_2 \le \max_j \|\mathbf{v}_j\|_2`$；真正把表示搬离凸包并做跨维非线性变换的，是后续的输出投影 $`\mathbf{W}_O`$、残差流与 FFN。
2. **置换等变性**：无掩码时，对任意置换矩阵 $`\mathbf{P}`$（满足 $`\mathbf{P}^\top\mathbf{P}=\mathbf{I}`$），逐行 Softmax 与行列置换可交换，故：

$$
\mathrm{Attention}(\mathbf{P}\mathbf{Q}, \mathbf{P}\mathbf{K}, \mathbf{P}\mathbf{V}) = \mathbf{P}\,\mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{P}^\top \mathbf{P}\mathbf{V} = \mathbf{P}\,\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
$$

这证明纯注意力无法区分元素顺序；即便加下三角因果掩码，也只暴露前缀长度而缺少精确相对距离几何，必须显式注入位置编码。

### 2.2 Softmax 温度 $`\tau`$、凸共轭与 Boltzmann 分布

对某一行打分向量 $`\mathbf{z} \in \mathbb{R}^N`$ 引入温度 $`\tau > 0`$：

$$
p_j(\tau) = \frac{\exp(z_j / \tau)}{Z(\tau)}, \qquad Z(\tau) = \sum_{l=1}^{N} \exp(z_l / \tau)
$$

把 $`E_j = -z_j`$ 视为能级，上式即统计力学 Boltzmann 分布，$`Z(\tau)`$ 为配分函数。结合 [MATH-06](./06-information-theory-entropy-and-kl.md) 香农熵 $`H(\mathbf{p})`$ 与 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 凸共轭对偶，平滑最大值（Log-Sum-Exp）满足变分恒等式：

$$
\tau \ln \sum_{j=1}^N \exp(z_j / \tau) = \max_{\mathbf{p} \in \Delta^{N-1}} \left\{ \sum_{j=1}^N p_j z_j + \tau H(\mathbf{p}) \right\}
$$

且唯一极值点正是 $`\mathbf{p}(\tau)`$：温度 $`\tau`$ 决定在「挑最大分」与「保持高熵平滑」之间的权重。由 $`H(\tau) = \ln Z(\tau) - \frac{1}{\tau}\mathbb{E}_p[z]`$ 及 $`\frac{\mathrm{d}}{\mathrm{d}\tau}\ln Z(\tau) = -\frac{1}{\tau^2}\mathbb{E}_p[z]`$、$`\frac{\mathrm{d}}{\mathrm{d}\tau}\mathbb{E}_p[z] = -\frac{\mathrm{Var}_p(z)}{\tau^2}`$，一阶项精确抵消，导出单调增熵恒等式：

$$
\frac{\mathrm{d} H(\tau)}{\mathrm{d}\tau} = \frac{\mathrm{Var}_p(z)}{\tau^3} \ge 0
$$

因此 $`\tau \to 0^+`$ 趋向 one-hot（$`H \to 0`$），$`\tau \to +\infty`$ 趋向均匀池化（$`H \to \ln N`$）。不除 $`\sqrt{d_k}`$ 等价于在 $`d_k = 4096`$ 时强行施加 $`\tau = 1/64`$ 的超低温冻结。

![降低温度 τ 令注意力权重急剧尖锐，高 τ 趋向均匀分布](assets/11-transformer-attention-and-rope-geometry/fig-02.svg)

如图 fig-02，同一组 $`5 \times 5`$ 打分在 $`\tau = 0.2`$ 下几乎全坍缩至对角主峰（行平均熵 0.261 nats，首行最大权重 0.99），而在 $`\tau = 1.0`$ 下柔和覆盖相邻语义位置（行平均熵 1.440 nats，首行最大权重 0.49）。

### 2.3 Nadaraya-Watson 非参数核回归与线性注意力

记正核函数 $`\kappa(\mathbf{q}, \mathbf{k}) = \exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_k})`$，第 $`i`$ 个输出恰是 Nadaraya（1964）提出的非参数核回归平滑器 [[3]](https://doi.org/10.1137/1109020)，Tsai 等人（2019）将其确立为 Transformer 注意力的统一视角 [[4]](https://arxiv.org/abs/1908.11775)：

$$
\mathbf{o}_i = \frac{\sum_{j=1}^N \kappa(\mathbf{q}_i, \mathbf{k}_j)\,\mathbf{v}_j}{\sum_{j=1}^N \kappa(\mathbf{q}_i, \mathbf{k}_j)}
$$

键-值对充当即时样本集，查询 $`\mathbf{q}_i`$ 按核相似度做局部回归；当键经归一化具备近似恒定范数时，缩放指数核与高斯径向基核等价，$`\sqrt{d_k}`$ 即核带宽。然而指数核的泰勒展开 $`\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_k}) = \sum_{r=0}^\infty \frac{1}{r! d_k^{r/2}}\langle \mathbf{q}^{\otimes r}, \mathbf{k}^{\otimes r}\rangle`$ 对应无穷维特征空间，迫使标准注意力先算 $`N \times N`$ 矩阵，复杂度为 $`O(N^2 d)`$。

Katharopoulos 等人（2020）改用有限维正特征映射 $`\phi(\mathbf{x}) = \mathrm{elu}(\mathbf{x}) + 1 \in \mathbb{R}_+^m`$，借矩阵乘法结合律把 $`(\boldsymbol{\Phi}(\mathbf{Q})\boldsymbol{\Phi}(\mathbf{K})^\top)\mathbf{V}`$ 重排为 $`\boldsymbol{\Phi}(\mathbf{Q})(\boldsymbol{\Phi}(\mathbf{K})^\top\mathbf{V})`$ [[5]](https://arxiv.org/abs/2006.16236)：

$$
\mathbf{o}_i = \frac{\phi(\mathbf{q}_i)^\top \left(\sum_{j=1}^N \phi(\mathbf{k}_j)\mathbf{v}_j^\top\right)}{\phi(\mathbf{q}_i)^\top \left(\sum_{j=1}^N \phi(\mathbf{k}_j)\right)}
$$

复杂度立刻降至 $`O(N m d_v)`$（当 $`m=d_v=d`$ 时为 $`O(N d^2)`$）。在因果解码中，前缀状态 $`\mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\mathbf{v}_t^\top`$ 与 $`\mathbf{z}_t = \mathbf{z}_{t-1} + \phi(\mathbf{k}_t)`$ 以恒定 $`O(m d_v)`$ 空间递归推进，使线性注意力与 RNN 同构。

若要无偏逼近 Softmax 指数核，Choromanski 等人（2021）在 Performer 中引入正交随机特征 FAVOR+，以严格非负映射避免分母趋零失稳 [[6]](https://arxiv.org/abs/2009.14794)。但无论确定性或随机映射，将长度为 $`N`$ 的历史压缩进固定 $`m \times d_v`$ 矩阵必然受限于特征秩 $`m`$，当超长上下文需精确回忆的独立条目超过 $`m`$ 时便会产生线性串扰。

### 2.4 多头注意力的低秩子空间分解与表达瓶颈

多头注意力将输入并行投射到 $`n_h`$ 个 $`d_h = d_{\text{model}}/n_h`$ 维子空间，按头求和写为 [[1]](https://arxiv.org/abs/1706.03762)：

$$
\mathrm{MHA}(\mathbf{X}) = \sum_{i=1}^{n_h} \mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_i^Q (\mathbf{W}_i^K)^\top \mathbf{X}^\top}{\sqrt{d_h}}\right) \mathbf{X}\mathbf{W}_i^V \mathbf{W}_i^O
$$

每个头对应两组秩不超过 $`d_h`$ 的双线性算子 $`\mathbf{W}_i^{QK} = \mathbf{W}_i^Q(\mathbf{W}_i^K)^\top`$（检索电路）与 $`\mathbf{W}_i^{VO} = \mathbf{W}_i^V\mathbf{W}_i^O`$（特征搬运电路）。

然而单头打分矩阵 $`\mathbf{S}_i = \mathbf{Q}_i\mathbf{K}_i^\top \in \mathbb{R}^{N \times N}`$ 的秩必受限于 $`\mathrm{rank}(\mathbf{S}_i) \le \min(N, d_h)`$。Bhojanapalli 等人（2020）证明：若盲目增加头数把 $`d_h`$ 压得远小于序列长度 $`N`$，单个头将陷入结构性低秩瓶颈，无法表示一般满秩对齐模式 [[7]](https://arxiv.org/abs/2002.07028)。这正是现代模型普遍将单头维度稳定在 64 或 128 的代数原因。

---

## 第 3 章 · 核心定理推导：方差缩放、RoPE 旋转群与 MLA 权重吸收

### 3.1 定理 1：点积方差缩放与 Softmax 雅可比梯度消失

**定理 1（缩放点积方差守恒与 Softmax 雅可比退化定理）**
设 $`\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}`$ 各分量相互独立且满足 $`\mathbb{E}[q_r]=\mathbb{E}[k_r]=0`$、$`\mathrm{Var}(q_r)=\mathrm{Var}(k_r)=1`$。则：
1. 内积 $`Z=\mathbf{q}^\top\mathbf{k}`$ 满足 $`\mathbb{E}[Z]=0`$、$`\mathrm{Var}(Z)=d_k`$；唯一保持单位方差的正缩放因子为 $`1/\sqrt{d_k}`$。
2. 对 $`\mathbf{p}=\mathrm{softmax}(\mathbf{z}) \in \mathbb{R}^N`$，雅可比 $`\mathbf{J}=\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top`$ 对称半正定，满足 $`\mathbf{J}\mathbf{1}=\mathbf{0}`$，且 $`\|\mathbf{J}\|_F^2 = \sum_{j=1}^N p_j^2 - 2\sum_{j=1}^N p_j^3 + (\sum_{j=1}^N p_j^2)^2`$。
3. 当 $`p_{\max}=1-\varepsilon`$（$`\varepsilon \to 0^+`$）时，$`\|\mathbf{J}\|_F = O(\varepsilon) \to 0`$，反向传播梯度随之归零。

**证明**

对结论 1：因独立性，$`\mathbb{E}[q_r k_r]=0`$，不同维度交叉协方差为 0，单维方差 $`\mathrm{Var}(q_r k_r)=\mathbb{E}[q_r^2]\mathbb{E}[k_r^2]=1`$，相加得 $`\mathrm{Var}(Z)=d_k`$。由 $`\mathrm{Var}(cZ)=c^2 d_k=1`$ 得 $`c=1/\sqrt{d_k}`$。

对结论 2：对 $`p_i=e^{z_i}/\sum_l e^{z_l}`$ 求偏导得 $`J_{ij}=p_i(\delta_{ij}-p_j)`$。对任意 $`\mathbf{u}\in\mathbb{R}^N`$，$`\mathbf{u}^\top\mathbf{J}\mathbf{u}=\sum_j p_j u_j^2-(\sum_j p_j u_j)^2=\mathrm{Var}_p(u)\ge 0`$，故半正定；且 $`(\mathbf{J}\mathbf{1})_i=p_i-p_i\sum_j p_j=0`$（平移不变性）。展开平方和：

$$
\|\mathbf{J}\|_F^2 = \sum_{i=1}^N(p_i-p_i^2)^2 + \sum_{i\neq j}p_i^2p_j^2 = \sum_{i=1}^N p_i^2 - 2\sum_{i=1}^N p_i^3 + \left(\sum_{i=1}^N p_i^2\right)^2
$$

对结论 3：设 $`p_1=1-\varepsilon`$，余项和 $`\sum_{j\ge 2} p_j=\varepsilon`$，则 $`s_2=\sum_{j\ge 2} p_j^2 \le \varepsilon^2`$，直接放缩得 $`\|\mathbf{J}\|_F^2 \le \varepsilon^2 + 2\varepsilon^2 + \varepsilon^2 + \varepsilon^4 = 4\varepsilon^2+\varepsilon^4`$，故 $`\|\mathbf{J}\|_F = O(\varepsilon)\to 0`$。结合注意力反向 VJP（衔接 [MATH-07](./07-calculus-autodiff-and-backprop.md)），记上游梯度 $`\mathbf{G}_O=\partial\mathcal{L}/\partial\mathbf{O}`$：

$$
\mathbf{G}_V = \mathbf{A}^\top\mathbf{G}_O, \qquad \mathbf{G}_A = \mathbf{G}_O\mathbf{V}^\top, \qquad (\mathbf{G}_S)_{ij} = A_{ij}\!\left((\mathbf{G}_A)_{ij} - \sum_{l=1}^N A_{il}(\mathbf{G}_A)_{il}\right), \qquad \mathbf{G}_Q = \frac{1}{\sqrt{d_k}}\mathbf{G}_S\mathbf{K}
$$

当第 $`i`$ 行趋近 one-hot（$`A_{i1}\to 1`$），非主峰处外层因子 $`A_{ij}\to 0`$，主峰处括号内两项精确抵消，整行 $`(\mathbf{G}_S)_i\to\mathbf{0}`$，彻底锁死查询与键的权重更新。证毕。

这一闭式式也解释了第 4.1 节的一个反直觉现象：未缩放的 $`\|\mathbf{J}\|_F`$ 在 $`d_k`$ 从 4 升到 16 时先略微上扬（0.2508 升至 0.2767），随后才跌向零。因为均匀分布处 $`\|\mathbf{J}\|_F \approx 1/\sqrt{N}=0.124`$，双半峰 $`(0.5, 0.5, 0,\dots)`$ 处达极大值 0.5；维度继续放大才把分布推过峰值、坠入极寒饱和区。

### 3.2 定理 2：RoPE $`SO(2)`$ 块对角旋转群与长上下文频谱缩放

Su 等人（2021）在 RoFormer 中将偶数维向量拆成 $`d/2`$ 个正交二维平面，按几何递减频率 $`\theta_j = B^{-2j/d}`$（经典取 $`B=10000`$）在每个平面施加二维正交旋转 [[8]](https://arxiv.org/abs/2104.09864)：

$$
\mathbf{R}^{(2)}(m\theta) = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix}, \qquad \mathbf{R}_m = \mathrm{diag}\!\Bigl(\mathbf{R}^{(2)}(m\theta_0), \dots, \mathbf{R}^{(2)}(m\theta_{d/2-1})\Bigr)
$$

**定理 2（RoPE 正交群同态与相对内积不变性定理）**
对任意位置 $`m, n \in \mathbb{Z}`$ 与向量 $`\mathbf{q}, \mathbf{k} \in \mathbb{R}^d`$：
1. **正交保范**：$`\mathbf{R}_m^\top\mathbf{R}_m = \mathbf{I}_d`$，$`\|\mathbf{R}_m\mathbf{q}\|_2 = \|\mathbf{q}\|_2`$；
2. **群同态**：$`\mathbf{R}_m\mathbf{R}_n = \mathbf{R}_{m+n}`$，且 $`\mathbf{R}_m^\top = \mathbf{R}_{-m}`$；
3. **相对内积不变性**：$`(\mathbf{R}_m\mathbf{q})^\top(\mathbf{R}_n\mathbf{k}) = \mathbf{q}^\top\mathbf{R}_{n-m}\mathbf{k}`$，严格只依赖相对距离 $`n - m`$。

**证明**

对单个 $`2\times 2`$ 旋转块应用两角差公式：

$$
\mathbf{R}^{(2)}(a)^\top\mathbf{R}^{(2)}(b) = \begin{pmatrix} \cos a & \sin a \\ -\sin a & \cos a \end{pmatrix}\begin{pmatrix} \cos b & -\sin b \\ \sin b & \cos b \end{pmatrix} = \begin{pmatrix} \cos(b-a) & -\sin(b-a) \\ \sin(b-a) & \cos(b-a) \end{pmatrix} = \mathbf{R}^{(2)}(b-a)
$$

取 $`a=b=m\theta_j`$ 得正交保范；取 $`a=-m\theta_j, b=n\theta_j`$ 得群同态；按块对角结构整体拼合即得 $`\mathbf{R}_m^\top\mathbf{R}_n=\mathbf{R}_{n-m}`$，从而 $`(\mathbf{R}_m\mathbf{q})^\top(\mathbf{R}_n\mathbf{k}) = \mathbf{q}^\top(\mathbf{R}_m^\top\mathbf{R}_n)\mathbf{k} = \mathbf{q}^\top\mathbf{R}_{n-m}\mathbf{k}`$。在复数视角下，第 $`j`$ 平面内积即 $`\mathrm{Re}[(q^{(j)}e^{\mathrm{i}m\theta_j})^*(k^{(j)}e^{\mathrm{i}n\theta_j})]=\mathrm{Re}[(q^{(j)})^*k^{(j)}e^{\mathrm{i}(n-m)\theta_j}]`$。证毕。

![RoPE 同步旋转查询与键，夹角和内积仅由相对位置差决定](assets/11-transformer-attention-and-rope-geometry/fig-03.svg)

图 fig-03 显示，无论置于 $`(m=0, n=3)`$ 还是整体平移至 $`(m=2, n=5)`$，向量长度都落在同一虚线圆周上，夹角恒为 66.5°、内积恒为 1.2728。同时记 $`h_j=(q^{(j)})^*k^{(j)}`$（约定边界 $`h_{d/2}=0`$）与部分和 $`S_{j+1}=\sum_{l=0}^j e^{\mathrm{i}\Delta\theta_l}`$，由 Abel 分部求和 [[8]](https://arxiv.org/abs/2104.09864)：

$$
\left|\sum_{j=0}^{d/2-1} h_j e^{\mathrm{i}\Delta\theta_j}\right| \le \max_j |h_{j+1}-h_j|\sum_{j=0}^{d/2-1}|S_{j+1}|
$$

多频振荡相消带来了整体的远程衰减趋势。更关键的是，各平面波长 $`\lambda_j = 2\pi/\theta_j = 2\pi B^{2j/d}`$ 揭示了长上下文扩窗的四步演进：

1. **直接外推崩溃**：低频平面波长 $`\lambda_j > L`$，训练时未转满一圈，推理伸长 $`s`$ 倍后低频相位落入未见象限，打分失真。
2. **位置插值 PI（Chen et al., 2023）**：全局令 $`m \mapsto m/s`$（即 $`\theta_j \mapsto \theta_j/s`$），把所有相位拉回训练域，理论上界比外推小约 600 倍 [[10]](https://arxiv.org/abs/2306.15595)，但高频局部精细度同步变钝。
3. **NTK-Aware 缩放**：放大基底为 $`B' = B \cdot s^{d/(d-2)}`$，使最高频 $`\theta'_0=1`$ 不动而最低频缩为 $`\theta_{d/2-1}/s`$。
4. **NTK-by-parts 与 YaRN（Peng et al., 2024）**：按原窗口旋转圈数 $`r(j) = L/\lambda_j`$ 划界（LLaMA 取 $`\alpha=1, \beta=32`$）：高频（$`r>\beta`$）保持外推，低频（$`r<\alpha`$）全量插值，中频按斜坡 $`\gamma=(r-\alpha)/(\beta-\alpha)`$ 混合 $`\theta'_j=(1-\gamma)\frac{\theta_j}{s}+\gamma\theta_j`$。
   - 同步在旋转表中乘入温度因子 $`\sqrt{1/t}=0.1\ln(s)+1`$ 校正长窗熵漂移 [[11]](https://arxiv.org/abs/2309.00071)；作为对照，ALiBi（Press et al., 2022）放弃向量旋转，直接在打分矩阵叠加距离惩罚 $`-m_h|i-j|`$ 实现零参外推 [[9]](https://arxiv.org/abs/2108.12409)。

### 3.3 定理 3：KV Cache 低秩压缩与 MLA 权重吸收恒等式

为打破 64.00 GiB 的 KV 显存墙，MQA [[12]](https://arxiv.org/abs/1911.02150) 与 GQA [[13]](https://arxiv.org/abs/2305.13245) 通过跨查询头共享 KV 头降带宽；DeepSeek-V2 的 Multi-head Latent Attention（MLA）则进一步构造联合低秩瓶颈 [[14]](https://arxiv.org/abs/2405.04434)：先将隐状态 $`\mathbf{h}_t \in \mathbb{R}^d`$ 压缩为 $`d_c`$ 维潜向量 $`\mathbf{c}_t^{KV}=\mathbf{W}^{DKV}\mathbf{h}_t`$，再由各头独立升维得 $`\mathbf{k}_{t,i}^C=\mathbf{W}_i^{UK}\mathbf{c}_t^{KV}`$ 与 $`\mathbf{v}_{t,i}^C=\mathbf{W}_i^{UV}\mathbf{c}_t^{KV}`$。

同时，MLA 单独解耦出 $`d_R`$ 维旋转查询 $`\mathbf{q}_{t,i}^R=\mathbf{R}_t\mathbf{W}_i^{QR}\mathbf{h}_t`$ 与跨头共享旋转键 $`\mathbf{k}_t^R=\mathbf{R}_t\mathbf{W}^{KR}\mathbf{h}_t`$，推理仅缓存 $`[\mathbf{c}_s^{KV}; \mathbf{k}_s^R] \in \mathbb{R}^{d_c+d_R}`$。

![KV Cache 从多头复制走向低秩潜向量，单卡撑起长上下文](assets/11-transformer-attention-and-rope-geometry/fig-05.svg)

**定理 3（MLA 推理期权重吸收恒等式与 RoPE 解耦必然性）**
令内容查询 $`\mathbf{q}_{t,i}^C = \mathbf{W}_i^Q\mathbf{h}_t`$，定义推理期离线预融合权重 $`\widetilde{\mathbf{W}}_i^Q = (\mathbf{W}_i^{UK})^\top \mathbf{W}_i^Q \in \mathbb{R}^{d_c \times d}`$ 与 $`\widetilde{\mathbf{W}}_i^O = \mathbf{W}_i^O\mathbf{W}_i^{UV} \in \mathbb{R}^{d \times d_c}`$。则：
1. **打分吸收**：$`(\mathbf{q}_{t,i}^C)^\top\mathbf{k}_{s,i}^C + (\mathbf{q}_{t,i}^R)^\top\mathbf{k}_s^R = (\widetilde{\mathbf{W}}_i^Q\mathbf{h}_t)^\top\mathbf{c}_s^{KV} + (\mathbf{q}_{t,i}^R)^\top\mathbf{k}_s^R`$；
2. **输出吸收**：$`\sum_{i=1}^{n_h}\mathbf{W}_i^O\bigl(\sum_{s=1}^t \alpha_{t,s}^{(i)}\mathbf{v}_{s,i}^C\bigr) = \sum_{i=1}^{n_h}\widetilde{\mathbf{W}}_i^O\bigl(\sum_{s=1}^t \alpha_{t,s}^{(i)}\mathbf{c}_s^{KV}\bigr)`$；
3. **非交换性阻断**：若对 $`\mathbf{k}_{s,i}^C`$ 直接施加 RoPE，内积变为 $`\mathbf{h}_t^\top(\mathbf{W}_i^Q)^\top\mathbf{R}_{s-t}\mathbf{W}_i^{UK}\mathbf{c}_s^{KV}`$；由于 $`\mathbf{R}_{s-t}`$ 依赖位置且与 $`\mathbf{W}_i^{UK}`$ 不满足矩阵乘法交换律，无法离线吸收 $`\mathbf{W}_i^{UK}`$。

**证明**

由转置律与矩阵乘法结合律：

$$
(\mathbf{W}_i^Q\mathbf{h}_t)^\top(\mathbf{W}_i^{UK}\mathbf{c}_s^{KV}) = \mathbf{h}_t^\top(\mathbf{W}_i^Q)^\top\mathbf{W}_i^{UK}\mathbf{c}_s^{KV} = \bigl((\mathbf{W}_i^{UK})^\top\mathbf{W}_i^Q\mathbf{h}_t\bigr)^\top\mathbf{c}_s^{KV} = (\widetilde{\mathbf{W}}_i^Q\mathbf{h}_t)^\top\mathbf{c}_s^{KV}
$$

输出侧由线性算子分配律：

$$
\mathbf{W}_i^O\left(\sum_{s=1}^t \alpha_{t,s}^{(i)}\mathbf{W}_i^{UV}\mathbf{c}_s^{KV}\right) = \mathbf{W}_i^O\mathbf{W}_i^{UV}\left(\sum_{s=1}^t \alpha_{t,s}^{(i)}\mathbf{c}_s^{KV}\right) = \widetilde{\mathbf{W}}_i^O\left(\sum_{s=1}^t \alpha_{t,s}^{(i)}\mathbf{c}_s^{KV}\right)
$$

若将 $`\mathbf{R}_{s-t} \in \mathbb{R}^{d_h \times d_h}`$ 夹在 $`(\mathbf{W}_i^Q)^\top`$ 与 $`\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h \times d_c}`$ 之间，它既随历史位置 $`s`$ 变化，又无法越过降维映射提前与权重合并为与 $`s`$ 无关的常量矩阵，只能每步重算全前缀键。解耦出 64 维共享位置键后，主内容通路无损吸收与低显存缓存得以兼得。证毕。

![MLA 压缩联合潜向量并吸收升维矩阵，推理仅缓存 576 维](assets/11-transformer-attention-and-rope-geometry/fig-04.svg)

如图 fig-04，单层每 token 仅缓存 512 维联合潜向量加 64 维解耦旋转键（共 576 维），较 MHA 的 8192 维压缩 14.22 倍，同时保留全部头各自独立的升维投影自由度。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下五组实证全部由零依赖 Python 标准库（固定随机种子）从零复算，与前文配图及表格逐位一致。

### 4.1 缩放 vs 未缩放点积的方差、香农熵与雅可比范数实测

设定 $`N = 64`$（均匀最大熵 $`\ln 64 = 4.1589`$ nats），对每个 $`d_k`$ 独立采样 40 轮标准正态向量：

```python
def softmax_jacobian_frobenius(probs: list[float]) -> float:
    s2 = sum(p * p for p in probs)
    s3 = sum(p * p * p for p in probs)
    return math.sqrt(max(0.0, s2 - 2.0 * s3 + s2 * s2))
```

| 维度 $`d_k`$ | 未缩放方差 | 缩放方差 | 未缩放熵 $`H`$ | 缩放熵 $`H`$ | 未缩放 $`p_{\max}`$ | 缩放 $`p_{\max}`$ | 未缩放 $`\lVert\mathbf{J}\rVert_F`$ | 缩放 $`\lVert\mathbf{J}\rVert_F`$ |
|---|---|---|---|---|---|---|---|---|
| 4 | 3.60 | 0.8988 | 2.9490 | 3.7469 | 0.2358 | 0.0918 | 0.250789 | 0.174067 |
| 16 | 14.97 | 0.9358 | 1.4097 | 3.7228 | 0.5902 | 0.1029 | 0.276710 | 0.178750 |
| 64 | 63.22 | 0.9878 | 0.5817 | 3.6849 | 0.7913 | 0.1096 | 0.206928 | 0.184019 |
| 256 | 244.23 | 0.9540 | 0.3346 | 3.7156 | 0.8711 | 0.0944 | 0.145186 | 0.178985 |
| 512 | 521.36 | 1.0183 | 0.1941 | 3.6608 | 0.9233 | 0.1172 | 0.096818 | 0.188034 |
| 1024 | 1055.82 | 1.0311 | 0.0986 | 3.6782 | 0.9667 | 0.1116 | 0.048426 | 0.184069 |
| 4096 | 3953.55 | 0.9652 | 0.0699 | 3.6968 | 0.9746 | 0.1047 | 0.036519 | 0.182447 |

缩放后跨三个数量级方差稳在 1.0、香农熵稳在 3.66–3.75 nats、$`\|\mathbf{J}\|_F`$ 稳在 0.174–0.188；未缩放则在 $`d_k=4096`$ 时平均 $`p_{\max}=0.9746`$、熵跌至 0.0699 nats、$`\|\mathbf{J}\|_F`$ 跌至 0.036519。

### 4.2 Softmax 温度扫描与 Boltzmann 导数校验

固定 $`N=64`$ 标准正态打分向量，扫描 $`\tau \in \{0.1, 0.2, 0.5, 1.0, 2.0, 5.0\}`$ 并以 $`\epsilon=10^{-6}`$ 中心差分校验 $`\mathrm{Var}_p(z)/\tau^3`$：

| 温度 $`\tau`$ | 香农熵 $`H(\tau)`$ | 有效支撑数 $`e^{H}`$ | 最大权重 $`p_{\max}`$ | 雅可比 $`\lVert\mathbf{J}\rVert_F`$ | 解析导数 $`\mathrm{d}H/\mathrm{d}\tau`$ |
|---|---|---|---|---|---|
| 0.1 | 0.0108 | 1.01 | 0.9988 | 0.0019 | 0.7442 |
| 0.2 | 0.3383 | 1.40 | 0.9364 | 0.0807 | 5.8108 |
| 0.5 | 2.3492 | 10.48 | 0.4232 | 0.3098 | 4.9665 |
| 1.0 | 3.5886 | 36.18 | 0.1364 | 0.1965 | 1.0704 |
| 2.0 | 4.0126 | 55.29 | 0.0534 | 0.1421 | 0.1471 |
| 5.0 | 4.1359 | 62.55 | 0.0264 | 0.1268 | 0.0093 |

六点中心差分与解析导数最大绝对误差为 $`7.124 \times 10^{-10}`$。低温 $`\tau=0.1`$ 时等效仅盯 1.01 个 token、$`\|\mathbf{J}\|_F=0.0019`$；高温 $`\tau=5.0`$ 时等效摊平至 62.55 个 token。

### 4.3 线性注意力结合律精度与复杂度收益

取 $`\phi(x)=\mathrm{elu}(x)+1`$ [[5]](https://arxiv.org/abs/2006.16236)，在 $`N=16, d=8`$ 上比对二次顺序与线性顺序输出，最大绝对误差为 $`2.776 \times 10^{-16}`$。在 $`N=4096, d=64`$ 单头长序列下，二次两步矩阵乘需 $`4.295 \times 10^9`$ 次浮点运算，线性重排仅需 $`6.711 \times 10^7`$ 次，计算量直降 64.0 倍。

### 4.4 RoPE 相对不变性、远程衰减与 YaRN 分频统计

```python
def apply_rope(vec: list[float], pos: float, freqs: list[float]) -> list[float]:
    out = [0.0] * len(vec)
    for j, theta in enumerate(freqs):
        c, s = math.cos(pos * theta), math.sin(pos * theta)
        x0, x1 = vec[2 * j], vec[2 * j + 1]
        out[2 * j], out[2 * j + 1] = c * x0 - s * x1, s * x0 + c * x1
    return out
```

在 $`d=8`$（基频 [1.0, 0.1, 0.01, 0.001]）、25 组位置对 $`(m,n) \in \{0,3,17,42,128\}^2`$ 上实测：相对内积最大误差 $`8.882 \times 10^{-16}`$，保范误差 0.000，群同态误差 $`5.551 \times 10^{-16}`$。在 $`d=64`$ 上计算全一单位向量相对内积 $`g(\Delta) = \frac{1}{32}\sum_{j=0}^{31}\cos(\Delta\theta_j)`$：

| 相对距离 $`\Delta`$ | 0 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 归一化内积 $`g(\Delta)`$ | 1.0000 | 0.9662 | 0.8845 | 0.7479 | 0.7004 | 0.6054 | 0.6111 | 0.4346 | 0.2839 | 0.3537 | 0.1854 | 0.2629 |

整体显著下行并伴随多频轻度振荡。按 LLaMA 口径（$`d_h=128`$ 即 64 对频率，原窗 $`L=4096`$ 扩 $`s=8`$ 倍至 32K，$`\alpha=1, \beta=32`$）统计 YaRN 分桶：21 对高频保持外推、25 对中频线性混合、18 对低频全量插值，配套温度缩放 $`\sqrt{1/t}=1.2079`$（$`t=0.6853`$）。

### 4.5 128K KV Cache 显存对比与 MLA 权重吸收校验

按 32 层、$`d_{\text{model}}=4096`$、32 头（$`d_h=128`$）、BF16、128K 上下文核算：

| 注意力架构 | 单 token 单层元素 | 单 token 全层 | 128K 总显存 | 压缩比 | 节省比例 |
|---|---|---|---|---|---|
| MHA（32 KV 头） | 8,192 | 512.0 KiB | 64.00 GiB | 1.00× | 0.00% |
| GQA-8（8 KV 头） | 2,048 | 128.0 KiB | 16.00 GiB | 4.00× | 75.00% |
| MQA（1 KV 头） | 256 | 16.0 KiB | 2.00 GiB | 32.00× | 96.88% |
| MLA（$`d_c=512, d_R=64`$） | 576 | 36.0 KiB | 4.50 GiB | 14.22× | 92.97% |

在 $`d=16, n_h=4, d_h=4, d_c=6, d_R=4, N=8`$ 因果多头实例上，对比显式还原键/值与离线吸收 $`\widetilde{\mathbf{W}}_i^Q=(\mathbf{W}_i^{UK})^\top\mathbf{W}_i^Q`$、$`\widetilde{\mathbf{W}}_i^O=\mathbf{W}_i^O\mathbf{W}_i^{UV}`$ 两条路径：打分最大绝对误差 $`8.882 \times 10^{-16}`$，输出最大绝对误差 $`1.110 \times 10^{-15}`$，双精度下零近似等价。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】Transformer（2017）与 FlashAttention（2022）：精确核与 IO 感知的分水岭

Vaswani 等人（2017）在《Attention Is All You Need》中完全去除循环与卷积，仅靠缩放点积多头注意力即在 WMT 2014 英德任务拿到 28.4 BLEU（较此前含集成最佳提升超 2 BLEU），在英法任务仅以 8 块 GPU 训练 3.5 天达到单模型 41.8 BLEU [[1]](https://arxiv.org/abs/1706.03762)。论文专门强调 $`1/\sqrt{d_k}`$ 旨在防止大 $`d_k`$ 把 Softmax 推入极小梯度区。

此后大量核近似方案虽降低了渐近复杂度，真实 GPU 端到端耗时却常输给标准注意力。Dao 等人（2022）在 FlashAttention 中指出瓶颈在 HBM 与片上 SRAM 的显存 IO：借分块在线 Softmax 零近似复现精确指数核，在 GPT-2（1K）上实现 3× 端到端训练加速，在 Long-Range Arena 提速 2.4×，并率先在 Path-X（16K，61.4%）与 Path-256（64K，63.1%）突破随机猜测 [[15]](https://arxiv.org/abs/2205.14135)。在线 Softmax 递推将在 [MATH-14](./14-floating-point-precision-and-numerical-stability.md) 细推。

### 5.2 【公开案例】RoFormer（2021）→ PI（2023）→ YaRN（2024）：旋转群扩展长上下文

Su 等人（2021）提出 RoPE 后迅速成为开源大模型默认位置编码 [[8]](https://arxiv.org/abs/2104.09864)，随后学界围绕长窗外推走出清晰脉络：Press 等人（2022）以 ALiBi 线性距离偏置让 1.3B 模型训 1024 外推 2048，训练快 11% 且省显存 11% [[9]](https://arxiv.org/abs/2108.12409)；Chen 等人（2023）用位置插值 PI 在 1000 步微调内把 LLaMA 7B–65B 扩至 32,768 tokens，证明插值理论上界比外推小约 600 倍 [[10]](https://arxiv.org/abs/2306.15595)。

Peng 等人（2024）的 YaRN 进一步将 NTK-by-parts 分频策略与温度缩放 $`\sqrt{1/t}=0.1\ln(s)+1`$ 结合，在不足约 0.1% 原始预训练数据量上完成扩窗，较先前方法节省 10× 训练 token 与 2.5× 训练步数，配合动态缩放还可免微调外推超 2× [[11]](https://arxiv.org/abs/2309.00071)。

### 5.3 【公开案例】MQA（2019）→ GQA（2023）→ DeepSeek-V2 MLA（2024）：显存带宽墙的三次破局

Shazeer（2019）将自回归解码定位为显存带宽受限过程，提出全头共享单组 KV 的 MQA [[12]](https://arxiv.org/abs/1911.02150)。Ainslie 等人（2023）针对 MQA 掉点提出分组共享的 GQA 与检查点转化方案，仅耗原预训练算力的 5% 即可把存量 MHA 模型转为 GQA，以接近 MQA 的速度保住 MHA 质量 [[13]](https://arxiv.org/abs/2305.13245)。

2024 年，DeepSeek-AI 发布总参 236B、激活 21B、支持 128K 上下文的 DeepSeek-V2，配置 60 层、$`d=5120`$、$`n_h=128`$、$`d_h=128`$、KV 潜维 $`d_c=512`$、查询潜维 $`d'_c=1536`$ 及解耦 RoPE $`d_h^R=64`$ [[14]](https://arxiv.org/abs/2405.04434)。相比 DeepSeek 67B，它在取得更强基准表现的同时将 KV Cache 减少 93.3%、节省 42.5% 训练成本，并把最大生成吞吐推高至 5.76 倍。

### 5.4 【示意】128K 长文档并发推理的显存规划与选型排障

以下为按机制构造的示意算例。假设某代码审阅服务跑在单张 80 GiB HBM 加速器上，部署第 4.5 节口径的 32 层 4096 维 BF16 模型，扣除约 18 GiB 权重与运行时激活后，留给 KV Cache 的预算为 62 GiB：

1. **MHA（64.00 GiB/请求）**：单条 128K 请求已超预算，单卡连并发度 1 都放不下，被迫跨卡张量并行。
2. **GQA-8（16.00 GiB/请求）**：单卡可装 3 条 128K 满窗并发（占 48.00 GiB），或 15 条 32K 并发，且无缝兼容现成算子栈。
3. **MLA（4.50 GiB/请求）**：单卡可托起 13 条 128K 满窗并发（占 58.50 GiB），或 55 条 32K 并发；前提是推理内核必须走定理 3 的离线权重吸收路径，否则每步重算升维会吞掉带宽收益。
4. **扩窗排障**：若 4K 基座经 YaRN 扩 32 倍至 128K 后出现「长文首尾能检索，但相邻两行代码语序错乱」，首要排查配置是否误退化为全局 PI（压钝高频维度）或漏乘温度系数 $`\sqrt{1/t}=0.1\ln(32)+1 \approx 1.3466`$。

![注意力机制与位置编码在复杂度、外推与显存四维各取所长](assets/11-transformer-attention-and-rope-geometry/fig-06.svg)

图 fig-06 从数学结构、复杂度、长上下文外推性与工程落点四个维度收束了六类主流方案的取舍边界。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：内积方差随 $`d_k`$ 线性增长，为什么除以 $`\sqrt{d_k}`$ 而不是 $`d_k`$？**

方差对常数缩放呈平方律 $`\mathrm{Var}(cZ)=c^2 d_k`$。除以 $`\sqrt{d_k}`$ 恰好把方差稳在 1；若错除以 $`d_k`$，方差会缩成 $`1/d_k`$，所有打分挤作一团，注意力退化为无差别均值池化。仅在 $`\mu`$P 等特定宽度极限下，后期特征相关性令内积转向 $`O(d_k)`$ 时才会改用 $`1/d_k`$（见 [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md)）。

**Q2：线性注意力已是 $`O(N d^2)`$ 且状态恒定，为何主流大模型仍以 Softmax 注意力为主？**

症结在精确检索容量。标准 Softmax 保留全部历史键值，等价于随上下文线性扩容的非参数字典，指数核还能从十万 token 里精准捞出单个标识符；线性注意力把全历史压入固定 $`d \times d`$ 状态矩阵，独立条目一旦超过矩阵秩就会发生串扰与遗忘。因此主流方案是用 FlashAttention + GQA/MLA 压榨精确 Softmax，或在混合架构中将线性层与全局 Softmax 层交替排布。

**Q3：RoPE 是绝对还是相对位置编码？扩窗时为何不能把高频和低频一起等比插值？**

实现接口是绝对的（仅依赖自身位置 $`m`$），几何内积是严格相对的（$`\mathbf{R}_m^\top\mathbf{R}_n=\mathbf{R}_{n-m}`$）。高频平面波长远小于原窗口 $`L`$，训练时早已转满几十圈，强行除以 $`s`$ 会把相邻 token 相位差挤钝；真正越出训练相位的只有波长大于 $`L`$ 的低频平面。

**Q4：MLA 为何不能直接对联合潜向量 $`\mathbf{c}_s^{KV}`$ 施加 RoPE，省掉 64 维解耦键？**

第一，对 $`\mathbf{c}_s^{KV}`$ 直接旋转后再乘 $`\mathbf{W}_i^{UK}`$ 与 $`\mathbf{W}_i^{UV}`$，既因矩阵非交换性破坏旋转群几何，又会污染本应位置无关的值通路；第二，即使旋在升维后的 $`\mathbf{k}_{s,i}^C`$ 上，$`\mathbf{R}_{s-t}`$ 也会卡在 $`\mathbf{W}_i^Q`$ 与 $`\mathbf{W}_i^{UK}`$ 之间阻断离线吸收。用 64 维共享键（占总缓存约 11%）换取主通路无损吸收是极划算的代数交易。

**Q5：总维度 $`d_{\text{model}}`$ 固定时，注意力头数越多越好吗？**

绝非越多越好。头数翻倍使单头维度 $`d_h`$ 减半，不仅触发单头打分矩阵 $`\mathrm{rank} \le d_h`$ 的低秩瓶颈，还会把 RoPE 频率对数压窄、降低张量核心分块利用率。工程上通常将 $`d_h`$ 锚定在 64 或 128。

**Q6：用了 FlashAttention 消掉 $`O(N^2)`$ 显存，为何推理部署仍需要 GQA / MLA？**

二者正交解决不同阶段的显存墙。FlashAttention 消除训练与预填充阶段临时 $`N\times N`$ 矩阵的 HBM 读写，该矩阵不跨步留存；GQA/MLA 压缩解码阶段必须跨步常驻 HBM 的历史 KV Cache，直接决定单卡长上下文并发度与每步解码带宽耗时。

### 6.2 工程师注意力与位置编码自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 缩放因子与梯度 | 点积是否除以 $`\sqrt{d_k}`$（MLA 为 $`\sqrt{d_h+d_R}`$） | 初期 loss 停滞、权重近 one-hot |
| 2 | 温度与熵监控 | 训练/扩窗是否监控各层注意力香农熵 | 熵塌缩近零或漂移近 $`\ln N`$ |
| 3 | 因果掩码与数值 | 掩码是否前置为 $`-\infty`$ 且做最大值平移 | 未来泄漏或 BF16 指数运算溢出 NaN |
| 4 | RoPE 频谱基频 | 基频 $`B`$ 与 $`d_h`$ 是否匹配目标上下文波长 | 超窗后困惑度剧烈发散 |
| 5 | 扩窗参数一致 | YaRN 是否同时启用分频斜坡与 $`\sqrt{1/t}`$ 缩放 | 远端可查但近邻语序错乱 |
| 6 | 单头低秩瓶颈 | 单头维度 $`d_h`$ 是否过小（如低于 64） | 多头雷同、长程语义对齐弱 |
| 7 | KV Cache 预算 | 是否按全层、全精度与目标并发核算 HBM 带宽 | 权重装得下但长请求 OOM/卡顿 |
| 8 | MLA 推理吸收 | 推理内核是否走融合 $`\widetilde{\mathbf{W}}^Q, \widetilde{\mathbf{W}}^O`$ 路径 | 显存降了但重算升维拖慢延迟 |

---

## 延伸阅读

- **正交旋转与低秩分解**：[MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md) 提供多头子空间与 MLA 低秩压缩的前序工具。
- **香农熵、雅可比与凸共轭**：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md)、[MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md) 与 [MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md)。
- **高维残差流与缩放律**：[MATH-12｜现代AI架构与生成｜高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md) 剖析多层残差堆叠后的高维信号传播与算力配比。
- **在线 Softmax 与低精度数值**：[MATH-14｜现代AI架构与生成｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md) 推导 FlashAttention 分块递推恒等式。
- **长上下文并发排队与显存槽位**：[MATH-21｜日常系统与算法工程｜排队论与系统性能数学：利特尔法则、M/M/c、可扩展定律与限流](./21-queueing-theory-and-performance.md) 从 Orca/vLLM 连续批处理与排队论视角分析 KV Cache 并发槽位与尾延迟。

---

## 参考文献

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention Is All You Need (2017) [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)

[2] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural Machine Translation by Jointly Learning to Align and Translate (2015) [https://arxiv.org/abs/1409.0473](https://arxiv.org/abs/1409.0473)

[3] E. A. Nadaraya. On Estimating Regression (1964) [https://doi.org/10.1137/1109020](https://doi.org/10.1137/1109020)

[4] Yao-Hung Hubert Tsai, Shaojie Bai, Makoto Yamada, Louis-Philippe Morency, and Ruslan Salakhutdinov. Transformer Dissection: A Unified Understanding of Transformer's Attention via the Lens of Kernel (2019) [https://arxiv.org/abs/1908.11775](https://arxiv.org/abs/1908.11775)

[5] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention (2020) [https://arxiv.org/abs/2006.16236](https://arxiv.org/abs/2006.16236)

[6] Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, David Belanger, Lucy Colwell, and Adrian Weller. Rethinking Attention with Performers (2021) [https://arxiv.org/abs/2009.14794](https://arxiv.org/abs/2009.14794)

[7] Srinadh Bhojanapalli, Chulhee Yun, Ankit Singh Rawat, Sashank J. Reddi, and Sanjiv Kumar. Low-Rank Bottleneck in Multi-head Attention Models (2020) [https://arxiv.org/abs/2002.07028](https://arxiv.org/abs/2002.07028)

[8] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced Transformer with Rotary Position Embedding (2021) [https://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)

[9] Ofir Press, Noah A. Smith, and Mike Lewis. Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (2022) [https://arxiv.org/abs/2108.12409](https://arxiv.org/abs/2108.12409)

[10] Shouyuan Chen, Sherman Wong, Liangjian Chen, and Yuandong Tian. Extending Context Window of Large Language Models via Positional Interpolation (2023) [https://arxiv.org/abs/2306.15595](https://arxiv.org/abs/2306.15595)

[11] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. YaRN: Efficient Context Window Extension of Large Language Models (2024) [https://arxiv.org/abs/2309.00071](https://arxiv.org/abs/2309.00071)

[12] Noam Shazeer. Fast Transformer Decoding: One Write-Head is All You Need (2019) [https://arxiv.org/abs/1911.02150](https://arxiv.org/abs/1911.02150)

[13] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) [https://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)

[14] DeepSeek-AI. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (2024) [https://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)

[15] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022) [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)

---

上一篇：[MATH-10｜优化与随机逼近｜随机逼近与现代优化器：从 Robbins-Monro、SGD 到 AdamW 与 Muon](./10-stochastic-approximation-and-modern-optimizers.md) · [目录](./README.md) · 下一篇：[MATH-12｜现代AI架构与生成｜高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md)
