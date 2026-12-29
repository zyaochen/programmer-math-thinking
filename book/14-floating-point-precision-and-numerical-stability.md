# MATH-14｜现代AI架构与生成｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学

> **一句话**：有限位宽把连续实数域切成离散的对数或均匀网格，实数加法结合律与无界范围随之失效；现代 AI 算子与量化技术的本质，是用误差补偿、平移不变性、重缩放结合半群以及等价缩放与二阶补偿，在低比特硬件上重构可证明的数值稳定性。
>
> 🎯 **这篇解决什么问题**：
> - 为何把 0.001 在 FP32 累加一百万次会偏离近 9 个单位，而四行 Kahan 补偿能将误差锁在 $`10^{-8}`$ 量级；
> - 为何普通 logit 12.0 会让 FP16 Softmax 输出 NaN，以及尾数少 3 位的 BF16 为何反倒主导大模型预训练；
> - 为何 FlashAttention 不物化 $`N \times N`$ 注意力矩阵，却与全局 Softmax 保持数学零近似误差；
> - 为何不到 1% 的激活离群通道就能击穿 INT8 量化，SmoothQuant 与 GPTQ 又如何分别从一阶与二阶破局。
>
> 阅读路径与实证说明：第 1 章给出三个翻车算例；第 2–3 章建立 IEEE 754 编码、五种浮点格式与误差界、三项基础稳定算法、在线 Softmax 与量化/二阶补偿定理；第 4 章用纯 Python 标准库复算五组实验；第 5–6 章剖析公开论文案例、数值防护示意与直觉 Q&A。公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（指数定范围，尾数定精度）**：总位宽固定时，指数位决定动态范围，尾数位 $`p`$ 决定机器精度 $`\epsilon_{\text{mach}} = 2^{-p}`$ 与单位舍入 $`u = 2^{-(p+1)}`$ [[1]](https://doi.org/10.1109/IEEESTD.2019.8766229) [[2]](https://doi.org/10.1145/103162.103163)。
  - BF16 保留 8 位指数（上限 $`3.39 \times 10^{38}`$）绕开 FP16 的 65,504 窄界 [[7]](https://arxiv.org/abs/1905.12322)；FP8 拆为前向 E4M3（上限 448）与反向 E5M2（上限 57,344）协作 [[8]](https://arxiv.org/abs/2209.05433)。
- **结论 2（顺序累加误差线性增长，补偿与树状归约锁住上界）**：顺序累加最坏误差按 $`O(nu)`$ 增长；二叉树归约降至 $`O(u\log_2 n)`$，Kahan 补偿回收低位截断残片，压至 $`2u + O(nu^2)`$ [[3]](https://doi.org/10.1145/363707.363723) [[4]](https://doi.org/10.1137/1.9780898718027)。
- **结论 3（三项基础稳定算法对应三类数值断层）**：Log-Sum-Exp 平移封死指数上溢；Welford 单遍递推消除方差抵消 [[5]](https://doi.org/10.1080/00401706.1962.10490022)；混合精度训练以 Loss Scaling 救活 FP16 微小梯度、以 FP32 主权重防止更新被 $`\frac{1}{2}\mathrm{ulp}(w)`$ 吞噬 [[6]](https://arxiv.org/abs/1710.03740)。
- **结论 4（FlashAttention 内核是带重缩放的结合半群）**：Online Safe Softmax 用局部最大值重缩放因子 $`e^{m_{\text{old}} - m_{\text{new}}}`$ 合并分块 $`(m, \ell, \mathbf{o})`$ [[9]](https://arxiv.org/abs/1805.02867)，与全局解零近似误差（实测 $`8.88 \times 10^{-16}`$）。
  - 这一结合律将辅助显存从 $`O(N^2)`$ 压至 $`O(N)`$、HBM 访问压至 $`\Theta(N^2 d^2 / M)`$ [[10]](https://arxiv.org/abs/2205.14135)。
- **结论 5（量化成败取决于离群值与海森曲率）**：均匀量化方差服从 $`\Delta^2 / 12`$ [[12]](https://doi.org/10.1109/18.720541)，百倍激活离群通道会撑爆全局步长 [[13]](https://arxiv.org/abs/2208.07339)。SmoothQuant 在 $`\alpha = 0.5`$ 平衡双侧步长使 MSE 降 37.9 倍 [[14]](https://arxiv.org/abs/2211.10438)；GPTQ 用海森逆 $`\mathbf{H}^{-1}`$ 做二阶补偿，稳住 3–4 比特权重量化 [[15]](https://arxiv.org/abs/2210.17323)。

本篇是全书「现代 AI 架构与生成」卷的数值底座：它把 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) 的矩阵条件数稳定性下沉到比特级算术，为 [MATH-11](./11-transformer-attention-and-rope-geometry.md) 补上 FlashAttention 分块显存与 Softmax 安全性的数学拼图，也承接 [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md) 与 [MATH-13](./13-generative-models-vae-diffusion-and-flow.md) 中大模型走向 BF16、FP8 与低比特推理部署的工程实践。

![五种浮点与量化格式在范围、精度与位宽间各有取舍](assets/14-floating-point-precision-and-numerical-stability/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程落点 |
|---|---|---|---|
| 第 1 章 | 纸面公式为何在低精度硬件崩溃 | 结合律失效、指数上溢、步长膨胀 | 累加漂移、Softmax NaN、INT8 失真 |
| 第 2 章 | 浮点如何用有限比特切割实数轴 | IEEE 754、$`\epsilon_{\text{mach}}`$、次正规数 | FP32/FP16/BF16/FP8 位宽权衡 |
| 第 3 章 | 补偿、分块与量化有哪些核心定理 | Kahan 界、Welford、结合半群、海森逆 | 混合精度、FlashAttention、SmoothQuant、GPTQ |
| 第 4 章 | 五组核心机制的精确边界如何复算 | 严格 `struct` 仿真、纯标准库线性代数 | 百万累加、负方差、零误差分块与 37.9× 降噪 |
| 第 5 章 | 前沿工作如何将原理落成工业标准 | IO 复杂度、离群分解、二阶补偿 | Goldberg、FlashAttention-1/2、FP8 与三项量化方案 |
| 第 6 章 | 高频低精度误区如何澄清、查什么 | 位宽取舍、宽累加器、误差边界 | 五组 Q&A、选型决策树与八项自检表 |

---

## 第 1 章 · 动机与直觉：为什么有限位宽会让正确的公式当场崩塌

纸面推导默认变量属于无限精度实数域 $`\mathbb{R}`$：加法满足结合律，方差永远非负，指数之比绝不会变成 NaN。一旦落入 32 位、16 位或 8 位寄存器，三条隐含假设会同时破裂。

### 1.1 动机算例一：把 0.001 加一百万次，FP32 丢掉近九个单位

在 IEEE 754 单精度 FP32 中顺序累加一百万次 0.001，一百万个相同 FP32 加数的精确和应为 1,000.000047；但严格按 FP32 顺序相加后，累加器停在 991.141541，绝对误差达 8.86，相对误差为 $`8.86 \times 10^{-3}`$（近 0.89%）。

原因在于累加器涨到 512 以上时，相邻可表示数间距已扩大到 $`512 \times 2^{-23} \approx 6.10 \times 10^{-5}`$，每次加进来的 0.001 低位被反复截断并形成单向累积。若底数换成 $`2^{24} = 16,777,216`$ 再累加十万次 1.0，因 $`\mathrm{ulp}(2^{24}) = 2`$，加数 1.0 落入舍入偶数死区，十万次之后结果仍停留在 16,777,216。低精度训练中微小梯度更新被权重吞噬，正是同一种失效。

### 1.2 动机算例二：一个普通 logit 12.0，如何引爆 FP16 Softmax

考察注意力打分 $`\mathbf{z} = [12.0, 11.0, 10.0]`$，实数 Softmax 概率为 $`[0.665241, 0.244728, 0.090031]`$。若在 FP16 下直接求 $`e^{z_i} / \sum_j e^{z_j}`$，第一步 $`e^{12} \approx 162,754.79`$ 就越过了 FP16 最大有限数 65,504（临界阈值仅 $`\ln(65504) \approx 11.0899`$），产生 inf / inf = NaN。

同理，对数组 [1e9+4, 1e9+7, 1e9+13, 1e9+16]（精确样本方差 30.0），在 FP64 下直接跑教科书单遍公式 $`\frac{1}{n-1}(\sum x_i^2 - \frac{1}{n}(\sum x_i)^2)`$ 会算出负数 -170.6667，令后续开方当场崩溃。

### 1.3 动机算例三：不到 1% 的激活离群通道，如何击穿整层 INT8 量化

线性层 $`\mathbf{Y} = \mathbf{X}\mathbf{W}`$ 做对称 INT8 量化只有 255 个均匀刻度（[-127, 127]）。在 256 个输入通道里，即便 254 个通道幅值集中在 $`[-3, 3]`$，只要 2 个通道（占比 0.78%）出现百倍幅值（约 280），全局量化步长就被迫撑大到 $`\Delta_X \approx 2.24`$。其余 254 个正常通道的大多数数值被压扁到 0、+1、-1，整层输出 MSE 放大到 7.051（第 4.5 节实测）。

三个现象共同指向同一根源：有限位宽同时锁死了动态范围和刻度密度。

---

## 第 2 章 · 形式化定义与位宽视角：IEEE 754 编码、低精度家族与误差模型

### 2.1 IEEE 754 浮点编码：正规数、次正规数与误差基本模型

按 IEEE 754-2019 [[1]](https://doi.org/10.1109/IEEESTD.2019.8766229)，总宽 $`1 + e + p`$ 比特的二进制浮点数包含 1 位符号 $`s \in \{0, 1\}`$、$`e`$ 位偏置指数 $`E \in \{0, \dots, 2^e - 1\}`$（$`\mathrm{bias} = 2^{e-1} - 1`$）和 $`p`$ 位显式尾数 $`M = \sum_{k=1}^{p} b_k 2^{-k}`$，划分三段区间：

1. **正规数（$`1 \le E \le 2^e - 2`$）**：带隐含首位 1，值为

$$
x = (-1)^s \cdot (1 + M) \cdot 2^{E - \mathrm{bias}}
$$

2. **次正规数（$`E = 0, M \neq 0`$）**：取消隐含 1，指数锁定在 $`e_{\min} = 1 - \mathrm{bias}`$，以线性等距刻度填补 0 与最小正规数 $`2^{e_{\min}}`$ 之间的空白（渐进下溢）：

$$
x = (-1)^s \cdot M \cdot 2^{1 - \mathrm{bias}}
$$

次正规数保证了重要代数性质：对任意有限浮点数 $`x \neq y`$，必有 $`\mathrm{fl}(x - y) \neq 0`$，杜绝了早期机器上「两数不等但差值为零」的除零事故 [[2]](https://doi.org/10.1145/103162.103163)。

3. **特殊值（$`E = 2^e - 1`$）**：标准约定 $`M = 0`$ 为 $`\pm\infty`$，$`M \neq 0`$ 为 NaN。

浮点网格在实数轴上分段均匀、全局对数：区间 $`[2^k, 2^{k+1})`$ 内均匀排布 $`2^p`$ 个点，末位间距为 $`\mathrm{ulp}(x) = 2^{k - p}`$。在 $`x = 1`$ 处的间距即机器精度：

$$
\epsilon_{\text{mach}} = \mathrm{ulp}(1) = 2^{-p}, \qquad u = \frac{1}{2}\epsilon_{\text{mach}} = 2^{-(p+1)}
$$

其中 $`u`$ 为默认「向最邻近偶数舍入」模式下的最大相对舍入误差（单位舍入）。IEEE 754 要求四则运算与开方先精确求值再舍入，从而确立数值分析的标准误差模型 [[2]](https://doi.org/10.1145/103162.103163) [[4]](https://doi.org/10.1137/1.9780898718027)：无溢出时，对 $`\circ \in \{+, -, \times, /\}`$，存在 $`|\delta| \le u`$ 使

$$
\mathrm{fl}(x \circ y) = (x \circ y)(1 + \delta)
$$

### 2.2 AI 时代五种浮点格式拆解：FP32、FP16、BF16 与 FP8

将位宽从 32 位压缩到 16 位再压缩到 8 位，是在指数位 $`e`$（动态范围）和尾数位 $`p`$（相对精度）之间的零和分配。

![指数位定范围而尾数位定精度，低精度格式各有侧重](assets/14-floating-point-precision-and-numerical-stability/fig-02.svg)

结合 fig-02 与脚本验算，五种格式各司其职：

- **FP32（1+8+23）**：偏置 127，$`\epsilon_{\text{mach}} = 2^{-23} \approx 1.192 \times 10^{-7}`$（约 6.9 位十进制精度），范围覆盖 $`1.175 \times 10^{-38}`$ 至 $`3.403 \times 10^{38}`$，用于主权重、优化器状态与归约累加。
- **FP16（1+5+10）**：偏置 15，$`\epsilon_{\text{mach}} = 2^{-10} \approx 9.766 \times 10^{-4}`$（约 3.0 位精度）；最大有限数仅 65,504，最小正规数 $`6.104 \times 10^{-5}`$、最小次正规数 $`5.960 \times 10^{-8}`$，训练中既易下溢也易上溢 [[6]](https://arxiv.org/abs/1710.03740)。
- **BF16（1+8+7）**：截取 FP32 高 16 位，保留完整 8 位指数（最大有限数 $`3.390 \times 10^{38}`$），尾数缩至 7 位（$`\epsilon_{\text{mach}} = 2^{-7} = 7.8125 \times 10^{-3}`$）。
  - Kalamkar 等人（2019）实证表明，深度训练对舍入噪声宽容、对指数溢出敏感，BF16 无需改超参或开 Loss Scaling 即可复现 FP32 精度 [[7]](https://arxiv.org/abs/1905.12322)。
- **FP8-E4M3（1+4+3）**：Micikevicius 等人（2022）的前向双编码之一 [[8]](https://arxiv.org/abs/2209.05433)，偏置 7、$`\epsilon_{\text{mach}} = 0.125`$；放弃无穷大并仅保留 S.1111.111 为 NaN，将最大指数解放到 $`15 - 7 = 8`$，上限达 $`1.75 \times 2^8 = 448`$。
- **FP8-E5M2（1+5+2）**：用于反向梯度 [[8]](https://arxiv.org/abs/2209.05433)，偏置 15、$`\epsilon_{\text{mach}} = 0.25`$，遵循 IEEE 特殊值约定，继承 FP16 的 5 位指数与 57,344 上限。

### 2.3 灾难性抵消与大数吞噬：两个隐蔽的精度黑洞

微观相对误差仅 $`u`$，为何能酿成 100% 失真甚至负方差？根源在于两类误差放大器：

- **灾难性抵消（Catastrophic Cancellation）**：设输入已有舍入误差 $`\hat{a} = a(1+\delta_a)`$、$`\hat{b} = b(1+\delta_b)`$（$`|\delta_a|, |\delta_b| \le u`$），即便减法本身无误差，差值的相对误差上界为

$$
\frac{|(\hat{a} - \hat{b}) - (a - b)|}{|a - b|} \le \frac{|a| + |b|}{|a - b|}\, u
$$

当 $`a \approx b`$ 时条件数 $`\frac{|a|+|b|}{|a-b|}`$ 趋于无穷大，两个相近大数的高位相同比特抵消，末尾噪声直接占满全部有效位 [[2]](https://doi.org/10.1145/103162.103163)。教科书方差公式在 $`\mu = 10^9, \sigma \approx 5`$ 时相减两个 $`10^{18}`$ 量级大数以提取 $`10^2`$ 量级方差，条件数 $`\sim 10^{16}`$，瞬间掏空 FP64 的 53 位尾数。
- **大数吞噬（Swamping）**：浮点加法必须先把较小操作数 $`y`$ 的尾数右移对阶。一旦 $`|y| < \frac{1}{2}\mathrm{ulp}(x)`$，硬件直接返回 $`\mathrm{fl}(x + y) = x`$，加数完全丢失；即便 $`|y|`$ 略大于该阈值，其低位也会在连续累加中持续截断。

---

## 第 3 章 · 核心定理推导：误差界、基础稳定算法、在线 Softmax 与量化数学

### 3.1 定理 1：求和误差界与 Kahan 补偿求和

给定 $`n`$ 个浮点数 $`x_1, \dots, x_n`$，精确和 $`S = \sum_{i=1}^n x_i`$。沿用 Higham（2002）记号 $`\gamma_k = \frac{ku}{1 - ku}`$（当 $`ku < 1`$）[[4]](https://doi.org/10.1137/1.9780898718027)。

**定理 1（三种求和策略的误差上界）**
在单位舍入为 $`u`$ 的 IEEE 754 浮点算术下（无溢出且 $`nu < 1`$）：
1. **朴素顺序累加** $`s_k = \mathrm{fl}(s_{k-1} + x_k)`$ 满足

$$
|\hat{S}_{\text{naive}} - S| \le \gamma_{n-1} \sum_{i=1}^{n} |x_i| \approx (n - 1) u \sum_{i=1}^{n} |x_i|
$$

2. **两两二叉树归约**深度为 $`\lceil \log_2 n \rceil`$，误差满足

$$
|\hat{S}_{\text{pair}} - S| \le \gamma_{\lceil \log_2 n \rceil} \sum_{i=1}^{n} |x_i| \approx u \lceil \log_2 n \rceil \sum_{i=1}^{n} |x_i|
$$

3. **Kahan（1965）补偿求和** [[3]](https://doi.org/10.1145/363707.363723) 维护主和 $`s`$ 与误差补偿 $`c`$（初值均为 0），每步执行

$$
y_k = \mathrm{fl}(x_k - c_{k-1}), \quad t_k = \mathrm{fl}(s_{k-1} + y_k), \quad c_k = \mathrm{fl}\bigl(\mathrm{fl}(t_k - s_{k-1}) - y_k\bigr), \quad s_k = t_k
$$

在保护位标准下满足 Higham 定理 4.3 紧界 [[4]](https://doi.org/10.1137/1.9780898718027)：

$$
|\hat{S}_{\text{kahan}} - S| \le \bigl(2u + O(n u^2)\bigr) \sum_{i=1}^{n} |x_i|
$$

**证明思路**

顺序累加展开后，$`x_1`$ 乘上 $`n-1`$ 个 $`(1+\delta_j)`$ 因子，$`x_i`$（$`i \ge 2`$）乘上 $`n-i+1`$ 个因子；利用 $`|\prod_{j=1}^k(1+\delta_j) - 1| \le \gamma_k`$ 逐项取绝对值即得第一式。二叉树归约中每个叶节点到根至多经历 $`\lceil \log_2 n \rceil`$ 次加法，直接把 $`\gamma_{n-1}`$ 降至 $`\gamma_{\lceil \log_2 n \rceil}`$（$`n=10^6`$ 时深度仅 20）。

Kahan 补偿的关键在于回收对阶残片：设 $`t = \mathrm{fl}(s + y) = s + y + e`$，其中 $`e`$ 为本次截断误差。当 $`|s| \ge |y|`$ 时 $`t`$ 与 $`s`$ 同量级相邻，由 Sterbenz 引理 [[2]](https://doi.org/10.1145/103162.103163)，减法 $`\mathrm{fl}(t - s)`$ 无任何舍入误差，精确算出 $`y + e`$；再减 $`y`$ 得到 $`c = e + O(u^2(|s|+|y|))`$。

下一步先把 $`x_{k+1}`$ 减去 $`c`$（即补回 $`-e`$），令所有 $`O(u)`$ 一阶误差沿途抵消，只剩末步 $`2u`$ 与高阶项 $`O(n u^2)`$。在 FP32 下 $`u \approx 5.96 \times 10^{-8}`$，$`nu^2`$ 到 $`n \sim 10^7`$ 才与 $`u`$ 相当，故百万步内误差稳定在机器精度附近。证毕。

![FP32百万次累加朴素误差线性增长，Kahan锁定机器精度](assets/14-floating-point-precision-and-numerical-stability/fig-03.svg)

图 fig-03 的双对数曲线直观印证了三条误差界：顺序累加沿斜率约 1 爬升至 $`8.86 \times 10^{-3}`$，二叉树归约与 Kahan 补偿全程守在 FP32 机器精度虚线之下。

### 3.2 三项经典数值稳定算法的数学推导

#### 一、Log-Sum-Exp 最大值平移（Safe Softmax）

对任意向量 $`\mathbf{z} = (z_1, \dots, z_n)`$ 与平移常数 $`c`$，对数指数和与 Softmax 满足严格平移不变性：

$$
\mathrm{LSE}(\mathbf{z}) = c + \log \sum_{i=1}^{n} e^{z_i - c}, \qquad \mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i - c}}{\sum_{j=1}^{n} e^{z_j - c}}
$$

令 $`c = m = \max_j z_j`$ 后，所有指数参数满足 $`z_i - m \le 0`$，因此每项 $`e^{z_i - m} \in (0, 1]`$ 且至少有一项为 1。由此同时封死两端失效：求和上界为 $`n`$（杜绝上溢），分母下界为 1（杜绝 0 / 0 = NaN）。

#### 二、Welford（1962）单遍无溢出方差递推

记前 $`k`$ 个样本的均值 $`\mu_k = \frac{1}{k}\sum_{i=1}^k x_i`$ 与中心平方和 $`M_{2,k} = \sum_{i=1}^k (x_i - \mu_k)^2`$，Welford 递推 [[5]](https://doi.org/10.1080/00401706.1962.10490022) 为

$$
\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \qquad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)
$$

**证明**

将前 $`k-1`$ 项按 $`x_i - \mu_k = (x_i - \mu_{k-1}) - (\mu_k - \mu_{k-1})`$ 展开，交叉项因 $`\sum_{i=1}^{k-1}(x_i - \mu_{k-1}) = 0`$ 消失，得

$$
\sum_{i=1}^{k-1}(x_i - \mu_k)^2 = M_{2,k-1} + (k - 1)(\mu_k - \mu_{k-1})^2
$$

又因 $`(k-1)(\mu_k - \mu_{k-1}) = k(\mu_k - \mu_{k-1}) - (\mu_k - \mu_{k-1}) = (x_k - \mu_{k-1}) - (\mu_k - \mu_{k-1}) = x_k - \mu_k`$，加上第 $`k`$ 项 $`(x_k - \mu_k)^2`$ 即得

$$
M_{2,k} - M_{2,k-1} = (x_k - \mu_k)(\mu_k - \mu_{k-1}) + (x_k - \mu_k)^2 = (x_k - \mu_k)(x_k - \mu_{k-1})
$$

因每步增量 $`(x_k - \mu_{k-1})(x_k - \mu_k) = \frac{k-1}{k}(x_k - \mu_{k-1})^2 \ge 0`$ 恒非负且始终围绕运行均值作差，大底数在进入平方前已被剥离，彻底根除了灾难性抵消。证毕。

#### 三、混合精度训练：Loss Scaling 与 FP32 Master Weights

Micikevicius 等人（2018）针对 FP16 训练的两处断层提出双保险 [[6]](https://arxiv.org/abs/1710.03740)：
1. **动态 Loss Scaling**：FP16 最小正规数为 $`2^{-14}`$、最小次正规数为 $`2^{-24}`$，微小反向梯度直接下溢清零。将前向损失乘以缩放因子 $`S`$（2 的幂，如 1,024），反向梯度同步放大 $`S`$ 倍进入正规区间，更新前在 FP32 除以 $`S`$ 还原；若遇 inf/NaN 则跳过更新并将 $`S`$ 减半。
2. **FP32 Master Weights**：权重 $`w \approx 1.0`$ 在 FP16 下半个末位间距为 $`2^{-11} \approx 4.88 \times 10^{-4}`$，步长 $`|\eta g| = 2^{-12}`$ 会直接被吞噬冻结。优化器维护 FP32 主权重承接梯度累加（半末位间距 $`2^{-24}`$），每步再舍入出低精度副本供前反向运算。

### 3.3 定理 2：FlashAttention 的数学内核——Online Safe Softmax 分块递推

传统注意力 $`\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d}`$、$`\mathbf{P} = \mathrm{softmax}_{\text{row}}(\mathbf{S})`$、$`\mathbf{O} = \mathbf{P}\mathbf{V}`$ 需要把 $`N \times N`$ 中间矩阵 $`\mathbf{S}, \mathbf{P}`$ 反复写回 HBM。Milakov 与 Gimelshein（2018）给出在线归一化递推 [[9]](https://arxiv.org/abs/1805.02867)，Tri Dao 等人（2022）据此构建了 IO 感知分块精确算法 FlashAttention [[10]](https://arxiv.org/abs/2205.14135)。

**定理 2（分块 Online Safe Softmax 零误差合并与显存/IO 界）**
固定一条查询 $`\mathbf{q} \in \mathbb{R}^d`$，对任意键-值索引子集 $`A`$ 定义统计状态 $`\mathcal{T}(A) = (m_A, \ell_A, \mathbf{o}_A)`$：

$$
m_A = \max_{i \in A} s_i, \qquad \ell_A = \sum_{i \in A} e^{s_i - m_A}, \qquad \mathbf{o}_A = \frac{1}{\ell_A} \sum_{i \in A} e^{s_i - m_A} \mathbf{v}_i
$$

对任意不相交块 $`A, B`$，令 $`m_{A\cup B} = \max(m_A, m_B)`$、$`\alpha = e^{m_A - m_{A\cup B}}`$、$`\beta = e^{m_B - m_{A\cup B}}`$，定义二元合并 $`\oplus`$：

$$
m_{A\cup B} = \max(m_A, m_B), \qquad \ell_{A\cup B} = \alpha\,\ell_A + \beta\,\ell_B, \qquad \mathbf{o}_{A\cup B} = \frac{\alpha\,\ell_A\,\mathbf{o}_A + \beta\,\ell_B\,\mathbf{o}_B}{\ell_{A\cup B}}
$$

则：
1. **数学零近似**：$`\oplus`$ 满足结合律且 $`\mathcal{T}(A) \oplus \mathcal{T}(B) = \mathcal{T}(A \cup B)`$，任意分块依次合并与全局 Safe Softmax 严格相等；
2. **全程无上溢**：因 $`m_A - m_{A\cup B} \le 0`$ 且 $`m_B - m_{A\cup B} \le 0`$，所有指数因子均落在 $`(0, 1]`$；
3. **显存与 IO 复杂度**：设片上 SRAM 容量为 $`M`$ 元素，取列块 $`B_c = \lceil M / (4d) \rceil`$、行块 $`B_r = \min(B_c, d)`$，算法不在 HBM 物化 $`N \times N`$ 矩阵。
   - 辅助显存由 $`\Theta(N^2)`$ 压至 $`\Theta(N)`$，HBM 访问总量由 $`\Theta(Nd + N^2)`$ 压至 $`\Theta(N^2 d^2 / M)`$ [[10]](https://arxiv.org/abs/2205.14135)。

**证明**

展开 $`\ell_{A\cup B}`$ 并拆分为 $`A, B`$ 两块：

$$
\ell_{A\cup B} = \sum_{i \in A\cup B} e^{s_i - m_{A\cup B}} = e^{m_A - m_{A\cup B}}\sum_{i \in A} e^{s_i - m_A} + e^{m_B - m_{A\cup B}}\sum_{i \in B} e^{s_i - m_B} = \alpha\,\ell_A + \beta\,\ell_B
$$

再由未归一化加权和 $`\ell_A \mathbf{o}_A = \sum_{i \in A} e^{s_i - m_A}\mathbf{v}_i`$，立得

$$
\mathbf{o}_{A\cup B} = \frac{1}{\ell_{A\cup B}}\sum_{i \in A\cup B} e^{s_i - m_{A\cup B}}\mathbf{v}_i = \frac{\alpha\,\ell_A\,\mathbf{o}_A + \beta\,\ell_B\,\mathbf{o}_B}{\ell_{A\cup B}}
$$

工程实现中直接用块内未归一化乘积 $`\tilde{\mathbf{P}}_B \mathbf{V}_B = \ell_B \mathbf{o}_B`$ 更新分子，FlashAttention-2 更是将除以 $`\ell`$ 推迟到扫完所有块后的末步以削减非矩阵乘指令 [[11]](https://arxiv.org/abs/2307.08691)。由归纳法，全部分块合并后必与全局解完全相等。

再核算 HBM IO：外层遍历 $`T_c = \lceil N / B_c \rceil`$ 个键-值块，共读 $`\mathbf{K}, \mathbf{V}`$ 合计 $`2Nd`$ 元素；每个外层步内层扫一遍 $`\mathbf{Q}, \mathbf{O}`$（读 $`\mathbf{Q}_i, \mathbf{O}_i`$、写 $`\mathbf{O}_i`$）消耗 $`3Nd`$。总访问量为

$$
\mathrm{IO}_{\text{Flash}} = 2 N d + T_c \cdot 3 N d = \Theta\!\left(N d + \frac{N}{M/(4d)} N d\right) = \Theta\!\left(\frac{N^2 d^2}{M}\right)
$$

当 $`d^2 \ll M`$（如 $`d = 64, M \approx 10^5`$）时，HBM 访问量远低于 $`\Theta(N^2)`$，且前向仅需写回 $`O(N)`$ 的对数配分统计量供反向在片上重算 $`\mathbf{P}`$。证毕。

![在线Softmax仅靠局部最大值重缩放即可零误差合并分块](assets/14-floating-point-precision-and-numerical-stability/fig-04.svg)

图 fig-04 展现了第 4.4 节的四块流式轨迹：第 3 块出现 25.83 的峰值时，旧状态乘 $`\alpha = 1.85 \times 10^{-7}`$ 自动重缩放，全程最大指数不超过 0。

### 3.4 大模型量化数学：误差方差、SmoothQuant 迁移与 GPTQ 二阶补偿

#### 一、仿射量化与 $`\Delta^2 / 12`$ 误差方差

对区间 $`[x_{\min}, x_{\max}]`$ 做 $`b`$ 比特非对称仿射量化：

$$
\Delta = \frac{x_{\max} - x_{\min}}{2^b - 1}, \qquad z = \mathrm{round}\!\left(-\frac{x_{\min}}{\Delta}\right), \qquad q(x) = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x}{\Delta}\right) + z,\; 0,\; 2^b - 1\right)
$$

反量化 $`\hat{x} = \Delta(q(x) - z)`$；对称量化取 $`z = 0`$、区间 $`[-R, R]`$、步长 $`\Delta = R / (2^{b-1} - 1)`$。在高分辨率无截断假设下 [[12]](https://doi.org/10.1109/18.720541)，舍入误差 $`e = x - \hat{x}`$ 近似均匀分布于 $`[-\Delta/2, \Delta/2]`$，其方差为

$$
\mathrm{Var}(e) = \int_{-\Delta/2}^{\Delta/2} \frac{e^2}{\Delta}\,\mathrm{d}e = \frac{\Delta^2}{12}, \qquad \mathrm{SQNR}_{\text{dB}} = 10\log_{10}\frac{\mathrm{Var}(X)}{\Delta^2 / 12} = 6.02\,b + C
$$

每多 1 比特信噪比提升 6.02 dB；反之，离群值把全局范围 $`R`$ 撑大 $`K`$ 倍，噪声方差就会按 $`K^2`$ 放大——100 倍离群通道意味着噪声功率膨胀一万倍。

#### 二、SmoothQuant：对角等价变换迁移量化难度

Dettmers 等人（2022）发现规模越过约 6.7B 后，Transformer 激活中会在极少数（不到 0.1%）固定通道涌现数十至上百倍幅值的离群值，而权重各通道则高度平滑 [[13]](https://arxiv.org/abs/2208.07339)。Xiao 等人（2023）提出 SmoothQuant [[14]](https://arxiv.org/abs/2211.10438)，利用正对角向量 $`\mathbf{s} \in \mathbb{R}_+^{C_{\text{in}}}`$ 的精确矩阵恒等式：

$$
\mathbf{Y} = \mathbf{X}\mathbf{W} = \bigl(\mathbf{X}\,\mathrm{diag}(\mathbf{s})^{-1}\bigr)\bigl(\mathrm{diag}(\mathbf{s})\,\mathbf{W}\bigr) = \hat{\mathbf{X}}\hat{\mathbf{W}}, \qquad s_j = \frac{\max(|\mathbf{X}_{:,j}|)^\alpha}{\max(|\mathbf{W}_{j,:}|)^{1-\alpha}}
$$

观察一阶量化输出扰动 $`\Delta \mathbf{Y} \approx (\delta \hat{\mathbf{X}})\hat{\mathbf{W}} + \hat{\mathbf{X}}(\delta \hat{\mathbf{W}})`$：$`\alpha = 0`$ 时激活离群值撑爆 $`\Delta_{\hat{X}}`$，$`\alpha = 1`$ 时困难全转给权重反过来撑爆 $`\Delta_{\hat{W}}`$。当 $`\alpha = 0.5`$ 时，

$$
\max(|\hat{\mathbf{X}}_{:,j}|) = \sqrt{\max(|\mathbf{X}_{:,j}|)\max(|\mathbf{W}_{j,:}|)} = \max(|\hat{\mathbf{W}}_{j,:}|)
$$

双侧量化步长在对称低谷握手，且 $`\mathrm{diag}(\mathbf{s})^{-1}`$ 可离线融进前一层 LayerNorm 或线性投影权重，推理零额外计算。

#### 三、GPTQ：海森逆驱动的二阶误差补偿

在 W4A16 / W3A16 仅权重量化中，独立最近邻舍入（RTN）忽略了输入特征相关性。Frantar 等人（2023）的 GPTQ [[15]](https://arxiv.org/abs/2210.17323) 最小化校准激活 $`\mathbf{X}`$ 上的输出重构二次损失：

$$
\min_{\boldsymbol{\delta}} \; \frac{1}{2}\,\boldsymbol{\delta}^\top \mathbf{H}\,\boldsymbol{\delta} \quad \text{s.t.} \quad \mathbf{e}_q^\top \boldsymbol{\delta} = \mathrm{quant}(w_q) - w_q, \qquad \mathbf{H} = 2\,\mathbf{X}^\top \mathbf{X}
$$

引入拉格朗日乘子（见 [MATH-08](./08-convex-optimization-duality-and-curvature.md)），令 $`\nabla_{\boldsymbol{\delta}}\mathcal{L} = \mathbf{H}\boldsymbol{\delta} + \lambda \mathbf{e}_q = \mathbf{0}`$ 得 $`\boldsymbol{\delta} = -\lambda \mathbf{H}^{-1}\mathbf{e}_q`$，代回等式约束解出 $`\lambda`$，立得 GPTQ 闭式二阶补偿律：

$$
\boldsymbol{\delta}^* = -\frac{w_q - \mathrm{quant}(w_q)}{[\mathbf{H}^{-1}]_{qq}}\, (\mathbf{H}^{-1})_{:,q}
$$

当第 $`q`$ 维与未量化的第 $`j`$ 维输入高度相关时，非对角项 $`[\mathbf{H}^{-1}]_{jq}`$ 把当前列的舍入误差按曲率比例补偿到剩余列上；配合 Cholesky 逆因子与分块懒更新，单层复杂度降至 $`O(d^3)`$ [[15]](https://arxiv.org/abs/2210.17323)。

---

## 第 4 章 · Python 数值实证与边界条件拆解

本章五组实证均由零第三方依赖的纯 Python 标准库脚本（`struct`、`math`、`decimal`、`random`）复算，所有数字与正文及配图严格一致。

### 4.1 五种浮点格式精确参数、FP16 Softmax 溢出与混合精度保护

借助 `struct.pack("<f", x)` 与 `struct.pack("<e", x)` 精确仿真 IEEE 754 binary32 与 binary16 舍入，五种格式的精确参数如下：

| 格式 | 位宽（$`1+e+p`$） | 机器精度 $`\epsilon_{\text{mach}} = 2^{-p}`$ | 单位舍入 $`u = 2^{-(p+1)}`$ | 最小正规数 | 最小次正规数 | 最大有限数 |
|---|---|---|---|---|---|---|
| FP32 | 32（1+8+23） | $`1.192 \times 10^{-7}`$ | $`5.960 \times 10^{-8}`$ | $`1.1755 \times 10^{-38}`$ | $`1.4013 \times 10^{-45}`$ | $`3.4028 \times 10^{38}`$ |
| FP16 | 16（1+5+10） | $`9.766 \times 10^{-4}`$ | $`4.883 \times 10^{-4}`$ | $`6.1035 \times 10^{-5}`$ | $`5.9605 \times 10^{-8}`$ | 65,504 |
| BF16 | 16（1+8+7） | $`7.8125 \times 10^{-3}`$ | $`3.90625 \times 10^{-3}`$ | $`1.1755 \times 10^{-38}`$ | $`9.1835 \times 10^{-41}`$ | $`3.3895 \times 10^{38}`$ |
| FP8-E4M3 | 8（1+4+3） | 0.125 | 0.0625 | $`1.5625 \times 10^{-2}`$ | $`1.9531 \times 10^{-3}`$ | 448 |
| FP8-E5M2 | 8（1+5+2） | 0.25 | 0.125 | $`6.1035 \times 10^{-5}`$ | $`1.5259 \times 10^{-5}`$ | 57,344 |

- **FP16 Softmax 溢出对比**：logit 为 [12.0, 11.0, 10.0] 时，$`\ln(65504) = 11.089866`$，朴素 FP16 指数输出 [inf, 59872.0, 22032.0]，Softmax 退化为 [nan, 0.0, 0.0]。
  - 经最大值平移的 FP16 Safe Softmax 输出 [0.665527, 0.244751, 0.090088]，相对 FP64 精确解 [0.665241, 0.244728, 0.090031] 最大绝对误差仅 $`2.864 \times 10^{-4}`$。
- **混合精度保护对比**：微小梯度 $`g = 2^{-25} \approx 2.9802 \times 10^{-8}`$ 裸转 FP16 归零；乘以损失缩放 1,024 后存为 FP16 值 $`3.0518 \times 10^{-5}`$，再在 FP32 除以 1,024 精确还原为 $`2.9802 \times 10^{-8}`$。
  - 从 $`w = 1.0`$ 连续减去 1,000 次步长 $`2^{-12}`$（理论终点 0.755859），纯 FP16 累加全程冻结在 1.000000，FP32 主权重精确落到 0.755859。

### 4.2 严格 IEEE 754 FP32 百万次累加与 Kahan 补偿

以 `f32(0.001)` = 0.0010000000474975（输入表示相对误差 $`4.750 \times 10^{-8}`$）为加数，对比三种策略相对加数精确和 $`n \cdot \mathrm{f32}(0.001)`$ 的纯累加舍入误差：

```python
def fp32_kahan_sum(val_f32: float, n: int) -> float:
    s, c = f32(0.0), f32(0.0)
    for _ in range(n):
        y = f32(val_f32 - c)
        t = f32(s + y)
        c = f32(f32(t - s) - y)
        s = t
    return s
```

| 累加次数 $`n`$ | 加数精确和 | 朴素 FP32 结果（相对误差） | 二叉树求和相对误差 | Kahan 补偿结果（相对误差） |
|---|---|---|---|---|
| 100 | 0.100000 | 0.100000（$`1.909 \times 10^{-7}`$） | $`3.260 \times 10^{-8}`$ | 0.100000（$`3.260 \times 10^{-8}`$） |
| 1,000 | 1.000000 | 0.999991（$`9.346 \times 10^{-6}`$） | $`4.750 \times 10^{-8}`$ | 1.000000（$`4.750 \times 10^{-8}`$） |
| 10,000 | 10.000000 | 10.000411（$`4.106 \times 10^{-5}`$） | $`1.429 \times 10^{-7}`$ | 10.000000（$`4.750 \times 10^{-8}`$） |
| 100,000 | 100.000005 | 99.956696（$`4.331 \times 10^{-4}`$） | $`4.750 \times 10^{-8}`$ | 100.000008（$`2.880 \times 10^{-8}`$） |
| 300,000 | 300.000014 | 301.158630（$`3.862 \times 10^{-3}`$） | $`4.750 \times 10^{-8}`$ | 300.000000（$`4.750 \times 10^{-8}`$） |
| 1,000,000 | 1,000.000047 | 991.141541（$`8.859 \times 10^{-3}`$） | $`4.750 \times 10^{-8}`$ | 1,000.000061（$`1.354 \times 10^{-8}`$） |

百万次累加时 Kahan 精度超出朴素顺序累加 65 万倍；在大底数测试 $`2^{24} + 100,000 \times 1.0`$ 中，朴素累加停留在 16,777,216 吞噬全部增量，Kahan 精确达到 16,877,216。

### 4.3 灾难性抵消与 Welford 单遍方差对比

| 数据集 | 精确样本方差 | 教科书单遍（FP64） | 教科书单遍（FP32） | Welford 单遍（FP64） |
|---|---|---|---|---|
| [1e8+1, 1e8+2, 1e8+3] | 1.0000 | 0.0000（100% 失真） | 0.0000 | 1.0000 |
| 3 × [1e8+1, 1e8+2, 1e8+3]（9 元素） | 0.7500 | -2.0000（负方差） | 0.0000 | 0.7500 |
| [1e9+1, 1e9+2, 1e9+3] | 1.0000 | 0.0000 | -137,438,953,472.0 | 1.0000 |
| [1e9+4, 1e9+7, 1e9+13, 1e9+16] | 30.0000 | -170.6667（负方差） | 0.0000 | 30.0000 |

即便是 64 位双精度，教科书单遍公式在 $`10^8`$ 偏置下仍会算出零方差或负方差，而 Welford 单遍递推在全部四组上精确复原真值。

### 4.4 FlashAttention 四块在线 Softmax 零误差与 HBM 访存对比

构造 $`N = 64`$、$`d = 8`$ 的注意力输入（分 4 块、每块 $`B_c = 16`$），在第 3 块植入强相关键使分数横跨 [-10.241, 25.827]。流式递推核心仅六行：

```python
m_new = max(m_run, m_blk)
alpha = 0.0 if m_run == -math.inf else math.exp(m_run - m_new)
beta = math.exp(m_blk - m_new)
l_new = alpha * l_run + beta * l_blk
o_new = [(alpha * l_run * o_run[j] + beta * pv_blk[j]) / l_new for j in range(d_head)]
```

四块收口后相对全局 Safe Softmax 的最大概率误差为 $`2.220 \times 10^{-16}`$，最大输出向量误差为 $`8.882 \times 10^{-16} < 10^{-15}`$，最终 $`m_{\text{run}} = 25.827`$ 与全局最大值零误差吻合。按单头 FP16（$`d = 64`$、SRAM 192 KB、$`B_c = 384`$）核算不同上下文长度的 HBM 开销：

| 序列长度 $`N`$ | 标准辅助显存（$`\mathbf{P}`$） | Flash 辅助显存（FP32 $`L`$） | 显存压缩倍率 | 标准 HBM 总 IO | Flash HBM 总 IO | IO 下降倍率 |
|---|---|---|---|---|---|---|
| 1,024 | 2.00 MB | 0.0039 MB | 512× | 8.50 MB | 1.38 MB | 6.18× |
| 4,096 | 32.00 MB | 0.0156 MB | 2,048× | 130.00 MB | 17.50 MB | 7.43× |
| 16,384 | 512.00 MB | 0.0625 MB | 8,192× | 2,056.00 MB | 262.00 MB | 7.85× |
| 65,536 | 8,192.00 MB | 0.2500 MB | 32,768× | 32,800.00 MB | 4,120.00 MB | 7.96× |

64K 上下文下单头辅助显存从 8 GB 压至 0.25 MB（缩小 32,768 倍），总 HBM IO 渐近逼近理论比值 $`4 B_c / (3d) = 8.0\times`$。

### 4.5 量化方差 $`\Delta^2/12`$、SmoothQuant 37.9 倍降噪与 GPTQ 补偿

对 50,000 个 $`[-1, 1]`$ 均匀样本做对称 INT8 量化（$`\Delta = 1/127 \approx 0.007874`$），实测噪声方差 $`5.1648 \times 10^{-6}`$，与理论 $`\Delta^2/12 = 5.1667 \times 10^{-6}`$ 比值为 0.9996。

随后测试含百倍激活离群值的线性层 $`\mathbf{Y} = \mathbf{X}\mathbf{W}`$（32 个 token、256 输入通道、32 输出通道，仅通道 0 和 1 乘以 100 倍）：

![SmoothQuant在α=0.5平衡范围，量化MSE降37.9倍](assets/14-floating-point-precision-and-numerical-stability/fig-05.svg)

- **朴素 W8A8**：激活步长膨胀至 $`\Delta_X = 2.2417`$，权重步长仅 $`\Delta_W = 0.007435`$，输出 MSE 高达 7.0513；
- **SmoothQuant（$`\alpha = 0.5`$）**：量化前等价误差 $`< 10^{-11}`$，量化后双侧步长对称收敛至 $`\Delta_{\hat{X}} = \Delta_{\hat{W}} = 0.0989`$，输出 MSE 降至 0.1859，降幅达 37.9 倍；
- **过度迁移（$`\alpha = 1.0`$）**：权重步长反膨至 1.2411，MSE 回弹至 6.4777，呈现 fig-05 的对称 U 形曲线。

最后在强相关校准激活（$`n_{\text{cal}} = 128, d = 8`$）上做对称 INT3 权重量化（仅 7 个刻度 [-3, 3]）：独立最近邻舍入（RTN）输出重构 MSE 为 1.028125，而 GPTQ 按海森逆公式逐列补偿剩余权重后 MSE 压至 0.327539，同位宽下误差缩小 3.14 倍。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】David Goldberg（1991）与 IEEE 754：把浮点算术变成可证明的算术规范

1985 年 IEEE 754 问世前，各家硬件采用迥异进制与截断策略，同一程序换机结果各异。David Goldberg（1991）在《ACM Computing Surveys》系统建立了浮点算术的公理化分析框架 [[2]](https://doi.org/10.1145/103162.103163)，以保护位定理证明硬件只要遵循精确舍入规范，单步相对误差就能严格锁在 $`u`$ 以内；结合 IEEE 754-2019 的次正规数渐进下溢机制 [[1]](https://doi.org/10.1109/IEEESTD.2019.8766229)，Kahan 补偿中的无损差值恢复与 Welford 递推等高稳定性算法才具备跨芯片可移植性。今天在 AI 加速器上启用 Flush-To-Zero 或非标准舍入前，依然必须先核验它是否破坏了上层算子的误差不变式。

### 5.2 【公开案例】FlashAttention 与 FlashAttention-2：用结合律撬动 GPU 存储层级红利

Tri Dao 等人（NeurIPS 2022）指出，长序列注意力的首要瓶颈在于 GPU 片外 HBM 与片上 SRAM 的带宽鸿沟 [[10]](https://arxiv.org/abs/2205.14135)。借助 Online Safe Softmax 分块结合律 [[9]](https://arxiv.org/abs/1805.02867)，FlashAttention 以零近似精确计算换来大幅墙钟提速：在 BERT-large（长度 512）上相比 MLPerf 1.1 纪录提速 15%，GPT-2（长度 1K）提速 3 倍，Long-Range Arena（1K–4K）提速 2.4 倍。

得益于 $`O(N)`$ 显存解锁长上下文，GPT-2 困惑度改善 0.7，长文档分类提升 6.4 个百分点，并首次在 Path-X（16K，61.4% 准确率）和 Path-256（64K，63.1% 准确率）上超越随机猜测 [[10]](https://arxiv.org/abs/2205.14135)。

随后 FlashAttention-2（ICLR 2024）通过推迟块内除法归一化削减非矩阵乘指令、沿序列维跨线程块并行并优化 Warp 切分 [[11]](https://arxiv.org/abs/2307.08691)，相比初版再提速约 2 倍，将 A100 算力利用率从 25%–40% 推升至 50%–73%，端到端训练 GPT 类模型达到单卡最高 225 TFLOPs/s（72% MFU）。

### 5.3 【公开案例】FP8 双格式协同与百亿级大模型三项量化方案

- **FP8 双编码训练（Micikevicius et al., 2022）** [[8]](https://arxiv.org/abs/2209.05433)：前向采用无 Inf、最大 448 的 E4M3，反向梯度采用 5 位指数、最大 57,344 的 E5M2，配合张量级缩放，在 CNN、RNN 及高达 175B 参数的语言模型训练中不改 16 位基线超参即追平 16 位精度。
- **LLM.int8() 离群特征分解（Dettmers et al., NeurIPS 2022）** [[13]](https://arxiv.org/abs/2208.07339)：定位了大模型系统性涌现离群维度，采用向量级归一化并将极少数离群维拆至 16 位乘法，让超过 99.9% 的数值留在 INT8，使 175B 参数模型（OPT-175B / BLOOM）推理显存减半且精度无损。
- **SmoothQuant W8A8 迁移（Xiao et al., ICML 2023）** [[14]](https://arxiv.org/abs/2211.10438)：通过离线对角等价变换把激活离群难度迁往权重，让 OPT、BLOOM、GLM、Llama-1/2 等模型全部矩阵乘运行于纯硬件 W8A8 INT8，实测最高 1.56 倍加速、2 倍显存下降，实现单节点服务 530B 参数模型。
- **GPTQ 二阶海森补偿（Frantar et al., ICLR 2023）** [[15]](https://arxiv.org/abs/2210.17323)：利用近似二阶海森逆在约 4 个 GPU 小时内将 175B GPT 模型一次性压至 3–4 比特且精度损失可忽略，首次实现单卡运行 175B 模型生成推理，相比 FP16 在 A100 上提速约 3.25 倍、在 A6000 上达 4.5 倍。

### 5.4 【示意】大上下文模型低精度训练与推理端到端数值防护

以下为按机制构造的示意算例。面向 32K 上下文、70B 解码器模型可布设四道数值防线：

1. **格式与主权重**：训练采用 BF16（或前向 E4M3 + 反向 E5M2 配合延迟缩放），主权重与优化器状态驻留 FP32，消除窄指数溢出与步长吞噬。
2. **注意力与归一化**：32K 上下文走 FlashAttention-2，片上 SRAM 以 FP32 累加点积与 $`(m, \ell)`$；LayerNorm / RMSNorm 在 FP32 内用中心化或 Welford 计算。
3. **分布式归约**：跨节点梯度 All-Reduce 升至 FP32 做树状或环形归约（$`O(u\log_2 P)`$），检出非有限值即隔离该步。
4. **分阶段量化**：算力受限的 Prefill 用 SmoothQuant（$`\alpha = 0.5`$）启用 W8A8 INT8；显存带宽受限的 Decode 用 GPTQ 4 比特仅权重量化（W4A16），把权重搬运压至四分之一。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：BF16 尾数仅 7 位、比 FP16 粗糙 8 倍，为何大模型预训练仍首选 BF16？**

深度训练对有限相对噪声宽容，却对溢出与下溢归零零容忍。小批次梯度本身携带远超 $`7.8 \times 10^{-3}`$ 的采样噪声，BF16 舍入近似轻微正则；而 FP16 仅 5 位指数，logit 越过 11.09 即上溢成 NaN，微弱梯度低于 $`10^{-8}`$ 即归零。BF16 与 FP32 共享 8 位指数，截断低 16 位即可转换，省去了范围调参 [[7]](https://arxiv.org/abs/1905.12322)。

**Q2：既然 Kahan 求和能把误差锁在 $`2u`$，为何 GPU 矩阵乘不默认采用 Kahan 补偿？**

每步 Kahan 需四次串行加减，数据依赖紧耦合，会拖垮张量核心流水线。GPU 矩阵乘改用**混合精度宽累加器**：输入取 BF16/FP16/FP8，乘积累加在 FP32 寄存器内经硬件 FMA 与树状归约完成，单位舍入缩小四个数量级。Kahan 更适合已在最高位宽（如 FP64）运行的串行归约。

**Q3：FlashAttention 数学零近似，为何 BF16 下实测仍与标准 PyTorch 注意力差 $`10^{-3}`$？**

数学零近似在无限精度 $`\mathbb{R}`$ 成立（FP64 实测最大误差 $`8.88 \times 10^{-16}`$），但有限浮点加法失去结合律。标准实现把 $`\mathbf{P}`$ 舍入成 BF16 写回 HBM 再乘 $`\mathbf{V}`$，FlashAttention 则在片上以 FP32 分块累加并省掉一次低精度截断。差异源于**不同归约顺序与中间舍入次数**，实测 FlashAttention 常更贴近 FP64 真值 [[10]](https://arxiv.org/abs/2205.14135)。

**Q4：SmoothQuant 的 $`\mathrm{diag}(\mathbf{s})^{-1}`$ 缩放会破坏 LayerNorm 或残差主路吗？**

不会。对紧接在 LayerNorm / RMSNorm 后的投影层，将归一化仿射权重 $`\boldsymbol{\gamma}`$ 离线替换为 $`\boldsymbol{\gamma} \oslash \mathbf{s}`$ 即可吸收缩放因子，残差主路不受影响；线性层直连时直接融进前一层权重即可，仅无法前推的分叉节点才需一次轻量逐元素乘 [[14]](https://arxiv.org/abs/2211.10438)。

**Q5：量化误差方差 $`\Delta^2 / 12`$ 在 INT2/INT3 或重尾离群分布下还成立吗？**

不成立。该公式依赖高分辨率无截断假设 [[12]](https://doi.org/10.1109/18.720541)。压到 2–3 比特后仅有 4–8 个桶，密度在桶内剧变且误差与原信号相关；重尾离群值则会使不截断步长失真、硬截断尾部饱和误差占主导，因此极低比特必须结合分组量化与 GPTQ 二阶补偿。

### 6.2 低精度与数值稳定性工程选型与自检清单

![按训练或推理与离群特征选型，才能守住低精度数值底线](assets/14-floating-point-precision-and-numerical-stability/fig-06.svg)

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 动态范围 | 指数运算与梯度是否越过格式最大/最小正规数 | FP16 logit > 11.09 报 NaN、小梯度归零 |
| 2 | 归约精度 | 长求和、内积、Norm 与 All-Reduce 是否用 FP32 累加 | 百万步后统计系统性漂移 |
| 3 | 主权重保护 | 是否保留 FP32 主权重防止 $`\lvert\eta g\rvert < \frac{1}{2}\mathrm{ulp}(w)`$ | loss 停滞但梯度非零 |
| 4 | 指数平移 | Softmax、交叉熵与 KL 是否用 Log-Sum-Exp 平移 | 训练中后期偶发 inf/NaN |
| 5 | 方差抵消 | 流式方差与 LayerNorm 是否避开 $`\sum x^2 - n\bar{x}^2`$ | 大偏置下算出负方差或开方报错 |
| 6 | 分块注意力 | 长上下文是否用 Online Softmax 避免物化 $`N \times N`$ | 上下文翻倍显存四倍增长 OOM |
| 7 | 离群检测 | W8A8 前是否统计通道极值并做 SmoothQuant 迁移 | 量化后困惑度崩溃但权重正常 |
| 8 | 二阶补偿 | 3–4 比特权重量化是否用分组缩放与 GPTQ 补偿 | RTN 在复杂推理上明显掉点 |

---

## 延伸阅读

- **矩阵病态与误差放大**：[MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯](./04-numerical-linear-algebra-and-sparsity.md) 剖析条件数 $`\kappa(\mathbf{A})`$ 如何放大浮点舍入。
- **步长权衡与显存重算**：[MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md) 拆解有限差分舍入拐点与 Gradient Checkpointing 的以算换存思路。
- **约束二次规划**：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) 为 GPTQ 海森逆补偿提供拉格朗日对偶底座。
- **注意力几何与 KV 压缩**：[MATH-11｜现代AI架构与生成｜注意力机制与 Transformer 几何：核视角、Softmax 温度、RoPE 与低秩 KV](./11-transformer-attention-and-rope-geometry.md) 与本篇 FlashAttention 共同构成长上下文加速双主轴。
- **无误差有限域算术与纠删码**：[MATH-25｜日常系统与算法工程｜数论、有限域与密码学纠删码：同余、RSA/ECC、CRC32 与 Reed-Solomon](./25-number-theory-finite-fields-and-coding.md) 展示与有限精度浮点舍入相对的另一条算术路径——在有限域 $`\mathrm{GF}(2^8)`$ 上实现零舍入误差的四则运算，支撑 CRC32 校验与 Reed-Solomon 纠删码。

---

## 参考文献

[1] IEEE Standards Association. IEEE Standard for Floating-Point Arithmetic (IEEE Std 754-2019) (2019) [https://doi.org/10.1109/IEEESTD.2019.8766229](https://doi.org/10.1109/IEEESTD.2019.8766229)

[2] David Goldberg. What Every Computer Scientist Should Know About Floating-Point Arithmetic (1991) [https://doi.org/10.1145/103162.103163](https://doi.org/10.1145/103162.103163)

[3] W. Kahan. Pracniques: Further Remarks on Reducing Truncation Errors (1965) [https://doi.org/10.1145/363707.363723](https://doi.org/10.1145/363707.363723)

[4] Nicholas J. Higham. Accuracy and Stability of Numerical Algorithms (2nd ed., SIAM) (2002) [https://doi.org/10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)

[5] B. P. Welford. Note on a Method for Calculating Corrected Sums of Squares and Products (1962) [https://doi.org/10.1080/00401706.1962.10490022](https://doi.org/10.1080/00401706.1962.10490022)

[6] Paulius Micikevicius et al. Mixed Precision Training (2018) [https://arxiv.org/abs/1710.03740](https://arxiv.org/abs/1710.03740)

[7] Dhiraj Kalamkar et al. A Study of BFLOAT16 for Deep Learning Training (2019) [https://arxiv.org/abs/1905.12322](https://arxiv.org/abs/1905.12322)

[8] Paulius Micikevicius et al. FP8 Formats for Deep Learning (2022) [https://arxiv.org/abs/2209.05433](https://arxiv.org/abs/2209.05433)

[9] Maxim Milakov and Natalia Gimelshein. Online Normalizer Calculation for Softmax (2018) [https://arxiv.org/abs/1805.02867](https://arxiv.org/abs/1805.02867)

[10] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022) [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)

[11] Tri Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (2024) [https://arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

[12] Robert M. Gray and David L. Neuhoff. Quantization (1998) [https://doi.org/10.1109/18.720541](https://doi.org/10.1109/18.720541)

[13] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale (2022) [https://arxiv.org/abs/2208.07339](https://arxiv.org/abs/2208.07339)

[14] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models (2023) [https://arxiv.org/abs/2211.10438](https://arxiv.org/abs/2211.10438)

[15] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (2023) [https://arxiv.org/abs/2210.17323](https://arxiv.org/abs/2210.17323)

---

上一篇：[MATH-13｜现代AI架构与生成｜生成式模型的数学：从变分下界 ELBO、得分匹配到扩散与流匹配](./13-generative-models-vae-diffusion-and-flow.md) · [目录](./README.md) · 下一篇：[MATH-15｜现代AI架构与生成｜因果推断与反事实思维：结构因果模型、do-演算与 A/B 实验的混杂陷阱](./15-causal-inference-and-counterfactuals.md)
