# MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限

> **一句话**：无损压缩的比特下界、统计学的最大似然估计与现代大语言模型的交叉熵训练共享同一个数学对象；真实分布的香农熵 $`H(P)`$ 锁定不可逾越的压缩极限，模型预测偏差的额外代价恰好等于 KL 散度 $`D_{\mathrm{KL}}(P\|Q)`$。
>
> 🎯 **这篇解决什么问题**：
> - 为什么一份生产日志压到某条字节线后换任何无损算法都再难缩减，以及高偏斜信源下 Huffman 编码为何会多花 249.2% 的额外比特；
> - 为什么分类任务和大语言模型预训练几乎清一色采用交叉熵损失，它和最大似然估计（MLE）为何在数学上严格等价；
> - 为什么同样最小化 KL 散度，Forward KL $`D_{\mathrm{KL}}(P\|Q)`$ 会把单峰高斯摊平覆盖空谷，而 Reverse KL $`D_{\mathrm{KL}}(Q\|P)`$ 却宁可丢峰也要锁死单峰；
> - 为什么分布支撑分离时 KL 发散、JS 饱和于 $`\ln 2`$ 零梯度平台而 Wasserstein-1 仍保持线性梯度，以及为什么跨 Tokenizer 比较 Perplexity 会把更强模型排在后面。
>
> 阅读路径与实证说明：第 1 章以压缩、损失函数与评测三类困惑切入；第 2–3 章建立形式化定义并完整证明 Kraft-McMillan 不等式、Gibbs 不等式、香农第一信源编码定理与 MLE 等价性；第 4 章用纯 Python 标准库给出六组数值验算；第 5–6 章剖析三项公开案例、一组构造示意与直觉 Q&A。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（压缩与预测同构）**：任意离散信源 $`P`$ 的无损唯一可译码平均码长必满足香农第一信源编码定理 $`H(P) \le \bar{L}^* < H(P) + 1`$ [[1]](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x) [[8]](https://doi.org/10.1002/047174882X)；用近似分布 $`Q`$ 为 $`P`$ 编码的期望码长即交叉熵 $`H(P, Q) = H(P) + D_{\mathrm{KL}}(P \| Q)`$，压缩每省 1 比特等价于预测精度提升 1 比特。
- **结论 2（Gibbs 不等式与 MLE 等价）**：由 $`\ln t \le t - 1`$ 严格证明 $`D_{\mathrm{KL}}(P \| Q) \ge 0`$ 且取零当且仅当 $`P = Q`$ [[7]](https://doi.org/10.1214/aoms/1177729694) [[8]](https://doi.org/10.1002/047174882X)；有限样本上的最大似然估计与最小化经验 Forward KL $`D_{\mathrm{KL}}(\hat{P}_N \| Q_\theta)`$ 逐点仅差常数 $`H(\hat{P}_N)`$。
- **结论 3（KL 方向决定拟合几何）**：用单峰高斯拟合双峰混合 $`0.5\mathcal{N}(-2, 0.7^2) + 0.5\mathcal{N}(2, 0.7^2)`$ 时，Forward KL 给出矩匹配解 $`\mathcal{N}(0, 2.1190^2)`$，把真密度 0.00962 的谷底抬至 0.18827（Mean-seeking）[[9]](https://www.inference.org.uk/mackay/itila/)。
  - Reverse KL 则收敛于 $`\mathcal{N}(\pm 1.9818, 0.7258^2)`$，锁死单峰并将另一峰压至 $`1.600 \times 10^{-7}`$（Mode-seeking）。
- **结论 4（分离支撑上的梯度分化）**：两分布支撑无重叠时，KL 恒为 $`+\infty`$，JS 散度饱和于 $`\ln 2 \approx 0.6931`$ nats 且梯度归零 [[10]](https://doi.org/10.1109/18.61115) [[12]](https://arxiv.org/abs/1701.04862)；纳入样本空间几何成本的 Wasserstein-1 保持 $`W_1 = |\theta|`$ 与恒定单位梯度 [[11]](https://proceedings.mlr.press/v70/arjovsky17a.html)。
- **结论 5（跨词表评测必须看 BPB）**：Perplexity $`\mathrm{PPL} = \exp(\ell_{\text{tok}})`$ 绑定于词表切分粒度 [[14]](https://doi.org/10.1121/1.2016299)，跨词表横向评测必须换算为 Bits-Per-Byte（BPB）[[15]](https://arxiv.org/abs/2101.00027)。
  - 同段 3600 字节英文上，压缩率同为 0.8000 bits/byte 的两套 Tokenizer（3.2 vs 4.5 bytes/token）测出 PPL 相差 2.06 倍（5.8971 对比 12.1257）。

本篇落在全书六大核心维度中的「不确定性与信息（Uncertainty & Information）」，也是卷二「优化与随机逼近」的开篇。它承接 [MATH-05](./05-probability-bayes-and-heavy-tails.md) 的概率与期望语言，把分布差距转化为可微目标交由 [MATH-07](./07-calculus-autodiff-and-backprop.md) 与 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 求导优化；其 Forward/Reverse KL 分野将在 [MATH-13](./13-generative-models-vae-diffusion-and-flow.md) 的 ELBO 与 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 的 RLHF 策略约束中直接复用。

![从无损压缩码长到语言模型损失，信息论贯穿同一条主线](assets/06-information-theory-entropy-and-kl/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 压缩、交叉熵损失与跨词表评测为何同源 | 比特下界、概率建模、词表粒度 | 日志压缩瓶颈、分类损失、PPL 陷阱 |
| 第 2 章 | 熵、互信息、KL/JS 与 $`W_1`$ 如何形式化 | $`H(P)`$、$`I(X;Y)`$、KL/JS、$`W_1`$ | 信道容量、Mean-seeking vs Mode-seeking |
| 第 3 章 | 四条核心定理如何串联证明 | Kraft-McMillan、Gibbs、MLE | Huffman/算术编码/ANS、BPB 换算 |
| 第 4 章 | 六组机制的精确数值与边界如何复算 | 优先队列、数值积分、中心差分 | 249.2% 冗余、谷底 19.6 倍、PPL 反转 |
| 第 5 章 | 真实系统与前沿 AI 如何落地信息论 | FSE/ANS、平行线反例、UTF-8 | Zstandard (RFC 8878)、WGAN、The Pile |
| 第 6 章 | 高频直觉误区如何澄清、评审查什么 | 单位换算、不对称性、不可压缩 | 五问 Q&A 与八项信息论自检清单 |

---

## 第 1 章 · 动机与直觉：为什么压缩、损失函数和模型评测是同一个问题

工程师常在不同场景分别接触三个工具：存储排查时用 gzip 或 zstd 压日志，训练模型时调用 `CrossEntropyLoss`，评测语言模型时查看 Perplexity。三者分属压缩、训练与评测代码库，底层却共用同一把数学尺子。

### 1.1 动机算例一：日志为何压到一条红线后就纹丝不动

设网关服务每秒输出六种状态日志：OK（0.45）、CACHE_HIT（0.25）、REDIRECT（0.12）、RETRY（0.08）、TIMEOUT（0.06）、ERR_5XX（0.04）。定长 3 比特编码固定占 3.0000 比特/条；把高频事件换成短码字、低频事件换成长码字显然能省空间。

但它最短能压到多少？Shannon（1948）证明 [[1]](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)，这六个概率本身就锁死了香农熵地板 $`H(P) = 2.1063`$ 比特/条——任何无损唯一可译码都无法击穿该下界。若换作更偏斜的健康检查流（95% 正常、5% 异常），理论下界低至 0.2864 比特/条，但逐符号 Huffman 被迫给两类各分 1 比特，平均码长卡死在 1.0000 比特，平白多花 249.2% 的带宽。

### 1.2 动机算例二：分类与自回归训练为何选交叉熵而非 MSE

训练 $`K`$ 分类网络或大语言模型时，模型经 Softmax 输出概率 $`\mathbf{q}`$，真实标签为 one-hot 向量 $`\mathbf{p}`$。若用均方误差 $`\|\mathbf{p} - \mathbf{q}\|_2^2`$，一旦模型初期把真类别概率预测为 0.001，Softmax 雅可比因子 $`q_y(1 - q_y)`$ 会把梯度压扁三个数量级；而交叉熵 $`-\ln q_y`$ 对 logit 的梯度恰为 $`q_y - 1`$，错得越远拉回越猛。

更重要的是，交叉熵等于「数据熵 $`H(P)`$ 加偏差 $`D_{\mathrm{KL}}(P\|Q)`$」，最小化它既等价于无损压缩最短码长，又等价于最大似然估计（MLE）。但当任务转向隐式流形生成或后训练策略约束时，Forward KL 暴露出摊平覆盖空谷与支撑分离爆炸两类短板，引出 Reverse KL、JS 与 Wasserstein-1。

### 1.3 动机算例三：换大词表后，更强的语言模型为何 PPL 反而高出六成

同一段 3600 字节英文测试文段交由两套分词器评测：模型 A 平均 3.2 字节/token（切 1125 tokens），模型 B 平均 4.5 字节/token（切 800 tokens）。即便模型 B 压缩能力强 10%——整段仅需 2592 比特（0.7200 bits/byte），优于模型 A 的 2880 比特（0.8000 bits/byte）——由于 B 每个 token 承载的字节更长，算出的 $`\mathrm{PPL}_B = 9.4479`$ 却比 $`\mathrm{PPL}_A = 5.8971`$ 高出 60%。拿 PPL 跨词表排名会把弱模型误选上线（完整演化见 fig-01）。

---

## 第 2 章 · 形式化定义与几何/信息视角

### 2.1 自信息与香农熵：为什么必须是对数

设离散随机变量 $`X`$ 取值于有限字母表 $`\mathcal{X}`$，概率分布为 $`p(x) = P(X = x)`$。衡量「观测到概率为 $`p`$ 的事件的惊讶度（自信息）」的函数 $`I(p)`$ 需满足三条公理 [[1]](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x) [[8]](https://doi.org/10.1002/047174882X)：（1）单调递减且确定事件 $`I(1) = 0`$；（2）关于 $`p`$ 连续；（3）独立事件联合信息可加，即 $`I(p_A p_B) = I(p_A) + I(p_B)`$。满足柯西对数方程的唯一连续解即对数函数：

$$
I(x) = -\log_b p(x) = \log_b \frac{1}{p(x)}
$$

底数 $`b = 2`$ 对应比特（bit，最优二分查找的 if/else 次数）；底数 $`b = e`$ 对应奈特（nat，求导无多余常数，故 PyTorch `CrossEntropyLoss` 默认用自然对数），换算为 $`1\text{ nat} = 1/\ln 2 \approx 1.4427\text{ bits}`$。取自信息的期望并约定 $`0\log 0 = 0`$，即得香农熵：

$$
H(P) = H(X) = \mathbb{E}_{X \sim P}\bigl[-\log_b P(X)\bigr] = -\sum_{x \in \mathcal{X}} p(x) \log_b p(x)
$$

对二元分布 $`(p, 1-p)`$，二元熵 $`H_2(p) = -p\log_2 p - (1-p)\log_2(1-p)`$ 的二阶导数为：

$$
H_2''(p) = -\frac{1}{\ln 2}\left(\frac{1}{p} + \frac{1}{1-p}\right) < 0 \qquad \forall p \in (0, 1)
$$

海森对角元恒负说明香农熵是关于概率分布的**严格上凹函数**。图 fig-02 蓝线展示了这一几何特征：端点确定事件熵为 0，$`p=0.5`$ 封顶于 1.0000 bit；把两个异构信源混合（如 $`p_1=0.2, p_2=0.8`$ 等权混合到 $`0.5`$）会产生 0.2781 bits 的凹性增量，不确定性必然上升。

![二元熵严格上凹封顶于 1 比特，交叉熵谷底唯一落在 q=p](assets/06-information-theory-entropy-and-kl/fig-02.svg)

### 2.2 条件熵、链式法则与互信息

推广到联合分布 $`P(X, Y)`$，定义联合熵 $`H(X, Y) = -\sum_{x, y} p(x, y)\log p(x, y)`$ 与条件熵 $`H(Y \mid X) = -\sum_{x, y} p(x, y)\log p(y \mid x)`$。将 $`p(x, y) = p(x)p(y \mid x)`$ 代入对数拆为加法，立得熵的链式法则：

$$
H(X, Y) = H(X) + H(Y \mid X), \qquad H(X_1, \dots, X_T) = \sum_{t=1}^{T} H(X_t \mid X_{<t})
$$

这正是自回归语言模型逐 token 累加损失的理论来源。进一步定义互信息 $`I(X; Y)`$ 衡量观测 $`Y`$ 后对 $`X`$ 不确定性的削减量 [[8]](https://doi.org/10.1002/047174882X)：

$$
I(X; Y) = H(X) - H(X \mid Y) = H(X) + H(Y) - H(X, Y) = \sum_{x, y} p(x, y) \log \frac{p(x, y)}{p(x)p(y)} = D_{\mathrm{KL}}(P_{X,Y} \| P_X P_Y)
$$

互信息天然对称，且 $`I(X; Y) = 0`$ 当且仅当 $`X, Y`$ 严格独立（不像 [MATH-05](./05-probability-bayes-and-heavy-tails.md) 中的相关系数会漏掉非线性关系）。对二进制对称信道（BSC，输入等概、翻转率 $`\epsilon`$），$`I(X; Y) = 1 - H_2(\epsilon)`$：$`\epsilon = 0.10`$ 时容量降至 0.5310 bits，$`\epsilon = 0.50`$ 时完全归零。对马尔可夫链 $`X \to Y \to Z`$ 还成立数据处理不等式 $`I(X; Z) \le I(X; Y)`$：任何确定性或随机后处理都不可能凭空增加关于原始输入的信息。

### 2.3 交叉熵与 KL 散度：用错分布的额外比特税

若数据服从真实分布 $`P`$，却按近似模型 $`Q`$ 的理想码长 $`-\log Q(x)`$ 编码，消耗的期望码长称为交叉熵 $`H(P, Q)`$；它超出最优下界 $`H(P)`$ 的多余部分，就是 Kullback 与 Leibler（1951）定义的 KL 散度（相对熵）[[7]](https://doi.org/10.1214/aoms/1177729694)：

$$
H(P, Q) = -\sum_{x \in \mathcal{X}} p(x) \log q(x) = H(P) + D_{\mathrm{KL}}(P \| Q), \qquad D_{\mathrm{KL}}(P \| Q) = \sum_{x \in \mathcal{X}} p(x) \log \frac{p(x)}{q(x)}
$$

图 fig-02 将该恒等式完整呈现：固定 $`P = (0.7, 0.3)`$（橙线 $`H(P) = 0.8813`$ bits），红线 $`H(P, Q_q)`$ 始终被托在橙线之上，仅在 $`q = 0.7`$ 处触底，多出的高度恰好是绿线 $`D_{\mathrm{KL}}(P \| Q_q)`$。连续情形下求和换为积分；虽然连续微分熵 $`-\int p\ln p\,dx`$ 可取负值且依赖坐标缩放，连续 KL 散度在可逆变换下严格不变且恒非负。

### 2.4 KL 不对称性：Forward KL 与 Reverse KL 的几何分野

KL 散度既不对称也不满足三角不等式，因此叫散度而非距离。用单峰参数分布 $`q_\theta(x)`$ 逼近多峰真实分布 $`p(x)`$ 时，把 $`p`$ 与 $`q_\theta`$ 互换位置会导致截然相反的拟合几何 [[9]](https://www.inference.org.uk/mackay/itila/)：

- **Forward KL（Mean-seeking / 覆盖模态）**：在 $`D_{\mathrm{KL}}(p \| q_\theta) = \int p(x)\ln\frac{p(x)}{q_\theta(x)}\,dx`$ 中，只要 $`p(x) > 0`$ 而 $`q_\theta(x) \to 0`$，被积项即发散至 $`+\infty`$，模型被迫铺平覆盖全部模态。
  - 对单峰高斯族求偏导置零，得全局唯一闭式矩匹配解：$`\mu^* = \mathbb{E}_p[X]`$、$`(\sigma^*)^2 = \mathrm{Var}_p(X)`$。
- **Reverse KL（Mode-seeking / 锁定模态）**：在 $`D_{\mathrm{KL}}(q_\theta \| p) = \mathbb{E}_{q_\theta}[-\ln p(X)] - h(q_\theta)`$ 中，权重由 $`q_\theta`$ 掌控；在 $`p(x) \approx 0`$ 的空谷赋概率触发巨罚，在某峰令 $`q_\theta \approx 0`$ 则无代价（零强迫）。
  - 同时熵项 $`-h(q_\theta)`$ 防止塌缩为脉冲，最终把 $`q_\theta`$ 紧缩进单个主峰。

![Forward KL 铺平覆盖双峰，Reverse KL 锁死单峰](assets/06-information-theory-entropy-and-kl/fig-03.svg)

图 fig-03 在双峰混合 $`p(x) = 0.5\mathcal{N}(-2, 0.7^2) + 0.5\mathcal{N}(2, 0.7^2)`$ 上展示该分野：蓝线 Forward KL 最优解 $`\mathcal{N}(0, 2.1190^2)`$ 在真密度仅 0.00962 的谷底塞入 0.18827（19.6 倍）；红虚线 Reverse KL 最优解 $`\mathcal{N}(1.9818, 0.7258^2)`$ 精准守住右峰并把谷底压至 0.01322，左峰密度则跌至 $`1.600 \times 10^{-7}`$。

预训练 MLE 对应 Forward KL 追求广覆盖，而变分推断 ELBO（[MATH-13](./13-generative-models-vae-diffusion-and-flow.md)）与 RLHF 惩罚（[MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md)）选用 Reverse KL 防止策略跑到参考分布外的低密度区胡说。

### 2.5 JS 散度与 Wasserstein-1 距离：分离支撑上的梯度危机

Jianhua Lin（1991）以中点混合 $`M = \frac{1}{2}(P + Q)`$ 构造了对称有界的 Jensen-Shannon 散度 [[10]](https://doi.org/10.1109/18.61115)：

$$
D_{\mathrm{JS}}(P \| Q) = \frac{1}{2} D_{\mathrm{KL}}(P \| M) + \frac{1}{2} D_{\mathrm{KL}}(Q \| M) \in [0, \ln 2]
$$

尽管 JS 解决了不对称和无穷大问题（$`\sqrt{D_{\mathrm{JS}}}`$ 甚至构成度量），它和 KL 仍共享致命盲区：**二者只逐点比较同一坐标处的概率比值，对样本空间本身的几何距离视而不见**。一旦 $`P`$ 和 $`Q`$ 支撑分离，不管隔多远都有 $`D_{\mathrm{JS}} \equiv \ln 2`$、总变差 $`\delta_{\mathrm{TV}} \equiv 1`$，梯度全线归零。高维图像位于低维流形上，两随机流形几乎必然不交，这是原始 GAN 梯度消失的几何根因 [[12]](https://arxiv.org/abs/1701.04862)。

最优传输理论 [[13]](https://doi.org/10.1007/978-3-540-71050-9) 提供的 Wasserstein-1 距离（推土机距离）把分布 $`P`$ 搬成 $`Q`$ 所需的最小「质量 × 距离」总运费纳入目标，并由 Kantorovich-Rubinstein 对偶转为 1-Lipschitz 势能函数上的期望差 [[11]](https://proceedings.mlr.press/v70/arjovsky17a.html)：

$$
W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(X, Y) \sim \gamma}\bigl[\|X - Y\|\bigr] = \sup_{\|f\|_L \le 1} \Bigl(\mathbb{E}_{X \sim P}[f(X)] - \mathbb{E}_{Y \sim Q}[f(Y)]\Bigr)
$$

一维实轴上它直接化简为两条 CDF 围成的绝对面积 $`W_1(P, Q) = \int_{-\infty}^{+\infty} |F_P(x) - F_Q(x)|\,dx`$。图 fig-04 展示了 $`\mathrm{Unif}[0, 1]`$ 与 $`\mathrm{Unif}[\theta, \theta+1]`$ 的对照：$`\theta > 0`$ 时 KL 已为 $`+\infty`$，$`\theta \ge 1`$ 支撑分离后 JS 与 TV 全面平顶，唯独 $`W_1 = \theta`$ 保持恒定斜率 1；图 fig-05 则给出四种散度与距离的横向总表。

![分布支撑分离后 JS 饱和零梯度，Wasserstein-1 保持线性](assets/06-information-theory-entropy-and-kl/fig-04.svg)

![四种分布散度与距离的对称性、支撑要求和梯度表现对照](assets/06-information-theory-entropy-and-kl/fig-05.svg)

---

## 第 3 章 · 核心定理推导：压缩极限、Gibbs 不等式与 MLE 等价性

### 3.1 定理 1（Kraft-McMillan 不等式）：码长预算的守恒律

满足「任意码字非另一码字前缀」的编码叫前缀码；只要任意拼接比特流可唯一反解，叫唯一可译码。

**定理 1（Kraft-McMillan 不等式）**
对字母表大小 $`m`$ 的二进制编码，存在码长为 $`l_1, \dots, l_m \in \mathbb{N}^+`$ 的前缀码（或唯一可译码）[[3]](https://doi.org/10.1109/TIT.1956.1056818) [[8]](https://doi.org/10.1002/047174882X)，当且仅当：

$$
\sum_{i=1}^{m} 2^{-l_i} \le 1
$$

**证明**

对前缀码，取深度 $`l_{\max} = \max_i l_i`$ 的完全二叉树（底层共 $`2^{l_{\max}}`$ 片叶子）。深度 $`l_i`$ 的码字占据下方 $`2^{l_{\max}-l_i}`$ 片叶子，前缀无关保证各子树叶集互不相交，故 $`\sum 2^{l_{\max}-l_i} \le 2^{l_{\max}} \iff \sum 2^{-l_i} \le 1`$。充分性按码长非递减排序并在最左可用节点贪心剪枝即得。

对一般唯一可译码，McMillan（1956）对任意正整数 $`k`$ 展开 $`k`$ 次幂 [[3]](https://doi.org/10.1109/TIT.1956.1056818)：

$$
\left(\sum_{i=1}^{m} 2^{-l_i}\right)^k = \sum_{n=k}^{k l_{\max}} N(n)\, 2^{-n} \le \sum_{n=k}^{k l_{\max}} 2^n \cdot 2^{-n} \le k l_{\max}
$$

其中 $`N(n)`$ 是总长恰为 $`n`$ 比特的 $`k`$ 符号序列数，由唯一可译性必有 $`N(n) \le 2^n`$。两边开 $`k`$ 次方并令 $`k \to \infty`$，因 $`(k l_{\max})^{1/k} \to 1`$，立得 $`\sum 2^{-l_i} \le 1`$。证毕。

码长分配是一场总预算为 1 的零和博弈，且放弃前缀码去折腾非即时唯一可译码换不来任何码长红利。

### 3.2 定理 2（Gibbs 不等式）：KL 散度恒非负

**定理 2（Gibbs 不等式 / 信息不等式）**
设 $`P, Q`$ 为有限集 $`\mathcal{X}`$ 上的概率分布且 $`p(x) > 0 \implies q(x) > 0`$，则 $`D_{\mathrm{KL}}(P \| Q) \ge 0`$ [[7]](https://doi.org/10.1214/aoms/1177729694) [[8]](https://doi.org/10.1002/047174882X)，等号成立当且仅当对一切 $`x`$ 有 $`p(x) = q(x)`$。

**证明**

函数 $`g(t) = \ln t - (t - 1)`$（$`t > 0`$）求导得 $`g'(t) = 1/t - 1`$，在 $`t = 1`$ 取唯一极大值 0，故对一切 $`t > 0`$ 有 $`\ln t \le t - 1`$（仅 $`t = 1`$ 取等）。记 $`\mathcal{X}_+ = \{x : p(x) > 0\}`$，代入 $`t = q(x)/p(x)`$：

$$
-D_{\mathrm{KL}}(P \| Q) = \sum_{x \in \mathcal{X}_+} p(x)\ln\frac{q(x)}{p(x)} \le \sum_{x \in \mathcal{X}_+} p(x)\left(\frac{q(x)}{p(x)} - 1\right) = \sum_{x \in \mathcal{X}_+} q(x) - 1 \le 0
$$

两边乘 $`-1`$ 即得 $`D_{\mathrm{KL}}(P \| Q) \ge 0`$。取等要求对所有 $`x \in \mathcal{X}_+`$ 有 $`q(x) = p(x)`$，且归一化迫使支撑外 $`q(x) = 0 = p(x)`$。换以 2 为底仅乘正常数 $`1/\ln 2`$。证毕。

由此立得三条推论：（1）交叉熵下界 $`H(P, Q) \ge H(P)`$；（2）互信息非负 $`I(X; Y) \ge 0 \implies H(X \mid Y) \le H(X)`$（期望意义下条件减熵）；（3）取 $`Q`$ 为均匀分布 $`U`$ 得最大熵界 $`H(P) \le \log_2 |\mathcal{X}|`$。

### 3.3 定理 3（香农第一信源编码定理）：无损压缩上下界

**定理 3（香农第一信源编码定理）**
对离散信源 $`P = (p_1, \dots, p_m)`$，任意二进制唯一可译码的平均码长满足 $`\bar{L} \ge H(P)`$ [[1]](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x) [[8]](https://doi.org/10.1002/047174882X)；且最优前缀码（Huffman 码 [[2]](https://doi.org/10.1109/JRPROC.1952.273898)）的平均码长 $`\bar{L}^*`$ 满足：

$$
H(P) \le \bar{L}^* < H(P) + 1
$$

**证明**

由定理 1，任意唯一可译码满足 $`C = \sum_{i=1}^m 2^{-l_i} \le 1`$。令 $`q_i = 2^{-l_i}/C`$ 得合法分布 $`Q`$ 且 $`l_i = -\log_2 q_i - \log_2 C`$，代入即得：

$$
\bar{L} - H(P) = \sum_{i=1}^{m} p_i(-\log_2 q_i - \log_2 C + \log_2 p_i) = D_{\mathrm{KL}}(P \| Q) + \log_2 \frac{1}{C} \ge 0
$$

等号仅当 $`C = 1`$ 且每个 $`p_i = 2^{-l_i}`$ 时成立。再证上界：取香农码长 $`l_i = \lceil -\log_2 p_i \rceil`$，因 $`2^{-l_i} \le p_i`$ 故满足 Kraft 不等式存在合法前缀码；又因 $`l_i < -\log_2 p_i + 1`$，加权求和得 $`\bar{L}^* \le \bar{L}_{\text{Shannon}} < H(P) + 1`$。证毕。

这一 1 比特窄带串起了无损编码的演进：
- **Huffman（1952）** [[2]](https://doi.org/10.1109/JRPROC.1952.273898) 达到单符号前缀码最优，但在高偏斜信源（如 $`p_1=0.95`$，理想码长 0.0740 bit 却须取整为 1 bit）上损耗逼近 1 比特；
- **分块编码** 将 $`k`$ 个符号打包使上界缩至 $`H(P) + 1/k`$，但词表按 $`|\mathcal{X}|^k`$ 爆炸；
- **算术编码（Witten/Neal/Cleary, 1987）** [[4]](https://doi.org/10.1145/214762.214771) 将整条 $`N`$ 符号消息映射为宽度 $`W = \prod p(x_t)`$ 的嵌套区间，总长至多 $`-\log_2 W + 2`$ 比特，每符号均摊 $`\le H(P) + 2/N`$ 且支持动态概率模型；
- **非对称数系 ANS（Duda, 2013）** [[5]](https://arxiv.org/abs/1311.2540) 用单自然数状态加几 KB 查表自动机（tANS / FSE）兼得算术编码级压缩率与 Huffman 级解码速度 [[6]](https://datatracker.ietf.org/doc/html/rfc8878)。

### 3.4 定理 4（MLE 等价于最小化 Forward KL）与 PPL / BPB 换算

**定理 4（MLE 与经验 Forward KL 等价定理）**
对独立同分布样本集 $`\mathcal{D} = \{x_1, \dots, x_N\}`$ 及经验分布 $`\hat{P}_N(x) = \frac{1}{N}\sum_{n=1}^N \mathbb{I}(x_n = x)`$，最大化对数似然等价于最小化经验 Forward KL：

$$
\arg\max_\theta \frac{1}{N}\sum_{n=1}^{N} \ln Q_\theta(x_n) = \arg\min_\theta H(\hat{P}_N, Q_\theta) = \arg\min_\theta D_{\mathrm{KL}}(\hat{P}_N \| Q_\theta)
$$

**证明**

将平均负对数似然（NLL）按取值 $`x`$ 归并：

$$
\mathcal{L}_{\mathrm{NLL}}(\theta) = -\frac{1}{N}\sum_{n=1}^{N} \ln Q_\theta(x_n) = -\sum_{x \in \mathcal{X}} \hat{P}_N(x)\ln Q_\theta(x) = H(\hat{P}_N) + D_{\mathrm{KL}}(\hat{P}_N \| Q_\theta)
$$

经验熵 $`H(\hat{P}_N)`$ 与 $`\theta`$ 无关，故 $`\nabla_\theta \mathcal{L}_{\mathrm{NLL}}(\theta) = \nabla_\theta D_{\mathrm{KL}}(\hat{P}_N \| Q_\theta)`$。证毕。

落实到语言模型评测，设 UTF-8 字节长 $`L_B`$ 的文本经某套 Tokenizer（如 BPE [[16]](https://arxiv.org/abs/1508.07909)）切分为 $`L_T`$ 个 token。单 token 损失（nats）与困惑度（Jelinek et al., 1977）[[14]](https://doi.org/10.1121/1.2016299) 满足：

$$
\ell_{\text{tok}} = -\frac{1}{L_T}\sum_{t=1}^{L_T} \ln Q_\theta(w_t \mid w_{<t}), \qquad \mathrm{PPL} = \exp(\ell_{\text{tok}}) = 2^{B_{\text{total}} / L_T}
$$

其中 $`B_{\text{total}} = -\log_2 Q_\theta(\mathbf{s})`$ 为整段文本的无损压缩总比特数。只要换更粗的词表使 $`L_T`$ 缩小为 $`r L_T`$，即使 $`B_{\text{total}}`$ 不变，PPL 也会按幂次律放大为 $`\mathrm{PPL}^{1/r}`$。除以词表无关的字节长度 $`L_B`$ 即得 Bits-Per-Byte（BPB）[[15]](https://arxiv.org/abs/2101.00027)：

$$
\mathrm{BPB} = \frac{B_{\text{total}}}{L_B} = \frac{L_T}{L_B} \cdot \frac{\ell_{\text{tok}}}{\ln 2} = \frac{L_T}{L_B} \log_2(\mathrm{PPL})
$$

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下六组实验均仅用 Python 标准库（`math`、`heapq`、`random`）复算，与正文和配图逐位对齐。

### 4.1 实验一：二元熵凹性与交叉熵谷底唯一性

计算 $`H_2(p)`$ 与固定 $`P=(0.7, 0.3)`$ 时的 $`H(P, Q_q)`$，测得 $`H_2(0.5) = 1.0000`$ bits、$`H_2(0.7) = 0.8813`$ bits，$`(0.2, 0.8)`$ 处凹性间隙 0.2781 bits。扫描模型预测 $`q`$ 结果如下：

| 模型预测 $`q`$ | 交叉熵 $`H(P, Q_q)`$（bits） | KL 散度 $`D_{\mathrm{KL}}(P \Vert Q_q)`$（bits） | 相对 $`H(0.7)`$ 额外开销 |
|---|---|---|---|
| 0.05 | 3.0475 | 2.1663 | +245.8% |
| 0.10 | 2.3710 | 1.4897 | +169.0% |
| 0.30 | 1.3702 | 0.4890 | +55.5% |
| 0.50 | 1.0000 | 0.1187 | +13.5% |
| 0.70 | 0.8813 | 0.0000 | 0.0%（唯一谷底） |
| 0.85 | 0.9852 | 0.1039 | +11.8% |
| 0.95 | 1.3484 | 0.4671 | +53.0% |

把高频正类（0.7）误判为 0.05 的惩罚（2.1663 bits）远大于高估为 0.95 的惩罚（0.4671 bits），体现了对数损失对自信答错的强纠正。

### 4.2 实验二：日志信源 Huffman 树与高偏斜信源的算术编码优势

用标准库 `heapq` 构造第 1.1 节六符号日志信源（信源 A）的 Huffman 前缀树：

```python
import heapq

def build_huffman_codes(probs: dict[str, float]) -> dict[str, str]:
    heap = [(p, i, sym) for i, (sym, p) in enumerate(probs.items())]
    heapq.heapify(heap)
    counter = len(heap)
    while len(heap) > 1:
        p1, _, n1 = heapq.heappop(heap)
        p2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (p1 + p2, counter, (n1, n2)))
        counter += 1
    codes: dict[str, str] = {}
    def walk(node: object, prefix: str) -> None:
        if isinstance(node, str):
            codes[node] = prefix
        else:
            walk(node[0], prefix + "0")
            walk(node[1], prefix + "1")
    walk(heap[0][2], "")
    return codes
```

信源 A（$`H(P) = 2.1063`$ bits / 1.4600 nats）的最优编码表如下：

| 日志符号 | 概率 $`p_i`$ | 理想码长 $`-\log_2 p_i`$ | Huffman 码字 | 码长 $`l_i`$ | Kraft 贡献 $`2^{-l_i}`$ |
|---|---|---|---|---|---|
| OK | 0.45 | 1.1520 | 0 | 1 | 0.50000 |
| CACHE_HIT | 0.25 | 2.0000 | 10 | 2 | 0.25000 |
| REDIRECT | 0.12 | 3.0589 | 110 | 3 | 0.12500 |
| RETRY | 0.08 | 3.6439 | 1110 | 4 | 0.06250 |
| TIMEOUT | 0.06 | 4.0589 | 11111 | 5 | 0.03125 |
| ERR_5XX | 0.04 | 4.6439 | 11110 | 5 | 0.03125 |

实测 Huffman 平均码长 $`\bar{L} = 2.1300`$ bits，冗余仅 0.0237 bits，Kraft 和严格为 1.0000 且两两无前缀冲突。但在高偏斜二元信源 B（$`P = (0.95, 0.05)`$，$`H(P) = 0.2864`$ bits）上，单符号 Huffman 困在 1.0000 bit（多花 249.2%）；4 符号分块 Huffman（16 元组）将均摊码长拉低到 0.3672 bits/符号；算术编码在 $`N = 1000`$ 符号流上仅需 $`\le 0.2884`$ bits/符号，贴紧熵下界。

### 4.3 实验三：二进制对称信道上的链式法则与互信息

在等概输入 BSC 上按熵差与联合 KL 两条独立路径复算互信息，二者在全部档位误差低于 $`10^{-12}`$，精确吻合 $`I(X; Y) = 1 - H_2(\epsilon)`$：

| 翻转率 $`\epsilon`$ | $`H(X)`$（bits） | $`H(Y \mid X)`$（bits） | $`H(X, Y)`$（bits） | $`I(X; Y)`$（bits） |
|---|---|---|---|---|
| 0.00 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 0.05 | 1.0000 | 0.2864 | 1.2864 | 0.7136 |
| 0.10 | 1.0000 | 0.4690 | 1.4690 | 0.5310 |
| 0.20 | 1.0000 | 0.7219 | 1.7219 | 0.2781 |
| 0.50 | 1.0000 | 1.0000 | 2.0000 | 0.0000 |

### 4.4 实验四：双峰高斯混合上的 Forward KL 与 Reverse KL 数值优化

在 $`[-10, 10]`$ 上取 4000 中点网格（$`dx = 0.005`$，先校验 $`\int p(x)\,dx = 1`$ 误差 $`< 10^{-10}`$），拟合 $`p(x) = 0.5\mathcal{N}(-2, 0.7^2) + 0.5\mathcal{N}(2, 0.7^2)`$。Forward KL 由矩匹配给出闭式解 $`\mu^* = 0`$、$`\sigma^* = \sqrt{4 + 0.49} = 2.1190`$；Reverse KL 经网格加坐标下降（步长折半至 $`10^{-5}`$）在右峰收敛于 $`\mu^* = 1.9818`$、$`\sigma^* = 0.7258`$（受左峰原点拖尾微弱吸引，比 $`\ln 2`$ 略低至 0.6859 nats）：

```python
def kl_q_p_nats(xs: list[float], dx: float, mu: float, sigma: float) -> float:
    total = 0.0
    for x in xs:
        qx = normal_pdf(x, mu, sigma)
        if qx > 1e-300:
            px = max(bimodal_gmm_pdf(x), 1e-300)
            total += qx * math.log(qx / px) * dx
    return total
```

| 优化方向与最优解 | $`\mu^*`$ | $`\sigma^*`$ | $`D_{\mathrm{KL}}(p \Vert q)`$ | $`D_{\mathrm{KL}}(q \Vert p)`$ | 谷底 $`q(0)`$（真值 0.00962） | 左峰 $`q(-2)`$（真值 0.28496） |
|---|---|---|---|---|---|---|
| Forward KL（铺平覆盖） | 0.0000 | 2.1190 | 0.4205 nats（0.6067 bits） | 0.8101 nats | 0.18827（19.6 倍） | 0.12060 |
| Reverse KL（锁死右峰） | 1.9818 | 0.7258 | 6.8390 nats | 0.6859 nats（0.9895 bits） | 0.01322 | $`1.600 \times 10^{-7}`$ |

交叉评估反差鲜明：Reverse KL 最优解一旦拿去算 Forward KL，代价从 0.4205 跃升至 6.8390 nats（超过 16 倍），因漏掉左峰触发了零概率重罚。

### 4.5 实验五：分离支撑上的 KL、JS、TV 与 Wasserstein-1 数值验证

对 $`\mathrm{Unif}[0, 1]`$ 与 $`\mathrm{Unif}[\theta, \theta+1]`$ 用 4000 网格积分核验一维 CDF 面积 $`W_1 = |\theta|`$：

| 平移 $`\theta`$ | $`D_{\mathrm{KL}}(P \Vert Q_\theta)`$ | JS（nats） | TV | 解析 $`W_1`$ | 数值 $`W_1`$ |
|---|---|---|---|---|---|
| 0.00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 0.25 | $`+\infty`$ | 0.1733 | 0.2500 | 0.2500 | 0.2500 |
| 0.50 | $`+\infty`$ | 0.3466 | 0.5000 | 0.5000 | 0.5000 |
| 1.00 | $`+\infty`$ | 0.6931（$`\ln 2`$） | 1.0000 | 1.0000 | 1.0000 |
| 1.50 | $`+\infty`$ | 0.6931（饱和） | 1.0000 | 1.5000 | 1.5000 |
| 2.00 | $`+\infty`$ | 0.6931（饱和） | 1.0000 | 2.0000 | 2.0000 |

即使换作全实轴略有重叠的窄高斯 $`\mathcal{N}(0, 0.05^2)`$ 与 $`\mathcal{N}(\theta, 0.05^2)`$，中心差分（$`h = 10^{-4}`$）测得 $`dD_{\mathrm{JS}}/d\theta`$ 在 $`\theta = 0.10, 0.20, 0.50, 1.00`$ 时依次为 4.496、1.372、$`4.464 \times 10^{-5}`$ 与 $`5.551 \times 10^{-13}`$——仅相隔 20 个标准差便在低精度浮点训练（[MATH-14](./14-floating-point-precision-and-numerical-stability.md)）中完全消失，而 $`dW_1/d\theta`$ 恒为 1.0。

### 4.6 实验六：MLE 等价性与双词表 PPL 反转 vs BPB 还原

从四分类真分布 $`(0.40, 0.30, 0.20, 0.10)`$ 抽 $`N = 2000`$ 样本（种子 202606），得经验分布 $`\hat{P}_{2000} = (0.4125, 0.2945, 0.1940, 0.0990)`$、$`H(\hat{P}_{2000}) = 1.2724`$ nats。

对 MLE 解、真分布、均匀分布与失真分布 $`(0.70, 0.10, 0.10, 0.10)`$ 分别验算，$`\mathcal{L}_{\mathrm{NLL}} = H(\hat{P}) + D_{\mathrm{KL}}(\hat{P}\|Q)`$ 的四组结果（1.2724、1.2727、1.3863、1.4999 nats，对应 KL 0.0000、0.0003、0.1139、0.2275 nats）误差全部小于 $`10^{-12}`$。

再复算同段 $`L_B = 3600`$ UTF-8 字节英文在两套词表下的 PPL 与 BPB：

| 对比场景与模型 | $`L_T`$ | 总信息量（bits） | 单 token 损失（nats / bits） | PPL | BPB（bits/byte） |
|---|---|---|---|---|---|
| 场景一 · 模型 A（3.2 B/tok） | 1125 | 2880.0 | 1.7745 / 2.5600 | 5.8971 | 0.8000 |
| 场景一 · 模型 B（4.5 B/tok） | 800 | 2880.0 | 2.4953 / 3.6000 | 12.1257 | 0.8000 |
| 场景二 · 模型 B 强 10%（4.5 B/tok） | 800 | 2592.0 | 2.2458 / 3.2400 | 9.4479 | 0.7200 |

场景一中同等压缩能力的模型 PPL 差出 2.06 倍；场景二中少用 288 比特压缩的更强模型 B 仍以 PPL 9.4479 败于 A 的 5.8971，唯独 BPB（0.7200 < 0.8000）忠实反映真实优劣。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】从 Shannon (1948) 到 Zstandard (RFC 8878)：Huffman 与 FSE/ANS 的分工

Shannon（1948）定下信源编码极限后 [[1]](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)，传统 DEFLATE（gzip / zlib）用 Huffman 编码 [[2]](https://doi.org/10.1109/JRPROC.1952.273898) 换高速却吃亏在整数码长；算术编码 [[4]](https://doi.org/10.1145/214762.214771) 贴近 $`H(P)`$ 却因乘法重归一化拖慢吞吐。Jarek Duda（2013）提出非对称数系（ANS）[[5]](https://arxiv.org/abs/1311.2540)，以单自然数状态加几 KB 查表自动机实现了算术编码级压缩率与快于 Huffman 的查表解码。

Yann Collet 设计、2021 年发布为 IETF RFC 8878 的 Zstandard（zstd）[[6]](https://datatracker.ietf.org/doc/html/rfc8878) 精准组合了两条路线：对 256 符号、分布相对均衡的字面量字节流（Literals）保留多路并行 Huffman 编码，榨满 CPU 吞吐；对 LZ77 产出的高度偏斜序列元数据（Literals Length、Match Length 与 Offset）改用查表式 ANS 实现 Finite State Entropy（FSE），消灭单符号整数码长浪费。

### 5.2 【公开案例】WGAN（Arjovsky et al., ICML 2017）：平行线反例改写生成模型训练

原始 GAN 在最优判别器下最小化 JS 散度，却频频遭遇生成器梯度消失与模式坍缩。Arjovsky、Chintala 与 Bottou（ICML 2017，Example 1: *Learning parallel lines*）[[11]](https://proceedings.mlr.press/v70/arjovsky17a.html) 及 Arjovsky & Bottou（ICLR 2017）[[12]](https://arxiv.org/abs/1701.04862) 构造了二维反例：设 $`Z \sim \mathrm{Unif}[0, 1]`$，真实分布 $`\mathbb{P}_0 = (0, Z)`$ 与生成分布 $`\mathbb{P}_\theta = (\theta, Z)`$ 是两条垂直平行线段。

只要 $`\theta \neq 0`$，两线段支撑完全分离，导致 Forward/Reverse KL 恒为 $`+\infty`$、JS 恒为 $`\ln 2`$（在 $`\theta = 0`$ 间断且其余处导数为 0）、TV 恒为 1；唯有 $`W_1(\mathbb{P}_0, \mathbb{P}_\theta) = |\theta|`$ 连续且处处提供拉回梯度。

这一洞察直接塑造了后续生成架构的两条主干：一是直接基于最优传输的 WGAN 与流匹配，二是在扩散模型中先加高斯噪声撑满高维空间、令支撑重叠后再安全运用 KL 与得分匹配（见 [MATH-13](./13-generative-models-vae-diffusion-and-flow.md)）。

### 5.3 【公开案例】The Pile（Gao et al., 2020）与语言模型评测转向 BPB

子词分词（BPE [[16]](https://arxiv.org/abs/1508.07909) 等）使不同大模型的词表横跨 32K 到 256K，单 token 字节数大相径庭。EleutherAI 的 Leo Gao 等人在发布 825 GiB 语料库 The Pile（2020）[[15]](https://arxiv.org/abs/2101.00027) 第 3.1 节时，明确以按 UTF-8 字节归一化的 Bits-Per-Byte（BPB）作为首选基准指标：一方面彻底消除不同 Tokenizer 切分长度 $`L_T`$ 对 PPL 的扭曲，另一方面回避 Unicode 字符计数在多字节符号与组合字符上的歧义。

论文同时报告 GPT-2 分词器在 The Pile 上的精确比例 $`L_T / L_B = 0.29335`$ tokens/byte（约 3.4089 bytes/token），令跨家族模型回归统一香农比特标尺。

### 5.4 【示意】按机制构造的策略蒸馏与线上分布漂移监控选型

以下为按机制构造的示意算例，对照图 fig-06 决策树演示两类高频工程取舍。

![按任务目标与词表边界选择信息论损失函数与评测指标](assets/06-information-theory-entropy-and-kl/fig-06.svg)

1. **小模型蒸馏大模型的方向选择**：用 1.5B 小模型蒸馏 70B 教师的多峰代码输出分布时，若直接最小化 Forward KL，容量受限的小模型会试图兼顾递归与迭代两峰，在谷底拼出语法错乱片段；改用 Reverse KL 后，小模型锁死其中一种清晰写法，压低幻觉与崩坏。
2. **线上分布漂移告警的标尺选择**：监控线上打分 $`Q_{\text{live}}`$ 相对训练基线 $`P_{\text{train}}`$ 时，分桶 KL 会因冷门零计数桶进 1 条样本即报 inf。
   - 离散类目改用有界对称 JS 散度（值域 $`[0, 1]`$ bit），连续数值（延迟、金额、logit 平移）改用排序可算的一维 Wasserstein-1 距离，分布滑出训练区间仍线性告警。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：PyTorch 的 `CrossEntropyLoss` 是 nats 还是 bits？换对数底数会影响收敛或最优解吗？**

PyTorch、JAX 默认采用自然对数 $`\ln`$，输出为 nats；换用 $`\log_2`$ 只是将损失整体乘以正常数 $`1/\ln 2 \approx 1.4427`$，既不改变极小值点也不改变梯度方向，只等价于学习率缩放 1.4427 倍。但算指标时底数必须严密对齐：nats 损失配 $`\mathrm{PPL} = e^{\ell}`$、$`\mathrm{BPB} = (L_T/L_B)\ell/\ln 2`$；bits 损失配 $`\mathrm{PPL} = 2^{\ell}`$、$`\mathrm{BPB} = (L_T/L_B)\ell`$。

**Q2：既然 $`D_{\mathrm{KL}}(P \| Q) \ge 0`$ 且仅在 $`P = Q`$ 取零，为什么不能当距离做聚类或三角剪枝？**

严格距离需满足非负、同一、对称与三角不等式四公理。KL 既不对称（第 4.4 节同一分布两向 KL 分别为 0.6859 与 6.8390 nats），也违背三角不等式：取 $`P=(0.9, 0.1), M=(0.5, 0.5), Q=(0.1, 0.9)`$，复算得 $`D_{\mathrm{KL}}(P\|Q) = 1.7578 > D_{\mathrm{KL}}(P\|M) + D_{\mathrm{KL}}(M\|Q) = 0.3681 + 0.5108 = 0.8789`$ nats。需要度量空间性质时应改用 $`\sqrt{D_{\mathrm{JS}}}`$、TV 或 $`W_1`$。

**Q3：交叉熵和 MSE 的全局极小值都在 $`Q = P`$，为什么分类与语言模型几乎都不用 MSE？**

全局最优相同但优化地形天差地别。交叉熵对正确类 logit 的偏导是 $`q_y - 1`$，在严重错判 $`q_y = 0.001`$ 时梯度高达 $`-0.999`$；而 MSE 偏导带有 Softmax 雅可比因子 $`q_y(1 - q_y)`$，在 $`q_y = 0.001`$ 时梯度被乘上约 0.001 导致严重饱和。此外线性层接 Softmax 与交叉熵严格凸（见 [MATH-08](./08-convex-optimization-duality-and-curvature.md)），接 MSE 则为非凸。

**Q4：为什么大模型预训练用 Forward KL，到了 RLHF 后训练阶段却改用 Reverse KL $`D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})`$？**

预训练仅有离线真实语料采样，只能最小化 Forward KL，且目标本来就是覆盖尽可能多的知识与表达模态；RLHF 阶段由策略 $`\pi_\theta`$ 在线自采样，需要顺着奖励向高分集中、严防为刷分跑进参考模型 $`\pi_{\text{ref}} \approx 0`$ 的乱码或越狱区（Reward Hacking）。Reverse KL 按 $`\pi_\theta`$ 加权，天然强迫在参考分布低密处归零，同时允许策略舍弃低分模态专注高质量风格。

**Q5：能否对 zstd 压缩过的文件或 AES 密文反复再压缩，让体积越来越小？**

单靠鸽巢原理即可彻底否决：长度为 $`n`$ 比特的输入有 $`2^n`$ 种，而长度严格小于 $`n`$ 的全部二进制串加起来只有 $`2^n - 1`$ 种，无损单射绝不可能把所有文件都压短；能压短至少 $`k`$ 比特的文件至多占全空间的 $`2^{-k}`$。加密密文与充分压缩输出的经验分布已贴近每字节 8 比特均匀上限，反复套压缩只会因附加文件头而变大。

### 6.2 工程师信息论与损失函数自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 对数底数口径 | 损失、PPL 与 BPB 的 $`\ln`$ / $`\log_2`$ 是否统一 | 把 nats 当 bits 直接算 $`2^\ell`$ |
| 2 | 零概率与数值稳定 | 计算 KL 与交叉熵是否防 $`\log 0`$ 与最大值平移 | 训练或监控面板突发 NaN/inf |
| 3 | 编码器与分布匹配 | 高偏斜整数流是否仍用单符号 Huffman | 平均码长远高于经验香农熵 |
| 4 | KL 方向选型 | 业务要广覆盖（Forward）还是锁峰不胡说（Reverse） | 小模型蒸馏混出低密谷底乱码 |
| 5 | 支撑重叠前提 | 连续分布是否存在流形分离令 KL/JS 失效 | 判别器全胜、生成器梯度归零 |
| 6 | 漂移监控度量 | 离散分桶是否用有界 JS、连续漂移是否用 $`W_1`$ | 冷门零计数桶进 1 条触发 inf |
| 7 | 跨词表公平评测 | 对比不同词表语言模型是否统一换算 UTF-8 BPB | 粗粒度大词表模型因 PPL 高被误杀 |
| 8 | 压缩上限意识 | 调优压缩级别前是否估算过数据经验熵 | 对高熵密文盲开最高级耗尽 CPU |

---

## 延伸阅读

- **概率与蒙特卡洛底座**：[MATH-05｜工程数学底座｜概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱](./05-probability-bayes-and-heavy-tails.md) 为本篇提供期望、条件概率与采样基础。
- **信息论下界与概率草图**：[MATH-22｜日常系统与算法工程｜组合计数、哈希与概率数据结构：生日悖论、Bloom Filter 与 HyperLogLog](./22-combinatorics-hashing-and-probabilistic-ds.md) 展开布隆过滤器 $`1.44\log_2(1/\varepsilon)`$ 比特下界与流式基数估计算法。
- **纠错与纠删码的有限域代数**：[MATH-25｜日常系统与算法工程｜数论、有限域与密码学纠删码：同余、RSA/ECC、CRC32 与 Reed-Solomon](./25-number-theory-finite-fields-and-coding.md) 从本篇信源压缩走向信道纠错，展开有限域上的 CRC32 与 Reed-Solomon 编码。
- **求导与优化落地**：[MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md) 与 [MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) 承接交叉熵与散度目标的梯度计算与收敛分析。
- **生成与对齐高阶应用**：[MATH-13｜现代AI架构与生成｜生成式模型的数学：从变分下界 ELBO、得分匹配到扩散与流匹配](./13-generative-models-vae-diffusion-and-flow.md) 与 [MATH-20｜决策与强化学习对齐｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md)。
- **在线探索中的 KL 下界**：[MATH-16｜决策与强化学习对齐｜多臂老虎机与在线学习：探索-利用权衡、UCB、Thompson 采样与后悔界](./16-bandits-online-learning-and-regret.md)（Lai-Robbins KL 后悔下界）。

---

## 参考文献

[1] Claude E. Shannon. A Mathematical Theory of Communication (1948) [https://doi.org/10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)

[2] David A. Huffman. A Method for the Construction of Minimum-Redundancy Codes (1952) [https://doi.org/10.1109/JRPROC.1952.273898](https://doi.org/10.1109/JRPROC.1952.273898)

[3] Brockway McMillan. Two Inequalities Implied by Unique Decipherability (1956) [https://doi.org/10.1109/TIT.1956.1056818](https://doi.org/10.1109/TIT.1956.1056818)

[4] Ian H. Witten, Radford M. Neal, and John G. Cleary. Arithmetic Coding for Data Compression (1987) [https://doi.org/10.1145/214762.214771](https://doi.org/10.1145/214762.214771)

[5] Jarek Duda. Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding (2013) [https://arxiv.org/abs/1311.2540](https://arxiv.org/abs/1311.2540)

[6] Yann Collet and Murray Kucherawy. Zstandard Compression and the 'application/zstd' Media Type (RFC 8878) (2021) [https://datatracker.ietf.org/doc/html/rfc8878](https://datatracker.ietf.org/doc/html/rfc8878)

[7] S. Kullback and R. A. Leibler. On Information and Sufficiency (1951) [https://doi.org/10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694)

[8] Thomas M. Cover and Joy A. Thomas. Elements of Information Theory (2006) [https://doi.org/10.1002/047174882X](https://doi.org/10.1002/047174882X)

[9] David J. C. MacKay. Information Theory, Inference, and Learning Algorithms (2003) [https://www.inference.org.uk/mackay/itila/](https://www.inference.org.uk/mackay/itila/)

[10] Jianhua Lin. Divergence Measures Based on the Shannon Entropy (1991) [https://doi.org/10.1109/18.61115](https://doi.org/10.1109/18.61115)

[11] Martin Arjovsky, Soumith Chintala, and Léon Bottou. Wasserstein Generative Adversarial Networks (2017) [https://proceedings.mlr.press/v70/arjovsky17a.html](https://proceedings.mlr.press/v70/arjovsky17a.html)

[12] Martin Arjovsky and Léon Bottou. Towards Principled Methods for Training Generative Adversarial Networks (2017) [https://arxiv.org/abs/1701.04862](https://arxiv.org/abs/1701.04862)

[13] Cédric Villani. Optimal Transport: Old and New (2009) [https://doi.org/10.1007/978-3-540-71050-9](https://doi.org/10.1007/978-3-540-71050-9)

[14] F. Jelinek, R. L. Mercer, L. R. Bahl, and J. K. Baker. Perplexity—A Measure of the Difficulty of Speech Recognition Tasks (1977) [https://doi.org/10.1121/1.2016299](https://doi.org/10.1121/1.2016299)

[15] Leo Gao, Stella Biderman, Sid Black, et al. The Pile: An 800GB Dataset of Diverse Text for Language Modeling (2020) [https://arxiv.org/abs/2101.00027](https://arxiv.org/abs/2101.00027)

[16] Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural Machine Translation of Rare Words with Subword Units (2016) [https://arxiv.org/abs/1508.07909](https://arxiv.org/abs/1508.07909)

---

上一篇：[MATH-26｜日常系统与算法工程｜反馈控制、时间序列与资源调度：EWMA、PID 阻尼、频域直觉与装箱优化](./26-feedback-control-timeseries-and-scheduling.md) · [目录](./README.md) · 下一篇：[MATH-07｜优化与随机逼近｜微积分与自动微分：雅可比矩阵、计算图与反向传播](./07-calculus-autodiff-and-backprop.md)
