# MATH-13｜现代AI架构与生成｜生成式模型的数学：从变分下界 ELBO、得分匹配到扩散与流匹配

> **一句话**：高维连续生成建模的核心障碍是配分函数 $`Z`$ 不可算；VAE 借变分下界 ELBO 绕开边缘积分，扩散模型借得分函数 $`\nabla_{\mathbf{x}}\log p(\mathbf{x})`$ 消去 $`\log Z`$ 并以多尺度加噪架通低密度断层，流匹配与 Rectified Flow 进一步摆脱弯曲噪声调度，通过线性插值与 Reflow 递归拉直轨道，实现极少步高质量采样。
>
> 🎯 **这篇解决什么问题**：
> - 为什么能量模型与潜变量模型进入高维连续空间后，最大似然立刻撞上配分函数 $`Z`$ 或后验积分的指数壁垒；
> - 为什么 VAE 训练必然拆成「重构项」与「KL 项」，且缺少重参数化 $`\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\boldsymbol{\epsilon}`$ 会导致梯度方差激增；
> - 为什么扩散模型的「预测高斯噪声」与去噪得分匹配、Anderson 逆向时间 SDE 和 Fokker-Planck 概率流 ODE 严格等价；
> - 为什么早期 DDPM 需要上千步迭代，而 Stable Diffusion 3 等流匹配架构只需极少步欧拉积分即可成图，以及单次 1-Rectified Flow 为何仍会因路径交叉而弯曲。
>
> 阅读路径与实证说明：第 1 章以三个数值障碍引出主线；第 2 章建立推前映射、得分场与连续性方程几何视角；第 3 章推导 ELBO、DSM、逆向 SDE/ODE 与流匹配/Reflow 四条核心定理；第 4 章以纯 Python 标准库复算四组实验；第 5–6 章剖析公开案例、选型示意与直觉 Q&A。文中数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（ELBO 恒等式与重参数化）**：对潜变量模型，对数似然恒等于 $`\mathrm{ELBO} + D_{\mathrm{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \| p_\theta(\mathbf{z}\mid\mathbf{x}))`$ [[1]](https://arxiv.org/abs/1312.6114)，最大化 ELBO 同步抬升似然并压缩后验差距。
  - 重参数化将随机性剥离至标准高斯 $`\boldsymbol{\epsilon}`$，实证将梯度方差压低 7.14 倍 [[1]](https://arxiv.org/abs/1312.6114) [[2]](https://arxiv.org/abs/1401.4082)。
- **结论 2（得分消去 $`Z`$ 与多尺度架桥）**：得分函数 $`\mathbf{s}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p(\mathbf{x})`$ 天然消去常数 $`\log Z`$ [[3]](https://jmlr.org/papers/v6/hyvarinen05a.html)，去噪得分匹配证明预测高斯噪声等价于回归扰动分布精确得分 [[4]](https://doi.org/10.1162/NECO_a_00142)。
  - 在双峰混合分布中，原始谷底密度仅 $`1.215 \times 10^{-8}`$（势垒 17.307），单尺度 Langevin 100% 锁死单峰；大噪声越过临界 $`\sigma_c \approx 2.958`$ 融合双峰后，退火采样以 0.470 / 0.530 比例复原双峰 [[7]](https://arxiv.org/abs/1907.05600)。
- **结论 3（离散扩散与连续 SDE/ODE 统一）**：DDPM 前向链在连续极限下收敛为 VP-SDE，逆向过程由 Anderson 公式确定，且经 Fokker-Planck 方程存在一条同边际密度的确定性概率流 ODE [[5]](https://doi.org/10.1016/0304-4149%2882%2990051-5) [[8]](https://arxiv.org/abs/2006.11239) [[10]](https://arxiv.org/abs/2011.13456)。
  - 切换到概率流 ODE 与高阶求解器（DDIM / EDM），免重训即可把采样步数压至数十次前向 [[9]](https://arxiv.org/abs/2010.02502) [[11]](https://arxiv.org/abs/2206.00364)。
- **结论 4（流匹配与 Reflow 拉直轨道）**：条件流匹配证明回归单样本条件速度场与回归不可算边际速度场梯度完全等价 [[12]](https://arxiv.org/abs/2210.02747)；Rectified Flow 沿线性插值 $`\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1`$ 回归恒定速度 $`\mathbf{x}_1 - \mathbf{x}_0`$ [[13]](https://arxiv.org/abs/2209.03003)。
  - 实证中 1-RF 曲率 $`S = 1.5616`$ 虽比 VP-ODE（4.8816）降 3.13 倍，但 49.28% 的独立耦合交叉仍在起点拉弯轨道；一次 Reflow 消除交叉后曲率归零（$`< 10^{-25}`$），单步欧拉 $`W_1 = 0.00652`$ 已低于 VP-ODE 50 步的 0.01148。
- **结论 5（工业级组合范式）**：现代高分辨率文生图与视频模型普遍以 VAE 压缩潜空间，再在潜空间用 Rectified Flow 配合 Logit-Normal 时间采样偏置与 MMDiT 回归速度场 [[14]](https://arxiv.org/abs/2403.03206)。

本篇位于全书「架构、生成与数值」维度中段：承接 [MATH-06](./06-information-theory-entropy-and-kl.md) 的 KL 不对称性与 [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md) 的高维测度集中，并为 [MATH-14](./14-floating-point-precision-and-numerical-stability.md) 的低精度数值稳定与 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 的 DPO 配分函数消去铺路。

![从配分函数困境到流匹配，四代生成模型逐步拉直轨道](assets/13-generative-models-vae-diffusion-and-flow/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 显式生成、单尺度采样与弯曲扩散为何受阻 | 配分函数 $`Z`$、谷底势垒、欧拉截断误差 | 高维 MLE 失效、多峰锁死、千步延迟 |
| 第 2 章 | 如何用几何与流体语言统一四代生成模型 | 推前映射、得分场、连续性方程 | 五类家族定位与双峰融合临界值 |
| 第 3 章 | 核心等价与拉直定理如何严格推导 | ELBO、DSM/Tweedie、Anderson 公式、CFM/Reflow | 重参数化、噪声预测、概率流 ODE |
| 第 4 章 | 四组机制的精确数值边界如何复算 | 线性高斯、双峰 GMM、VP-ODE vs 1/2-RF | 7.14 倍降方差与单步 2-RF 超越 50 步 VP |
| 第 5 章 | 从 VAE 到 SD3 落地了哪些数学突破 | 潜空间编码、EDM 预条件、Logit-Normal + MMDiT | CIFAR-10 / ImageNet 基准与选型树 |
| 第 6 章 | 五大高频直觉误区如何澄清、上线查什么 | 均值模糊、随机纠偏、交叉平均化 | 生成模型八项工程自检表 |

---

## 第 1 章 · 动机与直觉：为什么高维生成会被配分函数与采样步数卡住

判别模型只需预测条件标签或标量；一旦转向高维连续生成——从样本集 $`\{\mathbf{x}^{(i)}\} \subset \mathbb{R}^d`$ 学出底层分布 $`p_{\text{data}}`$ 并高效采样——工程师会连续撞上三堵数学高墙。

### 1.1 动机算例一：配分函数 $`Z`$ 的维度诅咒

按最大似然构造能量模型（EBM），先用神经网络定义标量能量 $`E_\theta(\mathbf{x})`$，再通过配分函数归一化：

$$
p_\theta(\mathbf{x}) = \frac{\exp(-E_\theta(\mathbf{x}))}{Z(\theta)}, \qquad Z(\theta) = \int_{\mathbb{R}^d} \exp(-E_\theta(\mathbf{x}))\,d\mathbf{x}
$$

对其求对数似然梯度可得：

$$
\nabla_\theta \log p_\theta(\mathbf{x}) = -\nabla_\theta E_\theta(\mathbf{x}) + \mathbb{E}_{\mathbf{x}' \sim p_\theta}[\nabla_\theta E_\theta(\mathbf{x}')]
$$

右端第二项要求从当前模型分布 $`p_\theta`$ 中采样求期望。对于一张 $`64 \times 64 \times 3`$ 图像（$`d = 12{,}288`$），哪怕每维只取 10 个积分节点，网格数也高达 $`10^{12288}`$；而在每步梯度更新里嵌套 MCMC 既昂贵又容易因链未混合而引入严重偏差。若改用潜变量模型 $`p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})\,d\mathbf{z}`$，不可算积分立刻化身为真实后验 $`p_\theta(\mathbf{z}\mid\mathbf{x})`$ 难以求解的新障碍。

### 1.2 动机算例二：低密度谷底截断单尺度采样

即使绕开配分函数 $`Z`$ 并拿到精确得分 $`\nabla_{\mathbf{x}}\log p(\mathbf{x})`$，多峰之间的低密度鸿沟仍会截断采样。考察一维双峰高斯混合：

$$
p_0(x) = 0.5\,\mathcal{N}(x;\,-3,\,0.5^2) + 0.5\,\mathcal{N}(x;\,3,\,0.5^2)
$$

峰顶 $`p_0(3) = 0.398942`$，而两峰中央谷底 $`x=0`$ 处远离两中心 6 倍标准差，密度骤落至 $`1.215 \times 10^{-8}`$，峰谷对数势垒高达 17.307。运行单尺度 Langevin 动力学 $`x_{k+1} = x_k + \frac{\eta}{2}\nabla_x\log p_0(x_k) + \sqrt{\eta}\epsilon_k`$，从右峰附近 $`x = +2.5`$ 起步的粒子一旦飘向 $`x = 0.5`$ 就会遭遇 +9.9999 的猛烈右推力，第 4.3 节 1000 条独立链全部锁死在右峰（左峰占比 0.000）。

真实图像集中在高维空间的低维流形上（见 [MATH-12](./12-high-dimensional-geometry-and-scaling-laws.md)），流形外空白区域甚至没有训练样本，单尺度得分与采样必然崩溃 [[7]](https://arxiv.org/abs/1907.05600)。

### 1.3 动机算例三：弯曲扩散轨道为何逼出上千步迭代

扩散模型用前向加噪平滑分布、再学逆向去噪，彻底化解了 $`Z`$ 与谷底断层 [[6]](https://arxiv.org/abs/1503.03585) [[8]](https://arxiv.org/abs/2006.11239)，却带来新代价：早期 DDPM 默认需串行执行 $`T = 1000`$ 步去噪网络前向。由一阶显式欧拉法的泰勒展开：

$$
\mathbf{x}(t + \Delta t) = \mathbf{x}(t) + \Delta t\,\mathbf{v}(\mathbf{x}(t), t) + \frac{1}{2}(\Delta t)^2 \frac{d^2\mathbf{x}}{dt^2}(\xi)
$$

单步截断误差直接受轨迹二阶导数（弯曲程度）控制。匀速直线轨道（$`d^2\mathbf{x}/dt^2 \equiv \mathbf{0}`$）即使单步 $`\Delta t = 1`$ 也是零误差；而扩散 SDE 的指数噪声调度造出强弯曲轨道，迫使采样器把步长切得极细。这三条障碍构成 fig-01 的演进主线：ELBO 绕开似然积分，得分匹配消去 $`Z`$ 并多尺度架桥，流匹配与 Rectified Flow 拉直传输轨道。

---

## 第 2 章 · 形式化定义与概率流/向量场几何视角

### 2.1 分布推前视角与五类生成模型对照

一切连续生成模型都在求解分布传输问题：给定易采样的先验 $`\pi_0`$（常取 $`\mathcal{N}(\mathbf{0}, \mathbf{I}_d)`$）和目标分布 $`\pi_1 = p_{\text{data}}`$，构造映射 $`T`$（或随机核）使推前分布 $`T_\# \pi_0 \approx \pi_1`$。五类主流模型在目标函数、配分函数处理与采样步数上的取舍见 fig-04：

- **自回归（AR）**：按链式法则拆解 $`p(\mathbf{x}) = \prod_{i=1}^L p(x_i\mid x_{<i})`$，每步仅对离散词表做 Softmax 归一，似然精确但采样串行 $`O(L)`$；
- **VAE** [[1]](https://arxiv.org/abs/1312.6114)：单步解码器推前潜变量，配摊销编码器最大化 ELBO，训练稳但高斯重构易偏平滑；
- **GAN** [[15]](https://arxiv.org/abs/1406.2661)：以生成器与判别器的极小极大博弈彻底回避显式密度，单步锐利但易震荡与模式崩塌；
- **扩散模型（DDPM / Score SDE）** [[8]](https://arxiv.org/abs/2006.11239) [[10]](https://arxiv.org/abs/2011.13456)：将困难推前拆为多步微小去噪，借得分场消去 $`Z`$，纯 L2 回归稳定但轨道弯曲；
- **流匹配 / Rectified Flow** [[12]](https://arxiv.org/abs/2210.02747) [[13]](https://arxiv.org/abs/2209.03003)：直接回归确定性 ODE 速度场，摆脱 SDE 调度束缚并通过 Reflow 拉直轨道。

![五类生成模型在目标函数、配分函数与采样步数上各取所长](assets/13-generative-models-vae-diffusion-and-flow/fig-04.svg)

### 2.2 潜变量联合分布与 ELBO 几何

设联合分布 $`p_\theta(\mathbf{x}, \mathbf{z}) = p(\mathbf{z})p_\theta(\mathbf{x}\mid\mathbf{z})`$，先验 $`p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_k)`$，摊销变分编码器输出对角高斯 $`q_\phi(\mathbf{z}\mid\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}), \mathrm{diag}(\boldsymbol{\sigma}_\phi^2(\mathbf{x})))`$ [[1]](https://arxiv.org/abs/1312.6114)。两个一维高斯之间的 KL 散度有精确闭式解：

$$
D_{\mathrm{KL}}(\mathcal{N}(\mu_1, \sigma_1^2) \| \mathcal{N}(\mu_2, \sigma_2^2)) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
$$

当 $`p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_k)`$ 时退化为 $`\frac{1}{2}\sum_{j=1}^k (\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2)`$。ELBO 由此拆为两股对抗的几何力量：重构项 $`\mathbb{E}_{q_\phi}[\log p_\theta(\mathbf{x}\mid\mathbf{z})]`$ 把不同样本的潜编码球拉远以便解码区分，而 KL 项把所有球拉回原点并借 $`-\log\sigma_j^2`$ 维持有限球体体积，防止潜空间出现解码器未见过的空洞。

### 2.3 得分向量场与多尺度高斯卷积

对正密度 $`p(\mathbf{x}) = \tilde{p}(\mathbf{x})/Z`$，定义（Stein）得分函数为对数密度关于数据坐标 $`\mathbf{x}`$ 的梯度：

$$
\mathbf{s}(\mathbf{x}) \triangleq \nabla_{\mathbf{x}}\log p(\mathbf{x}) = \nabla_{\mathbf{x}}\log \tilde{p}(\mathbf{x}) - \nabla_{\mathbf{x}}\log Z = \nabla_{\mathbf{x}}\log \tilde{p}(\mathbf{x})
$$

常数 $`\log Z`$ 求导归零 [[3]](https://jmlr.org/papers/v6/hyvarinen05a.html)。在空间驻点 $`s(x^*) = 0`$ 处，斜率 $`s'(x^*) < 0`$ 对应稳定吸引峰，$`s'(x^*) > 0`$ 对应排斥鞍点。

为消除多峰谷底断层，用方差 $`\sigma^2\mathbf{I}`$ 的高斯核对原始分布做卷积得 $`p_\sigma(\tilde{\mathbf{x}}) = \int p_0(\mathbf{x})\mathcal{N}(\tilde{\mathbf{x}};\mathbf{x},\sigma^2\mathbf{I})\,d\mathbf{x}`$ [[7]](https://arxiv.org/abs/1907.05600)。在双峰基准 $`0.5\mathcal{N}(-3, 0.5^2) + 0.5\mathcal{N}(3, 0.5^2)`$ 上，每支方差变为 $`v(\sigma) = 0.25 + \sigma^2`$，解析得分是两峰线性拉力的后验加权平均：

$$
s_\sigma(x) = \sum_{k=1}^2 r_k(x;\sigma)\left(-\frac{x - \mu_k}{v(\sigma)}\right), \qquad r_k(x;\sigma) = \frac{w_k \mathcal{N}(x;\mu_k, v(\sigma))}{\sum_j w_j \mathcal{N}(x;\mu_j, v(\sigma))}
$$

对 $`p_\sigma(x)`$ 在 $`x=0`$ 求二阶导数 $`p_\sigma''(0) \propto (\mu^2 / v(\sigma) - 1)`$，立刻得出双峰合并的精确临界噪声：

$$
\sigma_c = \sqrt{\mu^2 - \sigma_0^2} = \sqrt{9 - 0.25} = \sqrt{8.75} \approx 2.9580
$$

![多尺度高斯加噪填平低密度谷底，双峰平滑成单峰](assets/13-generative-models-vae-diffusion-and-flow/fig-02.svg)

图 fig-02 展示了密度随 $`\sigma`$ 的平滑轨迹：原点密度从 $`1.215 \times 10^{-8}`$（$`\sigma=0`$）升至 0.04171（$`\sigma=1.5`$），越过临界值到 $`\sigma=3.0`$ 后原点密度 0.08064 反超 $`x=\pm 3`$ 处的 0.07496，两峰完全融合成单峰。

![小噪声得分陡峭锁峰，大噪声打通跨峰梯度引导](assets/13-generative-models-vae-diffusion-and-flow/fig-03.svg)

对应的得分场见 fig-03：$`\sigma=0.5`$ 时在 $`x=0.5`$ 处猛推 +4.9703、将粒子死锁在 $`\pm 3`$ 吸引零点；$`\sigma=3.0`$ 时全域斜率为负、只剩 $`x=0`$ 一处稳定零点。先在大噪声自由跨峰混合，再逐级降噪锁峰，便是退火 Langevin 与扩散逆过程的几何核心。

### 2.4 连续性方程与概率流流体视角

把按含时速度场 $`d\mathbf{x}_t/dt = \mathbf{v}_t(\mathbf{x}_t)`$ 运动的粒子群视为总质量为 1 的流体，其边际密度 $`p_t`$ 必然服从质量守恒的连续性方程（Continuity Equation）：

$$
\frac{\partial p_t(\mathbf{x})}{\partial t} + \nabla_{\mathbf{x}} \cdot (p_t(\mathbf{x})\mathbf{v}_t(\mathbf{x})) = 0
$$

沿轨迹对 $`\log p_t(\mathbf{x}_t)`$ 求全导数并代入上式，即得连续归一化流（CNF）的瞬时变量替换公式：

$$
\frac{d}{dt}\log p_t(\mathbf{x}_t) = -\nabla_{\mathbf{x}} \cdot \mathbf{v}_t(\mathbf{x}_t)
$$

沿速度场反向积分并累计散度（雅可比迹），即可在避开配分函数 $`Z`$ 的同时求得精确对数似然 [[10]](https://arxiv.org/abs/2011.13456) [[12]](https://arxiv.org/abs/2210.02747)。

---

## 第 3 章 · 核心定理推导：ELBO、去噪得分匹配、逆向 SDE/ODE 与流匹配拉直定理

### 3.1 定理 1：变分下界 ELBO 与重参数化梯度流

**定理 1（ELBO 精确恒等式）**
对任意观测 $`\mathbf{x}`$、联合分布 $`p_\theta(\mathbf{x},\mathbf{z})`$ 与支撑覆盖真实后验的变分分布 $`q_\phi(\mathbf{z}\mid\mathbf{x})`$，有：

$$
\log p_\theta(\mathbf{x}) = \mathrm{ELBO}(\theta, \phi;\,\mathbf{x}) + D_{\mathrm{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \| p_\theta(\mathbf{z}\mid\mathbf{x})) \ge \mathrm{ELBO}(\theta, \phi;\,\mathbf{x})
$$

其中 $`\mathrm{ELBO}(\theta, \phi;\,\mathbf{x}) = \mathbb{E}_{q_\phi}[\log p_\theta(\mathbf{x}\mid\mathbf{z})] - D_{\mathrm{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \| p(\mathbf{z}))`$，等号当且仅当 $`q_\phi = p_\theta(\cdot\mid\mathbf{x})`$ 几乎处处成立。

**证明**

*路径一（Jensen 不等式）*：对严格凹函数 $`\log`$ 应用 Jensen 不等式，

$$
\log p_\theta(\mathbf{x}) = \log \int q_\phi(\mathbf{z}\mid\mathbf{x})\frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\,d\mathbf{z} \ge \mathbb{E}_{q_\phi}\!\left[\log\frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\right] = \mathrm{ELBO}(\theta, \phi;\,\mathbf{x})
$$

*路径二（KL 精确拆分）*：利用 $`p_\theta(\mathbf{x}) = p_\theta(\mathbf{x},\mathbf{z}) / p_\theta(\mathbf{z}\mid\mathbf{x})`$ 对常数 $`\log p_\theta(\mathbf{x})`$ 取 $`q_\phi`$ 期望并插入 $`q_\phi / q_\phi`$：

$$
\log p_\theta(\mathbf{x}) = \mathbb{E}_{q_\phi}\!\left[\log\frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\right] + \mathbb{E}_{q_\phi}\!\left[\log\frac{q_\phi(\mathbf{z}\mid\mathbf{x})}{p_\theta(\mathbf{z}\mid\mathbf{x})}\right] = \mathrm{ELBO}(\theta, \phi;\,\mathbf{x}) + D_{\mathrm{KL}}(q_\phi \| p_\theta(\cdot\mid\mathbf{x}))
$$

由 Gibbs 不等式知 $`D_{\mathrm{KL}} \ge 0`$（见 [MATH-06](./06-information-theory-entropy-and-kl.md)）；再将 $`p_\theta(\mathbf{x},\mathbf{z}) = p_\theta(\mathbf{x}\mid\mathbf{z})p(\mathbf{z})`$ 代入第一项即得重构减先验 KL 分解。证毕。

路径二表明 Jensen 丢掉的松弛项正是变分后验与不可算真实后验的 Reverse KL。要对编码器参数 $`\phi`$ 求梯度，随机采样节点阻断了直接反传；传统得分函数估计器（REINFORCE）$`\mathbb{E}_{q_\phi}[f(\mathbf{z})\nabla_\phi\log q_\phi]`$ 忽略解码器梯度方向，方差随 $`1/\sigma_\phi^2`$ 恶化。

Kingma 与 Welling [[1]](https://arxiv.org/abs/1312.6114) 及 Rezende 等人 [[2]](https://arxiv.org/abs/1401.4082) 提出重参数化 $`\mathbf{z} = g_\phi(\boldsymbol{\epsilon}, \mathbf{x}) = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}`$（$`\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})`$），把随机性移出参数依赖：

$$
\nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})] = \mathbb{E}_{\boldsymbol{\epsilon}}\bigl[\nabla_{\mathbf{z}} f(g_\phi(\boldsymbol{\epsilon}, \mathbf{x}))\,\nabla_\phi g_\phi(\boldsymbol{\epsilon}, \mathbf{x})\bigr]
$$

借此充分利用一阶导数信息，在单样本下即实现低方差无偏反传。

### 3.2 定理 2：去噪得分匹配（DSM）等价性与 Tweedie 噪声预测

Hyvärinen (2005) [[3]](https://jmlr.org/papers/v6/hyvarinen05a.html) 通过分部积分把显式得分匹配（ESM）改写为无须真实得分的隐式目标，但高维雅可比迹计算过于昂贵。Pascal Vincent (2011) [[4]](https://doi.org/10.1162/NECO_a_00142) 证明给数据施加高斯扰动可彻底绕开雅可比迹。

**定理 2（去噪得分匹配等价定理与 Tweedie 公式）**
设扰动联合分布 $`q_\sigma(\mathbf{x}, \tilde{\mathbf{x}}) = p_0(\mathbf{x})q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x})`$，边际密度 $`p_\sigma(\tilde{\mathbf{x}})`$。定义 DSM 损失：

$$
\mathcal{L}_{\mathrm{DSM}}(\theta) = \frac{1}{2}\,\mathbb{E}_{\mathbf{x}\sim p_0,\,\tilde{\mathbf{x}}\sim q_\sigma(\cdot\mid\mathbf{x})}\bigl[\|\mathbf{s}_\theta(\tilde{\mathbf{x}}) - \nabla_{\tilde{\mathbf{x}}}\log q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x})\|_2^2\bigr]
$$

则 $`\mathcal{L}_{\mathrm{DSM}}(\theta) = \frac{1}{2}\mathbb{E}_{p_\sigma}[\|\mathbf{s}_\theta(\tilde{\mathbf{x}}) - \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})\|_2^2] + C`$（$`C`$ 与 $`\theta`$ 无关）；当 $`q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x}) = \mathcal{N}(\mathbf{x}, \sigma^2\mathbf{I})`$（即 $`\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}`$）时，最优得分满足 Tweedie 公式：

$$
\mathbf{s}_\sigma^*(\tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \frac{\mathbb{E}[\mathbf{x}\mid\tilde{\mathbf{x}}] - \tilde{\mathbf{x}}}{\sigma^2} = -\frac{\mathbb{E}[\boldsymbol{\epsilon}\mid\tilde{\mathbf{x}}]}{\sigma}
$$

**证明**

展开 $`\mathcal{L}_{\mathrm{DSM}}`$ 的平方项，与 $`\theta`$ 相关的交叉项利用 $`q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x})\nabla_{\tilde{\mathbf{x}}}\log q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x}) = \nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x})`$ 交换积分与微分次序：

$$
\iint p_0(\mathbf{x})\,\mathbf{s}_\theta(\tilde{\mathbf{x}})^\top \nabla_{\tilde{\mathbf{x}}} q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x})\,d\mathbf{x}\,d\tilde{\mathbf{x}} = \int \mathbf{s}_\theta(\tilde{\mathbf{x}})^\top \nabla_{\tilde{\mathbf{x}}} p_\sigma(\tilde{\mathbf{x}})\,d\tilde{\mathbf{x}} = \mathbb{E}_{p_\sigma}\bigl[\mathbf{s}_\theta(\tilde{\mathbf{x}})^\top \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})\bigr]
$$

可见 DSM 与扰动密度上的 ESM 仅差一个与 $`\theta`$ 无关的常数 $`C`$。对高斯核有 $`\nabla_{\tilde{\mathbf{x}}}\log q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x}) = -(\tilde{\mathbf{x}}-\mathbf{x})/\sigma^2 = -\boldsymbol{\epsilon}/\sigma`$，由均方误差回归的最优解等于条件期望立得 Tweedie 等式。证毕。

至此，「用神经网络 $`\boldsymbol{\epsilon}_\theta(\tilde{\mathbf{x}}, \sigma)`$ 预测加入的高斯噪声」与「在消去 $`Z`$ 的前提下回归精确得分场 $`-\sigma\,\mathbf{s}_\sigma(\tilde{\mathbf{x}})`$」在数学上完全合龙。

### 3.3 定理 3：DDPM 离散链到逆向时间 SDE 与概率流 ODE 的统一

Sohl-Dickstein 等人 [[6]](https://arxiv.org/abs/1503.03585) 与 Ho 等人 DDPM [[8]](https://arxiv.org/abs/2006.11239) 定义 $`T`$ 步前向高斯链 $`q(\mathbf{x}_t\mid\mathbf{x}_{t-1}) = \mathcal{N}(\sqrt{1-\beta_t}\mathbf{x}_{t-1}, \beta_t\mathbf{I})`$。令 $`\alpha_t = 1-\beta_t`$、$`\bar{\alpha}_t = \prod_{s=1}^t \alpha_s`$，一步边际为 $`\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}`$，且给定 $`\mathbf{x}_0`$ 时的逆向高斯后验拥有精确均值与方差：

$$
\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) = \frac{1}{\sqrt{\alpha_t}}\!\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}\right), \qquad \tilde{\beta}_t = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t
$$

把整条链的 ELBO 拆成逐时刻高斯 KL 并参数化为噪声预测器，省略复杂步数权重即得 DDPM 简化损失 $`L_{\text{simple}}(\theta) = \mathbb{E}_{t,\mathbf{x}_0,\boldsymbol{\epsilon}}[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|_2^2]`$ [[8]](https://arxiv.org/abs/2006.11239)。

Song 等人 [[10]](https://arxiv.org/abs/2011.13456) 证明当 $`T \to \infty`$、$`\beta_t = \beta(t)\Delta t`$ 时，DDPM 收敛到 VP-SDE $`d\mathbf{x} = -\frac{1}{2}\beta(t)\mathbf{x}\,dt + \sqrt{\beta(t)}\,d\mathbf{w}`$（边际系数 $`\alpha(t) = e^{-\frac{1}{2}\int_0^t \beta(s)ds},\;\sigma(t) = \sqrt{1-\alpha(t)^2}`$），而 NCSN [[7]](https://arxiv.org/abs/1907.05600) 收敛到 VE-SDE，统一纳入一般前向伊藤 SDE：$`d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}`$。

**定理 3（Anderson 逆向时间 SDE 与概率流 ODE 边际等价定理）**
设前向 SDE $`d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}`$ 在 $`t \in [0, 1]`$ 诱导光滑边际密度族 $`p_t(\mathbf{x})`$，则：
1. 其逆向时间随机过程（$`dt < 0`$）服从 Anderson (1982) [[5]](https://doi.org/10.1016/0304-4149%2882%2990051-5) 公式：
$$
d\mathbf{x} = \bigl[\mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}}\log p_t(\mathbf{x})\bigr]\,dt + g(t)\,d\bar{\mathbf{w}}
$$
2. 确定性概率流 ODE（Probability Flow ODE）[[10]](https://arxiv.org/abs/2011.13456)：
$$
\frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla_{\mathbf{x}}\log p_t(\mathbf{x})
$$
从相同终态 $`p_1`$ 反向积分至 $`t=0`$ 时，在每一时刻 $`t`$ 与前向、逆向 SDE 共享完全相同的边际密度 $`p_t(\mathbf{x})`$。

**证明**

前向 SDE 的边际密度服从 Fokker-Planck 方程：

$$
\frac{\partial p_t}{\partial t} = -\nabla_{\mathbf{x}} \cdot (\mathbf{f}\,p_t) + \frac{1}{2}g(t)^2 \Delta_{\mathbf{x}} p_t
$$

将恒等式 $`\nabla_{\mathbf{x}} p_t = p_t \nabla_{\mathbf{x}}\log p_t`$ 代入扩散项 $`\frac{1}{2}g(t)^2 \nabla_{\mathbf{x}}\cdot(\nabla_{\mathbf{x}} p_t)`$ 并合并散度：

$$
\frac{\partial p_t}{\partial t} + \nabla_{\mathbf{x}} \cdot \!\left(p_t\,\Bigl[\mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla_{\mathbf{x}}\log p_t(\mathbf{x})\Bigr]\right) = 0
$$

这正是第 2.4 节关于速度场 $`\tilde{\mathbf{v}}_t = \mathbf{f} - \frac{1}{2}g(t)^2 \nabla_{\mathbf{x}}\log p_t`$ 的连续性方程，故该确定性 ODE 诱导完全相同的边际族 $`p_t`$。若保留逆向布朗运动项 $`g(t)d\bar{\mathbf{w}}`$，漂移中得分系数加倍至 $`-g(t)^2`$ 恰好抵消逆向扩散带来的 $`+\frac{1}{2}g(t)^2 \Delta p_t`$，即 Anderson 公式。证毕。

借助概率流 ODE，存量 DDPM 权重可直接接入 DDIM [[9]](https://arxiv.org/abs/2010.02502) 与 EDM Heun 二阶求解器 [[11]](https://arxiv.org/abs/2206.00364) 大幅提速；但 VP-SDE 速度场 $`-\frac{1}{2}\beta(t)[\mathbf{x} + \nabla\log p_t(\mathbf{x})]`$ 仍受指数噪声调度束缚，轨道在两端弯曲明显。

### 3.4 定理 4：条件流匹配无偏性与 Rectified Flow 轨道拉直定理

既然采样只需要满足连续性方程的速度场，Flow Matching [[12]](https://arxiv.org/abs/2210.02747)、Rectified Flow [[13]](https://arxiv.org/abs/2209.03003) 与 Stochastic Interpolants [[16]](https://arxiv.org/abs/2209.15571) 直接绕过 SDE，在先验 $`\pi_0`$（$`t=0`$）与数据 $`\pi_1`$（$`t=1`$）之间设计简洁的概率路径并回归速度场。

**定理 4（条件流匹配无偏性与 Rectified Flow 拉直性质）**
1. **条件流匹配（CFM）等价** [[12]](https://arxiv.org/abs/2210.02747)：设条件变量 $`\mathbf{z}\sim q(\mathbf{z})`$ 诱导条件路径 $`p_t(\mathbf{x}\mid\mathbf{z})`$ 与条件速度场 $`\mathbf{u}_t(\mathbf{x}\mid\mathbf{z})`$（满足条件连续性方程）。
   - 边际速度场 $`\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x}\mid\mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]`$ 精确生成边际密度 $`p_t(\mathbf{x}) = \int p_t(\mathbf{x}\mid\mathbf{z})q(\mathbf{z})\,d\mathbf{z}`$。
   - 条件流匹配损失 $`\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t,\mathbf{z},\mathbf{x}\sim p_t(\cdot\mid\mathbf{z})}[\|\mathbf{v}_\theta(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x}\mid\mathbf{z})\|_2^2]`$ 与边际损失 $`\mathcal{L}_{\mathrm{FM}}(\theta)`$ 对参数 $`\theta`$ 的梯度完全相等。
2. **Rectified Flow 与 Reflow** [[13]](https://arxiv.org/abs/2209.03003)：对耦合 $`(\mathbf{X}_0, \mathbf{X}_1)`$ 取线性插值 $`\mathbf{X}_t = (1-t)\mathbf{X}_0 + t\mathbf{X}_1`$，最小化 $`\int_0^1 \mathbb{E}[\|(\mathbf{X}_1 - \mathbf{X}_0) - \mathbf{v}(\mathbf{X}_t, t)\|_2^2]\,dt`$ 得最优速度 $`\mathbf{v}^*(\mathbf{x}, t) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]`$。由 $`d\mathbf{Z}_t/dt = \mathbf{v}^*(\mathbf{Z}_t, t)`$（$`\mathbf{Z}_0 = \mathbf{X}_0`$）生成的轨迹满足：
   - （a）任意时刻 $`\mathbf{Z}_t \stackrel{d}{=} \mathbf{X}_t`$；（b）对任意凸函数 $`c`$，确定性配对不增传输代价 $`\mathbb{E}[c(\mathbf{Z}_1 - \mathbf{Z}_0)] \le \mathbb{E}[c(\mathbf{X}_1 - \mathbf{X}_0)]`$；
   - （c）把 $`(\mathbf{Z}_0, \mathbf{Z}_1)`$ 作为新耦合递归回归（Reflow）可令路径直度误差
$$
S(\mathbf{Z}) \triangleq \int_0^1 \mathbb{E}\bigl[\|(\mathbf{Z}_1 - \mathbf{Z}_0) - \mathbf{v}(\mathbf{Z}_t, t)\|_2^2\bigr]\,dt
$$
趋向于 0，此时显式欧拉积分甚至在单步 $`N=1`$ 下也无离散误差。

**证明**

对条件连续性方程两边关于 $`q(\mathbf{z})`$ 积分并交换积分与散度，立即得 $`\partial_t p_t + \nabla\cdot(p_t \mathbf{u}_t) = 0`$。展开 $`\mathcal{L}_{\mathrm{CFM}}`$，其交叉项按重期望公式化为 $`\mathbb{E}_{p_t}[\mathbf{v}_\theta(\mathbf{x}, t)^\top \mathbb{E}[\mathbf{u}_t(\mathbf{x}\mid\mathbf{z})\mid\mathbf{x}_t=\mathbf{x}]] = \mathbb{E}_{p_t}[\mathbf{v}_\theta^\top \mathbf{u}_t]`$，与 $`\mathcal{L}_{\mathrm{FM}}`$ 仅差无关常数，故梯度完全一致（与定理 2 同源）。

对凸传输代价不增性，由 $`\mathbf{Z}_1 - \mathbf{Z}_0 = \int_0^1 \mathbf{v}^*(\mathbf{Z}_t, t)\,dt`$ 两次应用 Jensen 不等式并利用 $`\mathbf{Z}_t \stackrel{d}{=} \mathbf{X}_t`$：

$$
\mathbb{E}[c(\mathbf{Z}_1 - \mathbf{Z}_0)] \le \int_0^1 \mathbb{E}[c(\mathbf{v}^*(\mathbf{Z}_t, t))]\,dt = \int_0^1 \mathbb{E}[c(\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t])]\,dt \le \mathbb{E}[c(\mathbf{X}_1 - \mathbf{X}_0)]
$$

几何直觉清晰可见：ODE 解的唯一性禁止轨迹相交，凡原始随机连线交叉之处，ODE 在交点切换端点将交叉线段拆短（三角形不等式保证二次路长严格下降）。证毕。

对于第 4 章的一维高斯先验 $`\mathcal{N}(0, 1)`$ 到双峰混合 $`\sum_k w_k\mathcal{N}(\mu_k, \sigma_k^2)`$，由联合高斯条件期望可得 1-RF 的精确无奇点闭式速度场：

$$
v_1(x, t) = \sum_{k=1}^2 r_k(x, t)\!\left[\mu_k + \frac{t\sigma_k^2 - (1-t)}{(1-t)^2 + t^2\sigma_k^2}(x - t\mu_k)\right]
$$

在 $`t=0`$ 处它化简为 $`v_1(x, 0) = \mathbb{E}[X_1] - x`$，直接暴露了独立耦合交叉导致的起点向均值弯折；经 Reflow 输入非交叉配对后，一维单调 ODE 映射与一维最优传输（Brenier 映射）重合，2-RF 理论曲率一步塌缩至 0。

在高维空间（$`d \ge 2`$）中，不交叉流仍可绕行微弯，通常需一至两轮 Reflow 或时间采样偏置进一步压低曲率 [[13]](https://arxiv.org/abs/2209.03003) [[14]](https://arxiv.org/abs/2403.03206)。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下四组实验全部基于 Python 标准库复算，所有表格数值与图 fig-02、fig-03、fig-05 逐位一致。

### 4.1 实证一：线性高斯潜变量模型的 ELBO 精确恒等式

设一维模型 $`p(z) = \mathcal{N}(0, 1.0^2)`$、$`p(x\mid z) = \mathcal{N}(1.5z + 0.2,\, 0.8^2)`$，观测 $`x = 2.0`$。边缘分布解析为 $`\mathcal{N}(0.2,\, 1.7^2)`$，精确对数证据 $`\log p(2.0) = -2.010120`$；共轭后验精确为 $`p(z\mid x) = \mathcal{N}(0.934256,\, 0.470588^2)`$。测试五组变分分布 $`q(z\mid x) = \mathcal{N}(\mu_q, \sigma_q^2)`$，并用 $`[-15, 15]`$ 上 6000 等分梯形积分独立校验：

| 变分分布 $`q`$ | $`\mu_q`$ | $`\sigma_q`$ | 重构项 | 先验 KL | $`\mathrm{ELBO}(q)`$ | 后验 KL | 恒等式残差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| prior_q | 0.0000 | 1.0000 | -4.98486 | 0.00000 | -4.98486 | 2.97474 | $`4.44 \times 10^{-16}`$ |
| shifted_q | 0.5000 | 0.8000 | -2.68212 | 0.16814 | -2.85027 | 0.84015 | $`4.44 \times 10^{-16}`$ |
| narrow_q | 1.2000 | 0.2000 | -0.76611 | 1.84944 | -2.61555 | 0.60542 | $`0.00`$ |
| wide_q | 1.0000 | 1.5000 | -4.72119 | 0.71953 | -5.44072 | 3.43060 | $`4.44 \times 10^{-16}`$ |
| exact_posterior | 0.9343 | 0.4706 | -1.20920 | 0.80092 | -2.01012 | 0.00000 | $`4.44 \times 10^{-16}`$ |

五组结果全部满足 $`\mathrm{ELBO} + D_{\mathrm{KL}}(q \| p_{\text{post}}) = -2.010120`$，最大残差仅 $`4.44 \times 10^{-16}`$，与数值积分最大偏差 $`2.04 \times 10^{-14}`$。其中 narrow_q 虽重构分最高（-0.76611），却因过度收窄被先验 KL 罚掉 1.84944，总 ELBO 劣于精确后验；prior_q 则展示先验 KL 为 0 时的后验坍缩代价（差距 2.97474）。

### 4.2 实证二：重参数化技巧 vs REINFORCE 梯度方差

在同一模型上固定 $`q = \mathcal{N}(0.5, 0.8^2)`$，估计 $`\frac{\partial}{\partial \mu_q}\mathbb{E}_q[\log p(x\mid z)]`$（解析真值 2.460938）。在批大小 16、重复 2000 轮蒙特卡洛下对比两种估计器：

```python
eps = rng.gauss(0.0, 1.0)
z = mu_q + sigma_q * eps
g_reparam = a * (x_obs - b - a * z) / (sigma_x * sigma_x)
g_reinforce = normal_logpdf(x_obs, a * z + b, sigma_x) * (z - mu_q) / (sigma_q * sigma_q)
```

实测重参数化均值 2.442986、方差 0.480355；REINFORCE 均值 2.374389、方差 3.429460。同等预算下，重参数化将梯度方差压低 **7.14 倍**，且在后期 $`\sigma_q`$ 收窄与高维场景中优势还会成数量级放大。

### 4.3 实证三：双峰 GMM 解析得分、Tweedie 校验与退火 Langevin

在双峰基准 $`0.5\mathcal{N}(-3, 0.5^2) + 0.5\mathcal{N}(3, 0.5^2)`$ 的 $`x=1.5, \sigma=1.0`$ 处，条件去噪期望 $`\mathbb{E}[x_0\mid x_\sigma=1.5] = 2.696419`$，代入 Tweedie 公式得 1.196419，与解析得分误差仅 $`2.22 \times 10^{-16}`$；将密度乘以未知因子 7.3 做中心差分，得分保持不变。四档噪声下的峰谷与得分数据如下（见 fig-02、fig-03）：

| 噪声 $`\sigma`$ | $`p_\sigma(3.0)`$ | $`p_\sigma(0.0)`$ | 对数势垒 | $`s_\sigma(0.5)`$ | $`s_\sigma(2.0)`$ | $`s_\sigma(3.0)`$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.398942 | $`1.215 \times 10^{-8}`$ | 17.307 | +9.9999 | +4.0000 | 0.0000 |
| 0.50 | 0.282095 | $`6.963 \times 10^{-5}`$ | 8.307 | +4.9703 | +2.0000 | 0.0000 |
| 1.50 | 0.126251 | 0.04171 | 1.108 | +0.4445 | +0.3804 | -0.0018 |
| 3.00 | 0.074955 | 0.08064 | -0.073 | -0.0019 | -0.0311 | -0.0811 |

从偏置起点 $`x = +2.5`$ 启动 1000 条独立链对比采样：单尺度 Langevin（$`\sigma=0`$，400 步）左峰占比 0.000、右峰 1.000，全部锁死；10 级几何退火 Langevin（$`\sigma`$ 从 4.0 退火至 0.05，每级 60 步 + 末段 80 步精修）成功跨谷复原双峰：左峰占比 0.470（均值 -3.015，标准差 0.531），右峰占比 0.530（均值 +3.004，标准差 0.497）。

### 4.4 实证四：VP-ODE vs 1-Rectified Flow vs 2-Rectified Flow（Reflow）

从 $`\pi_0 = \mathcal{N}(0, 1)`$ 的 400 个等分位初值出发，对比三条路线：（1）Song 等人 [[10]](https://arxiv.org/abs/2011.13456) 线性 VP-ODE（$`\beta_{\min}=0.1, \beta_{\max}=20.0`$）；（2）独立耦合精确解析 1-RF；（3）用 500 组 1-RF 高精度 RK4 确定性配对构造的经验 2-RF（Reflow）。

```python
def rf1_velocity(x: float, t: float) -> float:
    """Exact 1-Rectified Flow velocity E[X_1 - X_0 | X_t = x] for bimodal GMM."""
    var_k = (1.0 - t) ** 2 + (t * 0.5) ** 2
    cov_k = t * 0.25 - (1.0 - t)
    log_terms = [math.log(0.5) + normal_logpdf(x, t * mu, math.sqrt(var_k)) for mu in (-3.0, 3.0)]
    m = max(log_terms)
    exps = [math.exp(lt - m) for lt in log_terms]
    resps = [e / sum(exps) for e in exps]
    return sum(r * (mu + (cov_k / var_k) * (x - t * mu)) for r, mu in zip(resps, (-3.0, 3.0)))
```

先核验连续极限与轨道曲率：400 步 RK4 与真实目标分位点的 $`W_1`$ 误差上，VP-ODE 仅 0.00010、1-RF 为 0.00000。5000 对随机独立连线实测交叉率 0.4928，而 1-RF 确定性配对间交叉次数为精确的 0。三条路线的全局直度误差 $`S`$ 分别为：VP-ODE 4.8816、1-RF 1.5616（曲率降 3.13 倍）、2-RF（Reflow）$`5.55 \times 10^{-28}`$（拉直归零）。不同显式欧拉步数 $`N`$ 下的误差对比如下（见 fig-05）：

| 步数 $`N`$ | VP-ODE $`W_1`$ | 1-RF $`W_1`$ | 2-RF $`W_1`$ | VP-ODE $`L_2`$ | 1-RF $`L_2`$ | 2-RF $`L_2`$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.19974 | 3.00000 | 0.00652 | 2.20706 | 3.04112 | 0.08106 |
| 2 | 1.16019 | 0.96597 | 0.00652 | 1.31756 | 1.03022 | 0.08106 |
| 4 | 0.21246 | 0.44477 | 0.00652 | 0.39929 | 0.46295 | 0.08106 |
| 8 | 0.07723 | 0.21835 | 0.00652 | 0.12630 | 0.22752 | 0.08106 |
| 16 | 0.03627 | 0.10911 | 0.00652 | 0.05423 | 0.11374 | 0.08106 |
| 50 | 0.01148 | 0.03499 | 0.00652 | 0.01628 | 0.03646 | 0.08106 |

![拉直轨道后单步欧拉误差已低于弯曲扩散五十步](assets/13-generative-models-vae-diffusion-and-flow/fig-05.svg)

数据揭示了两条容易被忽略的事实。第一，1-RF 在对称多峰上并不会自动实现单步收敛：因 $`t=0`$ 处独立耦合交叉平均化给出 $`v_1(x,0) = -x`$，单步欧拉将全体粒子送往原点（$`W_1 = 3.00000`$），且在 $`N=4\text{--}50`$ 间起点拐弯仍使其欧拉误差高于起步平缓的 VP-ODE。

第二，Reflow 一旦清零交叉，轨道沿程匀速直线，任意步数的离散误差皆为 0（残余 $`W_1 = 0.00652`$ 仅来自 500 对有限样本拟合底座），以 **1 步欧拉** 便击败了 VP-ODE 50 步（$`W_1 = 0.01148`$）。

### 4.5 边界条件与数值失效拆解

1. **VAE 后验坍缩**：强解码器（如自回归头）可无视潜码压低重构损失，迫使 KL 归零、潜空间失效；工程上常以 KL Warm-up、Free Bits 或轻量卷积解码器防坍缩。
2. **得分端点奇异性**：$`t \to 0`$ 时条件得分 $`-\boldsymbol{\epsilon}/\sigma`$ 方差按 $`1/\sigma^2`$ 发散，必须改回归噪声、按 EDM 预条件缩放 [[11]](https://arxiv.org/abs/2206.00364)，或改用两端无奇点的流匹配速度目标。
3. **显式欧拉刚性过冲**：VP-ODE 在 $`t=1`$ 附近漂移系数达 -10，大步长一阶欧拉易失稳；非 Reflow 场景应选二阶 Heun 或指数积分器，并在低精度推理中将 ODE 状态累加保持为 FP32（见 [MATH-14](./14-floating-point-precision-and-numerical-stability.md)）。

---

## 第 5 章 · 真实前沿 AI 案例与工程选型示意

### 5.1 【公开案例】VAE 与重参数化：从单步生成到现代潜空间底座

2014 年，Kingma 与 Welling 在 ICLR 2014 发表《Auto-Encoding Variational Bayes》[[1]](https://arxiv.org/abs/1312.6114)，Rezende 等人在 ICML 2014 独立提出随机反向传播 [[2]](https://arxiv.org/abs/1401.4082)，以摊销推断与重参数化确立了连续潜变量模型的端到端训练范式。同年 Goodfellow 等人在 NeurIPS 2014 提出 GAN [[15]](https://arxiv.org/abs/1406.2661)，短期内凭借隐式博弈获得更锐利的图像，却饱受鞍点震荡与模式崩塌困扰。十年后的今天，VAE 以「高维像素到紧凑连续潜空间的编解码底座」重新成为几乎所有高分辨率扩散与流匹配大模型的标配前置组件。

### 5.2 【公开案例】DDPM、DDIM、Score SDE 到 EDM：扩散模型的四连跳

- **DDPM（NeurIPS 2020）**：Ho 等人 [[8]](https://arxiv.org/abs/2006.11239) 将 Sohl-Dickstein 等人 [[6]](https://arxiv.org/abs/1503.03585) 的扩散链与去噪得分匹配汇流，用简化噪声回归在无条件 CIFAR-10 上取得 Inception Score 9.46、FID 3.17，并在 256×256 LSUN 上追平 ProgressiveGAN。
- **DDIM（ICLR 2021）**：Jiaming Song 等人 [[9]](https://arxiv.org/abs/2010.02502) 构造共享 DDPM 目标的非马尔可夫过程，免重训将墙钟采样提速 10 至 50 倍，并建立起与 ODE 的确定性联系。
- **Score SDE（ICLR 2021 Oral）**：Yang Song 等人 [[10]](https://arxiv.org/abs/2011.13456) 借 Anderson 逆向公式 [[5]](https://doi.org/10.1016/0304-4149%2882%2990051-5) 统一 VE/VP-SDE 与概率流 ODE，将无条件 CIFAR-10 推进至 IS 9.89、FID 2.20、精确似然 2.99 bits/dim，并首次生成 1024×1024 图像。
- **EDM（NeurIPS 2022）**：Karras 等人 [[11]](https://arxiv.org/abs/2206.00364) 解耦噪声调度、预条件与二阶 Heun 求解器，仅用 35 次网络评估（35 NFE）就在 CIFAR-10 上达类条件 FID 1.79、无条件 FID 1.97，在 ImageNet-64 上达 FID 1.36。

### 5.3 【公开案例】Flow Matching、Rectified Flow 与 Stable Diffusion 3

2023 年，Lipman 等人提出 Flow Matching [[12]](https://arxiv.org/abs/2210.02747)，Liu 等人提出 Rectified Flow 与递归 Reflow [[13]](https://arxiv.org/abs/2209.03003)，Albergo 与 Vanden-Eijnden 提出 Stochastic Interpolants [[16]](https://arxiv.org/abs/2209.15571)，共同建立无模拟速度场回归范式。

2024 年，Esser 等人在 ICML 2024 发表 Stable Diffusion 3 [[14]](https://arxiv.org/abs/2403.03206)，在工业级高分辨率文生图上验证了 Rectified Flow 对既有扩散配方的规模化优势。其第一项核心设计与本章数学呼应：引入 Logit-Normal 感知时间采样偏置，将训练算力从易拟合的两端（$`t \approx 0, 1`$）集中到决定语义分叉与轨迹交叉的中段时间窗。

第二项设计是在 VAE 潜空间中以 MMDiT 双向多模态 Transformer 为图像与文本分配独立权重，显著提升排版与指令遵循，且验证损失随规模平滑缩放并与人类偏好正相关 [[14]](https://arxiv.org/abs/2403.03206)。这一「VAE 潜空间 + Rectified Flow + 多模态 DiT」范式也成为后续 Flux 等架构的通用底座。

### 5.4 【示意】多模态生产服务的生成模型与采样器选型

以下为按机制构造的示意算例。某多模态平台同时承接代码生成、低延迟海报预览（预算 8–20 步前向）与存量扩散权重离线精修三类流量，可按 fig-06 的数学约束决策树逐层收口：

![按模态、延迟预算与似然约束选定生成模型与采样器](assets/13-generative-models-vae-diffusion-and-flow/fig-06.svg)

1. **离散代码生成**：选用自回归 Transformer，利用词表 Softmax 精确似然与 [MATH-11](./11-transformer-attention-and-rope-geometry.md) 的 KV Cache 增量推理。
2. **低延迟高分辨率预览**：采用 VAE 潜空间压缩 + Rectified Flow 线性速度场 + Logit-Normal 时间采样，上线前按延迟红线追加一轮 Reflow 或蒸馏，使 4–8 步欧拉 / 中点法即达标。
3. **存量扩散权重精修**：保留原权重，停用千步随机链，改用概率流 ODE 搭配 EDM Heun 二阶求解器压缩至 25–35 NFE，并严禁无退火单尺度 Langevin 等反模式。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：VAE 生成图像偏模糊，是因为最大化 ELBO 丢掉了一部分似然吗？**

主要根源在解码器高斯似然假设。即便后验精确相等（ELBO 等于精确 $`\log p(\mathbf{x})`$），像素独立各向同性高斯解码器的对数似然等价于 L2 均方误差；当同一潜码对应多种高频纹理错位的合理输出时，L2 最优解必然取条件均值，平均纹理就会发虚。改用感知/对抗重构损失或把 VAE 仅用作潜空间压缩器再叠流匹配先验，即可消除模糊。

**Q2：得分函数已经消去了 $`Z`$，为什么不能直接在干净数据上做单尺度得分匹配加 Langevin 采样？**

会同时撞上流形空白与低密度势垒两大壁垒 [[7]](https://arxiv.org/abs/1907.05600)。其一，高维图像集中在低维流形上，流形外无训练样本，得分网络在低密度区输出无意义梯度；其二，即便得分零误差，第 4.3 节实证显示 17.307 的谷底势垒也会将单尺度 Langevin 100% 困在单峰，必须借多尺度加噪临时架桥并退火收拢。

**Q3：既然概率流 ODE 与逆向 SDE 边际分布完全一致，为什么有时采样还要加随机噪声？**

边际等价要求得分估计零误差。真实神经网络存在近似偏差：纯确定性 ODE 偏离流形后缺乏纠偏机制，误差易沿步长累积；逆向 SDE 或 Predictor-Corrector 中的随机噪声叠加得分回拉能收缩局部 KL 误差，只是代价为每步步长受限、所需步数更多 [[10]](https://arxiv.org/abs/2011.13456) [[11]](https://arxiv.org/abs/2206.00364)。

**Q4：1-Rectified Flow 明明沿直线插值训练，为什么学出的 ODE 轨道依然会弯？**

单条样本连线固然是直线，但独立耦合 $`\pi_0 \times \pi_1`$ 会让近半数连线在时空交叉（第 4.4 节实测 49.28%）。最小二乘回归在交点被迫输出条件期望速度，把相反方向折中拉向均值（$`t=0`$ 处精确等于 $`-x`$），从而掰弯轨道。只有经 Reflow 把无交叉确定性配对重新回归，轨道曲率才会真正拉直 [[13]](https://arxiv.org/abs/2209.03003)。

**Q5：为什么图像与视频转向流匹配/扩散，而大语言模型坚持自回归？**

差异在空间拓扑。连续视觉信号相邻像素平滑可微、容忍微小加噪且维数极高不宜逐像素串行；文本与代码是离散符号，缺乏欧氏邻域，单 token 替换即可破坏语法语义，自回归则天然契合变长精确交叉熵与 KV Cache 推理。

### 6.2 工程师生成建模自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 归一化策略 | 是否避开了高维配分函数 $`Z`$ 的显式积分或嵌套 MCMC | 梯度剧烈震荡或似然不升反降 |
| 2 | 重参数化 | 随机潜变量采样是否拆成无参数噪声 $`\boldsymbol{\epsilon}`$ 的可微映射 | 编码器梯度断裂或方差过大 |
| 3 | 后验利用率 | VAE 训练中 KL 是否跌近零引发后验坍缩 | 不同潜码输出雷同均值图像 |
| 4 | 噪声与时间 | 噪声阶梯或时间采样是否覆盖跨峰融合尺度与中段交叉区 | 多峰漏失、构图语义失真 |
| 5 | 端点预条件 | $`t \to 0`$ 是否改回归噪声/速度或加信噪比预条件防除零 | 梯度爆炸、NaN 频发 |
| 6 | 曲率与步数 | 少步推理是否评估轨道直度并配 Reflow 或二阶 ODE 求解器 | 降步后细节糊化或色彩过曝 |
| 7 | 积分精度 | 概率流 ODE / SDE 状态累加是否保持 FP32 避免舍入漂移 | BF16/FP8 出现条纹噪点偏色 |
| 8 | 模态匹配 | 连续高维信号是否经 VAE 进潜空间再流匹配，离散符号走 AR | 像素算力爆表或离散量化失真 |

---

## 延伸阅读

- **KL 不对称性与变分推断基础**：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) 剖析 Forward KL 与 Reverse KL 的几何分歧。
- **高维高斯薄壳与潜空间流形**：[MATH-12｜现代AI架构与生成｜高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md) 解释高维标准高斯集中于半径 $`\sqrt{d}`$ 薄壳的几何背景。
- **低精度积分与算子数值稳定**：[MATH-14｜现代AI架构与生成｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md) 分析低精度浮点累加误差界对生成采样的影响。
- **配分函数消去的另一处回响**：[MATH-20｜决策与强化学习对齐｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md) 展示 DPO 如何通过偏好差分消去不可算配分函数 $`Z(x)`$。

---

## 参考文献

[1] Diederik P. Kingma and Max Welling. Auto-Encoding Variational Bayes (2014) [https://arxiv.org/abs/1312.6114](https://arxiv.org/abs/1312.6114)

[2] Danilo Jimenez Rezende, Shakir Mohamed, and Daan Wierstra. Stochastic Backpropagation and Approximate Inference in Deep Generative Models (2014) [https://arxiv.org/abs/1401.4082](https://arxiv.org/abs/1401.4082)

[3] Aapo Hyvärinen. Estimation of Non-Normalized Statistical Models by Score Matching (2005) [https://jmlr.org/papers/v6/hyvarinen05a.html](https://jmlr.org/papers/v6/hyvarinen05a.html)

[4] Pascal Vincent. A Connection Between Score Matching and Denoising Autoencoders (2011) [https://doi.org/10.1162/NECO_a_00142](https://doi.org/10.1162/NECO_a_00142)

[5] Brian D. O. Anderson. Reverse-time diffusion equation models (1982) [https://doi.org/10.1016/0304-4149%2882%2990051-5](https://doi.org/10.1016/0304-4149%2882%2990051-5)

[6] Jascha Sohl-Dickstein, Eric A. Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep Unsupervised Learning using Nonequilibrium Thermodynamics (2015) [https://arxiv.org/abs/1503.03585](https://arxiv.org/abs/1503.03585)

[7] Yang Song and Stefano Ermon. Generative Modeling by Estimating Gradients of the Data Distribution (2019) [https://arxiv.org/abs/1907.05600](https://arxiv.org/abs/1907.05600)

[8] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising Diffusion Probabilistic Models (2020) [https://arxiv.org/abs/2006.11239](https://arxiv.org/abs/2006.11239)

[9] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising Diffusion Implicit Models (2021) [https://arxiv.org/abs/2010.02502](https://arxiv.org/abs/2010.02502)

[10] Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-Based Generative Modeling through Stochastic Differential Equations (2021) [https://arxiv.org/abs/2011.13456](https://arxiv.org/abs/2011.13456)

[11] Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine. Elucidating the Design Space of Diffusion-Based Generative Models (2022) [https://arxiv.org/abs/2206.00364](https://arxiv.org/abs/2206.00364)

[12] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow Matching for Generative Modeling (2023) [https://arxiv.org/abs/2210.02747](https://arxiv.org/abs/2210.02747)

[13] Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (2023) [https://arxiv.org/abs/2209.03003](https://arxiv.org/abs/2209.03003)

[14] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim Dockhorn, Zion English, Kyle Lacey, Alex Goodwin, Yannik Marek, and Robin Rombach. Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (2024) [https://arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)

[15] Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and Yoshua Bengio. Generative Adversarial Networks (2014) [https://arxiv.org/abs/1406.2661](https://arxiv.org/abs/1406.2661)

[16] Michael S. Albergo and Eric Vanden-Eijnden. Building Normalizing Flows with Stochastic Interpolants (2023) [https://arxiv.org/abs/2209.15571](https://arxiv.org/abs/2209.15571)

---

上一篇：[MATH-12｜现代AI架构与生成｜高维几何、梯度流与缩放律：测度集中、残差归一化与幂律缩放](./12-high-dimensional-geometry-and-scaling-laws.md) · [目录](./README.md) · 下一篇：[MATH-14｜现代AI架构与生成｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md)
