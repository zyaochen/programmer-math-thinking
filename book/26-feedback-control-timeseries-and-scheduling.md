# MATH-26｜日常系统与算法工程｜反馈控制、时间序列与资源调度：EWMA、PID 阻尼、频域直觉与装箱优化

> **一句话**：平滑滤波、弹性扩缩、拥塞博弈、周期监控与集群装箱受制于同一套动态数学规律——指数遗忘锁定降噪与滞后的守恒边界，延迟与相位裕度划定闭环稳定的红线，相平面几何选出唯一公平收敛规则，正交频谱剥离周期基线与突发脉冲，而线性规划松弛与向量互补对齐为 NP 难装箱锚定可验证的工程界。
>
> 🎯 **这篇解决什么问题**：
> - 为什么把 EWMA 平滑系数 $`\alpha`$ 从 0.50 降到 0.05 能滤掉 95% 单点尖峰，却让真实负载阶跃的 90% 上升时间从 4 周期拉长到 45 周期；
> - 为什么零延迟下平稳收敛的 PI 扩缩容控制器，叠加 4 周期采集与冷启动延迟后相位裕度跌成 -6.1°，诱发 198.0% 剧烈超调震荡；
> - 为什么共享百兆瓶颈的两条 TCP 流无须中心协调，仅靠 AIMD 就能令 Jain 公平指数指数收敛至 1.0，而 AIAD 与 MIMD 永远停留在不公平轨道；
> - 为什么对 14 天小时级 QPS 做纯正交三角投影（DFT）后，仅 3 根谱线吸收 95.84% 交流能量，把时域 $`Z = 1.37`$ 的深夜毛刺放大为残差 $`16.59\sigma`$ 告警；
> - 为什么 100 个容器 Pod 先小后大到达时 First-Fit 浪费 24.01% 容量而 FFD 压至 4.01%，以及二维 CPU+内存装箱按标量和排序为何反而多耗节点。
>
> 阅读路径与实证说明：第 1 章以三组工程直觉错位引出控制、频域与调度主线；第 2–3 章形式化五类模型并完整推导五条核心定理；第 4 章用纯 Python 标准库给出五组复算；第 5–6 章剖析三组公开案例、一个示意架构与五组高频 Q&A。所有数值均经脚本实算对齐，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（平滑-滞后守恒）**：EWMA 递推 $`y_t = \alpha x_t + (1-\alpha) y_{t-1}`$ 是一阶低通滤波器，半衰期 $`h_{1/2} = \ln(0.5)/\ln(1-\alpha)`$，单点尖峰抑制率 $`1-\alpha`$，稳态白噪方差缩放为 $`\alpha/(2-\alpha)`$ [[2]](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm) [[3]](https://otexts.com/fpp3/)。强滤波必然带来等效相位滞后，重度平滑指标直接接入控制环会吞噬稳定裕度。
- **结论 2（延迟-增益稳定红线）**：纯比例（P）控制面对阶跃负载必留静差 $`\Delta N / (1+K_p)`$；积分（I）项消除静差，但每增加 1 周期观测或启动延迟 $`d`$，开环频响在角频率 $`\omega`$ 处额外损失 $`\omega d`$ 弧度相位 [[1]](https://fbswiki.org/wiki/index.php/Main_Page)。
  - 当相位裕度跌破 0° 时负反馈翻转为正反馈，须结合微分（D）相位超前阻尼、延迟匹配降增益与积分抗饱和才能稳态运行。
- **结论 3（相平面公平唯一性）**：Chiu 与 Jain（1989）证明在线性增减拥塞规则中，唯有 AIMD 同时收敛于效率线与公平线交点 [[6]](https://doi.org/10.1016/0169-7552%2889%2990019-6)。
  - 加性增沿 45° 缩窄夹角，乘性减指向原点将差值 $`|x_1 - x_2|`$ 每轮严格按 $`b`$ 倍指数收缩；AIAD 锁死绝对差值，MIMD 锁死速率比值。
- **结论 4（正交频谱稀疏性）**：实监控时序经 DFT 投影到酉正交复指数基上，严格满足 Parseval 能量守恒 $`\sum_n |x_n|^2 = \frac{1}{N}\sum_k |X_k|^2`$ [[12]](https://ccrma.stanford.edu/~jos/mdft/) [[13]](https://ocw.mit.edu/courses/res-6-008-digital-signal-processing-spring-2011/)。
  - 日/周周期能量集中在少数频点，突发毛刺摊薄在全频段，扣除主周期后的残差显著抬升非高峰期异常信噪比。
- **结论 5（松弛下界与维度几何）**：装箱问题属强 NP 难整数规划，但连续 LP 松弛给出体积下界 $`\max_r \lceil \sum s_{i,r} \rceil`$ [[14]](https://web.stanford.edu/~boyd/cvxbook/) [[15]](https://www.designofapproxalgs.com/)，一维 FFD 严格守住紧界 $`\mathrm{FFD}(I) \le \frac{11}{9}\mathrm{OPT}(I) + \frac{6}{9}`$ [[16]](https://doi.org/10.1016/j.tcs.2013.09.007)。
  - 二维异构装箱若按标量和排序会让同类偏科任务扎堆并搁浅另一维资源，必须改用残余容量向量的内积互补对齐。

本篇收束「日常系统与算法工程」全卷：前五章依次建构了排队性能（[MATH-21](./21-queueing-theory-and-performance.md)）、哈希与概率数据结构（[MATH-22](./22-combinatorics-hashing-and-probabilistic-ds.md)）、摊还与外存写放大（[MATH-23](./23-complexity-recurrences-and-amortized-analysis.md)）、图依赖与网络流（[MATH-24](./24-graph-theory-scheduling-and-network-flows.md)）及数论纠删码（[MATH-25](./25-number-theory-finite-fields-and-coding.md)）。本篇把视角推向**随时间演化的闭环控制与离散资源调度**，并与卷三凸优化（[MATH-08](./08-convex-optimization-duality-and-curvature.md)）、压缩映射（[MATH-09](./09-fixed-points-and-contraction-mapping.md)）及卷五序贯决策（[MATH-17](./17-mdp-bellman-equations-and-dp.md)）形成横向呼应。

![闭环控制、频域分解与装箱调度共享同一套动态权衡](assets/26-feedback-control-timeseries-and-scheduling/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 扩缩容抖动、流不均与调度碎片为何反直觉 | 相位延迟、差值/比值守恒、维度搁浅 | HPA 震荡、TCP 抢占、深夜漏报、内存闲置 |
| 第 2 章 | 如何统一形式化滤波、闭环、频谱与装箱 | 卷积递推、$`z`$ 变换、相平面、酉矩阵、LP/IP | EWMA、PID 抗饱和、Jain 指数、DFT、多维约束 |
| 第 3 章 | 稳定性红线、收敛率与近似界如何严格推导 | 级数求和、Nyquist 裕度、几何收缩、Parseval、紧界 | 半衰期、PM/GM、AIMD 收缩、11/9 紧证 |
| 第 4 章 | 五组核心机制的精确数值与边界表现如何 | 纯标准库仿真、频响扫描、手写 DFT | 四档 $`\alpha`$、$`d=0/2/4`$ 轨迹、336h 谱、100 Pod |
| 第 5 章 | 真实工业系统与 AI 推理集群如何落地这些定理 | 比率控制、历史窗、多维评分、最小费用流 | TCP/CUBIC/BBR、HPA、Autopilot、Borg、Firmament |
| 第 6 章 | 五类高频直觉误区与上线评审必查什么 | 级联滞后、异步丢包、频谱泄漏、在线碎片 | 五组 Q&A 与八项上线自检清单 |

---

## 第 1 章 · 动机与直觉：为什么自动扩缩、监控告警与容器调度总在反直觉处失灵

### 1.1 动机算例一：调强平滑、调高增益，扩缩容为何反而开始震荡

线上弹性治理常出现一对矛盾调参：为防止瞬时毛刺误扩容，监控指标先经长窗口平滑；为让真实涨量尽快拉起副本，控制器增益又被设得偏激进。结果阶跃流量到来时，实例数先冲过目标线，随后在缩容阶段砸穿延迟水位，陷入周期拉锯。

原因在于两重物理约束叠加：一方面平滑系数 $`\alpha = 0.05`$ 虽滤掉 95% 单点尖峰，却要 45 周期才追上阶跃的 90%；另一方面采集聚合、平滑滞后与镜像冷启动叠加为纯延迟 $`d`$，控制器永远对着 $`d`$ 周期前的旧误差动作。当延迟造成的相位滞后累积至 180° 且环路增益仍大于 1 时，负反馈在物理上翻转为正反馈 [[1]](https://fbswiki.org/wiki/index.php/Main_Page)。

### 1.2 动机算例二：同享百兆瓶颈的两条 TCP 流，为何无中心也能均分带宽

两条共享 100 Mbps 瓶颈的 TCP 流起点极度失衡——流 1 占 15 Mbps、流 2 占 65 Mbps——路由器仅在队列溢出时提供 1 比特丢包信号。直觉上对称的 AIAD（同加同减）会让差值 $`x_2 - x_1 = 50`$ 成为永久不变量；MIMD（同乘同除）会让比值 $`x_2 / x_1 = 4.333`$ 成为永久不变量，弱流永远追不上强流。唯有不对称的「加性增、乘性减（AIMD）」能打破两项守恒量，在十余个拥塞周期内把系统推向公平满载点 $`(50, 50)`$ [[6]](https://doi.org/10.1016/0169-7552%2889%2990019-6)。

### 1.3 动机算例三：日夜周期掩埋深夜毛刺，二维标量排序反比随机多耗节点

面对叠加 24 小时日周期与 168 小时周周期的在线 QPS，发生在凌晨低谷的 +450 QPS 突发毛刺绝对值仍低于白天常态早高峰，全局时域 $`Z`$ 分数仅 1.37，会被 $`3\sigma`$ 静态阈值彻底漏放；唯有投到正交频率基上扣除主周期，残差才能把异常凸显出来 [[12]](https://ccrma.stanford.edu/~jos/mdft/)。

在调度侧，单维装箱按降序排（FFD）能显著压低碎片；可一旦进入 CPU 与内存并存的二维异构集群，按标量和 CPU + MEM 排序会让高 CPU 任务扎堆拼满单机 CPU、搁浅近八成内存，最终耗机数甚至超过不排序的随机到达。

---

## 第 2 章 · 形式化定义与几何/算子视角：平滑滤波、闭环反馈、频谱投影与组合装箱

### 2.1 EWMA 指数加权移动平均：递归卷积与低通算子

给定观测序列 $`\{x_t\}_{t \ge 1}`$ 与平滑系数 $`\alpha \in (0, 1]`$，EWMA 定义为一阶线性递推 [[2]](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm) [[3]](https://otexts.com/fpp3/)：

$$
y_t = \alpha x_t + (1 - \alpha) y_{t-1} = (1 - \alpha)^t y_0 + \sum_{k=0}^{t-1} \alpha (1 - \alpha)^k x_{t-k}
$$

全部权重非负且总和恒为 1。做 $`z`$ 变换得离散传递函数：

$$
H_{\mathrm{EWMA}}(z) = \frac{Y(z)}{X(z)} = \frac{\alpha}{1 - (1 - \alpha) z^{-1}}
$$

其唯一极点位于单位圆内实轴 $`z = 1 - \alpha \in [0, 1)`$，故无条件 BIBO 稳定。在单位圆 $`z = e^{j\omega}`$ 上，直流增益 $`|H(1)| = 1`$、高频 Nyquist 处 $`|H(-1)| = \alpha/(2-\alpha) < 1`$，同时伴随相位滞后 $`\angle H(e^{j\omega}) = -\arctan\frac{(1-\alpha)\sin\omega}{1-(1-\alpha)\cos\omega}`$。EWMA 是仅需 $`O(1)`$ 状态内存的一阶 IIR 低通滤波器。

### 2.2 离散负反馈与 PID 控制器：延迟算子与积分抗饱和

设单实例在目标利用率 $`u^*`$ 下额定吞吐为 $`c_0`$，目标副本数 $`N_t^* = Q_t / c_0`$，当前副本数 $`N_t`$，误差 $`e_t = N_t^* - N_t`$。计入一阶扩缩惯性 $`\gamma \in (0, 1]`$ 与指标采集、镜像冷启动带来的纯延迟 $`d \in \mathbb{Z}_{\ge 0}`$ 周期，对象动力学及传递函数为：

$$
N_{t+1} = (1 - \gamma) N_t + \gamma\, u_{t - d}, \qquad P(z) = \frac{\gamma\, z^{-d}}{z - (1 - \gamma)}
$$

为避免负载阶跃瞬间引发微分冲击（derivative kick），工程离散 PID 常对测量值而非误差求微分 [[1]](https://fbswiki.org/wiki/index.php/Main_Page)：

$$
u_t^{\mathrm{raw}} = N_{\mathrm{base}} + K_p e_t + K_i I_t - K_d (N_t - N_{t-1}), \qquad I_t = I_{t-1} + e_t
$$

比例项按当前缺口即时纠偏，积分项累加残差以消除稳态静差，微分项在实例增速过快时施加黏滞阻尼。指令落地前受配额钳位 $`u_t = \mathrm{clamp}(u_t^{\mathrm{raw}}, N_{\min}, N_{\max})`$。

若突发洪峰把输出顶死在 $`N_{\max}`$ 而积分器继续累加正误差，便发生积分饱和（Integrator Windup）：洪峰退去后控制器被迫花费漫长时间消化多攒的正积分，导致实例卡死在配额上限 [[1]](https://fbswiki.org/wiki/index.php/Main_Page)。标准解法为条件积分（clamping）：当 $`u_t^{\mathrm{raw}} > N_{\max}`$ 且 $`e_t > 0`$（或下界对称情形）时冻结积分器更新。

### 2.3 多流共享瓶颈与相平面建模

设 $`n`$ 条流共享容量 $`C`$ 的瓶颈链路，速率向量 $`\mathbf{x}^{(k)} \in \mathbb{R}_{>0}^n`$ 接收同步拥塞反馈 $`\mathbb{I}(\sum_j x_j^{(k)} > C)`$ 并按线性规则独立更新 [[6]](https://doi.org/10.1016/0169-7552%2889%2990019-6)：

$$
x_i^{(k+1)} = \begin{cases} a_I + b_I x_i^{(k)}, & \sum_j x_j^{(k)} \le C \\[4pt] a_D + b_D x_i^{(k)}, & \sum_j x_j^{(k)} > C \end{cases}
$$

在双流第一象限相平面中，效率线 $`x_1 + x_2 = C`$ 对应链路满载，公平线 $`x_1 = x_2`$ 对应均分带宽，两线交点 $`(C/2, C/2)`$ 为唯一理想平衡点。公平度由 Jain 公平指数度量 [[6]](https://doi.org/10.1016/0169-7552%2889%2990019-6)：

$$
J(\mathbf{x}) = \frac{\left(\sum_{i=1}^n x_i\right)^2}{n \sum_{i=1}^n x_i^2} \in \left[\frac{1}{n}, 1\right]
$$

由 Cauchy-Schwarz 不等式可知 $`J(\mathbf{x}) = 1`$ 当且仅当各流速率相等，且对任意 $`c > 0`$ 满足尺度不变性 $`J(c\mathbf{x}) = J(\mathbf{x})`$。

### 2.4 离散傅里叶变换（DFT）：正交基投影与矩阵视角

对等间隔实序列 $`\mathbf{x} = (x_0, \dots, x_{N-1})^\top \in \mathbb{R}^N`$，DFT 与逆变换 IDFT 定义为 [[12]](https://ccrma.stanford.edu/~jos/mdft/) [[13]](https://ocw.mit.edu/courses/res-6-008-digital-signal-processing-spring-2011/)：

$$
X_k = \sum_{n=0}^{N-1} x_n\, e^{-j \frac{2\pi}{N} k n}, \qquad x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k\, e^{+j \frac{2\pi}{N} k n}
$$

定义归一化 DFT 矩阵 $`\mathbf{U}_{k,n} = \frac{1}{\sqrt{N}} e^{-j 2\pi k n / N}`$，DFT 即标准酉基变换 $`\tilde{\mathbf{X}} = \mathbf{U}\mathbf{x}`$（呼应 [MATH-03](./03-linear-algebra-operators-and-svd.md) 的正交投影视角）：第 $`k`$ 个系数是信号在周期为 $`T_k = N/k`$ 的纯复波基向量上的内积。$`X_0 = \sum x_n`$ 对应直流分量；对实信号恒有共轭对称 $`X_{N-k} = \overline{X_k}`$，全部独立谱信息落在单边频段 $`0 \le k \le \lfloor N/2 \rfloor`$。

### 2.5 资源调度作为组合优化：LP 松弛与一维/多维装箱

设 $`n`$ 个 Pod 归一化多维需求为 $`\mathbf{s}_i \in (0, 1]^D`$，候选节点容量全为 $`\mathbf{1}_D`$。用 $`y_j \in \{0,1\}`$ 标记是否启用节点 $`j`$、$`x_{ij} \in \{0,1\}`$ 标记 Pod $`i`$ 是否落入节点 $`j`$，最小节点装箱写成整数线性规划（ILP）[[14]](https://web.stanford.edu/~boyd/cvxbook/) [[15]](https://www.designofapproxalgs.com/)：

$$
\min_{x, y} \sum_{j=1}^{m} y_j \quad \text{s.t.} \quad \sum_{j=1}^{m} x_{ij} = 1\;\;(\forall i), \qquad \sum_{i=1}^{n} \mathbf{s}_i x_{ij} \le y_j \mathbf{1}_D\;\;(\forall j), \qquad x_{ij}, y_j \in \{0, 1\}
$$

将 0-1 约束松弛为连续区间 $`[0, 1]`$ 即得多项式可解的 LP 松弛，其可行域为凸多面体，最优值构成原问题 $`\mathrm{OPT}`$ 的严格下界。对资源约束沿 $`j`$ 求和并利用 $`\sum_j x_{ij} = 1`$，直接得到零开销的体积下界：

$$
\mathrm{OPT}(I) \ge L_{\mathrm{LP}}(I) = \max_{1 \le r \le D} \left\lceil \sum_{i=1}^{n} s_{i, r} \right\rceil
$$

恢复不可分割的整数约束后，一维装箱归约自 Partition 问题而被证明 NP 难且不存在近似比小于 $`3/2`$ 的多项式近似算法（进一步归约自 3-Partition 可证其强 NP 难）[[15]](https://www.designofapproxalgs.com/)，工程上需要带理论保证的近似算法与多维向量启发式。

---

## 第 3 章 · 收敛性、稳定性与核心定理推导

### 3.1 定理 1：EWMA 半衰期、上升时间与稳态方差缩减

**定理 1（EWMA 响应与降噪界）**

设 $`\alpha \in (0, 1)`$、$`y_0 = 0`$：(1) 权重半衰期 $`h_{1/2} = \frac{\ln(0.5)}{\ln(1-\alpha)}`$；(2) 单位阶跃响应 $`y_t = 1 - (1-\alpha)^t`$，首次达 90% 所需整步数为 $`t_{90} = \left\lceil \frac{\ln(0.1)}{\ln(1-\alpha)} \right\rceil`$；(3) 单点尖峰 $`A\delta_{t, t_0}`$ 的峰值输出为 $`\alpha A`$，抑制率 $`1-\alpha`$；(4) 对方差 $`\sigma^2`$ 的独立同分布白噪声，稳态输出方差满足

$$
\lim_{t \to \infty} \mathrm{Var}(y_t) = \frac{\alpha}{2 - \alpha}\,\sigma^2
$$

推导如下。令历史第 $`k`$ 步权重比 $`w_k / w_0 = (1-\alpha)^k = 0.5`$，取对数即得 $`h_{1/2}`$。将 $`x_t \equiv 1`$ 代入等比级数得 $`y_t = \alpha \frac{1-(1-\alpha)^t}{1-(1-\alpha)} = 1-(1-\alpha)^t`$，由 $`(1-\alpha)^t \le 0.1`$ 解出 $`t_{90}`$。对独立白噪声，交叉协方差为零，由等比求和 [[2]](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)：

$$
\mathrm{Var}(y_t) = \sum_{k=0}^{t-1} \alpha^2 (1 - \alpha)^{2k} \sigma^2 = \alpha^2 \frac{1 - (1-\alpha)^{2t}}{1 - (1-\alpha)^2}\,\sigma^2 \xrightarrow{t \to \infty} \frac{\alpha}{2 - \alpha}\,\sigma^2
$$

小 $`\alpha`$ 下 $`\ln(1-\alpha) \approx -\alpha`$，故 $`h_{1/2} \approx 0.693/\alpha`$、$`t_{90} \approx 2.303/\alpha`$，抑噪与敏捷按反比绑定在同一旋钮上。

![平滑系数越小越抗毛刺，但阶跃上升时间成倍拉长](assets/26-feedback-control-timeseries-and-scheduling/fig-02.svg)

### 3.2 定理 2：纯 P 静差与延迟闭环的 Nyquist 相位裕度失稳判据

**定理 2（静差与延迟-增益稳定红线）**

考虑对象 $`P(z) = \frac{\gamma z^{-d}}{z - (1-\gamma)}`$ 在阶跃负载 $`N^* = N_{\mathrm{base}} + \Delta N`$ 下的闭环：
- 纯 P 控制稳定时必留静差 $`e_\infty = \frac{\Delta N}{1+K_p} > 0`$，加入 $`K_i > 0`$ 积分项后任意稳定平衡点必有 $`e_\infty = 0`$；
- 记开环传递函数 $`L(z) = C_{\mathrm{eff}}(z) P(z)`$，其中 $`C_{\mathrm{eff}}(z) = K_p + \frac{K_i z}{z-1} + K_d (1 - z^{-1})`$，在增益穿越频率 $`\omega_{\mathrm{gc}}`$（$`|L(e^{j\omega_{\mathrm{gc}}})| = 1`$）与相位穿越频率 $`\omega_{\mathrm{pc}}`$（$`\angle L(e^{j\omega_{\mathrm{pc}}}) = -\pi`$）处定义相位裕度与增益裕度 [[1]](https://fbswiki.org/wiki/index.php/Main_Page)：

$$
\mathrm{PM} = \pi + \angle L(e^{j\omega_{\mathrm{gc}}}), \qquad \mathrm{GM} = \frac{1}{|L(e^{j\omega_{\mathrm{pc}}})|}
$$

纯延迟 $`e^{-j\omega d}`$ 幅值恒为 1 却线性扣除 $`\omega d`$ 弧度相位；一旦 $`d > \mathrm{PM}_0 / \omega_{\mathrm{gc}}`$（$`\mathrm{PM}_0`$ 为零延迟相位裕度），$`\mathrm{PM}`$ 跌为负值且 $`\mathrm{GM} < 1`$，闭环极点越出单位圆触发震荡发散。

推导与几何直觉如下。稳态下 $`N_\infty = u_\infty`$，纯 P 满足 $`N_\infty = N_{\mathrm{base}} + K_p (N^* - N_\infty)`$，整理得 $`e_\infty = \Delta N/(1+K_p)`$——无误差便无增量输出，只能靠永久缺口托住新增容量；积分器稳态要求 $`I_\infty = I_\infty + e_\infty`$，迫使 $`e_\infty = 0`$ 而由累积历史 $`K_i I_\infty = \Delta N`$ 独立支撑水位。

频域上闭环特征方程为 $`1 + L(z) = 0`$ 即 $`L(z) = -1`$。积分器低频天然带近 -90° 滞后，延迟 $`z^{-d}`$ 再按 $`-\omega d`$ 线性扣除相位，二者叠加极易令高增益 PI 越过 -180° 红线，使纠偏信号反相助推震荡。测量微分项 $`K_d(1 - e^{-j\omega}) = K_d((1-\cos\omega) + j\sin\omega)`$ 在 $`\omega \in (0, \pi)`$ 虚部严格为正，可在穿越频率附近注入相位超前，把负裕度重新抬回正值；但微分放大高频采样噪声，工程上须与降低环路增益（压低 $`\omega_{\mathrm{gc}}`$）协同配合。

![延迟 d=4 让高增益 PI 持续震荡，微分阻尼拉回稳定](assets/26-feedback-control-timeseries-and-scheduling/fig-03.svg)

### 3.3 定理 3：Chiu-Jain 相平面收敛定理

**定理 3（AIMD 唯一公平收敛性）**

在同步二值拥塞反馈的双流瓶颈 $`x_1 + x_2 \le C`$ 下 [[6]](https://doi.org/10.1016/0169-7552%2889%2990019-6)：(1) AIMD（$`+a`$ 探测、$`\times b`$ 退避，$`b \in (0,1)`$）经 $`m`$ 次拥塞退避后严格满足

$$
\left|x_1^{(m)} - x_2^{(m)}\right| = b^m \left|x_1^{(0)} - x_2^{(0)}\right| \xrightarrow{m \to \infty} 0
$$

故轨道几何收敛至 $`(C/2, C/2)`$、Jain 指数趋近 1，稳态锯齿平均利用率约 $`(1+b)/2`$；(2) AIAD 保持 $`x_2 - x_1`$ 恒定不收敛；(3) MIMD 保持 $`x_2 / x_1`$ 及 Jain 指数恒定不收敛。

证明如下。在 AIMD 探测阶段经 $`k`$ 步加性增长，$`|(x_1 + ka) - (x_2 + ka)| = |x_1 - x_2|`$ 不变，但向量沿 45° 直线推进，与公平线夹角严格缩小。越过效率线触发乘性退避后，向量沿指向原点的射线缩为 $`b`$ 倍，差值严格收缩为 $`b|x_1 - x_2|`$。按归纳法（与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 压缩映射同构），$`m`$ 轮拥塞后差值为 $`b^m |x_1^{(0)} - x_2^{(0)}|`$。代回双流 Jain 指数恒等式：

$$
J(x_1, x_2) = \frac{(x_1 + x_2)^2}{(x_1 + x_2)^2 + (x_1 - x_2)^2} = \frac{1}{1 + \left(\frac{x_1 - x_2}{x_1 + x_2}\right)^2} \to 1
$$

AIAD 每步同加同减常数故差值守恒；MIMD 每步同乘标量故比值守恒且由尺度不变性 $`J(\lambda \mathbf{x}) = J(\mathbf{x})`$。

由此立见退避因子 $`b`$ 的权衡：Reno 取 $`b = 0.5`$ [[7]](https://datatracker.ietf.org/doc/html/rfc5681) 差值每轮减半但锯齿均值约 75%；若在线性 AIMD 中改用 CUBIC 的退避因子 $`b = 0.7`$ [[8]](https://datatracker.ietf.org/doc/html/rfc9438)，锯齿均值升至约 85%（CUBIC 因叠加三次凹函数增长，确定性丢包下平均窗口进一步升至 $`(3+0.7)/4 = 92.5\%`$），而同等差值收缩需多耗 $`\ln(0.5)/\ln(0.7) \approx 1.94`$ 倍拥塞轮数。

![相平面中唯有 AIMD 沿锯齿收敛至公平满载交点](assets/26-feedback-control-timeseries-and-scheduling/fig-04.svg)

### 3.4 定理 4：DFT 酉正交性、Parseval 恒等式与采样混叠边界

**定理 4（DFT 酉正交与 Parseval 能量守恒）**

对归一化 DFT 矩阵 $`\mathbf{U}_{k,n} = \frac{1}{\sqrt{N}} e^{-j 2\pi kn / N}`$ [[12]](https://ccrma.stanford.edu/~jos/mdft/) [[13]](https://ocw.mit.edu/courses/res-6-008-digital-signal-processing-spring-2011/)，有 $`\mathbf{U}^H \mathbf{U} = \mathbf{I}_N`$ 且对任意 $`\mathbf{x} \in \mathbb{C}^N`$ 严格成立：

$$
\sum_{n=0}^{N-1} |x_n|^2 = \frac{1}{N} \sum_{k=0}^{N-1} |X_k|^2
$$

证明如下。考察 $`(\mathbf{U}^H \mathbf{U})_{m,n} = \frac{1}{N}\sum_{k=0}^{N-1} e^{j 2\pi k(m-n)/N}`$：当 $`m = n`$ 时和为 1；当 $`m \ne n`$ 时公比 $`q = e^{j 2\pi(m-n)/N} \ne 1`$ 且 $`q^N = 1`$，由等比求和 $`\frac{1-q^N}{N(1-q)} = 0`$，故 $`\mathbf{U}`$ 为酉矩阵。酉变换保持欧氏范数不变，于是 $`\|\mathbf{x}\|_2^2 = \|\mathbf{U}\mathbf{x}\|_2^2 = \frac{1}{N}\|\mathbf{X}\|_2^2`$。

去均值后的交流总能量因此可无干涉地分解到各单边频点（$`1 \le k < N/2`$ 占 $`\frac{2}{N}|X_k|^2`$，$`k = N/2`$ 占 $`\frac{1}{N}|X_{N/2}|^2`$）。采样侧还须服从 Nyquist 定理：采样率 $`f_s`$ 最多无混叠分辨至 $`f_s / 2`$，任何高于 $`f_s / 2`$ 的高频任务波动都会折叠成低频假周期。

![三组周期谱线占 95.8% 交流能量，残差精准揪出毛刺](assets/26-feedback-control-timeseries-and-scheduling/fig-05.svg)

### 3.5 定理 5：LP 极点最优性与 FFD 的 11/9 紧近似界

**定理 5（LP 极点性质与一维装箱 FFD 紧界）**

(1) 有界多面体 $`\mathcal{P} = \{\mathbf{A}\mathbf{z} \le \mathbf{b}, \mathbf{z} \ge \mathbf{0}\}`$ 上线性目标必在至少一个顶点处取最优 [[14]](https://web.stanford.edu/~boyd/cvxbook/)；(2) 任何至多留一只半空箱（已用不超过 $`1/2`$）的在线装箱算法均满足 $`B(I) \le 2\mathrm{OPT}(I)`$，其中满足任意两箱之和大于 1 的 FF、BF 进一步满足 $`B(I) \le 2\mathrm{OPT}(I) - 1`$；(3) 降序首适（FFD）对一切实例严格成立紧界（Dósa et al., 2013 [[16]](https://doi.org/10.1016/j.tcs.2013.09.007)）：

$$
\mathrm{FFD}(I) \le \frac{11}{9}\,\mathrm{OPT}(I) + \frac{6}{9}
$$

推导与紧致见证如下。若 FF 终态存在两台节点 $`j < k`$ 已用均不超过 $`1/2`$，则节点 $`k`$ 首件必不超过 $`1/2`$ 且早该落入节点 $`j`$，矛盾；故至少 $`B-1`$ 台严格超半满，求和得 $`\mathrm{OPT}(I) \ge \sum s_i > (B-1)/2`$，由整数性即得 $`B \le 2\mathrm{OPT}(I)`$。

进一步对 FF/BF 中任意两台已用之和均大于 1 的节点两两配对，得 $`\sum s_i > \lfloor B/2 \rfloor`$，故 $`\mathrm{OPT}(I) \ge \lfloor B/2 \rfloor + 1 \implies B \le 2\mathrm{OPT}(I) - 1`$。FFD 先安顿大件再用中小件填缝，经分段权函数放缩可将最坏近似比压缩至精确的 $`11/9 \approx 1.2222`$。

下面给出 30 件物品的 $`11/9`$ 紧致构造（$`\varepsilon = 0.001`$）：6 个 0.501、6 个 0.252、6 个 0.251 与 12 个 0.248，总体积恰好 9.000。最优解开 9 台零浪费（6 台装 $`(0.501, 0.251, 0.248)`$，3 台装 $`(0.252, 0.252, 0.248, 0.248)`$）。

FFD 降序先将 6 个 0.501 与 6 个 0.252 配成 6 台（每台已用 0.753，剩 0.247 放不下 0.248）；再把 6 个 0.251 每 3 件装 1 台开 2 台（仍剩 0.247）；最后 12 个 0.248 每 4 件开 1 台占 3 台，合计 $`6 + 2 + 3 = 11 = \frac{11}{9} \times 9`$ 台。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下五组实验全部仅依赖 Python 标准库，单次全量复算耗时约 0.15 秒。

### 4.1 实验一：EWMA 四档平滑系数的半衰期、阶跃上升与单点抑峰

测试 $`\alpha \in \{0.05, 0.125, 0.20, 0.50\}`$（$`0.125 = 1/8`$ 为 RFC 6298 标准值 [[4]](https://datatracker.ietf.org/doc/html/rfc6298)）在单位阶跃与基线 1.0 上 +10.0 单点尖峰下的响应：

| 平滑系数 $`\alpha`$ | 解析半衰期 $`h_{1/2}`$ | 90% 上升时间 $`t_{90}`$（整步） | +10 尖峰输出峰值（抑制率） | 稳态白噪方差比 $`\alpha/(2-\alpha)`$ | $`t=5/10/20`$ 阶跃值 |
|---|---|---|---|---|---|
| 0.050 | 13.513 | 44.89（45 步） | 1.50（95.0%） | 0.0256（标准差 0.1601×） | 0.226 / 0.401 / 0.642 |
| 0.125 | 5.191 | 17.24（18 步） | 2.25（87.5%） | 0.0667（标准差 0.2582×） | 0.487 / 0.737 / 0.931 |
| 0.200 | 3.106 | 10.32（11 步） | 3.00（80.0%） | 0.1111（标准差 0.3333×） | 0.672 / 0.893 / 0.988 |
| 0.500 | 1.000 | 3.32（4 步） | 6.00（50.0%） | 0.3333（标准差 0.5774×） | 0.969 / 0.999 / 1.000 |

实测离散上升步数与定理 1 解析公式误差小于 $`10^{-14}`$。RFC 6298 的 $`\alpha = 1/8`$ 削去 87.5% 单包 RTT 尖峰并将白噪标准差缩至四分之一（0.2582×），同时 18 个包即可完成 90% 跟踪；若在分钟级告警中误配 $`\alpha = 0.05`$，真实故障发生 20 分钟后曲线才爬到 64.2%，需 45 分钟才触及 90% 告警线。

### 4.2 实验二：带延迟自动扩缩容的 P / PI / PID 轨迹与积分抗饱和

对象设单实例额定吞吐 $`c_0 = 10`$ QPS（目标利用率 62.5%，极限 16 QPS）、响应惯性 $`\gamma = 0.5`$、代理延迟 $`L_t = \frac{10}{1 - \min(u_t, 0.975)}`$ ms（目标延迟 26.7 ms）。$`t = 5`$ 时流量由 100 阶跃至 150 QPS（目标 $`N^* = 15.0`$），在 $`d \in \{0, 2, 4\}`$ 下对比纯 P、PI、同增益 PID 与延迟匹配 PID，并沿单位圆展开相位精确求取 GM 与 PM：

| 控制器与参数 | 延迟 $`d`$ | 峰值实例（超调%） | $`t=80`$ 终值（误差） | 峰值/终态延迟 (ms) | 尾部振幅 | 稳态步数 | GM / PM |
|---|---|---|---|---|---|---|---|
| P（$`K_p=1.50`$） | 0 | 13.75（0.0%） | 13.00（+2.00） | 160.0 / 35.9 | 0.00 | 未达目标 | $`\infty`$ / +104.5° |
| P（$`K_p=1.50`$） | 2 | 16.56（31.2%） | 13.21（+1.79） | 352.9 / 34.4 | 3.37 | 震荡未稳 | 1.04 / +11.3° |
| P（$`K_p=1.50`$） | 4 | 23.53（170.7%） | 18.21（-3.21） | 400.0 / 20.6 | 18.41 | 发散震荡 | 0.84 / -81.8° |
| PI（$`K_p=0.65, K_i=0.35`$） | 0 | 15.00（0.0%） | 15.00（0.00） | 160.0 / 26.7 | 0.00 | 11 | $`\infty`$ / +90.5° |
| PI（$`K_p=0.65, K_i=0.35`$） | 2 | 17.16（43.1%） | 15.00（0.00） | 160.0 / 26.7 | 0.00 | 27 | 1.48 / +42.2° |
| PI（$`K_p=0.65, K_i=0.35`$） | 4 | 24.90（198.0%） | 21.57（-6.57） | 400.0 / 17.7 | 19.15 | 发散震荡 | 0.96 / -6.1° |
| PID（同增益 $`K_d=0.65`$） | 0 | 15.00（0.0%） | 15.00（0.00） | 160.0 / 26.7 | 0.00 | 9 | $`\infty`$ / +101.1° |
| PID（同增益 $`K_d=0.65`$） | 2 | 16.56（31.2%） | 15.00（0.00） | 160.0 / 26.7 | 0.00 | 20 | 1.47 / +59.2° |
| PID（同增益 $`K_d=0.65`$） | 4 | 20.20（104.1%） | 14.67（+0.33） | 160.0 / 27.7 | 1.06 | 阻尼收敛 | 1.18 / +17.3° |
| PID（调参 $`0.35/0.14/0.35`$） | 4 | 15.02（0.5%） | 15.00（0.00） | 160.0 / 26.7 | 0.00 | 11 | 2.58 / +65.6° |

数据清晰呈现四条规律：其一，纯 P 在 $`d = 0`$ 稳态停在 13.00 台，精确匹配静差公式 $`5/(1+1.5) = 2.00`$ 台，延迟长期悬于 35.9 ms；其二，高增益 PI 在 $`d = 0`$ 时 11 步零超调落定，但在 $`d = 4`$ 时相位裕度跌至 -6.1°、增益裕度跌破 1（0.96），产生振幅 19.15 台的发散拉锯并将下冲延迟拉满至 400.0 ms。

其三，保持 $`(K_p, K_i)`$ 不变仅加微分阻尼 $`K_d = 0.65`$，$`d = 4`$ 的相位裕度即回升至 +17.3°、尾部振幅压至 1.06，而延迟匹配参数 $`(0.35, 0.14, 0.35)`$ 更在 $`d = 4`$ 下实现 0.5% 超调与 11 步收敛。

其四，在配额封顶 $`N_{\max} = 20`$ 的突发洪峰（$`t \in [5, 24]`$ 为 280 QPS，$`t = 25`$ 回落至 140 QPS，$`d = 1`$）实测中，无抗饱和时实例在 20.00 台卡顶 23 周期、耗时 36 周期才回落至 14 台附近，启用条件积分钳位后 0 周期卡顶、仅 3 周期即恢复稳态（$`t = 35`$ 分别为 20.00 与 13.72 台）。

### 4.3 实验三：双流瓶颈 TCP AIMD、AIAD 与 MIMD 相平面验证

瓶颈容量 $`C = 100`$ Mbps，初始速率 $`(15.0, 65.0)`$（初始差值 50.0、比值 4.333、Jain 指数 0.7191），运行 160 步同步反馈：

| 策略 | 初始 Jain | 末端 Jain | 末端速率 $`(x_1, x_2)`$ | 末端差值 $`|x_1-x_2|`$ | 末端比值 $`x_2/x_1`$ | 拥塞轮数 | 达 $`J \ge 0.999`$ 步数 | 后半程平均利用率 |
|---|---|---|---|---|---|---|---|---|
| AIMD（$`b = 0.5`$） | 0.7191 | 1.0000 | (51.99, 52.01) | 0.02 | 1.000 | 11 | 61 | 78.5% |
| AIMD（$`b = 0.7`$） | 0.7191 | 1.0000 | (47.80, 47.88) | 0.08 | 1.002 | 18 | 73 | 86.8% |
| AIAD（$`d = 4.0`$） | 0.7191 | 0.7866 | (23.00, 73.00) | 50.00 | 3.174 | 52 | 永不达到 | 98.7% |
| MIMD（$`u = 1.15`$） | 0.7191 | 0.7191 | (13.22, 57.27) | 44.05 | 4.333 | 27 | 永不达到 | 75.0% |

$`b = 0.5`$ 经 11 轮拥塞理论差值 $`50 \times 0.5^{11} = 0.0244`$（实测 0.02），61 步达成 $`J \ge 0.999`$；$`b = 0.7`$ 经 18 轮拥塞实测差值 0.08（理论 0.0814），收敛多花 12 步但后半程平均利用率由 78.5% 升至 86.8%。AIAD 差值锁死 50.00，MIMD 比值（4.333）与 Jain 指数（0.7191）全程不变。

### 4.4 实验四：336 小时 QPS 时序的纯 Python DFT 分解与残差检测

构造 14 天 $`N = 336`$ 小时序列：均值 1000 QPS，叠加 168h 周周期（幅值 180）、24h 日周期（幅值 320）、12h 谐波（幅值 90）、$`\sigma = 25`$ 高斯噪声及三处毛刺（$`t = 82`$ 低谷 +450、$`t = 195`$ +600、$`t = 290`$ +520）。纯标准库正交投影实现：

```python
def dft_real(x: list[float]) -> list[complex]:
    n, step = len(x), 2.0 * math.pi / len(x)
    return [
        complex(
            sum(v * math.cos(step * k * t) for t, v in enumerate(x)),
            -sum(v * math.sin(step * k * t) for t, v in enumerate(x)),
        )
        for k in range(n)
    ]
```

实测结果逐项核对定理 4：时域能量 $`365,980,131.14`$ 与频域能量 $`365,980,131.14`$ 的 Parseval 相对误差仅 $`1.14 \times 10^{-15}`$（触及双精度浮点极限，参见 [MATH-14](./14-floating-point-precision-and-numerical-stability.md)），直流均值 $`X_0/N = 1006.75`$ QPS。

全部 168 个单边频点中仅 3 根主谱线占去 **95.84%** 交流能量——$`k = 14`$（24.0h，幅值 323.45 QPS，占 69.12%）、$`k = 2`$（168.0h，幅值 179.23 QPS，占 21.22%）、$`k = 28`$（12.0h，幅值 91.27 QPS，占 5.50%），第四大频点 $`k = 149`$ 仅剩 12.02 QPS（0.10%）。以这 3 组周期重构基线并求残差，MAD 鲁棒标准差 $`\hat{\sigma} = 24.16`$ QPS，$`5\sigma`$ 阈值零误报精准命中全部 3 处异常：

| 注入时刻 | 真实毛刺 | 原始 QPS 全局 $`Z`$ 分数 | 去周期残差 (QPS) | 残差鲁棒 $`Z`$ 分数 | 检出对比 |
|---|---|---|---|---|---|
| $`t = 82\;\mathrm{h}`$（低谷） | +450 QPS | 1.37 | +397.44 | 16.59 | 时域 $`3\sigma`$ 漏报；频域残差清晰命中 |
| $`t = 195\;\mathrm{h}`$（高峰） | +600 QPS | 3.75 | +604.48 | 25.16 | 两者均命中，残差信噪比放大 6.7 倍 |
| $`t = 290\;\mathrm{h}`$（中段） | +520 QPS | 2.52 | +548.79 | 22.85 | 时域 $`3\sigma`$ 漏报；频域残差清晰命中 |

### 4.5 实验五：100 个异构 Pod 一维装箱与二维 CPU+内存向量互补装箱

一维实验生成 100 个异构 Pod（35 小件 $`0.08\text{–}0.24`$、40 中件 $`0.25\text{–}0.49`$、25 大件 $`0.51\text{–}0.72`$），总需求 36.477，LP 体积下界 $`L_{\mathrm{LP}} = 37`$ 台，Dósa 上界按 $`L_{\mathrm{LP}}`$ 算为 45.89 台：

| 一维装箱算法与到达顺序 | 占用节点数 | 浪费容量 | 碎片率 | 与 LP 下界比值 |
|---|---|---|---|---|
| FF / BF（随机到达） | 39 | 2.523 | 6.47% | 1.0541 |
| FF / BF（先小后大到达） | 48 | 11.523 | 24.01% | 1.2973 |
| FFD / BFD（降序排序） | 38 | 1.523 | 4.01% | 1.0270 |

FFD 仅用 38 台（距理论下界仅差 1 台，碎片率 4.01%），远优于在线先小后大到达的 48 台（24.01%）；同脚本亦验证 30 件紧致见证精确达成 $`\mathrm{OPT} = 9`$、$`\mathrm{FFD} = 11`$（比值严格 1.2222）。

二维实验构造 100 个 CPU+内存 Pod：40 个计算型（CPU $`0.45\text{–}0.49`$、内存 $`0.09\text{–}0.13`$）、40 个内存型（CPU $`0.09\text{–}0.13`$、内存 $`0.43\text{–}0.47`$）、20 个均衡型（各 $`0.28\text{–}0.34`$）。总需求 CPU 29.43、内存 28.34，二维 LP 下界 $`L_{\mathrm{LP}} = 30`$ 台：

| 二维装箱策略 | 占用节点数 | 平均 CPU 利用率 | 平均内存利用率 | 平均碎片率 | 失衡度 $`\mathbb{E}|c-m|`$ |
|---|---|---|---|---|---|
| 2D FF（波次到达） | 46 | 64.0% | 61.6% | 37.2% | 0.580 |
| 2D FFD（按 CPU+MEM 降序） | 39 | 75.5% | 72.7% | 25.9% | 0.370 |
| 2D FF（随机到达） | 37 | 79.5% | 76.6% | 21.9% | 0.319 |
| 2D 向量互补（残余内积对齐） | 35 | 84.1% | 81.0% | 17.5% | 0.206 |

按标量和 CPU + MEM 排序（39 台）反而逊于随机到达（37 台），因为计算型 Pod 的标量和略大，排序把高 CPU 任务攒成连续波次，两两塞满 94% CPU 后剩 6% CPU，令最小的内存型 Pod（需 9% CPU）都插不进、搁浅近八成内存。

改用节点残余向量 $`(r_c, r_m)`$ 与任务向量 $`(c, m)`$ 的内积 $`r_c c + r_m m`$ 择优互补后，仅需 35 台（较波次 FF 省 11 台即 23.9%），碎片率压降至 17.5%，失衡度从 0.580 降至 0.206。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】TCP 演进：从 RFC 6298 EWMA、RFC 5681 AIMD 到 CUBIC 与 BBR

1988 年 Van Jacobson 提出慢启动、拥塞避免与 EWMA 往返时延估计以应对 1986 年起爆发的互联网拥塞崩溃 [[5]](https://ee.lbl.gov/papers/congavoid.pdf)，后固化为 IETF RFC 6298 [[4]](https://datatracker.ietf.org/doc/html/rfc6298)：发送端分别以 $`\alpha = 1/8`$ 更新 `SRTT`、以 $`\beta = 1/4`$ 更新 `RTTVAR`，按 `RTO = SRTT + max(G, 4 * RTTVAR)` 计算超时。

速率控制层上，IETF RFC 5681 的 TCP Reno 践行 Chiu-Jain 的 AIMD 规则（每 RTT 增约 1 `SMSS`，丢包退避 `ssthresh = max(FlightSize / 2, 2 * SMSS)`）[[6]](https://doi.org/10.1016/0169-7552%2889%2990019-6) [[7]](https://datatracker.ietf.org/doc/html/rfc5681)。进入高速长距离网络时代，IETF RFC 9438 标准化的 CUBIC（Linux、Windows 与 Apple 默认栈）改用三次函数探测窗口并将退避因子放宽至 $`b = 0.7`$，在高统计复用环境下换取更高吞吐效率 [[8]](https://datatracker.ietf.org/doc/html/rfc9438)。

Neal Cardwell 等人提出的 Google BBR（ACM Queue 2016）[[9]](https://research.google/pubs/bbr-congestion-based-congestion-control-2/) 更进一步指出大缓存时代「丢包即拥塞」会诱发秒级缓冲膨胀，转向模型化速率控制，持续估计瓶颈带宽与最小传播时延并据此控速（pacing）。

### 5.2 【公开案例】Kubernetes HPA 与 Google Autopilot：驯服带延迟弹性伸缩

Kubernetes Horizontal Pod Autoscaler（HPA）采用乘法比率控制律 [[10]](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)：

$$
\mathrm{desiredReplicas} = \left\lceil \mathrm{currentReplicas} \times \frac{\mathrm{currentMetricValue}}{\mathrm{desiredMetricValue}} \right\rceil
$$

为防止采集与冷启动延迟诱发反复横跳，HPA 引入两项非线性约束：默认 0.1 死区容忍（比值在 $`[0.9, 1.1]`$ 内不动作）与 300 秒缩容稳定窗（`stabilizationWindowSeconds`，缩容时取过去 5 分钟历史推荐副本数的滚动最大值），扩容敏捷而缩容平缓 [[10]](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)。

在超大规模集群上，Krzysztof Rzadca 等人发表的 Google Autopilot（EuroSys 2020）联合执行水平副本扩缩与垂直 CPU/内存配额调整，基于多尺度历史执行窗口与机器学习推荐器追踪负载周期包络，把作业平均资源闲置率（slack）从人工配置的 46% 降至 23%，并将严重受 OOM 影响的作业数量降至原来的十分之一 [[11]](https://research.google/pubs/autopilot-workload-autoscaling-at-google-scale/)。

### 5.3 【公开案例】Google Borg、Kubernetes Scheduler、Firmament 与 DRF：多维集群调度

Abhishek Verma 等人记录的 Google Borg（EuroSys 2015）管理单单元数万台机器，综合准入控制、多维装箱评分、基于历史用量的超卖与隔离以提升集群利用率 [[17]](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/)。开源 Kubernetes kube-scheduler 将单 Pod 调度拆为 Filtering（如 `PodFitsResources` 检查多维硬约束）与 Scoring（在打散均衡与紧凑装箱之间加权打分）两阶段 [[18]](https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/)。

为突破逐个贪心落盘的局部碎片，Ionel Gog 等人提出的 Firmament（USENIX OSDI 2016）把数据中心全局重调度建模为增量式最小费用最大流（MCMF，见 [MATH-24](./24-graph-theory-scheduling-and-network-flows.md)），在 12,500 台机器的 Google 轨迹上实现亚秒级调度，比前代 Quincy 快 20 倍 [[19]](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog)。

而在多租户共享异构资源时，Ali Ghodsi 等人提出的 Dominant Resource Fairness（DRF，USENIX NSDI 2011）按每个租户占比最高的主导资源维度执行最大最小公平分配，兼顾帕累托最优与防策略谎报 [[20]](https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types)。

### 5.4 【示意】大模型在线推理集群的监控、弹性与多维调度协同架构

以下为按机制构造的示意算例。设某 8 卡 GPU 推理集群承载潮汐对话流量，同时运行短上下文高并发问答（算力密集、显存占比低）与长上下文文档摘要（KV Cache 显存密集、算力占比中）两类副本：

- **监控与周期分离（DFT + EWMA）**：对 14 天小时级 Token 吞吐跑 DFT 剥离 24h 与 168h 主周期，异常告警建在残差鲁棒 $`Z`$ 分数上；看板 TTFT 延迟可配轻度 EWMA（$`\alpha = 0.20`$），但严禁把重度滤波（$`\alpha = 0.05`$）信号送进扩缩环。
- **带延迟弹性与租户限流（PID + 抗饱和 + AIMD）**：权重加载使新副本冷启动达 3–4 个控制周期（$`d = 4`$），须采用延迟匹配低增益加微分阻尼（保 $`\mathrm{PM} > 45^\circ`$）、条件积分钳位与 300 秒缩容稳定窗。
  - 配额触顶期间，入口对多租户并发配额切换为 AIMD 自适应限流，保证公平退避。
- **多维装箱治理（LP 下界 + 向量内积互补）**：每日先算算力与显存二维 LP 下界 $`\max(\lceil \sum g_i \rceil, \lceil \sum v_i \rceil)`$ 标定理论最小卡数。
  - 调度打分弃用标量和排序，按节点残余 (算力, 显存) 向量内积把短上下文与长上下文副本自动混部互补，碎片超 15% 时低频触发全局重调度。

![按延迟、多流竞争与维度选型，避开抖动与碎片陷阱](assets/26-feedback-control-timeseries-and-scheduling/fig-06.svg)

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### Q1：把指标先做重度 EWMA 平滑再喂给自动扩缩容，会让控制更稳吗？

往往适得其反。EWMA 自身在角频率 $`\omega`$ 处贡献相位滞后 $`\arctan\frac{(1-\alpha)\sin\omega}{1-(1-\alpha)\cos\omega}`$，$`\alpha = 0.05`$ 等效于往闭环里额外塞入十几个周期的延迟，极易把原本为正的相位裕度拖成负值。工程上应坚持「展示与控制分流」：给人看的面板可用小 $`\alpha`$ 滤噪，送进控制环的信号应用短窗配合死区与缩容稳定窗。

### Q2：Kubernetes HPA 为什么采用比率公式加稳定窗，而不暴露 $`K_p, K_i, K_d`$ 旋钮？

一方面，微服务吞吐对副本数近似乘性线性，比率公式 $`N_{\mathrm{new}} = N \cdot (u / u^*)`$ 在零延迟下自带尺度不变性，无论 2 个还是 2,000 个副本都无需重整定增益；另一方面，真实业务冷启动延迟与噪声差异巨大，用「0.1 死区 + 300 秒缩容滚动最大值」这类非线性防抖机制，以少量缩容空闲成本换取跨业务开箱即稳的防抖能力 [[10]](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)。

### Q3：Chiu-Jain 定理中 $`b = 0.5`$ 收敛更快，为何 CUBIC 反而选 $`b = 0.7`$？

定理 3 假设多流同步感知拥塞，减小 $`b`$ 会同步压低平均链路利用率 $`(1+b)/2`$。在高速长距离管道中退避一半代价高昂；RFC 9438 指出广域网高统计复用令各流丢包更趋异步，将 $`b`$ 放宽至 0.7 能在维持同 RTT 公平收敛的同时显著提升吞吐 [[8]](https://datatracker.ietf.org/doc/html/rfc9438)。应用定理前务必复核其同步反馈前提。

### Q4：对监控序列直接跑 DFT，为什么真实周期旁有时拖出一排假峰？

DFT 默认将有限长 $`N`$ 样本周期延拓。若窗口恰好是业务主周期的整数倍（如 336h = 14 天），能量精确落于整数频点 $`k = 2, 14`$；若取 300h（12.5 天），首尾拼接产生断层，能量向邻近频点泼溅形成频谱泄漏 [[12]](https://ccrma.stanford.edu/~jos/mdft/)。修复时优先把窗口对齐到最大周期整数倍，无法对齐则在 DFT 前乘 Hann 等平滑窗函数，或采用 STL 季节分解 [[3]](https://otexts.com/fpp3/)。

### Q5：线上 Pod 实时逐个到达，不能等齐再跑离线 FFD，FFD 与 11/9 界还有何价值？

有三项直接价值：其一，训练任务、定时扩缩与蓝绿发布天然以批次到达，队列可在几十毫秒窗内降序或向量互补批量落盘；其二，在线碎片累积后可周期运行重调度器（如 Firmament [[19]](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog)）按离线近似或最小费用流平滑归并。

其三，LP 下界与 FFD 共同充当标尺——若现网节点数已紧贴 FFD（如 38 vs 37），继续打磨调度启发式收益甚微，应转向规格标准化或超卖治理。

### 工程师上线自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | EWMA 口径 | 是否由半衰期 $`\ln(0.5)/\ln(1-\alpha)`$ 与 $`t_{90}`$ 反推 $`\alpha`$，且与控制环分流 | 故障发生 30 分钟后平滑曲线才爬过半 |
| 2 | 端到端延迟 | 是否实测「采集 + 聚合 + 滤波 + 拉镜像 + 就绪」总延迟 $`d`$ 并核算 PM | 零延迟压测稳定，线上冷启动慢即剧烈震荡 |
| 3 | 静差与抗饱和 | 阶跃负载下是否有消差机制，配额封顶时是否开启条件积分钳位 | 洪峰退去半小时副本数仍卡在 `maxReplicas` |
| 4 | 非对称防抖 | 弹性扩缩是否配置死区容忍与缩容稳定窗 | 水位绕目标抖 2%，Pod 每分钟反复重建 |
| 5 | 分布式公平 | 多租户共享瓶颈限流是否遵循 AIMD，而非误用 AIAD/MIMD | 先进入的大流长期霸占配额，新流持续饿死 |
| 6 | DFT 窗与采样 | 分析窗口是否为最大周期整数倍，采样率是否超过最高关注频率两倍 | 频谱大面积旁瓣泄漏，或定时任务混叠出假峰 |
| 7 | 装箱下界标定 | 评判集群碎片前是否先算出各维 LP 体积下界 $`\max_r \lceil \sum s_{i,r} \rceil`$ | 忽略大规格不可切分边界，盲目追 95% 利用率 |
| 8 | 多维向量互补 | CPU/内存/GPU 联合调度是否按残余向量内积或主导资源对齐 | CPU 达 85% 时物理内存或显存长期闲置过半 |

---

## 延伸阅读

- **从稳态排队到动态闭环**：[MATH-21｜日常系统与算法工程｜排队论与系统性能数学：利特尔法则、M/M/c、可扩展定律与限流](./21-queueing-theory-and-performance.md) 给出了代理延迟背后的 M/M/1 极限与令牌桶确定性边界。
- **从贪心装箱到全局流调度**：[MATH-24｜日常系统与算法工程｜图论、依赖调度与网络流：拓扑排序、最短路、最小割与二分图匹配](./24-graph-theory-scheduling-and-network-flows.md) 详述了 Firmament 所依赖的最小费用最大流定理。
- **跨卷对照（凸对偶与序贯决策）**：进入下一卷 [MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) 及后续 [MATH-08](./08-convex-optimization-duality-and-curvature.md)、[MATH-17](./17-mdp-bellman-equations-and-dp.md)，LP 松弛将延伸为一般凸对偶与 KKT，确定性闭环控制则将在随机马尔可夫环境中演进为最优控制与强化学习。

---

## 参考文献

[1] Karl J. Åström and Richard M. Murray. Feedback Systems: An Introduction for Scientists and Engineers, 2nd ed. (2021) [https://fbswiki.org/wiki/index.php/Main_Page](https://fbswiki.org/wiki/index.php/Main_Page)

[2] NIST/SEMATECH. e-Handbook of Statistical Methods: 6.3.2.4 EWMA Control Charts (2012) [https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)

[3] Rob J. Hyndman and George Athanasopoulos. Forecasting: Principles and Practice, 3rd ed. (2021) [https://otexts.com/fpp3/](https://otexts.com/fpp3/)

[4] Vern Paxson, Mark Allman, Jerry Chu, and Matt Sargent. Computing TCP's Retransmission Timer, IETF RFC 6298 (2011) [https://datatracker.ietf.org/doc/html/rfc6298](https://datatracker.ietf.org/doc/html/rfc6298)

[5] Van Jacobson. Congestion Avoidance and Control (1988) [https://ee.lbl.gov/papers/congavoid.pdf](https://ee.lbl.gov/papers/congavoid.pdf)

[6] Dah-Ming Chiu and Raj Jain. Analysis of the Increase and Decrease Algorithms for Congestion Avoidance in Computer Networks (1989) [https://doi.org/10.1016/0169-7552%2889%2990019-6](https://doi.org/10.1016/0169-7552%2889%2990019-6)

[7] Mark Allman, Vern Paxson, and Ethan Blanton. TCP Congestion Control, IETF RFC 5681 (2009) [https://datatracker.ietf.org/doc/html/rfc5681](https://datatracker.ietf.org/doc/html/rfc5681)

[8] Lisong Xu, Sangtae Ha, Injong Rhee, Vidhi Goel, and Lars Eggert. CUBIC for Fast and Long-Distance Networks, IETF RFC 9438 (2023) [https://datatracker.ietf.org/doc/html/rfc9438](https://datatracker.ietf.org/doc/html/rfc9438)

[9] Neal Cardwell, Yuchung Cheng, C. Stephen Gunn, Soheil Hassas Yeganeh, and Van Jacobson. BBR: Congestion-Based Congestion Control (2016) [https://research.google/pubs/bbr-congestion-based-congestion-control-2/](https://research.google/pubs/bbr-congestion-based-congestion-control-2/)

[10] Kubernetes Documentation. Horizontal Pod Autoscaling (2026) [https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)

[11] Krzysztof Rzadca, Paweł Findeisen, Jacek Świderski, Przemyslaw Zych, Przemyslaw Broniek, Jarek Kusmierek, Paweł Krzysztof Nowak, Beata Strack, Piotr Witusowski, Steven Hand, and John Wilkes. Autopilot: Workload Autoscaling at Google Scale (2020) [https://research.google/pubs/autopilot-workload-autoscaling-at-google-scale/](https://research.google/pubs/autopilot-workload-autoscaling-at-google-scale/)

[12] Julius O. Smith III. Mathematics of the Discrete Fourier Transform (DFT) with Audio Applications, 2nd ed. (2007) [https://ccrma.stanford.edu/~jos/mdft/](https://ccrma.stanford.edu/~jos/mdft/)

[13] Alan V. Oppenheim. Digital Signal Processing, MIT OpenCourseWare RES.6-008 (2011) [https://ocw.mit.edu/courses/res-6-008-digital-signal-processing-spring-2011/](https://ocw.mit.edu/courses/res-6-008-digital-signal-processing-spring-2011/)

[14] Stephen Boyd and Lieven Vandenberghe. Convex Optimization (2004) [https://web.stanford.edu/~boyd/cvxbook/](https://web.stanford.edu/~boyd/cvxbook/)

[15] David P. Williamson and David B. Shmoys. The Design of Approximation Algorithms (2011) [https://www.designofapproxalgs.com/](https://www.designofapproxalgs.com/)

[16] György Dósa, Rongheng Li, Xin Han, and Zsolt Tuza. Tight absolute bound for First Fit Decreasing bin-packing: FFD(L) <= 11/9 OPT(L) + 6/9 (2013) [https://doi.org/10.1016/j.tcs.2013.09.007](https://doi.org/10.1016/j.tcs.2013.09.007)

[17] Abhishek Verma, Luis Pedrosa, Madhukar Korupolu, David Oppenheimer, Eric Tune, and John Wilkes. Large-scale cluster management at Google with Borg (2015) [https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/)

[18] Kubernetes Documentation. Kubernetes Scheduler (2026) [https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/](https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/)

[19] Ionel Gog, Malte Schwarzkopf, Adam Gleave, Robert N. M. Watson, and Steven Hand. Firmament: Fast, Centralized Cluster Scheduling at Scale (2016) [https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog)

[20] Ali Ghodsi, Matei Zaharia, Benjamin Hindman, Andy Konwinski, Scott Shenker, and Ion Stoica. Dominant Resource Fairness: Fair Allocation of Multiple Resource Types (2011) [https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types](https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types)

---

上一篇：[MATH-25｜日常系统与算法工程｜数论、有限域与密码学纠删码：同余、RSA/ECC、CRC32 与 Reed-Solomon](./25-number-theory-finite-fields-and-coding.md) · [目录](./README.md) · 下一篇：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md)
