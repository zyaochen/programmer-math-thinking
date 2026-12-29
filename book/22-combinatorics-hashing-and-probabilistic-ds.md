# MATH-22｜日常系统与算法工程｜组合计数、哈希与概率数据结构：生日悖论、Bloom Filter 与 HyperLogLog

> **一句话**：哈希把高维键空间映射成近似均匀的离散随机变量，生日悖论划定了“无碰撞”的平方根红线；当数据规模越过内存精确索引的边界，Bloom Filter、Count-Min Sketch、HyperLogLog 与一致性哈希便用可控的单边误报、尾部越界或方差界，将 $`O(N)`$ 空间与全量迁移代价压至常数或对数级。
>
> 🎯 **这篇解决什么问题**：
> - 为什么 32 位哈希拥有 42.9 亿个槽位，写入不到 8 万条记录就有一半概率碰撞，6 位 Base62 短链跑不到 30 万条也会撞码；
> - 为什么把 Bloom Filter 的哈希函数个数 $`k`$ 从 7 增大到 14，误报率反而翻倍上升，以及经典假阳性公式为何严格低估真实误报率；
> - 为什么 Count-Min Sketch 在 Zipf 偏斜流量下跨行取 min 能将平均误差压低二十余倍，而跨行取均值却几乎无效；
> - 为什么 Redis HyperLogLog 仅用 12 KiB 就能以 0.81% 标准误估算亿级基数，且必须用调和平均抑制离群桶；
> - 为什么 16 台物理机直接挂一致性哈希环时最忙节点扛走 3.26 倍均值流量，而挂 100 枚虚拟节点就能把变异系数压到 10% 以下。
>
> 阅读路径与实证说明：第 1 章以三个工程直觉错位引出组合计数与随机哈希主线；第 2–3 章形式化全域哈希与四类结构，完整推导五条核心定理；第 4 章用纯 Python 标准库给出六组复算；第 5–6 章剖析四个公开案例、一个示意算例与五组高频 Q&A。所有数值均经脚本复算，文中公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（平方根碰撞律）**：大小为 $`M`$ 的均匀空间中，样本数达 $`n \approx \sqrt{2M\ln 2} \approx 1.1774\sqrt{M}`$ 时碰撞概率即过半；风险由配对数 $`\binom{n}{2}`$ 主导，位宽加倍才能令安全承载量指数跃升 [[1]](https://www-cs-faculty.stanford.edu/~knuth/gkp.html) [[2]](https://doi.org/10.1017/CBO9780511813603)。
- **结论 2（全域哈希抗对抗）**：任何固定公开哈希都存在把全部键撞入单桶的对抗输入；从 Carter-Wegman 全域哈希族随机抽参，可对任意不同键保证 $`\mathbb{P}(h(x)=h(y)) \le 1/m`$ [[3]](https://doi.org/10.1016/0022-0000%2879%2990044-8)。
- **结论 3（Bloom 极值与下界）**：最优哈希数 $`k^* = (m/n)\ln 2`$ 恰好使位数组置位率等于 50%（单比特熵达 1 bit 最大值），但仍比信息论下界 $`\log_2(1/p)`$ 多占 $`1/\ln 2 \approx 1.4427`$ 倍空间 [[4]](https://www.eecs.harvard.edu/~michaelm/NEWWORK/postscripts/BloomFilterSurvey.pdf)，且经典近似严格低估真实假阳性率 [[6]](https://doi.org/10.1016/j.ipl.2008.05.018)。
- **结论 4（取 min 与调和平均）**：Count-Min Sketch 利用非负流单边高估特性，以 $`d = \lceil \ln(1/\delta) \rceil`$ 行把单行 Markov 失效率 $`1/e`$ 压至 $`e^{-d} \le \delta`$ [[8]](https://doi.org/10.1016/j.jalgor.2003.12.001)；HyperLogLog 以 $`m`$ 桶前导零最大值的调和平均阻断单桶离群爆炸，达成 $`1.04/\sqrt{m}`$ 相对标准误 [[9]](https://doi.org/10.46298/dmtcs.3545)。
- **结论 5（虚拟节点方差律）**：一致性哈希环将扩容键迁移从模哈希的 $`(K-1)/K`$ 压至 $`1/K`$ [[11]](https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf)；每节点部署 $`V`$ 枚虚拟节点 [[12]](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf)，在独立均匀落环模型下对应 $`V`$ 段 Dirichlet 弧长求和，可将负载变异系数精确压低至 $`\sqrt{(1-1/K)/(V(1+1/(KV)))} \approx 1/\sqrt{V}`$。

本篇位于「日常系统与算法工程」卷，紧接 [MATH-21](./21-queueing-theory-and-performance.md) 的排队延迟建模，讨论数据规模超出内存精确存储时的空间与分布边界。篇中的 Markov 不等式与重尾离群行为呼应 [MATH-05](./05-probability-bayes-and-heavy-tails.md)，位阵最大熵与 $`\log_2(1/p)`$ 下界承接 [MATH-06](./06-information-theory-entropy-and-kl.md)，而本篇的“空间-误差权衡”将在下一章 [MATH-23](./23-complexity-recurrences-and-amortized-analysis.md) 延伸为 B+Tree 与 LSM-Tree 的读写放大权衡。

![四类概率结构与哈希路由核心权衡：用可控误差换常数空间](assets/22-combinatorics-hashing-and-probabilistic-ds/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 碰撞、内存与分片偏斜为何反直觉 | 鸽巢原理、配对增长、离群放大 | 短链撞码、UV 爆内存、分片热点 |
| 第 2 章 | 如何统一形式化全域哈希与四类结构 | 球入箱、Stirling 数、全域哈希、圆环划分 | UUIDv4/v7、双哈希、草图矩阵、虚拟节点 |
| 第 3 章 | 误差上界、最优参数与方差界如何推导 | 泰勒不等式、极值微积分、Jensen、Markov、Beta | 生日阈值、Bloom $`k^*`$、CMS/HLL 界、CV 公式 |
| 第 4 章 | 六组机制的精确数值边界与实测如何 | 纯标准库仿真、Zipf 流、64 位 SHA-256 | 32/64/122 位阈值、Bose 差值、调和抗离群 |
| 第 5 章 | 大规模系统与前沿 AI 如何落地这些定理 | 差分碰撞、SSTable 过滤、12 KiB 计数、MinHash | SHA-1、Bigtable、Redis HLL、Dynamo、LLM 去重 |
| 第 6 章 | 五类高频直觉误区与上线评审查什么 | 独立性偏置、单边误差、并半格、容斥抵消 | 五组 Q&A 与八项上线自检表 |

---

## 第 1 章 · 动机与直觉：为什么工程直觉在碰撞、计数与分片上频频失灵

### 1.1 动机算例一：42.9 亿槽位为何不到 8 万条就碰撞

用 32 位哈希生成业务短码时，直觉常按线性占用率估算：空间有 $`2^{32} \approx 4.29 \times 10^9`$ 个值，写入 10 万条仅占 0.0023%，看似安全。实际上写入 77,163 条随机记录碰撞率就过半，写入 2,932 条时已达 0.1%。7 位十六进制 Git 短哈希有 $`2^{28}`$ 个槽位，约 19,291 个对象碰撞率即过半。错觉源于把单键碰撞的 $`1/M`$ 误当成任意两键碰撞的概率；后者对应 $`\binom{n}{2} = n(n-1)/2`$ 组无序配对，临界尺度由 $`M`$ 坍缩为 $`\sqrt{M}`$。

### 1.2 动机算例二：亿级去重内存墙与“越加哈希越易误报”

统计一亿独立用户（UV）时，仅 64 位原始 ID 就需 800 MB，算上哈希表开销动辄数 GB。转向概率结构仍有两类典型误区：每键 10 bit 的 Bloom Filter 把哈希数 $`k`$ 从 7 增至 14，误报率反从 0.82% 升至 1.90%；把分桶基数估计里的前导零值 $`2^R`$ 直接做算术平均，单桶偶然出现 28 个前导零便能让整体估数放大 336 倍。

### 1.3 动机算例三：16 台物理机挂上哈希环，最忙节点为何扛三倍流量

传统 `hash(key) % K` 扩容一台机器会让九成以上缓存失效，但直接把 16 台物理机各映射为一致性哈希环上的 1 个点，最忙节点往往分走 3 倍以上流量、最闲节点不足一成。随机落在圆周上的 $`K`$ 个点切出的弧长近似指数分布，标准差接近均值；必须为每台物理机部署 $`V`$ 枚虚拟节点，借助独立弧长求和将变异系数按 $`1/\sqrt{V}`$ 压平。

---

## 第 2 章 · 形式化定义与组合/概率视角：计数、全域哈希与四类结构

### 2.1 组合计数、鸽巢原理与球入箱模型

记键全集为 $`\mathcal{U}`$，哈希值域为大小 $`M`$ 的离散集合 $`\{0, 1, \dots, M-1\}`$。全章依赖两条基本组合工具：

- **鸽巢原理**：把 $`n`$ 个元素映射到 $`m`$ 个槽位且 $`n > m`$ 时，必有至少一槽容纳不少于 $`\lceil n/m \rceil`$ 个元素。它直接锁死确定性无损表示的位宽下界：区分 $`N`$ 种状态至少需 $`\lceil \log_2 N \rceil`$ 比特。
- **球入箱与第二类 Stirling 数**：将 $`n`$ 个可区分球独立均匀投入 $`m`$ 个箱子，共有 $`m^n`$ 种等可能结果，其中恰好 $`j`$ 个箱子非空的方案数为

$$
N(n, m, j) = \binom{m}{j}\, j!\, S(n, j)
$$

其中第二类 Stirling 数 $`S(n, j)`$ 表示将 $`n`$ 个元素划分为 $`j`$ 个非空无序子集的方案数，满足递推 $`S(n, j) = j\,S(n-1, j) + S(n-1, j-1)`$（$`S(0,0)=1`$）[[1]](https://www-cs-faculty.stanford.edu/~knuth/gkp.html)。当 $`j = n`$ 时退化为下降阶乘 $`m^{\underline{n}} = m(m-1)\cdots(m-n+1)`$，即无碰撞方案数；一般情形的 $`N(n, m, j)`$ 将在第 3 章给出 Bloom Filter 的精确假阳性率。

### 2.2 全域哈希族与双重哈希约简

若哈希函数 $`h`$ 固定公开，按鸽巢原理，只要 $`\lvert \mathcal{U} \rvert > m(n-1)`$，攻击者总能挑出 $`n`$ 个键全部撞进同一槽位（Hash Flooding），结构化键（如对齐指针或等差主键）也会在取模下自发退化。Carter 与 Wegman（1979）提出全域哈希族（Universal Hash Family）[[3]](https://doi.org/10.1016/0022-0000%2879%2990044-8)：若从函数族 $`\mathcal{H}`$ 均匀随机抽取 $`h`$，对任意 $`x \ne y \in \mathcal{U}`$ 均满足

$$
\mathbb{P}_{h \sim \mathcal{H}}\bigl[h(x) = h(y)\bigr] \le \frac{1}{m}
$$

则碰撞上界完全由初始化私钥决定，与输入分布无关。经典构造取素数 $`p > \max \mathcal{U}`$，随机抽取 $`a \in \{1, \dots, p-1\}`$ 与 $`b \in \{0, \dots, p-1\}`$：

$$
h_{a,b}(x) = \bigl((ax + b) \bmod p\bigr) \bmod m
$$

由于 $`\mathbb{Z}_p`$ 为有限域，对任意 $`x \ne y \pmod p`$，$`(a,b) \mapsto ((ax+b)\bmod p,\,(ay+b)\bmod p)`$ 是到全部 $`p(p-1)`$ 对互异有序数对的双射。记模 $`m`$ 同余类大小 $`c_r \in \{\lfloor p/m \rfloor, \lceil p/m \rceil\}`$，精确碰撞率为

$$
\mathbb{P}_{a,b}\bigl[h_{a,b}(x) = h_{a,b}(y)\bigr] = \frac{1}{p(p-1)} \sum_{r=0}^{m-1} c_r(c_r - 1) \le \frac{1}{m}
$$

当过滤器需要 $`k`$ 个哈希函数时，Kirsch 与 Mitzenmacher（2005）证明只需两个独立基础哈希 $`h_1, h_2`$，通过线性组合 $`g_j(x) = (h_1(x) + j\, h_2(x)) \bmod m`$（$`j = 0, \dots, k-1`$）即可达到与 $`k`$ 个独立哈希相同的渐近假阳性率 [[5]](https://www.eecs.harvard.edu/~michaelm/postscripts/tr-02-05.pdf)。工程上一次 128 位哈希切分为两个 64 位整数即可派生全部探针。

### 2.3 四类核心结构的统一形式化载体

- **Bloom Filter（布尔位向量）**：维护向量 $`\mathbf{b} \in \{0,1\}^m`$ 与 $`k`$ 个哈希 $`h_1,\dots,h_k`$ [[4]](https://www.eecs.harvard.edu/~michaelm/NEWWORK/postscripts/BloomFilterSurvey.pdf)。插入置位 $`b_{h_j(x)} \leftarrow 1`$；查询返回合取 $`\bigwedge_{j=1}^k b_{h_j(q)}`$。成员必返回真（零假阴性），非成员可能假阳性；同规格并集即按位或 $`\mathbf{b}_A \lor \mathbf{b}_B`$，构成 [MATH-01](./01-discrete-logic-and-invariants.md) 的并半格。
- **Count-Min Sketch（线性投影整数矩阵）**：维护矩阵 $`\mathbf{C} \in \mathbb{Z}_{\ge 0}^{d \times w}`$，每行配备独立全域哈希 $`h_r : \mathcal{U} \to \{0,\dots,w-1\}`$ [[8]](https://doi.org/10.1016/j.jalgor.2003.12.001)。对非负流事件 $`(x_t, c_t)`$ 累加 $`C_{r, h_r(x_t)} \leftarrow C_{r, h_r(x_t)} + c_t`$；查询输出跨行最小值 $`\hat{f}(x) = \min_{1 \le r \le d} C_{r, h_r(x)}`$。若将第 $`r`$ 行哈希写成稀疏指示矩阵 $`\mathbf{H}_r \in \{0,1\}^{w \times \lvert \mathcal{U} \rvert}`$，则 $`\mathbf{C}_{r,:}^\top = \mathbf{H}_r \mathbf{f}`$，跨节点合并只需矩阵逐格相加。
- **HyperLogLog（几何极值寄存器向量）**：维护 $`m = 2^p`$ 个短整型寄存器 $`\mathbf{M} = (M_0,\dots,M_{m-1})`$ [[9]](https://doi.org/10.46298/dmtcs.3545)。对 64 位均匀哈希 $`h(x)`$ [[10]](https://research.google/pubs/hyperloglog-in-practice-algorithmic-engineering-of-a-state-of-the-art-cardinality-estimation-algorithm/)，取高 $`p`$ 位定桶号 $`j`$，在低 $`64-p`$ 位上计算首个 `1` 的位置 $`\rho(w)`$（1 起计，即前导零数加 1），更新 $`M_j \leftarrow \max(M_j, \rho(w))`$，最终以调和平均输出：

$$
\hat{E} = \alpha_m \, m^2 \left( \sum_{j=0}^{m-1} 2^{-M_j} \right)^{-1}
$$

跨节点并集逐桶取 $`\max(M_j^A, M_j^B)`$，同样满足并半格三律。
- **一致性哈希环（圆周顺序统计量划分）**：将哈希值域归一化至单位圆周 $`[0, 1)`$，$`K`$ 台物理机各派生 $`V`$ 枚虚拟节点，形成 $`N = KV`$ 个排序分割点 $`0 \le u_{(1)} \le \dots \le u_{(N)} < 1`$ [[11]](https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf)。键 $`x`$ 顺时针落入首个不小于 $`h(x)`$ 的虚拟节点（末尾回绕），物理节点 $`i`$ 的键空间份额 $`S_i`$ 即其名下 $`V`$ 段逆时针相邻弧长之和。

---

## 第 3 章 · 收敛性、误差界与核心定理推导

### 3.1 定理一：生日悖论的精确界与平方根缩放律

定理 1（生日碰撞界与普适曲线）：从大小为 $`M`$ 的值域独立均匀抽取 $`n`$ 个样本（$`1 \le n \le M`$），至少发生一次碰撞的概率满足

$$
p(n, M) = 1 - \prod_{i=0}^{n-1}\left(1 - \frac{i}{M}\right) \ge 1 - \exp\!\left(-\frac{n(n-1)}{2M}\right)
$$

令 $`x = n/\sqrt{M}`$，当 $`n = o(M^{2/3})`$ 时，碰撞概率收敛于普适曲线 $`p(x) \approx 1 - e^{-x^2/2}`$。

推导：第 $`i`$ 次抽取避开前 $`i`$ 个互异值的概率为 $`1 - i/M`$，连乘即得精确无碰撞率。由初等不等式 $`1 - t \le e^{-t}`$（对一切实数 $`t`$ 成立），逐项放缩得

$$
\prod_{i=0}^{n-1}\left(1 - \frac{i}{M}\right) \le \exp\!\left(-\frac{1}{M}\sum_{i=0}^{n-1} i\right) = \exp\!\left(-\frac{n(n-1)}{2M}\right)
$$

取补集即得上述下界——**指数近似恒为真实碰撞概率的下界**，不会高估风险。对 $`\ln(1 - i/M)`$ 二阶展开余项为 $`-n^3/(6M^2)`$，故只要 $`n \ll M^{2/3}`$ 误差极小。反解目标碰撞概率 $`p`$ 得速算阈值：

$$
n(p, M) \approx \sqrt{2M\ln\frac{1}{1-p}}
$$

在 $`p = 0.5`$ 处系数为 $`\sqrt{2\ln 2} \approx 1.1774`$；在 $`p \ll 1`$ 时进一步化简为 $`n \approx \sqrt{2pM}`$。图 2 显示 $`M=365`$ 精确解与 $`M=65536`$ 蒙特卡洛仿真在 $`x = n/\sqrt{M}`$ 坐标下完美坍缩到同一条 S 曲线。

![生日碰撞沿 √M 尺度陡升，n = 1.18√M 即过半](assets/22-combinatorics-hashing-and-probabilistic-ds/fig-02.svg)

### 3.2 定理二：Bloom Filter 最优 $`k^*`$、信息论下界与 Bose 精确纠偏

定理 2（Bloom 极值、1.44 倍空间系数与经典公式下界性）：向 $`m`$ 位 Bloom Filter 插入 $`n`$ 个元素并使用 $`k`$ 个独立哈希函数时：

1. 在经典近似 $`p_{\text{classic}}(k) = (1 - e^{-kn/m})^k`$ 下，最优哈希个数为 $`k^* = \frac{m}{n}\ln 2 \approx 0.6931\,\frac{m}{n}`$，此时位阵置位率为 50%，最小假阳性率为 $`p^* = 2^{-k^*} \approx 0.6185^{m/n}`$。
2. 达到目标假阳性率 $`p`$ 所需最小位宽为 $`m = -\frac{n\ln p}{(\ln 2)^2} = \frac{1}{\ln 2}\,n\log_2(1/p) \approx 1.4427\,n\log_2(1/p)`$，比信息论下界多 $`1/\ln 2`$ 倍 [[4]](https://www.eecs.harvard.edu/~michaelm/NEWWORK/postscripts/BloomFilterSurvey.pdf)。
3. 真实假阳性率 $`p_{\text{exact}}`$ 对所有 $`k \ge 2, n \ge 1, m \ge 2`$ 严格大于独立近似 $`p_{\text{indep}} = (1 - (1-1/m)^{kn})^k`$ [[6]](https://doi.org/10.1016/j.ipl.2008.05.018)。

推导（极值与信息论下界）：插入 $`n`$ 键执行 $`kn`$ 次置位后，单比特仍为 0 的概率近似为 $`q = e^{-kn/m}`$。代换 $`k = -\frac{m}{n}\ln q`$ 得

$$
p_{\text{classic}}(q) = (1 - q)^k = \exp\!\left(-\frac{m}{n}\,(\ln q)\ln(1 - q)\right)
$$

令 $`g(q) = -(\ln q)\ln(1-q)`$，求导 $`g'(q) = -\frac{\ln(1-q)}{q} + \frac{\ln q}{1-q} = 0`$ 由对称性唯一解得 $`q^* = 1/2`$，即位数组恰好半满时达到极小值，对应 $`k^* = (m/n)\ln 2`$。从 [MATH-06](./06-information-theory-entropy-and-kl.md) 看，单比特服从 $`\mathrm{Bernoulli}(1-q)`$，唯独在 $`q = 1/2`$ 时香农熵 $`H(q) = 1`$ bit 达到最大；$`k`$ 过小导致大量空闲 0，$`k`$ 过大把位阵填成一片 1，两者都折损信息密度。另一方面，任何用 $`m`$ 比特编码 $`n`$ 元子集且允许对全集放行至多 $`p(\lvert \mathcal{U} \rvert - n)`$ 个误报的静态结构，每个比特串至多覆盖 $`\binom{n + p(\lvert \mathcal{U} \rvert - n)}{n}`$ 个集合；按鸽巢原理，当 $`\lvert \mathcal{U} \rvert \gg n`$ 时必有

$$
m \ge \log_2 \frac{\binom{\lvert \mathcal{U} \rvert}{n}}{\binom{n + p(\lvert \mathcal{U} \rvert - n)}{n}} \approx n \log_2\frac{1}{p}
$$

多出的 44.27% 是为支持 $`O(k)`$ 无协调在线插入支付的代价；若改用基于指纹替换的 Cuckoo Filter [[7]](https://www.cs.cmu.edu/~dga/papers/cuckoo-conext2014.pdf)，在 $`p < 3\%`$ 时不仅支持删除，还能将空间压得更接近该下界。

推导（Bose 精确纠偏）：记 $`kn`$ 次置位后实际为 1 的总位数为随机变量 $`X`$。条件于 $`X = j`$，一次 $`k`$ 探针查询全部命中 1 的概率恰为 $`(j/m)^k`$，结合第 2.1 节的球入箱计数立得精确假阳性率 [[6]](https://doi.org/10.1016/j.ipl.2008.05.018)：

$$
p_{\text{exact}} = \mathbb{E}\!\left[\left(\frac{X}{m}\right)^k\right] = \frac{1}{m^{k(n+1)}} \sum_{j=1}^{\min(m, kn)} j^k\, j!\, \binom{m}{j} S(kn, j)
$$

而独立近似恰为 $`p_{\text{indep}} = (\mathbb{E}[X/m])^k`$。因为 $`k \ge 2`$ 时 $`\phi(u) = u^k`$ 为严格凸函数且 $`\mathrm{Var}(X) > 0`$，由 Jensen 不等式直接推出

$$
p_{\text{exact}} = \mathbb{E}\!\left[\left(\frac{X}{m}\right)^k\right] > \left(\mathbb{E}\!\left[\frac{X}{m}\right]\right)^k = p_{\text{indep}}
$$

这一推导干净利落地化解了“位间负相关为何反而抬高假阳性”的困惑：差值按 $`O(1/m)`$ 衰减，在小位宽过滤器中不可忽视。图 3 展示了不同 $`m/n`$ 下 FPR 随 $`k`$ 变化的 U 形谷底。

![Bloom 假阳性率呈 U 形，位数组半满时达最优 k*](assets/22-combinatorics-hashing-and-probabilistic-ds/fig-03.svg)

### 3.3 定理三：Count-Min Sketch 的 $`(\varepsilon, \delta)`$ 概率上界

定理 3（Count-Min Sketch 误差界）：对非负数据流（总权 $`N = \sum_i f_i`$），取 $`w = \lceil e/\varepsilon \rceil`$、$`d = \lceil \ln(1/\delta) \rceil`$ 及 $`d`$ 个独立全域哈希函数 [[8]](https://doi.org/10.1016/j.jalgor.2003.12.001)，任意键 $`i`$ 的估计 $`\hat{f}_i = \min_r C_{r, h_r(i)}`$ 满足：

$$
f_i \le \hat{f}_i, \qquad \mathbb{P}\bigl[\hat{f}_i - f_i > \varepsilon N\bigr] \le \delta
$$

推导：对固定行 $`r`$，令碰撞指示量 $`I_{r,i,j} = \mathbb{1}[h_r(i) = h_r(j)]`$，则该桶混入噪声 $`X_{r,i} = \sum_{j \ne i} I_{r,i,j} f_j \ge 0`$，由此 $`C_{r, h_r(i)} \ge f_i`$ 逐行成立，取 min 后仍保 $`\hat{f}_i \ge f_i`$。由全域哈希性 $`\mathbb{E}[I_{r,i,j}] \le 1/w`$ 与期望线性性得 $`\mathbb{E}[X_{r,i}] \le N/w`$。将非负随机变量 $`X_{r,i}`$ 代入 Markov 不等式：

$$
\mathbb{P}\bigl[X_{r,i} > \varepsilon N\bigr] \le \frac{\mathbb{E}[X_{r,i}]}{\varepsilon N} \le \frac{1}{\varepsilon w} \le \frac{1}{e}
$$

最小值超过 $`\varepsilon N`$ 当且仅当全部 $`d`$ 行同时超过 $`\varepsilon N`$；由行间独立性，联合概率至多 $`e^{-d} \le \delta`$。之所以取底数 $`e`$，是因为设单行系数 $`c > 1`$ 时总槽数 $`wd = \frac{\ln(1/\delta)}{\varepsilon}\cdot\frac{c}{\ln c}`$，求导得 $`c/\ln c`$ 在 $`c = e`$ 处取唯一极小值。图 4 用实测矩阵展示了跨行取 min 如何让冷键彻底避开热点碰撞。

![Count-Min Sketch 跨行取 min，让冷键避开热点碰撞](assets/22-combinatorics-hashing-and-probabilistic-ds/fig-04.svg)

### 3.4 定理四：HyperLogLog 几何极值、调和平均与 $`1.04/\sqrt{m}`$ 误差界

定理 4（HyperLogLog 渐近无偏性与标准误）：将 $`n`$ 个互异元素均匀分桶至 $`m = 2^p`$ 个寄存器并记录每桶前导零最大位置 $`M_j`$，调和平均估计 $`\hat{E} = \alpha_m m^2 (\sum_j 2^{-M_j})^{-1}`$ 在大基数区渐近无偏，相对标准误满足 [[9]](https://doi.org/10.46298/dmtcs.3545)：

$$
\mathrm{RSE}(\hat{E}) = \frac{\sqrt{\mathrm{Var}(\hat{E})}}{n} \approx \frac{\sqrt{3\ln 2 - 1}}{\sqrt{m}} \approx \frac{1.03896}{\sqrt{m}} \approx \frac{1.04}{\sqrt{m}}
$$

其中有限桶去偏常数为 $`\alpha_{16}=0.673,\; \alpha_{32}=0.697,\; \alpha_{64}=0.709`$，对 $`m \ge 128`$ 取 $`\alpha_m \approx 0.7213/(1 + 1.079/m)`$。

直觉与推导主干：单桶剩余比特串中首个 `1` 的位置 $`\rho`$ 服从几何分布 $`\mathbb{P}(\rho = k) = 2^{-k}`$；经历 $`n`$ 次独立抽取后，极值 $`M`$ 满足 $`\mathbb{P}(M \le k) = (1 - 2^{-k})^n \approx \exp(-n \cdot 2^{-k})`$，落在 $`\log_2 n`$ 附近。单桶方差过大，因此分流至 $`m`$ 个子流做随机平均。聚合 $`m`$ 个桶的 $`2^{M_j}`$ 时，三种均值表现迥异：算术平均会被单一偶然高前导零桶按 $`2^{M_j}`$ 指数级拉爆；几何平均（LogLog）压回对数尺度后 RSE 仍为 $`1.30/\sqrt{m}`$；调和平均先取倒数 $`2^{-M_j}`$ 再平均求倒数，把极端大值贡献压到接近 0，通过泊松化与 Mellin 变换将常数从 1.30 进一步压低至 $`\sqrt{3\ln 2 - 1} \approx 1.04`$。

内存上，Redis 取 $`p = 14`$（$`m = 16,384`$ 桶）配 64 位哈希，剩余 50 位最大极值 51 仅需 6 比特寄存器，寄存器本体固定占 $`16,384 \times 6 / 8 = 12,288`$ 字节（12 KiB，含 16 字节 `hllhdr` 头部共 12,304 字节）[[18]](https://github.com/redis/redis/blob/7.4.0/src/hyperloglog.c)，理论 RSE 为 0.8125%（官方文档口径 0.81% [[16]](https://redis.io/docs/latest/develop/data-types/probabilistic/hyperloglogs/)）。当 $`\hat{E} \le \frac{5}{2}m`$ 且空桶数 $`V > 0`$ 时，切换至球入箱反解的 Linear Counting $`\hat{E}_{\text{LC}} = m\ln(m/V)`$ 消除小基数正偏。图 5 刻画了误差随 $`p`$ 的衰减规律。

![HyperLogLog 误差按 1.04/√m 衰减，12 KiB 压至 0.81%](assets/22-combinatorics-hashing-and-probabilistic-ds/fig-05.svg)

### 3.5 定理五：一致性哈希环的键迁移率与虚拟节点 Dirichlet 方差界

定理 5（最小迁移与虚拟节点方差界）：单位圆周上有 $`K`$ 台物理节点、每台配备 $`V`$ 枚独立均匀虚拟节点（共 $`N = KV`$ 点）：

1. 新增第 $`K+1`$ 台节点时，键变更归属的期望比例严格为 $`\frac{1}{K+1}`$（模哈希在 $`\gcd(K, K+1)=1`$ 时迁移比例为 $`\frac{K}{K+1}`$）[[11]](https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf)。
2. 每台物理节点所辖弧长份额 $`S_i`$ 的均值与精确变异系数为：

$$
\mathbb{E}[S_i] = \frac{1}{K}, \qquad \mathrm{CV}(K, V) = \sqrt{\frac{1 - 1/K}{V\left(1 + \frac{1}{KV}\right)}} \approx \sqrt{\frac{1 - 1/K}{V}} \approx \frac{1}{\sqrt{V}}
$$

推导：第一条由对称性直接成立——随机键顺时针碰到的首个虚拟节点属于新节点的概率恰为 $`V/((K+1)V) = 1/(K+1)`$，其余键的映射全部保持不变。第二条源于顺序统计量：独立均匀撒在圆周上的 $`N`$ 个点将圆周切成的 $`N`$ 段弧长严格服从对称 Dirichlet 分布 $`\mathrm{Dir}(1,\dots,1)`$，任选 $`V`$ 段弧长之和 $`S_i`$ 精确服从 $`\mathrm{Beta}(V,\; N - V)`$。代入 Beta 分布方差

$$
\mathrm{Var}(S_i) = \frac{V(N - V)}{N^2(N + 1)} = \frac{1 - 1/K}{K^2 V\bigl(1 + 1/(KV)\bigr)}
$$

开方并除以 $`1/K`$ 即证毕。图 6 展示虚拟节点如何同步压低负载偏斜与扩容迁移半径。

![一致性哈希环配虚拟节点，将负载偏斜与扩容迁移双双压低](assets/22-combinatorics-hashing-and-probabilistic-ds/fig-06.svg)

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下六组实证全部基于纯 Python 标准库与固定随机种子复算，不依赖任何第三方数值包，正文数字与脚本输出逐位一致。

### 4.1 生日悖论精确解、蒙特卡洛仿真与工程 ID 安全阈值

```python
def birthday_exact(n: int, m: int) -> float:
    no_collision = 1.0
    for i in range(1, n):
        no_collision *= 1.0 - i / m
    return 1.0 - no_collision

def birthday_threshold(p: float, m: float) -> float:
    return math.sqrt(2.0 * m * (-math.log1p(-p)))
```

在 $`M = 365`$ 上，$`n = 23`$ 精确值为 0.507297、指数近似为 0.500002（绝对差 0.007295）；$`n = 50`$ 达 0.970374；$`n = 70`$ 达 0.999160。在 $`M = 65,536`$ 上每档运行 2,000 次蒙特卡洛试验：$`n = 256`$（$`x = 1.00`$）精确解 0.3927、实测 0.3970；$`n = 302`$（$`x = 1.18`$）精确解 0.5007、实测 0.4900；$`n = 512`$（$`x = 2.00`$）精确解 0.8648、实测 0.8665。

七类常见工程值域的碰撞安全阈值如下：

| 工程值域空间 | 空间 $`M`$ | $`p = 10^{-9}`$ | $`p = 10^{-6}`$ | $`p = 10^{-3}`$ | $`p = 0.5`$ |
|---|---|---|---|---|---|
| 7-hex Git 短哈希 | $`2^{28}`$ | 1 | 23 | 733 | 19,291 |
| 32 位哈希 / CRC32 | $`2^{32}`$ | 3 | 93 | 2,932 | 77,163 |
| 6 位 Base62 短链 | $`62^6`$ | 11 | 337 | 10,661 | 280,610 |
| 64 位随机 ID | $`2^{64}`$ | $`1.92 \times 10^5`$ | $`6.07 \times 10^6`$ | $`1.92 \times 10^8`$ | $`5.06 \times 10^9`$ |
| UUIDv7 同毫秒随机域 [[14]](https://www.rfc-editor.org/rfc/rfc9562) | $`2^{74}`$ | $`6.15 \times 10^6`$ | $`1.94 \times 10^8`$ | $`6.15 \times 10^9`$ | $`1.62 \times 10^{11}`$ |
| UUIDv4 随机空间 [[14]](https://www.rfc-editor.org/rfc/rfc9562) | $`2^{122}`$ | $`1.03 \times 10^{14}`$ | $`3.26 \times 10^{15}`$ | $`1.03 \times 10^{17}`$ | $`2.71 \times 10^{18}`$ |
| SHA-1 完整摘要 | $`2^{160}`$ | $`5.41 \times 10^{19}`$ | $`1.71 \times 10^{21}`$ | $`5.41 \times 10^{22}`$ | $`1.42 \times 10^{24}`$ |

64 位随机 ID 在 607 万条时碰撞率已达百万分之一、1.92 亿条达千分之一；要守住十亿分之一以下红线，全局随机需 122 位 UUIDv4，或采用 RFC 9562 的 UUIDv7 用 48 位毫秒时间戳隔离窗口，使 74 位随机域只扛单毫秒并发 [[14]](https://www.rfc-editor.org/rfc/rfc9562)。

### 4.2 全域哈希对抗结构化键

对 64 个等差对齐键 $`x_i = 64 i`$ 映入 $`m = 64`$ 桶：朴素取模 `x % 64` 令全部 64 键落入 0 号桶（最大桶负载 64）；Carter-Wegman 族在 $`p = 1009`$ 上对任意对抗键对精确碰撞率 0.014660（严格低于 $`1/64 = 0.015625`$），在 $`p = 10007`$ 上随机 500 组参数处理该 64 键后，平均最大桶负载降至 2.69。

### 4.3 Bloom Filter 谷底扫描与 Bose 精确纠偏

先以第二类 Stirling 数动态规划核算四组小过滤器的精确假阳性率：

| 参数 $`(m, n, k)`$ | 有限位宽近似 $`p_{\text{indep}}`$ | 经典近似 $`p_{\text{classic}}`$ | Bose 精确值 $`p_{\text{exact}}`$ | 差值 $`p_{\text{exact}} - p_{\text{indep}}`$ |
|---|---|---|---|---|
| $`(16, 2, 3)`$ | 0.033097 | 0.030579 | 0.035189 | +0.002092 |
| $`(32, 4, 3)`$ | 0.031798 | 0.030579 | 0.032879 | +0.001080 |
| $`(40, 4, 7)`$ | 0.008708 | 0.008194 | 0.010124 | +0.001415 |
| $`(64, 8, 5)`$ | 0.022301 | 0.021679 | 0.023416 | +0.001115 |

四组全部满足 $`p_{\text{exact}} > p_{\text{indep}} > p_{\text{classic}}`$；在 $`(40, 4, 7)`$ 上经典公式相对低估达 19%。再在 $`m = 20,000, n = 2,000`$（每键 10 bit）上以 Kirsch-Mitzenmacher 双哈希跑 50,000 次非成员查询：

| 哈希数 $`k`$ | 经典理论 FPR | 双哈希实测 FPR | 位阵置位率 | 趋势判断 |
|---|---|---|---|---|
| 1 | 9.516% | 9.780% | 9.56% | 门数过少 |
| 4 | 1.181% | 1.202% | 32.73% | 迅速逼近谷底 |
| 7 | 0.819% | 0.824% | 50.21% | 半满最优 $`k^*`$ |
| 10 | 1.019% | 0.948% | 62.87% | 误报开始回升 |
| 14 | 1.898% | 2.012% | 75.13% | 过满致误报翻倍 |
| 16 | 2.710% | 2.716% | 79.62% | 谷底的 3.3 倍 |

信息论对照显示：目标 $`p = 10^{-2}, 10^{-3}, 10^{-6}`$ 时，下界分别为 6.644、9.966、19.932 bit/键，Bloom 对应需 9.585、14.378、28.755 bit/键，比值恒为 1.4427。

### 4.4 Count-Min Sketch 在 Zipf 流上的表现

在 $`U = 5,000`$ 键、$`N = 100,000`$ 事件、指数 $`s = 1.2`$ 的 Zipf 流（榜首热点真值 21,423）上，取 $`\varepsilon = 0.002, \delta = 0.01`$ 得 $`w = 1,360, d = 5`$（容差 $`\varepsilon N = 200`$）：

| 聚合策略 | 低估键数 | 超过 $`\varepsilon N = 200`$ 比例 | 全键平均误差 | P99 误差 | 最坏单键误差 |
|---|---|---|---|---|---|
| 单行哈希（$`d=1`$） | 0 | 4.08% | 74.31 | 1,050 | 21,433 |
| 5 行取均值（Mean） | 0 | — | 72.89 | — | >4,280 |
| 5 行取最小（CMS） | 0 | 0.00% | 3.13 | 15.0 | 43.0 |

均值受期望线性性束缚，无法压低单边高估的期望；跨行取 min 将平均误差压缩 23.7 倍，且 5,000 键中越界率为 0.00%（远严于理论界 1%），前五热点的估计误差全部落在 0 到 9 之间。

### 4.5 HyperLogLog 精度与离群桶抗性

对 64 位哈希 HLL 在 $`n = 100,000`$ 上各跑 25 组独立种子：

| 精度位 $`p`$ | 桶数 $`m`$ | 6-bit 内存 | 理论 RSE | 25 轮实测 RMSE | 实测相对误差区间 |
|---|---|---|---|---|---|
| 6 | 64 | 48 B | 13.00% | 12.32% | -18.12% 至 +23.07% |
| 8 | 256 | 192 B | 6.50% | 7.16% | -14.01% 至 +18.47% |
| 10 | 1,024 | 768 B | 3.25% | 3.98% | -7.21% 至 +11.37% |
| 14（Redis） | 16,384 | 12 KiB | 0.8125% | — | 官方口径 0.81% [[16]](https://redis.io/docs/latest/develop/data-types/probabilistic/hyperloglogs/) |

单次测试 1,000,000 独立元素时，768 字节的 $`m = 1,024`$ HLL 估出 1,018,240（相对误差 +1.82%）。在 $`m = 256`$ 正常状态中向 0 号桶人为注入极端值 $`\rho = 28`$ 后：算术平均从 800,512 跳至 269,227,776（放大 336.32 倍）；几何平均从 94,921 移至 98,855（+4.15%）；调和平均仅从 98,170 移至 98,195（+0.025%），几乎完全免疫极端离群桶。

### 4.6 一致性哈希虚拟节点方差与迁移率

在 64 位环上对 $`K = 16`$ 物理节点做 100 轮随机环模拟：

| 虚拟节点数 $`V`$ | Dirichlet 理论 CV | 实测 RMS CV | 平均最忙倍率（max/mean） | 平均最闲倍率（min/mean） |
|---|---|---|---|---|
| 1 | 0.9393 | 0.9094 | 3.257× | 0.072× |
| 10 | 0.3052 | 0.3098 | 1.631× | 0.512× |
| 50 | 0.1368 | 0.1383 | 1.261× | 0.756× |
| 100 | 0.0968 | 0.0951 | 1.179× | 0.824× |
| 200 | 0.0685 | 0.0693 | 1.129× | 0.874× |

节点数从 16 扩至 17 时，50,000 键实测模哈希迁移 94.07%（理论 94.12%），而 $`V = 100`$ 一致性哈希仅迁移 5.25%（理论 5.88%）。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】SHAttered（2017）：结构化密码攻击如何击穿通用生日界

160 位 SHA-1 的通用生日碰撞界约 $`2^{80}`$ 次哈希计算。2017 年，Marc Stevens 等人与 Google Research 公开 SHAttered 攻击 [[15]](https://shattered.io/static/shattered.pdf)，利用 SHA-1 内部压缩函数的差分弱点，以约 $`2^{63.1}`$ 次 SHA-1 计算量构造出两份视觉截然不同却拥有完全相同 SHA-1 摘要的 PDF 文件，较通用生日暴力搜寻快约 100,000 倍。这划出了生日定理的适用前提：**平方根界 $`O(\sqrt{M})`$ 仅在哈希近似理想随机时成立**，面向不可信外部输入时既需足够位宽防生日碰撞，也必须采用抗差分分析的现代密码学哈希。

### 5.2 【公开案例】Google Bigtable：SSTable 前置 Bloom Filter 剪枝磁盘读

Fay Chang 等人在 Google Bigtable（OSDI 2006）第 6 节记录了为局部性组（locality group）的 SSTable 启用内存 Bloom Filter 的工程实践 [[13]](https://static.googleusercontent.com/media/research.google.com/en//archive/bigtable-osdi06.pdf)：每次点查不存在的行列前，先查对应 SSTable 的内存 Bloom Filter，返回“不存在”即可跳过磁盘 I/O；原论文定性指出，少量 tablet server 内存即可显著减少读盘寻道，使大多数不存在行列的点查无需触盘。按定理 2 换算，若典型配置取每键约 10 bit（约 0.8%–1% 假阳性），即可剪掉约 99% 无效随机读盘，而假阳性仅多触发一次读盘验证、最终仍返回未命中，不影响语义正确性。

### 5.3 【公开案例】Google HyperLogLog++ 与 Redis 12 KiB 亿级去重

Stefan Heule 等人在 EDBT 2013 发表 HyperLogLog++ [[10]](https://research.google/pubs/hyperloglog-in-practice-algorithmic-engineering-of-a-state-of-the-art-cardinality-estimation-algorithm/)，以 64 位哈希、稀疏表示与经验偏置修正解决了原版 32 位哈希在十亿基数撞上限及小基数耗内存的问题。Redis 的 `PFADD`/`PFCOUNT`/`PFMERGE` [[16]](https://redis.io/docs/latest/develop/data-types/probabilistic/hyperloglogs/) 融合了 64 位哈希与稀疏/稠密双编码 [[18]](https://github.com/redis/redis/blob/7.4.0/src/hyperloglog.c)：稠密态固定 16,384 个 6 比特寄存器（寄存器本体 12 KiB，加 16 字节头部共 12,304 字节），支持 $`2^{64}`$ 级基数且标准误 0.81% [[16]](https://redis.io/docs/latest/develop/data-types/probabilistic/hyperloglogs/)，跨日或跨分片合并只需逐桶取 max。

### 5.4 【公开案例】Amazon Dynamo 虚拟节点与 LLM 预训练语料去重

Giuseppe DeCandia 等人在 Amazon Dynamo（SOSP 2007）中用一致性哈希加每机多枚虚拟节点（tokens）平滑负载与故障恢复流量，并按物理机硬件规格分配不同 token 数实现异构加权 [[12]](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf)。在前沿 AI 领域，Katherine Lee 等人（ACL 2022）研究了 C4 等语言模型预训练语料中的重复文本 [[17]](https://arxiv.org/abs/2107.06499)——例如 C4 中一条 61 词句子重复超过 60,000 次，导致模型无提示输出中超过 1% 为逐字背诵，且超过 4% 验证集存在训练-测试重叠。他们结合精确子串与基于随机哈希签名的近似文档去重（MinHash）清洗语料后，模型逐字背诵率降至原来的十分之一，且以更少训练步数获得持平或更优准确度。正是随机哈希降维把 PB 级语料 $`O(N^2)`$ 文本比对压缩成了可执行的线性流水线。

### 5.5 【示意】高并发网关三层概率防御组合

以下为按机制构造的示意算例。设某 API 网关峰值 500,000 QPS、后端 16 台缓存分片，需同时完成黑名单拦截（$`n = 2,000,000`$）、1 分钟窗口热点 Key 识别（占比 > 0.5%）与小时级 UV 统计：

- **黑名单初筛（Bloom Filter）**：目标 $`p = 0.001`$（命中 0.1% 查精确库复核），按定理 2 需 14.38 bit/键、$`k^* = 10`$，200 万黑名单仅占 3.43 MiB。
- **分钟级热点识别（Count-Min Sketch）**：1 分钟约 $`N = 3 \times 10^7`$ 次请求，取 $`\varepsilon = 0.001, \delta = 0.01`$ 得 $`w = 2,719, d = 5`$，共 13,595 个 32 位整型占 53.1 KiB，16 节点逐格相加汇总。
- **小时级 UV 与缓存路由（HyperLogLog + 一致性哈希）**：每小时 UV 用 $`p = 14`$ HLL（12 KiB，0.81% 标准误，逐桶取 max 合并）；16 分片配 $`V = 100`$ 虚拟节点，理论 CV 9.7%、扩缩容仅迁约 6% 键。

全套组件以不到 4 MiB 内存替代数十 GB 精确状态表。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### Q1：Bloom Filter 经典公式低估真实误报率，生产上该如何留余量？

Bose 纠偏差值按 $`O(1/m)`$ 衰减 [[6]](https://doi.org/10.1016/j.ipl.2008.05.018)，在 $`m \ge 10^5`$ 时相对影响不足 1%。线上误报失控的根源往往在于实际写入量 $`n`$ 悄悄超出建表预估：一旦 $`n`$ 翻倍而 $`k`$ 未改，位阵置位率冲破 75%，误报率会从 0.82% 升至 13.8%。生产应按峰值 1.2–1.5 倍预留位宽，或采用 Scalable Bloom Filter 在置位率逼近 50% 时动态追加新层。

### Q2：标准 Bloom Filter 不支持删除，业务有删除需求怎么办？

直接把 1 清零会误伤共享该位的其他键并引入假阴性。可选三条路线：改用 4-bit Counting Bloom Filter（空间放大 4 倍，防计数溢出）；在目标 FPR 低于 3% 时改用支持删除且更省空间的 Cuckoo Filter [[7]](https://www.cs.cmu.edu/~dga/papers/cuckoo-conext2014.pdf)（严禁删除未插入过的键）；对带 TTL 的时间窗流量采用双缓冲轮转，以两份位阵和双查代价换取无需支持单键删除。

### Q3：Count-Min Sketch 能否支持负权重更新（撤销/扣减）？

要区分净频次是否仍非负。因 Count-Min Sketch 是线性草图（$`C_{r,b} = \sum_{h_r(j)=b} f_j`$），若流中虽有负增量（如撤销/扣减），但任意键在查询时的净计数仍满足 $`f_j \ge 0`$（严格旋转门模型），单边高估与取 min 界依然成立；只有当部分键的净计数本身可能为负（一般旋转门模型）时，碰撞噪声才会把某些桶压到真值以下、使取 min 失效，此时才需按 Cormode 与 Muthukrishnan 原文 [[8]](https://doi.org/10.1016/j.jalgor.2003.12.001) 定理 2 切换为跨行取中位数（median）估计器，或改用带随机正负号的 Count Sketch，代价是放弃“零低估”的单边承诺。

### Q4：为什么 HyperLogLog 能无损算并集，却很难准确算交集？

并集只需逐桶执行 $`\max(M_j^A, M_j^B)`$，与直接向同一 HLL 喂入 $`A \cup B`$ 数学等价，合并零额外误差。交集则被迫套用容斥 $`\lvert A \cap B \rvert = \lvert A \rvert + \lvert B \rvert - \lvert A \cup B \rvert`$：当交集远小于并集时，三个约 0.8% 误差的大数相减会触发类似 [MATH-14](./14-floating-point-precision-and-numerical-stability.md) 的灾难性抵消，相对误差放大数百倍甚至出现负值。小交集或 Jaccard 估计应改用 MinHash / Theta Sketch。

### Q5：所有分片系统都应该上一致性哈希环吗？

取决于是否有中心元数据协调器。Dynamo 类无中心节点动态上下线场景适合一致性哈希配 $`V \approx 100\text{–}200`$ 虚拟节点；但若已有强一致元数据中心（如 Redis Cluster 的 16,384 固定哈希槽或数据库分库路由表），采用固定逻辑槽位加显式槽位映射表可做到精确 0 偏斜与确定性迁移，省去随机落环的统计波动。

### 工程师上线自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 碰撞阈值 | 是否按 $`\sqrt{2pM}`$ 而非 $`n/M`$ 评估 ID/短链/截断哈希位宽 | 32 位哈希跑过 1 万条就开始偶发撞键 |
| 2 | 哈希抗对抗 | 对外暴露的哈希表或草图是否使用随机种子或强哈希 | 固定取模遭遇结构化键倾斜或 Hash Flooding |
| 3 | Bloom 置位率 | 是否监控位阵置位率（警戒线 > 55%），而非放任超载 | 写入超预估 2 倍后误报率迅速恶化 |
| 4 | 单边误差契约 | 业务是否仅容忍假阳性/高估，且命中分支有精确兜底 | 把 Bloom 误用于不允许误杀的直接拒绝路径 |
| 5 | CMS 流符号 | 输入流是否严格非负；含负增量是否已切中位数或 Count Sketch | 热点频次被负噪音拉低漏检 |
| 6 | HLL 精度与交集 | 是否用 64 位哈希、开 Linear Counting，且禁用容斥算小交集 | 亿级流用 32 位哈希撞顶或交集估出负值 |
| 7 | 跨节点合并 | 多分片合并的草图是否严格统一哈希种子、位宽与行数 | 种子不一致导致 `OR`/`+`/`max` 合并静默错乱 |
| 8 | 虚拟节点数 $`V`$ | 一致性哈希环是否按 $`1/\sqrt{V}`$ 评估负载 CV（建议 $`V \ge 100`$） | $`V = 1`$ 上线导致单台缓存节点扛 3 倍流量 |

---

## 延伸阅读

- **概率工具与重尾方差根基**：[MATH-05｜工程数学底座｜概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱](./05-probability-bayes-and-heavy-tails.md) 详述了本篇 Count-Min 依赖的 Markov 不等式及重尾均值发散机理。
- **信息熵与最优编码下界**：[MATH-06｜优化与随机逼近｜信息论：香农熵、交叉熵、KL 散度与压缩极限](./06-information-theory-entropy-and-kl.md) 为 Bloom 位阵半满最大熵与 $`\log_2(1/p)`$ 下界提供完整理论底座。
- **从空间权衡走向存储引擎时间与写放大权衡**：下一篇 [MATH-23｜日常系统与算法工程｜算法复杂度、递推与摊还分析：主定理、势能法与 B+Tree/LSM 权衡](./23-complexity-recurrences-and-amortized-analysis.md) 将紧接 SSTable 场景，量化分析 B+Tree 与 LSM-Tree 的读/写/空间放大边界。

---

## 参考文献

[1] Ronald L. Graham, Donald E. Knuth, and Oren Patashnik. Concrete Mathematics: A Foundation for Computer Science (1994) [https://www-cs-faculty.stanford.edu/~knuth/gkp.html](https://www-cs-faculty.stanford.edu/~knuth/gkp.html)

[2] Michael Mitzenmacher and Eli Upfal. Probability and Computing: Randomized Algorithms and Probabilistic Analysis (2005) [https://doi.org/10.1017/CBO9780511813603](https://doi.org/10.1017/CBO9780511813603)

[3] J. Lawrence Carter and Mark N. Wegman. Universal Classes of Hash Functions (1979) [https://doi.org/10.1016/0022-0000%2879%2990044-8](https://doi.org/10.1016/0022-0000%2879%2990044-8)

[4] Andrei Broder and Michael Mitzenmacher. Network Applications of Bloom Filters: A Survey (2004) [https://www.eecs.harvard.edu/~michaelm/NEWWORK/postscripts/BloomFilterSurvey.pdf](https://www.eecs.harvard.edu/~michaelm/NEWWORK/postscripts/BloomFilterSurvey.pdf)

[5] Adam Kirsch and Michael Mitzenmacher. Less Hashing, Same Performance: Building a Better Bloom Filter (2005) [https://www.eecs.harvard.edu/~michaelm/postscripts/tr-02-05.pdf](https://www.eecs.harvard.edu/~michaelm/postscripts/tr-02-05.pdf)

[6] Prosenjit Bose, Hua Guo, Evangelos Kranakis, Anil Maheshwari, Pat Morin, Jason Morrison, Michiel Smid, and Yihui Tang. On the false-positive rate of Bloom filters (2008) [https://doi.org/10.1016/j.ipl.2008.05.018](https://doi.org/10.1016/j.ipl.2008.05.018)

[7] Bin Fan, Dave G. Andersen, Michael Kaminsky, and Michael D. Mitzenmacher. Cuckoo Filter: Practically Better Than Bloom (2014) [https://www.cs.cmu.edu/~dga/papers/cuckoo-conext2014.pdf](https://www.cs.cmu.edu/~dga/papers/cuckoo-conext2014.pdf)

[8] Graham Cormode and S. Muthukrishnan. An improved data stream summary: the count-min sketch and its applications (2005) [https://doi.org/10.1016/j.jalgor.2003.12.001](https://doi.org/10.1016/j.jalgor.2003.12.001)

[9] Philippe Flajolet, Éric Fusy, Olivier Gandouet, and Frédéric Meunier. HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm (2007) [https://doi.org/10.46298/dmtcs.3545](https://doi.org/10.46298/dmtcs.3545)

[10] Stefan Heule, Marc Nunkesser, and Alexander Hall. HyperLogLog in Practice: Algorithmic Engineering of a State of the Art Cardinality Estimation Algorithm (2013) [https://research.google/pubs/hyperloglog-in-practice-algorithmic-engineering-of-a-state-of-the-art-cardinality-estimation-algorithm/](https://research.google/pubs/hyperloglog-in-practice-algorithmic-engineering-of-a-state-of-the-art-cardinality-estimation-algorithm/)

[11] David Karger, Eric Lehman, Tom Leighton, Rina Panigrahy, Matthew Levine, and Daniel Lewin. Consistent Hashing and Random Trees: Distributed Caching Protocols for Relieving Hot Spots on the World Wide Web (1997) [https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf](https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf)

[12] Giuseppe DeCandia, Deniz Hastorun, Madan Jampani, Gunavardhan Kakulapati, Avinash Lakshman, Alex Pilchin, Swaminathan Sivasubramanian, Peter Vosshall, and Werner Vogels. Dynamo: Amazon's Highly Available Key-value Store (2007) [https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf)

[13] Fay Chang, Jeffrey Dean, Sanjay Ghemawat, Wilson C. Hsieh, Deborah A. Wallach, Mike Burrows, Tushar Chandra, Andrew Fikes, and Robert E. Gruber. Bigtable: A Distributed Storage System for Structured Data (2006) [https://static.googleusercontent.com/media/research.google.com/en//archive/bigtable-osdi06.pdf](https://static.googleusercontent.com/media/research.google.com/en//archive/bigtable-osdi06.pdf)

[14] Kyzer R. Davis, Brad G. Peabody, and Paul Leach. Universally Unique IDentifiers (UUIDs), RFC 9562 (2024) [https://www.rfc-editor.org/rfc/rfc9562](https://www.rfc-editor.org/rfc/rfc9562)

[15] Marc Stevens, Elie Bursztein, Pierre Karpman, Ange Albertini, and Yarik Markov. The First Collision for Full SHA-1 (2017) [https://shattered.io/static/shattered.pdf](https://shattered.io/static/shattered.pdf)

[16] Redis Documentation. Redis HyperLogLog (2024) [https://redis.io/docs/latest/develop/data-types/probabilistic/hyperloglogs/](https://redis.io/docs/latest/develop/data-types/probabilistic/hyperloglogs/)

[17] Katherine Lee, Daphne Ippolito, Andrew Nystrom, Chiyuan Zhang, Douglas Eck, Chris Callison-Burch, and Nicholas Carlini. Deduplicating Training Data Makes Language Models Better (2022) [https://arxiv.org/abs/2107.06499](https://arxiv.org/abs/2107.06499)

[18] Redis Source Code. src/hyperloglog.c (Redis 7.4.0, 2024) [https://github.com/redis/redis/blob/7.4.0/src/hyperloglog.c](https://github.com/redis/redis/blob/7.4.0/src/hyperloglog.c)

---

上一篇：[MATH-21｜日常系统与算法工程｜排队论与系统性能数学：利特尔法则、M/M/c、可扩展定律与限流](./21-queueing-theory-and-performance.md) · [目录](./README.md) · 下一篇：[MATH-23｜日常系统与算法工程｜算法复杂度、递推与摊还分析：主定理、势能法与 B+Tree/LSM 权衡](./23-complexity-recurrences-and-amortized-analysis.md)
