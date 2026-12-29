# MATH-23｜日常系统与算法工程｜算法复杂度、递推与摊还分析：主定理、势能法与 B+Tree/LSM 权衡

> **一句话**：算法渐近阶决定规模扩展的长期趋势，硬件层级常数划定小规模拐点，势能函数把突发扩容尖峰削平为序列上界，而块 I/O 模型与 RUM 猜想共同锁死了外存索引在读、写、空间三轴上的帕累托边界。
>
> 🎯 **这篇解决什么问题**：
> - 为什么 $`O(n^2)`$ 插入排序在几十个元素内比 $`O(n\log n)`$ 归并排序更快，线性顺序扫描在近千个元素内也能击败 $`O(\log n)`$ 指针二叉搜索树；
> - 为什么分治递推 $`T(n) = aT(n/b) + f(n)`$ 的三种主定理情形本质上只看递归树各层工作量的几何公比，以及 Strassen $`O(n^{2.807})`$ 为何直到矩阵逼近 $`1024 \times 1024`$ 才在算术步数上反超朴素 $`O(n^3)`$；
> - 为什么动态数组扩容时选 2 倍、1.5 倍还是 1.25 倍会直接影响分配器能否复用旧内存（临界点恰好是黄金比例 $`\phi \approx 1.618`$），而「半满即缩容」为何会让交替压栈退化到每步 $`\Theta(n)`$ 抖动；
> - 为什么 Redis 有序集合把跳表晋升概率定死在 `0.25` 而非 `0.5`，以及为什么 B+Tree、Leveled LSM 与 Size-Tiered LSM 在读放大、写放大和空间放大之间永远无法三全其美。
>
> 阅读路径与实证说明：第 1 章从四个工程反直觉切入计算模型与代价度量；第 2 章建立渐近记号、递归树、势能空间与块 I/O 形式化框架；第 3 章严格推导主定理、Tarjan 势能守恒定理、跳表最优概率与 RUM 放大公式；第 4 章用纯 Python 标准库给出六组精确数值验算；第 5–6 章剖析主流语言运行时、Redis 与 RocksDB 公开案例、AI 向量检索示意及直觉 Q&A。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（计算模型先于大 O）**：渐近记号 $`O/\Omega/\Theta`$ 隐藏了乘性常数与低阶项 [[1]](https://www-cs-faculty.stanford.edu/~knuth/taocp.html)；在 L1 缓存顺序访问与 DRAM 随机指针跳转存在近百倍延迟差的硬件上，低阶算法只在超过精确拐点后才胜出（本文算例中顺序扫描与指针 BST 的拐点在 $`n = 881`$）。
- **结论 2（主定理即几何级数公比）**：分治递推 $`T(n) = aT(n/b) + f(n)`$ 展开成递归树后，相邻两层工作量之比为 $`r = a/b^d`$ [[2]](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/) [[3]](https://jeffe.cs.illinois.edu/teaching/algorithms/)；$`r > 1`$ 由叶层主导，$`r = 1`$ 各层均等乘以树高 $`\log_b n`$，$`r < 1`$ 由根层主导。非均衡划分（如中位数的中位数 $`T(n/5)+T(7n/10)+n`$）由 Akra-Bazzi 方法接管。
- **结论 3（势能法守恒与滞回防抖）**：Tarjan 势能法令 $`\hat{c}_i = c_i + \Phi(D_i) - \Phi(D_{i-1})`$，只要 $`\Phi(D_i) \ge \Phi(D_0)`$，摊还代价之和即严格封顶真实总代价 [[4]](https://www.cs.cmu.edu/~sleator/papers/amortized-efficiency.pdf)。按因子 $`g > 1`$ 扩容的动态数组每步摊还上限为 $`(2g-1)/(g-1)`$；引入缩容时必须设置滞回区（如 $`1/4`$ 阈值），否则 $`1/2`$ 阈值会在边界触发每步 $`\Theta(n)`$ 拷贝抖动。
- **结论 4（跳表 `p = 0.25` 的数学密码）**：跳表查找比较系数为 $`1/(p\ln(1/p))`$，理论极小值在 $`p^* = 1/e \approx 0.3679`$ [[9]](https://drum.lib.umd.edu/handle/1903/544)；`p = 0.25` 与 `p = 0.50` 给出完全相同的查找系数 $`2/\ln 2 \approx 2.8854`$（距理论最优仅高 6.15%），却把每节点期望指针数从 2.00 压到 1.33，这正是 Redis 选定 `ZSKIPLIST_P = 0.25` 的数学根源 [[10]](https://github.com/redis/redis/blob/unstable/src/t_zset.c)。
- **结论 5（块 I/O 与 RUM 帕累托边界）**：一旦数据超出内存 $`M`$，复杂度单位必须从 CPU 指令切换到大小为 $`B`$ 的外存块传输 [[11]](https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf)。B+Tree 通过高扇出把冷读压到 $`O(\log_B N)`$ 却承受整页随机写放大 [[12]](https://github.com/postgres/postgres/blob/master/src/backend/access/nbtree/README)；LSM-Tree 把随机写转为顺序归并 [[13]](https://www.cs.umb.edu/~poneil/lsmtree.pdf)，但受 RUM 猜想约束，读（R）、写（U）、空间（M）三项开销无法同时归零 [[14]](https://cs-people.bu.edu/mathan/publications/edbt16-athanassoulis.pdf)。

本篇位于全书「日常系统与算法工程」模块的中枢位置：上一篇 [MATH-22](./22-combinatorics-hashing-and-probabilistic-ds.md) 剖析了哈希碰撞与 Bloom Filter 的空间-误差权衡（其中 Bloom Filter 将直接在本篇成为 LSM-Tree 压缩读放大的关键杠杆）；本篇进一步建立时间复杂度、递推拆解、势能守恒与块 I/O 权衡体系，为下一篇 [MATH-24](./24-graph-theory-scheduling-and-network-flows.md) 的图遍历、最短路与网络流复杂度证明铺平道路。

![按递推主导层、势能守恒与块模型选对复杂度分析工具](assets/23-complexity-recurrences-and-amortized-analysis/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 为何大 O 常在线上失效、扩缩容会抖动 | 硬件层级常数、边界往复、块 I/O 视角 | 排序阈值、向量扩容、存储选型误判 |
| 第 2 章 | 如何形式化递推、势能、随机层高与外存代价 | $`O/\Omega/\Theta`$、递归树、$`\Phi(D_i)`$、$`(N,M,B)`$ 模型 | 统一内存算法与外存引擎的复杂度度量 |
| 第 3 章 | 主定理、势能守恒与 RUM 边界如何严格证明 | 几何级数求和、裂项相消、微积分极值、Yao 填充率 | 扩容常数公式、跳表最优 $`p`$、LSM 层倍率 $`T`$ |
| 第 4 章 | 六组机制的精确数值边界与拐点在哪里 | 标准库精确递推、势能逐步追踪、跳表与 RUM 扫描 | Strassen 拐点 1024、抖动差 112 倍、RUM 前沿 |
| 第 5 章 | 真实语言运行时与数据库如何落地这些定理 | 黄金比例 $`\phi`$、Bloom 非均匀分配、Bε-Tree 连续谱 | FBVector/Go/CPython、Redis、RocksDB、RAG 混合索引 |
| 第 6 章 | 高频直觉误区如何澄清、上线评审查什么 | 摊还 vs 平均、大 O vs 尾部延迟、RUM 诊断 | 5 个高频 Q&A + 8 项复杂度与索引自检表 |

---

## 第 1 章 · 动机与直觉：为什么工程上会在这里卡住

算法课上记熟了「归并排序 $`O(n\log n)`$ 优于插入排序 $`O(n^2)`$」「二分查找 $`O(\log n)`$ 优于顺序遍历 $`O(n)`$」「B+Tree 与 LSM-Tree 都是对数级索引」，到了真实线上系统却常常碰壁。把下面四个典型困惑摆到一张白板上，就能看出问题根源往往在被大 O 记号抹掉的前提条件里。

### 1.1 动机算例一：低阶算法为什么在小规模反而输给高阶算法

几乎所有工业级排序库（C++ `std::sort`、Java `Arrays.sort`、Python `Timsort`）都在递归切分到子数组长度 16–64 时果断停止分治，改用 $`O(n^2)`$ 的插入排序收尾。原因并不神秘：随机访问内存（RAM）模型把每次数组读写都记为 1 步，而现代 CPU 的 L1 缓存命中延迟约 1 纳秒、主存 DRAM 随机访问延迟约 60–100 纳秒，硬件预取器对连续地址的顺序扫描几乎能做到零停顿。

当比较和交换都在连续内存上执行时，插入排序的常数系数极小；归并排序则需要递归栈帧与辅助缓冲区搬运。同样地，在一个包含几百个元素的有序结构里，沿着连续数组做顺序扫描只需极低的单元素开销，而指针链接的平衡二叉搜索树（如红黑树）每跳一层都可能触发一次 L3/DRAM 缓存未命中。第 4.1 节的精确复算会给出具体数字：在合理硬件常数下，插入排序直到 $`n = 75`$ 才被归并排序反超，而顺序扫描直到 $`n = 881`$ 才被指针搜索树反超。

### 1.2 动机算例二：Strassen 矩阵乘法为何极少在中小矩阵启用

1969 年 Volker Strassen 证明两个 $`n \times n`$ 矩阵相乘无需 8 次子矩阵乘法，只需 7 次递归乘法加 18 次子矩阵加减，把递推从 $`T(n) = 8T(n/2) + \Theta(n^2)`$ 降为 $`T(n) = 7T(n/2) + \Theta(n^2)`$，时间复杂度从 $`\Theta(n^3)`$ 压低到 $`\Theta(n^{\log_2 7}) \approx \Theta(n^{2.8074})`$ [[3]](https://jeffe.cs.illinois.edu/teaching/algorithms/)。直觉上 2.807 比 3.0 小了一大截，可真实线性代数库在中小矩阵上依然坚持朴素分块乘法。

原因藏在合并项的常数里：朴素递归每层只需 4 次半尺寸矩阵加法，标量加法开销是 $`4 \cdot (n/2)^2 = n^2`$；Strassen 每层却要付出 18 次半尺寸矩阵加减，标量加法开销高达 $`18 \cdot (n/2)^2 = 4.5n^2`$。虽然叶层数量 $`7^k`$ 终究会跑赢 $`8^k`$，但巨大的常数门槛把反超点推迟到了 $`n = 1024`$（第 4.2 节精确验证）。如果再计入现代 GPU 张量核（Tensor Core）对规整 GEMM 乘加的硬件加速与额外中间缓冲区显存开销，实际工程拐点还会进一步右移。

### 1.3 动机算例三：动态数组加了「自动缩容」为何反而拖垮吞吐

每个程序员都知道动态数组（`std::vector`、Go slice、Python `list`）在容量满时按固定倍率扩容，长期来看单次追加是 $`O(1)`$ 摊还代价。有人为了节省内存，顺手在删除元素时补了一条对称规则：「容量满时翻倍到 $`2m`$，元素跌到半满 $`m/2`$ 时立刻砍半回 $`m/2`$」。

这条看似优雅的对称规则藏着致命缺陷。一旦业务请求在容量边界 $`n = m`$ 附近交替执行 `push` 与 `pop`：一次 `push` 触发翻倍扩容并拷贝 $`m`$ 个元素；紧接着一次 `pop` 使元素数回落到新容量的一半，立刻触发缩容并再次拷贝 $`m`$ 个元素。原本 $`O(1)`$ 摊还的容器在边界往复下瞬间退化为每步 $`\Theta(n)`$，200 次交替操作的总工作量从 456 猛增到 51,400（放大超过 112 倍）。问题不在扩容倍数，而在扩缩容之间缺少势能缓冲的滞回区间。

### 1.4 动机算例四：同样是对数级外存索引，为何 RocksDB 与 InnoDB 表现迥异

在单机内存里，二叉树每层分叉 2 路，1 亿条数据树高约 27 层。一旦数据规模达到百 GiB 落盘，磁盘与 SSD 不按字节读写，而按 4 KiB 或 16 KiB 整页搬运。若仍用二叉指针树落盘，27 次随机磁盘寻道足以把一次点查拖到毫秒甚至百毫秒量级；把单节点塞满整页做成 B+Tree 后，扇出跃升到数百，10 亿条数据的树高被压成 4–5 层 [[12]](https://github.com/postgres/postgres/blob/master/src/backend/access/nbtree/README)。

然而 B+Tree 的高扇出把代价转嫁给了写入：哪怕只修改 128 字节的一条记录，随机就地更新也要把整张 4 KiB 或 16 KiB 脏页刷回盘，页级随机写放大达到 32 倍乃至 128 倍，且随机插入下页平均填充率仅约 69.3%，空间放大约 1.44 倍。LSM-Tree 反其道而行之，把随机写全部追加进内存缓冲再顺序刷盘归并 [[13]](https://www.cs.umb.edu/~poneil/lsmtree.pdf)，在 MySQL 生产基准测试中能将存储空间压到 B+Tree 引擎的一半以下 [[15]](https://www.cidrdb.org/cidr2017/papers/p82-dong-cidr17.pdf)，但它又必须通过后台多层 Compaction（带来写放大）和 Bloom Filter（缓解读放大）来偿还无序落盘的欠债。

这四个场景共享同一套数学主线：先选准贴合硬件的计算模型（RAM 单步模型还是块 I/O 模型），再用递归树刻画分治增长、用势能函数封顶突发序列，最后在多目标帕累托边界上做定量取舍。

---

## 第 2 章 · 形式化定义与几何/结构视角

为了把上述工程直觉变成可严格计算的工具，需要先统一四块数学地基：渐近记号的不等式定义、分治递归树的层级分解、摊还分析的势能空间，以及外存块 I/O 模型。

### 2.1 渐近记号 $`O, \Omega, \Theta`$ 的严格不等式

1976 年 Donald Knuth 系统确立了计算机科学中 $`O, \Omega, \Theta`$ 三枚渐近记号的现代口径 [[1]](https://www-cs-faculty.stanford.edu/~knuth/taocp.html)。设 $`T(n), g(n): \mathbb{N} \to \mathbb{R}_{\ge 0}`$ 为非负复杂度函数：

$$
\begin{aligned}
T(n) \in O(g(n)) &\iff \exists\, c > 0,\; \exists\, n_0 \in \mathbb{N},\; \forall n \ge n_0:\; 0 \le T(n) \le c \cdot g(n), \\
T(n) \in \Omega(g(n)) &\iff \exists\, c > 0,\; \exists\, n_0 \in \mathbb{N},\; \forall n \ge n_0:\; 0 \le c \cdot g(n) \le T(n), \\
T(n) \in \Theta(g(n)) &\iff T(n) \in O(g(n)) \;\land\; T(n) \in \Omega(g(n)).
\end{aligned}
$$

工程排障时有两个常被忽略的细节：
1. **量词里的 $`c`$ 与 $`n_0`$ 隐去了常数与拐点**：$`O(n\log n)`$ 只保证当 $`n \ge n_0`$ 时不超过某个常数倍 $`c \cdot n\log n`$，并不对 $`n < n_0`$ 时的真实耗时做任何承诺。只要两个算法的硬件常数比值 $`c_2 / c_1`$ 足够大（如 L1 顺序预取 vs DRAM 指针跳转），拐点 $`n_0`$ 就能大到覆盖绝大多数微服务热路径。
2. **$`O`$ 是上界而非紧界，最坏情况不等于平均情况**：说快速排序最坏时间是 $`O(n^2)`$ 且 $`\Theta(n^2)`$，与它随机化期望时间是 $`\Theta(n\log n)`$ 并不矛盾；渐近记号刻画的是函数增长阶，而「最坏 / 平均 / 摊还」指定的是被测度的是哪一个函数 $`T(n)`$。

### 2.2 分治递推与递归树的层级几何

一般分治算法把规模为 $`n`$ 的问题拆成 $`a \ge 1`$ 个规模为 $`n/b`$（$`b > 1`$）的子问题，并在本层付出划分与合并代价 $`f(n)`$，递推式写作 [[2]](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/)：

$$
T(n) = a\, T\!\left(\frac{n}{b}\right) + f(n).
$$

把递推逐层展开成一棵满 $`a`$ 叉递归树，几何图像一目了然：
- **树高**：问题规模每下一层除以 $`b`$，从 $`n`$ 缩减到基准规模 1 需要 $`L = \log_b n`$ 层（深度 $`j = 0, 1, \dots, L`$）。
- **第 $`j`$ 层状态**：共有 $`a^j`$ 个子问题，每个子问题规模为 $`n / b^j`$，因此第 $`j`$ 层的总合并工作量为 $`W_j = a^j f(n / b^j)`$。
- **叶层数量**：在最底层 $`j = L = \log_b n`$，共有 $`a^{\log_b n} = n^{\log_b a}`$ 个叶节点，若每个叶子耗时 $`\Theta(1)`$，则叶层总工作量为 $`\Theta(n^{\log_b a})`$。

于是总工作量精确写成逐层求和：

$$
T(n) = \Theta\!\left(n^{\log_b a}\right) + \sum_{j=0}^{\log_b n - 1} a^j\, f\!\left(\frac{n}{b^j}\right).
$$

当合并项为多项式 $`f(n) = c \cdot n^d`$ 时，第 $`j`$ 层工作量简化为：

$$
W_j = c \cdot n^d \left(\frac{a}{b^d}\right)^j = c \cdot n^d \cdot r^j, \qquad r \triangleq \frac{a}{b^d}.
$$

这一步把抽象的分治递推彻底还原成了高中几何级数：整棵树的工作量究竟堆积在树根、铺平在每一层、还是涌向树叶，完全取决于公比 $`r = a/b^d`$ 大于 1、等于 1 还是小于 1。

![主定理三种情形的本质是递归树各层工作量的几何占比](assets/23-complexity-recurrences-and-amortized-analysis/fig-02.svg)

如上图所示，在深度 $`j = 0..5`$ 的 6 层递归树里：
- 当 $`r = 7/4 = 1.75`$（Strassen 矩阵乘法）时，工作量沿深度指数级涌向底层，叶层 $`j=5`$ 独占 44.4%，根层仅占 2.71%；
- 当 $`r = 2/2^1 = 1.00`$（归并排序）时，6 层工作量拉成一条水平直线，每层恰好承担 $`1/6 = 16.67\%`$；
- 当 $`r = 1/2^1 = 0.50`$（几何减半线性选择）时，根层 $`j=0`$ 独占 50.79%，越往底层贡献越微弱。

当分治拆分不再对称——例如确定性线性选择算法（BFPRT，中位数的中位数）将规模 $`n`$ 拆成 $`n/5`$ 与 $`7n/10`$ 两支不等大小的子问题——标准主定理不再直接适用，需推广为 **Akra-Bazzi 方法** [[2]](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/)：对递推 $`T(n) = \sum_{i=1}^k a_i T(b_i n) + f(n)`$（其中 $`a_i > 0,\; 0 < b_i < 1`$），先解出唯一临界指数 $`p \in \mathbb{R}`$ 使：

$$
\sum_{i=1}^k a_i b_i^p = 1,
$$

再按积分给出紧渐近解：

$$
T(n) = \Theta\!\left(n^p \left(1 + \int_1^n \frac{f(u)}{u^{p+1}}\,\mathrm{d}u\right)\right).
$$

不难检验，当 $`k = 1, a_1 = a, b_1 = 1/b`$ 时，$`a(1/b)^p = 1 \iff p = \log_b a`$，Akra-Bazzi 积分自然退化为经典主定理。

### 2.3 摊还分析的三种等价视角与势能空间

许多核心数据结构（动态数组、哈希表再散列、并查集路径压缩、伸展树、LSM-Tree 合并）呈现明显的「平时极快、偶发极慢」特征。若按单步最坏情况相乘，会得到过于悲观的上界（如 $`n`$ 次动态数组插入给出 $`O(n^2)`$，而实际只需 $`O(n)`$）。摊还分析针对任意合法操作序列 $`\mathrm{op}_1, \dots, \mathrm{op}_N`$（不依赖任何输入概率分布），给每步操作赋予一个虚拟的**摊还代价** $`\hat{c}_i`$，保证对任意前缀长度 $`N`$ 满足：

$$
\sum_{i=1}^N c_i \le \sum_{i=1}^N \hat{c}_i.
$$

文献中常用三种分析手法 [[3]](https://jeffe.cs.illinois.edu/teaching/algorithms/) [[4]](https://www.cs.cmu.edu/~sleator/papers/amortized-efficiency.pdf)：
1. **聚合分析（Aggregate Analysis）**：直接对整个序列的实际总代价 $`T(N) = \sum_{i=1}^N c_i`$ 求和再除以 $`N`$，最直接，但难以刻画混合多种操作（如同时包含 `push` 与 `pop`）的结构。
2. **核算法（Accounting / Prepayment Method）**：给每次廉价操作多收取一笔固定「预付信用」，把盈余挂在具体元素上，留待日后昂贵操作时提取抵扣；只要任意时刻总信用非负，就证明了摊还上界。
3. **势能法（Potential Method）**：由 Daniel Sleator 与 Robert Tarjan 系统化 [[4]](https://www.cs.cmu.edu/~sleator/papers/amortized-efficiency.pdf)，不再把信用挂在单个元素上，而是直接定义映射到整个数据结构状态的全局标量势能函数 $`\Phi: \mathcal{D} \to \mathbb{R}_{\ge 0}`$，令每步摊还代价为：

$$
\hat{c}_i \triangleq c_i + \Phi(D_i) - \Phi(D_{i-1}).
$$

势能法具有极强的物理直觉：数据结构越接近触发重型重构（例如动态数组越接近满载、二进制计数器低位连续 `1` 越多、LSM-Tree L0 累积的文件越多），势能 $`\Phi(D_i)`$ 就越高；平时廉价操作把一小份能量存进势能池（$`\Delta\Phi > 0`$），昂贵操作发生时势能瞬间大幅跌落（$`\Delta\Phi \ll 0`$），正好抵消当步的实际尖峰 $`c_i`$。

### 2.4 随机化层高与块 I/O 外存模型

当数据结构走出确定性旋转或走出单机内存，还需要两个形式化视角：

- **跳表（Skip List）的几何层高分布**：William Pugh 提出的跳表放弃了红黑树复杂的局部旋转不变量，改用独立伯努利抛硬币决定每个节点的层高 [[9]](https://drum.lib.umd.edu/handle/1903/544)。新节点至少位于第 1 层，随后以概率 $`p \in (0,1)`$ 不断晋升至更高一层，因此节点层高 $`H`$ 服从支撑集为 $`\{1, 2, 3, \dots\}`$ 的几何分布：

$$
\mathbb{P}(H = h) = (1 - p) p^{h-1}, \qquad \mathbb{E}[H] = \frac{1}{1 - p}.
$$

这一简洁随机机制把平衡树的「严格结构平衡」松弛为「高概率几何稀疏分层」，在实现并发与无锁区间扫描时大幅降低锁粒度。

- **Aggarwal-Vitter 外存块 I/O 模型**：经典外存模型用三元组 $`(N, M, B)`$ 刻画存储层次 [[11]](https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf)——$`N`$ 为问题规模（总记录数或总字节数），$`M`$ 为主存容量，$`B`$ 为单次磁盘/SSD 传输的块（页）大小，且满足 $`1 \le B \ll M < N`$。模型只统计内外存之间传输的块次数（I/O 数），忽略主存内部的 CPU 计算。在此模型下：
  - 顺序扫描全部数据只需 $`\mathrm{Scan}(N) = \Theta(N / B)`$ 次块 I/O；
  - 外部排序的紧下界与上界为 $`\mathrm{Sort}(N) = \Theta\!\left(\frac{N}{B}\log_{M/B}\frac{N}{B}\right)`$；
  - 外存有序点查的比较下界为 $`\Omega(\log_B N)`$。

块参数 $`B`$ 进入对数底数，是外存索引设计一切分叉的数学起点。

---

## 第 3 章 · 收敛性、稳定性与核心定理推导

下面对本章五条核心定理给出完整且直观的推导，并标注每条定理的失效边界。

### 3.1 定理 1：主定理（Master Theorem）的三种情形

**定理 1（主定理）** [[2]](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/)：设 $`a \ge 1,\; b > 1`$ 为常数，递推 $`T(n) = aT(n/b) + f(n)`$（对 $`n/b`$ 取上整或下整不改变渐近阶），记临界幂 $`c_{\text{crit}} = \log_b a`$：

1. **情形 1（叶主导）**：若存在常数 $`\varepsilon > 0`$ 使 $`f(n) = O(n^{c_{\text{crit}} - \varepsilon})`$，则 $`T(n) = \Theta(n^{\log_b a})`$。
2. **情形 2（各层均衡）**：若存在常数 $`k \ge 0`$ 使 $`f(n) = \Theta(n^{c_{\text{crit}}} \log^k n)`$，则 $`T(n) = \Theta(n^{\log_b a} \log^{k+1} n)`$。
3. **情形 3（根主导）**：若存在常数 $`\varepsilon > 0`$ 使 $`f(n) = \Omega(n^{c_{\text{crit}} + \varepsilon})`$，且满足正则条件（存在 $`\delta < 1`$ 及足够大 $`n`$ 使 $`a\, f(n/b) \le \delta\, f(n)`$），则 $`T(n) = \Theta(f(n))`$。

推导（按递归树几何求和，取 $`n = b^L`$）：
由第 2.2 节，总工作量为 $`T(n) = \Theta(n^{c_{\text{crit}}}) + \sum_{j=0}^{L-1} a^j f(n/b^j)`$。

- **情形 1**：代入 $`f(n/b^j) \le C (n/b^j)^{c_{\text{crit}} - \varepsilon}`$，注意 $`b^{c_{\text{crit}}} = a`$，于是：

$$
\sum_{j=0}^{L-1} a^j f\!\left(\frac{n}{b^j}\right) \le C\, n^{c_{\text{crit}} - \varepsilon} \sum_{j=0}^{L-1} \left(\frac{a}{b^{c_{\text{crit}} - \varepsilon}}\right)^j = C\, n^{c_{\text{crit}} - \varepsilon} \sum_{j=0}^{L-1} (b^\varepsilon)^j.
$$

公比 $`b^\varepsilon > 1`$，有限几何级数求和由末项主导：$`\sum_{j=0}^{L-1} (b^\varepsilon)^j = \frac{(b^\varepsilon)^L - 1}{b^\varepsilon - 1} = \Theta(n^\varepsilon)`$。乘回前缀 $`n^{c_{\text{crit}} - \varepsilon}`$，所有内部层总和为 $`O(n^{c_{\text{crit}}})`$，与叶层 $`\Theta(n^{c_{\text{crit}}})`$ 同阶，故 $`T(n) = \Theta(n^{c_{\text{crit}}})`$。

- **情形 2**：当 $`f(n) = \Theta(n^{c_{\text{crit}}} \log^k n)`$，第 $`j`$ 层工作量满足 $`a^j (n/b^j)^{c_{\text{crit}}} \log^k(n/b^j) = n^{c_{\text{crit}}} (\log n - j\log b)^k`$。令 $`m = L - j`$，对 $`m = 1..L`$ 求和给出 $`\sum_{m=1}^{L} m^k = \Theta(L^{k+1}) = \Theta(\log^{k+1} n)`$，立刻得到 $`T(n) = \Theta(n^{c_{\text{crit}}} \log^{k+1} n)`$。

- **情形 3**：由正则条件递归迭代 $`j`$ 次得 $`a^j f(n/b^j) \le \delta^j f(n)`$，对所有层求和有：

$$
f(n) \le \sum_{j=0}^{L-1} a^j f\!\left(\frac{n}{b^j}\right) \le f(n) \sum_{j=0}^{\infty} \delta^j = \frac{1}{1 - \delta}\, f(n).
$$

又因 $`f(n) = \Omega(n^{c_{\text{crit}} + \varepsilon})`$ 严格压倒叶层 $`\Theta(n^{c_{\text{crit}}})`$，故总和紧夹在 $`[1, 1/(1-\delta)] \cdot f(n)`$ 之间，即 $`T(n) = \Theta(f(n))`$。

失效边界（多项式间隙）：主定理情形 1 与情形 3 要求 $`f(n)`$ 与 $`n^{\log_b a}`$ 之间存在多项式因子 $`n^\varepsilon`$ 的差距。例如 $`T(n) = 2T(n/2) + n / \log n`$ 虽满足 $`n/\log n = o(n)`$，但差距仅在对数级而非多项式级，不能套用情形 1；此时必须直接对递归树求和或用 Akra-Bazzi 积分 $`n \int_1^n \frac{\mathrm{d}u}{u\ln u} = \Theta(n\log\log n)`$。

### 3.2 定理 2：Tarjan 势能守恒定理与一般增长因子 $`g`$ 的闭式上界

定理 2（势能裂项界） [[4]](https://www.cs.cmu.edu/~sleator/papers/amortized-efficiency.pdf)：对任意合法操作序列 $`D_0 \to D_1 \to \dots \to D_N`$ 与实值势能函数 $`\Phi`$，定义第 $`i`$ 步摊还代价 $`\hat{c}_i = c_i + \Phi(D_i) - \Phi(D_{i-1})`$。若对所有 $`i`$ 满足 $`\Phi(D_i) \ge \Phi(D_0)`$（通常规范化为 $`\Phi(D_0) = 0`$ 且 $`\Phi(D_i) \ge 0`$），则：

$$
\sum_{i=1}^N c_i = \sum_{i=1}^N \hat{c}_i - \bigl(\Phi(D_N) - \Phi(D_0)\bigr) \le \sum_{i=1}^N \hat{c}_i.
$$

推导：将 $`\hat{c}_i`$ 从 $`i = 1`$ 到 $`N`$ 直接相加，中间所有势能项 $`\Phi(D_1), \dots, \Phi(D_{N-1})`$ 严格裂项相消（telescoping sum），仅剩首尾两项 $`\Phi(D_N) - \Phi(D_0) \ge 0`$，移项即得证。

把定理 2 应用到三个标志性结构，能直接导出紧闭式解：

应用 A：二进制计数器（精确恒等式）。从 0 开始对二进制数连续执行 $`N`$ 次加 1，单次进位最多翻转 $`\lfloor\log_2 N\rfloor + 1`$ 位。取势能 $`\Phi(D_i) = s_2(i)`$（当前二进制表示中 `1` 的个数）。若第 $`i`$ 次递增把尾部连续 $`t_i`$ 个 `1` 翻成 `0` 并把前一位 `0` 翻成 `1`，则实际翻转位数 $`c_i = t_i + 1`$，势能变化 $`\Delta\Phi_i = 1 - t_i`$，两项相加后 $`t_i`$ 精确抵消：

$$
\hat{c}_i = (t_i + 1) + (1 - t_i) = 2.
$$

由于 $`\Phi(D_0) = 0`$，裂项相消甚至给出精确等式而非仅上界：$`\sum_{i=1}^N c_i = 2N - s_2(N)`$。

应用 B：一般增长因子 $`g > 1`$ 的动态数组。设当前元素数为 $`n`$、容量为 $`m`$，当 $`n = m`$ 时将容量扩为 $`g m`$ 并拷贝全部 $`m`$ 个旧元素。构造线性势能：

$$
\Phi_g(n, m) = \frac{g n - m}{g - 1}.
$$

由于扩容后瞬间 $`n = m_{\text{old}} + 1 > m_{\text{new}}/g`$，始终满足 $`\Phi_g(n, m) \ge 0`$。检验两类操作：
- 非扩容插入（$`n \to n+1,\; m`$ 不变）：$`c_i = 1`$，$`\Delta\Phi = \frac{g}{g-1}`$，故 $`\hat{c}_i = 1 + \frac{g}{g-1} = \frac{2g - 1}{g - 1}`$。
- 扩容插入（$`n = m \to m+1,\; m \to gm`$）：$`c_i = m + 1`$，扩容前 $`\Phi_{\text{before}} = \frac{(g-1)m}{g-1} = m`$，扩容后 $`\Phi_{\text{after}} = \frac{g(m+1) - gm}{g-1} = \frac{g}{g-1}`$，于是：

$$
\hat{c}_i = (m + 1) + \left(\frac{g}{g - 1} - m\right) = 1 + \frac{g}{g - 1} = \frac{2g - 1}{g - 1}.
$$

![势能函数把突发扩容尖峰削平为每步恒定摊还代价](assets/23-complexity-recurrences-and-amortized-analysis/fig-03.svg)

这条闭式公式把不同增长因子的时间-空间权衡完全定量化：取 $`g = 2`$ 时 $`\hat{c}_i = 3`$（扩容后峰值内存浪费 50%）；取 $`g = 1.5`$ 时 $`\hat{c}_i = 4`$（峰值浪费 33.3%）；取 $`g = 1.25`$ 时 $`\hat{c}_i = 6`$（峰值浪费 20%）；取 $`g = 1.125`$ 时 $`\hat{c}_i = 10`$（峰值浪费 11.1%）。

应用 C：黄金比例 $`\phi`$ 内存复用门槛与 $`1/4`$ 缩容双侧势能。为何 Meta `FBVector` 与 MSVC 刻意放弃 $`g = 2`$ 而改用 $`g = 1.5`$ [[5]](https://github.com/facebook/folly/blob/main/folly/docs/FBVector.md)？假设向量每次扩容都向连续地址堆申请新块并释放旧块。第 $`k`$ 次扩容需要新块大小 $`C g^k`$，而此前所有已释放且不再活跃的连续旧块总和为 $`C(1 + g + \dots + g^{k-2}) = C\frac{g^{k-1} - 1}{g - 1}`$（第 $`k-1`$ 块在拷贝完成前仍需保留，无法复用）。要使前面累积释放的连续旧区域最终能装下新块，必须满足：

$$
\frac{g^{k-1} - 1}{g - 1} \ge g^k \quad (\text{对足够大 } k) \iff \frac{1}{g(g - 1)} > 1 \iff g^2 - g - 1 < 0 \iff g < \phi = \frac{1 + \sqrt{5}}{2} \approx 1.618034.
$$

只要 $`g \ge \phi`$（包括 $`g = 2`$），新申请的块永远大于历史上全部已释放旧块之和，分配器无法原地回填旧洞，向量地址只能一路向高地址漂移并留下碎片；而 $`g = 1.5 < \phi`$ 打破了这一不等式。

至于支持删除时的自动缩容，为防止第 1.3 节的边界往复抖动，必须在扩容点（负载因子 $`\alpha = n/m = 1`$）与缩容点之间留出滞回缓冲区：当 $`n = m`$ 时翻倍为 $`2m`$，仅当 $`n \le m/4`$ 时才减半为 $`m/2`$。构造分段双侧势能 [[2]](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/)：

$$
\Phi(n, m) = \begin{cases} 2n - m, & \text{if } n \ge m / 2, \\ m / 2 - n, & \text{if } n < m / 2. \end{cases}
$$

扩容后瞬间 $`n \approx m/2`$ 处势能为 0，缩容后瞬间 $`n = m_{\text{old}}/4 = m_{\text{new}}/2`$ 处势能同样归零。当 $`n`$ 往下跌破 $`m/2`$ 时，每次 `pop` 把势能抬升 1；待跌至 $`n = m/4`$ 时，势能恰好攒满 $`m/2 - m/4 = m/4`$，瞬间支付把 $`m/4`$ 个元素拷进新半长数组的全部代价，使得任意混合 `push`/`pop` 序列中每步 `push` 摊还 $`\le 3`$、每步 `pop` 摊还 $`\le 2`$。

### 3.3 定理 3：跳表期望查找代价与最优晋升概率 $`p^* = 1/e`$

定理 3（跳表最优晋升概率） [[9]](https://drum.lib.umd.edu/handle/1903/544)：对含 $`n`$ 个节点的跳表，令每层晋升概率为 $`p \in (0, 1)`$，忽略常数加项，一次成功查找的期望前向指针比较次数满足：

$$
\mathbb{E}[C(n, p)] \approx \frac{1}{p}\log_{1/p} n = \frac{1}{p \ln(1/p)} \cdot \ln n.
$$

其系数函数 $`\psi(p) = \frac{1}{p \ln(1/p)}`$ 在 $`p^* = 1/e \approx 0.3679`$ 处取得唯一全局最小值 $`\psi(1/e) = e \approx 2.7183`$，且严格满足对偶等式 $`\psi(1/4) = \psi(1/2) = 2/\ln 2 \approx 2.8854`$。

推导：从目标节点沿查找路径反向回溯（左移并尽量上爬）是最简捷的证明手段 [[9]](https://drum.lib.umd.edu/handle/1903/544)。回溯途中每到达一个节点：
- 以概率 $`p`$，该节点还有更高一层，因此回溯路径向上爬 1 层；
- 以概率 $`1 - p`$，该节点已达自身最高层，回溯路径只能向左走 1 步。

要从第 1 层爬到高度 $`L(n) = \log_{1/p} n`$（该层期望约剩 1 个节点），每爬升 1 层前平均需要尝试 $`1/p`$ 次抛硬币（含成功上爬那一步），对应 $`1/p`$ 次指针比较。乘以层数 $`L(n) = \frac{\ln n}{\ln(1/p)}`$，即得主项 $`\frac{1}{p\ln(1/p)} \ln n`$。

对分母 $`g(p) = -p \ln p`$ 求导令其为零：

$$
g'(p) = -(\ln p + 1) = 0 \iff \ln p = -1 \iff p^* = e^{-1} \approx 0.3679.
$$

又因为 $`g''(p) = -1/p < 0`$，$`g(p)`$ 在 $`(0,1)`$ 上严格凹，故 $`\psi(p) = 1/g(p)`$ 在 $`p^* = 1/e`$ 取唯一最小值 $`e`$。最后代入 $`p = 1/4`$ 与 $`p = 1/2`$：

$$
g(1/4) = -\frac{1}{4}\ln\!\left(\frac{1}{4}\right) = \frac{2\ln 2}{4} = \frac{\ln 2}{2} = -\frac{1}{2}\ln\!\left(\frac{1}{2}\right) = g(1/2).
$$

这一巧合直接解释了工业界为何偏爱 `p = 0.25`：它在查找比较次数上与 `p = 0.50` 完全打平（且仅比理论最优 `1/e` 高出 6.15%），却把每节点期望前向指针数从 $`\frac{1}{1-0.5} = 2.00`$ 砍到 $`\frac{1}{1-0.25} = 1.3333`$，立省三分之一指针内存。

### 3.4 定理 4：B+Tree 树高与 LSM-Tree 三项放大的解析模型

设外存存储 $`N`$ 条键值对，单条记录大小为 $`E`$ 字节，内部索引项（分隔键加页指针）大小为 $`K_p`$ 字节，磁盘页大小为 $`P`$ 字节。

B+Tree 指标 [[11]](https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf) [[12]](https://github.com/postgres/postgres/blob/master/src/backend/access/nbtree/README)：
随机均匀插入下，B-Tree 页分裂稳态平均填充率收敛于 $`\ln 2 \approx 0.6931`$（Andrew Yao 于 1978 年证明），因此空间放大均值约为 $`\mathrm{SA}_{\text{B+}} \approx 1/\ln 2 \approx 1.4427\times`$（最坏半满为 $`2.0\times`$）。有效内部扇出 $`F_{\text{eff}} = \lfloor (P / K_p)\ln 2 \rfloor`$，有效叶页容量 $`L_{\text{eff}} = \lfloor (P / E)\ln 2 \rfloor`$，叶页总数 $`N_{\text{leaf}} = \lceil N / L_{\text{eff}} \rceil`$，树高为：

$$
h = 1 + \left\lceil \log_{F_{\text{eff}}} N_{\text{leaf}} \right\rceil.
$$

冷缓存下一次点查需要 $`h`$ 次页读；内部节点总容量仅为叶层的 $`\approx 1/F_{\text{eff}}`$，常驻内存后点查只需 1 次叶页 I/O。但当一次随机单条更新落盘且无法与同页其他修改合并时，必须重写整页，页级写放大达 $`\mathrm{WA}_{\text{B+}} = P / E`$（尚未计入预写日志 WAL 与防页撕裂的 Doublewrite Buffer）。

LSM-Tree（Leveled vs Size-Tiered）指标 [[13]](https://www.cs.umb.edu/~poneil/lsmtree.pdf) [[16]](https://arxiv.org/abs/1812.07527)：
设内存 MemTable 刷盘基准大小为 $`M_0`$，层间容量放大倍率为 $`T \ge 2`$，总数据量 $`D = N \cdot E`$ 分布于 $`L = \lceil \log_T(D / M_0) \rceil`$ 层磁盘有序表（SSTable）：

- **Leveled LSM（如 RocksDB 默认策略）**：每层 $`i \in \{1, \dots, L\}`$ 仅维护 1 个键范围互不重叠的全局有序段（Sorted Run）。当第 $`i-1`$ 层满载并向第 $`i`$ 层合并时，最坏需重写容量为其 $`T`$ 倍的下层重叠区间，因此一条数据从 L0 沉到底层 $`L`$ 的最坏字节写放大为 $`\mathrm{WA}_{\text{lev}} \approx T \cdot L`$（均匀键分布重叠下均值为 $`\frac{T+1}{2} L`$）。各层总容量（含 $`M_0`$ 与 $`L`$ 层有序表）呈几何级数 $`M_0(1 + T + \dots + T^L)`$，最底层独占主体，空间放大上界极低：

$$
\mathrm{SA}_{\text{lev}} = \frac{\sum_{i=0}^{L} T^i}{T^L} < \frac{T}{T - 1}.
$$

当 $`T = 10`$ 时，$`\mathrm{SA}_{\text{lev}} \approx 10/9 = 1.111\times`$。点查时在无 Bloom Filter 情况下至多探查 $`L`$ 层；若为每个 SSTable 配置每键 $`b`$ 比特的均匀 Bloom Filter（回顾 [MATH-22](./22-combinatorics-hashing-and-probabilistic-ds.md)，最优假阳性率 $`p_{\text{bf}} = e^{-b(\ln 2)^2}`$），期望点查 I/O 骤降至 $`1 + L \cdot p_{\text{bf}}`$。Dayan 等人（Monkey，SIGMOD 2017）进一步利用拉格朗日乘子证明：将更多 Bloom 比特倾斜分配给较小的上层、给最大的底层分配较少比特，能把最坏空查（key 不存在）额外 I/O 从 $`L \cdot e^{-b(\ln 2)^2}`$ 压到 $`\frac{T^{T/(T-1)}}{T-1} e^{-b(\ln 2)^2}`$（所有层均配置过滤器时），直接消去层数因子 $`L`$ [[17]](https://cs-people.bu.edu/mathan/publications/sigmod17-dayan.pdf)。

- **Size-Tiered LSM（如 Cassandra STCS / RocksDB Universal）**：允许每层堆积最多 $`T - 1`$ 个彼此重叠的有序段，攒满后再一次性归并推入下一层。每条数据在每一层只被顺写一次，写放大锐减至 $`\mathrm{WA}_{\text{tier}} \approx L`$；但代价立竿见影——无过滤点查需探测 $`(T-1)L`$ 个有序段，带均匀 Bloom Filter 需 $`1 + (T-1)L \cdot p_{\text{bf}}`$ 次 I/O，且大合并期间需要高达 $`T\times`$（或稳态约 $`2\times`$）的临时冗余空间。

RUM 猜想（Read-Update-Memory Conjecture） [[14]](https://cs-people.bu.edu/mathan/publications/edbt16-athanassoulis.pdf)：Athanassoulis 等人在 EDBT 2016 将上述现象提炼为一个统一边界——任何存取方法都在读开销（R）、更新开销（U）与内存/存储开销（M）三轴之间受制于守恒式权衡，压低其中任意两项几乎必然抬高第三项：
- B+Tree 压低了 R，牺牲了随机 U 与页内碎片 M；
- Leveled LSM 压低了 M 与带 Bloom 时的 R，牺牲了后台合并 U；
- Size-Tiered LSM 把 U 压到最低，却推高了 R 与合并峰值 M；
- Bε-Tree 将内部节点（大小 $`B`$）的扇出压到 $`B^{\varepsilon}`$、其余 $`B - B^{\varepsilon}`$ 空间用作节点内写缓冲区（$`\varepsilon \in (0,1]`$），满刷时向单个子节点至少下推 $`(B - B^{\varepsilon})/B^{\varepsilon} \approx B^{1-\varepsilon}`$ 条消息，将批处理写放大降低 $`B^{1-\varepsilon}`$ 量级，把 B+Tree（$`\varepsilon = 1`$）与缓冲仓库树（Buffered Repository Tree，$`\varepsilon \to 0`$）连成了一条连续光谱 [[18]](https://www.usenix.org/system/files/login/articles/login_oct15_05_bender.pdf)。

---

## 第 4 章 · Python 数值实证与边界条件拆解

本章六组实验全部基于纯 Python 标准库编写并执行，所有表格与图中的数字均与脚本输出逐位一致。

### 4.1 渐近阶增长与硬件常数拐点复算

以典型现代 CPU 延迟量级建立两条对比模型：
- 模型 A（排序）：连续 L1 缓存插入排序 $`0.25\, n^2`$ ns 对比带辅助缓冲与递归开销的归并排序 $`3.0\, n\log_2 n`$ ns；
- 模型 B（查找）：连续数组顺序扫描 $`0.5\, n`$ ns 对比随机 L3/DRAM 指针跳转的二叉搜索树 $`45.0\, \log_2 n`$ ns。

精确求解首次反超整数规模：
- 插入排序 vs 归并排序：拐点在 $`n = 75`$（此时插入排序耗时 1,406.25 ns，归并排序耗时 1,401.48 ns）；在 $`n < 75`$ 的所有小数组上，$`O(n^2)`$ 全程领先。
- 顺序扫描 vs 指针 BST：拐点远在 $`n = 881`$（顺序扫描 440.50 ns，指针 BST 440.23 ns）；只要集合不超过数百条，在连续数组里从头扫一遍反而比维护平衡指针树更快。

下表展示规模跨过九个数量级时常见增长阶的拉开速度：

| 规模 $`n`$ | $`\log_2 n`$ | $`\sqrt{n}`$ | $`n \log_2 n`$ | $`n^2`$ |
|---|---|---|---|---|
| 10 | 3.32 | 3.16 | 33.2 | 100 |
| 100 | 6.64 | 10.00 | 664.4 | 10,000 |
| 1,000 | 9.97 | 31.62 | 9,965.8 | 1,000,000 |
| 10,000 | 13.29 | 100.00 | 132,877.1 | 100,000,000 |
| 1,000,000 | 19.93 | 1,000.00 | 19,931,568.6 | $`1.0 \times 10^{12}`$ |
| 1,000,000,000 | 29.90 | 31,622.78 | 29,897,352,854.0 | $`1.0 \times 10^{18}`$ |

小规模听硬件常数，大规模听渐近阶——这也是所有高性能库采用「外层低阶分治 + 底层阈值切换高阶连续内核」混合架构的定量依据。

### 4.2 主定理三种情形精确递推与 Strassen 拐点

对 $`n = 2^k`$（$`k = 0..10`$）逐层精确递推五组典型算法，全部与闭式解析解误差为零：
- 二分查找（情形 2）：$`T(n) = T(n/2) + 1,\; T(1)=1 \implies \log_2 n + 1`$；
- 归并排序（情形 2）：$`T(n) = 2T(n/2) + n,\; T(1)=0 \implies n\log_2 n`$；
- 朴素递归矩阵乘（情形 1）：$`T(n) = 8T(n/2) + n^2,\; T(1)=1 \implies 2n^3 - n^2`$；
- Strassen 矩阵乘（情形 1，$`\log_2 7 \approx 2.807355`$）：$`T(n) = 7T(n/2) + 4.5n^2,\; T(1)=1 \implies 7 \cdot 7^k - 6 \cdot 4^k`$；
- 几何减半（情形 3）：$`T(n) = T(n/2) + n,\; T(1)=1 \implies 2n - 1`$。

| 规模 $`n`$ | 二分查找 | 归并排序 | 朴素矩阵乘 | Strassen 矩阵乘 | Strassen / 朴素 | 几何减半 |
|---|---|---|---|---|---|---|
| 2 | 2 | 2 | 12 | 25 | 2.0833× | 3 |
| 8 | 4 | 24 | 960 | 2,017 | 2.1010× | 15 |
| 32 | 6 | 160 | 64,512 | 111,505 | 1.7284× | 63 |
| 128 | 8 | 896 | 4,177,920 | 5,666,497 | 1.3563× | 255 |
| 256 | 9 | 2,048 | 33,488,896 | 39,960,391 | 1.1932× | 511 |
| 512 | 10 | 4,608 | 268,173,312 | 280,902,385 | 1.0475× | 1,023 |
| 1,024 | 11 | 10,240 | 2,146,435,072 | 1,971,035,287 | 0.9183× | 2,047 |

在 $`n = 512`$ 时，Strassen 的总标量运算次数仍比朴素乘法多 4.75%；直到 $`n = 1,024`$ 才首次以 0.9183 倍实现反超。此外，对 Akra-Bazzi 不对称递推 BFPRT（$`T(n) = T(\lfloor n/5 \rfloor) + T(\lfloor 7n/10 \rfloor) + n`$，边界 $`n \le 10`$ 时 $`T(n) = n`$）递推至 $`n = 10^6`$：由于 $`1/5 + 7/10 = 0.9 < 1`$，临界指数 $`p < 1`$，线性合并项主导整棵树，实测比值 $`T(n)/n`$ 在 $`n = 10^2, 10^3, 10^4, 10^5, 10^6`$ 处依次为 4.0800、5.8650、7.1247、7.9960 与 8.6138，严格受限于理论渐近上界 $`1 / (1 - 0.9) = 10`$。

### 4.3 摊还势能验证：二进制计数器、四档增长因子与缩容抖动

二进制计数器：对 0 连续执行 $`N = 1,024`$ 次加 1，单步最大翻转 11 位（从 1023 进位到 1024），每一步的势能摊还代价 $`\hat{c}_i = c_i + s_2(i) - s_2(i-1)`$ 经脚本断言全部严格等于 2；总翻转次数精确等于 $`2 \times 1024 - s_2(1024) = 2,047`$，均值 1.9990 位/次。

动态数组四档增长因子：模拟连续 $`N = 100,000`$ 次尾部追加，覆盖 CPython（~1.125）、Go 大切片（1.25）、MSVC/FBVector（1.5）与 GCC/libc++（2.0）四种工业选择：

| 增长因子 $`g`$ | 扩容次数 | 总拷贝次数 | 实测均摊拷贝 | 理论锯齿区间 $`[\frac{1}{g-1}, \frac{g}{g-1}]`$ | 摊还总代价 $`\hat{c}_i`$ | 峰值浪费内存 | 是否满足 $`g < \phi`$ 复用 |
|---|---|---|---|---|---|---|---|
| 1.125 | 85 | 822,913 | 8.2291 | [8.00, 9.00] | 10.00 | 11.11% | 是 |
| 1.25 | 49 | 481,922 | 4.8192 | [4.00, 5.00] | 6.00 | 20.00% | 是 |
| 1.50 | 29 | 276,492 | 2.7649 | [2.00, 3.00] | 4.00 | 33.33% | 是 |
| 2.00 | 18 | 131,071 | 1.3107 | [1.00, 2.00] | 3.00 | 50.00% | 否 |

四档实测均摊拷贝全部精确落入理论锯齿带 $`[1/(g-1),\, g/(g-1)]`$（之所以落在区间内部而非下界，是因为 $`N = 100,000`$ 并非精确的扩容前夕点）。对 $`g = 2.0`$ 从 $`i = 1`$ 到 1,024 逐一检验 $`\Phi_i = 2i - m_i`$，全部 1,024 步满足 $`\Phi_i \ge 0`$ 且 $`\hat{c}_i \le 3`$。

缩容抖动反例 vs 1/4 滞回修复：从满载边界 $`n = m = 256`$ 出发，交替执行 200 次 `push` 与 `pop`：
- **1/2 立即缩容**：每一步都触发重分配，共扩容/缩容 200 次，总工作量 51,400，单步均值 257.00（即 $`\Theta(n)`$）；
- **1/4 滞回缩容**：仅在第 1 步扩容至 512，随后 199 次交替操作全部在 $`n \in \{256, 257\}`$ 的安全区内零拷贝完成，总重分配仅 1 次，总工作量 456，单步均值 2.28（差距达 112.7 倍）。

在完整的 512 次连续 `push` 接 512 次连续 `pop` 排空测试中，双侧势能函数 $`\Phi(n,m)`$ 全程非负，断言验证所有 `push` 的摊还代价上限为 3.0，所有 `pop` 的摊还代价上限为 2.0。

### 4.4 跳表晋升概率 $`p`$ 的解析扫描与随机仿真

在固定随机种子下分别构建 $`N \in \{1000, 10000, 50000\}`$ 的跳表，对 $`p = 0.25`$ 与 $`p = 0.50`$ 各运行 2,000 次随机点查：

| 规模 $`N`$ | 晋升概率 $`p`$ | 观测最高层 | 理论 $`\log_{1/p} N`$ | 实测均指针数 | 理论 $`\frac{1}{1-p}`$ | 实测均比较数 | 理论主项 $`\frac{1}{p}\log_{1/p} N`$ |
|---|---|---|---|---|---|---|---|
| 1,000 | 0.25 | 6 | 4.98 | 1.3420 | 1.3333 | 16.25 | 19.93 |
| 1,000 | 0.50 | 11 | 9.97 | 1.9600 | 2.0000 | 18.18 | 19.93 |
| 10,000 | 0.25 | 9 | 6.64 | 1.3286 | 1.3333 | 23.70 | 26.58 |
| 10,000 | 0.50 | 14 | 13.29 | 2.0113 | 2.0000 | 24.77 | 26.58 |
| 50,000 | 0.25 | 10 | 7.80 | 1.3333 | 1.3333 | 28.36 | 31.22 |
| 50,000 | 0.50 | 16 | 15.61 | 1.9998 | 2.0000 | 29.11 | 31.22 |

![跳表取 p = 0.25 与 0.50 查找系数相同，却省下三分之一指针](assets/23-complexity-recurrences-and-amortized-analysis/fig-04.svg)

实证结果与定理 3 严丝合缝：在 $`N = 50,000`$ 时，$`p = 0.25`$ 的平均指针数收敛至 1.3333，比 $`p = 0.50`$ 的 1.9998 整整减少 33.3%，同时因树高从 16 层压到 10 层、顶部空跳减少，实际平均比较次数（28.36）反而略优于 $`p = 0.50`$（29.11）。

### 4.5 外存块 I/O 模型：多路归并如何改写排序代价

设待排序数据集 64 GiB，可用内存缓冲 $`M = 1`$ GiB，磁盘块 $`B = 64`$ KiB，则总块数 $`N/B = 1,048,576`$，内存可容 $`M/B = 16,384`$ 块，初始内存排序后产出 $`N/M = 64`$ 个有序段，最大多路归并扇入为 $`M/B - 1 = 16,383`$。

- **朴素块级 2 路归并**：需 $`\lceil\log_2(1,048,576)\rceil = 20`$ 轮全量读写，总块 I/O 达 41,943,040 次；
- **先产 64 个 1 GiB 有序段再做 2 路归并**：需 $`1 + \lceil\log_2 64\rceil = 7`$ 轮读写，总块 I/O 降为 14,680,064 次；
- **Aggarwal-Vitter 最优 $`(M/B - 1)`$-路归并**：64 个有序段远小于最大扇入 16,383，只需 1 轮读入排序 + 1 轮 64 路合并 = 2 轮全量读写，总块 I/O 压至 4,194,304 次，较 2 路有序段归并提速 3.5 倍、较朴素块级 2 路归并提速 10.0 倍。

这就是所有数据库外部排序和分布式 Shuffle 引擎极力榨干归并扇入的数学动因：对数底数从 2 换成 $`M/B`$ 后，64 GiB 甚至数十 TiB 数据的排序都能压进两三遍顺序扫盘之内。

### 4.6 B+Tree 与两类 LSM-Tree 的跨规模对比与 RUM 帕累托扫描

在统一口径下（单条键值 $`E = 128`$ B，B+Tree 索引项 $`K_p = 16`$ B，Yao 平均填充率 $`\ln 2 \approx 0.6931`$，LSM MemTable $`M_0 = 64`$ MiB，每键 10 bit Bloom Filter 对应假阳性率 $`p_{\text{bf}} = 0.00819`$），跨三个数量级（$`10^7, 10^8, 10^9`$ 键）复算核心指标：

| 规模 $`N`$（原始容量） | B+Tree 4K 树高 / 扇出 / 随机 WA | B+Tree 16K 树高 / 扇出 / 随机 WA | Leveled LSM（$`T=10`$）层数 / 最坏 WA（均值）/ SA / Bloom RA | Tiered LSM（$`T=10`$）WA / 无过滤 RA / Bloom RA |
|---|---|---|---|---|
| $`10^7`$（1.19 GiB） | 4 / 177 / 32× | 3 / 709 / 128× | 2 / 20×（11.0×）/ 1.111× / 1.0164 | 2× / 18 / 1.1475 |
| $`10^8`$（11.92 GiB） | 4 / 177 / 32× | 4 / 709 / 128× | 3 / 30×（16.5×）/ 1.111× / 1.0246 | 3× / 27 / 1.2212 |
| $`10^9`$（119.21 GiB） | 5 / 177 / 32× | 4 / 709 / 128× | 4 / 40×（22.0×）/ 1.111× / 1.0328 | 4× / 36 / 1.2949 |

注意两个关键数字：第一，B+Tree 在 10 亿键（119.21 GiB）规模下 16 KiB 页树高仍只有 4 层，且空间放大恒为 $`1/\ln 2 = 1.4427\times`$；第二，Leveled LSM 在配齐每键 10 bit Bloom Filter 后，10 亿键下的期望点查 I/O 仅为 1.0328 次（若进一步应用 Monkey 非均匀分配，空查最坏额外 I/O 从 $`4 \times 0.00819 = 0.0328`$ 压低至恒定的 0.0118 次）。

进一步在 $`N = 10^8`$ 键上扫描 LSM-Tree 层间倍率 $`T \in \{2, 4, 6, 8, 10, 16, 32\}`$，可直接绘出 RUM 猜想的帕累托前沿：

| 层倍率 $`T`$ | 层数 $`L`$ | Leveled WA（$`TL`$） | Leveled SA | Leveled 无过滤 RA | Tiered WA（$`L`$） | Tiered 空间峰值 | Tiered 无过滤 RA | Tiered Bloom RA |
|---|---|---|---|---|---|---|---|---|
| 2 | 8 | 16× | 2.000× | 8 | 8× | 2.0× | 8 | 1.0655 |
| 4 | 4 | 16× | 1.333× | 4 | 4× | 4.0× | 12 | 1.0983 |
| 6 | 3 | 18× | 1.200× | 3 | 3× | 6.0× | 15 | 1.1229 |
| 8 | 3 | 24× | 1.143× | 3 | 3× | 8.0× | 21 | 1.1720 |
| 10 | 3 | 30× | 1.111× | 3 | 3× | 10.0× | 27 | 1.2212 |
| 16 | 2 | 32× | 1.067× | 2 | 2× | 16.0× | 30 | 1.2458 |
| 32 | 2 | 64× | 1.032× | 2 | 2× | 32.0× | 62 | 1.5079 |

![调大 LSM 层倍率 T 会压低分片写放大，却推高分层写或无过滤读](assets/23-complexity-recurrences-and-amortized-analysis/fig-05.svg)

图 5 与上表直观呈现了 RUM 守恒约束：增大 $`T`$ 能让 Leveled 的空间放大一路压到 1.032×、层数降到 2 层，但写放大反手攀升至 64×（已达 B+Tree 4 KiB 随机写放大的两倍）；而在 Tiered 策略下，增大 $`T`$ 把写放大压到了惊人的 2×，代价却是无过滤读放大飙向 62 次、合并峰值空间膨胀到 32 倍。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】主流语言动态数组的增长因子分叉与防抖设计

表面上都是「几何扩容、均摊 $`O(1)`$」，四大主流语言与核心库在增长因子 $`g`$ 和缩容策略上却给出了各具针对性的数学解法：

1. **Meta Folly `FBVector` 与 MSVC（$`g = 1.5`$）vs GCC `libstdc++` / LLVM `libc++`（$`g = 2.0`$）**：Folly 官方设计文档明确证明了第 3.2 节的黄金比例不等式——凡是满足 $`g \ge \phi \approx 1.618`$ 的扩容序列，新块永远大于历史上全部已释放旧块之和，分配器无法复用早前的连续空洞 [[5]](https://github.com/facebook/folly/blob/main/folly/docs/FBVector.md)。因此 `FBVector` 与 MSVC `std::vector` 放弃 2 倍扩容而采用 1.5 倍，用每步多付 1 单位摊还代价（$`\hat{c}`$ 从 3 升至 4）换取分配器复用能力与峰值浪费从 50% 降到 33.3%。
2. **Go `runtime/slice.go` 的平滑分段退火**：Go 1.18 引入了以 `threshold = 256` 为界的平滑分段扩容策略（后于 Go 1.22 抽离为独立的 `nextslicecap` 函数）——小切片（`oldCap < 256`）直接 2 倍扩容以减少初始重分配次数；超过 256 后改为 `newcap += (newcap + 3 * 256) >> 2`，随着容量增大平滑过渡到 1.25 倍 [[6]](https://github.com/golang/go/blob/master/src/runtime/slice.go)。这相当于把小规模的拷贝敏感区与大规模的内存浪费敏感区拆开治理，既保留 $`O(1)`$ 摊还，又避免了大数组动辄多占一倍堆内存。
3. **CPython `Objects/listobject.c`（$`g \approx 1.125`$）**：Python 列表对象在 `list_resize` 中按 `new_allocated = ((size_t)newsize + (newsize >> 3) + 6) & ~(size_t)3` 计算新容量，大列表渐近增长因子约 $`9/8 = 1.125`$ [[7]](https://github.com/python/cpython/blob/main/Objects/listobject.c)。因为 Python 列表只存指针（拷贝 8 字节指针成本低），而解释器进程往往同时存活海量列表，把峰值空间浪费压到 11.1% 远比少做几次指针 `memcpy` 划算。
4. **Rust `std::vec::Vec` 的显式缩容契约**：Rust 标准库文档保证 `push` 均摊 $`O(1)`$，但特意规定 `pop` 与 `clear` 绝不自动缩容，仅在调用方主动调用 `shrink_to_fit` 或 `shrink_to` 时释放多余容量 [[8]](https://doc.rust-lang.org/std/vec/struct.Vec.html)。这在接口设计层面彻底根除了边界往复导致的 $`\Theta(n)`$ 缩容抖动。

### 5.2 【公开案例】Redis 有序集合为何用 `p = 0.25` 跳表替代红黑树

Redis 的有序集合（Sorted Set，支撑排行榜、延迟队列与范围分页）在 `src/t_zset.c` 中选择了跳表而非红黑树或 AVL 树，并在 `src/server.h` 中将参数硬编码为 `ZSKIPLIST_P = 0.25` 与 `ZSKIPLIST_MAXLEVEL = 32` [[10]](https://github.com/redis/redis/blob/unstable/src/t_zset.c)。

这两个常量背后有三条严密的数学理由：
- **容量上限刚好匹配 64 位地址空间**：当 $`p = 1/4`$ 时，达到第 32 层需要 $`(1/0.25)^{32} = 4^{32} = 2^{64}`$ 个节点，源码注释直白写明「对 $`2^{64}`$ 个元素已经足够」；
- **指针内存节省三分之一且不损比较次数**：如定理 3 与第 4.4 节所示，$`p = 0.25`$ 与 $`p = 0.50`$ 的渐近查找比较系数严格同为 2.8854（仅比理论极值 $`1/e`$ 高 6.15%），却把每个节点的前向指针数组从平均 2.00 项压到 1.3333 项，在以内存成本为核心瓶颈的 KV 缓存中收益立竿见影；
- **范围扫描与工程简洁性**：跳表底层本身就是有序双向链表，执行 `ZRANGE` 只需定位起点后沿第 1 层顺序扫过，无需红黑树中序遍历的回溯指针；同时跳表节点变更仅影响局部前驱指针，免去了复杂的旋转平衡代码。

### 5.3 【公开案例】MySQL/RocksDB 对比 InnoDB 的 RUM 实战与 Monkey 优化

2017 年 Siying Dong 等人在 CIDR 2017 发表了关于 RocksDB 空间放大优化的经典工业报告 [[15]](https://www.cidrdb.org/cidr2017/papers/p82-dong-cidr17.pdf)。研究团队针对 Flash SSD 在大规模 OLTP 场景中「容量先于 IOPS 触顶」的现实约束，系统性把 RocksDB（MyRocks）与 MySQL 默认的 B+Tree 引擎 InnoDB 放到 TPC-C、LinkBench 及线上生产库中对照：
- **空间放大减半**：B+Tree 引擎因页内碎片（平均约 69% 填充率）、页对齐与固定页压缩困难，长期运行后空间开销居高不下；而 RocksDB 通过 Leveled Compaction（$`T = 10`$ 下理论空间放大 $`\approx 1.111\times`$）叠加动态层大小调整（Dynamic Level Size，让最底层始终贴紧实际数据规模，避免上层未满时比例失调），在 TPC-C、LinkBench 与生产库实测中将存储占用压到 InnoDB 的一半以下，同时保持了与之持平甚至更优的 OLTP 吞吐 [[15]](https://www.cidrdb.org/cidr2017/papers/p82-dong-cidr17.pdf)。
- **读放大用少量内存换回**：RocksDB 为每个 SSTable 挂接常驻内存的 Bloom Filter，把多层的磁盘点查过滤掉 99% 以上。随后学术界与工业界又沿着 Dayan 等人 Monkey 论文的拉格朗日最优分配思路演进——把有限的 Bloom 内存更多倾斜给容量仅为总数据 1%–10% 的上层 SSTable，用极小的内存增量抹掉最坏空查对层数 $`L`$ 的线性依赖 [[17]](https://cs-people.bu.edu/mathan/publications/sigmod17-dayan.pdf)。

![B+Tree 与两类 LSM 在读、写、空间三轴各有取舍](assets/23-complexity-recurrences-and-amortized-analysis/fig-06.svg)

图 6 把 B+Tree、Leveled LSM、Size-Tiered LSM 与 Bε-Tree 放到同一张 RUM 对照矩阵中：没有哪一种索引在所有维度同时胜出，架构师的真正工作是识别业务瓶颈落在读延迟、SSD 擦写寿命还是存储容量，再把系统落到帕累托前沿的对应位置。

### 5.4 【示意】大模型检索增强（RAG）混合索引的 RUM 预算与势能防抖

以下为按机制构造的示意算例。设想一个面向代码与知识库的实时大模型 RAG 检索平台，需维护 $`10^8`$ 条文档切片（每条含元数据、原文摘要与压缩向量），同时面临两股截然不同的流量：后台知识库持续高频流式入库更新（写密集），前端大模型推理请求按元数据过滤并做低延迟点查与近似近邻召回（读延迟敏感）。

直接用本章四套数学工具拆解系统设计：
1. **外存主索引按 RUM 选型**：若直接把高频更新的文档元数据和倒排贴表塞进 16 KiB 页的 B+Tree，每条 128 B 更新都会引发 128 倍整页随机写放大，迅速打满 SSD 擦写带宽；改用 $`T = 10`$ 的 Leveled LSM 存储元数据与正文，将空间放大压在 1.11× 附近，并配置每键 10 bit 的非均匀 Bloom Filter（Monkey 思路），使前端按文档 ID 精确拉取上下文的磁盘点查维持在 1.02 次 I/O 左右。
2. **后台 Compaction 与摊还延迟解耦**：LSM-Tree 的顺序写均摊代价低，但突发的大层 Compaction 会瞬间抢占 SSD 带宽并拉高前端 P99 延迟（[MATH-21](./21-queueing-theory-and-performance.md) 讨论过突发服务方差如何放大排队尾部）。工程上用势能法思路把后台合并拆成细粒度子任务并用令牌桶限速（Pacing），相当于强制把势能泄洪均匀分摊到日常时间片中，防止尖峰穿透 SLA。
3. **内存向量缓冲区采用滞回扩缩容**：增量向量缓存池在批量入库时按 1.5 倍几何扩容（小于黄金比例 $`\phi`$，便于堆内存复用且控制峰值浪费在 33% 以内）；当离线索引构建完成释放旧批次时，仅在占用率跌破 25% 且经过冷静窗口后才触发缩容，避免高峰期在容量阈值边缘来回抖动。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：摊还复杂度 $`O(1)`$ 和平均复杂度 $`O(1)`$ 是一回事吗？**

完全不同。平均复杂度依赖输入分布假设（例如假设哈希键均匀随机、或快速排序输入排列等概率），一旦遭遇恶意构造的对抗输入（如哈希碰撞攻击），平均保证就会失效。摊还复杂度不依赖任何概率分布，它是对最坏情况下的任意操作序列给出的确定性总代价上界——哪怕对手故意挑选最坏的插入序列，2 倍扩容动态数组在 $`N`$ 次 `push` 上的总步数也绝对不可能超过 $`3N`$。

**Q2：既然摊还代价已经是 $`O(1)`$，为什么高实时服务还要在扩容或 LSM Compaction 时担心 P99 延迟？**

摊还分析封顶的是序列总和 $`\sum c_i`$，并不承诺单步延迟 $`c_i`$ 有常数上界。当动态数组在 $`10^7`$ 规模触发一次扩容拷贝，或 LSM-Tree 在 L0 文件堆积过多触发写停顿（Write Stall）时，单次请求的延迟仍可能高达几十毫秒，直接击穿微服务的 P99 尾延迟目标。若业务要求严格单步最坏 $`O(1)`$，就需要把一次性搬迁拆成增量迁移（如 Redis 字典的渐进式 rehash：每次请求顺手搬移一两个桶），用「去摊还（De-amortization）」换取确定性尾延迟。

**Q3：既然 B+Tree 的 16 KiB 页随机写放大高达 128×，为什么绝大多数核心关系数据库（PostgreSQL、InnoDB）仍以 B+Tree 为默认索引？**

因为真实 OLTP 业务并非纯均匀随机单条写：第一，Buffer Pool 会把热门页留在内存中合并数十甚至数百次修改后再异步刷脏，实际落盘写放大远低于最坏值 $`P/E`$；第二，B+Tree 叶子页内天然按键严格有序且无多版本重叠段，范围扫描（`BETWEEN`、`ORDER BY ... LIMIT`）只需顺序扫过相邻叶页，而 LSM-Tree 做短范围扫描时往往要同时合并多层 SSTable（Bloom Filter 无法加速任意范围扫描，除非额外引入前缀过滤器）；第三，关系数据库需要高并发的细粒度行锁与事务隔离，Lehman-Yao B-Tree 经过数十年工程打磨已极其成熟 [[12]](https://github.com/postgres/postgres/blob/master/src/backend/access/nbtree/README)。

**Q4：主定理里 $`T(n) = 2T(n/2) + n\log n`$ 为什么能直接套情形 2 得到 $`\Theta(n\log^2 n)`$，而 $`T(n) = 2T(n/2) + n/\log n`$ 却不行？**

因为扩展版主定理情形 2 要求合并项 $`f(n) = \Theta(n^{\log_b a} \log^k n)`$ 中的指数 $`k \ge 0`$。对 $`n\log n`$，$`k = 1 \ge 0`$，逐层求和 $`\sum_{m=1}^{\log n} m = \Theta(\log^2 n)`$ 成立；而对 $`n/\log n`$，$`k = -1`$，逐层求和落在了调和级数 $`\sum_{m=1}^{\log n} \frac{1}{m} = \Theta(\ln\log n)`$ 上，既不像 $`k \ge 0`$ 那样多乘一个 $`\log n`$，也不像情形 1 那样存在多项式衰减 $`n^{-\varepsilon}`$。遇到 $`k < 0`$ 或非多项式差距时，直接画递归树求和或套 Akra-Bazzi 积分最稳妥。

**Q5：外存排序和索引都强调高扇出 $`M/B`$ 或 $`B`$，那把 B+Tree 页大小从 4 KiB 无脑调大到 256 KiB 是不是总能更快？**

恰恰相反，页大小本身存在倒 U 形拐点。把页调大到 256 KiB 虽能把树高再压低半层，但会同时恶化三件事：单条随机更新的写放大 $`P/E`$ 膨胀 64 倍；点查读取一条 128 B 记录被迫从 SSD 搬回 256 KiB（读带宽浪费）；页内二分查找与页级锁争用加剧，且半满页浪费的绝对字节数成倍放大。因此主流数据库大多将页大小锁在 4 KiB、8 KiB（PostgreSQL）或 16 KiB（InnoDB）的甜蜜区。

### 6.2 工程师复杂度与存储权衡自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 模型与常数 | 瓶颈在 CPU 指令、L1/DRAM 缓存还是外存块 I/O | 对百级小数组硬用指针树或重分治 |
| 2 | 递推主导层 | 分治公比 $`r = a/b^d`$ 大于、等于还是小于 1 | 误把根主导当 $`O(n\log n)`$ 或漏算常数拐点 |
| 3 | 摊还与尾部 | 业务能否容忍均摊背后的单步扩容/合并毛刺 | 未做渐进迁移导致 P99 周期性尖峰 |
| 4 | 扩容因子 | 动态容器增长因子是否权衡了拷贝、浪费与内存复用 | 大缓冲区 2 倍扩容触发 OOM 或堆碎片 |
| 5 | 缩容滞回 | 支持缩容的容器是否在扩容点与缩容点间留够滞回带 | 半满即缩容导致边界交替请求退化为 $`\Theta(n)`$ |
| 6 | 随机结构 | 跳表/哈希参数是否核对过指针内存与期望比较次数 | 盲选 `p = 0.5` 多耗 50% 指针内存 |
| 7 | 外存扇入 | 外部排序与批处理是否用满 $`M/B`$ 路归并扇入 | 2 路外排反复全盘读写拖慢十倍 |
| 8 | RUM 权衡 | 索引选型是否对齐读/写/空间主矛盾并配齐 Bloom 预算 | 写多读少用无缓冲 B+Tree，或 LSM 漏配 Bloom |

---

## 延伸阅读

- **概率数据结构与 Bloom Filter 推导**：[MATH-22｜日常系统与算法工程｜组合计数、哈希与概率数据结构：生日悖论、Bloom Filter 与 HyperLogLog](./22-combinatorics-hashing-and-probabilistic-ds.md) 给出了本篇 LSM-Tree 依赖的 Bloom Filter 最优位宽 $`m`$ 与假阳性率 $`e^{-b(\ln 2)^2}`$ 的严格微积分推导。
- **队列排队与尾部延迟放大**：[MATH-21｜日常系统与算法工程｜排队论与系统性能数学：利特尔法则、M/M/c、可扩展定律与限流](./21-queueing-theory-and-performance.md) 解释了为何均摊 $`O(1)`$ 背后偶发的扩容或 Compaction 尖峰会经 Kingman 方差项把系统 P99 延迟成倍拉长。
- **图算法复杂度与网络流**：[MATH-24｜日常系统与算法工程｜图论、依赖调度与网络流：拓扑排序、最短路、最小割与二分图匹配](./24-graph-theory-scheduling-and-network-flows.md) 将接续本篇的渐近与摊还工具，分析 Tarjan 强连通分量、Dijkstra 堆优化与 Dinic 分层增广的精确时间上界。

---

## 参考文献

[1] Donald E. Knuth. The Art of Computer Programming, Volume 1 & Volume 3 (1998) [https://www-cs-faculty.stanford.edu/~knuth/taocp.html](https://www-cs-faculty.stanford.edu/~knuth/taocp.html)

[2] Erik Demaine, Srini Devadas, and Nancy Lynch. MIT 6.046J Design and Analysis of Algorithms (2015) [https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/)

[3] Jeff Erickson. Algorithms (2019) [https://jeffe.cs.illinois.edu/teaching/algorithms/](https://jeffe.cs.illinois.edu/teaching/algorithms/)

[4] Daniel D. Sleator and Robert E. Tarjan. Amortized Efficiency of List Update and Paging Rules (1985) [https://www.cs.cmu.edu/~sleator/papers/amortized-efficiency.pdf](https://www.cs.cmu.edu/~sleator/papers/amortized-efficiency.pdf)

[5] Meta Folly Engineering. FBVector Design Notes (2024) [https://github.com/facebook/folly/blob/main/folly/docs/FBVector.md](https://github.com/facebook/folly/blob/main/folly/docs/FBVector.md)

[6] Go Team. Go Runtime Slice Allocation: src/runtime/slice.go (2025) [https://github.com/golang/go/blob/master/src/runtime/slice.go](https://github.com/golang/go/blob/master/src/runtime/slice.go)

[7] Python Software Foundation. CPython List Implementation: Objects/listobject.c (2025) [https://github.com/python/cpython/blob/main/Objects/listobject.c](https://github.com/python/cpython/blob/main/Objects/listobject.c)

[8] Rust Project Developers. Rust Standard Library std::vec::Vec Documentation (2025) [https://doc.rust-lang.org/std/vec/struct.Vec.html](https://doc.rust-lang.org/std/vec/struct.Vec.html)

[9] William Pugh. A Skip List Cookbook (1990) [https://drum.lib.umd.edu/handle/1903/544](https://drum.lib.umd.edu/handle/1903/544)

[10] Redis Contributors. Redis Sorted Set Skip List Implementation: src/t_zset.c (2025) [https://github.com/redis/redis/blob/unstable/src/t_zset.c](https://github.com/redis/redis/blob/unstable/src/t_zset.c)

[11] Jeffrey Scott Vitter. Algorithms and Data Structures for External Memory (2008) [https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf](https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf)

[12] PostgreSQL Global Development Group. Lehman-Yao B-Tree Implementation README: src/backend/access/nbtree/README (2025) [https://github.com/postgres/postgres/blob/master/src/backend/access/nbtree/README](https://github.com/postgres/postgres/blob/master/src/backend/access/nbtree/README)

[13] Patrick O'Neil, Edward Cheng, Dieter Gawlick, and Elizabeth O'Neil. The Log-Structured Merge-Tree (LSM-Tree) (1996) [https://www.cs.umb.edu/~poneil/lsmtree.pdf](https://www.cs.umb.edu/~poneil/lsmtree.pdf)

[14] Manos Athanassoulis, Michael S. Kester, Lukas M. Maas, Radu Stoica, Stratos Idreos, Anastasia Ailamaki, and Mark Callaghan. Designing Access Methods: The RUM Conjecture (2016) [https://cs-people.bu.edu/mathan/publications/edbt16-athanassoulis.pdf](https://cs-people.bu.edu/mathan/publications/edbt16-athanassoulis.pdf)

[15] Siying Dong, Mark Callaghan, Leonidas Galanis, Dhruba Borthakur, Tony Savor, and Michael Stumm. Optimizing Space Amplification in RocksDB (2017) [https://www.cidrdb.org/cidr2017/papers/p82-dong-cidr17.pdf](https://www.cidrdb.org/cidr2017/papers/p82-dong-cidr17.pdf)

[16] Chen Luo and Michael J. Carey. LSM-based Storage Techniques: A Survey (2020) [https://arxiv.org/abs/1812.07527](https://arxiv.org/abs/1812.07527)

[17] Niv Dayan, Manos Athanassoulis, and Stratos Idreos. Monkey: Optimal Navigable Key-Value Store (2017) [https://cs-people.bu.edu/mathan/publications/sigmod17-dayan.pdf](https://cs-people.bu.edu/mathan/publications/sigmod17-dayan.pdf)

[18] Michael A. Bender, Martin Farach-Colton, William Jannen, Rob Johnson, Bradley C. Kuszmaul, Donald E. Porter, Jun Yuan, and Yang Zhan. An Introduction to Bε-trees and Write-Optimization (2015) [https://www.usenix.org/system/files/login/articles/login_oct15_05_bender.pdf](https://www.usenix.org/system/files/login/articles/login_oct15_05_bender.pdf)

---

上一篇：[MATH-22｜日常系统与算法工程｜组合计数、哈希与概率数据结构：生日悖论、Bloom Filter 与 HyperLogLog](./22-combinatorics-hashing-and-probabilistic-ds.md) · [目录](./README.md) · 下一篇：[MATH-24｜日常系统与算法工程｜图论、依赖调度与网络流：拓扑排序、最短路、最小割与二分图匹配](./24-graph-theory-scheduling-and-network-flows.md)
