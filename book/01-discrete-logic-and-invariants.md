# MATH-01｜工程数学底座｜离散逻辑、状态机与不变量：为什么程序正确性是数学归纳

> **一句话**：程序运行的每一步都是离散状态空间中的确定性或非确定性跃迁；单机算法的正确性本质上是对循环不变量的强数学归纳，而分布式系统的无锁收敛本质上是状态在并半格偏序上的单调爬升。
>
> 🎯 **这篇解决什么问题**：
> - 为什么十几行、教材里证明过正确的 `Arrays.binarySearch` 会在 JDK 里潜伏约九年，直到数组逼近 $`2^{30}`$ 才触发越界崩溃；
> - 为什么权限清单为空时 `all(check(p) for p in [])` 会静默返回 `True`，以及取反复合条件时为何极易写错 `and` 与 `or`；
> - 为什么 Lamport 标量时钟给出 $`L(a_3)=3 < L(b_3)=4`$ 却不能说明两者有因果先后，而向量时钟可以精确识别并发；
> - 为什么一条普通正则表达式能让全球 WAF 节点在几秒内耗尽 CPU，以及为什么幂等、交换、结合三律是 CRDT 无锁收敛的代数地基。
>
> 阅读路径与实证说明：第 1 章以三个工程困惑引出问题；第 2–3 章建立布尔矩阵、偏序、状态机与并半格形式化定义并推导两条核心定理；第 4 章以纯 Python 标准库给出六组实证；第 5–6 章剖析两起公开事故、多 Agent 编排示意与直觉 Q&A。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（布尔边界与空真）**：量词德摩根对偶 $`\neg(\forall x \in S, P(x)) \iff \exists x \in S, \neg P(x)`$ 强制要求空集上的全称命题取真（空真），因此凡要求「至少有一条有效规则」的鉴权逻辑都必须显式校验集合非空。
- **结论 2（偏序与矩阵表示）**：有限偏序 $`(S, \preceq)`$ 对应满足自反、反对称与传递幂等（$`\mathbf{M}^2 = \mathbf{M}`$）的布尔上三角矩阵；传递归约产出 Hasse 覆盖边，Kahn 算法在线性时间内给出合法线性扩展或检出依赖环 [[5]](https://doi.org/10.1145/368996.369025)。
- **结论 3（逻辑时钟与向量时钟）**：Lamport 标量时钟只保证单向推论 $`a \to b \implies L(a) < L(b)`$ [[6]](https://doi.org/10.1145/359545.359563)，必然错判并发；向量时钟通过 $`p`$ 维乘积偏序实现保序同构 $`a \to b \iff V(a) < V(b)`$ [[7]](https://vs.inf.ethz.ch/publ/papers/VirtTimeGlobStates.pdf)。
- **结论 4（循环不变量即强归纳）**：Floyd-Hoare 三步法加良基变体递减等价于强数学归纳 [[2]](https://doi.org/10.1145/363235.363259) [[3]](https://doi.org/10.1090/psapm/019/0235771)；JDK `Arrays.binarySearch` 溢出表明，数学整数 $`\mathbb{Z}`$ 上的归纳步落入 32 位模环后会在 $`\mathrm{low}+\mathrm{high} > 2^{31}-1`$ 时击穿边界 [[1]](https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/)。
- **结论 5（并半格与无锁收敛）**：状态型 CRDT 实现强最终一致性（SEC）的充要地基是并半格（幂等、交换、结合）加单调更新 [[12]](https://doi.org/10.1017/CBO9780511809088) [[13]](https://doi.org/10.1007/978-3-642-24550-3_29)，但数学收敛不自动防御物理时钟偏斜导致的语义覆盖。

本篇是全书六大核心维度中「抽象与不变量（Structure & Invariant）」的起点，承接后续 [MATH-02](./02-formal-verification-and-proof-thinking.md) 的类型系统与 TLA+/Lean 形式化验证；本文建立的「单调变体保证终止」与「偏序不动点」思维，也将在 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的 Banach 压缩映射与 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 的贝尔曼算子中以连续形式再度汇合。

![按自反对称传递三轴拆解，才能选对离散顺序模型](assets/01-discrete-logic-and-invariants/fig-01.svg)

| 章节 | 核心问题 | 关键数学工具 | 工程落点 |
|---|---|---|---|
| 第 1 章 | 边界、顺序与合并为何频频失效 | 隐含前提、空真、偏序坍缩 | 空列表越权、索引溢出、并发错序 |
| 第 2 章 | 如何统一刻画逻辑、偏序、时钟与自动机 | 德摩根律、布尔矩阵、Hasse 边、DFA/NFA | 构建 DAG、向量时钟、非回溯正则 |
| 第 3 章 | 迭代正确性与无锁收敛的数学定理是什么 | Hoare 三元组、强归纳、并半格三律 | 二分 $`\lfloor\log_2 N\rfloor+1`$ 与 CRDT 收敛 |
| 第 4 章 | 六组机制的精确数值边界如何复算 | 32 位补码、线性扩展、Thompson 仿真 | 复现溢出、并发误判、指数回溯 |
| 第 5 章 | 前提失真在生产与 AI 编排中有何后果 | 模环、回溯树 vs 状态集、DAG 并行 | JDK 溢出、Cloudflare 宕机、多 Agent |
| 第 6 章 | 高频直觉误区如何澄清、上线查什么 | 覆盖率 vs 归纳、SEC vs 共识 | 八项离散结构评审自检表 |

---

## 第 1 章 · 动机与直觉：为什么工程上会在边界、顺序和状态里反复撞墙

许多线上故障并不发生在复杂的业务规则里，反而藏在十几行基础代码和最朴素的合并逻辑中。把下面三个典型困惑并排放在一起，就能看到它们共享同一个数学根源：工程师默认套用了某种离散结构的性质，却漏掉了它的前提边界。

### 1.1 动机算例一：十几行二分查找为何在 JDK 里潜伏约九年

给定升序数组 $`A[0..N-1]`$ 与目标值 `key`，二分查找每轮取中点 `mid = (low + high) / 2`，将待查闭区间砍半。Jon Bentley 在《Programming Pearls》第五章里用循环不变量证明过这段代码；然而 2006 年 6 月，Joshua Bloch 公开披露 JDK 的 `java.util.Arrays.binarySearch` 与 Bentley 书中的版本都含同一个整数溢出缺陷，在 JDK 里潜伏了约九年才因超大规模数组调用抛出 `ArrayIndexOutOfBoundsException` 暴露 [[1]](https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/)。

当数组长度达到 $`2^{30} = 1,073,741,824`$ 以上且目标落在右半段时，`low + high` 会越过 32 位有符号整数上限 $`2^{31}-1 = 2,147,483,647`$。例如在 `low = 1,500,000,000`、`high = 2,000,000,000` 时，数学和 3,500,000,000 在 32 位补码下回绕成 `-794,967,296`，除以 2 后 `mid = -397,483,648`。数学整数域里成立的中点区间关系 $`\mathrm{low} \le \lfloor(\mathrm{low}+\mathrm{high})/2\rfloor \le \mathrm{high}`$ 在模算术里瞬间破裂。

### 1.2 动机算例二：空列表绕过校验与取反写错的条件门

考察常见的权限检查写法：`all(scope in user_scopes for scope in required_scopes)`。一旦配置漏填导致 `required_scopes == []`，该函数静默返回 `True`，把未受保护的接口直接放行。这并非 Python 独有的怪癖，SQL、Rust 与一阶逻辑全部如此，因为空集上的全称量词必须为真才能维持逻辑对偶自洽。另一类高频失误是条件取反：把快路径 `(hit and not expired) or fallback` 改成早退卫语句时，若随手写成 `not hit and expired and not fallback` 而漏翻 `and` 与 `or`，缓存命中且过期的请求就会漏过校验。

### 1.3 动机算例三：把并发偏序硬压成单一数字的代价

单机单线程的操作天然构成全序（任意两步必分先后）；但在跨机房异步网络里，三台节点只通过消息通信，事件之间只存在因果偏序。若仅用单一递增整数给事件打标，就会把原本不可比较的并发事件硬排先后；若在超时重试下把增量 `+Δ` 直接累加到标量计数器，重复投递就会破坏计数准确度。无锁多副本收敛需要把状态放到偏序之上的并半格结构中。

这三个工程坑共同指向一条主线：用布尔逻辑与量词定死边界，用关系矩阵与状态机框定合法空间，用循环不变量与强归纳守住单机迭代，用并半格三律把单机不变量推广到分布式收敛。

---

## 第 2 章 · 形式化定义与矩阵/结构视角：逻辑、偏序、状态机与半格

### 2.1 布尔代数、德摩根律与一阶谓词量词

布尔代数由集合 $`B = \{0, 1\}`$ 与合取 $`\land`$、析取 $`\lor`$、否定 $`\neg`$ 构成，满足交换律、结合律、吸收律、同一律（$`a \land 1 = a, a \lor 0 = a`$）、互补律（$`a \land \neg a = 0, a \lor \neg a = 1`$）以及双分配律：

$$
a \land (b \lor c) = (a \land b) \lor (a \land c), \qquad a \lor (b \land c) = (a \lor b) \land (a \lor c)
$$

工程条件重构最依赖的是德摩根律：

$$
\neg(a \land b) \equiv (\neg a) \lor (\neg b), \qquad \neg(a \lor b) \equiv (\neg a) \land (\neg b)
$$

对第 1 章的快路径条件 $`F = (h \land \neg e) \lor f`$ 连续施加德摩根律与双重否定消去，可直接得到无差错的早退条件 $`\neg F \equiv (\neg h \lor e) \land \neg f`$。

推广到集合 $`S`$ 上的谓词 $`P: S \to \{0,1\}`$，全称量词 $`\forall x \in S, P(x)`$ 即广义合取 $`\bigwedge_{x \in S} P(x)`$，存在量词 $`\exists x \in S, P(x)`$ 即广义析取 $`\bigvee_{x \in S} P(x)`$，二者服从量词对偶律：

$$
\neg\bigl(\forall x \in S,\, P(x)\bigr) \iff \exists x \in S,\, \neg P(x), \qquad \neg\bigl(\exists x \in S,\, P(x)\bigr) \iff \forall x \in S,\, \neg P(x)
$$

这直接证明了空真（Vacuous Truth）的必然性：当 $`S = \emptyset`$ 时，空集里找不到任何反例 $`x`$ 满足 $`\neg P(x)`$，故右侧存在命题必为 `False`；为保持对偶律成立，左侧 $`\forall x \in \emptyset, P(x)`$ 只能取 `True`。从代数看，合取的单位元是 1（`True`）、析取的单位元是 0（`False`），就像空和为 0、空积为 1，保证集合并集拆分式 $`\forall x \in (S_1 \cup S_2), P(x) \iff (\forall x \in S_1, P(x)) \land (\forall x \in S_2, P(x))`$ 在空分片下不失真。工程中需要「存在至少一条规则且全部通过」时，必须显式写为 $`(S \neq \emptyset) \land (\forall x \in S, P(x))`$。

### 2.2 二元关系的矩阵视角：等价类、偏序、Hasse 图与拓扑排序

有限集合 $`S`$（$`|S|=n`$）上的二元关系 $`R \subseteq S \times S`$ 可唯一表示为 $`n \times n`$ 布尔矩阵 $`\mathbf{M} \in \{0,1\}^{n \times n}`$（$`M_{ij}=1 \iff (s_i,s_j) \in R`$）。定义布尔矩阵乘积 $`(\mathbf{A} \otimes \mathbf{B})_{ij} = \bigvee_{k=1}^{n}(A_{ik} \land B_{kj})`$，关系的四条核心公理立刻变成四条矩阵判据：

1. **自反性**：$`\forall x,\, xRx \iff \mathbf{I} \le \mathbf{M}`$（主对角线全 1）；
2. **对称性**：$`xRy \implies yRx \iff \mathbf{M} = \mathbf{M}^\top`$；
3. **反对称性**：$`(xRy \land yRx) \implies x=y \iff \mathbf{M} \odot \mathbf{M}^\top \le \mathbf{I}`$（$`\odot`$ 为逐元素与，非对角处不能成对为 1）；
4. **传递性**：$`(xRy \land yRz) \implies xRz \iff \mathbf{M}^2 \le \mathbf{M}`$（若同时自反，则等价于幂等式 $`\mathbf{M}^2 = \mathbf{M}`$）。

按这三条轴分叉（见 fig-01），二元关系分为两大基石：

- **等价关系（自反、对称、传递）**：将集合划分为互不相交的等价类，支撑哈希分桶、并查集与缓存键归一；
- **偏序关系（自反、反对称、传递）**：记作偏序集 $`(S, \preceq)`$，允许存在不可比元素对 $`x \parallel y`$；若任意两元素都可比，则退化为全序。

在有限偏序中，若 $`u \prec v`$ 且不存在中间元素 $`w`$ 满足 $`u \prec w \prec v`$，称 $`v`$ 覆盖 $`u`$（$`u \lessdot v`$）。去掉全部自环与可经传递推导的捷径边后，仅由覆盖边组成的极小有向无环图称为 Hasse 图（传递归约）。

![偏序可达矩阵满足幂等律，传递归约只留七条覆盖边](assets/01-discrete-logic-and-invariants/fig-02.svg)

图 fig-02 展示了一个六节点构建依赖图（`A:core` 到 `F:gw`）。原始声明含 8 条边，其中 `A -> D` 可经 `A -> B -> D` 推导而冗余。左图自反传递闭包 $`\mathbf{M}_{\preceq}`$ 呈严格上三角且满足 $`\mathbf{M}_{\preceq}^2 = \mathbf{M}_{\preceq}`$，15 对不同节点中 12 对可比、3 对不可比：`(B,C)`、`(B,E)` 与 `(D,E)`；右图 Hasse 覆盖矩阵剔除红叉处的 `A -> D`，仅剩 7 条覆盖边。

把偏序嵌入一条保持所有依赖先后的全序，称为线性扩展或拓扑排序。Arthur Kahn（1962）的入度队列算法 [[5]](https://doi.org/10.1145/368996.369025) 反复弹出入度为 0 的节点并扣减其出邻接节点入度：当队列为空时，若输出节点数等于 $`|V|`$ 即得合法拓扑序；若小于 $`|V|`$，剩余子图每个节点入度至少为 1，确定性证明图中存在依赖环。偏序的线性扩展一般不唯一，fig-02 的 3 对不可比节点恰对应 5 种合法拓扑序（见第 4.3 节）。

### 2.3 分布式因果偏序：Lamport 逻辑时钟 vs 向量时钟

Leslie Lamport（1978）在异步分布式系统中定义了「先于发生（Happens-Before）」严格偏序 $`\to`$ [[6]](https://doi.org/10.1145/359545.359563)：（1）同进程内先执行者先于后执行者；（2）消息发送先于对应接收；（3）满足传递闭包。若既无 $`a \to b`$ 也无 $`b \to a`$，则称两者并发（$`a \parallel b`$）。

Lamport 标量时钟 $`L(e) \in \mathbb{N}^+`$ 规定本地/发送事件自增 1、接收消息时取 $`\max(L_{\text{local}}, t_m) + 1`$，满足单向时钟条件 $`a \to b \implies L(a) < L(b)`$。但它把高维偏序压进了一维自然数全序，逆命题不成立，必然制造虚假先后。

Friedemann Mattern（1989）[[7]](https://vs.inf.ethz.ch/publ/papers/VirtTimeGlobStates.pdf)（以及 Colin Fidge 1988）提出 $`p`$ 维向量时钟 $`V(e) \in \mathbb{N}^p`$：进程 $`P_i`$ 仅对第 $`i`$ 维自增，收到携带向量 $`\mathbf{w}`$ 的消息时逐分量取最大值后再将第 $`i`$ 维加 1：

$$
\mathbf{v}_i[k] \leftarrow \max\bigl(\mathbf{v}_i[k],\, \mathbf{w}[k]\bigr)\quad (\forall k), \qquad \mathbf{v}_i[i] \leftarrow \mathbf{v}_i[i] + 1
$$

在逐分量乘积偏序 $`\mathbf{u} \le \mathbf{v} \iff \forall k,\, u_k \le v_k`$ 与 $`\mathbf{u} < \mathbf{v} \iff (\mathbf{u} \le \mathbf{v}) \land (\mathbf{u} \neq \mathbf{v})`$ 下，向量时钟与因果偏序严格保序同构：

$$
a \to b \iff V(a) < V(b), \qquad a \parallel b \iff \neg\bigl(V(a) \le V(b)\bigr) \land \neg\bigl(V(b) \le V(a)\bigr)
$$

![Lamport 标量时钟会错判并发，向量时钟保序同构](assets/01-discrete-logic-and-invariants/fig-03.svg)

图 fig-03 绘出了三节点十事件轨迹：共 31 对因果有序对与 14 对并发对。节点 `P0` 上的 `a3`（$`L=3,\; V=(3,0,0)`$）与 `P1` 上的 `b3`（$`L=4,\; V=(2,3,0)`$）并无因果联系，Lamport 标量 $`3 < 4`$ 看似有先后，向量时钟则在第一维 $`3 > 2`$、第二维 $`0 < 3`$，直接判为不可比并发。14 对并发事件中有 10 对被标量错排先后，而向量时钟在全部 90 个有序事件对上零误差同构。

### 2.4 有限状态机（DFA / NFA）与不变量守卫

按 Michael Sipser 的标准定义 [[16]](https://math.mit.edu/~sipser/book.html)，确定性有限状态机（DFA）是五元组 $`M = (Q, \Sigma, \delta, q_0, F)`$，其中 $`\delta: Q \times \Sigma \to Q`$。以布尔转移矩阵 $`\mathbf{T}_\sigma \in \{0,1\}^{|Q|\times|Q|}`$ 表达，读入串 $`\sigma_1\cdots\sigma_k`$ 后的状态向量即连乘 $`\mathbf{q}_k^\top = \mathbf{q}_0^\top \mathbf{T}_{\sigma_1}\cdots\mathbf{T}_{\sigma_k}`$。

非确定性有限状态机（NFA）将转移放宽为 $`\delta: Q \times (\Sigma \cup \{\varepsilon\}) \to \mathcal{P}(Q)`$。Rabin 与 Scott（1959）通过子集构造法证明 NFA 与 DFA 识别的正则语言完全相同 [[8]](https://doi.org/10.1147/rd.32.0114)，但静态 DFA 最坏可达 $`2^{|Q|}`$ 个状态。工程实现由此分出两条截然不同的复杂度路径：

- **回溯式 NFA**：沿路径树深度优先尝试，失败回退；因为不合并同一输入位置抵达的重复状态，最坏耗时呈指数级 $`O(2^n)`$。
- **Thompson 状态集模拟（1968）** [[9]](https://doi.org/10.1145/363347.363387)：逐字符在线维护当前活跃状态子集 $`S_t \subseteq Q`$ 及其 $`\varepsilon`$-闭包。由于 $`|S_t| \le |Q|`$，相当于逐字符做布尔矩阵-向量乘，总时间严格锁定在 $`O(|Q|\cdot n)`$（即 Russ Cox 强调的 $`O(mn)`$ 线性时间 [[10]](https://swtch.com/~rsc/regexp/regexp1.html)）。

推广到一般协议或算法状态机，设从初态 $`q_0`$ 经任意合法转移可达的状态集合为 $`\mathrm{Reach}(q_0)`$，则系统安全不变量 $`I(q)`$ 就是集合包含约束 $`\mathrm{Reach}(q_0) \subseteq \{q \in Q : I(q)\}`$——所有非法状态必须留在不可达区域之外。

---

## 第 3 章 · 核心定理推导：强数学归纳、循环不变量与并半格收敛

### 3.1 Floyd-Hoare 公理系统与循环不变量的强归纳等价性

Floyd（1967）的归纳断言与良基停机法 [[3]](https://doi.org/10.1090/psapm/019/0235771)、Hoare（1969）的公理化三元组 $`\{P\}\, C \, \{Q\}`$ [[2]](https://doi.org/10.1145/363235.363259) 与 Dijkstra（1975）的最弱前置条件 [[4]](https://doi.org/10.1145/360933.360975) 共同把程序正确性归约成了数学归纳。若 $`P`$ 成立时执行 $`C`$ 只要停机就必满足 $`Q`$，称为部分正确性；若同时保证必然停机，则称为全正确性。

**定理 1（循环全正确性与强数学归纳等价定理）**
设循环 $`W \equiv (\mathbf{while}\; B \;\mathbf{do}\; S)`$ 在前置条件 $`P`$ 下启动。若存在状态谓词 $`I`$（循环不变量）与非负整数函数 $`V: \Sigma \to \mathbb{N}`$（循环变体）满足：
1. **初始化**：$`P \implies I`$；
2. **保持**：$`\{I \land B\}\, S \, \{I\}`$；
3. **终止推论**：$`(I \land \neg B) \implies Q`$；
4. **良基严格递减**：对任意 $`v_0 \in \mathbb{N}`$，有 $`\{I \land B \land V = v_0\}\, S \, \{0 \le V < v_0\}`$（且单轮 $`S`$ 自身终止）。

则 $`W`$ 必在有限步内终止，且终止时满足 $`Q`$。

**证明**

先证部分正确性：记执行 $`k`$ 轮后的状态为 $`\sigma_k`$。由条件 1 得 $`I(\sigma_0)`$ 成立（归纳基）；若第 $`k`$ 轮前 $`I(\sigma_k)`$ 与 $`B(\sigma_k)`$ 均成立，执行 $`S`$ 后由条件 2 得 $`I(\sigma_{k+1})`$ 成立（归纳步）。故一旦在第 $`T`$ 轮因 $`\neg B(\sigma_T)`$ 退出，必有 $`I(\sigma_T) \land \neg B(\sigma_T)`$，由条件 3 推出 $`Q(\sigma_T)`$。

再以强数学归纳法证终止：对 $`n \in \mathbb{N}`$，记 $`\Phi(n)`$ 为「任意满足 $`I(\sigma) \land V(\sigma)=n`$ 的状态必在有限步内退出循环」。设对一切 $`0 \le m < n`$，$`\Phi(m)`$ 均成立。考察 $`V(\sigma)=n`$ 的状态：若 $`\neg B(\sigma)`$ 则 0 步结束；若 $`B(\sigma)`$，执行一次 $`S`$ 到达 $`\sigma'`$，由条件 2、4 知 $`I(\sigma')`$ 且 $`0 \le V(\sigma') < n`$，套用强归纳假设 $`\Phi(V(\sigma'))`$ 即知后续有限步终止，加上本步仍为有限步。于是 $`\Phi(n)`$ 对一切 $`n \in \mathbb{N}`$ 成立，初态至多经 $`V(\sigma_0)`$ 轮必然停机。证毕。

这一证明把任意长度的动态执行轨迹压缩成了四条静态单步验证条件：只要单步保持且变体严格掉台阶，就不可能存在反例或死循环。

### 3.2 二分查找全正确性证明与收缩上界推导

考察安全中点写法的闭区间二分查找：

```python
def binary_search(arr: list[int], key: int) -> int:
    low, high = 0, len(arr) - 1
    while low <= high:
        mid = low + (high - low) // 2
        if arr[mid] < key:
            low = mid + 1
        elif arr[mid] > key:
            high = mid - 1
        else:
            return mid
    return -(low + 1)
```

假设前置条件 $`P`$：数组长度 $`N \ge 0`$、满足全序非降 $`A[0] \le \dots \le A[N-1]`$，且下标运算无溢出。取循环不变量 $`I(\mathrm{low}, \mathrm{high})`$ 与变体 $`L = \mathrm{high} - \mathrm{low} + 1`$（约定 $`\mathrm{low}=\mathrm{high}+1`$ 时切片为空）：

$$
I(\mathrm{low}, \mathrm{high}) \equiv \bigl(0 \le \mathrm{low} \le \mathrm{high} + 1 \le N\bigr) \;\land\; \bigl(\mathrm{key} \in A[0..N-1] \iff \mathrm{key} \in A[\mathrm{low}..\mathrm{high}]\bigr)
$$

按定理 1 逐条核验：

1. **初始化**：$`\mathrm{low}=0,\; \mathrm{high}=N-1`$，有 $`0 \le 0 \le N \le N`$ 且区间覆盖全数组，$`I`$ 成立，$`L_0 = N`$。
2. **保持与变体收缩**：进入循环体时 $`L = \mathrm{high}-\mathrm{low}+1 \ge 1`$。令 $`d = \mathrm{high}-\mathrm{low} = L - 1 \ge 0`$，因 $`0 \le \lfloor d/2 \rfloor \le d`$，故 $`\mathrm{low} \le \mathrm{mid} \le \mathrm{high}`$ 绝不越界。
   - 若 $`A[\mathrm{mid}] = \mathrm{key}`$，直接返回合法下标。
   - 若 $`A[\mathrm{mid}] < \mathrm{key}`$，设 $`\mathrm{low}' = \mathrm{mid}+1`$。由升序传递性，左半段均小于 `key`，成员等价性不变，新长度 $`L' = d - \lfloor d/2 \rfloor = \lceil d/2 \rceil = \lfloor L/2 \rfloor`$。
   - 若 $`A[\mathrm{mid}] > \mathrm{key}`$，设 $`\mathrm{high}' = \mathrm{mid}-1`$。同理右半段均大于 `key`，成员等价性不变，新长度 $`L' = \lfloor d/2 \rfloor = \lfloor (L-1)/2 \rfloor \le \lfloor L/2 \rfloor`$。
   两种分支统一满足 $`0 \le L' \le \lfloor L/2 \rfloor < L`$。
3. **终止推论**：退出时 $`\mathrm{low} > \mathrm{high}`$ 与不变量 $`\mathrm{low} \le \mathrm{high}+1`$ 共同锁定 $`\mathrm{low} = \mathrm{high}+1`$，待查区间为空，故 $`\mathrm{key} \notin A[0..N-1]`$，返回 `-(low + 1)`。
4. **精确步数上界**：反复利用 $`\lfloor \lfloor x/2 \rfloor / 2 \rfloor = \lfloor x/4 \rfloor`$，得第 $`k`$ 步后剩余长度

$$
L_k \le \left\lfloor \frac{N}{2^k} \right\rfloor
$$

取 $`k^* = \lfloor \log_2 N \rfloor + 1`$ 时 $`2^{k^*} > N`$，必有 $`L_{k^*} = 0`$，最坏比较次数不超过 $`\lfloor \log_2 N \rfloor + 1`$（与 Knuth TAOCP 第三卷第 6.2.1 节一致 [[15]](https://www-cs-faculty.stanford.edu/~knuth/taocp.html)）。

![循环不变量守卫状态机，中点溢出一步即击穿边界](assets/01-discrete-logic-and-invariants/fig-04.svg)

图 fig-04 将上述证明画成守卫状态机：正常路径被锁定在实线闭环内，而 JDK 旧代码 `(low + high) / 2` 打开了一条红色虚线逃逸边——一旦求和溢出为负，状态立即越过 `MID_SAFE` 掉入崩溃态。图 fig-05 则给出 $`N=1024`$ 的精确收缩曲线：线性扫描 10 步后还剩 1014 个元素，而二分查找经 `1024 -> 512 -> ... -> 1` 逐轮折半，10 步压成单点、第 11 步结束；规模放大到 $`2^{30}`$ 时最坏也仅需 31 次比较。

![二分区间每步严格折半，十步把千级数组压成单点](assets/01-discrete-logic-and-invariants/fig-05.svg)

### 3.3 并半格与 CRDT 强最终一致性（SEC）的充要代数推导

单机循环靠变体单调下降保证终止，分布式多副本则靠状态在偏序格上单调上升保证收敛。按 Davey 与 Priestley 的序-代数等价定理 [[12]](https://doi.org/10.1017/CBO9780511809088)，并半格（Join-Semilattice）有两种等价刻画：

- **序理论刻画**：偏序集 $`(S, \preceq)`$ 中任意两元素 $`x, y`$ 均有唯一最小上界 $`x \sqcup y`$；
- **代数刻画**：二元运算 $`\sqcup: S \times S \to S`$ 满足幂等律（$`x \sqcup x = x`$）、交换律（$`x \sqcup y = y \sqcup x`$）与结合律（$`(x \sqcup y) \sqcup z = x \sqcup (y \sqcup z)`$）。

由代数三律定义 $`x \preceq y \iff (x \sqcup y = y)`$，即可逐条导出偏序公理：幂等律给自反性；交换律给反对称性（$`y = x \sqcup y = y \sqcup x = x`$）；结合律给传递性（$`x \sqcup z = x \sqcup (y \sqcup z) = (x \sqcup y) \sqcup z = y \sqcup z = z`$）；且易验 $`x \sqcup y`$ 正是唯一最小上界。

这三条公理恰好一一抵消异步网络的三种异常：幂等律吸收至少一次投递造成的重复消息，交换律吸收乱序到达，结合律吸收多跳 Gossip 的任意分批聚合。

**定理 2（状态型 CRDT 强最终一致性定理，Shapiro et al. 2011 [[13]](https://doi.org/10.1007/978-3-642-24550-3_29)）**
设各副本状态取自并半格 $`(S, \preceq, \sqcup)`$，每个本地更新 $`u`$ 单调膨胀（$`s \preceq u(s)`$），接收远端状态按 $`s \leftarrow s \sqcup s'`$ 合并。则任意两个在乱序、重复与多跳传递下汇入了同一有限状态快照集合 $`\mathcal{U}`$ 的副本，必然收敛到完全相同的状态 $`\bigsqcup_{s \in \mathcal{U}} s`$。

**证明**

交换律与结合律保证有限集合 $`\mathcal{U}`$ 无论按何种顺序和括号分组连续施加 $`\sqcup`$，结果唯一确定为 $`\bigsqcup \mathcal{U}`$；幂等律保证同一状态重复合并若干次不改变结果；本地更新的单调性保证若过时快照 $`s_{\text{old}} \preceq s_{\text{new}}`$ 与较新快照同时到达，必有 $`s_{\text{old}} \sqcup s_{\text{new}} = s_{\text{new}}`$，陈旧状态被自动吸收而不回退。故两副本最终状态必全等。证毕。

对比两种经典构造 [[14]](https://inria.hal.science/inria-00555588/document)：

- **G-Counter**：$`m`$ 个副本维护向量 $`\mathbf{x} \in \mathbb{N}^m`$，副本 $`i`$ 只递增 $`x_i`$，合并取逐分量最大值 $`(\mathbf{x} \sqcup \mathbf{y})_i = \max(x_i, y_i)`$，总计数为 $`\sum_i x_i`$。逐分量 `max` 构成严格并半格，任何乱序重试都不丢不重。
- **LWW-Element-Set**：维护添加时间戳表 $`A(k)`$ 与删除时间戳表 $`R(k)`$，合并按 $`(\mathrm{ts}, \mathrm{node\_id})`$ 取最大（破平规则确定，如 $`A(k) \ge R(k)`$ 判存在）。它同样满足半格三律、必然收敛，但若时间戳取自未同步的物理时钟，时钟偏快节点的旧删除会覆盖因果上更晚的新添加。

![幂等交换结合三律齐备，分布式合并才能无锁收敛](assets/01-discrete-logic-and-invariants/fig-06.svg)

图 fig-06 横向对照了四种结构：并半格保证的是副本一致收敛，而收敛结果是否符合业务因果意图，仍取决于状态编码是否保留了因果信息。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下六组实证全部仅使用 Python 标准库，结果与配套验算脚本输出逐位一致。

### 4.1 布尔恒等式与空真对偶

用 `itertools.product` 穷举全部 4 组二元真值指派与 8 组三元真值指派，德摩根律与双分配律全数通过。对空列表 `empty = []`：

```python
empty: list[int] = []
forall_empty = all(x > 0 for x in empty)   # True
exists_empty = any(x <= 0 for x in empty)  # False
assert (not forall_empty) == exists_empty  # True
```

若强行改写 `all([])` 返回 `False`，就会直接打破 `not all(P) == any(not P)`，让所有按德摩根律改写的条件分支出现语义分叉。

### 4.2 二分查找不变量全步校验与 32 位整型溢出

脚本在每轮迭代前后断言边界、成员等价性与 $`L' \le \lfloor L/2 \rfloor < L`$，并用 32 位补码回绕与向零截断模拟 Java 的 `(low + high) / 2`：

```python
def int32_wrap(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x

low, high = 1_500_000_000, 2_000_000_000
overflow_sum = int32_wrap(low + high)            # -794_967_296
buggy_mid = int(overflow_sum / 2)                # -397_483_648
safe_mid_diff = low + (high - low) // 2          # 1_750_000_000
safe_mid_ushr = ((low + high) & 0xFFFFFFFF) >> 1 # 1_750_000_000
```

| 验算项目 | 输入场景 | 实测精确输出 | 数学依据 |
|---|---|---|---|
| 穷举不变量校验 | $`N=100`$ 奇数数组，全 202 个命中与间隙键 | 202/202 通过，最大步数 7 | $`\lfloor \log_2 100 \rfloor + 1 = 7`$ |
| 千级数组最坏收缩 | $`N=1024`$，查超界键 9999 | 11 步，`L` 依次 `1024,512,...,1,0` | $`L_k \le \lfloor 1024/2^k \rfloor`$ |
| 十亿级数组最坏步数 | $`N=2^{30}=1,073,741,824`$ | 最大比较次数 31 | $`\lfloor \log_2 2^{30} \rfloor + 1 = 31`$ |
| 32 位补码加法溢出 | `low=1.5e9, high=2.0e9` | 真和 3,500,000,000 回绕为 -794,967,296 | 越过 $`2^{31}-1=2,147,483,647`$ |
| JDK 原版中点公式 | 32 位有符号 `(low + high) / 2` | `mid = -397,483,648` | 击穿 $`\mathrm{low} \le \mathrm{mid} \le \mathrm{high}`$ |
| 两种安全修复公式 | `low + (high-low)//2` 与无符号右移 `>>> 1` | 均输出 1,750,000,000 | 全非负 32 位下标域无溢出 |
| 触发溢出最小数组长度 | `low = high = 2^{30}` 时和达 $`2^{31}`$ | $`N = 2^{30}+1 = 1,073,741,825`$ | 与 Bloch 披露量级吻合 |

`(low + high) >>> 1` 之所以成立，是因为两个不超过 $`2^{31}-1`$ 的非负整数之和最大为 $`2^{32}-2`$，不会越出 32 位无符号整数上限，逻辑右移 1 位恰等于无符号除以 2；而 `low + (high - low) // 2` 进一步摆脱了位宽依赖，在 C++ 迭代器等类型上同样适用。

### 4.3 六节点构建 DAG：布尔矩阵、Kahn 排序与线性扩展计数

在 fig-02 的六节点构建图（8 条原始边，含冗余边 `A -> D`）上实测得到：

- 偏序可达矩阵 $`\mathbf{M}_{\preceq}`$ 满足自反、反对称与幂等 $`\mathbf{M}_{\preceq}^2 = \mathbf{M}_{\preceq}`$；
- Hasse 传递归约自动剔除 `A -> D`，保留 7 条覆盖边；15 对不同节点中 12 对可比、3 对不可比：`('B','C')`、`('B','E')`、`('D','E')`；
- Kahn 正常排序输出 `['A', 'B', 'C', 'D', 'E', 'F']`；注入反向边 `F -> B` 后仅输出 `['A', 'C', 'E']`（3 < 6），精确锁定环路所在子图 `{B, D, F}`；
- 回溯穷举确认全图共有 5 种合法线性扩展：`ABCDEF`、`ABCEDF`、`ACBDEF`、`ACBEDF`、`ACEBDF`。

### 4.4 Lamport 时钟 vs 向量时钟并发检出

在 fig-03 的三节点十事件执行上，对比全部 $`10 \times 9 = 90`$ 个不同有序事件对：

| 节点 | 事件序列 | Lamport 标量 $`L(e)`$ | 向量时钟 $`V(e)`$ |
|---|---|---|---|
| `P0` | `a1`, `a2`, `a3` | 1, 2, 3 | `(1,0,0)`, `(2,0,0)`, `(3,0,0)` |
| `P1` | `b1`, `b2`, `b3`, `b4` | 1, 3, 4, 7 | `(0,1,0)`, `(2,2,0)`, `(2,3,0)`, `(2,4,3)` |
| `P2` | `c1`, `c2`, `c3` | 1, 5, 6 | `(0,0,1)`, `(2,3,2)`, `(2,3,3)` |

全部 31 个真实因果对均满足 $`L(u)<L(v)`$ 与 $`V(u)<V(v)`$；14 对无序并发事件中有 10 对被 Lamport 标量赋了严格大小（如 `b1` 与 `a2` 为 `1 < 2`、`a3` 与 `b3` 为 `3 < 4`），而向量时钟在全部 90 对上零误报、零漏报。

### 4.5 回溯式 NFA 与 Thompson 状态集仿真复杂度对比

复现 Russ Cox 的病理正则 $`(a?)^n a^n`$ 匹配全 `a` 串 $`a^n`$ [[10]](https://swtch.com/~rsc/regexp/regexp1.html)，对比贪婪回溯调用数与 Thompson 状态集转移数：

| 参数 $`n`$ | 回溯式 NFA 调用数（$`2^{n+1}-1`$） | Thompson 状态集转移数（$`n(n+1)`$） | 步数倍率 |
|---|---|---|---|
| 5 | 63 | 30 | 2.1× |
| 10 | 2,047 | 110 | 18.6× |
| 15 | 65,535 | 240 | 273.1× |
| 20 | 2,097,151 | 420 | 4,993.2× |

输入仅 20 字节时，回溯调用就突破两百万次，是 Thompson 线性时间仿真的近五千倍。

### 4.6 G-Counter 半格断言与 LWW 时钟偏斜反例

在固定种子下生成 10,000 组四维随机向量三元组，G-Counter 逐分量 `max` 合并的幂等、交换、结合与单调上界断言 10,000/10,000 全部通过。三副本 `R0=(3,0,0)`、`R1=(0,5,0)`、`R2=(0,0,2)` 经历重复投递 `R1`、穿插本地自增与混入过时快照 `(3,0,0)` 后，沿不同 Gossip 顺序全部精确收敛到 `(4, 5, 4)`，总和 13。

在 LWW-Element-Set 反例中，真实时刻 t = 1000 ms 时时钟快 200 ms 的节点 A 删除 `"itemX"`（时间戳 1200），真实时刻 t = 1050 ms 时时钟准确的节点 B 重新添加 `"itemX"`（时间戳 1050）。两种合并顺序都收敛到相同状态 `add_ts = 1050, rem_ts = 1200`（强最终一致成立），但判定 `1050 >= 1200` 为 `False`，因果上更晚的添加被静默丢失。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开事故】JDK `Arrays.binarySearch` 潜伏约九年的整数溢出

2006 年 6 月 2 日，Joshua Bloch 公开复盘了 JDK `java.util.Arrays.binarySearch` 的中点溢出缺陷 [[1]](https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/)。他在文中指出：Jon Bentley 在《Programming Pearls》第五章里证明并测试过的二分查找（该书提到首个二分查找发表于 1946 年，首个对所有 $`n`$ 正确的版本直到 1962 年才出现 [[15]](https://www-cs-faculty.stanford.edu/~knuth/taocp.html)）与自己写入 JDK 的实现，同样栽在 `int mid = (low + high) / 2`。由于 1990 年代内存很少容纳十亿级数组，该漏洞在 JDK 中潜伏约九年后才在用户生产大数组（长度达 $`2^{30}`$ 以上）上触发 `ArrayIndexOutOfBoundsException`（C 语言下则是未定义的负下标越界）。Bloch 给出的标准修复正是 `low + ((high - low) / 2)` 或无符号右移 `(low + high) >>> 1`。

这起事故的核心数学教训是**代数域的偷换**：纸面证明默认变量属于保序无限整数环 $`\mathbb{Z}`$，而机器 32 位 `int` 实际运行在模环 $`\mathbb{Z}/2^{32}\mathbb{Z}`$ 上。凡在定宽机器数上做归纳证明，必须将「中间表达式不越界」写入前提（[MATH-14](./14-floating-point-precision-and-numerical-stability.md) 将继续剖析 IEEE 754 浮点破坏结合律的同类陷阱）。

### 5.2 【公开事故】Cloudflare 2019 年 7 月 2 日 WAF 正则回溯全球 27 分钟宕机

据 Cloudflare 官方事后复盘报告 [[11]](https://blog.cloudflare.com/details-of-the-cloudflare-outage-on-july-2-2019/)：2019 年 7 月 2 日 UTC 13:42，防火墙团队通过全局秒级 KV 系统 Quicksilver 推送了一条处于「模拟模式（仅匹配不拦截）」的 WAF 托管规则。数秒内，全球处理 HTTP/HTTPS 流量的 CPU 核心利用率攀升至接近 100%，全网域名大面积返回 502 错误；团队于 14:07 触发全局 WAF 终止开关，至 14:09 服务恢复，核心代理、CDN 与 WAF 中断 27 分钟（14:52 修复验证后恢复 WAF）。

直接诱因是一条 XSS 检测正则尾部包含嵌套通配 `.*(?:.*=.*)`：遇到不含 `=` 的输入串时，Lua WAF 底层采用的回溯式正则引擎在相邻 `.*` 之间发生灾难性回溯。官方复盘同时列出叠加诱因：此前降低 CPU 的重构意外移除了正则 CPU 保护；底层引擎缺少线性时间复杂度保证；CI 只测匹配功能未测 CPU 耗时；自依赖导致回滚链路变长。事后团队恢复 CPU 保护、人工审计了全部 3,868 条 WAF 规则，并在长期架构上弃用回溯引擎，转向基于 Ken Thompson 状态集算法 [[9]](https://doi.org/10.1145/363347.363387) 的非回溯线性时间引擎（与 Russ Cox 倡导的路线一致 [[10]](https://swtch.com/~rsc/regexp/regexp1.html)）。

这起事故把形式语言理论钉成了架构边界：NFA 与 DFA 的表达等价性绝不意味着回溯实现拥有线性时间；任何面向不可信外部输入的文本匹配，必须选型状态集去重（$`O(mn)`$）或确定性自动机引擎。

### 5.3 【示意】多 Agent 工具编排中的 DAG 偏序、状态机护栏与半格聚合

以下为按机制构造的示意算例。设想一个代码审查与修复多 Agent 编排器，规划器生成的六步子任务依赖图与第 4.3 节六节点 DAG 同构：`A`（解析仓库索引）完成后，`B`（静态类型检查）与 `C`（提取变更上下文）并发执行；`D`（生成补丁）依赖 `B` 与 `C`；`E`（检索历史缺陷）仅依赖 `C`；`F`（综合裁决）汇总 `D` 与 `E`。

离散数学底座在三个环节直接兜底系统稳定性：

1. **偏序校验与并行扇出**：执行前先跑 Kahn 拓扑排序，若模型幻觉出循环依赖（如 `F -> B`），输出长度小于节点总数即可零成本拦截；校验通过后按 Hasse 覆盖关系把三对不可比任务并发扇出，压缩端到端耗时。
2. **状态机护栏与良基变体防活锁**：为 Agent 的「规划 → 调工具 → 观察 → 修复」循环指定非负变体 $`V = B_{\text{budget}} - \text{steps\_used}`$，每次调用无论成败都扣减 $`V`$ 至少 1，按定理 1 封死死循环；工具白名单校验显式写成 `bool(allowed_tools) and all(t in allowed_tools for t in plan_tools)`，堵住空配置放行漏洞。
3. **并半格聚合抗重试**：并行子 Agent 的「缺陷集合」按集合并集聚合，「Token 消耗」按 G-Counter（按子 Agent 分槽、逐分量取 `max`）聚合。幂等、交换、结合三律保证即便某个回调被队列重放三次、乱序抵达，最终缺陷集与总 Token 消耗依然精确一致。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：单元测试已经做到 100% 分支覆盖率，为什么还需要循环不变量？**

分支覆盖率只说明每条 `if/else` 分支至少被某一个样本踩过，既不穷举状态组合，也不覆盖中间整数的全值域。JDK `Arrays.binarySearch` 用长度为 5 的数组就能跑满 100% 分支覆盖，却测不出 `low + high > 2^{31}-1`。循环不变量把无限输入验证压成单步代数保持检查，迫使人显式列出「有序性」「定宽无溢出」等前提；测试抓笔误，不变量封边界，二者互补。

**Q2：空真（`all([]) == True`）常引发越权漏洞，为什么语言不把 `all([])` 定义为 `False`？**

一旦把 `all([])` 改成 `False`，三条核心代数律会同时破裂：德摩根对偶 `not all(P) == any(not P)` 在空集失效；并集拆分 `all(S1 ∪ S2) == all(S1) and all(S2)` 被空分片破坏；初值 `ok = True` 的循环归约在零次迭代失效。正确做法是保持量词定义一致，在业务入口显式写 `len(S) > 0 and all(S)` 区分「无反例」与「有见证」。

**Q3：机房已经配了 NTP 甚至 PTP 时钟同步，物理时间戳能不能直接替代向量时钟？**

做日志粗排可以，做严格因果判定与冲突裁决不行。只要两节点间存在几十毫秒时钟偏斜或 NTP 阶跃回拨，物理时间戳就会违背真实因果偏序，像第 4.6 节 LWW 反例那样把晚发生的写入静默丢弃。除非底层具备带严格误差上界并执行提交等待的专用原子钟（如 TrueTime），否则在普通异步网络中仍需向量时钟或混合逻辑时钟保住因果偏序。

**Q4：CRDT 已经在数学上保证了强最终一致性，能否直接替代 Raft / Paxos 共识？**

不能。CRDT 换取分区可用性与无锁收敛的前提，是放弃跨副本的全局互斥不变量。像「账户余额不可透支为负」「最后一件库存只卖一人」这类**非单调全局安全约束**，两个被分区隔离的副本在本地各自放行后合并必然违约。单调可合并的状态（计数、协同文档、元数据集合）用 CRDT；非单调全局唯一约束（选主、扣款、分布式锁）仍必须走共识协议。

**Q5：既然 Rabin-Scott 定理证明 NFA 与 DFA 能力等价，为何不把所有正则都预编译成 DFA？**

表达等价不代表空间等价。子集构造法在最坏情况下会把 $`m`$ 个状态的 NFA 扩成 $`2^m`$ 个状态的静态 DFA（如「倒数第 $`k`$ 位为 `a`」需 $`2^k`$ 状态），内存迅速失控；且反向引用 `\1` 已超出正则语言，属于 NP 完全问题。工程折中正是 Thompson 在线状态集模拟（及 RE2、Rust `regex` 的懒加载缓存 DFA），以 $`O(m)`$ 空间和 $`O(mn)`$ 确定性时间消除指数回溯。

### 6.2 工程师离散结构自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 布尔与德摩根 | 取反条件是否同步翻转 `and`/`or` 与 `<`/`>=` | 相等边界落入错分支 |
| 2 | 空集与空真 | `all(...)` 与权限表为空时要求放行还是拒绝 | 漏验 `len(S) > 0` 越权 |
| 3 | 定宽整数 | 下标和与无符号差值是否会在 32/64 位回绕 | `(low+high)/2` 负下标 |
| 4 | 不变量与变体 | 每轮保持什么断言、哪个非负整数严格减小 | `low = mid` 死循环 |
| 5 | 偏序与环 | 依赖图是否跑过 Kahn 环检测与并行识别 | 运行期死锁或误串行化 |
| 6 | 因果与时钟 | 并发判定是否误用标量或本地物理时间 | LWW 时钟偏斜吞写 |
| 7 | 状态机与正则 | 是否拦截非法转移；外网正则是否禁回溯 | 滑入非法态、CPU 打满 |
| 8 | 半格三律 | 合并算子是否兼顾幂等、交换与结合律 | 重试多算、乱序漂移 |

---

## 延伸阅读

- **形式化证明、类型基数与模型检测**：[MATH-02｜工程数学底座｜形式化证明与类型系统：从 Curry-Howard 同构到 TLA+ 与 Lean](./02-formal-verification-and-proof-thinking.md) 将本篇手工状态机与不变量升级为代数数据类型检查与 TLA+/Lean 机器验证。
- **从离散变体到连续压缩映射**：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) 与 [MATH-17｜决策与强化学习对齐｜MDP 与贝尔曼方程：状态值矩阵解、最优方程与值迭代/策略迭代](./17-mdp-bellman-equations-and-dp.md) 将展示离散收缩变体在连续度量空间中的对应物。
- **有限机器数的另一重公理破缺**：[MATH-14｜现代AI架构与生成｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md) 接续本篇 32 位整型溢出，剖析浮点精度与结合律失效对大模型算子的影响。

---

## 参考文献

[1] Joshua Bloch. Extra, Extra - Read All About It: Nearly All Binary Searches and Mergesorts are Broken (2006) [https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/](https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/)

[2] C. A. R. Hoare. An Axiomatic Basis for Computer Programming (1969) [https://doi.org/10.1145/363235.363259](https://doi.org/10.1145/363235.363259)

[3] Robert W. Floyd. Assigning Meanings to Programs (1967) [https://doi.org/10.1090/psapm/019/0235771](https://doi.org/10.1090/psapm/019/0235771)

[4] Edsger W. Dijkstra. Guarded Commands, Nondeterminacy and Formal Derivation of Programs (1975) [https://doi.org/10.1145/360933.360975](https://doi.org/10.1145/360933.360975)

[5] A. B. Kahn. Topological Sorting of Large Networks (1962) [https://doi.org/10.1145/368996.369025](https://doi.org/10.1145/368996.369025)

[6] Leslie Lamport. Time, Clocks, and the Ordering of Events in a Distributed System (1978) [https://doi.org/10.1145/359545.359563](https://doi.org/10.1145/359545.359563)

[7] Friedemann Mattern. Virtual Time and Global States of Distributed Systems (1989) [https://vs.inf.ethz.ch/publ/papers/VirtTimeGlobStates.pdf](https://vs.inf.ethz.ch/publ/papers/VirtTimeGlobStates.pdf)

[8] M. O. Rabin and D. Scott. Finite Automata and Their Decision Problems (1959) [https://doi.org/10.1147/rd.32.0114](https://doi.org/10.1147/rd.32.0114)

[9] Ken Thompson. Programming Techniques: Regular expression search algorithm (1968) [https://doi.org/10.1145/363347.363387](https://doi.org/10.1145/363347.363387)

[10] Russ Cox. Regular Expression Matching Can Be Simple And Fast (2007) [https://swtch.com/~rsc/regexp/regexp1.html](https://swtch.com/~rsc/regexp/regexp1.html)

[11] Cloudflare Engineering. Details of the Cloudflare outage on July 2, 2019 (2019) [https://blog.cloudflare.com/details-of-the-cloudflare-outage-on-july-2-2019/](https://blog.cloudflare.com/details-of-the-cloudflare-outage-on-july-2-2019/)

[12] B. A. Davey and H. A. Priestley. Introduction to Lattices and Order (2002) [https://doi.org/10.1017/CBO9780511809088](https://doi.org/10.1017/CBO9780511809088)

[13] Marc Shapiro, Nuno Preguiça, Carlos Baquero, and Marek Zawirski. Conflict-Free Replicated Data Types (2011) [https://doi.org/10.1007/978-3-642-24550-3_29](https://doi.org/10.1007/978-3-642-24550-3_29)

[14] Marc Shapiro, Nuno Preguiça, Carlos Baquero, and Marek Zawirski. A comprehensive study of Convergent and Commutative Replicated Data Types (2011) [https://inria.hal.science/inria-00555588/document](https://inria.hal.science/inria-00555588/document)

[15] Donald E. Knuth. The Art of Computer Programming, Volume 3: Sorting and Searching (1998) [https://www-cs-faculty.stanford.edu/~knuth/taocp.html](https://www-cs-faculty.stanford.edu/~knuth/taocp.html)

[16] Michael Sipser. Introduction to the Theory of Computation (2012) [https://math.mit.edu/~sipser/book.html](https://math.mit.edu/~sipser/book.html)

---

[目录](./README.md) · 下一篇：[MATH-02｜工程数学底座｜形式化证明与类型系统：从 Curry-Howard 同构到 TLA+ 与 Lean](./02-formal-verification-and-proof-thinking.md)
