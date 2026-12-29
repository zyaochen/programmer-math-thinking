# MATH-24｜日常系统与算法工程｜图论、依赖调度与网络流：拓扑排序、最短路、最小割与二分图匹配

> **一句话**：构建流水线、微服务调用链、数据库锁等待、骨干网路由与跨机房带宽调度表面各异，底层共享同一套离散图论结构——偏序依赖决定可行次序，松弛不变量锁定最优路径，切割性质与最大流最小割强对偶标出系统吞吐的真实天花板。
>
> 🎯 **这篇解决什么问题**：
> - 为什么团队把 CI 流水线里的认证构建耗时压低 75%，整条流水线总工期纹丝不动；把存储构建压低 4 分钟，总工期却只缩短 2 分钟就撞上旁支瓶颈；
> - 为什么 Dijkstra 算法在 OSPF 链路状态路由中稳健运行数十年，一旦边权出现一条负边，弹出即锁定的贪心就会静默产出错误最短路；
> - 为什么向一条拥堵的跨洲链路追加 24 Gbps 带宽，端到端吞吐增量却恒为 0，而扩容跨洋割边会在 +7 Gbps 处再次封顶；
> - 为什么 6 名值班工程师排 6 个核心服务槽位无论怎么调班都永远空出 1 个，以及如何把排班、任务派发与容量配额统统归约进同一个最大流求解器。
>
> 阅读路径与实证说明：第 1 章用三个系统卡点引出图论抽象；第 2 章建立图表示、DAG 拓扑与关键路径、Tarjan 强连通分量、热带半环最短路与残量网络形式化定义；第 3 章完整推导五条核心定理；第 4 章用零依赖 Python 标准库复算六组数值实验；第 5–6 章剖析 Bazel、PostgreSQL、OSPF、Google B4 与 Firmament 五个公开案例、AI 编排示意与 Q&A 自检清单。所有数值均经脚本实证复算，公开文献核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（依赖与工期的偏序上限）**：有向图存在拓扑排序当且仅当它无环（DAG）[[4]](https://algs4.cs.princeton.edu/42digraph/)；按拓扑序与逆拓扑序各做一次线性时间动态规划，即可在 $`O(|V| + |E|)`$ 时间内求得关键路径与松弛时间（slack）[[6]](https://algs4.cs.princeton.edu/44sp/)，优化非关键节点对总工期的贡献严格为 0。
- **结论 2（循环依赖的线性缩点）**：当调用链或锁等待含环时，Tarjan 算法仅凭发现时间戳 `disc[u]`、低链值 `low[u]` 与栈内集合 `on_stack`，一趟 DFS 即在 $`O(|V| + |E|)`$ 时间内识别全部强连通分量（SCC）并将原图缩点为无环商图 [[1]](https://jeffe.cs.illinois.edu/teaching/algorithms/)。
- **结论 3（最短路的前提分水岭）**：Dijkstra 的高效依赖非负边权保证的「首次出堆即全局最优」不变量 [[2]](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/)；出现负权边必须切换至 $`|V| - 1`$ 轮松弛收敛、第 $`|V|`$ 轮检出负环的 Bellman-Ford [[3]](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/)。A* 通过可采纳启发式 $`h(n) \le h^*(n)`$ 在保持最优的前提下大幅削减搜索量 [[7]](https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf)。
- **结论 4（切割性质与最小割强对偶）**：无向图最小生成树由切割性质统一锚定，Prim 与 Kruskal 均是在反复采纳跨割最轻边 [[5]](https://algs4.cs.princeton.edu/43mst/)；有向网络的最大端到端流量严格等于最小 $`s\text{-}t`$ 割容量 [[8]](https://doi.org/10.4153/CJM-1956-045-5)，扩容任何非割边的边际吞吐收益恒为 0。
- **结论 5（二分图匹配的流归约）**：加超源超汇并将容量置 1 后，二分图最大匹配直接等价于整数最大流；由终态残量图导出的最小点覆盖同时给出 König 定理与 Hall 违背见证子集，把排班与资源调度死结变成可定位的数学瓶颈 [[9]](https://algs4.cs.princeton.edu/64maxflow/) [[10]](https://math.mit.edu/~goemans/18433S09/matching-notes.pdf)。

本篇承接 [MATH-01](./01-discrete-logic-and-invariants.md) 的偏序拓扑与 [MATH-23](./23-complexity-recurrences-and-amortized-analysis.md) 的算法复杂度分析，聚焦面向真实系统拓扑的离散图算法；它与 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) 的连续谱图拉普拉斯互补，其最小割强对偶与松弛不动点分别呼应 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 的凸对偶与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 的不动点迭代，并为 [MATH-26](./26-feedback-control-timeseries-and-scheduling.md) 的资源调度优化铺设组合底座。

![按有环否、权值符号与容量约束，选对图论算法族](assets/24-graph-theory-scheduling-and-network-flows/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程落点 |
|---|---|---|---|
| 第 1 章 | 依赖调度、寻路与带宽扩容为何反直觉 | 关键路径、负权失效、容量割集 | CI 工期卡死、路由错算、盲目扩容 |
| 第 2 章 | 如何用统一矩阵与不变量表达五类图结构 | 邻接/残量矩阵、DAG 偏序、低链值 | 稀疏存储、构建图、跨区网络流建模 |
| 第 3 章 | 五大核心图算法为何必然正确且高效收敛 | 归纳/反证、松弛不动点、割性质、强对偶 | Kahn/Tarjan、Dijkstra/BF/A*、MST、EK/Dinic |
| 第 4 章 | 六组机制的精确数值边界与相变点在哪里 | 标准库算法复现与参数扫描 | 瓶颈转移、负环套利、A* 相变、扩容阶梯 |
| 第 5 章 | 图论不变量如何在工业与 AI 系统中落地 | 增量 DAG、等待图、OSPF、SD-WAN、MCMF | Bazel、PostgreSQL、RFC 2328、B4、Firmament |
| 第 6 章 | 高频直觉误区如何澄清、上线查哪些条件 | 复杂度陷阱、反模式诊断、选型门禁 | 八项图模型与调度系统评审自检表 |

---

## 第 1 章 · 动机与直觉：为什么工程上会在依赖、路径和容量里反复卡住

许多线上排障和架构评审之所以陷入拉锯，往往源于对底层图结构不变量的误判。把下面三个高频工程现象放在一起，就能看到它们同出一源。

### 1.1 动机算例一：单步耗时砍掉 75%，整条 CI 流水线却一秒没快

设想一条 8 阶段微服务构建与发布 DAG，总串行工作量 34 分钟，并行执行后总完工时间（makespan）23 分钟。研发团队花一周把认证模块 `T3:auth` 从 4 分钟压到 1 分钟（降幅 75%），重新运行后总耗时依然是 23 分钟。团队转而把存储模块 `T4:store` 从 7 分钟猛砍 4 分钟到 3 分钟，预期总时长掉到 19 分钟，结果却卡在 21 分钟。

这是因为并行 DAG 的总工期由起点到终点的最长带权路径（关键路径）决定：任何带正松弛时间（slack）的旁支节点哪怕降到 0 秒也无法压缩主干；而一旦压缩当前关键节点的幅度超过旁支松弛余量，关键路径就会立刻切换到旁支上，形成瓶颈转移。一旦微服务拆分又悄然引入 `A -> B -> C -> A` 的循环依赖，连合法的发布次序都不复存在。

### 1.2 动机算例二：路由与汇兑转换里「局部最省」为何算出全局错误

在单源最短路里，Dijkstra 算法每步从未确定集合中弹出距起点最近的节点并永久锁定，再用其出边松弛邻居。只要全图边权非负，这一贪心选择天衣无缝——绕路经过任何更远前沿再折返，累加非负权只可能更长。

但在带差分约束的调度图或外汇套利图（将连乘汇率 $`\prod r_i > 1`$ 取负对数转为 $`w(u, v) = -\ln r(u, v)`$）中，负权边会击穿「已锁即最优」的保护壳：绕道稍远节点再走一条负边，完全可能反超早先锁定的节点。弹出即锁定的 Dijkstra 既不报错也不崩溃，只是安静地交出一个偏大的错误最短路。

### 1.3 动机算例三：跨洲链路加粗 24 Gbps，端到端吞吐纹丝不动

跨洲数据同步吃紧，运维团队见欧洲落地链路 `F:DE-C -> T:EU-C` 负载偏高，花预算扩了 24 Gbps。上线复测，北美西海岸到欧洲中心的端到端最大吞吐仍死死停在 46 Gbps，新增带宽利用率恰好为 0。原因与 CI 旁支如出一辙：网络最大稳态吞吐被容量之和最小的那道横断截面（最小 $`s\text{-}t`$ 割）锁定 [[8]](https://doi.org/10.4153/CJM-1956-045-5)。只要 4 条跨大西洋海缆总容量仅 46 Gbps，欧洲内陆链路再宽也多送不出 1 Mbps。同样的割集瓶颈也潜伏在排班与容器调度中：6 名工程师与 6 个值班位看似供需相等，但若其中 3 人的技能并集只覆盖 2 个服务，这道局部容量缺口就会锁死全局满编上限。

---

## 第 2 章 · 形式化定义与矩阵/几何视角：从邻接表示到残量网络

### 2.1 图的表示代价与握手定理

图定义为二元组 $`G = (V, E)`$，其中 $`V`$ 为有限顶点集，$`E`$ 为边集（无序对构成无向图，有序对构成有向图），附加权函数 $`w: E \to \mathbb{R}`$ 或容量函数 $`c: E \to \mathbb{R}_{\ge 0}`$ [[1]](https://jeffe.cs.illinois.edu/teaching/algorithms/)。由每条边贡献两端点度数各 1，立得握手定理（Handshaking Lemma）：

$$
\sum_{v \in V} \deg(v) = 2|E| \quad (\text{无向图}), \qquad \sum_{v \in V} \deg^-(v) = \sum_{v \in V} \deg^+(v) = |E| \quad (\text{有向图})
$$

这条恒等式是线性时间图算法分析的基石：遍历每个顶点并扫遍其全部出边（BFS、DFS、Kahn、Tarjan），内层循环总执行次数恰好为 $`|E|`$，故总复杂度是 $`O(|V| + |E|)`$ 而非 $`O(|V|\cdot|E|)`$ [[3]](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/)。工程存储在两种表示间权衡（呼应 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md) 的 CSR 稀疏存储）：

| 存储表示 | 空间复杂度 | 查边 $`(u,v) \in E`$ | 遍历 $`u`$ 的全部出边 | 典型适用场景 |
|---|---|---|---|---|
| 邻接矩阵 $`\mathbf{A} \in \mathbb{R}^{n \times n}`$ | $`\Theta(\lvert V\rvert^2)`$ | $`O(1)`$ | $`\Theta(\lvert V\rvert)`$ | 稠密图、矩阵幂、残量分块诊断 |
| 邻接表 / 压缩稀疏行（CSR） | $`\Theta(\lvert V\rvert + \lvert E\rvert)`$ | $`O(\deg^+(u))`$ | $`\Theta(\deg^+(u))`$ | 稀疏大图（调用图、路由、构建图） |

生产系统中的调用图与路由图几乎全为稀疏图（$`|E| = O(|V|)`$）：百万节点图的双精度邻接矩阵需 8 TB 内存，CSR 则仅占数十 MB；但在定理分析与瓶颈诊断时，矩阵分块能把全局结构一眼摊平。

### 2.2 DAG、Kahn 拓扑排序与关键路径（CPM）动态规划

不含任何正长度有向闭路的有向图称为有向无环图（DAG）。将顶点排成全序 $`(v_1, \dots, v_n)`$ 使所有边 $`(v_i, v_j) \in E`$ 满足 $`i < j`$ 即得拓扑排序；按拓扑序编号后，DAG 的邻接矩阵 $`\mathbf{A}`$ 必为严格上三角矩阵且满足幂零律 $`\mathbf{A}^n = \mathbf{0}`$。Kahn 算法维护实时入度，循环弹出零入度点并扣减出邻居入度，每个顶点入队一次、每条边扣减一次，复杂度严格 $`O(|V| + |E|)`$ [[4]](https://algs4.cs.princeton.edu/42digraph/)。

当每个节点带有耗时 $`d(v) \ge 0`$ 时，关键路径法（CPM）将一般图上 NP 难的最长简单路问题化简为 DAG 上的两趟线性时间 DP [[6]](https://algs4.cs.princeton.edu/44sp/)。前向沿拓扑序算最早开始与完成时间，后向沿逆拓扑序算最晚完成与开始时间：

$$
\mathrm{ES}(v) = \max_{(u,v) \in E} \mathrm{EF}(u),\quad \mathrm{EF}(v) = \mathrm{ES}(v) + d(v),\quad T_\infty = \max_{v \in V} \mathrm{EF}(v)
$$

$$
\mathrm{LF}(u) = \min_{(u,v) \in E} \mathrm{LS}(v),\quad \mathrm{LS}(u) = \mathrm{LF}(u) - d(u),\quad \mathrm{slack}(v) = \mathrm{LS}(v) - \mathrm{ES}(v) \ge 0
$$

无前驱点 $`\mathrm{ES}=0`$，无后继点 $`\mathrm{LF}=T_\infty`$。所有 $`\mathrm{slack}(v) = 0`$ 的节点与紧绷边构成关键路径。设总串行工作量 $`W = \sum_v d(v)`$，即使投入无穷多构建机，并行加速比上限也被锁死在 $`W / T_\infty`$。

### 2.3 强连通分量（SCC）与 Tarjan DFS 栈不变量

在任意有向图上定义互达关系 $`u \sim v \iff (u \leadsto v) \land (v \leadsto u)`$，该等价关系将顶点唯一划分为极大强连通分量（SCC）[[4]](https://algs4.cs.princeton.edu/42digraph/)。把每个 SCC 压成一个超级点得到的缩点商图 $`G^{\mathrm{SCC}}`$ 必为严格 DAG（否则商图环上分量可合并，矛盾于极大性）。

Tarjan（1972）用一趟 DFS 完成 SCC 分解 [[1]](https://jeffe.cs.illinois.edu/teaching/algorithms/)：为每点记录递增发现时间 `disc[u]`、维护活跃栈 `stack`（配集合 `on_stack`）与低链值 `low[u]`：

$$
\mathrm{low}[u] = \min\Bigl(\{\mathrm{disc}[u]\} \cup \{\mathrm{low}[v] \mid (u,v)\text{ 为树边}\} \cup \{\mathrm{disc}[v] \mid (u,v) \in E,\, v \in \text{on\_stack}\}\Bigr)
$$

`low[u]` 表示从 $`u`$ 的子树出发、经至多一条指向当前活跃栈内节点的返祖或栈内横叉边所能触及的最早发现时间。图 fig-02 标出了节点的五态流转与三条守卫。

![Tarjan 用发现序与低链值不变量线性压平环依赖](assets/24-graph-theory-scheduling-and-network-flows/fig-02.svg)

实现 Tarjan 最致命的失误是把 `v in on_stack` 错写成 `v in disc`：若邻居 $`v`$ 属于先前已出栈固化的下游 SCC，边 $`(u, v)`$ 只是一条无回程的横叉边，误用 `disc[v]` 拉低 `low[u]` 会把无环组件强行并入假环。守住 `on_stack` 边界后，回溯离开 $`u`$ 时 `low[u] == disc[u]` 精确标识当前 SCC 在 DFS 树中的唯一根，弹栈至 $`u`$ 即固化该分量；且因下游分量均已先出栈，产出编号天然构成缩点商图的逆拓扑序。

### 2.4 热带半环视角下的最短路松弛

记 $`\delta(s, v)`$ 为源点 $`s`$ 到 $`v`$ 的最短路权下确界。所有单源最短路算法共享边松弛原语 [[3]](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/)：若 $`d[u] + w(u, v) < d[v]`$，则更新 $`d[v] \leftarrow d[u] + w(u, v)`$。在热带半环 $`(\mathbb{R} \cup \{+\infty\}, \min, +)`$ 下定义 $`\oplus := \min, \otimes := +`$，带权邻接矩阵 $`\mathbf{W}`$（无边处为 $`+\infty`$，对角线为 0）的一次全图松弛恰为一次热带矩阵-向量乘法：

$$
\mathbf{d}^{(k)} = \mathbf{W}^\top \otimes \mathbf{d}^{(k-1)}, \qquad d_v^{(k)} = \min_{u \in V}\bigl(d_u^{(k-1)} + W_{uv}\bigr)
$$

最短路向量 $`\boldsymbol{\delta}`$ 正是不动点方程 $`\boldsymbol{\delta} = \mathbf{W}^\top \otimes \boldsymbol{\delta}`$ 的解，与 [MATH-09](./09-fixed-points-and-contraction-mapping.md) 不动点迭代及 [MATH-17](./17-mdp-bellman-equations-and-dp.md) 确定性贝尔曼最优方程一脉相承。

### 2.5 流网络、残量图与割集分块矩阵

容量网络 $`G = (V, E, c, s, t)`$ 上的可行 $`s\text{-}t`$ 流 $`f`$ 满足容量限制 $`0 \le f(u,v) \le c(u,v)`$、中间节点流量守恒 $`\sum_u f(u,v) = \sum_w f(v,w)`$，总流值 $`|f| = \sum_v f(s,v) - \sum_v f(v,s)`$ [[8]](https://doi.org/10.4153/CJM-1956-045-5) [[9]](https://algs4.cs.princeton.edu/64maxflow/)。

为了允许算法撤回早期占道的次优路径，Ford 与 Fulkerson 引入残量网络 $`G_f = (V, E_f)`$：对原图每条边 $`(u, v)`$，构造正向余量 $`c_f(u, v) = c(u, v) - f(u, v)`$ 与反向退流余量 $`c_f(v, u) = f(u, v)`$，仅保留 $`c_f > 0`$ 的边。反向边提供的是路由反悔机制：沿 $`(v, u)`$ 推流 $`\Delta`$ 等价于撤销原边 $`(u, v)`$ 上 $`\Delta`$ 流量并改道。对偶概念 $`s\text{-}t`$ 割是将 $`V`$ 划分为 $`(S, T)`$（$`s \in S, t \in T`$），其割容量定义为正向跨割容量之和：

$$
c(S, T) = \sum_{u \in S}\sum_{v \in T} c(u, v)
$$

若将顶点按 $`S`$ 在前、$`T`$ 在后重排，容量矩阵 $`\mathbf{C}`$ 右上块之和即割容量 $`c(S, T)`$，而最大流终态残量矩阵 $`\mathbf{R}_{f^*}`$ 的同一右上块将严格全零。

---

## 第 3 章 · 收敛性、稳定性与核心定理推导

图 fig-03 横向汇总了本章五大图算法族的核心数学不变量、复杂度与失效边界，随后逐条给出严格证明。

![五大图算法以不同数学不变量换取对应复杂度边界](assets/24-graph-theory-scheduling-and-network-flows/fig-03.svg)

### 3.1 定理 1：DAG 拓扑排序的充要条件

**定理 1（DAG 刻画定理）**

有限有向图 $`G = (V, E)`$ 存在拓扑排序，当且仅当 $`G`$ 不含任何有向环 [[4]](https://algs4.cs.princeton.edu/42digraph/)。

证明如下：
- **必要性**：若有拓扑序却含环 $`v_1 \to \dots \to v_k \to v_1`$，则拓扑下标必满足 $`\mathrm{pos}(v_1) < \dots < \mathrm{pos}(v_k) < \mathrm{pos}(v_1)`$，矛盾。
- **充分性**：有限非空 DAG 必存在入度为 0 的顶点。反证：若所有点入度 $`\ge 1`$，从任一点沿入边逆推，至多 $`|V|`$ 步由鸽巢原理必重复访问某点，反序即得有向环，矛盾。因此 Kahn 每轮必弹出零入度点 $`u`$，删去 $`u`$ 后剩余子图仍为更小 DAG；归纳即知 Kahn 输出全部 $`|V|`$ 点，而队列提前清空（输出不足 $`|V|`$）等价于剩余子图存在有向环。$`\square`$

### 3.2 定理 2：Dijkstra 反证、Bellman-Ford 不动点与 A* 可采纳性

**定理 2a（Dijkstra 非负权最优性）**

若所有边权 $`w(u, v) \ge 0`$，则 Dijkstra 每次从最小堆弹出顶点 $`u`$ 加入已锁集合 $`S`$ 时，必有 $`d[u] = \delta(s, u)`$ [[2]](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/)。

采用最小反例反证：假设算法出错，取首个出堆却满足 $`d[u] > \delta(s, u)`$ 的顶点 $`u`$（显然 $`u \neq s`$）。沿 $`s \leadsto u`$ 的真实最短路 $`P`$，首次跨出已锁集合 $`S`$ 的边记为 $`(x, y)`$（$`x \in S, y \notin S`$）。因 $`x`$ 早于首个错点被锁，$`d[x] = \delta(s, x)`$；弹出 $`x`$ 时已松弛边 $`(x, y)`$，加上最短路子路径最优性与全图边权非负（故 $`\delta(y, u) \ge 0`$）：

$$
d[y] \le d[x] + w(x, y) = \delta(s, x) + w(x, y) = \delta(s, y) \le \delta(s, y) + \delta(y, u) = \delta(s, u) < d[u]
$$

这推出弹出 $`u`$ 时堆中尚有更小键值的 $`y`$，与最小堆矛盾。$`\square`$ 一旦存在负权边使 $`\delta(y, u) < 0`$，中间不等号 $`\delta(s, y) \le \delta(s, u)`$ 立即断裂，已锁集合被击穿。

**定理 2b（Bellman-Ford 收敛与负环判据）**

在任意实权图上执行 $`|V| - 1`$ 轮全边松弛后：若从 $`s`$ 可达部分无负环，则 $`d[v] = \delta(s, v)`$ 对全体顶点成立；第 $`|V|`$ 轮仍有边满足 $`d[u] + w(u, v) < d[v]`$，当且仅当存在从 $`s`$ 可达的负权环 [[3]](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/)。

对轮数 $`k`$ 归纳：第 $`k`$ 轮结束后 $`d[v]`$ 不超过所有至多 $`k`$ 跳的 $`s \leadsto v`$ 路径最小权（因 $`k`$ 跳最优路前缀必已于第 $`k-1`$ 轮到位，本轮扫过末边即更新）。无负环时最短路必为简单路径，至多 $`|V| - 1`$ 跳，故第 $`|V|-1`$ 轮收敛且第 $`|V|`$ 轮无松弛。反之若存在可达负环 $`C`$（权和 $`< 0`$）却第 $`|V|`$ 轮无可松弛边，沿环累加不等式 $`d[v_{i+1}] \le d[v_i] + w(v_i, v_{i+1})`$ 将导出 $`0 \le \sum_{e \in C} w(e) < 0`$，矛盾。$`\square`$

**定理 2c（A* 可采纳启发式最优性）**

在非负权图上按 $`f(v) = g(v) + h(v)`$ 弹出节点，只要满足可采纳性 $`0 \le h(v) \le \delta(v, t)`$（不高于真实剩余代价）且 $`h(t) = 0`$，A* 首次弹出目标 $`t`$ 时必得精确最优解 $`g(t) = \delta(s, t)`$ [[7]](https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf)。

反证：若弹出 $`t`$ 时 $`f(t) = g(t) > \delta(s, t)`$，则真实最优路 $`P^*`$ 上必存在一个留在堆中的最前沿未展开节点 $`v`$ 满足 $`g(v) = \delta(s, v)`$，于是：

$$
f(v) = \delta(s, v) + h(v) \le \delta(s, v) + \delta(v, t) = \delta(s, t) < f(t)
$$

故 $`v`$ 必先于 $`t`$ 被弹出，矛盾。若 $`h`$ 进一步满足一致性 $`h(u) \le w(u, v) + h(v)`$，令势能重赋权 $`w'(u, v) = w(u, v) + h(v) - h(u) \ge 0`$，A* 即等价于非负权图上的标准 Dijkstra，每点至多出堆一次。$`\square`$

### 3.3 定理 3：最小生成树的切割性质

**定理 3（Cut Property）**

对无向连通带权图 $`G`$ 的任意非平凡割 $`(S, V \setminus S)`$，跨越该割的最小权边 $`e^* = (u, v)`$ 必属于某棵最小生成树 [[5]](https://algs4.cs.princeton.edu/43mst/)。

用交换论证证明：任取一棵 MST $`T`$，若 $`e^* \notin T`$，向 $`T`$ 加入 $`e^*`$ 形成唯一简单环 $`C`$。因 $`u \in S, v \notin S`$，环上必存在另一条跨割边 $`e' \in T`$，由最轻性知 $`w(e^*) \le w(e')`$。构造 $`T' = (T \setminus \{e'\}) \cup \{e^*\}`$ 仍为 $`|V|-1`$ 边连通无环树且 $`w(T') \le w(T)`$，故 $`T'`$ 也是含 $`e^*`$ 的 MST。$`\square`$

Prim 以当前生长树为 $`S`$、用堆每次取跨割最轻边，复杂度 $`O((|V|+|E|)\log|V|)`$；Kruskal 将边按权升序扫描、用路径压缩与按秩合并并查集判断是否跨连通块（以端点所在块为 $`S`$），复杂度 $`O(|E|\log|V|)`$。两者同由切割性质保证全局最优。

### 3.4 定理 4：最大流最小割强对偶与强多项式增广

**定理 4（Ford-Fulkerson Max-Flow Min-Cut Theorem）**

对任意可行流 $`f`$，以下三条等价 [[8]](https://doi.org/10.4153/CJM-1956-045-5) [[9]](https://algs4.cs.princeton.edu/64maxflow/)：（1）$`f`$ 是最大流；（2）残量图 $`G_f`$ 无 $`s \leadsto t`$ 增广路；（3）存在 $`s\text{-}t`$ 割 $`(S^*, T^*)`$ 使 $`|f| = c(S^*, T^*)`$。

先证弱对偶：对任意流 $`f`$ 与任意割 $`(S, T)`$，将流量守恒方程对 $`S`$ 内全体顶点求和，内部边正负抵消，仅剩跨割净流量：

$$
|f| = \sum_{u \in S}\sum_{v \in T} f(u, v) - \sum_{v \in T}\sum_{u \in S} f(v, u) \le \sum_{u \in S}\sum_{v \in T} c(u, v) = c(S, T)
$$

故 $`(3) \implies (1)`$ 立得。$`(1) \implies (2)`$ 显然（若有残量通路则可沿瓶颈正增广）。关键在 $`(2) \implies (3)`$：无增广路时，令 $`S^*`$ 为 $`G_f`$ 中从 $`s`$ 可达的全体顶点，$`T^* = V \setminus S^*`$（因无增广路必有 $`t \in T^*`$）。对任意 $`u \in S^*, v \in T^*`$，既不能有正向残边（故 $`f(u, v) = c(u, v)`$，跨割正向边全部满载），也不能有反向残边（故 $`f(v, u) = 0`$，跨割反向流严格归零），代入弱对偶两处同时取等，得 $`|f| = c(S^*, T^*)`$。$`\square`$

该定理附带整数流性质：当边容量全为整数时，每次增广步长均为正整数，必存在整数最大流（等价于 [MATH-08](./08-convex-optimization-duality-and-curvature.md) 中全幺模关联矩阵的线性规划强对偶顶点天然整性）。增广效率上，朴素 DFS 在含大容量 $`U`$ 与中间容量 1 桥边的 4 节点病态图上会反复退流耗时 $`2U`$ 步；Edmonds-Karp（1972）改用 BFS 每次挑跳数最少的增广路，证明各点到源点的最短残量跳数单调不减，强多项式锁定 $`O(|V||E|^2)`$ [[9]](https://algs4.cs.princeton.edu/64maxflow/)；Dinic（1970）在 BFS 分层图上用 DFS 一次推满阻塞流，分层轮数至多 $`|V|-1`$，复杂度 $`O(|V|^2|E|)`$ [[1]](https://jeffe.cs.illinois.edu/teaching/algorithms/)；前沿理论更由 Chen 等人（FOCS 2022）在多项式有界整数容量下通过动态最小比率环推进到几乎线性时间 $`|E|^{1+o(1)}`$ [[11]](https://arxiv.org/abs/2203.00671)。

### 3.5 定理 5：二分图匹配归约、König 定理与 Hall 诊断

对二分图 $`G = (L \cup R, E)`$ 增设超源 $`S`$（向 $`L`$ 连容量 1 边）与超汇 $`T`$（从 $`R`$ 连容量 1 边），原有边定向 $`L \to R`$ 且容量置 1（或 $`\infty`$）。由整数流定理，最大流值严格等于最大匹配数 $`|\mathcal{M}^*|`$，在该二分图单位网络（除源汇外每点入度或出度为 1）上，Dinic（等价于 Hopcroft-Karp）仅需 $`O(|E|\sqrt{|V|})`$ [[2]](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/)。

由终态残量图可达集 $`S^*`$ 构造 $`C^* = (L \setminus S^*) \cup (R \cap S^*)`$，可证 $`C^*`$ 覆盖全部边且 $`|C^*| = |\mathcal{M}^*|`$，这就是 König 最小点覆盖定理。进一步取左部可达集 $`A = L \cap S^*`$，其邻域满足 $`N(A) \subseteq R \cap S^*`$；当 $`|\mathcal{M}^*| < |L|`$ 时立刻得到 Hall 违背见证子集：

$$
|N(A)| \le |R \cap S^*| = |\mathcal{M}^*| - |L \setminus S^*| < |L| - |L \setminus S^*| = |A|
$$

这让算法在排不出满编解时，能直接点名导致无解的局部供需死结。

---

## 第 4 章 · Python 数值实证与边界条件拆解

以下六组实验均为【示意】（按数学机制构造的示意算例），全部仅用 Python 3.9+ 标准库实现，零第三方依赖，正文与配图中的全部数字与验算脚本逐位一致。

### 4.1 实验一：8 节点 CI/CD DAG 的关键路径与瓶颈转移

构建 8 任务 11 边 CI 流水线（耗时单位：分钟）：`T0:checkout(2)`、`T1:proto(3)`、`T2:core(6)`、`T3:auth(4)`、`T4:store(7)`、`T5:api(4)`、`T6:e2e(6)`、`T7:deploy(2)`。握手定理校验总入度与总出度均为 11，Kahn 拓扑排序与两趟 DP 结果如下：

| 任务节点 | 耗时 $`d(v)`$ | $`\mathrm{ES}`$ | $`\mathrm{EF}`$ | $`\mathrm{LS}`$ | $`\mathrm{LF}`$ | $`\mathrm{slack}`$ | 关键 |
|---|---:|---:|---:|---:|---:|---:|---|
| `T0:checkout` | 2 | 0 | 2 | 0 | 2 | 0 | 是 |
| `T1:proto` | 3 | 2 | 5 | 4 | 7 | 2 | 否 |
| `T2:core` | 6 | 2 | 8 | 2 | 8 | 0 | 是 |
| `T3:auth` | 4 | 5 | 9 | 7 | 11 | 2 | 否 |
| `T4:store` | 7 | 8 | 15 | 8 | 15 | 0 | 是 |
| `T5:api` | 4 | 9 | 13 | 11 | 15 | 2 | 否 |
| `T6:e2e` | 6 | 15 | 21 | 15 | 21 | 0 | 是 |
| `T7:deploy` | 2 | 21 | 23 | 21 | 23 | 0 | 是 |

- **基准工期**：总工作量 $`W = 34`$ 分钟，关键路径 `T0 -> T2 -> T4 -> T6 -> T7` 长度 $`T_\infty = 23`$ 分钟，极限并行加速比 $`1.4783\times`$；
- **非关键优化验证**：将 `T3:auth`（slack = 2）从 4 分钟压至 1 分钟（-75%），总工期仍为 23 分钟；
- **关键瓶颈转移**：将 `T4:store`（slack = 0）从 7 分钟压减 4 分钟至 3 分钟，总工期只降到 21 分钟（仅省 2 分钟），因为原余量 2 分钟的旁支 `T0 -> T1 -> T3 -> T5 -> T6 -> T7` 立刻接管成为新关键路径。

### 4.2 实验二：12 节点微服务调用图的 Tarjan SCC 缩点

在含 12 个节点 `S0..S11` 与 18 条调用边的示意服务图中埋入两个循环团：`S1 -> S2 -> S3 -> S1` 与 `S5 <-> S6 -> S7 -> S8 -> S5`（含 `S6 -> S8`）。单趟 Tarjan 核心递归如下：

```python
def tarjan_dfs(u, adj, disc, low, on_stack, stack, sccs, timer):
    disc[u] = low[u] = timer[0]
    timer[0] += 1
    stack.append(u)
    on_stack.add(u)
    for v in adj[u]:
        if v not in disc:
            tarjan_dfs(v, adj, disc, low, on_stack, stack, sccs, timer)
            low[u] = min(low[u], low[v])
        elif v in on_stack:
            low[u] = min(low[u], disc[v])
    if low[u] == disc[u]:
        comp = []
        while True:
            w = stack.pop()
            on_stack.remove(w)
            comp.append(w)
            if w == u:
                break
        sccs.append(comp)
```

脚本一次扫描产出 7 个 SCC 与 9 条缩点边：`SCC#0 ['S11']`、`SCC#1 ['S10']`、`SCC#2 ['S8','S7','S6','S5']`（统一低链 `low=4`）、`SCC#3 ['S3','S2','S1']`（统一低链 `low=1`）、`SCC#4 ['S9']`、`SCC#5 ['S4']`、`SCC#6 ['S0']`。全部 9 条跨分量缩点边均严格满足 $`c_u > c_v`$（`reverse_topo_ok = True`），直接证实 Tarjan 产出顺序即为缩点商图的逆拓扑序。

### 4.3 实验三：Dijkstra 负权反例、外汇套利负环与加权 A* 相变

- **负权击穿 Dijkstra**：4 节点图 `s->a(4), s->b(5), b->a(-3), a->t(2)`。弹出即锁定实现的 Dijkstra 先锁 `a(4)` 并置 `t=6`，后弹出 `b(5)` 却跳过已锁的 `a`，错报 `dist[t] = 6.0`；Bellman-Ford 在反向拓扑边序下经 $`|V|-1 = 3`$ 轮全边松弛精确收敛至 `{s: 0.0, a: 2.0, b: 5.0, t: 4.0}`。
- **外汇套利负环**：设 4 币种汇率含 `USD->EUR=0.9200`、`EUR->GBP=0.8600`、`GBP->USD=1.2750` 及 5 条常规边，取对数边权 $`w = -\ln(\text{rate})`$。Bellman-Ford 在第 4 轮检出负权环 `USD -> EUR -> GBP -> USD`，连乘积 1.008780，净套利收益 0.8780%，环对数权和 -0.008742。
- **20×20 沼泽网格加权 A* 扫描**：起点 `(2,2)` 至终点 `(17,17)`，外围环路代价 1，对角核心区为代价 3–6 的沼泽。以曼哈顿距离为可采纳启发式 $`h`$，扫描权重 $`w \in [0, 4.0]`$（见图 fig-04）：

| 权重 $`w`$ | 算法角色 | 路径代价 | 最优比 | 展开节点数 | 相对 Dijkstra |
|---:|---|---:|---:|---:|---:|
| 0.00 | 纯 Dijkstra | 34 | 1.0000 | 350 | 100.0% |
| 0.50 | 保守 A* | 34 | 1.0000 | 282 | 80.6% |
| 1.00 | 标准可采纳 A* | 34 | 1.0000 | 116 | 33.1% |
| 1.50 | 轻度加权 A* | 34 | 1.0000 | 57 | 16.3% |
| 2.50 | 中度加权 A* | 34 | 1.0000 | 58 | 16.6% |
| 3.00 | 过估 A*（失最优） | 40 | 1.1765 | 55 | 15.7% |
| 4.00 | 激进过估 A* | 40 | 1.1765 | 46 | 13.1% |

![可采纳启发式压减展开节点，过估权重则牺牲最优路](assets/24-graph-theory-scheduling-and-network-flows/fig-04.svg)

$`w = 1.0`$ 时标准 A* 仅展开 116 点（Dijkstra 的 33.1%）且严守最优代价 34；当 $`w`$ 升至 3.0，搜索被过估启发式拉入沼泽，代价涨至 40（+17.65%），但仍守住有界次优上界 $`\mathrm{cost} \le w\cdot\mathrm{cost}^*`$。

### 4.4 实验四：7 机房骨干网 MST 与切割性质校验

在 7 机房 `DC0..DC6`、12 条备选光纤（全建总成本 104）的无向网络上，Kruskal（并查集）与 Prim（最小堆）产出完全相同的 6 条边：`(DC0,DC3,5)`、`(DC2,DC4,5)`、`(DC3,DC5,6)`、`(DC0,DC1,7)`、`(DC1,DC4,7)`、`(DC4,DC6,9)`，总成本 39（省 62.5%）。逐一移除每条入选边形成割 $`(S, V\setminus S)`$，脚本遍历全图 12 条边实证每条 MST 边权重都精确等于对应割的最小跨割边权（`cut_property_verified = True`）。

### 4.5 实验五：跨区带宽网络的残量分块矩阵与扩容阶梯

8 节点 13 边的北美到欧洲跨区网络中，北美侧 `{S:US-W, A:US-C, B:US-E, C:CA-E}` 经 4 条跨大西洋海缆 `A->D(12)`、`B->D(14)`、`B->E(11)`、`C->D(9)` 连向欧洲侧 `{D:UK-W, E:NL-W, F:DE-C, T:EU-C}`（单位 Gbps）。

- **算法收敛对照**：Edmonds-Karp 沿 5 条跳数单调不减的最短增广路（3、4、4、4、5 跳，依次推流 +11、+10、+2、+14、+9）收敛至 46 Gbps；Dinic 仅用 3 轮分层图（20 次推流）即得同解；而在 $`U = 10^6`$ 的 4 节点病态网络上，朴素 DFS 最坏要跑 2,000,000 轮，Edmonds-Karp 与 Dinic 分别仅需 2 步与 1 轮。
- **残量分块直观证明**：将节点按最小割 $`S^* = \{\text{S,A,B,C}\}`$ 与 $`T^* = \{\text{D,E,F,T}\}`$ 重排，见图 fig-05。左图终态流量矩阵右上 4×4 块仅剩 4 个满载红格（12+14+11+9 = 46 Gbps），右图残量矩阵同一右上 4×4 块 16 个单元严格全 0，46 Gbps 反向退流余量尽数落在左下紫区。

![终态残量矩阵右上块全零，最大流与最小割在此合龙](assets/24-graph-theory-scheduling-and-network-flows/fig-05.svg)

进一步对追加带宽预算 $`\Delta \in [0, 24]`$ Gbps 做三种策略扫描，结果见图 fig-06：

![只有扩容最小割边才抬升吞吐，非割边增量恒为零](assets/24-graph-theory-scheduling-and-network-flows/fig-06.svg)

- **盲扩非割边 `F->T`（红虚线）**：该边终态仍有 9 Gbps 空余（25/34），无论追加多少预算，最大流恒为 46 Gbps；
- **单扩割边 `B->D`（蓝线）**：前 7 Gbps 线性提升至 53 Gbps，随后立即封顶——节点 `D` 的出边之和 `10 + 32 = 42` 已被喂饱，新最小割转移为 `D` 出边加 `B->E`（42 + 11 = 53）；
- **联合扩互补割边 `A->D` 与 `B->E`（绿线，各 +$`\Delta/2`$）**：前 14 Gbps 随双边满载线性抬升至 60 Gbps，随后 `A->D` 撞上 `D` 的 42 Gbps 出边上限、改由 `B->E` 以半斜率继续推高，至 $`\Delta = 18`$ Gbps 顶满汇点 `T` 的入口割（28 + 34 = 62）。

### 4.6 实验六：6×6 值班二分图匹配、König 点覆盖与 Hall 见证

6 名工程师 `E0..E5` 对 6 个服务 `P0..P5` 共有 12 条资质边，其中 `E0, E1, E2` 只具备 `P0, P1` 两项技能。超源超汇最大流归约与直接 DFS 增广路均求得最大匹配数 $`|\mathcal{M}^*| = 5`$（例如 `E0-P0, E1-P1, E3-P2, E4-P4, E5-P3`）。由终态残量图一步读出 König 最小点覆盖 $`C^* = \{\text{E3, E4, E5, P0, P1}\}`$（基数 5，覆盖全部 12 边）以及 Hall 违背见证 $`A = \{\text{E0, E1, E2}\}`$、$`N(A) = \{\text{P0, P1}\}`$（$`2 < 3`$），明确指出只需给 `E0..E2` 任意一人补齐 `P2..P5` 之一培训边即可满编。若放宽为每人最多值 2 班、6 服务需求 `[2, 2, 2, 1, 1, 1]`（共 9 槽位），同一套最大流代码无需改动算法即给出 9/9 满编解。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】构建系统增量 DAG 调度：Bazel Skyframe 与 Build Systems à la Carte

面对数十万源文件的大型代码仓，Mokhov、Mitchell 与 Peyton Jones 在《Build Systems à la Carte: Theory and Practice》（JFP 2020）中将 Make、Bazel、Shake 等构建工具统一为依赖 DAG 调度器：目标为节点、读取为有向边，系统按拓扑序并行求值并跳过输入未变子树 [[12]](https://doi.org/10.1017/S0956796820000088)。Bazel 底层求值引擎 Skyframe 将每个不可变构建产物建模为 `SkyValue` 节点、以 `SkyKey` 索引、由 `SkyFunction` 动态求值 [[13]](https://bazel.build/reference/skyframe)。修改单个底层头文件时，Skyframe 沿反向边仅将受影响祖先标脏并在脏子图上按拓扑序并行重算；一旦出现循环依赖则在遍历阶段直接报错中止，死守 DAG 无环不变量。

### 5.2 【公开案例】数据库等待图死锁检测：PostgreSQL `deadlock.c`

PostgreSQL 锁管理器在源码 `src/backend/storage/lmgr/deadlock.c` 中维护内存级有向锁等待图（Waits-For Graph）[[14]](https://github.com/postgres/postgres/blob/master/src/backend/storage/lmgr/deadlock.c)。源码 `EDGE` 结构体精确记录等待组主节点 `waiter`、阻塞组主节点 `blocker`、争议锁 `lock` 以及供 `TopoSort` 使用的 `pred`/`link` 字段。事务等锁超时后，`DeadLockCheck()` 触发环检测；在决定回滚前，内核还会结合同锁队列的软等待边尝试调用 `TopoSort` 重排队列消解可化解的伪环，仅当拓扑重排无法消解环（或约束搜索达到上限）时才返回硬死锁并由调用方中止当前等待事务解锁，尽可能避免因可重排伪环误杀并发事务。

### 5.3 【公开案例】自治系统链路状态路由：OSPF RFC 2328 与 Dijkstra

企业园区网与运营商自治系统（AS）广泛部署的 OSPF Version 2 在 IETF RFC 2328 第 16.1 节中明确规定：每台路由器通过洪泛 Router-LSA 与 Network-LSA 在区域内同步同一份带正权接口开销的链路状态图，并以自身为根运行 Dijkstra 算法构建覆盖全区域的无环最短路径树 [[15]](https://datatracker.ietf.org/doc/html/rfc2328)。协议强制接口 Cost 严格为正，从而确保所有路由器独立算出的下一跳全局无环；相较之下，早期基于分布式 Bellman-Ford 的距离矢量路由（如 RIP）在断链时极易因更新滞后陷入「计数到无穷」的瞬态路由环。

### 5.4 【公开案例】跨机房带宽工程与集群放置：Google B4 与 Firmament

传统广域网为抵御单点断纤，通常将跨机房 WAN 链路平均利用率压在 30%–40% 的保守区间 [[16]](https://cseweb.ucsd.edu/~vahdat/papers/b4-sigcomm13.pdf)。Google 在 SIGCOMM 2013 公开的全球软件定义广域网 B4 论文中，放弃了路由器各自按单条最短路发包的做法，由中央流量工程控制器将弹性跨洲需求按优先级切分至多条并行隧道并求解近似最大流/公平带宽分配，把多条核心链路推至接近 100% 利用率，全网长期平均利用率达 70%，获得 2–3 倍链路效率提升 [[16]](https://cseweb.ucsd.edu/~vahdat/papers/b4-sigcomm13.pdf)。

在大规模计算调度领域，Gog 等人在 USENIX OSDI 2016 发表的集中式调度器 Firmament，将异构集群的任务放置建模为连续演化的最小费用最大流（MCMF）网络——边容量编码核数与槽位上限，边费用编码数据本地性与等待代价 [[17]](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog)。通过在 12,500 台机器的 Google 工作负载轨迹上融合多求解器与增量残量图复用，Firmament 以亚秒级放置延迟实现相比同模型前代系统 Quincy 20 倍的调度加速，并在真实集群对比中将批处理响应时间改善 6 倍 [[17]](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog)。

### 5.5 【示意】AI 工程落点：多 Agent 工具调用 DAG 与推理算力流分配

以下为按机制构造的示意算例：
- **多 Agent 编排与计算图执行**：PyTorch/XLA 算子反向传播（见 [MATH-07](./07-calculus-autodiff-and-backprop.md)）与多 Agent 并行工具工作流本质上都是带延迟权重的 DAG。用 Kahn 拓扑序并行派发无依赖工具调用，再以 CPM 定位 `slack = 0` 的慢工具节点优先加缓存或切小模型，可将端到端延迟压近理论下界 $`T_\infty`$；同时必须在编排层接入环检测，拦截 Agent 相互委托触发的无限 Token 循环。
- **推理集群请求-GPU 流量匹配**：多区域推理网关可将「请求批次 — GPU 实例池」建为带容量与 KV Cache 亲和度费用的二分流网络。利用最小割与 Hall 子集诊断，能一眼区分限流究竟源于「长上下文特化机型显存槽位局部枯竭」还是「上游总入口带宽受限」，避免在非瓶颈池盲目扩卡。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A：拆解五个高频图论误区

**Q1：图里有负权边时，把所有边权统一加上大常数 $`M`$ 全变正，再跑 Dijkstra 行不行？**

不行。每条边加常数 $`M`$ 会使含 $`k`$ 跳的路径额外背上 $`k\cdot M`$ 惩罚，直接扭曲不同跳数路径的相对顺序（1 跳权 10 加 100 变 110，3 跳总权 6 的更优路却变 306）。合法保序变换是 Johnson 势能重赋权 $`w'(u,v) = w(u,v) + p(u) - p(v)`$，沿路径求和时中间势能两两抵消，总增量恒为与跳数无关的 $`p(s) - p(t)`$，而求势能 $`p`$ 需先跑一遍 Bellman-Ford。

**Q2：最小生成树（MST）和单源最短路径树（SPT）都是连结全图的树，两者一样吗？**

目标完全不同。MST 极小化整棵树所有边权之和（省光纤总造价），SPT（Dijkstra 产出）极小化从固定根 $`s`$ 到每个点的单源路径权（压端到端延迟）。例如三角形 `(s,a)=5, (s,b)=5, (a,b)=2`：SPT 选两条 5（总权 10，到 `b` 耗时 5），而 MST 选 `(s,a)=5` 与 `(a,b)=2`（总权 7，但 `s` 经 `a` 到 `b` 要花 7）。

**Q3：Tarjan SCC 和 Kahn 拓扑排序都是 $`O(|V|+|E|)`$，工程里怎么选？**

看业务语义是「拒环」还是「分析环」。硬性禁止循环依赖的构建与迁移编排优先用 Kahn：非递归无爆栈风险，且每轮零入度队列天然给出可并行执行的分层批次；需要把存量循环依赖完整圈出、按强连通团治理或缩点做下游影响分析时，则选 Tarjan（超深大图建议改显式迭代栈防递归溢出）。

**Q4：残量图里的反向边到底有什么用？去掉反向边反复找正向路不行吗？**

去掉反向边会退化为无反悔贪心。在 4 节点图 `S->u(1), S->v(1), u->v(1), u->T(1), v->T(1)` 中真实最大流为 2；若首轮恰好沿 `S->u->v->T` 推了 1，正向边 `u->v` 满载后无反向边就再找不到正向路，错停在 1。有了反向边 `v->u`，第二轮可沿 `S->v->u->T` 撤回 `u->v` 的流量并改道，准确达到最大流 2。

**Q5：为什么排班或集群调度求出满编最大流后，还要升级为最小费用最大流（MCMF）？**

纯最大流把所有可行通路一视同仁，不在乎延迟、数据本地性或跨机架代价。给每条边附加单位流量费用并在残量图上每次沿最短费用增广路推流，即可在保证最大吞吐的前提下同步极小化延迟与迁移开销，这也是 Firmament 等现代调度器的核心架构 [[17]](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog)。

### 6.2 工程师图模型评审自检清单

| 编号 | 评审检查项 | 对应数学不变量 | 失守后果 |
|---|---|---|---|
| 1 | 稀疏大图是否避免 $`O(\lvert V\rvert^2)`$ 邻接矩阵而用邻接表 / CSR | 握手定理 $`\sum \deg^+ = \lvert E\rvert`$ | 内存溢出或遍历退化为平方级 |
| 2 | 依赖调度器是否强制校验拓扑输出节点数等于 $`\lvert V\rvert`$ | DAG 无环充要条件（定理 1） | 循环依赖导致构建挂死或启动死锁 |
| 3 | 压缩流水线工期前是否计算 `slack` 并预演旁支瓶颈转移 | CPM 两趟 DP 关键路径边界 | 重金优化非关键任务，总耗时零改善 |
| 4 | 手写 Tarjan SCC 是否严格区分 `v in on_stack` 与 `v in disc` | DFS 活跃栈横叉边守卫 | 无环上下游被误合并为假环 |
| 5 | 选用 Dijkstra 时是否在入口断言全图边权 $`w \ge 0`$ | 首次出堆即全局最优（定理 2a） | 遇负权边静默产出偏大错路 |
| 6 | 加权 A* 提速是否明确区分 $`w \le 1`$ 与 $`w > 1`$ 业务契约 | 可采纳性 $`h \le h^*`$ 与 $`w`$-次优界 | 强最优场景被过估启发式带入高价区 |
| 7 | 最大流是否选用 BFS 最短增广（EK）或分层阻塞流（Dinic） | 强多项式跳数单调性 | 朴素 DFS 在大容量图上触发 $`O(U)`$ 卡死 |
| 8 | 扩容带宽或加卡前是否先求终态残量图最小割 / Hall 子集 | 最大流最小割强对偶与 König 定理 | 预算砸向非割边或非瓶颈池，收益为零 |

---

## 延伸阅读

- **本书关联**：偏序与 Kahn 基础见 [MATH-01](./01-discrete-logic-and-invariants.md)；稀疏矩阵 CSR 与连续图拉普拉斯见 [MATH-04](./04-numerical-linear-algebra-and-sparsity.md)；线性规划与强对偶见 [MATH-08](./08-convex-optimization-duality-and-curvature.md)；不动点迭代见 [MATH-09](./09-fixed-points-and-contraction-mapping.md)；算法复杂度与摊还分析见上一篇 [MATH-23](./23-complexity-recurrences-and-amortized-analysis.md)；后续集群反馈控制与装箱优化见 [MATH-26](./26-feedback-control-timeseries-and-scheduling.md)。
- **经典教材与讲义**：Jeff Erickson《Algorithms》（2019）第 6–11 章对 DFS/SCC、MST 切割性质、最短路与最大流最小割给出了自包含证明 [[1]](https://jeffe.cs.illinois.edu/teaching/algorithms/)；Kleinberg 与 Tardos《Algorithm Design》（2005）第 7 章系统展示了如何把真实调度、分割与供应链问题归约为网络流 [[2]](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/)；Princeton《Algorithms, 4th Edition》在线讲义提供了全部经典图算法的清晰实现与复杂度对照 [[4]](https://algs4.cs.princeton.edu/42digraph/) [[9]](https://algs4.cs.princeton.edu/64maxflow/)。

---

## 参考文献

[1] Jeff Erickson. Algorithms (2019) [https://jeffe.cs.illinois.edu/teaching/algorithms/](https://jeffe.cs.illinois.edu/teaching/algorithms/)

[2] Jon Kleinberg, Éva Tardos. Algorithm Design (2005) [https://www.cs.princeton.edu/~wayne/kleinberg-tardos/](https://www.cs.princeton.edu/~wayne/kleinberg-tardos/)

[3] Jason Ku, Erik Demaine, Justin Solomon. MIT 6.006: Introduction to Algorithms (2020) [https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/)

[4] Robert Sedgewick, Kevin Wayne. Algorithms, 4th Edition — Section 4.2 Directed Graphs (2011) [https://algs4.cs.princeton.edu/42digraph/](https://algs4.cs.princeton.edu/42digraph/)

[5] Robert Sedgewick, Kevin Wayne. Algorithms, 4th Edition — Section 4.3 Minimum Spanning Trees (2011) [https://algs4.cs.princeton.edu/43mst/](https://algs4.cs.princeton.edu/43mst/)

[6] Robert Sedgewick, Kevin Wayne. Algorithms, 4th Edition — Section 4.4 Shortest Paths (2011) [https://algs4.cs.princeton.edu/44sp/](https://algs4.cs.princeton.edu/44sp/)

[7] Peter E. Hart, Nils J. Nilsson, Bertram Raphael. A Formal Basis for the Heuristic Determination of Minimum Cost Paths (1968) [https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf](https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf)

[8] L. R. Ford Jr., D. R. Fulkerson. Maximal Flow through a Network (1956) [https://doi.org/10.4153/CJM-1956-045-5](https://doi.org/10.4153/CJM-1956-045-5)

[9] Robert Sedgewick, Kevin Wayne. Algorithms, 4th Edition — Section 6.4 Maximum Flow (2011) [https://algs4.cs.princeton.edu/64maxflow/](https://algs4.cs.princeton.edu/64maxflow/)

[10] Michel X. Goemans. MIT 18.433: Lecture Notes on Bipartite Matching (2009) [https://math.mit.edu/~goemans/18433S09/matching-notes.pdf](https://math.mit.edu/~goemans/18433S09/matching-notes.pdf)

[11] Li Chen, Rasmus Kyng, Yang P. Liu, Richard Peng, Maximilian Probst Gutenberg, Sushant Sachdeva. Maximum Flow and Minimum-Cost Flow in Almost-Linear Time (2022) [https://arxiv.org/abs/2203.00671](https://arxiv.org/abs/2203.00671)

[12] Andrey Mokhov, Neil Mitchell, Simon Peyton Jones. Build Systems à la Carte: Theory and Practice (2020) [https://doi.org/10.1017/S0956796820000088](https://doi.org/10.1017/S0956796820000088)

[13] Bazel Project. Skyframe: The Parallel Evaluation and Incrementality Model of Bazel (2026) [https://bazel.build/reference/skyframe](https://bazel.build/reference/skyframe)

[14] PostgreSQL Global Development Group. PostgreSQL Lock Manager Deadlock Detection (deadlock.c) (2026) [https://github.com/postgres/postgres/blob/master/src/backend/storage/lmgr/deadlock.c](https://github.com/postgres/postgres/blob/master/src/backend/storage/lmgr/deadlock.c)

[15] John Moy. OSPF Version 2, IETF RFC 2328 (1998) [https://datatracker.ietf.org/doc/html/rfc2328](https://datatracker.ietf.org/doc/html/rfc2328)

[16] Sushant Jain et al. B4: Experience with a Globally-Deployed Software Defined WAN (2013) [https://cseweb.ucsd.edu/~vahdat/papers/b4-sigcomm13.pdf](https://cseweb.ucsd.edu/~vahdat/papers/b4-sigcomm13.pdf)

[17] Ionel Gog, Malte Schwarzkopf, Adam Gleave, Robert N. M. Watson, Steven Hand. Firmament: Fast, Centralized Cluster Scheduling at Scale (2016) [https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/gog)

---

上一篇：[MATH-23｜日常系统与算法工程｜算法复杂度、递推与摊还分析：主定理、势能法与 B+Tree/LSM 权衡](./23-complexity-recurrences-and-amortized-analysis.md) · [目录](./README.md) · 下一篇：[MATH-25｜日常系统与算法工程｜数论、有限域与密码学纠删码：同余、RSA/ECC、CRC32 与 Reed-Solomon](./25-number-theory-finite-fields-and-coding.md)
