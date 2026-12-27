# MATH-02｜工程数学底座｜形式化证明与类型系统：从 Curry-Howard 同构到 TLA+ 与 Lean

> **一句话**：类型检查是编译期构造证明，有界模型检测是有限状态空间上的穷举图搜索，交互定理证明则把对无限输入的归纳论证交给小型可信内核机械验算；三者分层把程序正确性从「测过几个样例」推进到「数学上排除整类缺陷」。
>
> 🎯 **这篇解决什么问题**：
> - 为什么结构体里塞 4 个 `bool` 标志位会平白造出 12 个非法状态，而改用和类型可在编译期将非法组合压成 0；
> - 为什么通过全部单测的并发扣款代码会在特定 6 步交错下把账户余额打成 -20，而加上双锁又会在 2 步内陷入死锁；
> - 为什么 AWS 用 TLA+ 在 DynamoDB 中挖出长达 35 步的最短丢数据反例，以及只查 Safety 为何会在锁管理器上漏掉活性缺陷；
> - 为什么多节点协议状态空间按 $`k^N`$ 指数增长，对称约简为何能把 12 节点的 1,677 万态压成 455 态，以及 Lean 4 与 AlphaProof 为何能在不信任大模型推理过程的前提下保证证明正确。
>
> 阅读路径与实证说明：第 1 章以三个工程困境引出四层防线；第 2–3 章建立构造性证明、Curry-Howard 同构、代数数据类型基数、安全/活性分解与对称约简的形式化框架及三条定理证明；第 4 章以纯 Python 标准库给出五组复算；第 5–6 章剖析 AWS TLA+、seL4、AlphaProof 三起公开案例、推理路由示意与直觉 Q&A。所有数值均经脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（Curry-Howard 同构）**：直觉主义逻辑的蕴含、合取、析取与真假，与编程语言的函数、积、和及单位/空类型一一对应 [[1]](https://doi.org/10.1145/2699407) [[2]](https://www.cs.cmu.edu/~crary/819-f09/Howard80.pdf)；通过类型检查的总函数即命题的构造性证明 [[3]](https://www.cis.upenn.edu/~bcpierce/tapl/)。
- **结论 2（类型基数算术）**：积类型按乘法膨胀，和类型按加法叠加；4 个互斥布尔标志改写为 4 分支和类型将基数从 16 压至 4（消除 75.0% 非法态），带载荷请求结构体改写为和类型将基数从 528 压至 17（消除 96.78% 非法态）[[4]](https://doi.org/10.1145/2018396.2018413)。
- **结论 3（安全与活性分解）**：Alpern 与 Schneider 证明任何并发性质都可分解为 Safety（坏事永不发生，有限前缀可反驳）与 Liveness（好事终会发生，需无限轨迹反驳）的交集 [[6]](https://doi.org/10.1016/0020-0190%2885%2990056-0)；只查 Safety 会放行死锁 [[11]](https://doi.org/10.1145/2699417)。
- **结论 4（模型检测与对称约简）**：显式 BFS 模型检测保证产出最短 Safety 反例 [[7]](https://doi.org/10.1007/BFb0025774) [[9]](https://lamport.azurewebsites.net/tla/book.html)；对 $`N`$ 个可互换节点（每节点 $`k`$ 态）按置换群 $`S_N`$ 取商，可将 $`k^N`$ 压至 $`\binom{N+k-1}{k-1}`$ [[10]](https://doi.org/10.1007/BF00625970)，$`k=4, N=12`$ 时缩减 36,873 倍。
- **结论 5（小型可信内核）**：在 Lean 4 与 Isabelle/HOL 中，无论证明由人工编写（seL4 以约 20 万行证明覆盖 8,700 行 C 内核 [[12]](https://doi.org/10.1145/1629575.1629596)）还是由 AI 搜索（AlphaProof 在 IMO 2024 联合获 28/42 分达银牌线 [[16]](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/)），最终正确性仅由精简类型检查内核裁定 [[14]](https://doi.org/10.1007/978-3-030-79876-5_37)。

本篇承接 [MATH-01](./01-discrete-logic-and-invariants.md) 的离散逻辑与循环不变量，把手工归纳升级为编译器、模型检测器与定理证明器三层机械防线，收口全书「抽象与不变量」维度；[MATH-03](./03-linear-algebra-operators-and-svd.md) 将转向连续线性空间，而「搜索与验证解耦」思维也将贯通 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 的可验证奖励对齐。

![按保证强度与验证成本权衡，选对程序正确性防线](assets/02-formal-verification-and-proof-thinking/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 单测全绿为何仍拦不住非法态与并发竞态 | 样本覆盖 vs 全空间量化 | 布尔爆炸、并发透支、35 步反例 |
| 第 2 章 | 逻辑证明如何映射成类型系统与程序 | 构造性证明、Curry-Howard、ADT 基数、$`\Pi/\Sigma`$ | Rust/OCaml 和类型、Lean 4 依赖类型 |
| 第 3 章 | Safety、Liveness 与对称约简如何严格证明 | LTL/TLA、拓扑分解、BFS、群商空间 | TLA+/TLC 协议验证与反例定位 |
| 第 4 章 | 五组核心机制的精确数值边界如何复算 | 组合子双射、显式 BFS、轨道计数 | 528→17 压缩、6 步透支、2 步死锁 |
| 第 5 章 | 工业界与前沿 AI 如何分层落地形式化 | TLA+ 规约、前向模拟精化、可信内核 | AWS DynamoDB、seL4、AlphaProof |
| 第 6 章 | 高频形式化误区如何澄清、评审查什么 | 成本收益边界、公平性限制 | 八项类型与形式化评审自检表 |

---

## 第 1 章 · 动机与直觉：为什么测试覆盖率拉满，线上依然会爆竞态和非法状态

[MATH-01](./01-discrete-logic-and-invariants.md) 剖析了单线程算术前提失真引发的溢出；进入数据结构建模与多线程并发协议后，缺陷不再藏在单一边界值里，而是藏在组合爆炸的状态空间与调度交错中。

### 1.1 动机算例一：四个布尔标志造出十二个幽灵状态

网络连接只有 4 个互斥阶段：`Idle`、`Connecting`、`Connected`、`Closed`。若用 4 个独立字段 `(is_idle, is_connecting, is_connected, is_closed)` 编码，结构体值域是笛卡尔积 $`\mathrm{Bool}^4`$，共有 $`2^4 = 16`$ 种组合，其中仅 4 种合法，其余 12 种（75.0%）全是非法态（1 个全假、6 个两真、4 个三真、1 个全真）。任一异步回调漏清旧标志，对象就滑入「既已连接又已关闭」的矛盾态。再叠加 `Option<T>` 与 `Option<E>`，3 个标志配两个可选载荷在 $`|T|=10, |E|=5`$ 时即膨胀至 528 态，其中 511 态（96.78%）非法，逼出满屏防御性 `if`。

### 1.2 动机算例二：二十行并发扣款里的六步透支与两步死锁

共享账户初值 100，双线程 `T0`、`T1` 各扣 60。无锁的「先读、再判、后扣（Check-Then-Act）」在单线程测试里全部通过，但在并发交错下，两条线程可先后读到 100 并通过检查，各扣 60 后余额变成 -20，仅 6 步击穿 `bal >= 0` 不变量。若改给双账户互转加细粒度锁——`T0` 先锁 A 后锁 B，`T1` 先锁 B 后锁 A——余额守恒在全部 13 个可达态上 100% 成立，却只需 2 步就会互锁僵死。只盯「坏事没发生」，完全看不见「好事再也不会发生」。

### 1.3 动机算例三：人脑审不出的三十五步分布式反例

在分布式存储协议中，故障、恢复与消息乱序交织深度远超 6 步。AWS 团队公开报告，他们用 TLA+ 为 DynamoDB 复制与成员管理写出 939 行规约后，TLC 模型检测器挖出 3 个深层缺陷，其中一条导致数据丢失的最短反例长达 35 步高层操作 [[11]](https://doi.org/10.1145/2699417)——此前它已躲过完整的设计评审、代码审查与测试。

测试是在庞大执行空间中做有限采样，擅长证伪而难证真。沿着 fig-01 的四层防线向上：用静态 ADT 消除非法态，用有界模型检测穷举并发交错，对极小高危内核与数学命题再动用定理证明器。

---

## 第 2 章 · 形式化定义与代数/状态图视角：证明论、Curry-Howard 同构与代数数据类型

### 2.1 直接证明、反证法与构造性证明

数学证明的三条基本路径对应着截然不同的计算含义：

1. **直接证明**：假定 $`P`$，按推理规则步步推出 $`Q`$，对应从输入 `P` 算出输出 `Q` 的纯函数。
2. **经典反证法**：假定 $`\neg P`$ 导出矛盾 $`\bot`$，再借双重否定消去律 $`\neg\neg P \implies P`$（等价于排中律 $`P \lor \neg P`$）断言 $`P`$ 为真。
3. **构造性证明（直觉主义逻辑）**：断言存在对象时必须给出可执行算法，把满足性质的见证（Witness）真正算出来。

考察经典命题「存在两个无理数 $`a, b`$ 使 $`a^b`$ 为有理数」：

- **非构造证法**：令 $`x = \sqrt{2}^{\sqrt{2}}`$。由排中律，若 $`x \in \mathbb{Q}`$ 则取 $`a=b=\sqrt{2}`$；若 $`x \notin \mathbb{Q}`$ 则取 $`a=x, b=\sqrt{2}`$ 得 $`a^b = (\sqrt{2})^2 = 2 \in \mathbb{Q}`$。命题得证，但读者依然不知道哪一对才是正解。
- **构造性证法**：直接取见证 $`a = \sqrt{2}`$、$`b = 2\log_2 3 = \log_2 9`$。若 $`\log_2 9 = p/q`$（$`p, q \in \mathbb{Z}^+`$），则 $`2^p = 3^{2q}`$ 违背算术基本定理，故 $`b`$ 无理，且：

$$
a^b = (\sqrt{2})^{\log_2 9} = 2^{\frac{1}{2}\log_2 9} = 2^{\log_2 3} = 3 \in \mathbb{Q}
$$

注意直觉主义逻辑并不反对反证否定命题——因为 $`\neg P`$ 的定义本身就是 $`P \to \bot`$，故由假设导出矛盾完全是构造性的；它拒绝的只是把「存在性无法被推翻」当成「已握有见证」。程序世界天然属于构造性数学：调用方需要的是可运行的值对象，而不是「不存在空指针矛盾」的哲学断言。

### 2.2 Curry-Howard 同构：命题即类型、证明即程序

Haskell Curry（1934）与 William A. Howard（1969 稿 / 1980 发表）[[2]](https://www.cs.cmu.edu/~crary/819-f09/Howard80.pdf) 揭示，直觉主义自然演绎与简单类型 $`\lambda`$-演算具有完全一致的结构，Philip Wadler（2015）将其总结为 **Propositions as Types（命题即类型）** [[1]](https://doi.org/10.1145/2699407)。同一条判断式 $`\Gamma \vdash e : \tau`$，在类型论里读作「上下文 $`\Gamma`$ 下程序 $`e`$ 的类型为 $`\tau`$」，在逻辑里读作「前提 $`\Gamma`$ 下 $`e`$ 是命题 $`\tau`$ 的构造性证明」。

| 自然演绎规则 | 简单类型 $`\lambda`$-演算规则 |
|---|---|
| 蕴含引入 / 假言推理（$`A \to B`$） | 函数抽象 $`\lambda x:A.\, e`$ / 函数应用 $`f(a)`$ |
| 合取引入 / 消去（$`A \land B`$） | 积类型配对 $`(a, b)`$ / 投影 `fst`, `snd` |
| 析取引入 / 分情况消去（$`A \lor B`$） | 和类型注入 `Inl`, `Inr` / 穷尽模式匹配 `match` |
| 爆炸原理（$`\bot \to A`$） | 空类型消去 `absurd : Never -> A` |

同构同样贯通计算动态：程序求值的 $`\beta`$-归约 $`(\lambda x:A.\, e)\, v \longrightarrow_\beta e[x := v]`$，恰好对应逻辑证明中的切消去（Cut Elimination / Proof Normalization）[[1]](https://doi.org/10.1145/2699407)。

![命题即类型、证明即程序，逻辑联结词一一对应类型构造](assets/02-formal-verification-and-proof-thinking/fig-02.svg)

三个基本组合子直观展示了「函数即证明」：

- **恒等 $`I`$**：`id(x: A) -> A = x`，证明 $`A \to A`$；
- **弱化 $`K`$**：`const(x: A) -> (B -> A) = (_ => x)`，证明 $`A \to (B \to A)`$；
- **替换 $`S`$**：`subst(f)(g)(a) = f(a)(g(a))`，证明 $`(A \to B \to C) \to (A \to B) \to A \to C`$。

关键前提在于终止性：图灵完备语言若允许无限递归 `def loop() -> Never: return loop()`，任何类型都会被死循环居住，逻辑一致性随之崩塌。因此定理证明器（Lean 4、Coq/Rocq）必须实施良基终止检查；而工程语言则依托 Benjamin Pierce 总结的类型安全双定理 [[3]](https://www.cis.upenn.edu/~bcpierce/tapl/)：进展性（良类型表达式要么已是值，要么能继续求值不卡死）与保持性（单步求值不改变表达式类型）。

### 2.3 代数数据类型（ADT）与基数算术

以 $`|T|`$ 记有限类型 $`T`$ 的合法值基数，全部数据结构构造严格服从集合代数律：$`|0| = 0`$（`Never`）、$`|1| = 1`$（`Unit`）、$`|\mathrm{Bool}| = 2`$、和类型 $`|A + B| = |A| + |B|`$、积类型 $`|A \times B| = |A| \cdot |B|`$、指数类型 $`|A \to B| = |B|^{|A|}`$。由此派生三条高频同构：

1. **分配律**：$`A \times (B + C) \cong (A \times B) + (A \times C)`$，可将枚举各分支共享的公共字段提取到外层而不改变状态空间；
2. **柯里化同构**：$`((A \times B) \to C) \cong (A \to (B \to C))`$，基数满足 $`|C|^{|A|\cdot|B|} = (|C|^{|B|})^{|A|}`$；
3. **可选与结果类型**：$`|\mathrm{Option}\langle T\rangle| = |T| + 1`$，$`|\mathrm{Result}\langle T, E\rangle| = |T| + |E|`$。

设业务合法状态集为 $`\mathcal{V}`$、代码类型值域为 $`\mathcal{T}`$（$`\mathcal{V} \subseteq \mathcal{T}`$），定义非法状态冗余率：

$$
\eta_{\text{illegal}} = 1 - \frac{|\mathcal{V}|}{|\mathcal{T}|}
$$

Yaron Minsky 倡导的工程准则「**使非法状态不可表示（Make Illegal States Unrepresentable）**」[[4]](https://doi.org/10.1145/2018396.2018413)，在数学上就是通过和类型令 $`|\mathcal{T}| = |\mathcal{V}|`$、使 $`\eta_{\text{illegal}} = 0`$。用 $`n`$ 个布尔标志编码 $`n`$ 个互斥阶段时 $`\eta_{\text{illegal}} = 1 - n/2^n`$（$`n=4`$ 为 75.0%，$`n=8`$ 达 96.88%）；改用和类型 `enum RequestState<T, E> { Idle, Loading, Ready(T), Failed(E) }` 后，图 fig-03 左图那 12 个红格与带载荷场景下 511 个非法组合被编译器直接抹除，配合穷尽 `match` 还能在新增枚举分支时自动标出全部漏改点。

![四个布尔标志藏十二个非法态，改用和类型彻底归零](assets/02-formal-verification-and-proof-thinking/fig-03.svg)

### 2.4 依赖类型与 Lean 4 小型可信内核

普通 ADT 难以表达「两个长度分别为 $`n, m`$ 的向量拼接后长度为 $`n+m`$」这类值相关约束。Thierry Coquand 与 Gérard Huet 提出的构造演算 [[13]](https://doi.org/10.1016/0890-5401%2888%2990005-3) 将量词映为两类依赖类型（见 fig-02 末行）：

- **依赖函数（$`\Pi`$-类型，对应 $`\forall`$）**：$`\Pi (x:A),\, B(x)`$，有限基数 $`\prod_{x\in A} |B(x)|`$；
- **依赖对（$`\Sigma`$-类型，对应 $`\exists`$）**：$`\Sigma (x:A),\, B(x)`$，由见证 $`a:A`$ 与证据 $`p:B(a)`$ 组成，有限基数 $`\sum_{x\in A} |B(x)|`$。

在 Lean 4 [[14]](https://doi.org/10.1007/978-3-030-79876-5_37) 中，长度索引向量 `Vect α n` 把越界检查完全前移到编译期：

```lean
inductive Vect (α : Type) : Nat -> Type where
  | nil  : Vect α 0
  | cons : α -> Vect α n -> Vect α (n + 1)

def head : Vect α (n + 1) -> α
  | .cons x _ => x
```

试图把 `Vect.nil`（类型 `Vect α 0`）传给 `head` 时，编译器因 $`0 \neq n + 1`$ 直接拒接。Lean 4 恪守 de Bruijn 小型可信内核原则：无论证明由人类策略脚本还是 AI 树搜索拼出，最终都必须展开为底层依赖类型项交由精简独立的内核验算，从根源阻断推理幻觉。基于 Lean 构建的社区统一数学库 Mathlib [[15]](https://doi.org/10.1145/3372885.3373824) 已覆盖现代数学核心主干，为机器化验证提供可复用的定理地基。

---

## 第 3 章 · 核心定理推导：安全与活性分解、有界模型检测与对称约简

静态类型守住数据结构，而分布式共识、锁协议与多副本复制的正确性落在无限时间轨迹与并发交错上，需要时序逻辑与模型检测。

### 3.1 状态迁移系统、轨迹与时序算子

按 Amir Pnueli（1977）的线性时序逻辑 LTL [[5]](https://doi.org/10.1109/SFCS.1977.32) 与 Leslie Lamport 的动作时序逻辑 TLA [[8]](https://doi.org/10.1145/177492.177726) [[9]](https://lamport.azurewebsites.net/tla/book.html)，并发系统抽象为迁移系统 $`\mathcal{M} = (\mathcal{S}, \mathcal{S}_0, \mathcal{R})`$，合法运行是一条无穷状态轨迹 $`\sigma = s_0, s_1, \dots \in \mathcal{S}^\omega`$，性质即轨迹子集 $`P \subseteq \mathcal{S}^\omega`$。两条基本模态算子为「总是」$`\Box \Phi`$ 与「最终」$`\Diamond \Phi \equiv \neg\Box\neg\Phi`$。TLA+ 把系统规约统一写为：

$$
\mathrm{Spec} \triangleq \mathrm{Init} \land \Box[\mathrm{Next}]_v \land \mathrm{Fairness}
$$

其中 $`[\mathrm{Next}]_v \triangleq \mathrm{Next} \lor (v' = v)`$ 允许停顿步（Stuttering Invariance，支撑跨层精化），$`\mathrm{Fairness}`$（弱公平 $`\mathrm{WF}`$ / 强公平 $`\mathrm{SF}`$）排除调度器永久饿死就绪动作的退化轨迹。以第 1.2 节互斥扣款为例，TLA+ 核心动作只需数行谓词即可精确描述：

```tla
Acquire(t) == pc[t] = "IDLE" /\ lock = "NONE"
              /\ lock' = t /\ pc' = [pc EXCEPT ![t] = "READ"] /\ UNCHANGED <<bal, ok>>
SafetyInv  == bal >= 0 /\ bal + 60 * ok = 100 /\ ~(pc[0] = "CRIT" /\ pc[1] = "CRIT")
```

### 3.2 安全性质、活性性质与 Alpern-Schneider 分解定理

Bowen Alpern 与 Fred B. Schneider（1985）形式化了并发验证中两条正交性质 [[6]](https://doi.org/10.1016/0020-0190%2885%2990056-0)：

- **安全性质（Safety）**：任何违约轨迹都存在不可挽回的有限坏前缀：
  $$
  \forall \sigma \in \mathcal{S}^\omega,\quad \sigma \notin P \implies \exists i \ge 0,\; \forall \beta \in \mathcal{S}^\omega,\; \sigma[0..i]\cdot\beta \notin P
  $$
- **活性性质（Liveness）**：任何有限前缀都仍存在合法延拓进入 $`P`$：
  $$
  \forall \alpha \in \mathcal{S}^*,\quad \exists \beta \in \mathcal{S}^\omega,\; \alpha\cdot\beta \in P
  $$

**定理 1（Alpern-Schneider 分解定理，1985）**
在 $`\mathcal{S}^\omega`$ 上赋予前缀度量 $`d(\sigma,\tau) = 2^{-\inf\{i : \sigma_i \neq \tau_i\}}`$（$`\sigma \neq \tau`$，相等则为 0），则：（1）安全性质恰为闭集，活性性质恰为稠密集；（2）任意性质 $`P \subseteq \mathcal{S}^\omega`$ 都可写成某个安全性质 $`S`$ 与某个活性性质 $`L`$ 的交集 $`P = S \cap L`$。

**证明**

在前缀度量下，以 $`\sigma`$ 为心、半径 $`2^{-i}`$ 的开球恰好是以 $`\sigma[0..i]`$ 为前缀的全部轨迹集。故 $`P`$ 为闭集等价于其补集为开集——每个 $`\sigma \notin P`$ 都有某个前缀开球全落在 $`P`$ 外，与 Safety 定义一致；$`L`$ 稠密等价于与每个非空开球相交——每个有限前缀都可延拓进 $`L`$，与 Liveness 定义一致。

取 $`S = \overline{P}`$（闭集即 Safety），并令 $`L \triangleq P \cup (\mathcal{S}^\omega \setminus \overline{P})`$。由 $`P \subseteq \overline{P}`$ 立刻得 $`S \cap L = \overline{P} \cap P = P`$。对任意非空开集 $`U`$：若 $`U \cap P \neq \emptyset`$ 则 $`U \cap L \neq \emptyset`$；若 $`U \cap P = \emptyset`$ 则 $`U`$ 与 $`\overline{P}`$ 不交，故 $`U \subseteq \mathcal{S}^\omega \setminus \overline{P} \subseteq L`$，仍有 $`U \cap L \neq \emptyset`$。于是 $`L`$ 稠密即为 Liveness。证毕。

工程推论很明确：空转死循环满足几乎所有 Safety 不变量却彻底丧失 Liveness；任何并发协议验证必须同时核查二者。

### 3.3 有界模型检测与 BFS 最短反例定理

Clarke 与 Emerson（1981）[[7]](https://doi.org/10.1007/BFb0025774) 及 Sifakis 开创的模型检测将验证转化为有限图搜索；TLC [[9]](https://lamport.azurewebsites.net/tla/book.html) 默认用广度优先搜索（BFS）遍历可达图。

**定理 2（BFS 安全检验完备性与最短反例定理）**
设 $`\mathrm{Reach}(\mathcal{S}_0)`$ 有限、状态安全谓词为 $`I`$。维护已访问集合的 BFS 在 $`O(|\mathrm{Reach}| + |\mathcal{E}_{\mathrm{Reach}}|)`$ 内停机，且：（1）首次触发 $`\neg I(s^*)`$ 时沿父指针回溯的路径必是步数严格最短的反例；（2）若全图遍历无违约，则对全部无穷合法轨迹满足 $`\Box I`$。

**证明**

每态至多入队一次、每边至多扫描一次，故有限步停机。对深度 $`d = 0, 1, \dots`$ 施归纳：队列按先进先出逐层弹出与初态集最短距离为 $`d`$ 的全部状态，所有深度小于 $`d`$ 的状态必在深度 $`d`$ 之前完成 $`I`$ 检验，故首次命中违约态 $`s^*`$ 的深度最小，父指针链即为最短反例。若全集皆满足 $`I`$，因任意无穷轨迹的状态皆落入 $`\mathrm{Reach}(\mathcal{S}_0)`$，故 $`\mathcal{M} \models \Box I`$。证毕。

![无锁交错六步击穿余额不变量，双锁反序两步陷入死锁](assets/02-formal-verification-and-proof-thinking/fig-04.svg)

至于活性检验：无死锁可在 BFS 中直接检查「是否存在无出边的非终态」；一般 LTL 活性 $`\Diamond \Phi`$ 则通过寻找从初态可达、全程满足 $`\neg\Phi`$ 且满足公平约束的强连通分量坏环（套索轨迹）来判定。

### 3.4 状态空间爆炸与对称约简定理

若 $`N`$ 个对称节点各自具有 $`k`$ 个本地态，有标号状态空间为 $`|\mathcal{S}_{\text{raw}}| = k^N`$，随 $`N`$ 呈指数爆炸。Emerson 与 Sistla（1996）[[10]](https://doi.org/10.1007/BF00625970) 证明，当协议对节点置换群 $`G \le S_N`$ 保持自同构不变性时，可在轨道商空间上等价验证。

**定理 3（对称群商空间约简与精确基数定理）**
设 $`G \le S_N`$ 作用在 $`\mathcal{S} = \{1,\dots,k\}^N`$ 上，且对一切 $`g \in G`$ 满足初态不变（$`s \in \mathcal{S}_0 \iff g(s) \in \mathcal{S}_0`$）、迁移不变（$`(s,s') \in \mathcal{R} \iff (g(s),g(s')) \in \mathcal{R}`$）与安全谓词不变（$`I(g(s)) = I(s)`$）。令商系统 $`\mathcal{M}/G`$ 将同轨道状态归并为规范代表元 $`\mathrm{canon}(s)`$，则 $`\mathcal{M} \models \Box I \iff \mathcal{M}/G \models \Box I`$；当 $`G = S_N`$ 时，商空间基数从指数 $`k^N`$ 严格降为多项式：

$$
|\mathcal{S}/S_N| = \binom{N + k - 1}{k - 1} = O\bigl(N^{k-1}\bigr)
$$

**证明**

原系统合法轨迹逐态取轨道即得商系统轨迹；反之，商系统每步 $`([s_i], [s_{i+1}]) \in \mathcal{R}/G`$ 存在代表元边 $`(u, v) \in \mathcal{R}`$，对已抬升的 $`\tilde{s}_i \in [s_i]`$ 取 $`g \in G`$ 使 $`g(u) = \tilde{s}_i`$，由迁移不变性得 $`(\tilde{s}_i, g(v)) \in \mathcal{R}`$，归纳抬升为等长原轨迹，且沿途 $`I`$ 取值由 $`G`$-不变性保持一致，双模拟等价成立。

当 $`G = S_N`$ 时，两元组同轨道当且仅当各本地状态 $`1..k`$ 的节点计数向量 $`(c_1, \dots, c_k)`$ 相同，即满足 $`c_1 + \dots + c_k = N \; (c_j \in \mathbb{N})`$ 的非负整数解个数。由隔板法（Stars and Bars），方案数恰好为 $`\binom{N+k-1}{k-1}`$，对固定 $`k`$ 为关于 $`N`$ 的 $`k-1`$ 次多项式。证毕。

![节点状态数按指数增长，对称约简将百万态压至两百余](assets/02-formal-verification-and-proof-thinking/fig-05.svg)

图 fig-05 清晰呈现了 $`k=4`$ 时的对数级落差：$`N=10`$ 时原始空间突破百万态，对称商空间仅 286 态；$`N=12`$ 时 16,777,216 态压成 455 态（36,873×）。但需牢记边界：开启 TLA+ `SYMMETRY` 会混淆环路中具体节点身份，检验带公平假设的 Liveness 时应关闭对称集并在较小 $`N`$ 下单独运行 [[9]](https://lamport.azurewebsites.net/tla/book.html) [[10]](https://doi.org/10.1007/BF00625970)。

### 3.5 从有界验证到代码精化：前向模拟

模型检测止步于有界参数与高层规约。要将正确性打穿到任意规模 $`N`$ 与实际 C/汇编代码，定理证明器采用前向模拟精化（Forward Simulation）：定义抽象规约 $`\mathcal{M}_A`$ 与具体实现 $`\mathcal{M}_C`$ 之间的对应关系 $`R \subseteq \mathcal{S}_A \times \mathcal{S}_C`$，证明实现初态均有抽象对应态，且实现的每一步 $`c \to_C c'`$ 都能被抽象规约的零步或多步演化 $`a \to_A^* a'`$ 模拟并保持 $`R`$。由此，高层已证的 Safety 不变量自动继承至底层代码 [[12]](https://doi.org/10.1145/1629575.1629596)。

---

## 第 4 章 · Python 数值实证与边界条件拆解

本章五组实验由零第三方依赖的 Python 标准库脚本独立复算，正文数字与脚本输出逐位一致。

### 4.1 Curry-Howard 组合子、柯里化双射与构造性见证

在有限域 $`|A|=2, |B|=3, |C|=2`$ 上验证组合子与基数同构：

- **组合子**：`ch_id(42) == 42`、`ch_const("proof")(999) == "proof"`、`ch_subst(add)(double)(7) == 21` 全绿；
- **柯里化双射**：枚举全部 $`2^{2\times 3} = 64`$ 个积函数 $`(A \times B) \to C`$ 与全部 $`(2^3)^2 = 64`$ 个柯里化函数 $`A \to (B \to C)`$，逐一校验 `uncurry(curry(f))` 往返恒等，64/64 零偏差；分配律 $`|A\times(B+C)| = 10`$ 精确成立；
- **构造性见证**：取 $`a = \sqrt{2} \approx 1.4142135624`$、$`b = 2\log_2 3 \approx 3.1699250014`$，实算 $`a^b = 3.000000000000000`$，绝对误差 $`4.44 \times 10^{-16}`$。

### 4.2 代数数据类型基数算术对比

对比 $`n`$ 个互斥布尔标志（积类型 $`2^n`$）与 $`n`$ 分支和类型（基数 $`n`$）：

| 互斥阶段数 $`n`$ | 布尔积类型（$`2^n`$） | 和类型（$`n`$） | 非法状态数 | 非法状态占比 |
|---|---|---|---|---|
| 2 | 4 | 2 | 2 | 50.00% |
| 3 | 8 | 3 | 5 | 62.50% |
| 4 | 16 | 4 | 12 | 75.00% |
| 5 | 32 | 5 | 27 | 84.38% |
| 6 | 64 | 6 | 58 | 90.62% |
| 8 | 256 | 8 | 248 | 96.88% |

在 $`n=4`$ 时按汉明权重（为 `True` 的标志数）统计 16 态分布：权重 0（1 个）、权重 1（4 个合法）、权重 2（6 个）、权重 3（4 个）、权重 4（1 个）。扩展到带载荷请求状态机（$`|T|=10, |E|=5`$），朴素积类型 `(is_loading, is_error, is_ready, Option<T>, Option<E>)` 占 $`2^3 \times 11 \times 6 = 528`$ 态，精确和类型 `Idle | Loading | Ready(T) | Failed(E)` 仅占 $`1 + 1 + 10 + 5 = 17`$ 态，一次消除 511 个非法态（96.78%），压缩 31.06 倍。

### 4.3 双线程并发账户与锁状态机 BFS 模型检测

纯 Python 显式 BFS 模型检测器在三个并发模型上穷举全部可达状态的结果对照：

| 模型版本 | 可达状态数 | 转移边数 | Safety 违约态 | 死锁态（Liveness 违约） | 最短反例步数 |
|---|---|---|---|---|---|
| Model A：无锁 Check-Then-Act（初值 100，各扣 60） | 20 | 26 | 1 | 0 | 6 步（余额 -20） |
| Model B：单互斥锁 Mutex 保护临界区 | 17 | 16 | 0 | 0 | 无反例（2 终态均余额 40） |
| Model C：AB-BA 双账户反序加锁互转 | 13 | 14 | 0 | 1 | 2 步（永久死锁） |

**Model A 最短 Safety 反例轨迹（6 步）**

| 步数 | 动作 | `(pc0, pc1)` | `(r0, r1)` | `bal` | `ok` | Safety (`bal >= 0`) |
|---|---|---|---|---|---|---|
| 0 | 初态 | `(0, 0)` | `(None, None)` | 100 | 0 | 成立 |
| 1 | `T0:read(bal)` | `(1, 0)` | `(100, None)` | 100 | 0 | 成立 |
| 2 | `T0:check(r0>=60)->ok` | `(2, 0)` | `(100, None)` | 100 | 0 | 成立 |
| 3 | `T1:read(bal)` | `(2, 1)` | `(100, 100)` | 100 | 0 | 成立 |
| 4 | `T0:deduct(bal-=60)` | `(3, 1)` | `(100, 100)` | 40 | 1 | 成立 |
| 5 | `T1:check(r1>=60)->ok` | `(3, 2)` | `(100, 100)` | 40 | 1 | 成立 |
| 6 | `T1:deduct(bal-=60)` | `(3, 3)` | `(100, 100)` | -20 | 2 | 违约 |

Model A 共有 3 个终态（2 个合法 `bal=40` 与 1 个透支 `bal=-20`），常规测试常被串行路径掩盖，BFS 则确定性产出最短 6 步反例。Model B 用单把原子锁将读判写收进临界区，可达态减至 17、边减至 16，Safety 与 Liveness 全绿。Model C（`T0` 锁 A→B 转 30，`T1` 锁 B→A 转 20，初值各 100）在全部 13 态上满足 `bal_a + bal_b == 200`（0 次 Safety 违约），却在第 1 步 `T0:lock(A)`、第 2 步 `T1:lock(B)` 后立刻陷入无出边的死锁态，直白印证只查 Safety 会放行 Liveness 缺陷。

### 4.4 多节点状态空间 $`k^N`$ 与对称约简 $`\binom{N+k-1}{k-1}`$ 缩减表

当每节点具 $`k=4`$ 个本地状态时，原始空间与对称约简商空间精确对照如下：

| 节点数 $`N`$ | 原始状态数（$`4^N`$） | 对称约简轨道数（$`\binom{N+3}{3}`$） | 精确缩减倍率 |
|---|---|---|---|
| 1 | 4 | 4 | 1.00× |
| 2 | 16 | 10 | 1.60× |
| 3 | 64 | 20 | 3.20× |
| 4 | 256 | 35 | 7.31× |
| 5 | 1,024 | 56 | 18.29× |
| 6 | 4,096 | 84 | 48.76× |
| 8 | 65,536 | 165 | 397.19× |
| 10 | 1,048,576 | 286 | 3,666.35× |
| 12 | 16,777,216 | 455 | 36,873.00× |

脚本在 $`N=4, k=4`$ 上暴力枚举全部 256 个 4 元组并排序归类，实测轨道数恰为 35，与 $`\binom{7}{3} = 35`$ 完全吻合。固定 $`N=8`$ 横向对比 $`k \in \{3, 4, 5\}`$：$`k=3`$ 从 6,561 降至 45（145.80×），$`k=4`$ 从 65,536 降至 165（397.19×），$`k=5`$ 从 390,625 降至 495（789.14×）。

### 4.5 长度索引向量 `Vec(n)` 静态不变量验算

脚本中的 `IndexedVec` 模拟了 Lean 4 依赖向量：`IndexedVec(2, ("a","b"))` 拼接 `IndexedVec(3, ("c","d","e"))` 得长度 5 且首元素 `"a"`；对 `IndexedVec(0, ())` 调用 `head()` 触发 `LengthError` 拦截——在真实 Lean 4 编译器中该检查发生在编译期且零运行期开销。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】AWS 用 TLA+/TLC 验证 DynamoDB、S3 与锁管理器（CACM 2015）

Chris Newcombe 等人在 CACM 2015 公开了 AWS 自 2011 年起在 7 个工程团队、约 10 个大型分布式系统上落地 TLA+/PlusCal 与 TLC 的一手战绩 [[11]](https://doi.org/10.1145/2699417)：

- **DynamoDB（939 行 TLA+）**：在复制与成员管理协议中发现 3 个缺陷，最深的一条数据丢失反例需 35 步高层操作（故障、恢复与正常请求交错），此前已躲过完整评审与测试；
- **S3 与 EBS**：S3 底层容错网络算法（804 行 PlusCal）查出 2 个原缺陷及多个优化方案缺陷；S3 后台数据重分布（645 行 PlusCal）查出 1 个原缺陷及首个补丁的新缺陷；EBS 卷管理（102 行 PlusCal）查出 3 个缺陷；
- **内部分布式锁管理器（223 行 PlusCal）**：团队只写了 Safety 检查而未查 Liveness，结果上线前仍漏过一个活性缺陷——这与定理 1 及第 4.3 节 Model C 严丝合缝。

AWS 的核心经验在于定位清晰：把 TLA+ 当成写代码前的「可执行协议草稿纸」，用数周投入拦截最昂贵的架构级并发漏洞。

### 5.2 【公开案例】seL4 微内核的全链路机器证明（SOSP 2009）

Gerwin Klein 等人在 SOSP 2009 发表的 seL4 验证工作把机器证明打穿到了实际 C 代码 [[12]](https://doi.org/10.1145/1629575.1629596)：

- **规模与投入**：覆盖约 8,700 行 C 代码与 600 行汇编（约 1,200 行启动初始化代码在边界外），在 Isabelle/HOL 中编写了约 200,000 行证明脚本（证明/源码比超 20:1）；
- **三层前向模拟精化**：搭建「抽象规约 → 可执行规约（Haskell 原型）→ C 实现」精化链，把高阶隔离性质逐层继承到 C 语义；
- **显式可信计算基（TCB）**：论文诚实列出假设边界——C 编译器、底层汇编、硬件与启动代码。形式化验证的价值是将庞大的未知缺陷面压缩成极小且可独立审计的假设清单。

### 5.3 【公开案例】DeepMind AlphaProof 与 Lean 4：用可信内核驯服大模型幻觉（2024）

2024 年 7 月 25 日，Google DeepMind 公布基于 Lean 形式环境的 AlphaProof 与 AlphaGeometry 2 [[16]](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/) [[14]](https://doi.org/10.1007/978-3-030-79876-5_37)：

- **IMO 2024 实测**：在满分 42 分（6 题各 7 分）的规则下，经 Timothy Gowers 与 Joseph Myers 独立评分，联合系统解出 4 题全部满分，获 28/42 分，首次达到银牌标准（金牌线 29 分）。其中 AlphaProof 解出 3 题（含仅 5 名人类选手解出的最难第 6 题），AlphaGeometry 2 在 19 秒内解出第 4 题几何题，两道组合题（第 3、5 题）未解出；
- **搜索与验证解耦**：AlphaProof 以 Gemini 语言模型结合 AlphaZero 强化学习在 Lean 环境中生成候选证明步骤，每一步都由 Lean 依赖类型内核给出精确的通过/失败裁决（赛题由专家手工形式化，部分难题搜索长达三天）。

这展示了 AI 时代形式化证明的新范式：**寻找证明的搜索空间呈指数级，但用小型可信内核检验证明项只需确定性多项式时间**。这也直接呼应 [MATH-20](./20-llm-post-training-rlhf-dpo-and-grpo.md) 中的可验证奖励强化学习（RLVR）。

### 5.4 【示意】分布式大模型推理路由与租约协议的三层形式化防线

以下为按机制构造的示意算例。考察多节点大模型推理集群的 KV Cache 路由与权重加载租约管理器（节点四态 `Idle / LoadingWeights / Ready / Draining`，多网关并发争抢租约防重复加载撑爆显存）。按 fig-06 分层落地：

1. **数据层（ADT）**：用和类型 `Idle | Loading(lease_id) | Ready(model_meta) | Draining(inflight)` 替换布尔标志与双 `Optional`，编译期将非法态归零；
2. **协议层（TLA+/TLC）**：对「租约续期 + 脑裂重试 + 节点驱逐」写百余行规约，开 `SYMMETRY` 在 $`N=6`$（4,096 态压至 84 轨道）扫除双租约与显存超限 Safety 反例，再关 `SYMMETRY` 在 $`N=3`$ 排查活锁与饥饿 Liveness；
3. **关键原语层（Lean 4）**：仅将几百行多租户显存页表硬隔离分配器剥离为最小纯内核，用依赖类型证明区间无重叠与释放守恒，其余业务交由单测与模糊测试覆盖。

![按并发复杂度与缺陷代价分层，把形式化用在刀刃上](assets/02-formal-verification-and-proof-thinking/fig-06.svg)

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：用 Rust、OCaml 或 TypeScript 写了严格的和类型，还需要写单元测试吗？**

仍然需要。ADT 消除的是结构非法组合与遗漏枚举分支，但拦不住业务算术公式写反、外部 JSON 字段名拼错或延迟退化。合理分工是把非法态全部交给编译器归零，把测试留给数值语义与端到端契约。

**Q2：TLA+ 规约不能直接编译成生产代码，写它是不是重复劳动？**

不是。分布式系统最昂贵的返工来自协议层架构漏洞。按 AWS 经验 [[11]](https://doi.org/10.1145/2699417)，几百行 TLA+ 几周内就能抓出 35 步交错反例，比上线后再排查数据丢失便宜两个数量级；编码期再用确定性仿真与运行期断言守住规约对齐即可。

**Q3：模型检测把 $`N=3, 4, 5`$ 都跑绿了，是否证明对任意 $`N`$ 正确？**

不等价。有界模型检测只给出给定规模边界下的全路径完备保证，依赖小作用域假说捕获绝大多数并发缺陷；若需对任意 $`N`$ 的全参数绝对保证，仍须用定理证明器施数学归纳。

**Q4：对称约简能省几万倍内存，为什么不能无脑对所有性质开 `SYMMETRY`？**

对称约简要求协议与性质本身对节点置换不变；此外，在检验带弱/强公平约束的 Liveness 时，轨道折叠会模糊环路上具体节点身份，可能漏报或误报 [[9]](https://lamport.azurewebsites.net/tla/book.html) [[10]](https://doi.org/10.1007/BF00625970)。稳妥做法是开对称集跑大 $`N`$ 的 Safety，关对称集跑小 $`N`$ 的 Liveness。

**Q5：为什么常规业务代码很少做 Lean 4 / Isabelle 全量定理证明？**

受成本结构制约。seL4 证明与源码比超过 20:1 [[12]](https://doi.org/10.1145/1629575.1629596)，高频迭代的 CRUD 业务承受不起 20 倍维护成本。定理证明应聚焦「体积小、规格稳、事故代价极高」的可信内核，以及借助 AI 搜索自动补全证明的新兴场景。

### 6.2 工程师形式化与类型评审自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 类型基数冗余 | 是否用多个互斥 `bool` 或双 `Optional` 拼凑状态 | 到处写「同时成功又报错」的防御 `if` |
| 2 | 匹配穷尽性 | 新增枚举分支时编译器是否强制全仓报错 | `default: pass` 静默吞掉新状态 |
| 3 | 构造性见证 | 校验函数是否返回已类型化的见证而非裸 `bool` | 校验通过后下游仍重复判空解包 |
| 4 | Safety 断言 | 并发共享状态是否写清全局守恒与互斥不变量 | 余额负值、双主同持有效租约 |
| 5 | Liveness 补齐 | 协议审查是否同时排查死锁、活锁与饥饿 | 只保互斥，AB-BA 反序锁永久卡死 |
| 6 | 交错原子性 | Check-Then-Act 是否收进同一原子操作或锁内 | 单测全绿、压测偶发覆盖写与透支 |
| 7 | 模型检测边界 | 是否区分大 $`N`$ 对称 Safety 与小 $`N`$ 无对称 Liveness | 开对称集测活性或规模过小漏裂脑 |
| 8 | 可信核心隔离 | 高危状态机是否与外部 IO 剥离成极小纯内核 | 核心算法与业务胶水缠绕难独立验证 |

---

## 延伸阅读

- **离散基础与归纳起点**：[MATH-01｜工程数学底座｜离散逻辑、状态机与不变量：为什么程序正确性是数学归纳](./01-discrete-logic-and-invariants.md) 提供了本文依赖的布尔代数、偏序、状态机与强数学归纳底座。
- **转向连续线性空间**：[MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md) 从离散状态空间迈入连续向量空间与矩阵低秩分解。
- **AI 时代的机器验证闭环**：[MATH-20｜决策与强化学习对齐｜大模型后训练与推理搜索的数学：RLHF/PPO、DPO 闭式解、GRPO 与 Test-Time Scaling](./20-llm-post-training-rlhf-dpo-and-grpo.md) 接续本文 AlphaProof 的搜索/验证解耦思路，深入可验证奖励对齐（RLVR）。

---

## 参考文献

[1] Philip Wadler. Propositions as types (2015) [https://doi.org/10.1145/2699407](https://doi.org/10.1145/2699407)

[2] William A. Howard. The Formulae-as-Types Notion of Construction (1980) [https://www.cs.cmu.edu/~crary/819-f09/Howard80.pdf](https://www.cs.cmu.edu/~crary/819-f09/Howard80.pdf)

[3] Benjamin C. Pierce. Types and Programming Languages (2002) [https://www.cis.upenn.edu/~bcpierce/tapl/](https://www.cis.upenn.edu/~bcpierce/tapl/)

[4] Yaron Minsky. OCaml for the masses (2011) [https://doi.org/10.1145/2018396.2018413](https://doi.org/10.1145/2018396.2018413)

[5] Amir Pnueli. The temporal logic of programs (1977) [https://doi.org/10.1109/SFCS.1977.32](https://doi.org/10.1109/SFCS.1977.32)

[6] Bowen Alpern and Fred B. Schneider. Defining liveness (1985) [https://doi.org/10.1016/0020-0190%2885%2990056-0](https://doi.org/10.1016/0020-0190%2885%2990056-0)

[7] Edmund M. Clarke and E. Allen Emerson. Design and synthesis of synchronization skeletons using branching time temporal logic (1981) [https://doi.org/10.1007/BFb0025774](https://doi.org/10.1007/BFb0025774)

[8] Leslie Lamport. The temporal logic of actions (1994) [https://doi.org/10.1145/177492.177726](https://doi.org/10.1145/177492.177726)

[9] Leslie Lamport. Specifying Systems: The TLA+ Language and Tools for Hardware and Software Engineers (2002) [https://lamport.azurewebsites.net/tla/book.html](https://lamport.azurewebsites.net/tla/book.html)

[10] E. Allen Emerson and A. Prasad Sistla. Symmetry and model checking (1996) [https://doi.org/10.1007/BF00625970](https://doi.org/10.1007/BF00625970)

[11] Chris Newcombe, Tim Rath, Fan Zhang, Bogdan Munteanu, Marc Brooker, and Michael Deardeuff. How Amazon Web Services uses formal methods (2015) [https://doi.org/10.1145/2699417](https://doi.org/10.1145/2699417)

[12] Gerwin Klein, Kevin Elphinstone, Gernot Heiser, June Andronick, David Cock, Philip Derrin, Dhammika Elkaduwe, Kai Engelhardt, Rafal Kolanski, Michael Norrish, Thomas Sewell, Harvey Tuch, and Simon Winwood. seL4: Formal verification of an OS kernel (2009) [https://doi.org/10.1145/1629575.1629596](https://doi.org/10.1145/1629575.1629596)

[13] Thierry Coquand and Gérard Huet. The calculus of constructions (1988) [https://doi.org/10.1016/0890-5401%2888%2990005-3](https://doi.org/10.1016/0890-5401%2888%2990005-3)

[14] Leonardo de Moura and Sebastian Ullrich. The Lean 4 Theorem Prover and Programming Language (2021) [https://doi.org/10.1007/978-3-030-79876-5_37](https://doi.org/10.1007/978-3-030-79876-5_37)

[15] The mathlib Community. The Lean mathematical library (2020) [https://doi.org/10.1145/3372885.3373824](https://doi.org/10.1145/3372885.3373824)

[16] Google DeepMind. AI achieves silver-medal standard solving International Mathematical Olympiad problems (2024) [https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/)

---

上一篇：[MATH-01｜工程数学底座｜离散逻辑、状态机与不变量：为什么程序正确性是数学归纳](./01-discrete-logic-and-invariants.md) · [目录](./README.md) · 下一篇：[MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md)
