# MATH-04｜工程数学底座｜数值线性代数与稀疏矩阵：条件数、迭代求解与图拉普拉斯

> **一句话**：理论线性代数只问解存不存在，数值线性代数追问扰动放大多少倍、迭代多少步收敛、访存带宽卡在哪条数组；当矩阵来自图结构时，稀疏拉普拉斯的谱既给出社区切分边界，也锁定图神经网络反复传播后的过平滑极限。
>
> 🎯 **这篇解决什么问题**：
> - 为什么方程 $`\mathbf{A}\mathbf{x}=\mathbf{b}`$ 的相对残差已小到 $`10^{-6}`$，求出的解却可能偏离真解 16% 甚至 42% 以上；
> - 为什么超定最小二乘拼接正规方程 $`\mathbf{A}^\top\mathbf{A}`$ 会在双精度下奇异崩溃，而 Householder QR 却能守住精度；
> - 为什么万维以上稀疏图无法用稠密直接消元求解，而 CSR 压缩存储下的 SpMV 又总跑不满芯片峰值算力；
> - 为什么图神经网络（GCN）2 层效果出色，堆到几十层却让整张图的节点表征趋同失效。
>
> 阅读路径与实证说明：第 1 章用三个工程困惑切入；第 2 章建立范数、条件数、直接分解、CSR 存储与图拉普拉斯形式化框架；第 3 章推导扰动上界、共轭梯度加速与拉普拉斯过平滑三条核心定理；第 4 章以零依赖 Python 标准库给出四组实证；第 5–6 章结合三项公开研究、一份稀疏管线示意与直觉 Q&A 收口。所有数值均经配套验算脚本复算，公开资料核对于 2026 年 12 月。

## 导读 · 先给结论

- **结论 1（条件数主宰误差放大）**：线性系统 $`\mathbf{A}\mathbf{x}=\mathbf{b}`$ 对扰动的敏感度由条件数 $`\kappa(\mathbf{A}) = \|\mathbf{A}\|\|\mathbf{A}^{-1}\|`$ 控制，满足上界 $`\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}`$ [[1]](https://doi.org/10.1093/qjmam/1.1.287) [[4]](https://doi.org/10.1137/1.9780898719574)。
  - 对 5×5 Hilbert 矩阵（$`\kappa_2 = 476{,}607.25`$），仅 $`10^{-6}`$ 的右端相对扰动即可将解推偏 42.69%。
- **结论 2（稳定性与后向误差分工）**：算法优劣看后向稳定性而非单看残差；列主元 LU（$`\frac{2}{3}n^3`$）、Cholesky（$`\frac{1}{3}n^3`$）与 Householder QR（$`2mn^2-\frac{2}{3}n^3`$）按结构各司其职 [[2]](https://doi.org/10.1145/321075.321076) [[5]](https://doi.org/10.1137/1.9780898718027) [[6]](https://doi.org/10.56021/9781421407944)，最小二乘应避开把条件数平方的正规方程 $`\mathbf{A}^\top\mathbf{A}`$。
- **结论 3（共轭梯度与预处理加速）**：对大型对称正定系统，共轭梯度法（CG）用 $`\mathbf{A}`$-正交 Krylov 方向消除之字反弹，将收缩因子从 $`\frac{\kappa-1}{\kappa+1}`$ 降至 $`\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}`$ [[7]](https://doi.org/10.6028/jres.049.044) [[8]](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)。
  - 20 维 $`\kappa=100`$ 系统上 CG 仅需 22 步（比最速下降 421 步快约 19 倍），配 Jacobi 预处理再缩至 7 步。
- **结论 4（稀疏压缩省内存却受制于带宽）**：CSR 用 `val`、`col_idx`、`row_ptr` 三数组将 $`10{,}000\times 10{,}000`$（每行 10 非零元）矩阵从 800 MB 压至 1.24 MB（压缩 645.16 倍）[[9]](https://doi.org/10.1137/1.9780898718003) [[10]](https://doi.org/10.1137/1.9780898718881)；但 SpMV 算术强度仅 0.09–0.14 FLOP/Byte，瓶颈在访存带宽 [[11]](https://doi.org/10.1016/j.parco.2008.12.006)。
- **结论 5（图拉普拉斯统一谱聚类与过平滑）**：$`\mathbf{L}=\mathbf{D}-\mathbf{A}`$ 的二次型度量图信号平滑度，其 Fiedler 特征向量按符号切分最优社区 [[12]](https://doi.org/10.21136/CMJ.1973.101168) [[14]](https://doi.org/10.1007/s11222-007-9033-z)；GCN 邻接传播就是拉普拉斯低通平滑，堆叠过深会使非主特征模式指数衰减，引发过平滑坍缩 [[15]](https://arxiv.org/abs/1609.02907) [[16]](https://arxiv.org/abs/1801.07606)。

本篇为全书「空间与算子」维度收官章，承接 [MATH-03](./03-linear-algebra-operators-and-svd.md) 的正交投影与 SVD 几何，将理想矩阵运算推进到有限精度浮点、稀疏大图与迭代求解的真实环境；文中条件数峡谷与频谱衰减规律将在 [MATH-08](./08-convex-optimization-duality-and-curvature.md)、[MATH-09](./09-fixed-points-and-contraction-mapping.md) 与 [MATH-14](./14-floating-point-precision-and-numerical-stability.md) 中继续展开。

![按稀疏度与对称正定性选求解器，别用稠密消元硬解大图](assets/04-numerical-linear-algebra-and-sparsity/fig-01.svg)

| 章节 | 回答的核心问题 | 关键数学工具 | 工程 / AI 落点 |
|---|---|---|---|
| 第 1 章 | 精确数学公式在浮点与大图为何失效 | 病态放大、填充爆炸、低通坍缩 | 小残差大误差、OOM、深层 GCN 退化 |
| 第 2 章 | 如何刻画稳定性、稀疏性与图谱 | 诱导范数、条件数、LU/QR、CSR、$`\mathbf{L}`$ | 求解器选型、带宽墙、图频率 |
| 第 3 章 | 误差界、CG 加速与过平滑有何定理 | 扰动不等式、Chebyshev、Courant-Fischer | 误差预算、预处理、谱聚类与 GNN 深度 |
| 第 4 章 | 四组机制的精确数值边界是什么 | 分数逆、Jacobi 谱、CG/PCG、CSR 仿真 | Hilbert 放大、421 vs 22 步、645× 压缩 |
| 第 5 章 | 经典论文与生产图系统如何落地 | 多项式病态、重归一化、平滑定理 | Hilbert、GCN (ICLR 17)、Li et al. (AAAI 18) |
| 第 6 章 | 高频误区如何澄清、上线查什么 | 残差 vs 误差、显式求逆陷阱 | 5 个直觉 Q&A + 8 项自检表 |

---

## 第 1 章 · 动机与直觉：为什么理论上精确的线性代数在机器里频频翻车

教科书里的线性代数干净利落：行列式非零就可逆，对称正定就能梯度下降到谷底，图邻接关系写成矩阵就能直接乘。可一旦落到 64 位浮点与十万级节点规模的真实程序，工程师会在三个看似无关的场景里反复碰壁。

### 1.1 动机算例一：残差小到百万分之一，解却偏离四成以上

考察对称严格正定的 5×5 Hilbert 矩阵 $`\mathbf{H}_5`$（$`H_{ij} = \frac{1}{i+j-1}`$），设真解 $`\mathbf{x}^* = [1, 1, 1, 1, 1]^\top`$、右端项 $`\mathbf{b} = \mathbf{H}_5\mathbf{x}^*`$。若仅对最后一个分量 $`b_5`$ 施加相对幅值 $`10^{-6}`$ 的微小测量噪声，用双精度列主元高斯消元求解后，回代检验的相对残差精确等于 $`1.000 \times 10^{-6}`$。

但对照真解，算出的向量却是 $`\hat{\mathbf{x}} \approx [1.00198,\; 0.96046,\; 1.17794,\; 0.72320,\; 1.13840]^\top`$，第四分量偏离近 28%，整体解的相对误差高达 16.06%；若这百万分之一的扰动恰好指向最小特征向量方向，解的相对误差更直接攀升到 42.69%（放大 426,858 倍）。算法没有写错、矩阵严格可逆、残差只有百万分之一，解却面目全非——罪魁祸首是该矩阵接近五十万的条件数。

### 1.2 动机算例二：万维稀疏图的稠密求逆打爆内存，SpMV 又跑不满算力

再看一张包含 10,000 个节点、每行平均 10 个非零元的稀疏图矩阵（非零密度 0.10%）。存成二维 float64 稠密数组需要 800 MB，百万节点时更会膨胀到 8 TB；即便强行在万维稠密阵上跑 LU 分解，消元过程产生的填充（Fill-in）也会把原本为零的位置大片填满，彻底摧毁稀疏性 [[10]](https://doi.org/10.1137/1.9780898718881)。换用压缩行存储（CSR）后内存立刻降至 1.24 MB（压缩 645 倍），但在多核 CPU 或 GPU 上跑稀疏矩阵向量乘（SpMV）时，实测算力往往只有硬件标称峰值的几个百分点——因为每个非零元读入 12–20 字节只做 2 次浮点运算，计算单元绝大部分时间在空等内存总线。

### 1.3 动机算例三：深层图神经网络为何让所有节点表征趋同

在图像网络里，残差架构可以轻松堆叠数十上百层；但在图卷积网络（GCN [[15]](https://arxiv.org/abs/1609.02907)）中，2 层模型在 Cora 引文网络上即可达到 81.5% 的准确率，继续把相同卷积层堆到十几或三十层，测试性能反而持续下滑，最终不同类别节点的特征向量彼此撞脸。正如 Li 等人（2018）指出的 [[16]](https://arxiv.org/abs/1801.07606)，每层邻接聚合都在做拉普拉斯低通平滑，连乘几十次后除了连通分量常数模式外，所有区分社区与个体的中高频信息都会指数归零。

这三个工程困惑由同一根骨架串起：范数与条件数决定误差杠杆，稀疏布局与 Krylov 迭代决定大规模求解效率，图拉普拉斯的特征谱则掌管着社区切分与图信号扩散极限。

---

## 第 2 章 · 形式化定义与矩阵/频谱视角：范数、条件数、稀疏布局与图拉普拉斯

### 2.1 向量范数、诱导矩阵范数与条件数

对向量 $`\mathbf{x} \in \mathbb{R}^n`$，最常用的三类 $`\ell_p`$ 范数为 $`\|\mathbf{x}\|_1 = \sum_i |x_i|`$、$`\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}`$ 与 $`\|\mathbf{x}\|_\infty = \max_i |x_i|`$。给定向量范数，矩阵 $`\mathbf{A} \in \mathbb{R}^{m\times n}`$ 的诱导算子范数定义为它将单位球向量拉长的最大倍数 [[4]](https://doi.org/10.1137/1.9780898719574)：

$$
\|\mathbf{A}\| = \sup_{\mathbf{x} \neq \mathbf{0}} \frac{\|\mathbf{A}\mathbf{x}\|}{\|\mathbf{x}\|}
$$

诱导范数自动满足相容性 $`\|\mathbf{A}\mathbf{x}\| \le \|\mathbf{A}\|\|\mathbf{x}\|`$ 与次可乘性 $`\|\mathbf{A}\mathbf{B}\| \le \|\mathbf{A}\|\|\mathbf{B}\|`$。三种常用诱导范数分别是最大列绝对和 $`\|\mathbf{A}\|_1 = \max_j \sum_i |a_{ij}|`$、最大行绝对和 $`\|\mathbf{A}\|_\infty = \max_i \sum_j |a_{ij}|`$，以及谱范数 $`\|\mathbf{A}\|_2 = \sigma_{\max}(\mathbf{A})`$。

此外 Frobenius 范数 $`\|\mathbf{A}\|_F = \sqrt{\sum_{i,j} a_{ij}^2}`$ 具备正交不变性，常用于后向误差推导 [[6]](https://doi.org/10.56021/9781421407944)。

1948 年，Alan Turing 在分析消元舍入误差时正式定义了方阵的条件数 [[1]](https://doi.org/10.1093/qjmam/1.1.287)：

$$
\kappa(\mathbf{A}) = \|\mathbf{A}\| \cdot \|\mathbf{A}^{-1}\| \ge 1, \qquad \kappa_2(\mathbf{A}) = \frac{\sigma_{\max}(\mathbf{A})}{\sigma_{\min}(\mathbf{A})}
$$

在欧氏 2-范数下，矩阵 $`\mathbf{A}`$ 把单位球面映射成半轴长为 $`\sigma_1 \ge \dots \ge \sigma_n > 0`$ 的超椭球，$`\kappa_2(\mathbf{A})`$ 正是超椭球最长轴与最短轴之比（对称正定时即为 $`\lambda_{\max}/\lambda_{\min}`$）。

正交矩阵保持长度不变，$`\kappa_2(\mathbf{Q})=1`$；若 $`\sigma_{\min} \ll \sigma_{\max}`$，超椭球被压成细针，逆算子 $`\mathbf{A}^{-1}`$ 就会把沿短轴的微小噪声剧烈拉长。由 Eckart-Young 定理，$`1/\kappa_2(\mathbf{A})`$ 恰好等于 $`\mathbf{A}`$ 到最近奇异矩阵的相对 2-范数距离 [[4]](https://doi.org/10.1137/1.9780898719574)。

需警惕常见误区：行列式 $`|\det(\mathbf{A})|`$ 无法衡量病态程度（$`10^{-3}\mathbf{I}_{100}`$ 行列式为 $`10^{-300}`$ 而条件数为 1）。在双精度 IEEE 754（$`\epsilon_{\mathrm{mach}} \approx 2.22\times 10^{-16}`$，约 16 位有效数字）下，条件数 $`\kappa(\mathbf{A}) \approx 10^k`$ 意味着即便采用后向稳定算法，解仍可能损失约 $`k`$ 位十进制精度 [[4]](https://doi.org/10.1137/1.9780898719574) [[5]](https://doi.org/10.1137/1.9780898718027)。

### 2.2 后向稳定性与三大直接分解：LU、Cholesky 与 Householder QR

必须严格区分两个概念：**病态（Ill-conditioning）是问题本身的属性，不稳定（Instability）是算法的属性**。1961 年 James Wilkinson 提出后向误差分析 [[2]](https://doi.org/10.1145/321075.321076)：若算法算出的解 $`\hat{\mathbf{x}}`$ 恰好是轻微扰动问题 $`(\mathbf{A}+\Delta\mathbf{A})\hat{\mathbf{x}}=\mathbf{b}`$（$`\|\Delta\mathbf{A}\|/\|\mathbf{A}\| = O(\epsilon_{\mathrm{mach}})`$）的精确解，则称算法后向稳定 [[5]](https://doi.org/10.1137/1.9780898718027)。前向误差由此分解为清晰乘积：

$$
\text{前向相对误差} \;\lesssim\; \kappa(\mathbf{A}) \cdot \text{后向相对误差}
$$

稠密系统的三大直接分解按稳定性与计算量各司其职（横向对照见 fig-05）：

1. **列主元 LU（$`\mathbf{P}\mathbf{A}=\mathbf{L}\mathbf{U}`$）**：计算量 $`\frac{2}{3}n^3`$，通用非对称方阵主力 [[6]](https://doi.org/10.56021/9781421407944)。不选主元遇到小对角元会令大乘子吞噬低位精度；每列选取最大绝对值元素交换作主元保证 $`|l_{ij}|\le 1`$，实际元素增长因子极小，呈实践后向稳定 [[2]](https://doi.org/10.1145/321075.321076)。
2. **Cholesky（$`\mathbf{A}=\mathbf{L}\mathbf{L}^\top`$）**：用于对称正定（SPD）方阵，按 $`l_{jj}=\sqrt{a_{jj}-\sum_{k<j}l_{jk}^2}`$ 递推，计算量仅 $`\frac{1}{3}n^3`$、内存减半 [[6]](https://doi.org/10.56021/9781421407944)；因 $`|l_{ij}|\le\sqrt{a_{ii}}`$ 无条件后向稳定 [[5]](https://doi.org/10.1137/1.9780898718027)，开方遇非正可当场证伪正定性。
3. **Householder QR（$`\mathbf{A}=\mathbf{Q}\mathbf{R}`$）**：用正交镜像反射 $`\mathbf{H}_k=\mathbf{I}-2\frac{\mathbf{v}_k\mathbf{v}_k^\top}{\mathbf{v}_k^\top\mathbf{v}_k}`$ 化为上三角，运算量 $`2mn^2-\frac{2}{3}n^3`$ [[4]](https://doi.org/10.1137/1.9780898719574)；正交变换条件数为 1，无条件后向稳定。

求解超定最小二乘 $`\min_{\mathbf{x}}\|\mathbf{A}\mathbf{x}-\mathbf{b}\|_2`$ 时，切忌偷懒拼接正规方程 $`\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}`$，因为它会把条件数平方：

$$
\kappa_2(\mathbf{A}^\top\mathbf{A}) = \bigl[\kappa_2(\mathbf{A})\bigr]^2
$$

一旦 $`\kappa_2(\mathbf{A})\ge 10^8`$，正规方程在 float64 下就会冲破 $`10^{16}`$ 直接丢秩；Householder QR 把原问题无损等价转为 $`\mathbf{R}\mathbf{x}=\mathbf{Q}_1^\top\mathbf{b}`$，条件数保持 $`\kappa_2(\mathbf{A})`$，整整守住一倍有效数字。

![分解按稳定性分工、稀疏按访存分工，不存在万能默认格式](assets/04-numerical-linear-algebra-and-sparsity/fig-05.svg)

### 2.3 稀疏矩阵存储（COO / CSR / CSC）与 SpMV 访存带宽墙

当矩阵维度达 $`10^4\text{–}10^8`$、非零元 $`\mathrm{nnz}=O(N)`$ 时，稀疏计算的核心原则是绝不存零、避免消元填充，一切围绕黑盒矩阵向量乘（SpMV：$`\mathbf{y}=\mathbf{A}\mathbf{x}`$）展开 [[9]](https://doi.org/10.1137/1.9780898718003) [[10]](https://doi.org/10.1137/1.9780898718881)。三种主流无损格式按阶段分工：

- **COO（坐标三元组）**：维护等长 `row[]`、`col[]`、`val[]`，64 位浮点加 32 位索引共占 $`16\,\mathrm{nnz}`$ 字节。适合动态构图、边表追加与重复条目归并，但不适合直接高速 SpMV。
- **CSR（压缩稀疏行）**：按行存 `val`（长 $`\mathrm{nnz}`$）、`col_idx`（长 $`\mathrm{nnz}`$）与行偏移 `row_ptr`（长 $`m+1`$，末尾哨兵 `nnz`），总计 $`12\,\mathrm{nnz}+4(m+1)`$ 字节 [[9]](https://doi.org/10.1137/1.9780898718003)。第 $`i`$ 行非零元连续落于 `[row_ptr[i], row_ptr[i+1])`，多线程按行并行写 `y[i]` 零锁冲突。
- **CSC（压缩稀疏列）**：CSR 转置对偶，适合按列消元的稀疏直接法（SuiteSparse / SuperLU [[10]](https://doi.org/10.1137/1.9780898718881)）及转置乘 $`\mathbf{A}^\top\mathbf{x}`$。

![行压缩格式仅用三条数组存非零元，消除矩阵九成九冗余零](assets/04-numerical-linear-algebra-and-sparsity/fig-04.svg)

图 fig-04 展示了 4×4 矩阵（8 非零元）的 CSR 纸带布局：求 $`y_3`$ 只需取 `row_ptr[3..4] = [5, 8)` 切片，顺序累加 `val[5..7]` 与 `x[col_idx[5..7]]` 即得 36.0。

但压缩空间之后，Williams 等人（2009）揭示了 SpMV 的硬瓶颈——低算术强度（Arithmetic Intensity）[[11]](https://doi.org/10.1016/j.parco.2008.12.006)。双精度 CSR 每非零元只做 2 次浮点运算，却必须搬运 8 字节 `val`、4 字节 `col_idx` 及间接寻址的 `x[col_idx[p]]`：

$$
\mathrm{AI}_{\mathrm{SpMV}} = \frac{2\,\mathrm{nnz}}{\text{总访存字节数}} \;\in\; \left[\frac{2\,\mathrm{nnz}}{20\,\mathrm{nnz} + 12N},\; \frac{2\,\mathrm{nnz}}{12\,\mathrm{nnz} + 20N}\right] \approx 0.09\text{–}0.17\;\mathrm{FLOP/Byte}
$$

相比分块复用的稠密 GEMM，SpMV 矩阵元素复用率为 1，远低于现代芯片 10–200 FLOP/Byte 的 Roofline 拐点，永远受限于内存带宽。优化重点在于缩窄索引位宽、通过节点重排（如 RCM）提升 $`\mathbf{x}`$ 缓存局部性、批处理成多列 SpMM，以及靠预处理器压低迭代次数。

### 2.4 图拉普拉斯矩阵与频谱直觉

对无向非负权图 $`G=(V,E)`$（对称邻接阵 $`\mathbf{A}`$、度阵 $`\mathbf{D}=\mathrm{diag}(d_i)`$），谱图理论定义三类拉普拉斯矩阵 [[13]](https://doi.org/10.1090/cbms/092) [[14]](https://doi.org/10.1007/s11222-007-9033-z)：

$$
\mathbf{L} = \mathbf{D} - \mathbf{A}, \qquad \mathbf{L}_{\mathrm{sym}} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}, \qquad \mathbf{L}_{\mathrm{rw}} = \mathbf{I} - \mathbf{D}^{-1}\mathbf{A}
$$

将向量 $`\mathbf{x}\in\mathbb{R}^n`$ 视为节点信号，$`(\mathbf{L}\mathbf{x})_i = \sum_{j\in\mathcal{N}(i)} A_{ij}(x_i - x_j)`$ 恰是连续负二阶导数 $`-\Delta`$ 的图离散版本，度量节点值偏离邻域平均的剧烈程度。在正交谱分解 $`\mathbf{L}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top`$ 下，小特征值对应沿边缓变的「低频」社区模式，大特征值对应相邻剧烈正负震荡的「高频」局部噪声。

![双社区图拉普拉斯呈块对角结构，第二特征向量按符号切分](assets/04-numerical-linear-algebra-and-sparsity/fig-06.svg)

如图 fig-06 所示，6 节点双社区杠铃图的 $`\mathbf{L}`$ 呈两个 3×3 块对角结构，仅在桥边 $`(v_2,v_3)`$ 存在红色跨块项 -1。这种结构直接映照到谱里：$`\lambda_1=0`$ 对应常向量，第二小特征值 $`\lambda_2=0.4384`$ 贴近零，其 Fiedler 向量 $`\mathbf{v}_2`$ 在社区内同号、仅跨桥变号。

---

## 第 3 章 · 核心定理推导：扰动上界、共轭梯度加速与图谱平滑

### 3.1 定理 1：条件数扰动上界与残差夹逼

**定理 1（线性系统扰动界定理 [[1]](https://doi.org/10.1093/qjmam/1.1.287) [[4]](https://doi.org/10.1137/1.9780898719574) [[5]](https://doi.org/10.1137/1.9780898718027)）**

设 $`\mathbf{A} \in \mathbb{R}^{n\times n}`$ 非奇异，$`\mathbf{b} \neq \mathbf{0}`$，$`\mathbf{A}\mathbf{x} = \mathbf{b}`$。
1. 若右端受扰动 $`\delta\mathbf{b}`$ 满足 $`\mathbf{A}(\mathbf{x}+\delta\mathbf{x}) = \mathbf{b}+\delta\mathbf{b}`$，则对任意诱导范数有：
   $$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A}) \frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$$
   且在 2-范数下存在非零 $`\mathbf{b},\delta\mathbf{b}`$ 使等号严格成立。
2. 若矩阵也受扰动 $`\delta\mathbf{A}`$ 且 $`\kappa(\mathbf{A})\frac{\|\delta\mathbf{A}\|}{\|\mathbf{A}\|} < 1`$，使得 $`(\mathbf{A}+\delta\mathbf{A})(\mathbf{x}+\delta\mathbf{x})=\mathbf{b}+\delta\mathbf{b}`$，则：
   $$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \frac{\kappa(\mathbf{A})}{1 - \kappa(\mathbf{A})\frac{\|\delta\mathbf{A}\|}{\|\mathbf{A}\|}} \left(\frac{\|\delta\mathbf{A}\|}{\|\mathbf{A}\|} + \frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}\right)$$

**证明**

第一部分：两式相减得 $`\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}`$，由范数相容性有 $`\|\delta\mathbf{x}\|\le\|\mathbf{A}^{-1}\|\|\delta\mathbf{b}\|`$ 与 $`\|\mathbf{b}\|\le\|\mathbf{A}\|\|\mathbf{x}\|`$；同向相乘再除以 $`\|\mathbf{x}\|\|\mathbf{b}\| > 0`$ 即得上界。在 2-范数下取 $`\mathbf{x}`$ 沿最大右奇异向量 $`\mathbf{v}_1`$、$`\delta\mathbf{b}`$ 沿最小左奇异向量 $`\mathbf{u}_n`$，等号严格达到。

第二部分：因 $`\|\mathbf{A}^{-1}\delta\mathbf{A}\| \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{A}\|}{\|\mathbf{A}\|} < 1`$，Neumann 级数保证 $`\mathbf{A}+\delta\mathbf{A}`$ 非奇异。

展开扰动方程并消去 $`\mathbf{A}\mathbf{x}=\mathbf{b}`$ 得 $`\delta\mathbf{x} = \mathbf{A}^{-1}\bigl[\delta\mathbf{b} - \delta\mathbf{A}(\mathbf{x}+\delta\mathbf{x})\bigr]`$。取范数并套用次可乘性与 $`\|\mathbf{b}\|^{-1} \ge (\|\mathbf{A}\|\|\mathbf{x}\|)^{-1}`$：

$$
\|\delta\mathbf{x}\| \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{A}\|}{\|\mathbf{A}\|}(\|\mathbf{x}\| + \|\delta\mathbf{x}\|) + \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}\|\mathbf{x}\|
$$

将含 $`\|\delta\mathbf{x}\|`$ 项移至左侧并同除以正因子 $`\bigl(1 - \kappa(\mathbf{A})\frac{\|\delta\mathbf{A}\|}{\|\mathbf{A}\|}\bigr)\|\mathbf{x}\|`$ 即证毕。

令 $`\mathbf{r}=\mathbf{b}-\mathbf{A}\hat{\mathbf{x}}`$ 为任意近似解的残差，双向套用第一部分即得误差-残差夹逼式：

$$
\frac{1}{\kappa(\mathbf{A})}\frac{\|\mathbf{r}\|}{\|\mathbf{b}\|} \;\le\; \frac{\|\hat{\mathbf{x}} - \mathbf{x}\|}{\|\mathbf{x}\|} \;\le\; \kappa(\mathbf{A})\frac{\|\mathbf{r}\|}{\|\mathbf{b}\|}
$$

这定量解释了残差为何会制造假安全感：当 $`\kappa(\mathbf{A})\approx 5\times 10^5`$ 时，相对残差 $`10^{-6}`$ 只保证前向误差不超过 50%。

### 3.2 定理 2：共轭梯度法（CG）的 A-正交性与 √κ 加速

对大型稀疏对称正定系统 $`\mathbf{A}\mathbf{x}=\mathbf{b}`$，求解等价于最小化严格凸二次目标 $`\phi(\mathbf{x})=\frac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}-\mathbf{b}^\top\mathbf{x}`$。

其负梯度正是残差 $`\mathbf{r}(\mathbf{x})=\mathbf{b}-\mathbf{A}\mathbf{x}`$，且能量范数误差 $`\|\mathbf{e}_k\|_{\mathbf{A}} = \sqrt{(\mathbf{x}^*-\mathbf{x}_k)^\top\mathbf{A}(\mathbf{x}^*-\mathbf{x}_k)}`$ 与 $`\phi(\mathbf{x}_k)`$ 仅差常数 [[7]](https://doi.org/10.6028/jres.049.044) [[8]](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)。

精确线搜索最速下降（SD）取步长 $`\alpha_k = \frac{\mathbf{r}_k^\top\mathbf{r}_k}{\mathbf{r}_k^\top\mathbf{A}\mathbf{r}_k}`$，导致相邻残差严格垂直（$`\mathbf{r}_{k+1}^\top\mathbf{r}_k=0`$）。在狭长椭圆峡谷里每走一步都在破坏前一步的成果，单步最坏收缩率被锁在 $`\frac{\kappa-1}{\kappa+1}`$（$`\kappa=100`$ 时高达 0.9802）[[8]](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)。

![共轭方向消除正交之字反弹，二维狭长峡谷两步直达极小](assets/04-numerical-linear-algebra-and-sparsity/fig-03.svg)

Hestenes 与 Stiefel（1952）改为构造关于 $`\mathbf{A}`$ 共轭（$`\mathbf{A}`$-正交）的搜索方向 $`\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j=0`$（$`i\neq j`$）[[7]](https://doi.org/10.6028/jres.049.044)。在把椭圆拉圆的新坐标 $`\tilde{\mathbf{x}}=\mathbf{A}^{1/2}\mathbf{x}`$ 中，$`\mathbf{A}`$-正交就是直角正交，每个维度一次性清零且互不干扰（见 fig-03 二维 2 步直达原点）。得益于 $`\mathbf{A}`$ 的对称性，CG 仅需三项短递推（内存 4 条向量、每步 1 次 SpMV）即可自动保持与全部历史方向 $`\mathbf{A}`$-正交：

$$
\alpha_k = \frac{\mathbf{r}_k^\top\mathbf{r}_k}{\mathbf{p}_k^\top\mathbf{A}\mathbf{p}_k}, \quad \mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k\mathbf{p}_k, \quad \mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k\mathbf{A}\mathbf{p}_k, \quad \beta_k = \frac{\mathbf{r}_{k+1}^\top\mathbf{r}_{k+1}}{\mathbf{r}_k^\top\mathbf{r}_k}, \quad \mathbf{p}_{k+1} = \mathbf{r}_{k+1} + \beta_k\mathbf{p}_k
$$

非对称矩阵丧失了这种对称正交消去特性，因此需改用保留历史基的 GMRES 或双正交 BiCGSTAB [[9]](https://doi.org/10.1137/1.9780898718003)。

**定理 2（CG 的 Krylov 最优性与 $`\sqrt{\kappa}`$ 收缩定理 [[4]](https://doi.org/10.1137/1.9780898719574) [[8]](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf) [[9]](https://doi.org/10.1137/1.9780898718003)）**

设 $`\mathbf{A}`$ 对称正定，谱条件数为 $`\kappa = \lambda_n/\lambda_1`$。精确算术下，CG 第 $`k`$ 步迭代点 $`\mathbf{x}_k`$ 在仿射 Krylov 子空间 $`\mathbf{x}_0 + \mathcal{K}_k(\mathbf{A},\mathbf{r}_0)`$ 中唯一最小化能量误差 $`\|\mathbf{e}_k\|_{\mathbf{A}}`$（至多 $`n`$ 步终止），且满足：

$$
\|\mathbf{e}_k\|_{\mathbf{A}} \le 2\left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^k \|\mathbf{e}_0\|_{\mathbf{A}}
$$

**证明**

归纳可知 $`\mathbf{r}_i^\top\mathbf{r}_j=0`$、$`\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j=0`$，且 $`\mathbf{e}_k^\top\mathbf{A}\mathbf{p}_i = \mathbf{r}_k^\top\mathbf{p}_i = 0`$（$`i<k`$），故 $`\mathbf{x}_k`$ 在 $`\mathbf{x}_0+\mathcal{K}_k(\mathbf{A},\mathbf{r}_0)`$ 上最小化能量误差。

将 $`\mathbf{e}_k = P_k(\mathbf{A})\mathbf{e}_0`$ 写成满足 $`P_k(0)=1`$、次数 $`\le k`$ 的多项式（记作 $`\Pi_k^0`$），在 $`\mathbf{A}`$ 的特征基 $`\{\mathbf{q}_i\}`$ 下展开 $`\mathbf{e}_0 = \sum_i \xi_i \mathbf{q}_i`$：

$$
\|\mathbf{e}_k\|_{\mathbf{A}}^2 = \min_{P \in \Pi_k^0} \sum_{i=1}^n \lambda_i \xi_i^2 [P(\lambda_i)]^2 \le \left(\min_{P \in \Pi_k^0} \max_{\lambda \in [\lambda_1, \lambda_n]} |P(\lambda)|\right)^2 \|\mathbf{e}_0\|_{\mathbf{A}}^2
$$

取第一类 Chebyshev 多项式 $`T_k(z)=\cos(k\arccos z)`$，构造归一化候选多项式 $`P_k^*(\lambda) = T_k\bigl(\frac{\lambda_n+\lambda_1-2\lambda}{\lambda_n-\lambda_1}\bigr) / T_k(z_0)`$，其中 $`z_0 = \frac{\kappa+1}{\kappa-1}`$。

分子在 $`[\lambda_1,\lambda_n]`$ 上绝对值 $`\le 1`$；对分母利用 $`z_0 + \sqrt{z_0^2-1} = \frac{\kappa+1+2\sqrt{\kappa}}{\kappa-1} = \frac{\sqrt{\kappa}+1}{\sqrt{\kappa}-1}`$，由 $`T_k(z_0) = \frac{1}{2}\bigl[(z_0+\sqrt{z_0^2-1})^k + (z_0-\sqrt{z_0^2-1})^k\bigr] > \frac{1}{2}\bigl(\frac{\sqrt{\kappa}+1}{\sqrt{\kappa}-1}\bigr)^k`$ 取倒数代回即证毕。

当 $`\kappa`$ 依然极大时，构造易求逆的对称正定预处理器 $`\mathbf{M}\approx\mathbf{A}`$（如 Jacobi 对角阵、不完全 Cholesky 或代数多重网格），隐式求解对称等价系统 $`(\mathbf{M}^{-1/2}\mathbf{A}\mathbf{M}^{-1/2})(\mathbf{M}^{1/2}\mathbf{x}) = \mathbf{M}^{-1/2}\mathbf{b}`$（PCG 每步仅多解一次 $`\mathbf{M}\mathbf{z}_k=\mathbf{r}_k`$），把收敛因子改写为 $`\kappa(\mathbf{M}^{-1}\mathbf{A})`$ 并促使特征值聚簇 [[8]](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf) [[9]](https://doi.org/10.1137/1.9780898718003)。

![条件数为百时共轭梯度二十二步达标，比最速下降快十九倍](assets/04-numerical-linear-algebra-and-sparsity/fig-02.svg)

图 fig-02 实测显示，20 维 $`\kappa=100`$ 系统上 SD 需 421 步，CG 仅 22 步即达 $`10^{-6}`$，而对角缩放系统配 Jacobi 预处理后 PCG 仅用 7 步收敛。

### 3.3 定理 3：图拉普拉斯二次型、Fiedler 切分与过平滑极限

**定理 3（拉普拉斯平滑度、代数连通度与低通坍缩定理 [[12]](https://doi.org/10.21136/CMJ.1973.101168) [[14]](https://doi.org/10.1007/s11222-007-9033-z) [[16]](https://arxiv.org/abs/1801.07606)）**

设无向非负权图 $`G=(V,E)`$ 的拉普拉斯为 $`\mathbf{L}=\mathbf{D}-\mathbf{A}`$。
1. **二次型平滑度（Dirichlet 能量）**：对任意 $`\mathbf{x}\in\mathbb{R}^n`$，
   $$\mathbf{x}^\top\mathbf{L}\mathbf{x} = \frac{1}{2}\sum_{i,j} A_{ij}(x_i - x_j)^2 = \sum_{(i,j)\in E} A_{ij}(x_i - x_j)^2 \ge 0$$
2. **连通度与 Fiedler 变分**：$`\mathbf{L}`$ 对称半正定，零特征值重数等于图连通分量数；图连通当且仅当第二小特征值 $`\lambda_2 > 0`$，且 $`\lambda_2 = \min_{\mathbf{x}\perp\mathbf{1},\mathbf{x}\neq\mathbf{0}} \frac{\mathbf{x}^\top\mathbf{L}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}}`$。
3. **反复平滑的过平滑极限**：对加自环连通图 $`\tilde{\mathbf{A}}=\mathbf{A}+\mathbf{I}`$，记 $`\mathbf{P}_{\mathrm{rw}}=\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}`$、$`\hat{\mathbf{A}}=\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}`$，二者共享特征值 $`-1 < \mu_n \le \dots \le \mu_2 < \mu_1 = 1`$。当 $`k\to\infty`$ 时对任意初值 $`\mathbf{x}^{(0)}`$ 均有：
   $$\lim_{k\to\infty} \mathbf{P}_{\mathrm{rw}}^k \mathbf{x}^{(0)} = c_1\mathbf{1}, \qquad \lim_{k\to\infty} \hat{\mathbf{A}}^k \mathbf{x}^{(0)} = c_2\tilde{\mathbf{d}}^{1/2}$$

**证明**

第一部分：展开 $`\sum_i d_i x_i^2 - \sum_{i,j} A_{ij}x_i x_j`$ 并利用 $`A_{ij}=A_{ji}`$ 拆成对称平方和即得 $`\frac{1}{2}\sum_{i,j} A_{ij}(x_i-x_j)^2 \ge 0`$，立证半正定。

第二部分：$`\mathbf{L}\mathbf{x}=\mathbf{0} \iff \mathbf{x}^\top\mathbf{L}\mathbf{x}=0 \iff`$ 每条边两端 $`x_i=x_j`$，故 $`\ker(\mathbf{L})`$ 恰好由各连通分量的指示向量张成，维数等于连通分量数；图连通即 $`\lambda_2>0`$（Fiedler 1973 [[12]](https://doi.org/10.21136/CMJ.1973.101168)）。

在 $`\mathbf{1}^\perp`$ 上套用 Rayleigh 商最小化即得变分式——将图二划分的平衡割目标 $`\mathrm{RatioCut}(S,\bar{S}) = \mathrm{cut}(S,\bar{S})(|S|^{-1}+|\bar{S}|^{-1})`$ 的离散指示向量松弛为连续实向量，极小化问题直接归约成求 Fiedler 向量 $`\mathbf{v}_2`$ 并按符号切分（以度体积加权的 NCut 则对应归一化拉普拉斯 $`\mathbf{L}_{\mathrm{sym}}`$ [[13]](https://doi.org/10.1090/cbms/092) [[14]](https://doi.org/10.1007/s11222-007-9033-z)）。

第三部分：$`\mathbf{P}_{\mathrm{rw}} = \tilde{\mathbf{D}}^{-1/2}\hat{\mathbf{A}}\tilde{\mathbf{D}}^{1/2}`$ 与 $`\hat{\mathbf{A}}`$ 相似同谱。因 $`\mathbf{I}-\hat{\mathbf{A}}`$ 半正定且 $`\hat{\mathbf{A}}\tilde{\mathbf{d}}^{1/2}=\tilde{\mathbf{d}}^{1/2}`$，主特征值 $`\mu_1=1`$ 唯一。

对任意非零 $`\mathbf{y}`$ 令 $`\mathbf{z}=\tilde{\mathbf{D}}^{-1/2}\mathbf{y}`$，有 $`\mathbf{y}^\top(\mathbf{I}+\hat{\mathbf{A}})\mathbf{y} = 2\sum_i z_i^2 + \sum_{(i,j)\in E}A_{ij}(z_i+z_j)^2 > 0`$，自环项严格杜绝了特征值 $`-1`$，故其余全部特征值满足 $`|\mu_i|<1`$。在 $`\hat{\mathbf{A}}`$ 的正交特征基下展开：

$$
\hat{\mathbf{A}}^k \mathbf{x}^{(0)} = (\mathbf{u}_1^\top\mathbf{x}^{(0)})\mathbf{u}_1 + \sum_{i=2}^n \mu_i^k (\mathbf{u}_i^\top\mathbf{x}^{(0)})\mathbf{u}_i
$$

当 $`k\to\infty`$ 时第二项按 $`|\mu_i|^k\to 0`$ 指数消亡，特征坍缩至一维 $`\mathrm{span}(\tilde{\mathbf{d}}^{1/2})`$；左乘 $`\tilde{\mathbf{D}}^{-1/2}`$ 得 $`\mathbf{P}_{\mathrm{rw}}^k\mathbf{x}^{(0)} \to c_1\mathbf{1}`$。证毕。

这解释了 GNN 层数增加时的两面效应：前 1–2 层迅速抹平社区内高频噪声（小 $`|\mu_i|`$ 归零），而堆到几十层连代表社区区分的 $`\mu_2^k`$ 也被吞噬。

---

## 第 4 章 · Python 数值实证与边界条件拆解

配套验算脚本仅用 Python 标准库（`math`、`fractions`）实现列主元/无主元 LU、Householder QR、Jacobi 对称特征值求解、CG/PCG 与 CSR SpMV，以下全部数字直接取自脚本输出。

### 4.1 实证一：5×5 Hilbert 病态放大、无主元 LU 与正规方程丢秩

对 5×5 Hilbert 矩阵 $`\mathbf{H}_5`$，`Fraction` 精确求逆给出全整数逆矩阵（最大绝对元素达 179,200），精确行和条件数 $`\kappa_\infty(\mathbf{H}_5)=943{,}656`$；Jacobi 谱分解得最小特征值 $`3.287929\times 10^{-6}`$、最大特征值 $`1.567051`$，谱条件数 $`\kappa_2(\mathbf{H}_5) = 476{,}607.25`$。

设真解全 1，施加以 $`10^{-6}`$ 为相对幅值的两种右端扰动，并对照 Wilkinson 2×2 矩阵 $`\begin{bmatrix}10^{-12} & 1 \\ 1 & 1\end{bmatrix}`$ 与 Läuchli 矩阵 $`\begin{bmatrix}1 & 1 \\ 10^{-8} & 0 \\ 0 & 10^{-8}\end{bmatrix}`$：

| 实验场景 | 算法 / 扰动 | 相对残差 / 条件数 | 解相对误差 | 放大倍率 / 结论 |
|---|---|---|---|---|
| 5×5 Hilbert（无扰动） | 列主元 LU（float64） | $`\kappa_2 = 476{,}607.25`$ | $`3.493 \times 10^{-13}`$ | 损约 4 位精度，仍后向稳定 |
| 5×5 Hilbert（$`10^{-6}`$） | 沿最小特征向量 $`\mathbf{v}_{\min}`$ | $`\lVert\delta\mathbf{b}\rVert_2/\lVert\mathbf{b}\rVert_2 = 10^{-6}`$ | 0.426859（42.69%） | 放大 426,858.85 倍（贴近 $`\kappa_2`$） |
| 5×5 Hilbert（$`10^{-6}`$） | 仅扰动第 5 分量 $`b_5`$ | 相对残差 = $`1.000 \times 10^{-6}`$ | 0.160624（16.06%） | 放大 160,624.13 倍，残差极小却大错 |
| Wilkinson 2×2（$`10^{-12}`$） | 无主元 LU vs 列主元 LU | 良态（$`\kappa_2 \approx 2.62`$） | $`1.564\times 10^{-5}`$ vs 0.000 | 不稳定算法把良态题算丢 11 位 |
| Läuchli 3×2（$`10^{-8}`$） | 正规方程 vs Householder QR | $`\kappa(\mathbf{A})\approx 1.4\times 10^8`$ | 奇异崩溃 vs 0.000 | $`1+10^{-16}`$ 舍入为 1 致 $`\mathbf{A}^\top\mathbf{A}`$ 丢秩 |

### 4.2 实证二：κ = 100 系统上的最速下降、CG 与 Jacobi 预处理

零依赖 CG 实现不到二十行，单步仅做一次矩阵向量乘：

```python
def conjugate_gradient_spd(A, b, x0, tol=1e-6, max_iter=100):
    x, r = x0[:], vec_add(b, matvec(A, x0), -1.0)
    p = r[:]
    rs_old = dot(r, r)
    r0_norm = math.sqrt(rs_old)
    for step in range(1, max_iter + 1):
        Ap = matvec(A, p)
        alpha = rs_old / dot(p, Ap)
        x, r = vec_add(x, p, alpha), vec_add(r, Ap, -alpha)
        rs_new = dot(r, r)
        if math.sqrt(rs_new) / r0_norm < tol:
            return x, step
        p, rs_old = vec_add(r, p, rs_new / rs_old), rs_new
    return x, max_iter
```

三组对照实验（容差 $`\|\mathbf{r}_k\|_2/\|\mathbf{r}_0\|_2 < 10^{-6}`$）结果清晰印证定理 2：
1. **2D 狭长二次碗（$`\kappa=25`$，起点 (-3.6, 0.8)）**：SD 沿椭圆壁正交反弹 29 步达标；CG 第 1 步同落 (-3.4515, -0.0249)，第 2 步直达原点 (0.0, 0.0)（fig-03）。
2. **20D 稠密旋转 SPD（$`\kappa=100`$）**：SD 理论收缩因子 0.9802，实测 421 步；CG 理论因子 0.8182，实测 22 步收敛（快约 19.1 倍，fig-02）。
   - CG 在第 20 步残差短暂由 $`2.89\times 10^{-5}`$ 回弹至 $`8.58\times 10^{-5}`$，第 22 步跌至 $`4.29\times 10^{-7}`$，展现有限精度下正交性流失导致的超 $`n`$ 步现象 [[4]](https://doi.org/10.1137/1.9780898719574) [[8]](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)。
3. **20D 对角缩放三对角系统（原始 $`\kappa=118.17`$）**：无预处理 CG 需 23 步；加 Jacobi 对角预处理后等效条件数降至 1.84，PCG 仅 7 步收敛。

### 4.3 实证三：CSR 手写 SpMV 核对与万维稀疏压缩比

```python
def spmv_csr(val, col_idx, row_ptr, x):
    y = [0.0] * (len(row_ptr) - 1)
    for i in range(len(y)):
        y[i] = sum(val[p] * x[col_idx[p]] for p in range(row_ptr[i], row_ptr[i + 1]))
    return y
```

在 fig-04 的 4×4 矩阵（`val=[4,-1,5,-2,6,-1,3,7]`、`col_idx=[0,3,1,2,2,0,2,3]`、`row_ptr=[0,2,4,5,8]`）上乘 [1, 2, 3, 4] 得 [0.0, 4.0, 18.0, 36.0]，与稠密乘误差为 0.0。放大到 $`N=10{,}000`$、每行 10 非零元（$`\mathrm{nnz}=100{,}000`$，密度 0.10%，float64 + int32）：

| 存储格式 | 精确字节计算 | 总内存 | 压缩比 | SpMV 算术强度（200,000 FLOP） |
|---|---|---|---|---|
| 稠密二维数组 | $`10{,}000^2 \times 8`$ | 800,000,000 B（800.00 MB） | 1.00× | 约 0.25 FLOP/Byte（99.9% 无效零乘） |
| COO 三元组 | $`100{,}000 \times 16`$ | 1,600,000 B（1.60 MB） | 500.00× | 需排序或原子加，局部性差 |
| CSR 压缩行 | $`100{,}000\times 12 + 10{,}001\times 4`$ | 1,240,004 B（1.24 MB） | 645.16× | 0.0943–0.1429 FLOP/Byte（带宽受限） |

无论输入向量 $`\mathbf{x}`$ 全部命中缓存（总访存 1.40 MB，AI = 0.1429）还是每次间接寻址全未命中（总访存 2.12 MB，AI = 0.0943），SpMV 都牢牢钉在硬件内存墙之下。

### 4.4 实证四：6 节点杠铃图 Fiedler 切分与 30 层过平滑衰减

对 fig-06 的 6 节点杠铃图（度 [2, 2, 3, 3, 2, 2]，7 边），$`\mathbf{L}`$ 的六个精确特征值为 $`\{0,\; 0.43845,\; 3,\; 3,\; 3,\; 4.56155\}`$。

Fiedler 特征值 $`\lambda_2 = 0.438447`$ 对应的单位特征向量为 $`\mathbf{v}_2 = [+0.4647,\; +0.4647,\; +0.2610,\; -0.2610,\; -0.4647,\; -0.4647]^\top`$，按符号精准切出 $`\{v_0,v_1,v_2\}`$ 与 $`\{v_3,v_4,v_5\}`$；阶跃信号 $`[1,1,1,-1,-1,-1]^\top`$ 的二次型平滑度精确为 4.0000（仅桥边贡献）。

给定含社区内高频噪声的初始信号 $`\mathbf{x}^{(0)} = [1.4, 0.8, 0.9, -0.7, -1.3, -1.1]^\top`$，连续左乘 $`\mathbf{P}_{\mathrm{rw}}`$ 与 $`\hat{\mathbf{A}}`$（其中 $`\hat{\mathbf{A}}`$ 特征值为 $`[-0.1937, 0, 0, 0.1667, 0.8604, 1.0000]`$，$`\mu_2 = 0.8604`$）：

| 层数 $`k`$ | $`\mathbf{P}_{\mathrm{rw}}^k`$ 社区内方差 | $`\mathbf{P}_{\mathrm{rw}}^k`$ 社区间距 | $`\mathbf{P}_{\mathrm{rw}}^k`$ 能量 $`E`$ | $`\hat{\mathbf{A}}^k`$ 判别范数 $`\lVert\mathbf{x}_\perp^{(k)}\rVert_2`$ | 阶段判读 |
|---|---|---|---|---|---|
| 0 | 0.06556 | 2.06667 | 3.74000 | 2.60765 | 初始含噪信号 |
| 1 | 0.04682 | 1.76111 | 2.16528 | 2.20531 | 高频噪声快速衰减 |
| 2 | 0.02943 | 1.51852 | 1.59751 | 1.89724 | 2 层甜点：去噪过半且社区清晰 |
| 4 | 0.01660 | 1.12366 | 0.87525 | 1.40443 | 社区信号开始跨桥泄漏 |
| 8 | 0.00499 | 0.61573 | 0.26282 | 0.76959 | 社区区分度缩水超七成 |
| 12 | 0.00150 | 0.33740 | 0.07892 | 0.42172 | 严重过平滑，特征趋同 |
| 20 | 0.00014 | 0.10131 | 0.00712 | 0.12663 | 仅剩约 5% 判别幅值 |
| 30 | 0.00001 | 0.02252 | 0.00035 | 0.02815 | 判别范数衰减近百倍，近乎坍缩 |

前 2 层社区内高频噪声迅速压低一半以上而社区间距仍保持 1.52；到了第 30 层，连第二大特征值 $`0.8604^{30}\approx 0.011`$ 也几乎归零，两个社区彻底混同。

---

## 第 5 章 · 真实工程与前沿 AI 案例

### 5.1 【公开案例】Hilbert 矩阵与单项式多项式回归的病态陷阱

Hilbert 矩阵直接源于在区间 $`[0,1]`$ 上用单项式基 $`\{1, t, \dots, t^{n-1}\}`$ 做最小二乘拟合时的正规方程 Gram 矩阵 $`\int_0^1 t^{i+j-2}\mathrm{d}t = \frac{1}{i+j-1}`$ [[3]](https://doi.org/10.1080/00029890.1983.11971218) [[4]](https://doi.org/10.1137/1.9780898719574)。

Man-Duen Choi（1983）分析指出，随着阶数升高，相邻高次幂函数在 $`[0,1]`$ 上高度共线，导致条件数按指数律 $`\kappa_2(\mathbf{H}_n)\sim (1+\sqrt{2})^{4n}/\sqrt{n}`$ 膨胀；到 $`n=12`$ 时条件数便超过 $`10^{16}`$，双精度下已彻底失去全部有效数字 [[3]](https://doi.org/10.1080/00029890.1983.11971218) [[5]](https://doi.org/10.1137/1.9780898718027)。正确治本方案是弃用单项式基，改用 Legendre 或 Chebyshev 正交多项式基，将 Gram 矩阵条件数直接压回 1。

### 5.2 【公开案例】Kipf & Welling GCN（ICLR 2017）：谱图一阶截断与重归一化

Kipf 与 Welling（ICLR 2017）针对全谱图卷积需 $`O(N^3)`$ 特征分解的瓶颈，对 Chebyshev 谱滤波做一阶截断（$`K=1,\; \lambda_{\max}\approx 2`$）得到 $`(\mathbf{I}_N+\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2})\mathbf{x}`$ [[15]](https://arxiv.org/abs/1609.02907)。为消除该算子谱区间 $`[0, 2]`$ 在多层堆叠时引发的梯度爆炸，论文引入重归一化技巧：

$$
\mathbf{I}_N + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} \;\longrightarrow\; \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}, \qquad \tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_N
$$

这一变换将谱半径严格锁入 $`[-1, 1]`$，同时使单层前向 $`\sigma(\hat{\mathbf{A}}\mathbf{H}^{(l)}\mathbf{W}^{(l)})`$ 降为与边数 $`|E|`$ 线性的稀疏乘法。在论文标准引文基准上，轻量的 2 层 GCN 取得显著结果 [[15]](https://arxiv.org/abs/1609.02907)：Cora（2,708 节点、5,429 边、7 类、标注率 5.2%）准确率 81.5%（训练仅 4 秒）；Citeseer（3,327 节点、4,732 边）70.3%（7 秒）；Pubmed（19,717 节点、44,338 边、标注率 0.3%）79.0%（38 秒）。但论文附录 B 也记录了模型超过 2–3 层后准确率随深度下滑的现象。

### 5.3 【公开案例】Li et al.（AAAI 2018）：拉普拉斯平滑本质与过平滑诊断

Li、Han 与 Wu（AAAI 2018）在 Cora 的对照实验中指出（论文 Table 1）：不含图卷积的 1 层 / 2 层全连接网络准确率仅 53.09% / 55.93%，而 1 层 / 2 层 GCN 跃升至 70.79% / 79.84% [[16]](https://arxiv.org/abs/1801.07606)。

论文同时在 Zachary 空手道俱乐部图上可视化了 1–5 层 GCN 的嵌入坍缩，并通过 Theorem 1 严格证明：在无二分分量的图上，反复施加 $`(\mathbf{I}-\alpha\mathbf{L}_{\mathrm{rw}})^m`$ 在 $`m\to\infty`$ 时必然收敛至各连通分量指示向量张成的子空间 [[16]](https://arxiv.org/abs/1801.07606)。GCN 成功靠的是局部拉普拉斯平滑降低类内方差，失灵也是因为过度平滑抹平了类间差异。

### 5.4 【示意】大型图风控与检索系统的稀疏线性计算管线

以下为按机制构造的示意算例。设想一套含 500 万节点、6,000 万无向边（均度 24）的反欺诈风险扩散与团伙发现服务，需在线求解带阻尼的拉普拉斯正则方程 $`(\mathbf{I}+\gamma\mathbf{L}_{\mathrm{sym}})\mathbf{x}=\mathbf{y}`$：

1. **构图 COO、推理 CSR**：流式吃边先入 COO，窗口结束按局部社区重排节点 ID 后一次压成 CSR，邻接阵 1.2 亿对称非零元占约 1.46 GB（含 500 万对角元共 1.25 亿非零元占约 1.52 GB），轻松常驻内存。
2. **用 Jacobi-PCG 替代求逆**：因 $`\mathbf{L}_{\mathrm{sym}}`$ 特征值落于 $`[0,2]`$，算子条件数被天然锁在 $`\kappa_2 \le 1+2\gamma`$；取 $`\gamma=4`$ 时 $`\kappa_2 \le 9`$，PCG 每步 1 次 CSR SpMV，十余步即可达 $`10^{-6}`$ 精度且零填充。
3. **带初始锚定防过平滑**：$`(\mathbf{I}+\gamma\mathbf{L}_{\mathrm{sym}})^{-1}\mathbf{y}`$ 等价于带重启的个性化 PageRank，谱响应为 $`1/(1+\gamma\lambda_i)`$，从数学上杜绝无锚定多层堆叠引发的表征坍缩。
4. **子空间迭代提取 Fiedler 团伙**：离线团伙发现基于同一 CSR 算子跑 Lanczos 迭代，仅提最小的 $`k`$ 个特征向量，全程开销锁定 $`O(k\cdot\mathrm{nnz})`$。

---

## 第 6 章 · 直觉 Q&A 与工程师自检清单

### 6.1 直觉 Q&A

**Q1：回代检验 `norm(A @ x - b) / norm(b) < 1e-8`，还不足以证明解 $`\mathbf{x}`$ 准确吗？**

不足以。残差刻画的是后向误差，前向误差可能比相对残差大最多 $`\kappa(\mathbf{A})`$ 倍（定理 1）。在 Hilbert 实证中，相对残差 $`10^{-6}`$ 仍伴随 16.06% 的解误差。验收精度必须用 `condest` 估算条件数，确保 $`\kappa(\mathbf{A})\cdot\|\mathbf{r}\|/\|\mathbf{b}\|`$ 落在业务容差内。

**Q2：为什么数值库反复警告不要用 `inv(A) @ b` 解线性方程？**

三点硬伤：显式求逆运算量约 $`2n^3`$，是 LU 求解的三倍；误差界比直接分解更松 [[5]](https://doi.org/10.1137/1.9780898718027)；最致命的是**稀疏矩阵的逆几乎总是全稠密的**，对十万维稀疏图求逆会直接把 10 MB 级别的问题扩成 80 GB 内存灾难。多右端项应复用一次 LU/Cholesky 分解因子反复前后代回。

**Q3：CG 理论上 $`n`$ 步终止，为何大矩阵上当迭代法用，而 20 维实证反而跑了 22 步？**

百万维矩阵跑不完 $`n`$ 步，靠的是 Chebyshev $`\sqrt{\kappa}`$ 收缩与预处理特征值聚簇，几十步即可达标；而有限精度浮点会逐渐侵蚀历史搜索方向的严格 $`\mathbf{A}`$-正交性，使小维病态系统略超 $`n`$ 步才能压平回渗误差 [[4]](https://doi.org/10.1137/1.9780898719574) [[8]](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)。工程上应始终把 CG 当迭代法，靠残差判据与预处理控制步数。

**Q4：高端 GPU 上跑 CSR SpMV 为何只能吃到理论峰值算力的 1%–3%？**

双精度 SpMV 算术强度仅 0.09–0.17 FLOP/Byte，远低于硬件 Roofline 拐点 [[11]](https://doi.org/10.1016/j.parco.2008.12.006)。即便 2 TB/s 显存带宽跑满，也只够喂给 200–340 GFLOPS。评估 SpMV 优化应盯有效内存带宽占比（GB/s），提速手段是降精度缩字节、节点重排提缓存命中与合并为多列批量 SpMM。

**Q5：拉普拉斯低通平滑导致深层 GCN 过平滑，要捕捉 5–10 跳远依赖怎么办？**

从定理 3 谱展开可见三条出路：加初始残差或阻尼重启（如 $`\mathbf{H}^{(k+1)}=(1-\alpha)\hat{\mathbf{A}}\mathbf{H}^{(k)}+\alpha\mathbf{H}^{(0)}`$，对应 APPNP / GCNII）保住原始节点信号；用跨层跳跃聚合（Jumping Knowledge）融合短跳高频与长跳低频；改用含可学负系数的多阶 Chebyshev 滤波或图 Transformer，打破纯低通耗散。

### 6.2 工程师数值线性代数与稀疏计算自检清单

| 序号 | 检查维度 | 必问自检问题 | 典型缺陷信号 |
|---|---|---|---|
| 1 | 条件数预判 | 是否估算过 $`\kappa(\mathbf{A})`$ 并做特征量级归一化 | 残差极小却解剧烈漂移 |
| 2 | 禁止显式求逆 | 代码是否存在 `inv(A) @ b` 或稀疏求逆 | 内存激增或精度劣于 LU |
| 3 | 最小二乘选型 | 超定回归用 QR/SVD 还是手拼 `A.T @ A` | 特征共线时正规方程奇异 |
| 4 | 对称正定利用 | SPD 系统是否选用 Cholesky / CG 替代通用 LU | 算力内存白耗两倍以上 |
| 5 | 预处理与收敛 | 大型稀疏迭代是否配预处理器与最大步数保护 | CG 在高 $`\kappa`$ 上停滞数百步 |
| 6 | 稀疏存储分工 | 构图用 COO、计算用 CSR/CSC，禁 CSR 动态插边 | 动态修改退化成 $`O(\mathrm{nnz})`$ 拷贝 |
| 7 | 带宽墙意识 | SpMV 调优看有效带宽 GB/s 而非空追 FLOPS | 盲目微调算术指令无收益 |
| 8 | 图传播与平滑 | GNN 超过 3 层时是否加初始残差或跳连防坍缩 | 节点嵌入余弦相似度趋近 1 |

---

## 延伸阅读

- **几何投影与 SVD 前序**：[MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md) 建立了本篇谱条件数与正交反射的几何直觉。
- **离散图论、最短路与网络流**：[MATH-24｜日常系统与算法工程｜图论、依赖调度与网络流：拓扑排序、最短路、最小割与二分图匹配](./24-graph-theory-scheduling-and-network-flows.md) 从离散组合视角展开最短路、最大流最小割与二分图匹配，与本篇谱图视角互补。
- **高条件数峡谷中的非二次优化**：[MATH-08｜优化与随机逼近｜凸优化、对偶与曲率：梯度几何、KKT 条件与病态山谷](./08-convex-optimization-duality-and-curvature.md) 将本篇病态二次碗推广到一般强凸光滑优化与动量加速。
- **线性不动点与谱半径收敛**：[MATH-09｜优化与随机逼近｜不动点与压缩映射定理：Banach 迭代为何必然收敛](./09-fixed-points-and-contraction-mapping.md) 给出 Jacobi / Gauss-Seidel / PageRank 收敛充要条件 $`\rho(\mathbf{M})<1`$。
- **低精度浮点与数值稳定底盘**：[MATH-14｜现代AI架构与生成｜低精度算术与数值稳定性：BF16/FP8 误差界、在线 Softmax 与量化数学](./14-floating-point-precision-and-numerical-stability.md) 深入剖析机器精度 $`\epsilon_{\mathrm{mach}}`$、灾难性抵消与现代低精度矩阵算子守卫。

---

## 参考文献

[1] Alan M. Turing. Rounding-Off Errors in Matrix Processes (1948) [https://doi.org/10.1093/qjmam/1.1.287](https://doi.org/10.1093/qjmam/1.1.287)

[2] James H. Wilkinson. Error Analysis of Direct Methods of Matrix Inversion (1961) [https://doi.org/10.1145/321075.321076](https://doi.org/10.1145/321075.321076)

[3] Man-Duen Choi. Tricks or Treats with the Hilbert Matrix (1983) [https://doi.org/10.1080/00029890.1983.11971218](https://doi.org/10.1080/00029890.1983.11971218)

[4] Lloyd N. Trefethen and David Bau, III. Numerical Linear Algebra (1997) [https://doi.org/10.1137/1.9780898719574](https://doi.org/10.1137/1.9780898719574)

[5] Nicholas J. Higham. Accuracy and Stability of Numerical Algorithms (2002) [https://doi.org/10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)

[6] Gene H. Golub and Charles F. Van Loan. Matrix Computations (2012) [https://doi.org/10.56021/9781421407944](https://doi.org/10.56021/9781421407944)

[7] Magnus R. Hestenes and Eduard Stiefel. Methods of Conjugate Gradients for Solving Linear Systems (1952) [https://doi.org/10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044)

[8] Jonathan Richard Shewchuk. An Introduction to the Conjugate Gradient Method Without the Agonizing Pain (1994) [https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)

[9] Yousef Saad. Iterative Methods for Sparse Linear Systems (2003) [https://doi.org/10.1137/1.9780898718003](https://doi.org/10.1137/1.9780898718003)

[10] Timothy A. Davis. Direct Methods for Sparse Linear Systems (2006) [https://doi.org/10.1137/1.9780898718881](https://doi.org/10.1137/1.9780898718881)

[11] Samuel Williams, Leonid Oliker, Richard Vuduc, John Shalf, Katherine Yelick, and James Demmel. Optimization of Sparse Matrix-Vector Multiplication on Emerging Multicore Platforms (2009) [https://doi.org/10.1016/j.parco.2008.12.006](https://doi.org/10.1016/j.parco.2008.12.006)

[12] Miroslav Fiedler. Algebraic Connectivity of Graphs (1973) [https://doi.org/10.21136/CMJ.1973.101168](https://doi.org/10.21136/CMJ.1973.101168)

[13] Fan R. K. Chung. Spectral Graph Theory (1996) [https://doi.org/10.1090/cbms/092](https://doi.org/10.1090/cbms/092)

[14] Ulrike von Luxburg. A Tutorial on Spectral Clustering (2007) [https://doi.org/10.1007/s11222-007-9033-z](https://doi.org/10.1007/s11222-007-9033-z)

[15] Thomas N. Kipf and Max Welling. Semi-Supervised Classification with Graph Convolutional Networks (2017) [https://arxiv.org/abs/1609.02907](https://arxiv.org/abs/1609.02907)

[16] Qimai Li, Zhichao Han, and Xiao-Ming Wu. Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning (2018) [https://arxiv.org/abs/1801.07606](https://arxiv.org/abs/1801.07606)

---

上一篇：[MATH-03｜工程数学底座｜线性代数：线性算子、投影、特征谱与奇异值分解](./03-linear-algebra-operators-and-svd.md) · [目录](./README.md) · 下一篇：[MATH-05｜工程数学底座｜概率、贝叶斯与长尾分布：期望、方差、蒙特卡洛与 P99 陷阱](./05-probability-bayes-and-heavy-tails.md)
