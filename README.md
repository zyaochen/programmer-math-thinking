# 程序员的数学思维

一本写给程序员与 AI 工程实践者的手绘风数学原理电子书：全书 5 卷 26 章、157 张手账涂鸦风纯原生 SVG 配图、422 条一手核验引用、26 份零第三方依赖 Python 验算脚本，均衡覆盖**日常系统与算法工程数学**与**现代 AI 及强化学习数学**。

- **在线阅读**：<https://zyaochen.github.io/programmer-math-thinking/>（推送到 `main` 后由 GitHub Actions 自动构建发布）
- **手绘交互实验室**：<https://zyaochen.github.io/programmer-math-thinking/playground/>（10 台覆盖全部 5 卷的离线原生 SVG 实验台：2×2 SVD、贝叶斯基率与扇出 P99、M/M/c 与 USL 负扩展、Bloom 谷底与生日碰撞、延迟 PID 与 TCP AIMD、病态山谷优化器竞速、Banach 蛛网、Softmax 温度与 RoPE、多臂老虎机、Grid World 值迭代与 RLHF Goodhart 拐点）
- **工具书附录**：[`book/quickref.md`](book/quickref.md)（18 条线上症状反查定理 + 全书统一符号表）、[`book/exercises.md`](book/exercises.md)（五卷 15 道工程实战算题，配 `tools/verify_exercises.py` 精确复算）
- **仓库内阅读**：从总览 [`book/README.md`](book/README.md)（MATH-00）开始，按卷通读或按阅读路径跳转

## 这本书讲什么

全书借鉴赵世钰《Mathematical Foundations of Reinforcement Learning》（Springer, 2025）的讲法——动机算例先行、矩阵与几何视角统一、收敛与稳定性定理直觉化推导、章末 Q&A 拆解常见误区——把程序员在日常工程与现代 AI 中真正会撞墙的数学串成一条因果链：

1. **卷一 · 工程数学底座（01–05）**：离散逻辑与循环不变量、Curry-Howard 与 TLA+/Lean 形式化验证、线性算子与 SVD/LoRA、数值线代与图拉普拉斯、贝叶斯与 P99 重尾陷阱。
2. **卷二 · 日常系统与算法工程（21–26）**：排队论 M/M/c 与 USL 负扩展、生日悖论/Bloom Filter/Count-Min Sketch/HyperLogLog、主定理/势能法与 B+Tree/LSM RUM 权衡、拓扑排序/Tarjan SCC/最大流最小割、数论/RSA/ECC/CRC32/Reed-Solomon 纠删码、EWMA/PID 阻尼/AIMD/DFT 频谱与装箱调度。
3. **卷三 · 优化与随机逼近（06–10）**：香农熵与 KL/Wasserstein、自动微分反向传播、凸优化 KKT 与病态曲率、Banach 不动点与压缩映射、Robbins-Monro 随机逼近到 AdamW 与 Muon。
4. **卷四 · 现代 AI 架构与生成（11–15）**：Transformer 核注意力与 RoPE/MLA、高维测度集中与 Chinchilla 缩放律、VAE ELBO/得分匹配/扩散 SDE 与 Flow Matching、BF16/FP8 与 FlashAttention 在线 Softmax、结构因果模型与 A/B 偷看陷阱。
5. **卷五 · 决策与强化学习对齐（16–20）**：多臂老虎机与 Lai-Robbins 后悔界、MDP 与 Bellman 方程动态规划、无模型 MC/TD/Sarsa/Q-learning、函数逼近 DQN/策略梯度/Actor-Critic，直至大模型后训练 RLHF/PPO、DPO、GRPO 与 Test-Time Scaling。

## 目录结构

| 路径 | 用途 |
|---|---|
| `book/README.md` | MATH-00 全书总览、七大核心维度表与四条阅读路径 |
| `book/quickref.md` | 18 条线上症状反查定理表与五卷统一数学符号表 |
| `book/exercises.md` | 五卷 15 道工程实战算题与详解（答案由 `tools/verify_exercises.py` 复算） |
| `book/playground/index.html` | 纯静态手绘点阵风交互数学实验室（10 大实验台，零外部依赖、三档护眼色温） |
| `book/NN-slug.md` | 第 01–26 章正文，行内公式用 `` $`...`$ ``、独立公式用 `$$` |
| `book/assets/NN-slug/fig-KK.svg` | 已渲染提交的纯原生手绘风 SVG（无 `<foreignObject>`，明暗主题通用） |
| `figures/NN-slug/KK.json` | 声明式配图 spec（概念/拓扑图型 + 数学坐标/向量/等高线/分布/热力图型） |
| `calc/NN.py` | 对应第 NN 章的纯 Python 标准库验算脚本（零第三方依赖） |
| `tools/sketch_math.py` | 本仓自带的零依赖手绘数学 SVG 渲染器（支持 5 种数学图型与几何防重叠校验） |
| `tools/build_figures.py` | 双引擎配图构建与字节一致性校验脚本（`--check` / `--preview`） |
| `tools/math_lab.py` | 一键运行单章或全书 26 份数值验算脚本的 CLI |
| `tools/check_book.py` | 全书门禁：标题规范、引用与参考文献一一对应、配图标题对账、公式格式与文风校验 |
| `mkdocs.yml`、`docs-site/` | MkDocs Material 在线阅读站配置、KaTeX 公式钩子与锁定依赖 |

## 本地使用与校验

```bash
# 运行任意章节的数学验算（仅需 Python 3.10+ 标准库）
python3 tools/math_lab.py list
python3 tools/math_lab.py 21 25 26
python3 tools/math_lab.py --all

# 运行门禁与单元测试
python3 -m unittest discover -s tools
python3 -m unittest discover -s docs-site
python3 tools/check_book.py --all

# 本地启动在线阅读版预览
pip install -r docs-site/requirements.txt
mkdocs serve
```

## 限制

- 全书案例严格区分【公开案例 / 公开事故】（附原始论文、官方文档或公开复盘链接）与【示意】（按数学机制构造的示意算例），理论算例与小规模标准库实验用于澄清数学原理，不替代生产压测或大规模 GPU 训练基准。
- 概念/拓扑类手绘配图依赖本地 `sketch-figure` 引擎，数学坐标类手绘配图由本仓 `tools/sketch_math.py` 渲染；所有最终 SVG 均已提交在 `book/assets/` 中，阅读与构建站点无需额外装绘图依赖。
- 全书所有公开来源与前沿论文核对于 2026 年 12 月，若某前沿方向出现更新范式，以最新一手论文为准。

## 许可

[MIT](LICENSE)。正文引用的教材、论文、标准与公开技术报告版权归原作者所有。
