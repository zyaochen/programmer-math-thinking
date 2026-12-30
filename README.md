# 程序员的数学思维

给做后端、分布式系统与 AI 工程的程序员写的一份可复算数学笔记。不按学科教材编排，只保留线上排障、容量估算和阅读现代 AI 论文时真正会碰到的推导，并附纯 Python 标准库验算代码与网页端交互演示。

- **在线阅读**：<https://zyaochen.github.io/programmer-math-thinking/>
- **五篇精选互动长文**（文字推导与可拖拽实时图形嵌在同一条阅读流中）：
  1. [为什么 CPU 才 75%，接口 P99 已经超时](https://zyaochen.github.io/programmer-math-thinking/essays/why-75-percent-cpu-breaks-p99.html)
  2. [64 位 ID 什么时候撞车，Bloom Filter 为什么不是哈希越多越准](https://zyaochen.github.io/programmer-math-thinking/essays/bloom-filters-and-id-collisions.html)
  3. [为什么自动扩缩容一调就抖，而 TCP 却能自己跑向公平](https://zyaochen.github.io/programmer-math-thinking/essays/why-autoscaling-oscillates.html)
  4. [Attention 为什么要除以 √dₖ，以及 RoPE 怎么用旋转编码位置](https://zyaochen.github.io/programmer-math-thinking/essays/attention-temperature-and-rope.html)
  5. [为什么 A/B 实验天天看 p 值必翻车，以及辛普森悖论怎么骗过总盘](https://zyaochen.github.io/programmer-math-thinking/essays/ab-testing-peeking-and-simpson.html)
- **极简交互计算台**：<https://zyaochen.github.io/programmer-math-thinking/playground/>
- **症状反查与符号表**：[`book/quickref.md`](book/quickref.md) · **工程实战算题**：[`book/exercises.md`](book/exercises.md)

## 仓库结构

| 路径 | 用途 |
|---|---|
| `book/README.md` | 首页入口与完整 26 章笔记目录 |
| `book/essays/` | 5 篇独立纯静态互动长文（零外部依赖，离线可打开） |
| `book/playground/index.html` | 覆盖 10 组数学模型的极简交互计算台 |
| `book/quickref.md`、`book/exercises.md` | 线上症状反查、统一符号表与 15 道工程算题 |
| `book/01-*.md` … `book/26-*.md` | 完整笔记正文与对应原生 SVG 配图（`book/assets/`） |
| `calc/01.py` … `calc/26.py` | 纯 Python 标准库数值验算脚本（零第三方依赖） |
| `tools/` | `math_lab.py`、`verify_exercises.py`、`check_book.py`、`build_figures.py` |

## 本地运行与校验

```bash
# 运行任意章节的纯标准库数学验算（仅需 Python 3.9+）
python3 tools/math_lab.py list
python3 tools/math_lab.py 21 22 26
python3 tools/verify_exercises.py

# 运行单元测试与格式门禁
python3 -m unittest discover -s tools
python3 -m unittest discover -s docs-site
python3 tools/check_book.py --all

# 本地预览在线站
pip install -r docs-site/requirements.txt
mkdocs serve
```

## 限制

- 正文严格区分附原始论文/官方文档链接的公开案例与按机制构造的示意算例；小规模标准库实验用于检验公式与边界条件，不替代生产压测。
- 公开资料核对于 2026 年 12 月，前沿方向以最新一手论文为准。

## 许可

[MIT](LICENSE)。引用论文、教材与技术文档版权归原作者所有。
