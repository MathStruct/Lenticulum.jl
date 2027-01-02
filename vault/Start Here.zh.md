---
title: 从这里开始
aliases:
  - zh/从这里开始
  - zh/中文翻译索引
  - zh/index
---

#overview

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> 本知识库如何组织、每条笔记遵循的约定，以及如何阅读或扩充。笔记索引见 [[Map of Content]]；代码现状见 [[Refactor 2026-11]]。

## 三条路径

本库围绕三种用途构建，知识库也按这三条路径组织。

| 路径 | 是什么 | 笔记 | 代码 |
|---|---|---|---|
| **A. 高斯因子图** | 线性高斯图上的精确推断（平滑、状态估计），非线性量测通过线性化处理 | `vault/Gaussian Graphs/` | `LenticulumCore`, `Mycelium`, `Lenticulum` |
| **B. 关系学习器** | 把扩散模型当作关系：通过求根沿任意方向查询，并用隐函数定理求导 | `vault/Relation Learners/` | `VariationalDiffusion` |
| **C. 结构与体制** | 切换与体制因子、层级模型、期望最大化、结构搜索 | `vault/Structure and Regimes/` | `Lenticulum`, `Mycelium`, `MyceliumLearning` |

`vault/Foundations/` 收录三条路径共有的内容：因子的定义、通道与极性、能量。2026 年 11 月之前位于知识库中的其他内容（代数、平衡和对抗族、应用草图、部分比较）都放在 `vault/Parked/` 下：不在三条路径上。[[LP-129 Review of the parked notes]] 记录了首轮修正的范围。

## 什么放在哪里

| 位置 | 内容 |
|---|---|
| `vault/Foundations/`、`Gaussian Graphs/`、`Relation Learners/`、`Structure and Regimes/` | 概念笔记：定义、推导、测量结果 |
| `vault/Design/` | 跨路径的设计笔记 |
| `vault/Project/` | 项目记录：决策（`L-ADR-nnnn`）、问题（`LP-nnn`）、规范（`L-SPEC-nnn`）、[[Feature Backlog]]（一个文件夹：一个索引加每节一条笔记）、[[Refactor 2026-11]] |
| `vault/Research Questions/` | 开放的数学问题，每条笔记自成一体（`RQ-nnn`） |
| `vault/Parked/` | 不在三条路径上的笔记 |
| `lib/*/src/*.md` | 实现笔记，每个 Julia 文件旁一条 |

这些笔记所依赖的一般范畴论（Para、透镜、马尔可夫范畴、贝叶斯透镜、统计博弈、自由能）见 [CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/)；其中的 [Start Here](https://mathstruct.org/CategoryTheory-ML-Wiki/Start-Here) 的 *Track E* 逐步铺垫，最终引向代码使用的每一个范畴概念。本知识库只保留 Lenticulum 特有的内容。

## 约定

每条笔记的开头都一样：

1. **一行标签**：以下一个或多个 `#definition`、`#theorem`、`#derivation`、`#algorithm`、`#model`、`#design`、`#implementation`、`#comparison`、`#application`、`#open-problem`、`#overview`、`#annotation`、`#example`、`#reference`；
2. **摘要**（位于引用块中）：用两三行说明笔记的论断；
3. **来源块**：
   - `> Sources:` 给出具有精确定义和定理编号的论文，其后 `code:` 列出该笔记描述的 Julia 文件，`tests:` 列出检验其论断的测试。属于本库原创分析的笔记会写明（"original to this vault"，本库原创）。
   - `> Theory (CT-ML wiki):` 链接到该笔记用到的一般概念。

   每篇被引文献都收录在 [[Bibliography]] 中，由 `docs/src/refs.bib` 生成；新引用应先加入该文件。随后，`docs/site/link_sources.py` 会在每条笔记的来源块下添加一行 `> Bibliography:`。

**论断与证据。**笔记中陈述的结果必须指出产生它的测试或脚本，写在句子或来源块中。没有注明测试或脚本的陈述应标为猜想或预期。笔记对主题**不做**什么的说明，应与对其能做什么的说明同样严谨。

**语气。**笔记用现在时陈述事实。结果如何得到的历史应写入解决该问题的项目记录，而不是概念笔记。

数学使用 LaTeX（`$…$`；`$$` 围栏**独占一行**）；网站用 KaTeX 渲染，若显示数学会被截断，构建会拒绝该笔记（`docs/site/README.md`）。交换图使用 ```` ```tikz ```` 块。

语句使用标注块，形式为 `> [!theorem] name`（也可为 `lemma`、`proposition`、`corollary`、`conjecture`、`definition`、`example`、`remark`）；如果有链接指向该语句，可在其后添加 `^thm-name` 这样的标识符。网站会统计笔记中的语句，并按其位置为链接命名，例如 [[Switching Constraint Factors#^lem-closure]]，因此编号不是手写的。证明使用 `> [!proof]`，可放在语句之后，或作为引文中的引文（`> > [!proof]`）；关键字后可跟标题（`> [!proof] of the sign`）。网站默认展开证明，也可以折叠。

**记号。**因子的联合空间为 $Z = X \times Y \times U$：输入 $X$（钳制）、输出 $Y$（求解对象）和潜变量 $U$；$z_0$ 是证据，$\rho$ 是每个坐标的精度。这是机器学习的惯例，与 AutoBayes **相反**——在 AutoBayes 中 $X$ 未观测，$Y$ 已观测。引用论文的笔记使用论文的字母，并说明一次；其余内容一律遵循 [[Channels and Polarity]] §"Notation" 中的表格。

笔记之间使用按笔记命名的 `[[wikilinks]]` 链接，因此笔记可在文件夹间移动而不破坏链接；指向一般概念的链接则指向 CT-ML wiki 的已发布页面。

翻译与原文并排存放，文件名为 `Factor Graphs.zh.md`（中文）或 `Factor Graphs.de.md`（德文），并在前置元数据中使用自己的 `title:`。其中的维基链接仍使用英文笔记名。网站会在页面上提供语言选择；没有翻译时显示英文笔记（`docs/site/README.md`）。

## 阅读方式

- **在网页上**：知识库用 Quartz 渲染为 [mathstruct.org/Lenticulum.jl](https://mathstruct.org/Lenticulum.jl/) 的首页；API 文档位于 [api/dev](https://mathstruct.org/Lenticulum.jl/api/dev/) 下。
- **在 Obsidian 中**：把仓库根目录作为知识库打开。*Inline TikZ* 社区插件渲染图，*Wypst* 渲染 Typst 数学。知识库配置将两者列为已启用，但插件本身不在仓库中：请从 Settings → Community plugins 安装一次。

## 扩充它

`lib/*/src/x.jl` 中的新内容会在旁边新建或扩展 `x.md`，包括理论、实现、它不做的事情以及遇到的困难。新的一般概念应先加入 CT-ML wiki，再由 Lenticulum 笔记链接。

他人会依赖的设计选择应在 `vault/Project/Decisions/` 中建立决策记录；行不通且需要决策的问题应在 `vault/Project/Problems/` 中建立问题记录；接口契约应在 `vault/Project/Specifications/` 中建立规范。每条都从 `vault/templates/` 中的模板（不发布）开始，并在相应索引中增加一行：[[Decisions]]、[[Problem Log]]、[[Specifications]]。决策或规范在 Daniel 接受前保持为 `proposed` 或 `draft`。应实现的功能应在 [[Feature Backlog]] 中增加一行。

属于数学而非工程的开放问题，以 `RQ-nnn` 笔记放入 `vault/Research Questions/`。

要恢复停放的笔记或包，见 [[Refactor 2026-11]] §"Moving things back"。

贡献的署名方式见 [CONTRIBUTING.md](https://github.com/MathStruct/Lenticulum.jl/blob/master/CONTRIBUTING.md)。

## 已有中文版的页面

页面右上角可选择语言；尚未翻译的页面显示英文原文。中文版以 `<笔记名>.zh.md` 放在英文笔记旁边。

- 入口：[[Start Here|从这里开始]]、[[Map of Content|内容地图]]、[[README]]
- Foundations：[[Implicit Learners|隐式学习器]]
- 路径 A：[[Factor Graphs|因子图]]、[[Bethe Free Energy|Bethe 自由能]]
- 路径 B：[[Implicit Diffusion Learners|隐式扩散学习器]]
- 路径 C：[[Switching Constraint Factors|切换约束因子]]
