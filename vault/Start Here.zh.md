---
title: 从这里开始
aliases:
  - zh/从这里开始
  - zh/中文翻译索引
  - zh/index
---

#overview

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> 本 vault 如何组织、每条笔记遵循的约定，以及如何阅读或扩充它。笔记的索引在 [[Map of Content]]；代码的现状见 [[Refactor 2026-11]]。

## 三条路径

本库围绕三种用途构建，vault 也按它们展开。

| 路径 | 是什么 | 笔记 | 代码 |
|---|---|---|---|
| **A. 高斯因子图** | 线性高斯图上的精确推断（平滑、状态估计），经线性化的非线性量测 | `vault/Gaussian Graphs/` | `LenticulumCore`, `Mycelium`, `Lenticulum` |
| **B. 关系学习器** | 作为关系的扩散模型：通过求根在任意方向查询，由隐函数定理求微分 | `vault/Relation Learners/` | `VariationalDiffusion` |
| **C. 结构与体制** | 切换与体制因子、层级模型、期望最大化、结构搜索 | `vault/Structure and Regimes/` | `Lenticulum`, `Mycelium`, `MyceliumLearning` |

`vault/Foundations/` 收录三条路径共享的内容：因子是什么、通道与极性、能量。其余在 2026 年 11 月之前位于 vault 中的内容（代数族、平衡族与对抗族、应用素描、部分比较）都在 `vault/Parked/` 下：保留、有链接，但未经修订。

## 什么放在哪里

| 位置 | 内容 |
|---|---|
| `vault/Foundations/`、`Gaussian Graphs/`、`Relation Learners/`、`Structure and Regimes/` | 概念笔记：定义、推导、测量结果 |
| `vault/Design/` | 跨路径的设计笔记 |
| `vault/Project/` | 项目记录：决策（`L-ADR-nnnn`）、问题（`LP-nnn`）、规范（`L-SPEC-nnn`）、[[Feature Backlog]]（一个文件夹：一个索引加每节一条笔记）、[[Refactor 2026-11]] |
| `vault/Research Questions/` | 开放的数学问题，自足成篇（`RQ-nnn`） |
| `vault/Parked/` | 不在三条路径上的笔记 |
| `lib/*/src/*.md` | 实现笔记，每个 Julia 文件旁一条 |

这些笔记所依赖的一般范畴论（Para、透镜、马尔可夫范畴、贝叶斯透镜、统计博弈、自由能）在 [CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/)；其 [Start Here](https://mathstruct.org/CategoryTheory-ML-Wiki/Start-Here) 的 *Track E* 通向代码中用到的每一个范畴概念。本 vault 只保留 Lenticulum 特有的内容。

## 约定

每条笔记的开头都一样：

1. **一行标签**：以下一个或多个 `#definition`、`#theorem`、`#derivation`、`#algorithm`、`#model`、`#design`、`#implementation`、`#comparison`、`#application`、`#open-problem`、`#overview`、`#annotation`、`#example`、`#reference`；
2. **摘要**（引用块）：两三行给出笔记的论断；
3. **来源块**：
   - `> Sources:` 给出精确定义与定理编号的论文，其后 `code:` 列出该笔记描述的 Julia 文件，`tests:` 列出检验其论断的测试。属于我们自己的分析的笔记会写明（"original to this vault"，本库原创）。
   - `> Theory (CT-ML wiki):` 链接到该笔记用到的一般概念。

   每条被引文献都在 [[Bibliography]] 中，由 `docs/src/refs.bib` 生成；新引用先进入该文件。随后 `docs/site/link_sources.py` 会在每条笔记的来源下加一行 `> Bibliography:`。

**论断与证据。** 笔记中陈述的结果要指出产生它的测试或脚本，写在句子里或来源块中。没有依据的陈述要标注为猜想或预期。一条笔记要同样认真地写出它的主题**不做**什么与做什么。

**语气。** 笔记以现在时陈述事实。一个结果如何被发现的历史写在解决它的项目记录里，而不写在概念笔记里。

数学用 LaTeX 书写（`$…$`，`$$` 围栏**独占一行**）；网站用 KaTeX 渲染，构建会拒绝显示数学会被截断的笔记（`docs/site/README.md`）。交换图是 ```` ```tikz ```` 块。

**记号。** 因子的联合空间是 $Z = X \times Y \times U$：输入 $X$（钳制）、输出 $Y$（求解）、潜变量 $U$；$z_0$ 是证据，$\rho$ 是逐坐标精度。这是机器学习惯例，与 AutoBayes **相反**——在那里 $X$ 未观测而 $Y$ 已观测。引用论文的笔记用论文的字母并说明一次；其余一律遵循 [[Channels and Polarity]] §"Notation" 的表格。

笔记之间的链接是按笔记名的 `[[wikilinks]]`，这样笔记可以在文件夹之间移动而链接不断；指向一般概念的链接去 CT-ML wiki 的已发布页面。

## 阅读方式

- **在网页上**：vault 用 Quartz 渲染为 [mathstruct.org/Lenticulum.jl](https://mathstruct.org/Lenticulum.jl/) 的首页；API 文档在 [api/dev](https://mathstruct.org/Lenticulum.jl/api/dev/) 之下。
- **在 Obsidian 中**：把仓库根目录作为 vault 打开。*Inline TikZ* 社区插件渲染图，*Wypst* 渲染 Typst 数学。vault 的配置将两者列为已启用，但插件本身不在仓库里：从 Settings → Community plugins 安装一次。

## 扩充它

`lib/*/src/x.jl` 中的新内容会在旁边新建或扩展 `x.md`：理论、实现、它不做的事、遇到的困难。新的一般概念先进 CT-ML wiki，Lenticulum 的笔记再链接它。

一个别人会依赖的设计选择，在 `vault/Project/Decisions/` 里得到一条决策记录；一个不奏效、需要决策的东西，在 `vault/Project/Problems/` 里得到一个问题；一个接口契约，在 `vault/Project/Specifications/` 里得到一条规范。每条都从 `vault/templates/` 的模板（不发布）开始，并在其索引中占一行：[[Decisions]]、[[Problem Log]]、[[Specifications]]。决策或规范在 Daniel 接受之前是 `proposed` 或 `draft`。一个应被实现的功能在 [[Feature Backlog]] 里占一行。

一个属于数学而非工程的开放问题，作为 `RQ-nnn` 笔记放进 `vault/Research Questions/`。

把停放的笔记或包带回来：[[Refactor 2026-11]] §"Moving things back"。

贡献如何署名见
[CONTRIBUTING.md](https://github.com/MathStruct/Lenticulum.jl/blob/master/CONTRIBUTING.md)。

## 已有中文版的页面

页面右上角可选择语言；尚无中文版的页面显示英文原文。中文版以 `<笔记名>.zh.md` 放在英文笔记旁边。

- 入口：[[Start Here|从这里开始]]、[[Map of Content|内容地图]]、[[README]]
- Foundations：[[Implicit Learners|隐式学习器]]
- 路径 A：[[Factor Graphs|因子图]]、[[Bethe Free Energy|Bethe 自由能]]
- 路径 B：[[Implicit Diffusion Learners|隐式扩散学习器]]
- 路径 C：[[Switching Constraint Factors|切换约束因子]]
