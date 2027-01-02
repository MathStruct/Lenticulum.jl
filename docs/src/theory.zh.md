# [理论 vault](@id theory)

这些页面未展开的内容——数学、论文、设计决策，以及如实记录尚不可用的部分——都在项目的 **Obsidian vault** 中，那里是本网站的其余部分。完整地图见 **[[Map of Content]]**。

## 里面有什么

这个 vault 是一份包含约一百条笔记的内容地图，入口包括：

| 起点 | 用途 |
|---|---|
| [[Map of Content]] | 完整地图，按阅读顺序 |
| [[Lux as a Parametric Lens]] | 用你已经熟悉的代码解释为什么因子不是层 |
| [[The Linear Gaussian Chain]] | 完整推演[定位教程](@ref tutorial-localization)中的图 |
| [[Related Julia Projects]] | 本项目与 Turing、RxInfer、ModelingToolkit、Catlab 的比较，以及何时应改用它们 |
| [[Motivating Examples]] | 六个形状相同的问题领域 |

这里的每个包还在源码旁提供**实现笔记**，例如 `messages.jl` 旁的 `messages.md`；笔记记录各文件遇到的困难和尚未提供的功能。它们也在本网站的 *lib* 下。

## 两种文档，是有意为之

这些页面描述**代码**：每个包做什么、如何调用。vault 解释**为什么**，而且有意不在这里总结——docstring 不适合放推导，推导也不适合放函数签名。

docstring 会链接到解释相应代码的笔记，例如 [[Bethe Free Energy]]。

## 在 Obsidian 中阅读

这个 vault 就是仓库本身。克隆仓库，在
[Obsidian](https://obsidian.md) 中打开根目录，从 `vault/Start Here.md` 开始。*Inline TikZ* 社区插件负责渲染其中的图（网站会自行编译成 SVG）；请从 Obsidian 社区插件安装它和 *Wypst*，因为仓库只列出这些插件，并不附带它们。

vault 所依据的一般范畴论（参数化透镜、Markov 范畴、Bayesian 透镜、统计博弈）见
[CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/)；每条 vault 笔记都链接到其所用页面。
