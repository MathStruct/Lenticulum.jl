# [理论 vault](@id theory)

这些页面略去的一切——数学、论文、设计决策，以及对哪些东西尚不可用的如实记录——都在项目的 **Obsidian vault** 里，它就是本网站的其余部分。它的完整地图是 **[[Map of Content]]**。

## 里面有什么

这个 vault 是一张含有约一百条笔记的内容地图。几个入口：

| 起点 | 用途 |
|---|---|
| [[Map of Content]] | 完整地图，按阅读顺序 |
| [[Lux as a Parametric Lens]] | 用你已经熟悉的代码解释：为什么因子不是层 |
| [[The Linear Gaussian Chain]] | 把[定位教程](@ref tutorial-localization)的图认真推演一遍 |
| [[Related Julia Projects]] | 本项目与 Turing、RxInfer、ModelingToolkit、Catlab 的相对位置——以及什么时候应该改用它们 |
| [[Motivating Examples]] | 六个形状相同的问题领域 |

这里的每个包还有放在源码旁边的**实现笔记**——`messages.jl` 旁的 `messages.md`，等等——记录每个文件遇到的困难和它没做的事。它们也在本网站上，位于 *lib* 之下。

## 两种文档，是有意为之

这些页面描述的是**代码**：每个包做什么、怎么调用。vault 描述的是**为什么**，而且有意不在这里加以概括——docstring 不是放推导的地方，推导也不是放函数签名的地方。

docstring 会链接到解释它们的笔记，例如 [[Bethe Free Energy]]。

## 在 Obsidian 中阅读

这个 vault 就是仓库本身。克隆它，在
[Obsidian](https://obsidian.md) 中打开根目录，从 `vault/Start Here.md` 开始。*Inline TikZ* 社区插件负责渲染其中的图（网站会自行把这些图编译成 SVG）；请安装它，以及 Obsidian 社区插件中的 *Wypst*，因为仓库只列出这些插件而不携带它们。

vault 所依赖的一般范畴论（参数化透镜、Markov 范畴、Bayesian 透镜、统计博弈）在
[CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/) 中，vault 的每条笔记都链接到它用到的页面。
