```@meta
CurrentModule = Lenticulum
```

# Lenticulum.jl

因子图上的隐式机器学习：学习的是**关系**
``R_\theta \subseteq X_1\times\cdots\times X_n``，而不是函数
``f_\theta : X \to Y``。

!!! warning "开发中"
    接口尚不稳定。若干包会如实记录已知的缺口而非将其隐藏；
    各包的页面写明了还缺什么。

## 一页讲清核心思想

普通的神经网络是一个函数。你喂给它一个输入，得到一个输出，而方向在你搭建这一层时就已固定。Lenticulum 的计算单元是一个**因子**（factor）：若干命名通道之间的关系，没有哪个通道天然是输入或输出。哪些通道是输入，是*按次调用*决定的；同一个因子可以沿图所需的任意方向运行。

![圆上点的扩散模型作为一个关系：它的场（左），以及由同一个模型回答的三个查询（右）](assets/readme_circle.png)

*左图：*圆上点的扩散模型的场；它的稳定零点就是该关系。*右图：*"给定 ``x``，求 ``y``"有两个答案；"给定 ``y``，求 ``x``"用的是同一个模型的反方向；而恰好落在圆外的查询会返回最近的脊上的点。[第一个教程](@ref tutorial-circle)构造的正是这幅图。

```julia
# Lux 层知道哪一侧是输入
Dense(3 => 5)

# 因子不知道——由你在使用时告诉它
GaussianFactor(1 => 1; noise = Q, channels = (:x, :y))
```

因子被连接成一张**因子图**（factor graph）——因子与变量构成的两部图——而推断是**消息传递**（message passing），而非一次前向传播。整个设计就是这些：

| | Lux.jl | Lenticulum.jl |
|---|---|---|
| 单元 | 层：一个函数 | 因子：一个关系 |
| 方向 | 在构造时固定 | 按消息选择 |
| 连接方式 | DAG（有向无环图） | 任意连通图 |
| 运行 | 一次前向传播 | 按调度传递消息直至收敛 |
| 反向过程 | 一个梯度 | 一个后验信念 |

## 各个包

多数用户需要 `Lenticulum`（它会带入前三个包）或 `VariationalDiffusion`。两者都会带入
`ImplicitSolvers`，即它们共享的数值求解器。

| 包 | 它给你什么 |
|---|---|
| [`LenticulumCore`](@ref lenticulumcore) | **因子**是什么：通道、极性、信念、能量 |
| [`Mycelium`](@ref mycelium) | **推断**：图、消息、调度、盘子（plates）、聚类节点、自由能 |
| [`MyceliumLearning`](@ref myceliumlearning) | **学习**：自由能梯度、期望最大化、优化器步 |
| [`Lenticulum`](@ref lenticulum) | 各种**因子**：线性高斯、非线性、约束、切换与体制因子、似然 |
| [`VariationalDiffusion`](@ref variationaldiffusion) | 作为关系的**扩散模型**（隐式推断、Laplace 回答、采样、RED-Diff、ProxDM） |

另外三个包位于这些路径之外，受关注较少：

| 包 | 它给你什么 |
|---|---|
| [`ImplicitLayers`](@ref implicitlayers) | 作为因子的 **DEQ 与神经 ODE** |
| [`AdversarialFactors`](@ref adversarialfactors) | **隐式生成模型**：生成器与密度比 |
| [`AlgebraicFactors`](@ref algebraicfactors) | **有限环面模型（toric models）**：精确的离散消息与自由能 |

## 安装

在 [MathStruct registry](https://github.com/MathStruct/Registry) 中，与 General 并列：

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/MathStruct/Registry.git"))   # 只需一次
Pkg.add("Lenticulum")             # 高斯图、结构与体制
Pkg.add("VariationalDiffusion")   # 关系学习器
```

已注册的版本是一个快照，是 2026 年 12 月 29 日的最后一次。要最新的代码，请使用克隆，并把各包一起加入，因为它们彼此依赖：

```julia
lib = "/path/to/Lenticulum.jl/lib"
Pkg.develop([PackageSpec(path = joinpath(lib, p * ".jl")) for p in
    ("ImplicitSolvers", "LenticulumCore", "Mycelium", "MyceliumLearning", "Lenticulum", "VariationalDiffusion")])
```

每个包依赖的都是 **LuxCore** 而非 Lux，所以包装一个 Lux 模型没有任何开销，也不会带入任何东西。这里没有任何包依赖 `Lux` 或任何自动微分包。

## 接下来去哪里

- **[入门](@ref getting-started)** —— 安装、第一次查询，以及哪篇教程适合你的背景。
- **教程**，每篇也可下载为 Jupyter notebook：
  [无需训练的关系](@ref tutorial-circle)、
  [训练一个小型扩散模型](@ref tutorial-train)、
  [机械臂：一个模型，所有方向](@ref tutorial-arm)、
  [近端扩散模型](@ref tutorial-proxdm)、
  [对称性不是定律：学习一个力场](@ref tutorial-forces)、
  [保守的得分：能量参数化的扩散](@ref tutorial-energy)、
  [从粒子轨迹中发现力律](@ref tutorial-particles)、
  [作为因子图的定位（面向 GTSAM 读者）](@ref tutorial-localization)、
  [网络多带来了什么？一个核方法基线](@ref tutorial-kernel)、
  [交集：一次查询多个学得的关系](@ref tutorial-intersections)、
  [由切换因子构造混合](@ref tutorial-switching)。
- **[词汇表](@ref vocabulary)** —— 读懂 API 所需的六个词。很短。
- 各包的页面，即参考文档。

## 理论在哪里

本仓库同时是一个 [Obsidian](https://obsidian.md) vault，而数学——范畴论基础、论文、推导，以及对哪些东西行不通的如实记录——都在那里。它是本网站的其余部分；入口是它的
**[[Map of Content]]**。

它的一张地图见[理论 vault](@ref theory)页。

每份文件的实现笔记放在它所描述的源码旁边，即 `*.jl` 旁的 `*.md`，它们也属于 vault。

这些页面描述的是**代码**。它们的 docstring 会链接到解释它们的笔记，例如
[[Bethe Free Energy]]。
