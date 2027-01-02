# [入门](@id getting-started)

Lenticulum 学习的是**关系而非函数**：联合空间上的一个模型，按你需要的任意方向查询。本页说明如何安装，并运行第一次查询，还会指出适合你背景的教程。

## 安装

在 [MathStruct registry](https://github.com/MathStruct/Registry) 中，与 General 并列：

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/MathStruct/Registry.git"))   # 只需一次
Pkg.add("Lenticulum")             # 因子与推断
Pkg.add("VariationalDiffusion")   # 关系学习器
```

已注册的版本是一个快照，会落后于开发分支。要获取最新代码，请直接使用克隆的仓库：

```julia
Pkg.develop(path = "/path/to/Lenticulum.jl/lib/Lenticulum.jl")
Pkg.develop(path = "/path/to/Lenticulum.jl/lib/VariationalDiffusion.jl")   # 以及 lib/ 下的其他包
```

## 第一次查询

单位圆上点的扩散模型有闭式构造，因此无需训练；给定 ``x = 0.6`` 求解 ``y``。该关系有两个答案，而 `implicit_roots` 会把它们都返回：

```@example first
using VariationalDiffusion, LuxCore, Random
sched = VPSDE()
θ = range(0, 2π; length = 49)[1:48]
circle = NoisePredictor(GaussianMixtureEps(sched, vcat(cos.(θ)', sin.(θ)'); s = 0.05), sched)
ps, st = LuxCore.setup(Xoshiro(0), circle)
m = ImplicitDiffusion(circle, field_nodes(Xoshiro(1), 2; samples = 8))

answers, _ = implicit_roots(m, [0.6, 0.0], [Inf, 0.0], ps, st)   # x 被钳制（Inf），y 自由（0）
[round(a.z[2]; digits = 3) for a in answers]
```

把精度向量换成 `[0.0, Inf]`，同一个模型就会回答"给定 ``y``，求 ``x``"。

## 接下来去哪里

| 你的背景 | 从这里开始 |
|---|---|
| **机器学习** | [无需训练的关系](@ref tutorial-circle)，然后是 [训练一个小型扩散模型](@ref tutorial-train)、[机械臂：一个模型，所有方向](@ref tutorial-arm)、[核方法基线](@ref tutorial-kernel)与[交集](@ref tutorial-intersections) |
| **统计或机器人**（Kalman 滤波、GTSAM） | [作为因子图的定位](@ref tutorial-localization)：里程计与 GPS，平滑与滤波的对比，以及从边际似然估计出的噪声水平 |
| **物理** | [对称性不是定律](@ref tutorial-forces)与[发现力律](@ref tutorial-particles) |
| **范畴论** | [理论 vault](https://mathstruct.org/Lenticulum.jl/)，入口是《Factors are Parameterized Statistical Games》 |
| **想查 API** | 各包的页面，从 [LenticulumCore](@ref lenticulumcore)开始，还有[词汇表](@ref vocabulary) |

每篇教程也都提供 Jupyter notebook 版本，所有被引用的文献都在[参考文献](references.md)页。
