# Lenticulum.jl

[![CI](https://github.com/MathStruct/Lenticulum.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/MathStruct/Lenticulum.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Docs](https://github.com/MathStruct/Lenticulum.jl/actions/workflows/Docs.yml/badge.svg?branch=master)](https://mathstruct.org/Lenticulum.jl/api/dev/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23314723-blue)](https://doi.org/10.5281/zenodo.23314723)

> 本文是 [README.md](README.md) 的中文翻译。术语与公式以英文原页为准。

**学习关系，而非函数。** 神经网络学习的是一个函数 $f_\theta : X \to Y$，只能沿一个方向运行。Lenticulum 学习的是联合空间 $Z$ 上的一个*关系* $R_\theta$，并在查询时决定哪些坐标是输入、哪些是输出。于是同一个训练好的模型既能回答"给定 $x$，$y$ 是什么？"，也能回答"给定 $y$，$x$ 是什么？"，还能"把缺失的部分补上"。

> **状态：研究原型。** 使用 Julia（≥ 1.12），收录于 [MathStruct registry](https://github.com/MathStruct/Registry)，一位主要作者。大部分代码借助 AI 智能体编写，并非全部经过人工评审。凡是精确的结果，都对照闭式解做了测试；凡是近似的，都明确说明。

## 一图看懂核心思想

在圆周上的点上训练一次。然后提问：

| 查询 | 输入 | 输出 | 回答 |
|---|---|---|---|
| $x = 0.6$，$y$ 是多少？ | $x$ | $y$ | $y \approx \pm 0.8$ —— **两个答案**；由初始猜测选出其一 |
| $y = 0.6$，$x$ 是多少？ | $y$ | $x$ | $x \approx \pm 0.8$ —— 同一个模型，换个方向 |
| $x = 1.05$，刚好在圆外？ | $x$ | $y$ | 仍有答案（$y \approx 0.07$）：是平滑后关系的脊上的一个点，而非报错 |

![左：圆上点的扩散模型的场，在圆周处为零。右：表中三个查询，由同一个模型回答。](docs/src/assets/readme_circle.png)

*左图：*圆上点的扩散模型的场；它在圆周上消失（暗色），其稳定零点即该关系。*右图：*表中的三个查询，由这同一个模型回答。这是[下面例子](#一个最小示例)中闭式模型的图；[教程 2](https://mathstruct.org/Lenticulum.jl/api/dev/tutorials/02_train/) 训练一个小网络并回答同样的查询。（由 [`docs/readme_figure.jl`](docs/readme_figure.jl) 绘制。）

函数 $x \mapsto y$ 对每个 $x$ 只给出一个答案，也不能反过来提问。关系可以有多个答案，方向由查询选择。

## 函数与关系的比较

最简单的例子来自代数。多项式 $y = p(x)$ 是函数；多项式的零点集 $\{z : r(z) = 0\}$ 是关系（代数簇）。每个多项式的图像都是这样的集合，但圆也是，而圆不是任何函数的图像。

| 方面 | 函数：求值 | 关系：查询 |
|---|---|---|
| **学习什么** | $f_\theta : X \to Y$ | 联合空间 $Z$ 上的残差或能量；其零点或极小点即该关系 |
| **方向** | 构建模型时固定 | 每次查询时选择，以因子所允许的为限 |
| **推断** | 对 $f_\theta$ 求值 | 求解：求根、极小化或消息传递；线性高斯因子有闭式解 |
| **答案** | 恰好一个 | 没有、一个或多个；求解器从每个起点找到一个，而极小化能量即使在关系无解处也会返回答案 |
| **反向传播** | 反向模式自动微分 | 隐函数定理：每个答案一次伴随线性求解；在两个答案相遇处失效 |
| **能逼近什么** | 紧集上的连续函数 | 若关系是紧的，可由一个网络取小值的集合逼近关系本身；只有当答案连续变化或条件良好时，才能对查询一致地逼近答案（[关系](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Uniform-Approximation-of-Compact-Relations)、[扩散](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Universal-Approximation-for-Implicit-Diffusion-Learners)；我们自己的证明，未经同行评审） |
| **损失** | $\lVert f_\theta(x) - y\rVert^2$ | 仅在数据上取 $\lVert r_\theta(z)\rVert^2$ 是不够的，因为 $r_\theta = 0$ 使它处处为零；必须有第二项来防止这一点：归一化项（自由能）、去噪（扩散）或与其他点的对比 |
| **不确定性** | 不包含 | 每个变量一个信念：线性高斯树上精确，其余为近似 |
| **查询成本** | 一次求值 | 通常需多次求值与线性求解 |
| **接线方式** | 有向无环图，依次求值 | 任意图；消息传递在树上精确，在有环图上近似 |

2026 年 12 月之前，本页是一张更简单的表：多项式对代数簇，即本项目最初的直觉。[The Table Revisited](https://mathstruct.org/Lenticulum.jl/Foundations/The-Table-Revisited) 保留了它，并说明其中的问题。

## 工作原理

1. **关系是学习到的残差的零点集**，$R_\theta = \{z \in Z : r_\theta(z) = 0\}$。
2. **查询选择一个极性**：它把 $Z$ 的坐标划分为输入 $X$、输出 $Y$ 和潜变量 $U$，并为每个坐标配一个精度（∞ = 硬输入，0 = 自由输出，介于两者之间 = 软证据）。
3. **推断就是求根**：在输入被钳制的条件下对残差求根，与深度平衡模型的求值方式相同。
4. **反向传播就是隐函数定理**：一次伴随线性求解给出参数、输入和精度的梯度。不做任何展开（unrolling）。

本库围绕三种用途构建：

| 路径 | 你能得到什么 | 包 |
|---|---|---|
| **A. 高斯因子图** | 线性高斯图上的精确平滑与状态估计、在 `Float32` 下仍保持精度的并行 Kalman 平滑器、经线性化的非线性量测与轨迹、自由能及其梯度（如同本项目的灵感来源 [GTSAM](https://gtsam.org/)，但因子可以学习） | `LenticulumCore`, `Mycelium`, `Lenticulum` |
| **B. 关系学习器** | 通过求根可在任意方向查询的扩散模型，带伴随反向传播、Laplace 信念与条件采样；可组合多个学习到的关系，求它们同时成立之处 | `VariationalDiffusion` |
| **C. 结构与体制** | 切换因子与体制因子、层级模型、期望最大化、结构搜索、以隐式微分拟合超参数 | `Lenticulum`, `Mycelium`, `MyceliumLearning` |

另有三个包不在三条路径上，受到的关注较少：深度平衡模型与神经 ODE（`ImplicitLayers`）、精确离散环面模型（`AlgebraicFactors`）、隐式生成模型（`AdversarialFactors`）。它们与其他包一样接受测试，其中 `ImplicitLayers` 仅在它或它所依赖的包变动时测试（[重构记录](vault/Project/Refactor%202026-11.md)）。

## 一个最小示例

```julia
using VariationalDiffusion, LuxCore, Random
sched = VPSDE()
θ = range(0, 2π; length = 49)[1:48]
circle = NoisePredictor(GaussianMixtureEps(sched, vcat(cos.(θ)', sin.(θ)'); s = 0.05), sched)
ps, st = LuxCore.setup(Xoshiro(0), circle)            # 单位圆的扩散模型
m = ImplicitDiffusion(circle, field_nodes(Xoshiro(1), 2; samples = 8))

up, _ = implicit_infer(m, [0.6,  0.5], [Inf, 0.0], ps, st)   # x 被钳制（∞），y 自由（0）
dn, _ = implicit_infer(m, [0.6, -0.5], [Inf, 0.0], ps, st)   # 同一查询，换个起点
up.z[2], dn.z[2]                                              # ≈ (0.77, -0.78)：两个分支
```

这里使用圆的闭式模型，使示例无需训练。`implicit_pullback` 对答案微分，而"通过关系自身的推断来训练关系"（从圆学出一条抛物线）则在 vault 中有完整推演。

## 接下来去哪里

| 你是谁 | 从这里开始 |
|---|---|
| **通过运行代码来学习** | [教程](https://mathstruct.org/Lenticulum.jl/api/dev/tutorials/01_circle/)（也有 Jupyter 笔记本）：圆、训练出的 MLP、机械臂、ProxDM、对称性与物理定律之别、以能量参数化的扩散模型、从粒子轨迹得到力的定律、GTSAM 式定位、网络必须战胜的核方法基线、分别训练的模型的交、切换混合 |
| **来自机器学习** | [Implicit Diffusion Learners](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Implicit-Diffusion-Learners) → [Backpropagation through Implicit Inference](https://mathstruct.org/Lenticulum.jl/Relation-Learners/Backpropagation-through-Implicit-Inference) |
| **来自统计学 / 机器人学** | [定位教程](https://mathstruct.org/Lenticulum.jl/api/dev/tutorials/08_localization/) → [The Linear Gaussian Chain](https://mathstruct.org/Lenticulum.jl/Gaussian-Graphs/The-Linear-Gaussian-Chain) → [Bethe Free Energy](https://mathstruct.org/Lenticulum.jl/Gaussian-Graphs/Bethe-Free-Energy) |
| **来自范畴论** | [Factors are Parameterized Statistical Games](https://mathstruct.org/Lenticulum.jl/Foundations/Factors-are-Parameterized-Statistical-Games)，背景见 [CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/)（Track E） |
| **找 API** | [API 文档](https://mathstruct.org/Lenticulum.jl/api/dev/) |

**理论 vault**（[网站](https://mathstruct.org/Lenticulum.jl/)；也可以用 [Obsidian](https://obsidian.md) 打开本仓库，从 `vault/Start Here.md` 开始）收录了推导、论文、设计决策、尚不奏效的清单，以及[功能待办](https://mathstruct.org/Lenticulum.jl/Project/Feature-Backlog/Feature-Backlog)。其中许多定理也在 [`lean/`](lean) 中用 Lean 4 与 Mathlib 证明，对应关系见[这篇笔记](https://mathstruct.org/Lenticulum.jl/Design/Formal-Verification-in-Lean)。Lean 检验的是数学，而非 Julia 代码。

**参考文献。** 教程、笔记和 vault 中引用的每一份文献（近 300 篇论文、书籍与软件包）都在一个 BibTeX 文件里：[`docs/src/refs.bib`](docs/src/refs.bib)。它渲染为文档的 [References](https://mathstruct.org/Lenticulum.jl/api/dev/references/) 页面和 vault 的 [Bibliography](https://mathstruct.org/Lenticulum.jl/Bibliography)，也是 [`CITATION.cff`](CITATION.cff) 的参考文献列表。引用 Lenticulum 本身，请用 Zenodo DOI [10.5281/zenodo.23314723](https://doi.org/10.5281/zenodo.23314723)。

**一个图形化编辑器。** [Moonkale](https://github.com/MathStruct/Moonkale) 是一个用 Rust 编写的姊妹项目（桌面、Web 与 Android），是面向图的代码与笔记编辑器。它的目标之一是把 Lenticulum、Lux.jl、ModelingToolkit.jl 与 RxInfer.jl 的因子图当作"始终是图、而不是变成代码"的图来编辑（[计划](https://mathstruct.github.io/Moonkale/architecture/Julia-and-Lenticulum)）。它是个原型；vault 已经可以在其中以图的形式浏览。

## 仓库里有什么

`lib/` 下的六个包构成三条路径。它们需要的是 **LuxCore**，而非 Lux、Zygote 或 Optimisers，因此任何 Lux 模型都能包装成因子而不引入这些依赖。自动微分与 Reactant 编译通过包扩展（package extension）按需进入，取决于你加载哪个后端。

| 包 | 给你什么 |
|---|---|
| `ImplicitSolvers` | 其他包共用的**求解器**：求根、线性方程组、隐式伴随 |
| `LenticulumCore` | **因子**是什么：通道、极性、能量；**信念**类型（高斯、范畴、混合、Dirac、样本），可转换为 RxInfer 的对应类型 |
| `Mycelium` | **推断**：图、消息、调度、平板（plates）、簇节点、图的批处理、Kalman 与轨迹平滑器、自由能 |
| `MyceliumLearning` | 图上的**学习**：自由能梯度、期望最大化、优化器步、超参数、结构搜索、学习能量的损失 |
| `Lenticulum` | **因子**：线性高斯、非线性、线性约束、切换与体制因子、似然；它们的闭式 M 步 |
| `VariationalDiffusion` | 作为关系的**扩散模型**：VP-SDE、带伴随反向传播的隐式推断、Laplace 与混合答案、关系的乘积、条件采样、RED-Diff、ProxDM |

`lib/` 下还有 `ImplicitLayers`、`AdversarialFactors` 与 `AlgebraicFactors`；`vault/` 是理论笔记；`lean/` 是形式化证明；`docs/` 是 API 页面与教程；`bench/` 是基准测试；`gpu/` 是在 NVIDIA GPU 上的测试。

## 它与你已知的东西的关系

- **Lux.jl。** Lenticulum 构建在 LuxCore 之上，可以使用任何 Lux 模型。一个 Lux 层是固定的前向/反向对。Lenticulum 的因子只有在查询选定其输入之后才成为这样的对，而且它的反向传播可以是一个后验分布而非梯度。
- **深度平衡模型 / 隐式层。** 相同的推断（求根）和相同的反向传播（隐函数定理）。区别在于方向不固定，且因子携带具有概率解释的能量。
- **基于扩散的逆问题**（RED-Diff、DPS）。它们是关系单一方向的推断方法。Lenticulum 使其确定性版本可微，从而关系可以*通过自身的推断被训练*。
- **GTSAM / 因子图 SLAM。** 相同的图与消息传递，推广到可学习的、非高斯的因子。目前精确的结果在线性高斯片段上。
- **范畴论。** 一个因子是 AutoBayes 意义下的参数化统计博弈（parameterized statistical game），且在选定极性后是一个透镜（lens）；背景见 CT-ML wiki。使用本代码不需要其中任何内容。

## 使用

收录于 [MathStruct registry](https://github.com/MathStruct/Registry)，与 General 并列：

```julia
using Pkg
Pkg.Registry.add(RegistrySpec(url = "https://github.com/MathStruct/Registry.git"))   # 一次性
Pkg.add("Lenticulum")             # 路径 A 与 C
Pkg.add("VariationalDiffusion")   # 路径 B
```

已注册的版本是快照（最近一次为 2026 年 12 月 29 日）；本页描述的内容可能比它更新。要最新的代码，请用克隆，并一次加入所有包，因为它们相互依赖：

```julia
lib = "/path/to/Lenticulum.jl/lib"
Pkg.develop([PackageSpec(path = joinpath(lib, p * ".jl")) for p in
    ("ImplicitSolvers", "LenticulumCore", "Mycelium", "MyceliumLearning", "Lenticulum", "VariationalDiffusion")])
```

逐个包运行测试：

```sh
julia --project=lib/Lenticulum.jl              -e 'using Pkg; Pkg.test()'
julia --project=lib/VariationalDiffusion.jl    -e 'using Pkg; Pkg.test()'
# …… lib/ 下的其他包同理
```

Lenticulum 的测试套件约需半小时；`LENTICULUM_SLOW_TESTS=true` 会加上其慢速部分。Mycelium、MyceliumLearning 与 ImplicitLayers 的设备测试（基于 JLArrays，无需 GPU）仅在设置了 `LENTICULUM_DEVICE_TESTS=true` 时运行。`julia --project=gpu gpu/runtests.jl` 在 CUDA 上运行设备测试；CI 中没有 GPU。

文档、API 与 vault 一起构建：

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl          # 运行教程并构建网站，输出到 docs/vault-build/
docs/site/build.sh --serve                 # 不运行教程，实时预览（Node ≥ 22.18）
```

## 状态与局限

这是一个原型。凡是精确的都对照闭式解测试过：随机线性高斯树对照稠密联合求解、切换链对照枚举、扩散场对照高斯混合的分数。已知局限：

- 在有环图上，消息传递可能不收敛，其答案是近似的（[Loopy Message Passing](https://mathstruct.org/Lenticulum.jl/Gaussian-Graphs/Loopy-Message-Passing)）；
- 默认情况下，进入高斯或约束因子的混合消息被塌缩为其矩，因此带切换的树只有在每个切换与它触及的变量同在一个簇节点中时才是精确的；
- 一次扫描的时间随图的大小线性增长，但用 Zygote 对许多独立参数化的因子求梯度时，编译很慢（961 个因子约一分钟，`bench/zygote_scaling.jl`）；
- 隐式学习器恢复的是平滑密度的脊，而非数据的支撑集，且每个查询都返回一个根，无论是否在关系上（校准基准见 `lib/VariationalDiffusion.jl/examples/calibration.md`）；
- 点推断返回多值关系的一个分支；`implicit_roots` 与 `implicit_mixture` 收集多个分支，`implicit_sample` 抽取样本：默认用替换法，是近似的；设 `twisted = true` 则用加权粒子。

学习到的网络按设计就是小的（一个因子的联合空间只有少数几个坐标）；`lib/VariationalDiffusion.jl/examples/circle_mlp.jl` 训练了一个网络、通过其自身推断查询并求微分，且按模型选择 AD 后端（Zygote、Enzyme、ForwardDiff、Mooncake 或 Reactant）。vault 的 *Related Julia Projects* 说明了当你只需要本库所组合的能力之一时，应改用什么。

## 贡献

欢迎各种形式的贡献：代码、笔记、推导、评审，以及在 vault 页面上的讨论。贡献署名如何处理（社区致谢、Zenodo 贡献者与创建者、CRediT 角色）见
[CONTRIBUTING.md](https://github.com/MathStruct/Lenticulum.jl/blob/master/CONTRIBUTING.md)。
