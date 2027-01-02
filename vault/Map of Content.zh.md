---
title: 内容地图
aliases:
  - zh/内容地图
---

#overview

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> vault 的全部笔记，按本库围绕的三条路径分组，组内按阅读顺序排列。约定与布局见 [[Start Here]]。2026 年 11 月重构后代码的状态，以及哪些尚未评审：[[Refactor 2026-11]]。一般范畴论（Para、透镜、马尔可夫范畴、统计博弈）见 [CT-ML wiki](https://mathstruct.org/CategoryTheory-ML-Wiki/)。

**参考文献：** [[Bibliography]]，由 `docs/src/refs.bib` 生成。

## Foundations（基础）

因子是什么，不依赖任何族：通道、极性、能量、反演。

- [[Which Category Does a Learner Belong To]] —— 根据学习器接口支持的箭头与复合律对学习器分类
- [[Implicit Learners]] —— 三个模型族，以及多变量能量为何是它们奏效的关键
- [[Factors are Parameterized Statistical Games]] —— 定义 20 与 27：Lenticulum 因子满足的定义，以及实际优化的对象
- [[Channels and Polarity]] —— 调和 AutoBayes 的 X/⟦c⟧/Y 与 README 的 $P_{in} + P_{out} + P_{latent} = \mathrm{Id}$
- [[Inversions and Bayesian Lenses]] —— 定义 9–11：贝叶斯定律是链式法则，反演是自由选择
- [[Open Models and Latent Channels]] —— 定义 1–8：带显式潜空间的核，以及如何解除 DAG 限制
- [[Energies and Entropies]] —— vault 与代码用"能量"指至少七种不同的对象，用"熵"指五种，这些用法很容易混淆。
- [[Objectives and Owners in Statistical Games]] —— 参数块的控制方式如何改变解概念与求解器
- [[Universal Approximation by Switching Quadratics]] —— 凸叠加保留哪些性质，以及为何在紧集上具有共同曲率的切换就足够
- [[Morse-Bott Critical Manifolds]] —— 当整个流形都是驻点时的局部标准形与残差界限
- [[Invariant Relations and Equivariant Queries]] —— 证据的变换如何改变解集，以及何时不存在可用的点选择子
- [[Regular Branches Under Approximation]] —— 正则管上的根与导数稳定性
- [[Residual Measures and Branch Weights]] —— 等价约束何时诱导不同的分布
- [[Scalar and Multivariate Energy]] —— 属于我们而非论文的设计决定：两种能量，以及为多变量能量改写的链式法则
- [[AutoBayes Examples as Factor Graphs]] —— 附录 A，完整推演
- [[AutoBayes to Lenticulum]] —— 完整的论文 → Julia 命名词典
- [[Depth in Implicit Learning]] —— 是否存在"没有深度学习定理"？在线性高斯片段上存在，在其他情形不存在——这是 vault 已推导出的次数界限在 $d=1$ 时的特例；"深度即计算"和"深度即表达力"则是两回事
- [[Lux as a Parametric Lens]] —— 具体的 Lux.jl ↔ 透镜词典
- [[The Table Revisited]] —— README 中截至 2026-12-29 的表是一个说明性例子（多项式 → 代数簇，唯一使每一格都成为定理的一对），逐行解读。结论经得起检验；唯一真正的注意事项是损失行在没有对比项时会塌缩；"对称"指*非因果*；整张表是 AutoBayes 层的 $T\to0$ 极限
- [[Three Senses of Implicit]] —— "隐式"一词指三件独立的事：隐式似然、隐式计算、隐式关系。只有第三种含义能给你一个极性

## 路径 A：高斯因子图

线性高斯图上的精确推断：信念、消息、调度、Bethe 自由能，以及环上会发生什么变化。代码：`LenticulumCore`、`Mycelium`、`Lenticulum`（`gaussian.jl`、`nonlinear.jl`）。

- [[Factor Graphs]] —— 二部结构；两种无环性概念（`istree` 与 `isdag`）
- [[Everything is a Factor]] —— 数据、先验、损失与优化器都是图节点，这是评注 24 所要求的
- [[Beliefs]] —— 在一条边上流动的是什么：[[Trivial Belief]]、[[Dirac Belief]]、[[Gaussian Belief]]、[[Sample Belief]]、[[Categorical Belief]]、[[Mixture Belief]]，以及它们如何合并（`combine`）
- [[Belief Algebra]] —— 其余每种运算（加法、混合、逻辑、投影、回火）都表示为一个因子，其消息就是该运算；哪些已经存在，哪些缺失，应先构建哪个
- [[Exchanging Beliefs Between Frozen Models]] —— 从成对证据学习接口（F18）
- [[Gluing Models with a Shared Prior]] —— 两个具有共享变量的模型何时具有联合律，后验何时提供似然，以及为何环需要更多条件（V125）
- [[Messages are Inversions]] —— 因子 → 变量的消息是 $c'_\pi$；两条排除原理
- [[Polarity Resolution]] —— 目标 + 可用消息 → 一个 `Polarity`；两次合法性检查
- [[Schedules]] —— 各种调度；树上的精确性；按边方向剪枝
- [[The Linear Gaussian Chain]] —— 完整示例：GTSAM 的 `OdometryExample`，精确边缘分布对照联合信息矩阵，以及本库*不*做什么
- [[Bethe Free Energy]] —— 定理 23 推广到图；能量相加，熵得到一个计数修正
- [[Loopy Message Passing]] —— 离开树后什么会失效，以及单径（monodromy）问题
- [[Errors of Approximate Elimination]] —— 分别说明切断环路与合并消息的误差界限，以及收敛但错误的信念
- [[Implicit Differentiation Modulo Latent Symmetries]] —— 沿法向求解，并检验可观测梯度何时唯一
- [[Observable Derivatives at Constant Rank]] —— 在隐藏状态不唯一的情况下，可观测量的哪些导数仍然存在，以及它们在秩变化处如何失效（V129）
- [[Latent Variables and Identifiable Answers]] —— 奇异隐藏状态何时仍给出唯一答案与梯度
- [[Square-Root Factors and Gaussian Branches]] —— 训练坐标、条件高斯求解与分支证据
- [[Curvature of Soft Switches]] —— 一个小矩阵何时能证明负曲率与零曲率
- [[Compositional Inference and Optimisation]] —— 从接线推导求解器，检查其保证，并在冻结图中训练新因子（RQ-010 至 RQ-012）
- [[Composing Optimisers]] —— 阻尼、动量、Anderson、SQUAREM 与镜像映射都作为映射的修正子：不动点可以复合，收敛性不能，而线性化扫掠的谱能说明哪个修正子有用
- [[SLAM and Sensor Fusion]] —— 因子图的典型应用，也是本项目已有完整示例的一个（[[The Linear Gaussian Chain]]）。
- [[Acausal Composition is a Hypergraph Category]] —— 接线任意图（而非 DAG）需要多少结构；变量节点是 Frobenius 蜘蛛（spider），而反常（improper）高斯信念正是使其可行的原因
- [[Dynamic Graphs]] —— 图运行时增删因子（SLAM）；以 Bethe 自由能为判据；扩散因子的边即噪声水平
- [[Factor Graphs and Schemes]] —— 奇异证据、对偶数切向量与线性层（sheaf）一致性
- [[Unusual Wirings]] —— 输出接进权重，能量接进输入，权重与能量上的信念；风险度量作为标量化

信念类型，每条一个笔记：

- [[Trivial Belief]] —— `TrivialBelief()` 是不携带任何信息的信念：[[Beliefs|`combine`]] 的单位元。
- [[Dirac Belief]] —— `DiracBelief(x)` 是点质量 $\delta_x$：对某个值的确定性。
- [[Gaussian Belief]] —— `GaussianBelief(η, Λ)` 是典范（信息）形式的高斯，$\mathcal N^{-1}(\eta, \Lambda) \propto \exp(-\tfrac12 x^\top\Lambda x + \eta^\top x)$，精度 $\Lambda = \Sigma^{-1}$。
- [[Categorical Belief]] —— `CategoricalBelief(p)` 是有限状态集上的分布：一个概率向量，以对数概率存储。
- [[Mixture Belief]] —— `MixtureBelief(components, weights)` 是同类信念的加权和 ``\sum_k w_k\,b_k``。
- [[Sample Belief]] —— `SampleBelief(samples, weights)` 用加权粒子表示分布：在没有闭式时的通用后备表示，也是采样器的自然输出。

## 路径 B：关系学习器

作为关系的扩散模型：残差场、以求根做推断、伴随、学习器能表达什么，以及哪些方法仍然不可行。代码：`VariationalDiffusion`。

- [[The VP-SDE]] —— 实现于 `lib/VariationalDiffusion.jl/src/schedule.jl`；见 [[schedule]]。
- [[The Diffusion Family]] —— 三个 [[Implicit Learners]] 族中第三族的入口，仿照 [[Algebraic Implicit Learners]] 对第一族的展开方式完整推演。
- [[Implicit Diffusion Learners]] —— [[ImplicitREDDiff]] 背后的完整推导。
- [[Inference Signatures]] —— 对隐式扩散学习器而言，"推断"不是单一的映射。
- [[Backpropagation through Implicit Inference]] —— 最初草图中的拉格朗日量，完整推演：隐式扩散学习器的状态方程、伴随方程与梯度。
- [[Deterministic Relaxation]] —— 去掉随机性的隐式扩散学习器。
- [[Universal Approximation Modulo Latent Symmetries]] —— 逼近紧致轨道集，并保持稳定的最小轨道
- [[Uniform Approximation of Compact Relations]] —— 单一子水平网络在不同极性下的图误差与每次查询的误差
- [[Local Clocks for Diffusion Factors]] —— 调度、共享端口上的噪声与顺序依赖
- [[Universal Approximation for Implicit Diffusion Learners]] —— 隐式扩散学习器能表达什么。
- [[The Diffusion Factor]] —— [[ImplicitREDDiff]] 的选择矩阵何时不再只是记号。
- [[The Implicit Diffusion Factor as a Statistical Game]] —— 隐式扩散学习器是不是一个[参数化统计博弈](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)？
- [[Composing Diffusion Factors]] —— 在同一组变量上学习得到的多个关系可以合并：将它们的场相加，相加后的答案就是同时满足所有这些关系的构型，例如
- [[Open Problems in Implicit Diffusion Learning]] —— 如实记录隐式扩散学习器问题的清单，分为两部分。
- [[MNIST in Both Directions]] —— （后续工作）（图像，标签）的一个模型：通过选择 ρ 实现分类、生成、补全并分类；它首先需要哪些接口
- [[Energy-Based Factor Graphs]] —— LeCun §6 就是没有信念的 `Mycelium`。min-sum 是 sum-product 的 $T\to0$ 极限，所以 `DiracBelief` 消息就是 min-sum 消息，而三个软件包"缺失的熵"正是 Bethe 形式的正确退化形式
- [[Energy-Based Learning]] —— 框架；为什么最初的表（[[README]]）就是这篇论文的表；损失泛函——Lenticulum 没有为这一概念预留位置；以及塌缩问题，`gaussian.jl` 已经以 `complexity` 为名防范了它
- [[ImplicitREDDiff]] —— 本项目的创始笔记。
- [[Kernel Methods for Implicit Learning]] —— 核方法能学习关系吗？
- [[Motivating Examples]] —— 概览，以及它们共有的六条性质
- [[ProxDM and Proximal Alternatives]] —— [[ImplicitREDDiff]] 结尾说：*"或者用 [ProxDM](https://arxiv.org/pdf/2507.08956) 得到一个近端算子。"* 本笔记就是这个替代方案是什么，以及整个基于扩散的逆问题族如何
- [[RED-Diff as a Statistical Game]] —— 实现于 `lib/VariationalDiffusion.jl/src/reddiff.jl`；见 [[reddiff]]。
- [[Energies on Embeddings]] —— 嵌入上的能量何时是数据上的密度：编码器的行列式，或参考分布
- [[Geometry and Mass of a Relation]] —— 关系上的零集、脊与质量：残差或能量改变时哪些性质保持不变，体积修正是什么，以及交叉处何时破坏这些性质
- [[Separate Support and Density]] —— 一个实验：残差用于表示关系所在，能量用于表示其质量；与同时用一个能量表示两者的方案相对照。
- [[Training Energy-Based Models]] —— Song & Kingma、Du & Mordatch。三种标准 EBM 训练方法中的两种已在这里以其他名称实现：得分匹配是 `VariationalDiffusion`，NCE 是 `AdversarialFactors.RatioFactor` —— 而噪声分布已知的 NCE 正是 [[messages]] §1 一直想要的 `belief_logdensity`
- [[Why Learned Relations Do Not Collapse]] —— 每个可学习因子族如何避免（或没能避免）学出一个处处成立的关系：数据通道中的归一化、`output` 选项、对数配分、比较；哪些已被防范，哪些没有（DEQ）

## 路径 C：结构与体制

切换与体制因子、层级模型、期望最大化与结构搜索。代码：`Lenticulum`（`constraint.jl`、`switching.jl`、`regime.jl`、`m_steps.jl`）、`Mycelium`（`cluster.jl`、`plates.jl`）、`MyceliumLearning`（`em.jl`）。

- [[Switching Constraint Factors]] —— 右端由离散结果选择的线性约束：脱离高斯类的最小因子，每个方向都有闭式；其复合恰好是有限混合；平均场消息
- [[Hierarchical Models]] —— 超先验就是共享变量上的又一个因子；部分池化对应两种极性；八校（eight schools）、随机斜率、交叉效应
- [[Finding a Factor Graph]] —— 探索、提议、拟合、修正；高斯结构搜索、图形 lasso，以及 Bethe + BIC 实测得到的局限
- [[The Regulariser and the Loss]] —— 另外两部分：正则项与推断器在一个联合分布和一个自由能之内；优化器与损失在其之外，只能在嵌套问题中学习，并附上各部分能够复合所需的三个条件
- [[The Inferencer and the Optimizer]] —— 设计笔记：建立在基图的消息与参数之上的元图。其中一半已经以 `OptimiserFactor` 和 `AmortisedInversion` 的形式存在；它无环，因为它是对单一目标的坐标下降；它就是分离原理——对线性高斯精确，在失效时沦为*探索*
- [[The Two-Part Diagram]] —— 共享的形状是接线，它是迹（trace）且已被解决。不同的是目标：单一目标函数（EM、VAE、主动推断、LQG）拟合 Bethe 自由能；极小极大（GAN）与一般双层优化（演员–评论家）则不是

## Design（设计）

跨路径的设计笔记。

- [[Backward Signatures]] —— 求解器、因子与图三个层面的反向传播：前向参数 + 前向结果 + 余切；在其上叠加 `rrule`（求解器已内置）；展开式与伴随式消息传递的对比
- [[Composing Stochastic Factors]] —— `experiment-qm` 分支上的实验表明：带来表达力的是接线，不是深度；扩散界限约束了切换链；学习需要精确块与平均场迭代
- [[Evidence Provenance in Composition]] —— 冻结模型会声明其消息的含义；比较这些声明能揭示哪些结论，哪些结论则无法揭示（I56）
- [[Extending Mycelium]] —— 计划：每条消息规则对应一个自由能、盘子、规则感知的调度、EP 与混合归约、聚类节点、结构编辑
- [[Formal Verification in Lean]] —— vault 中哪些定理已在 Lean 中证明（`lean/`），每项与对应笔记有何不同，以及这为何不能验证 Julia 代码
- [[Parallelism and Compilation]] —— *动态* SLAM 场景中的并行、GPU 与 XLA/MLIR。今天没有联合树也没有并行；一次扫掠的复杂度随因子数二次增长（已测量）；而"编译与动态"的张力在编译因子类型而非图之后自行消解
- [[Probabilistic Types]] —— "概率类型"指三种不同的东西。信念不是概率单子（合并运算并不具有单子运算的性质），但 $r_\theta \approx 0$ 是一个以能量为分级的类型判断——而分级所在的半环就是温度
- [[Related Julia Projects]] —— 本项目在 Julia 生态中的位置，以及何时改用别的东西。最接近的项目是 `RxInfer.jl`；`IncrementalInference.jl` 已用核密度 BP 解决了 `combine` 的缺口；Catlab 的 `oapply` 就是 vault 记录为缺失的"子图作为因子"操作
- [[RxInfer as a Backend]] —— 最接近的项目作为引擎：概率部分能得到的收益、换掉它会失去的五项内容，以及把学习到的关系作为 RxInfer 节点的连接方式
- [[Sharing Types with RxInfer]] —— （后续工作）把 ExponentialFamily 类型包装为信念而非转换；对手写非线性因子复用 RxInfer 的线性化与无迹变换代码（`NonlinearFactor` 现在两者都由它自己完成）
- [[The Structural Gap to ModelingToolkit]] —— 反方向的问题：MTK 有什么而 Lenticulum 没有？五个项目按顺序排列，其中两项无法通过添加实现
- [[The Type Discipline of a Factor Graph]] —— 因子图既非线性也非笛卡尔而是 Frobenius 的；把极性放进类型域已经抓到过一个真实缺陷；而五个分别记录的缺口原来是同一个类型问题
- [[Time as a Base]] —— 设计笔记：带时间维度的 MTK × Lenticulum 扩展会采取什么形式。是基变换，不是重新设计——变量携带轨迹，而轨迹上的信念*就是*一条链式因子图
- [[Why Julia]] —— 为什么不是 C++、Rust、PyTorch、JAX 或 Mojo：在 Julia 里普通代码*就是*已经编译且可微分的计算图，证据取自本仓库，成本也如实说明

## 项目记录

- [[Refactor 2026-11]] —— 重构后的布局，哪些已验证，哪些尚未评审
- [[Problem Log]] —— `LP-nnn`：尚未奏效且需要决策的内容，从 GitHub 议题到理论缺口，例如 [[LP-002 The Jacobian side is not implemented]]
- [[Decisions]] —— `L-ADR-nnnn`：选了什么、由谁选、有什么推论。其中有 [[L-ADR-0002 Energies are vectors, scalarised late]] 与 [[L-ADR-0003 Pointwise energy and free energy are separate levels]]
- [[Specifications]] —— `L-SPEC-nnn`：精确到可测试的契约，从 [[L-SPEC-001 The Factor Interface]] 开始
- [[Feature Backlog]] —— 每个待实现的功能，附其来源、动机与建议优先级
- [[Small Adversarial Cases for Relational Models]] —— RQ-001 至 RQ-009、T1 至 T13 的解析检查与可编辑模型
- [[Training over Queries]] —— 比较相同计算量下的联合训练与采样查询训练，并按罕见证据上的表现评分
- [[Observable Error Under Composition]] —— 分析每个因子略有误差时可观测量的增益，给出一种稀疏估计器，并解释接触方向上的坐标为何没有增益
- [[Rare Evidence and Shrinking Neighbourhoods]] —— 以小球邻域为条件作联合拟合：平滑偏差、模型误差、最佳速率与反例
- [[Research Questions]] —— 开放的数学问题（`RQ-nnn`）

## 实现笔记

每个源文件旁一条（`lib/*/src/*.md`）；每个包的概览笔记列出它们：
[[LenticulumCore]]、[[Mycelium]]、[[MyceliumLearning]]、[[Lenticulum]]、[[VariationalDiffusion]]；以及不在三条路径上的
[[ImplicitLayers]]、[[AdversarialFactors]]、[[AlgebraicFactors]]。

## Parked（停放）

这些笔记位于三条路径之外。评审覆盖情况见 [[LP-129 Review of the parked notes]]。软件包位于 `lib/`。

**代数族**

- [[Algebraic Implicit Learners]] —— 多项式表示、拟合与局部推断。
- [[Algebraic Statistics Bridge]] —— 条件独立性与拟合任意方程的局限。
- [[Algebraic versus Geometric Distance]] —— 推导。
- [[Backpropagation by the Implicit Function Theorem]] —— 推导。
- [[Branches and the Discriminant]] —— 解分支、判别式轨迹、单径与分支权重。
- [[Composition is Elimination]] —— 封闭性可能破坏结合律。
- [[Differential Algebra and DAE Factors]] —— 隐藏约束、伴随与参数可辨识性。
- [[Fitting is a Nullspace Problem]] —— 推导与实现。
- [[Grassmann Mixing and Plücker Coordinates]] —— Zhang（2025）用成对的词元状态张成的 2 维平面的特征（以 Plücker 坐标写出）取代自注意力。
- [[Inference as Root Finding]] —— 代数因子的前向传播。
- [[Open Problems in Algebraic Implicit Learning]] —— 如实记录问题的清单。
- [[Symbolic Implicit Learning]] —— 把关系 $r(z) = 0$ 学成一个公式：不是固定单项式的多项式，不是网络，而是搜索得到的短符号表达式。
- [[The Algebraic Factor as a Statistical Game]] —— 一个具有显式分支测度的拟议博弈。
- [[The Parameter is a Grassmannian]] —— **推导。** 代数因子的参数不是矩阵，而是一个 $k$ 维平面。
- [[The Veronese Parametrisation]] —— 让代数族可处理的唯一结构性事实：残差对参数是线性的。
- [[Toric Models as Factors]] —— 环面模型是充分统计量为整数向量的离散指数族：$p(x) \propto \theta^{a_x}$，参数中的单项式。
- [[Universal Approximation by Nash-Tognoli]] —— 嵌入逼近、超曲面次数界限与查询稳定性。
- [[Varieties Ideals and Real Nullstellensatz]] —— 所需的最少代数知识，以及在 $\mathbb{R}$ 上工作（我们必须如此）而破坏教科书复数图景的三处。

**平衡族**

- [[DEQ as a Relation]] —— 深度平衡模型由一个关系定义，却以函数的形式交付。
- [[NeuralODE as an Invertible Factor]] —— 连续 ODE 流在其解于两个方向都唯一之处可逆。
- [[The Equilibrium Family]] —— 不动点、流与不确定性。

**AdversarialFactors（对抗族）**

- [[GANs as Two Factors]] —— 能否用两个因子实现 GAN 的图？
- [[Implicit Generative Models]] —— 对抗族的入口，实现于 `lib/AdversarialFactors.jl`。

**应用**

- [[Climate and Dynamical Systems]] —— 数据同化就是换了词汇的因子图推断：状态空间极大，且有六十年的领先优势。
- [[Electrical Impedance Tomography]] —— 一个拟议的前向、反向与缺失数据基准。
- [[Energy Markets and Power Grids]] —— 物理与经济都是约束网络的领域，其标准方法本来就是换了名字的因子图。
- [[Language Models]] —— 乘积、混合与一致性诊断。
- [[Metabolomics and Proteomics]] —— 精确关系即化学计量，系统出了名欠定，因此后验能说出点估计在结构上无法说明的内容的领域。
- [[Molecular Dynamics]] —— 基于能量的解读不是类比的领域——力场本来*就是*图上局部能量项之和，即用化学语言写的 [[Energy-Based Factor Graphs]] §1。
- [[Trading and Financial Markets]] —— 残差即产品的领域。

**比较**

- [[Geometric Deep Learning and Physical Laws]] —— 几何深度学习将物理问题的**对称性**内置于网络。
- [[ModelingToolkit as an Acausal Relation]] —— 另一座桥：MTK 是最初的表（[[README]]）去掉概率后的隐式列；Willems 的行为；为什么 MTK 的关联图*就是*因子图，以及为什么 MTK 在求解而 Mycelium 在传播
- [[Prolog and Logic Programming]] —— "机器学习界的 Prolog"，如实评价。模式（mode）恰好就是极性；Prolog 是同一框架的*布尔*半环；差距只有一项——模式（schema）与基实例
