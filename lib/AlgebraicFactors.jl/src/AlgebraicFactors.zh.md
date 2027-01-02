#implementation

> `AlgebraicFactors` 从精确的有限环面势开始，构建代数族。它提供离散消息、能量与熵、矩拟合与模型检验、Grassmann 参数几何与带收缩的更新，以及前向 Plücker
> 传输。多项式基表、残差与完整数据拟合已实现；单分支高斯消息与可选的方阵系统同伦混合已实现。

> 来源：[[L-SPEC-004 Algebraic Factors Toric and Grassmannian]] §0、§1.1–§1.7、§2.1–§2.3、§3(a,b)、§4 与 §5 的原始实现；代码：`AlgebraicFactors.jl`、`toric.jl`、`fit.jl`、`grassmann.jl`、`plucker.jl`、`veronese.jl`、`polynomial.jl`、`polyfit.jl`、`../test/runtests.jl`、`../test/polynomial.jl`、`homotopy.jl`、`../ext/AlgebraicFactorsHomotopyContinuationExt.jl`、`../test/homotopy.jl`。
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

该模块依赖 `LenticulumCore`、`Mycelium`、`LinearAlgebra`、`LuxCore` 与
`Random`。后两者实现仓库的参数/状态接口；它们不添加任何推断算法。Newton 与二值特征 IPF 只用 LinearAlgebra；没有外部优化器、LP 求解器、AD 后端或流形包。

`ToricFactor` 提供有限势。`independence` 与 `hierarchical` 返回整数设计矩阵，让调用者在构造因子之前检查统计量。[[toric]]
记录状态排序、标签规则与自由能记账。[[fit]] 描述
`fit_mle`、`inmodel` 与 `binomial_residuals`，它们各自独立的闭式检查，以及分开的矩收敛与 MLE 存在状态。

包测试环境沿用 `AdversarialFactors` 的工作区布局。测试通过直接消息路径纳入仓库的 `lib/LenticulumCore.jl/test/support/factor_conformance.jl`，并为测试因子的每个受支持极性提供独立的站点夹具和合并后验夹具。CI
矩阵与 API 文档把本包与顶层 `Lenticulum`
包分开列出。

主要的集成困难是外在站点与后验之间的差别：图消息排除目标先验，而汇聚把它乘回去。
核心透镜契约还要求联合隐后验，但这些边际站点并不对外暴露它；一致性检查器为直接消息因子设了单独的路径，默认保留既有的透镜检查。另一个困难是熵计数：Mycelium 已经提供变量修正。这两项操作都不应放在发出站点的内部。

[[grassmann]] 描述 `Grassmann`、`project_tangent`、`retract`、`ispoint` 与
`Retracted`。后者包装 Mycelium 的梯度下降与动量而不改变其状态布局或递推。投影与 QR 只用
LinearAlgebra；采样用 Random。几何测试将迹目标上的下降与已知特征平面对照，并让相同的迭代通过
`OptimiserFactor` 运行。不需要 Mycelium 的改动或新依赖。

[[plucker]] 记录坐标顺序、稀疏关系表与前向
`PluckerFactor`。Dirac 和配对粒子的传输是精确的。独立的高斯输入给出精确的矩与输出律的高斯近似。
`plucker_moments` 暴露奇异协方差；消息拒绝它们，除非调用者显式要求协方差抖动，因为核心信念类型要求协方差正定。条件 Dirac 输入下的博弈量为标量零；公共检查器在该前向点博弈上运行直接消息路径（2026-10-26）。不提供组装透镜、逆纤维信念或分布熵。其他测试检查直接消息与一个 Mycelium DAG。Klein 测试现在在两个多项式基下使用实际的零空间拟合 API。


§2.3 的 `Sampson gauge obligation (§2.3)` 测试使用一个**仅测试用的**双方程残差 `r = Θ*v(z)`，其中包含两个变量的六个次数不超过二的单项式。它将精确 Jacobian 与核心的有限差分默认值对照，并检查 Sampson
能量在条件良好的可逆行变换与 QR 行正交化下的不变性（`rtol=1e-10`）。行变换测试使用种子 `2307`、20 个随机点、阻尼
`λ=0, 0.3`，以及恒等/各向异性数据协方差。规范相容的阻尼 `Θ*Θ'` 在一个构造出的秩零
Jacobian 处保持不变性，而零阻尼会抛出异常。`λ=0.3` 的默认恒等阻尼与普通
`SquaredNorm()` 都在某些测试点上使能量改变超过 `1e-3`。
[[energy]] 推导协方差律，并记录数值 SPD 阈值、局部化与冻结的 Gauss–Newton 度量。该原始测试仍与 §3(a) 的实际多项式因子测试一起保留。多项式单分支消息（§3b）与可选的同伦混合（§4）已实现；见 [[homotopy]]。

未实现：一般的 MLE 存在认证、Markov 基计算、参数同伦、正维数的多项式求解或逆 Plücker 纤维。


`ExponentTable`、`veronese`、`veronese_jacobian` 与 `basis_change` 实现单项式与 Chebyshev 表（[[veronese]]）。先按次数递增，再按指数的字典序递降排列。没有隐式的数据缩放；
Chebyshev 适用于 [-1,1]，但不强制执行。次数精确的 Chebyshev
乘积不必齐次；不兼容的方阵基转换抛出异常。

`PolynomialFactor(dims,tab,k;Σ=I,λ=0,iterations=1)` 初始化带种子的 Grassmann 行与空状态。原始能量接受按命名通道拆分到 x/y 的值。Sampson
标量化时，所有值按 dims 顺序打包进 y=z，并设置 x=nothing、wrt=:y。精确的 Jacobian 对**所有**数据坐标都给出 ΘDv。每通道一种极性产生单分支高斯站点；
`likelihood_message` 与 `factor_message` 共用同一例程，`invert` 与腔执行一次池化。要求正常的高斯/Dirac 观测输入；目标从腔均值（或零）出发。每次迭代都重新线性化后验，并在该步中冻结
A=JΣJᵀ+JₒCᵢₙJₒᵀ+λΘΘᵀ。目标秩亏时保留一个非正常的信息形式站点；奇异的 A 抛出异常。不提供博弈自由能或熵（LP-009），因此完整的一致性检查器不适用。实际的线性约束由每种极性下的一次 oracle 给出。圆、秩一纤维与三通道图有独立的目标检查。
ΘΘ′ 阻尼保持行规范不变性；无阻尼的能量在多项式基转换下也不变，而系数空间中的恒等阻尼依赖于基。见实现笔记 `polynomial.md`。

`fit_nullspace(tab,X,k;rtol=1e-12)` 接受 N×n 矩阵，每列是一个点，报告 Θ、全部 m 个奇异值、numerical_rank、nullity 与阈值。不做居中、归一化或列缩放。`fit_sampson` 最小化 Sampson 代价的半平方和，并使用完整的解析梯度、水平投影、
QR 收缩与可互换的 `AbstractSampsonMethod` 实例。`RiemannianGradient()`
采用 Armijo 下降；`FNS()` 是修正过的已发表的单方程更新；默认的 `RiemannianTrustRegion()` 用截断 CG 与精确的 Riemann
Hessian，包括 Grassmann 曲率项。
`:riemannian`、`:fns` 与 `:trust_region` 是默认实例的别名。实现
`AlgebraicFactors.sampson_solve(method, problem::SampsonProblem, Θ0;tol,maxiter)`
即可插入一个方法：`problem.manifold`、`problem.cost_gradient(Θ)`（欧几里得梯度）、`problem.hessian_vector(Θ,ξ)`、`project_tangent` 与 `retract` 提供目标与几何。所有方法都在水平 Frobenius 梯度范数满足停止条件时停止，并返回 Θ,cost,gradient_norm,converged,iterations。RTR 额外报告
hessian_products；其迭代计数包括被拒绝的尝试。带种子的椭圆测试和含噪 k=2 测试都经过四次 RTR 迭代达到 tol=1e-7；[[polyfit]]
记录方法对比及其限制。奇异协方差会抛出异常，并给出点索引；显式指定 λ 会添加 λΘΘ′。不声称全局最优性。实现笔记 `polyfit.md` 推导梯度，并记录带种子的
Klein/二次曲线/双方程检查及其数值结果。

## 设备数组（Q7）

Adapt 是环面与多项式模型的直接依赖。共享设备矩阵运行的因子夹具与元素类型套件相同。
