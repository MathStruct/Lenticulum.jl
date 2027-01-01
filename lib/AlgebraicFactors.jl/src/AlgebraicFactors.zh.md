#implementation

> `AlgebraicFactors` 以精确的有限环面势开始代数族。它提供离散消息、能量与熵、矩拟合与模型
> 检验、Grassmann 参数几何与带收缩的更新、以及前向 Plücker
> 传输。多项式基表、残差与完整数据拟合已实现；
> 单分支高斯消息与可选的方阵系统同伦混合已实现。

> 来源：[[L-SPEC-004 Algebraic Factors Toric and Grassmannian]] §0、§1.1–§1.7、§2.1–§2.3、§3(a,b)、§4 与 §5 的原始实现；代码：`AlgebraicFactors.jl`、`toric.jl`、`fit.jl`、`grassmann.jl`、`plucker.jl`、`veronese.jl`、`polynomial.jl`、`polyfit.jl`、`../test/runtests.jl`、`../test/polynomial.jl`、`homotopy.jl`、`../ext/AlgebraicFactorsHomotopyContinuationExt.jl`、`../test/homotopy.jl`。
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

该模块依赖 `LenticulumCore`、`Mycelium`、`LinearAlgebra`、`LuxCore` 与
`Random`。后两者实现仓库的参数/状态接口；它们不添加
任何推断算法。Newton 与二值特征 IPF 只用 LinearAlgebra；没有
外部优化器、LP 求解器、AD 后端或流形包。

`ToricFactor` 提供有限势。`independence` 与 `hierarchical` 返回整数设计
矩阵，让调用者在构造因子之前检查统计量。[[toric]]
记录状态排序、标签规则与自由能记账。[[fit]] 描述
`fit_mle`、`inmodel` 与 `binomial_residuals`，它们独立的闭式检查，
以及分开的矩收敛与 MLE 存在状态。

包测试环境沿用 `AdversarialFactors` 的工作区布局。测试通过直接消息路径纳入
仓库的 `lib/LenticulumCore.jl/test/support/factor_conformance.jl`，为测试因子的每个受支持极性
配独立的 site 与合并后验夹具。CI
矩阵与 API 文档把本包与顶层 `Lenticulum`
包分开列出。

主要的集成困难是外site与后验之间的差别：图消息排除目标先验，而汇聚把它乘回去。
core 的透镜契约还要求联合隐后验，这些边际 site 不暴露；一致性
检查器为直接消息因子设了单独的路径，
默认保留既有的透镜检查。另一个是熵计数：Mycelium 已经
提供变量修正。
两个操作都不属于发出的 site 本身。

[[grassmann]] 描述 `Grassmann`、`project_tangent`、`retract`、`ispoint` 与
`Retracted`。后者包装 Mycelium 的梯度下降与动量而不
改变其状态布局或递推。投影与 QR 只用
LinearAlgebra；采样用 Random。几何测试把已知特征平面上的迹目标
的下降做比较，并让同样的迭代穿过
`OptimiserFactor`。不需要 Mycelium 的改动或新依赖。

[[plucker]] 记录坐标顺序、稀疏关系表与前向
`PluckerFactor`。Dirac 与配对粒子的传输精确。独立的高斯
输入给出精确的矩与输出律的高斯近似。
`plucker_moments` 暴露奇异协方差；消息拒绝它们，除非调用者
显式要求协方差抖动，因为 core 的信念类型需要正定的
协方差。条件 Dirac 输入的博弈量为标量零；公共检查器
在该前向点博弈上运行其直接消息路径（2026-10-26）。不提供组装透镜、
逆纤维信念或分布熵。其他测试检查直接
消息与一个 Mycelium DAG。Klein 测试现在在两个多项式基下使用真实的零空间拟合 API。


§2.3 的 `Sampson gauge obligation (§2.3)` 测试使用一个**仅测试用的**双方程
残差 `r = Θ*v(z)`，配两个变量的六个次数不超过二的单项式。
它把精确 Jacobian 对照 core 的有限差分默认值，并检查 Sampson
能量在良态可逆行变换与 QR 行正交化下的不变性
（`rtol=1e-10`）。行变换测试使用种子 `2307`、20 个随机点、阻尼
`λ=0, 0.3`，以及恒等/各向异性数据协方差。规范相容的阻尼 `Θ*Θ'` 在一个构造出的秩零
Jacobian 处保持不变性，而零阻尼会抛出异常。`λ=0.3` 的默认恒等阻尼与普通
`SquaredNorm()` 都在某些测试点上使能量改变超过 `1e-3`。
[[energy]] 推导协方差律，并记录数值 SPD 阈值、
局部化与冻结的 Gauss–Newton 度量。那个原始测试与 §3(a) 的真实多项式因子测试并存。
多项式单分支消息（§3b）与可选的同伦混合（§4）已实现；见 [[homotopy]]。

未实现：一般的 MLE 存在认证、Markov 基计算、
参数同伦、正维数的多项式求解或逆 Plücker 纤维。


`ExponentTable`、`veronese`、`veronese_jacobian` 与 `basis_change` 实现
单项式与 Chebyshev 表（[[veronese]]）。排序是次数递增，
然后是指数字典序递降。没有隐式的数据缩放；
Chebyshev 面向 [-1,1] 但不强制。次数精确的 Chebyshev
乘积不必齐次；不兼容的方阵基转换抛出异常。

`PolynomialFactor(dims,tab,k;Σ=I,λ=0,iterations=1)` 初始化带种子的 Grassmann 行与空
状态。原始能量接受命名通道在 x/y 之间拆分的值。Sampson
标量化下把所有值按 dims 顺序打包进 y=z，配 x=nothing、wrt=:y。
精确的 Jacobian 对**所有**数据坐标是 ΘDv。每通道一种极性产生单分支高斯 site；
`likelihood_message` 与 `factor_message` 共用同一例程，`invert` 与腔
合并一次。要求正常的高斯/Dirac 观测输入；
目标从腔均值（或零）出发。迭代在每步冻结
A=JΣJᵀ+JₒCᵢₙJₒᵀ+λΘΘᵀ 对后验重线性化。目标秩亏保留一个
反常的信息形式 site；奇异的 A 抛出异常。不提供博弈自由能或
熵（LP-009），因此完整的一致性检查器不适用。
实际的线性约束是每个极性的一次 oracle。
圆、秩一纤维与三通道图有独立的目标检查。
ΘΘ′ 阻尼保持行规范不变性；无阻尼的能量
在多项式基转换下也不变，而系数恒等的
阻尼依赖于基。见实现笔记 `polynomial.md`。

`fit_nullspace(tab,X,k;rtol=1e-12)` 接受按列的 N×n 个点，报告 Θ、
全部 m 个奇异值、numerical_rank、nullity 与阈值。不做居中、
归一化或列缩放。`fit_sampson` 最小化求和的
半平方 Sampson 代价，配完整的解析梯度、水平投影、
QR 收缩与可交换的 `AbstractSampsonMethod` 实例。`RiemannianGradient()`
是 Armijo 下降；`FNS()` 是修正过的已发表的单方程更新；
默认的 `RiemannianTrustRegion()` 用截断 CG 与精确的 Riemann
Hessian，包括 Grassmann 曲率项。
`:riemannian`、`:fns` 与 `:trust_region` 是默认实例的别名。实现
`AlgebraicFactors.sampson_solve(method, problem::SampsonProblem, Θ0;tol,maxiter)`
即可插入一个方法：`problem.manifold`、`problem.cost_gradient(Θ)`（欧几里得
梯度）、`problem.hessian_vector(Θ,ξ)`、`project_tangent` 与 `retract` 提供
目标与几何。所有方法在水平 Frobenius 梯度范数处停止，
并返回 Θ,cost,gradient_norm,converged,iterations。RTR 额外报告
hessian_products；其迭代计数包括被拒绝的尝试。带种子的
椭圆与含噪 k=2 测试在四次 RTR 迭代内达到 tol=1e-7；[[polyfit]]
记录方法对比及其限制。奇异协方差带
点索引抛出异常；显式的 λ 添加 λΘΘ′。不声称全局最优性。
实现笔记 `polyfit.md` 推导梯度，并记录带种子的
Klein/二次曲线/双方程检查及其数值结果。

## 设备数组（Q7）

Adapt 是环面与多项式模型的直接依赖。共享的设备矩阵
与元素类型套件练习同样的因子夹具。
