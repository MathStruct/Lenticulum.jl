# [AlgebraicFactors](@id algebraicfactors)

```@meta
CurrentModule = AlgebraicFactors
```

命名离散通道上的有限环面（toric）势，实现 L-SPEC-004 §0 与
§1.1–§1.7，外加 Grassmann 参数（§2.1–§2.2）与 Plücker 映射（§5）。
环面消息、能量与熵使用精确枚举；拟合使用
Newton 或二值特征 IPF。多项式表、残差与完整数据拟合（§3a）已实现。
单分支高斯消息与可选的方阵系统同伦混合已实现。Sampson 标量化来自
LenticulumCore，并且在真实的多项式因子上也做了检查。

```julia
using AlgebraicFactors, LenticulumCore, Mycelium, Random, LinearAlgebra

names, alphabets = (:a, :b), (2, 3)
A = independence(names, alphabets)   # 一个设计矩阵，不是因子
f = ToricFactor(names, alphabets, A)
ps, st = setup(Random.Xoshiro(1), f)
p = Polarity(a = Unobserved(), b = Observed())
site, st = factor_message(f, :a, p, (b = DiracBelief(2),), nothing, ps, st)
```

联合状态的排序是第一个变量最快，与 `CartesianIndices` 一致。
默认标签是 `1:alphabet`；自定义标签是唯一标签向量的元组。
Dirac 按实际标签匹配。无标签的分类量按位置处理；带标签的分类量
按标签匹配并重排。共享的图变量需要一致的典范标签
顺序，因为 Mycelium 按位置合并发出的分类消息。

`hierarchical` 为每个生成元构建一个边缘单元格指示块，以通道或
索引的元组命名。两个矩阵构建器都保留冗余统计量。参数是
`(η = …,)`，初始为零；因子保留冗余统计量。拟合返回
模常数 logits 与零空间方向的最小欧几里得范数代表。

`factor_message` 排除目标先验与目标输入。隐通道以
单位权重进入，该因子支持围绕单一目标的每个观测/隐组合。
这是一个直接消息因子：它不提供组装好的透镜、联合隐后验
或前向模型。公共一致性检查器通过其直接消息路径使用独立的 site 与合并后验
测试夹具。

`local_free_energy` 由传入的腔消息计算联合因子期望减联合熵
（`Mycelium.uses_cavity(f) == true`）。Mycelium 提供变量
熵的计数修正，并拒绝在读取腔的因子上使用 `Emitting()` 边，
包括 `PriorFactor`；当它们还必须发送消息时请用 `Bidirectional()`（LP-014）。
树回归检查两个先验边方向的精确边缘，以及 Bidirectional
先验下自由能对照 $-\log Z$；Emitting 先验的自由能抛出 `ArgumentError`。
设置 `normalised = true` 可得独立使用的博弈量：`free_energy(f, π, y, ps, st)`
与 `LenticulumCore.entropy(f, π, y, ps, st)`。先验信念与观测使用
不相交的 NamedTuple，或一个先验信念加上为其余每个通道命名的观测。

`fit_mle(f, counts; method = :newton, tol = 1e-10, maxiter = 1000)` 返回
`(η, p, converged, iterations, residual, existence)`。计数可以是联合状态向量
或尺寸为 `alphabets` 的数组。`p` 是向量；参数可用
`ps = (η = fit.η,)`。
Newton 通过对中心化 logits 做 SVD 消除规范；`:ipf` 要求 0/1 设计并
逐行循环。当目标矩为 0 或 1 时，IPF 用 -32 或 +32 的有限对数赔率
步长近似无穷端点更新。

`converged` 指矩残差的无穷范数至多为 `tol`。
`existence == :exists` 仅在每个计数都为正时认证一个普通 MLE。
否则，当中心化 logit 范数从零增长到至少 10 且
`length(p)*minimum(p) <= 1e-8` 时为 `:suspected_boundary`，或为 `:unknown`。边界状态
是启发式，不是不存在的证明；它可以与矩收敛同时出现。

`inmodel(f, p; atol = 1e-8)` 要求严格正的概率，并检验
增广行空间 `[1'; A]` 中对数概率的欧几里得最小二乘残差。
`binomial_residuals(f, p, moves)` 允许零概率，并在求值其
二项式之前检查所给的整数移动是否位于 `[1'; A]` 的精确核中。
不计算 Markov 基。两者都用
`atol=1e-12, rtol=1e-8` 检查概率归一化，与成员容差分开。

正的独立表与一条可分解链由两种方法对照其
闭式解检查；测试还覆盖任意的整数设计、
似然的有限差分、规范、空行的扩展 MLE 与独立性的
子式。实现笔记 `lib/AlgebraicFactors.jl/src/fit.md` 给出了
数值阈值与限制。

`Grassmann(k, m)` 用一个满足 `Θ * Θ' ≈ I` 的实 `k × m` 矩阵 `Θ` 表示行空间。
`project_tangent(M, Θ, G)` 返回其水平梯度，
`retract(M, Θ, Δ)` 用正对角的瘦 QR 对行做正交化，
`ispoint(M, Θ; atol=1e-8)` 检查该表示。收缩拒绝
非有限或数值秩亏的输入（见其 docstring）。

```julia
M = Grassmann(2, 6)
Θ = rand(Random.Xoshiro(2403), M)
r = Retracted(Momentum(0.04, 0.6), M)  # 也接受 GradientDescent
state = zero(Θ)                       # GradientDescent 时用 nothing
of = OptimiserFactor(:θ, r)
S = Diagonal([-2.0, -1.0, 1.0, 2.0, 3.0, 5.0]) # using LinearAlgebra
state, Θ = optimiser_step(of, state, Θ, 2Θ * S)
```

`Retracted` 保留 Mycelium 的动量递推 `s′ = γ*s - η*grad`，
并通过投影到新的水平空间搬运速度。
Mycelium 没有规则状态初始化器；如上手动初始化。因子消息
的发射读取 `(p=Θ, state=state)`。Nesterov 与其他规则被拒绝：
Nesterov 的前瞻会离开流形。几何测试检查一阶
下降，并把两个优化器对照一个已知的特征平面，用
`η=0.04` 跑 400 次迭代；它们在每一步都把因子驱动的更新与直接的 `rule_put`
对照。实现笔记 `lib/AlgebraicFactors.jl/src/grassmann.md`
记录了确切的问题、容差与限制。这里使用典范的
Grassmann 度量；不实现统计模型的 Fisher 度量。

`plucker(z,w)` 返回按字典序 `(i,j)`（`i<j`）排列的双向量，
其顺序由 `plucker_pairs(r)` 列出。`plucker_jacobian` 对
`vcat(z,w)` 求微分。`plucker_relations(r)` 返回稀疏的二次曲面记录，含递增的
四元组、单项式坐标-索引对与系数 `(1,-1,1)`；
`plucker_residuals(r,p)` 对其求值。

```julia
f = PluckerFactor(4)  # 名称默认为 (:z, :w, :p)
pol = only(supported_polarities(f))
site, st = factor_message(f, :p, pol,
    (z = DiracBelief([1.,2,3,4]), w = DiracBelief([5.,6,7,8])),
    nothing, NamedTuple(), NamedTuple())
# site.value == [-4,-8,-12,-4,-8,-4]
```

唯一的极性是观测两个输入并在 `p` 上发出；逆纤维不做
表示。参数与状态为空。Dirac 精确搬运；样本
信念按索引配对粒子，要求相等的正计数与匹配的
归一化权重（`rtol=1e-12, atol=0`）。第一个粒子云的权重保留。
Dirac 可以与粒子云并存。样本是列矩阵或向量的向量。

分开的正常高斯输入相互独立。其精确的输出均值与
协方差以矩匹配的 `GaussianBelief` 返回；双线性律
一般不是高斯的。`plucker_moments(μ,S,ν,T)` 暴露精确的矩，
包括奇异协方差（零输入协方差表示 Dirac）。
例如，非零固定输入下 Dirac/高斯输出的秩是 `r-1`。
Core 的高斯信念不能表示奇异协方差。默认该因子
拒绝它，用 `λmin <= n*eps(T)*λmax` 作为数值秩阈值；
它从不自动添加抖动。显式的 `covariance_jitter=δ > 0` 添加
绝对方差 `δ*I`，给出近似的协方差。实现
笔记 `lib/AlgebraicFactors.jl/src/plucker.md` 推导了公式，并解释
它与奇异精度的区别。

逐点映射能量为零。图局部自由能在点记账下为零，在下述精确标量高斯片段下为
输出熵的相反数。对两个输入上的命名 Dirac 观测，博弈自由能与熵为零，
与图能量一致。共享的直接消息检查器在 r=2 与 r=4 覆盖这唯一的前向点
极性，配独立的外积测试夹具与选项 1 的一致性。
没有组装好的透镜或逆纤维信念；分布熵仅限于下述
精确标量高斯片段。测试还练习了受支持的接口与
一个带两个高斯先验的 Mycelium DAG，并把矩与独立的
二阶矩展开和种子 Monte Carlo 对照。400 点的 Klein 二次曲面
测试现在在单项式与 Chebyshev 基下练习 `fit_nullspace`。

枚举的代价随字母尺寸乘积增长。本实现使用 CPU
数组，不对 GPU 或自动微分做任何保证。


§2.3 的 `Sampson gauge obligation (§2.3)` 测试使用一个**仅测试用的**双方程
残差 `r = Θ*v(z)`，配两个变量的六个次数不超过二的单项式。
它把精确 Jacobian 对照 core 的有限差分默认值，并检查 Sampson
能量在良态可逆行变换与 QR 行正交化下的不变性
（`rtol=1e-10`）。行变换
测试使用种子 `2307`、20 个随机点、阻尼
`λ=0, 0.3`，以及恒等/各向异性数据协方差。规范相容的阻尼 `Θ*Θ'` 在一个构造出的秩零
Jacobian 处保持不变性，而零阻尼会抛出异常。`λ=0.3` 的默认恒等阻尼与普通
`SquaredNorm()` 都在某些测试点上使能量改变超过 `1e-3`。
实现笔记 `lib/LenticulumCore.jl/src/energy.md` 推导了协方差律，并记录了数值 SPD 阈值、
局部化与冻结的 Gauss–Newton 度量。那个原始测试与 §3(a) 的真实多项式因子测试并存。
多项式单分支消息（§3b）与可选的同伦混合（§4）已实现。


`ExponentTable`、`veronese`、`veronese_jacobian` 与 `basis_change` 实现
单项式与 Chebyshev 表（见 `lib/AlgebraicFactors.jl/src/veronese.md`）。排序是次数递增，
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
反常的信息形式 site；奇异的 A 抛出异常。在下述归一化输出条件下，精确的一次博弈/自由能
与完整的公共一致性可用（LP-009）。非线性博弈熵仍不受支持。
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
hessian_products；其迭代计数包含被拒绝的尝试。带种子的
椭圆与含噪 k=2 测试在四次 RTR 迭代内达到 tol=1e-7；
实现笔记 `polyfit.md` 记录了对比。奇异协方差带
点索引抛出异常；显式的 λ 添加 λΘΘ′。不声称全局最优性。
实现笔记 `polyfit.md` 推导了梯度，并记录了
带种子的 Klein/二次曲线/双方程检查及其数值结果。

## 多分支多项式推断

加载 `HomotopyContinuation`（在 Julia 1.13.1 上用 2.22.4 测试过），然后给
`PolynomialFactor` 传 `branches=HomotopyBranches()`；`branches=:single` 仍是
默认。求解器要求方阵的目标系统 k=q；其他形状使用
§3 的单分支 site。观测是在其均值处的 Dirac/正常高斯信念；目标先验是正常高斯或平凡的（Lebesgue 测度下平坦）。

```julia
using AlgebraicFactors, HomotopyContinuation, LenticulumCore, Mycelium, LinearAlgebra
f = PolynomialFactor((x=1,y=1), ExponentTable(2,2), 1;
                     Σ=0.0025I, branches=HomotopyBranches())
ps = (Θ=reshape([-1.,0,0,1,0,1],1,:),) # x²+y²−1
info = polynomial_branches(f, :y, (x=DiracBelief(0.6),), Gaussian(0.3,0.4), ps)
info.posterior # 两个分支后验的 MixtureBelief
branch_entropy_bounds(info.posterior) # 标签熵与微分熵的界
```

`polynomial_branches` 返回有限的根记录、路径诊断（包括
失败与无穷远标志）、逐根的认证、行列式、残差
协方差、site、分量与权重。实性使用绝对的虚部
坐标容差；奇异根会被报告但从不止加权。若没有
正则实根剩下，`factor_message`/`invert` 抛出异常；检查仍
返回诊断与 `nothing` 混合。路径结果与证书不是
完备性的证明。HC 的认证使用区间算术与
Krawczyk 方法 [breiding2018homotopycontinuation, breiding2023certifying](@cite)。

对 Sⱼ=Jⱼ⁻¹AⱼJⱼ⁻ᵀ，后验质量正比于
N(rootⱼ;μ,P+Sⱼ)/|det Jⱼ|。似然消息含归一化的高斯 site
N(rootⱼ,Sⱼ)，质量正比于 1/|det Jⱼ|；与先验合并时 Mycelium 的重叠规则
产生后验权重。若在消息中使用后验
质量会把先验重叠施加两次。这在每个正则实根处局部近似
非线性残差似然。

熵辅助器报告 H(w) 与 ΣwHⱼ ≤ H ≤ ΣwHⱼ+H(w)，不是精确的混合
熵。`test/homotopy.jl` 检查闭式的圆/三次/乘积二次曲线根、
基与行规范的一致性、常数残差噪声下求积的收敛，
以及带种子的 Monte Carlo 熵界。实现笔记 `homotopy.md`
给出测度约定、限制与实测结果。不提供博弈
自由能、IFT 导数、参数同伦或正维数的求解。
CI 的包测试通过其测试依赖激活该扩展；本文档环境也加载它。

```@index
Modules = [AlgebraicFactors]
```

```@autodocs
Modules = [AlgebraicFactors]
```


## 精确博弈片段（LP-009）

一次的 PolynomialFactor 在 `branches=:single`、方阵非奇的末通道系数块、正定的
常数残差协方差与正常的合并后验下，有精确的高斯博弈/图自由能。
末通道定义一个归一化的条件分布；其对数 Jacobian 进入归一化常数。`π` 属于第一个
通道，`y` 为其余所有通道信念命名。非线性与奇异的情形带原因
抛出异常。

`r=2` 的 PluckerFactor 在一个固定非零向量与一个正常高斯输入、无输出条件化且零协方差抖动时，有精确的标量高斯输出熵。
更高维的固定向量像相对输出的 Lebesgue 测度是奇异的；
两个高斯输入一般不是高斯的。那些分布博弈仍抛出异常。
公共检查器覆盖两个一次多项式极性与标量的 Plucker
片段，闭式夹具在 `test/game_exact.jl` 中。
