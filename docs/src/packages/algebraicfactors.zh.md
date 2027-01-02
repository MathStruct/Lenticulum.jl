# [AlgebraicFactors](@id algebraicfactors)

```@meta
CurrentModule = AlgebraicFactors
```

命名离散通道上的有限环面（toric）势，实现 L-SPEC-004 §0 与
§1.1–§1.7，外加 Grassmann 参数（§2.1–§2.2）与 Plücker 映射（§5）。环面消息、能量与熵使用精确枚举；拟合使用
Newton 或二值特征 IPF。多项式表、残差与完整数据拟合（§3a）已实现。单分支高斯消息与可选的方阵系统同伦混合已实现。Sampson 标量化来自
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

联合状态按第一个变量变化最快的顺序排列，与 `CartesianIndices` 一致。默认标签是 `1:alphabet`；自定义标签是唯一标签向量的元组。
Dirac 按实际标签匹配。无标签的分类量按位置处理；带标签的分类量按标签匹配并重排。共享的图变量需要一致的典范标签顺序，因为 Mycelium 按位置合并发出的分类消息。

`hierarchical` 为每个生成元构建一个边缘单元格指示块，以通道或索引的元组命名。两个矩阵构建器都保留冗余统计量。参数是
`(η = …,)`，初始为零；因子保留冗余统计量。拟合在相差常数 logits 和零空间方向的意义下，返回欧几里得范数最小的代表。

`factor_message` 排除目标先验与目标输入。隐通道以单位权重进入，该因子支持围绕单一目标的每个观测/隐组合。这是一个直接消息因子：它不提供组装好的透镜、联合隐后验或前向模型。公共一致性检查器经由直接消息路径，分别用独立的 site 和合并后验夹具检验。

`local_free_energy` 根据传入的腔消息，计算联合因子期望与联合熵之差（`Mycelium.uses_cavity(f) == true`）。Mycelium 负责变量熵的计数修正，并禁止在会读取腔的因子（包括 `PriorFactor`）上使用 `Emitting()` 边；这些因子还必须发送消息时，请改用 `Bidirectional()`（LP-014）。树回归检验两个先验边方向上的精确边际，以及 Bidirectional
先验下自由能对照 $-\log Z$；Emitting 先验的自由能抛出 `ArgumentError`。设 `normalised = true` 可获得可独立使用的博弈量：`free_energy(f, π, y, ps, st)`
与 `LenticulumCore.entropy(f, π, y, ps, st)`。先验信念和观测必须放在互不相交的 NamedTuple 中；也可以只给一个先验信念，再为其余每个通道命名观测。

`fit_mle(f, counts; method = :newton, tol = 1e-10, maxiter = 1000)` 返回
`(η, p, converged, iterations, residual, existence)`。计数可以是联合状态向量或尺寸为 `alphabets` 的数组。`p` 是向量；参数可用
`ps = (η = fit.η,)`。
Newton 通过对中心化 logits 做 SVD 消除规范自由度；`:ipf` 要求 0/1 设计，并逐行迭代。当目标矩为 0 或 1 时，IPF 用 -32 或 +32 的有限对数赔率步长近似无穷端点更新。

`converged` 指矩残差的无穷范数至多为 `tol`。
`existence == :exists` 仅在每个计数都为正时认证一个普通 MLE。否则，若中心化 logit 范数已从零增长到至少 10，且
`length(p)*minimum(p) <= 1e-8`，则为 `:suspected_boundary`，其余情况为 `:unknown`。边界状态只是启发式，不能证明 MLE 不存在；它可以与矩收敛同时出现。

`inmodel(f, p; atol = 1e-8)` 要求严格正的概率，并检验增广行空间 `[1'; A]` 中对数概率的欧几里得最小二乘残差。
`binomial_residuals(f, p, moves)` 允许零概率，并在计算二项式之前检查给定的整数移动是否位于 `[1'; A]` 的精确核中。这里不计算 Markov 基。两者都用
`atol=1e-12, rtol=1e-8` 检查概率归一化，所用容差独立于成员判断的容差。

两种方法都用正的独立表和一条可分解链对照闭式解检验；测试还覆盖任意整数设计、似然的有限差分、规范、空行的扩展 MLE 和独立性的子式。实现笔记 `lib/AlgebraicFactors.jl/src/fit.md` 给出了数值阈值与限制。

`Grassmann(k, m)` 用一个满足 `Θ * Θ' ≈ I` 的实 `k × m` 矩阵 `Θ` 表示行空间。
`project_tangent(M, Θ, G)` 返回其水平梯度，
`retract(M, Θ, Δ)` 通过对角元为正的瘦 QR 将行正交化，
`ispoint(M, Θ; atol=1e-8)` 检查该表示。回缩会拒绝非有限或数值秩亏的输入（见其 docstring）。

```julia
M = Grassmann(2, 6)
Θ = rand(Random.Xoshiro(2403), M)
r = Retracted(Momentum(0.04, 0.6), M)  # 也接受 GradientDescent
state = zero(Θ)                       # GradientDescent 时用 nothing
of = OptimiserFactor(:θ, r)
S = Diagonal([-2.0, -1.0, 1.0, 2.0, 3.0, 5.0]) # using LinearAlgebra
state, Θ = optimiser_step(of, state, Θ, 2Θ * S)
```

`Retracted` 保留 Mycelium 的动量递推 `s′ = γ*s - η*grad`，并通过投影到新的水平空间搬运速度。
Mycelium 不提供规则状态初始化器，需要按上例手动初始化。发送因子消息时会读取 `(p=Θ, state=state)`。Nesterov 与其他规则被拒绝：
Nesterov 的前瞻步骤会离开流形。几何测试检验一阶下降，并用一个已知特征平面作为两个优化器的基准，用
`η=0.04` 跑 400 次迭代；每一步都会把因子驱动的更新与直接调用 `rule_put`
的结果对照。实现笔记 `lib/AlgebraicFactors.jl/src/grassmann.md`
记录了确切的问题、容差与限制。这里使用典范的
Grassmann 度量；不实现统计模型的 Fisher 度量。

`plucker(z,w)` 返回按字典序 `(i,j)`（`i<j`）排列的双向量，其顺序由 `plucker_pairs(r)` 列出。`plucker_jacobian` 对
`vcat(z,w)` 求微分。`plucker_relations(r)` 返回稀疏的二次曲面记录，含递增的四元组、单项式坐标-索引对与系数 `(1,-1,1)`；
`plucker_residuals(r,p)` 计算这些残差。

```julia
f = PluckerFactor(4)  # 名称默认为 (:z, :w, :p)
pol = only(supported_polarities(f))
site, st = factor_message(f, :p, pol,
    (z = DiracBelief([1.,2,3,4]), w = DiracBelief([5.,6,7,8])),
    nothing, NamedTuple(), NamedTuple())
# site.value == [-4,-8,-12,-4,-8,-4]
```

唯一支持的极性观测两个输入并向 `p` 发送消息；不表示逆纤维。参数与状态为空。Dirac 精确搬运；样本信念按索引配对粒子，要求相等的正计数与匹配的归一化权重（`rtol=1e-12, atol=0`）。第一个粒子云的权重保留。
Dirac 信念可以与粒子云一起使用。样本是列矩阵或向量的向量。

各个正常高斯输入相互独立。精确的输出均值和协方差以矩匹配的 `GaussianBelief` 返回；双线性律通常不是高斯的。`plucker_moments(μ,S,ν,T)` 暴露精确的矩，包括奇异协方差（零输入协方差表示 Dirac）。例如，非零固定输入下 Dirac/高斯输出的秩是 `r-1`。
Core 的高斯信念不能表示奇异协方差。该因子默认拒绝这种输入，用 `λmin <= n*eps(T)*λmax` 作为数值秩阈值；它从不自动添加抖动。显式的 `covariance_jitter=δ > 0` 添加绝对方差 `δ*I`，给出近似的协方差。实现笔记 `lib/AlgebraicFactors.jl/src/plucker.md` 推导了公式，并解释奇异协方差与奇异精度的区别。

逐点映射能量为零。按点质量记账时，图局部自由能为零；在下述精确标量高斯片段中，它等于输出熵的相反数。对两个输入分别给定命名 Dirac 观测时，博弈自由能和熵均为零，与图能量一致。共享的直接消息检查器在 r=2 和 r=4 下覆盖这一唯一前向点极性，使用独立的外积夹具，并检验与选项 1 的一致性。没有组装好的透镜或逆纤维信念；分布熵仅限于下述精确标量高斯片段。测试还覆盖受支持的接口以及一个带两个高斯先验的 Mycelium DAG，并把矩与独立的二阶矩展开及种子 Monte Carlo 结果对照。400 点的 Klein 二次曲面测试现在会在单项式和 Chebyshev 基下调用 `fit_nullspace`。

枚举成本随各字母表大小的乘积增长。本实现使用 CPU
数组，不对 GPU 或自动微分做任何保证。


§2.3 的 `Sampson gauge obligation (§2.3)` 测试使用一个**仅测试用的**双方程残差 `r = Θ*v(z)`，配两个变量的六个次数不超过二的单项式。它将精确 Jacobian 与 core 的有限差分默认值对照，并检查 Sampson
能量在良态可逆行变换与 QR 行正交化下的不变性（`rtol=1e-10`）。行变换测试使用种子 `2307`、20 个随机点、阻尼
`λ=0, 0.3`，以及恒等/各向异性数据协方差。规范相容的阻尼 `Θ*Θ'` 在一个构造出的秩零
Jacobian 处保持不变性，而零阻尼会抛出异常。`λ=0.3` 的默认恒等阻尼与普通
`SquaredNorm()` 都在某些测试点上使能量改变超过 `1e-3`。实现笔记 `lib/LenticulumCore.jl/src/energy.md` 推导了协方差律，并记录了数值 SPD 阈值、局部化与冻结的 Gauss–Newton 度量。这一原始测试与 §3(a) 的真实多项式因子测试并存。多项式单分支消息（§3b）与可选的同伦混合（§4）已实现。


`ExponentTable`、`veronese`、`veronese_jacobian` 与 `basis_change` 实现单项式与 Chebyshev 表（见 `lib/AlgebraicFactors.jl/src/veronese.md`）。先按次数递增排序，次数相同时按指数字典序递降。不会隐式缩放数据；
Chebyshev 基面向 [-1,1]，但不强制数据位于该区间。次数精确的 Chebyshev
乘积不必齐次；不兼容的方阵基之间的转换会抛出异常。

`PolynomialFactor(dims,tab,k;Σ=I,λ=0,iterations=1)` 初始化带种子的 Grassmann 行与空状态。原始能量接受命名通道在 x/y 之间拆分的值。Sampson
标量化时，按 dims 顺序把所有值打包进 y=z，并设 x=nothing 和 wrt=:y。精确 Jacobian 在**所有**数据坐标上均为 ΘDv。每个通道各一种极性，分别产生单分支高斯 site；
`likelihood_message` 和 `factor_message` 共用同一例程，`invert` 则只与腔合并一次。观测输入必须是正常高斯或 Dirac 信念；目标以腔均值或零为起点。每次迭代都在冻结
A=JΣJᵀ+JₒCᵢₙJₒᵀ+λΘΘᵀ 的情况下对后验重线性化。目标秩亏时仍保留一个非正常的信息形式 site；奇异的 A 会抛出异常。在下述输出归一化条件下，可得到精确的一次博弈/自由能，也可进行完整的公共一致性检查（LP-009）。非线性博弈熵仍不受支持。真正的线性约束是每个极性各调用一次 oracle。圆、秩一纤维和三通道图有独立的目标检查。
ΘΘ′ 阻尼保持行规范不变性；无阻尼的能量在多项式基转换下也不变，而系数恒等的阻尼依赖于基。见实现笔记 `polynomial.md`。

`fit_nullspace(tab,X,k;rtol=1e-12)` 接受按列排列的 N×n 个点，报告 Θ、全部 m 个奇异值、numerical_rank、nullity 与阈值。不进行居中、归一化或列缩放。`fit_sampson` 最小化各项半平方 Sampson 代价之和，并使用完整解析梯度、水平投影、
QR 回缩和可互换的 `AbstractSampsonMethod` 实例。`RiemannianGradient()`
采用 Armijo 下降；`FNS()` 采用修正后的已发表单方程更新；默认的 `RiemannianTrustRegion()` 使用截断 CG 和精确的 Riemann
Hessian，包括 Grassmann 曲率项。
`:riemannian`、`:fns` 与 `:trust_region` 是默认实例的别名。实现
`AlgebraicFactors.sampson_solve(method, problem::SampsonProblem, Θ0;tol,maxiter)`
即可接入一个方法；`problem.manifold`、`problem.cost_gradient(Θ)`（欧几里得梯度）、`problem.hessian_vector(Θ,ξ)`、`project_tangent` 和 `retract` 共同提供目标函数和几何操作。所有方法均按水平 Frobenius 梯度范数判断停止，并返回 Θ,cost,gradient_norm,converged,iterations。RTR 额外报告
hessian_products；其迭代计数包含被拒绝的尝试。带种子的椭圆测试和含噪 k=2 测试均在四次 RTR 迭代内达到 tol=1e-7；实现笔记 `polyfit.md` 记录了对比结果。奇异协方差会抛出带点索引的异常；显式的 λ 添加 λΘΘ′。不声称得到全局最优解。实现笔记 `polyfit.md` 推导了梯度，并记录带种子的 Klein/二次曲线/双方程检查及其数值结果。

## 多分支多项式推断

加载 `HomotopyContinuation`（在 Julia 1.13.1 上用 2.22.4 测试过），然后给
`PolynomialFactor` 传 `branches=HomotopyBranches()`；`branches=:single` 仍是默认。求解器要求目标系统为方阵系统，即 k=q；其他形状使用
§3 的单分支 site。观测是以其均值为位置的 Dirac 或正常高斯信念；目标先验为正常高斯或平凡先验（在 Lebesgue 测度下为平坦分布）。

```julia
using AlgebraicFactors, HomotopyContinuation, LenticulumCore, Mycelium, LinearAlgebra
f = PolynomialFactor((x=1,y=1), ExponentTable(2,2), 1;
                     Σ=0.0025I, branches=HomotopyBranches())
ps = (Θ=reshape([-1.,0,0,1,0,1],1,:),) # x²+y²−1
info = polynomial_branches(f, :y, (x=DiracBelief(0.6),), Gaussian(0.3,0.4), ps)
info.posterior # 两个分支后验的 MixtureBelief
branch_entropy_bounds(info.posterior) # 标签熵与微分熵的界
```

`polynomial_branches` 返回有限根的记录、路径诊断（包括失败和无穷远标志）、逐根认证、行列式、残差协方差、site、分量和权重。实根判定使用虚部坐标的绝对容差；奇异根会报告，但绝不参与加权。若不存在正则实根，`factor_message`/`invert` 会抛出异常；检查时仍返回诊断，混合结果为 `nothing`。路径结果和证书都不能证明完备性。HC 的认证使用区间算术和
Krawczyk 方法 [breiding2018homotopycontinuation, breiding2023certifying](@cite)。

对 Sⱼ=Jⱼ⁻¹AⱼJⱼ⁻ᵀ，后验质量正比于
N(rootⱼ;μ,P+Sⱼ)/|det Jⱼ|。似然消息包含归一化的高斯 site
N(rootⱼ,Sⱼ)，其质量正比于 1/|det Jⱼ|；与先验合并时，Mycelium 的重叠规则会产生后验权重。若在消息中使用后验质量，会把先验重叠计算两次。这相当于在每个正则实根附近局部近似非线性残差似然。

熵辅助器报告 H(w) 以及 ΣwHⱼ ≤ H ≤ ΣwHⱼ+H(w)，并没有给出精确的混合熵。`test/homotopy.jl` 检查圆、三次曲线和乘积二次曲线的闭式根，基和行规范下的一致性，常数残差噪声下求积的收敛，以及带种子的 Monte Carlo 熵界。实现笔记 `homotopy.md`
给出测度约定、限制与实测结果。不提供博弈自由能、IFT 导数、参数同伦或正维数的求解。
CI 中的包测试通过测试依赖激活该扩展；本文档环境也会加载它。

```@index
Modules = [AlgebraicFactors]
```

```@autodocs
Modules = [AlgebraicFactors]
```


## 精确博弈片段（LP-009）

当 `branches=:single`，末通道系数块为方阵且非奇，常数残差协方差正定，且合并后验正常时，一次 PolynomialFactor 具有精确的高斯博弈/图自由能。末通道定义一个归一化条件分布；其对数 Jacobian 进入归一化常数。`π` 对应第一个通道，`y` 则为其余所有通道的信念命名。非线性及奇异的条件情形会抛出说明原因的异常。

`r=2` 的 PluckerFactor 在以下条件下具有精确的标量高斯输出熵：一个输入是固定的非零向量，另一个是正常高斯输入，不作输出条件化，且协方差抖动为零。更高维中，固定向量的像相对于输出空间的 Lebesgue 测度是奇异的；两个高斯输入通常不是高斯的。这些分布博弈仍会抛出异常。公共检查器覆盖两个一次多项式极性和标量 Plucker
片段，闭式夹具在 `test/game_exact.jl` 中。
