#implementation

> 扩散模型的隐式推断及其反向传播：使用确定性残差场、只报告可信根的求解器，以及将一次线性求解转化为参数、输入、锚和精度梯度的伴随。理论在 [[Implicit Diffusion Learners]] 与 [[Backpropagation through Implicit Inference]]。

> 来源：代码：`implicit.jl`；信赖域求解器（§11）：Nocedal & Wright, *Numerical Optimization*, 第 2 版，第 4 与 7 章；Steihaug 1983；脊残差（§5）：Genovese et al. 2014、Ozertem & Erdogmus 2011（脊是梯度在 Hessian 的法向特征向量上的投影为零的点集；SCMS 沿均值漂移向量的同一投影移动，这里是 Newton 步）
>
> 文献：[[Bibliography#^nocedal2006numopt|Nocedal & Wright 2006]] · [[Bibliography#^steihaug1983cg|Steihaug 1983]] · [[Bibliography#^genovese2014ridge|Genovese et al. 2014]] · [[Bibliography#^ozertem2011scms|Ozertem & Erdogmus 2011]] · [[Bibliography#^li2023diffclassifier|Li et al. 2023]]
>
> 理论（CT-ML wiki）：[Least Fixed Point](https://mathstruct.org/CategoryTheory-ML-Wiki/Least-Fixed-Point) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category)

## 1. 文件里有什么

| 名称 | 说明 |
|---|---|
| `FieldNodes`、`field_nodes`、`noisefree_nodes` | 使场确定性的固定 $(t_k, \varepsilon_k, w_k)$；根查询推荐 `noisefree_nodes(n)`（无噪声、每水平一个节点）（P10，`examples/nodes_calibration.md`）。构造器拒绝 $(0, 1]$ 之外的水平，以及非正或非有限的权重：场除以 $\alpha_t$，并按 $\lambda_t = \lambda\sigma_t/\alpha_t$ 加权，该权重在 $t = 0$ 处消失（Q46；[[Universal Approximation for Implicit Diffusion Learners]] §1） |
| `ImplicitDiffusion` | 关系：一个 `NoisePredictor` 加节点集加 λ；`batched = true` 每次网络调用求值一个噪声水平 |
| `prior_field`、`prior_jacobian`、`prior_vjp`、`prior_jvp` | $g_\theta(z)$、$\partial g/\partial z$ 在所选坐标（`coords`）上的块、$(\partial g/\partial z)^\top w$ 与 $(\partial g/\partial z)\,v$ |
| `implicit_residual` | 自由坐标上的 $r = g + \rho^2\odot(z - z_0)$ |
| `implicit_infer` → `ImplicitSolution` | 带原始残差诊断、`iters`、`converged`、`stable` 的根，以及 `DenseSolve()` 或 `KrylovSolve()` 的选择（[[krylov]]） |
| `implicit_pullback` | 伴随：`(z₀ = …, ρ = …, ps = …)` |

## 2. 设计决策

- **构造上确定。**RED-Diff 每步重新抽取 $(t, \varepsilon)$；这里节点固定，因此推断是函数，隐函数定理适用。`field_nodes` 使用对偶对，使 $-\varepsilon$ 控制变量恰好相消。
- **极性作为精度向量**，与 `precision_vector(f, polarity)` 采用同一编码：
  `Inf` 是硬钳，通过投影施加，绝不使用惩罚。
- **求解器只在应信 Newton 处信它。**$J_{FF}$ 的对称部分正定时取 Newton
  步，并对 $\lVert r_F\rVert$ 作回溯线搜索；否则沿场取固定下降步。Newton 会被每个根吸引，包括鞍点和最大值；将它限制在局部凸区域可使其停在稳定根上。
- **两个标志，而不是一个。**`converged`（残差小）与 `stable`
  （$\operatorname{sym}J_{FF}\succ0$）分开，因为收敛的不稳定根在零集上，但不在目标关系上。
- **默认拒绝拉回中的未收敛及不稳定状态。**IFT 对非根不提供任何结论，而在那里静默返回梯度正是第一个原型发散的原因。不稳定根（$\operatorname{sym}J_{FF}\not\succ0$，梯度场中的鞍点或最大值）不属于目标关系，因此默认也拒绝；显式传入 `allow_unstable = true` 才要求计算该分支在 $J_{FF}$ 正则处的导数（L35）。`DenseSolve` 下，非有限项以及奇异或接近奇异的折叠会在稳定性检查之前保留各自的诊断。
- **无 AD 依赖。**输入 Jacobian 有有限差分回退（`epsilon_jacobian`）；参数
  VJP 是接口方法（`epsilon_vjp_params`），闭式预测器精确实现，Lux 网络从其
  `ad` 字段的 AD 后端获得（[[backends]]）。无参数的模型跳过它。

## 3. 实现困难

1. **容差下限。**窄混合在小 $t$ 处的场具有约 $10^{-11}$ 的浮点噪声底（按
   $1/\sigma_t$ 缩放）。绝对容差 $10^{-11}$ 使三分之一的求解被判为"失败"；容差采用相对形式，即 `tol * (1 + ‖z‖)`。
2. **原型的求解器。**一种在非凸区使用固定下降步并加能量线搜索的版本，在训练中丢失约
   60% 的求解，训练停在 RMSE 0.15。包的求解器（凸处 Newton、残差回溯）没有丢失任何求解，并达到 0.012。
3. **平滑水平。**使用 RED-Diff 的噪声水平训练范围时，圆的确定性场唯一的根在中心。默认 `levels` 停在 $t = 0.05$；这一权衡在 [[Implicit Diffusion Learners]] §5 中测量。
4. **稠密 Jacobian。**块 $J_{FF}$ 默认稠密形成，自由坐标少时没问题（§6），但整幅图像自由时不行。`linsolve = KrylovSolve()` 使用共享的 GMRES 或
   MINRES 计算 Newton 步和伴随，并用 Lanczos 检查稳定性（[[krylov]]）。

## 4. 怎么测试

`test/runtests.jl`，对照 [[analytic]] 的闭式混合与 Gaussian oracle：
- 场等于 $\nabla\Phi$，其 Jacobian 对称；
- 圆的两个分支都被找到，且在分支点附近合并；
- 平滑偏置对水平单调，并匹配 $R - (s^2+\sigma^2/\alpha^2)/(2R)$；
- 无噪声的根是 Tweedie 不动点；
- 多个水平上的无噪声节点给出平滑一次的势的梯度；在环上，其径向偏置约为同一水平下每水平 200 对
  `field_nodes` 的一半（比率 0.4–0.6；校准基准的 8 对下，P10 的评审者在 $t \le 0.1$ 测得 0.38）；
- Gaussian 根及其导数匹配闭式；
- 每个伴随余切匹配完整求解的有限差分；
- 穿过推断的训练使损失降低 50 倍以上；
- Krylov 求解器、伴随、Laplace 边际和混合与稠密结果一致，`prior_jvp` 在每个后端等于 $Jv$；
- 穿过 `implicit_infer` 的 Zygote（其 `rrule`）等于 `implicit_pullback`
  与有限差分；
- 自由坐标块等于完整 Jacobian 的切片，`prior_vjp` 等于 $J^\top w$，覆盖闭式、有限差分、Zygote、ForwardDiff、Enzyme、能量网络、乘积与（单独套件）Reactant；批与非批节点给同样的场、Jacobian、答案与梯度；
- `implicit_roots` 找到圆的两个分支，Gaussian 查询的 Laplace 协方差等于闭式 $1/(\kappa + \rho^2)$。

## 5. 全部答案与置信度（`answers.jl`）

两个函数建立在 `implicit_infer` 之上而不改它。

**`implicit_roots`** 从 `z₀` 与扰动起点（自由坐标上服从正态分布，被钳坐标固定）求解，保留收敛且稳定的答案并去重。能量参数化的预测器下，答案按查询能量排序。圆上，"给定 $x = 0.6$ 的 $y$" 返回两个分支；$x = \pm 1$ 附近它们合并为一。它只能找到起点能够到达的根：无完整性保证（[[Open Problems in Implicit Diffusion Learning]] T1）。要在有多个有效答案的目标上训练，取离该目标最近的根，并在那里调用 `implicit_pullback`；起点漏掉的分支会带来偏差（[[branch_exploration]]）。

**`implicit_laplace`** 求 $J_{FF}$ 的对称部分——答案处自由坐标上残差的
Jacobian，即查询能量的曲率——的逆矩阵。微妙处是单位。取
$x_k = \alpha_k z + \sigma_k\varepsilon_k$ 与
$\varepsilon_\theta = -\sigma_t\nabla_x\log p_t$，

$$
g(z) = \nabla_z\Bigl[\sum_k w_k\,\lambda\,\frac{\sigma_k^2}{\alpha_k^2}\bigl(-\log p_{t_k}(x_k)\bigr)\Bigr] + (\text{对 } z \text{ 线性的项}),
$$

因此，先验项是权为 $\lambda\sigma_k^2/\alpha_k^2$ 的被平滑负对数密度之和。当 $\lambda = 1/\sum_k w_k\sigma_k^2/\alpha_k^2$，即
`density_lambda(schedule, nodes)` 时，它们的和为一，能量是在钳的 Gaussian 似然单位下的真负对数密度，且协方差以数据为单位。线性项来自噪声抽取，并在对偶节点下相消。对于只有硬输入和自由输出的查询，λ 只缩放曲率，不改变答案。

在圆上使用该 λ 时，$y$ 的标准差在 $x = 0$ 处为 0.135（被平滑环的宽度：数据宽度
0.05 与噪声水平合计约 0.12），在 $x = 0.6$ 处为 0.17（竖线斜穿环），并朝分支点增长（0.31，然后 0.41），离圆更远时为 0.53。校准针对的是**在场的噪声水平上平滑**的密度，因此比数据自身的散布更宽——造成答案向内偏置的也正是同一次平滑（[[Implicit Diffusion Learners]] §5）。

**`laplace_belief`** 将该协方差作为 `GaussianBelief` 返回（边际化到所选自由坐标），**`implicit_mixture`** 将全部答案合并成 `MixtureBelief`。其权重是每个答案概率质量的 Laplace 估计，
$w_k \propto e^{-E(z_k)}\,\det(\Sigma_k)^{1/2}$，$E$ 是查询的能量。这需要能量：能量网络具有，闭式混合也具有，其能量使用同一公式，并取闭式的
$E_\theta = -\log p_t$（`implicit_roots` 的排序也使用它）。在上半部分承载三倍数据的圆上取 $x = 0.3$，上面的答案获得权重 0.78。无权的圆给出 0.54 而非 0.5，因为场的随机噪声抽取不对称；两个几率之比为 3.0。朴素 ε 网络的权重相等。

**`coverage`**（`coverage.jl`）说明答案是否位于模型见过数据的地方：到最近数据点的距离、去噪器的重建误差与能量，分别作为相对于留出点的 p 值。关系外的钳仍会收敛，并在那里被标记（[[coverage]]）。

**`round_trip`**（F3）只向模型本身提出同一问题，以数据为单位。它反转查询：释放硬钳坐标 $C$，其他每个坐标都在答案处钳住，`implicit_infer` 从答案解回去。结果是 $\lVert z'_C - z_{0,C}\rVert$，即钳移动的距离。关系上的答案已经是反查询的根，因此保持不变；关系外的查询（圆上 $x = 1.3$）的根在被平滑密度的脊上，反查询使 $x$
回到关系上。径向对称密度下，两个切片的模式位于同一模式圆上，因此闭式环上关系内答案的距离在场的离散精度范围内为零，从 $x = 1.3$ 出发时为 $1.3 - R'$，
$R' \approx 0.99$ 是被平滑环的模式半径（测试 "round trip: …"）。不能收敛到稳定根的反向求解返回 `Inf`。

每个答案需要多求解一次，也不需要数据或参考集，这一点与 `coverage` 不同。它的局限是：错分支上的答案位于关系上，会通过检查（T1）；平滑偏置大于容差时，关系上的答案反而会失败。关系与被钳坐标平行的答案也会失败（"给定 $x$ 的 $y$" 的圆顶）：反查询在那里病态，不会回到钳制，因此该检查同时要求成员资格和反方向的局部可逆性。它在校准基准上的效果见 `examples/calibration.md`。

**`ridge_residual`**（F3）只从答案处的场检验成员资格，无需进一步求解。关系是被平滑密度的脊（Genovese et al. 2014；Ozertem & Erdogmus 2011）：在关系的横向上，场会拉回；在纵向上，场仍可能在密度沿关系变化处漂移。取 $S$ 为完整 Jacobian
$\partial g/\partial z$（含被钳坐标）的对称部分，$V$ 为其最大 $k$ 个特征值
$\Lambda$ 的特征向量（$k$ 为余维，默认自由坐标数），$g$ 为场，法向 Newton
步

$$
\delta = V\Lambda^{-1}V^\top g(z)
$$

是到脊的一步一阶位移，$\lVert\delta\rVert$ 就是以数据为单位的距离。$g$ 的切向部分被丢弃，这就是与完整得分范数的差别。Gaussian 的场是仿射的，并带与协方差共享特征向量的对称 Jacobian，因此该步精确：到穿过根的主轴（余维 1）或根本身（余维 2）的距离可精确到 $10^{-8}$；权 λ 同样缩放 $g$ 与 $S$，且相消（测试 "ridge
residual: …"）。闭式环上，$x = 0$ 与 $x = 0.6$ 的答案在径向法向下距脊
$2\cdot10^{-3}$ 内；从 $x = 1.3$ 投影到脊的距离为 $1.3 - R'$，误差在 $0.01$ 内。而在 $x = 0$
的顶点，往返会把钳移动约 0.2，但脊残差仍通过。法曲率非正时，场不横向拉回，且距离为 `Inf`（环心）。结果还包含法向与切向曲率之间的特征值间隙：间隙较小处（两分支的交叉、各向同性 blob），法向方向及由此得到的距离都无法良好确定。

其局限是：需要完整形成 Jacobian，且每个坐标、每个水平各需一次导数遍，因此 MNIST 大小的状态没有无矩阵版（`query_report` 在 `KrylovSolve` 下跳过它）；余维必须已知或假设；非保守场（训练的 ε 网络）按其 Jacobian 的对称部分判断；且与往返一样，错分支上的答案会通过。它在校准基准上的效果见
`examples/calibration.md`。

仍缺少的是：为校准选择的 λ 并不总是平衡软证据所需的 λ。

## 6. 代价：自由坐标块与批节点

Jacobian 的每个消费者只需要它的一个块：求解器及其稳定性检查需要 $J_{FF}$，
Laplace 协方差需要 $J_{FF}$，伴随需要 $J_{FF}$ 与 $J_{FC}^\top\lambda$。因此
`prior_jacobian(m, z, ps, st; coords = free)` 只计算 $J_{FF}$，`prior_vjp` 无需形成 $J$ 即可计算 $J^\top\lambda$（因而得到 $J_{FC}^\top\lambda$）。于是，代价随**自由**坐标数增长，而不随总维数增长：

| 后端 | 每个噪声水平的块 $J_{FF}$ | $J^\top w$ |
|---|---|---|
| 无（有限差分） | 沿自由坐标 $2\lvert F\rvert$ 次前向 | 从逐节点 Jacobian（慢；仅小 $n$） |
| `GaussianMixtureEps` | 闭式、受限 | 闭式 |
| DifferentiationInterface | $u \mapsto (\sum_b w_b\,\varepsilon(x_b + Pu))_F$，即一个 $\mathbb R^{\lvert F\rvert}\to\mathbb R^{\lvert F\rvert}$ 映射的 Jacobian：$\lvert F\rvert$ 次 JVP 或 VJP | 一次输入 VJP |
| 能量网络 | $\sum_b w_b E(x_b + Pu)$ 的 Hessian：$\lvert F\rvert$ 次 Hessian-向量乘积 | 一次 HVP |
| Reactant | $\lvert F\rvert$ 次编译的输入 VJP | 一次编译 VJP |

所有列都随 $z$ 一起移动（$x_b = \alpha z + \sigma\varepsilon_b$），因此对一个噪声水平节点的加权和求一次导数即可覆盖全部节点。

**批处理。**`batched = true` 时，一个噪声水平的节点作为一个矩阵的列通过网络，场、块、VJP 和参数余切的计算方式相同：默认节点下用 8 次调用代替 64 次。它是可选启用的，因为预测器必须能在标量时间接受矩阵；闭式混合做不到。

**实测**（MLP $802 \to 256 \to 256 \to 794$、64 节点、Zygote、CPU），794 个坐标中 10 个自由的查询，如 [[MNIST in Both Directions]] 的 MNIST 分类：

| | time |
|---|---|
| 完整 $794\times794$ Jacobian，求解器每次迭代曾算它 | ≈ 26 s（批；非批更慢） |
| $10\times10$ 块，非批 | 0.74 s |
| $10\times10$ 块，批 | 0.04 s |
| 场，非批 / 批 | 3.1 ms / 1.0 ms |

ForwardDiff 下，块在两种情况下都为 0.04 s：前向模式本来就按每个自由坐标计费。

**很多自由坐标**（生成图像、钳标签：794 中 784 自由）使块本身成为主要成本：一个稠密 $784\times784$ 块需要 33 s。`KrylovSolve` 下整次 `implicit_infer` 1.1 s
（两次 Newton 迭代）、伴随 0.24 s、十个坐标的 Laplace 边际 0.8 s；一次
Jacobian-向量乘积 3.2 ms、一次向量-Jacobian 乘积 5.7 ms（[[krylov]]
§4）。

## 7. 一次很多查询（`many.jl`）

每列的解把残差存在其坐标的原始类型中。状态向量仍可带 AD 切量。构造器对单个解用同一规则（`test/runtests.jl`，"ImplicitSolution keeps a primal
residual"）。

`implicit_infer_many(m, Z₀, ρ, ps, st)` 将 `Z₀` 的列作为具有同一极性的独立查询求解。每个查询在 ImplicitSolvers 的 `solve_columns` 里保留自己的 Newton
或下降步、回溯、稳定性测试与停止规则。两个推断入口都调用该驱动器。批式适配器根据活跃自由坐标构建全状态，并提供场、尺度、Jacobian 块以及信赖域的效益。每次迭代中，每个噪声水平调用一次，求值全部未完成查询的场。所有查询的自由坐标块则来自每个水平再增加的一次调用，它把 $\lvert F\rvert$ 个方向作为输入的拷贝并排堆叠：通常使用 JVP；预测器具有 AD 后端时使用 VJP（行）。块是稠密的，因此适合少自由坐标——这正是分类的形状。

答案与 `implicit_infer` 逐查询相同：圆上到 $10^{-10}$，迭代数相同；Lux 网络在每个后端、无论批处理与否都到 $10^{-6}$（测试）。CPU 上收益小：有限差分下，100 个查询为 1.9 s，逐个求解为 2.6 s，因为网络成本占主导。GPU 上，这是每查询每迭代 24 ms 与
1.8 ms 的差别（[[energy_network]] §8）。

## 8. 分类：类别答案

`implicit_classify(m, z₀, ρ, ps, st; label, classes)` 释放标签坐标，从每个类别码（`classes` 的列，如 one-hot 向量）启动求解器，并用
`categorical_answer` 将标签坐标上的 `implicit_mixture` 读作类别。每个根归入最近的码，一个类的各根的 Laplace 质量相加。到每个码的距离都至少为两码之间最小距离一半的根会被报告为 `unassigned` 质量，既不丢弃，也不通过重新归一化将其消除。答案保留其所依据的混合。查询是矩阵时，`implicit_classify` 在一次 `implicit_infer_many` 中从所有码求解所有查询，还会批处理根的 Jacobian 块与能量。

**实测**，平面上三个类配 one-hot 标签（闭式混合、宽 0.15、
`density_lambda`），对照数据的精确后验 $p(\text{class}\mid x)$：

| $x$ | answer | exact |
|---|---|---|
| 一个类中心 | 1.000 | 1.000 |
| 两类边界上 | 0.500 / 0.500 | 0.500 / 0.500 |
| 边界外 0.02 | 0.713 / 0.287 | 0.744 / 0.256 |
| 外 0.04 | 0.860 / 0.140 | 0.895 / 0.105 |
| 外 0.06 | 0.939 / 0.061 | 0.961 / 0.039 |

所有位置的误差都在 0.04 内，置信度也比数据的后验略低。这是平滑所致：答案是场的噪声水平上平滑的密度的后验，比数据分布更宽。远离每个类的查询（$x = (3, 3)$）仍会给出确定的答案（第 3 类，最近的类）。分类继承外推问题，`coverage` 是其标志（[[coverage]]）。

## 9. 条件场：块水平

对带噪声块的预测器（[[predictor]] §6），
`ImplicitDiffusion(pred, nodes; levels)` 按块指定它随节点退火（`nothing`）还是固定在一个水平。`conditional_levels(pred, ρ)` 将每个全钳块保持在
`tmin`：网络在每个节点看到干净的钳，而自由坐标上的场是被平滑的条件得分，而非公共水平上的联合得分。节点输入是
$\alpha_k\odot z + \sigma_k\odot\varepsilon_k$，$\alpha$、$\sigma$ 逐坐标。水平 $t$ 的节点上坐标 $i$ 的权是
$\lambda\,(\sigma_t^2/\alpha_t^2)\,\alpha_i/\sigma_i$：退火块上是
RED-Diff 的 $\lambda\sigma_t/\alpha_t$，选得使能量网络的场仍是

$$
U(z) = \sum_k w_k\Bigl[\lambda\tfrac{\sigma_k^2}{\alpha_k^2}\,E(x_k, \tau_k) - \varepsilon_k^\top(\lambda_\cdot\odot z)\Bigr],
$$

的梯度，`implicit_energy` 返回它。自由坐标上的 Jacobian 块获得因子
$\lambda_i\alpha_j$；VJP 在网络前用 $\lambda$ 缩放余切，在网络后用
$\alpha$。没有 `levels` 时，每个公式都退化为标量版，测试检查所有块都退火的块预测器是否给出无块关系。

**它改变什么：条件查询的偏置（T2）。**单位圆（48 个窄分量）上，查询
给定 $x$ 的 $y$，取 $[-0.9, 0.9]$ 中的 19 个 $x$ 值，稳定答案的半径如下（精确：1）：

| field levels | joint field（x 也被平滑） | x held clean |
|---|---|---|
| 0.002–0.05 | 0.978 ± 0.008（18/19 稳定） | 0.993 ± 0.011（19/19） |
| 0.05–0.2 | 0.637 ± 0.135（18/19） | 0.775 ± 0.048（19/19） |

同时平滑 $x$ 会把联合答案向内拉；保持钳干净只保留 $y$ 中的平滑。它不会消除偏置，此时偏置只来自自由坐标。测试包括：场 = $\nabla U$、Jacobian 与有限差分对照、伴随在钳与混合均值处与有限差分对照、批与非批对照、多查询与单查询对照、
JLArrays 上的 Lux 能量网络。

## 10. 单根、容差、延拓

标量和批量得分求解器根据场的算术选择默认容差。它们将
`Tolerance(atol = tol, rtol = tol)` 连同全状态范数作为尺度传给
`solve_columns`。驱动器与 `tol + tol * norm(z)` 比较。Krylov Newton 步使用共享 GMRES 或 MINRES。

在 MNIST 上发现（[[MNIST in Both Directions]] §6；Open Problems I13）：

- **单根出的概率。**分类查询只有一个稳定根时，Laplace 混合给出类别概率 0 和
  1。`categorical_answer(mix, classes; temperature = τ, cov_scale = κ)` 改为将每个根的 Gaussian 解读为关于码的证据：
  $p(k) = \sum_j w_j\,\mathcal N(c_k;\ \mu_j, \kappa\Sigma_j + \tau^2 I)/\sum_l \mathcal N(c_l;\ \mu_j, \kappa\Sigma_j + \tau^2 I)$。两码之间的根把质量分给两者。
  `calibrate_temperature(answers, classes, truth)` 在留出答案上以最大似然拟合 τ 与 κ（在 $\log\tau$ 与 $\log\kappa$ 上交替使用黄金分割）。测试：对于按
  $\mathcal N(c_k, 0.7^2 I)$ 抽取的答案，它恢复 $\tau = 0.7$；对于标准差变为原来两倍的协方差，恢复 $\kappa = 1/4$。MNIST 上 Laplace 协方差太宽（κ = 0.45），使用两个参数时，概率的校准误差为 0.009（[[MNIST in Both Directions]] §7）。
  `implicit_classify` 将两者传入。
- **未指派质量作为覆盖标志。**`coverage(ref, z; unassigned)` 返回该质量，并在
  $p < \alpha$ 或至少一半答案在码之间时将 `flagged` 置为真。
- **跟随算术的容差。**`tol` 默认为
  `default_tolerance(m, z, ps)`，即场计算所用类型下的
  $\max(10^{-9}, 30\,\epsilon)$：设备上取参数的类型（GPU 的 Float32 给出约
  $3.6\cdot10^{-6}$），CPU 上取参数与状态的提升类型（Float32 权重搭配 Float64 状态时在 Float64 中计算，因此为 $10^{-9}$）。Float32 场的舍入底是相对 10 到 15
  个 $\epsilon$，10 个与 784 个自由坐标都一样（§11）；第一版的 $10\,\epsilon$
  正好位于该底数上，求解恰好停在其上方。比场更粗糙的状态会决定容差（Q54）。
  `ImplicitProx`、`ProxDM` 与 `prox_infer` 使用同一默认值；在 Q54 之前，它们使用固定的 $10^{-9}$，Float32 下没有一次求解能达到该容差。测试：`test/q54_float32.jl`。在
  CUDA 的 `Float32` 上检查过（2026-12-28，`54fee5d603`，RTX 3080，CUDA.jl
  6.6.0，CUDA 运行时 13.5.0，Julia 1.13.1）：带 `ImplicitProx` 与默认容差（`tol = nothing`）的 `DiffusionFactor` 消息对带参考的
  `EnergyNetwork`（`:polarity` 与 `:belief`、`:point` / `:gaussian` /
  `:mixture`、单与混合证据、`Float32` 与 `Float64` 信念；14 例，最大差
  $4.6\cdot10^{-6}$）与得分 `MLP`（`AutoZygote`、12 个单证据例，最大差
  $2.2\cdot10^{-4}$）匹配 CPU `Float64`，并为 `Float32` 证据保持
  `Float32` 信念（`104/104` 断言）；`GaussianMixtureEps` 是宿主解析 oracle，其 `epsilon` 会绕过 `DeviceTransfer`。
- **精确证据（Q58）。**状态是浮点数，因此 $\rho_i^2(z_i - z_{0,i})$ 以约 $\epsilon\rho_i^2\lvert z_i\rvert$ 为步长变化。Float32 下，当 $\rho_i^2\approx300$ 时，这一步长已高于默认容差，即使查询已精确到最后一位也不算收敛（LP-124）。放宽范数也会接受其他坐标上的误差。现在，默认容差下求解器改为依据

  $$
  e_i = \max\bigl(\lvert r_i\rvert - u\,\epsilon\,\rho_i^2\max(\lvert z_i\rvert, \lvert z_{0,i}\rvert),\ 0\bigr),\qquad
  \lVert e\rVert \le \mathrm{tol}\,(1 + \lVert z\rVert),
  $$

  作出判断，其中 $u$ = `evidence_ulps` = 2，$\epsilon$ 是状态类型的机器精度。这是向后误差：把目标 $z_{0,i}$ 改变 $\delta_i$ 会使 $r_i$ 改变 $-\rho_i^2\delta_i$，因此被接受的 $z$ 对于最多移动 $u\,\epsilon\max(\lvert z_i\rvert,\lvert z_{0,i}\rvert)$ 的目标仍满足旧界。没有证据的坐标没有这一余量。线性搜索和信赖域的残差比较也使用 $\lVert e\rVert$，因为在巨大的舍入误差面前，软坐标上的进展在 $\lVert r\rVert$ 中无法看出。Newton 方向 $d=-J^{-1}r$ 也会一阶减小 $\lVert e\rVert$：保持余量不变时，$\tfrac12\lVert e\rVert^2$ 沿该方向的斜率为 $-\sum_i e_i\lvert r_i\rvert\le-\lVert e\rVert^2$。`residual` 仍为 $\lVert r_F\rVert$，可能高于已收敛答案的界。显式给定 `tol` 时，仍要求整个残差满足该容差，除非同时给定 `evidence_ulps`。`implicit_infer_many` 与 `ImplicitProx` 遵循同一规则。测试：`test/q58_precise_evidence.jl`，对照闭式。

  限制：尺度 $1+\lVert z\rVert$ 沿用旧定义，对所有坐标计算，因此大坐标仍会放宽对小坐标的检验。曲率 $\kappa$ 的坐标上的误差 $\delta$ 只有在 $\kappa\delta$ 超过该界时才会被发现。余量只覆盖证据项，不覆盖本身曲率很大的场的舍入误差。Gauss–Newton 模型（无能量的 `:trust_region`）会使条件数平方，因此 Float32 下的精确证据情形可能停滞。`ProxDM` 以及 `generators` 平坦性检查的额外求解（[[orbits]]）保持各自的容差。
- **噪声水平中的延拓。**`implicit_infer(…; continuation = (8, 3))` 先将每个节点的水平乘以 8（封顶为 1）求解，再乘以 3，每一步都从上一个答案出发，最后求解真正的关系。更平滑的场具有更少、更宽的吸引盆。Newton-or-descent 下，它不是通用解法：圆上高水平把两分支平滑成中心在原点的一个 blob，延拓停在它们之间的对称点（从 $x = 0.6$、$y = 3$ 出发，朴素求解经 5 次迭代找到分支 $y = 0.78$；延拓止于 $y = 0.06$，不稳定）。使用信赖域（§11）时，它会走出该点并到达分支上。它适用于远离每个吸引盆且只有一个可信答案的起点，例如被钳标签搭配空白图像：在有 784 个自由像素的 MNIST 上
  10 个模式中有 3–4 个随它收敛，不用它则一个也不收敛，成本是不使用延拓时的五到九倍（[[MNIST in Both Directions]] §7）。

## 11. 信赖域求解器

Newton-or-descent 在 $\operatorname{sym}J_{FF}$ 正定时取 Newton 步，其余处沿残差取固定下降步。远离吸引盆或处于非凸区域时，下降步都太短，又不采取 Newton 步，因此迭代停滞。`implicit_infer(…; method = :trust_region)` 是效益函数上的信赖域法（Nocedal & Wright 2006，第 4 章）：

- **有能量时**，查询能量
  $Q(z) = U(z) + \tfrac12\lVert\rho_F(z_F - z_{0,F})\rVert^2$，其梯度为残差，Hessian 为 $\operatorname{sym}J_{FF}$。不定的模型可以沿负曲率移动。如果起点已满足根容差，求解器会返回该点并报告其稳定性。
- **无能量时**，$\tfrac12\lVert r_F\rVert^2$ 采用 Gauss–Newton 模型（Levenberg–Marquardt），可能停在并非根的残差最小值处；`converged` 会报告这一情况。

迭代和二次步位于 ImplicitSolvers（[[descent]]）。VariationalDiffusion 提供效益选择、`DenseSolve` 的对称自由坐标模型或 `KrylovSolve` 的 Hessian-向量乘积，以及稳定性检查。驱动器根据实际下降与预测下降的比值，将半径缩小到步长范数的四分之一或扩大一倍。它使用 `_arith_eps` 提供的相应算术类型的机器精度，在效益舍入主导时切换到残差比较，并在半径落到精度底以下时停止。

`method = :auto`（默认）对有能量的关系（能量网络、混合、其乘积）使用它，其余关系使用 Newton-or-descent。`implicit_infer_many` 对多查询使用相同方法：每个查询保留自己的半径与接受测试，将所有未完成查询及其试验点的残差、Jacobian 块与能量一起求值。每个查询的答案与迭代数和 `implicit_infer` 相同（一个测试，圆上
28 个起点含远的）。

**实测。**圆上（给定 x 的 y，20 个 $x$、各 8 个起点，至多 50 次迭代）：

| | converged and stable | mean iterations |
|---|---|---|
| Newton-or-descent | 122/160 | 18.3 |
| trust region（稠密或 Krylov，相同） | **160/160** | **6.6** |

MNIST 上标签被钳制且有 784 个自由像素的模式（[[MNIST in Both Directions]] §7，至多
50 次迭代）：

| start | method | converged and stable | median residual | iterations | time per mode |
|---|---|---|---|---|---|
| 空白图像 | Newton-or-descent | 0/10 | 2.9 | 50 | 22 s |
| 空白图像 | trust region | **10/10** | $6\cdot10^{-5}$ | 16 | **6 s** |
| 一个样本 | Newton-or-descent | 0/10 | 16 | 50 | 19 s |
| 一个样本 | trust region | **9/10** | $6\cdot10^{-5}$ | 37 | 6 s |

Newton-or-descent 配合噪声水平延拓时，每模式用 120–220 s 到达 10 个中的
3–4 个；信赖域既不需要延拓，也不需要这些时间。

容易的查询上它多花一点。MNIST 分类（每查询一个起点、批 1000、1000 张调优图）中，两种方法的每个查询都收敛，且精度相同；信赖域每查询 15.7–67.7 ms，对
Newton-or-descent 的 13.1–66.4 ms（多花 2–20%，来自每个试验点求值的能量）。对于大批容易查询，`method = :newton` 是更快的选择。要达到这一结果，需要 §10 的容差修复：求解最初停在残差 $5\cdot10^{-5}$，恰好高于一个 $10\,\epsilon$ 的容差。

## 12. 一次查询的代价（`cost.jl`）

根查找与扩散分类器（Li et al. 2023）读取同一个网络。统计二者每次查询的网络调用次数，并按实测的每列成本加权，预测哪个更便宜：

$$
\text{root finding} \approx S\bigl[(I+1)\,N\,(|F|\,c_d + c_\varepsilon) + (I+1)\,N\,c_E\bigr],\qquad
\text{classifier} \approx K\,M\,c_\varepsilon,
$$

$S$ 个起点、$I$ 次迭代、$N$ 个场节点、$|F|$ 个自由坐标（每个节点、每个自由坐标各一次输入导数，用于 Jacobian 块）、$K$ 个类、$M$ 次噪声抽取；信赖域在每个试验点添加能量 $c_E$，而 Newton-or-descent 改为计算试验残差。
`pass_costs(pred, X, t, ps, st; directions)` 在求解器使用的批宽下测量 $c_\varepsilon$、
$c_E$ 与 $c_d$；`root_cost`、`classifier_cost` 与 `break_even_classes` 计算这些公式。

**在 MNIST 上实测**（块模型、图像保持干净、水平 0.05–0.2、16 个节点、
1000 张调优图、RTX 3080）：每列 $c_\varepsilon$ = 2.9 µs、$c_E$ = 1.1 µs、
$c_d$ = 15.1 µs（一次 Hessian-向量乘积，前向模式套反向模式，约五次 ε 求值）。

| | measured | predicted | accuracy |
|---|---|---|---|
| 根查找，Newton-or-descent（3.0 次迭代） | 15.1 ms | 10.0 ms | 95.0% |
| 根查找，trust region（3.8 次迭代） | 18.5 ms | 11.9 ms | 95.0% |
| 扩散分类器，10 × 32 次抽取 | 3.1 ms | 2.0 ms | 93.9% |
| 扩散分类器，10 × 128 | 10.7 ms | 8.1 ms | 94.2% |
| 扩散分类器，10 × 256 | 21.5 ms | 16.2 ms | 93.7% |

实测值是预测值的 1.3 到 1.6 倍：未计入宿主侧工作（组装节点输入、传输、查询离开批时的窄调用）。两种方法的情况相似，因此**比值**在 10% 内正确（Newton 32 次抽取时预测 5.0、实测 4.9，信赖域为 6.0 对 6.0），而比值决定使用哪种方法。

**这说明什么。**
- one-hot 标签下 $|F| = K$：根查找的成本随类别数量的增长速度与分类器相同，但常数更大（每类 $N(I+1)\,c_d$ 对 $M\,c_\varepsilon$）。它从不更便宜；这里在
  32 次抽取时，成本是分类器的 5–6 倍。
- 固定维 $d$ 的标签码（嵌入而非 one-hot）下，根查找的成本固定，而分类器的成本随
  $K$ 增长。按这些单位（分类器宽批调用、每 ε 2.9 µs；如上文按 100 个一块测量时成本变为两倍），根查找在 $K^\ast \approx 10d + 4$ 个类以上更便宜（Newton-or-descent；信赖域为 $12d + 3$）：4 维码约为 45 个类，10 维约为 110 个。
- 分类器的精度不随抽取数增加而提高（32 到 256 为 93.7–94.2%），比根查找低一个百分点。在精度重要的地方，这种比较根本不是在相同精度下进行的。
- 导数遍占主导：$|F|\,c_d$ 约是 $c_\varepsilon$ 的 50 倍。节点减半使成本减半；在容易查询上，Newton-or-descent 比信赖域便宜；更廉价的 Jacobian 块（Krylov 使用更少方向，或反向模式的 Hessian）是根查找收益最大的方面。

相关：[[analytic]]、[[reddiff]]、[[factor]]、[[energy_network]]、[[krylov]]、[[sampler]]、[[Deterministic Relaxation]]、[[Inference Signatures]]、[[The Implicit Diffusion Factor as a Statistical Game]]

## 拉回中的奇异 Jacobian；非保守的 Laplace（2026-11-04，LP-023）

- 稠密 `implicit_pullback` 求解拒绝在工作精度下奇异的自由块 Jacobian
  （$\mathrm{cond}_1 \cdot \varepsilon \ge 10^{-2}$，在去除 AD 对偶数的原始宿主拷贝上检查）。折叠或分支点处隐函数定理不适用，求解曾返回 Inf/NaN。某次评审提出的 Tikhonov 阻尼会静默返回另一个问题的梯度。求解在条件数检查之后使用
  `ImplicitSolvers.adjoint_solve`。Krylov 路径把转置 Jacobian 作用传给共享
  GMRES 或 MINRES，并在提前停止时发出警告。
- 非梯度场（不是能量网络的噪声预测器）的 `implicit_laplace` 返回
  $\operatorname{sym} J_{FF}$ 的逆，这只是局部曲率度量，不是后验协方差；文档字符串会说明这一点，并在 $\lVert J - J^\top \rVert > 2 \cdot 10^{-6} \lVert J \rVert$
  时发出警告。

测试：`test/review_singular.jl`（一个桩关系提供 Jacobian）。

## 拉回中的不稳定根（L35，2026-12-30）

`implicit_pullback` 此前只拒绝未收敛状态，不拒绝收敛的不稳定根（$\operatorname{sym}J_{FF}\not\succ0$，鞍点或最大值）；而 [[Backpropagation through Implicit Inference]] §6 明确不应在这些根处反向传播，即便 $J_{FF}$ 可逆时 IFT 公式仍能给出该分支的导数。

`implicit_pullback` 现在接受 `allow_unstable::Bool = false`，并严格按以下顺序检查拒绝条件：

1. **未收敛**（`!sol.converged`）：始终抛出 `ArgumentError`，即使 `allow_unstable = true` 也如此。
2. **轨道检查**（`!isempty(generators)`）：切向量验证和沿轨道的读出不变性检查在线性系统形成之前运行。
3. **非有限或奇异／接近奇异的 $J_{FF}$**（`DenseSolve`，包括带 `generators` 时提升后的 $J_{FF}$）：在浮点原始宿主拷贝（`float(LenticulumCore.stop_gradient(Matrix(Jff)))`）上检查，且在稳定性检查**之前**，因此非有限项会得到非有限诊断，折叠或分支点也始终保留其 `"singular or nearly so … a fold or branch point"` 诊断，不论 `sol.stable` 或 `allow_unstable` 如何。已知限制：对于 1×1 自由块，条件数具有尺度不变性（任何非零浮点数都为 1），因此只能捕获精确零或倒数溢出，不能捕获接近零处的相消；`KrylovSolve` 不形成 $J_{FF}$，没有稠密奇异性检查。
4. **不稳定根**：当 `!sol.stable`，或使用 `DenseSolve` 时 `!_stable(primal)` 成立时，默认拒绝（`allow_unstable = false`）（梯度场中的鞍点或最大值，或一般场中的非耗散点）。传入 `allow_unstable = true` 会计算该正则根精确的 IFT 分支导数。

`KrylovSolve` 不形成 $J_{FF}$，因此没有稠密奇异性检查，只依赖 `sol.stable`；`allow_unstable = true` 时，MINRES（对称能量模型）和 GMRES 都能求解正则的不定伴随系统。`implicit_infer` 的 `ChainRulesCore.rrule` 以默认值 `allow_unstable = false` 调用 `implicit_pullback`，所以穿过 `implicit_infer` 的 AD 会拒绝不稳定根。

测试：`test/l35_unstable_pullback.jl`（验证默认拒绝，并将 `allow_unstable = true` 所得导数与同一鞍点、最大值根上的 Newton／闭式／FD oracle 对照；奇异折叠在所有标志／显式启用组合下保持折叠诊断；随机不定的 `Float64`／`Float32` 稠密和 Krylov 系统；带 `generators` 的轨道；Zygote `rrule`；ForwardDiff Duals；以及全钳查询；Krylov 折叠诊断记录为 `@test_broken`）。

## 梯度在何种条件数下有效（Q68，2026-12-31）

由 `test/q68_implicit_gradients.jl`（慢层）在具有四个自由坐标和给定条件数 $\kappa$ 的 $J_{FF}$ 的随机关系上测量，每个 $\kappa$ 取六个实例、一个噪声水平，对照 256 位根和手写导数。“弯曲”指线性场加三个 $\tanh$ 单元，“线性”指没有这些单元的同一场。表中每项是扫描中能使所有实例都达到目标的最大 $\kappa$：Float64 的相对误差为 $10^{-6}$，Float32 为 $10^{-2}$。未经人工评审。

| | Float64, curved | Float64, linear | Float32, curved | Float32, linear |
|---|---|---|---|---|
| **adjoint alone**, at the exact root rounded | | | | |
| AD backend, `DenseSolve` | $10^7$ (end) | $10^9$ | $10^3$ (end) | $10^4$, then refused |
| AD backend, `KrylovSolve` (GMRES, MINRES) | $10^7$ (end) | $10^9$ | $10^3$ (end) | $10^5$, with a warning |
| no backend (differences), either solver | $10^4$ | $10^3$ | $10^3$ (end) | $10^3$ |
| **after `implicit_infer`**, AD backend | | | | |
| default `tol` | $10$ | $10^9$ | $30$ | $10^4$ |
| `tol = 1e-14` (Float32: $5\varepsilon$) | $10^4$ | $10^9$ | $100$ | $10^4$ |

“End”指扫描的末端：超过该处后，舍入弯曲关系的输入会使根移动的距离超过到折叠的距离。扫描中相邻点的倍数分别为 10（弯曲 Float64、线性 Float32）、100（线性 Float64）和 $\sqrt{10}$（弯曲 Float32）。

- **各后端一致。**ForwardDiff、Zygote 和 Enzyme 用于噪声预测器时，Zygote 以及 Zygote 之上的 ForwardDiff 用于能量网络时，误差都相同，约为 $\kappa\varepsilon$。各求解器之间也一致。穿过 `implicit_infer` 的扫描中，每种场只使用了一个后端。Mooncake 和 Reactant 未测量。
- **薄弱环节是根，不是伴随。**若关系弯曲，求解后的误差约为所接受残差的 $\kappa^2$ 倍：根的偏差为 $\kappa\,\delta$，最小曲率 $1/\kappa$ 也有同样幅度的变化。默认容差下，$\kappa = 10^4$ 时的梯度可能从第二位数字起就错误，而解仍显示 `converged` 和 `stable`。对病态关系的梯度应传入较小的 `tol`。
- **会作出诊断的情况**：不稳定根（每个后端和求解器）、离折叠的距离超过容差却找不到根（判为未收敛）、精确奇异的 $J_{FF}$ 和 $\operatorname{cond}_1 J_{FF}\,\varepsilon \ge 10^{-2}$（稠密情形），以及提前停止的 Krylov 求解（警告）。默认 `rtol = 1e-8` 下，`KrylovSolve` 对几乎每个 Float32 查询都会警告，包括梯度良好的查询。
- **不会诊断的情况**（`@test_broken`）：在折叠的容差范围内，`implicit_infer` 返回稳定、收敛的答案，但梯度错误超过 10%，或答案根本不接近任何根（$z^2 = c$，其中 $c = 10^{-10}$、$0$ 和 $-10^{-10}$）。没有 AD 后端时，奇异性检验与 $\varepsilon$ 比较，而不是与差分的误差比较：$\kappa = 10^{11}$ 时没有一位数字正确，却没有任何提示。
- **分支改变。**分支终止、答案跳到另一分支之处，梯度属于返回的那个分支，不说明这次跳变。

## 查询驱动器中的装箱变量（Q25，2026-11-29）

若闭包捕获的变量被多次赋值，Julia 会将其装入 `Core.Box`：每次读取都会触发动态派发和分配，JET 也会在此停止类型推断。`implicit_infer` 有三个：`st`（被延拓循环和
Newton 残差重新赋值）、`z`（在延拓分支中赋值，并在其下方再次赋值）以及经它们的列驱动器返回的一切。现在 `implicit_infer` 只检查参数并运行延拓；每个阶段是
`_implicit_solve`，其中每个被捕获变量只赋一次。Newton 残差更新状态，因此状态存放在 `Ref`（`_state_cell`）中：当
`Base.promote_op(implicit_residual, …)` 表明残差以该类型返回时使用状态类型，否则使用 `Ref{Any}`，它像箱子一样保存关系返回的任何状态。仅使用带类型的 `Ref` 是错误的：调用之间改变状态类型的关系（Float64 之后的 Float32 缓存）会被转换状态或得到 `InexactError`（Mistral 的评审，LP-109；`test/q25_state_type.jl`）。同类箱子也从 `implicit_roots` 与 `implicit_mixture`
（`answers.jl`：`_distinct_roots`、`_root_energies`、`_roots_mixture`）、
`coverage_reference`（`idx` 与 `C` 只赋一次）、`implicit_infer_many`（
Newton 系统的局部 Jacobian 是信赖域捕获的 `J`，所以两者被装箱）以及
`blockranges` 与 `_prior_ranges`（`factor.jl`：区间来自块尺寸的
`cumsum`、无运行偏移）中移除。`_coarsest_type` 在参数树上折叠，而不是将参数收集进向量。

全部结果与旧代码逐位相同：对 42 个结果（稠密与 Krylov、Newton 与信赖域、带与不带延拓、多查询、根、混合、分类、覆盖参考、区间；Float64 与 Float32）进行前后比较，Mistral 的探针（`blockranges`、`_prior_ranges`、`_coarsest_type`、
`implicit_infer` 及各项答案函数）没有发现差异；会话脚本随评审一并保留。唯一有意的差异是：无校准点的 `coverage_reference`（`ncal = 0`、或空 `data` 或空
`calibration`）过去会因空 `Vector{Any}` 抛出 `MethodError`，按现在逻辑本会返回空参考；但它会抛出 `ArgumentError`。

JET 报告（`test/jet.jl`，Julia 1.13.1 与 1.12.7）：`default_tolerance`
6 → 0、`implicit_infer` 19 → 1、`implicit_infer_many` 16（Float32 22）→ 1、
`implicit_roots` 9 → 3、`implicit_mixture` 19 → 4、`query_report` 40 →
20、`blockranges`、`precision_vector`、`assemble_state` 与
`coverage_reference` 5、6、10、15 → 0、`implicit_solution` 30 → 1、
`factor_message` 60 → 21、`implicit_factor_pullback` 38 → 3、`round_trip`
24 → 1、`implicit_classify` 23 → 6。箱子消失后，JET 能够分析 Krylov 路径的列驱动器，它从 20 → 21（Float32 29）：Krylov 信赖域模型被推断为抽象类型（`ImplicitSolvers/descent.jl` 184–293）。几乎每个查询中剩下的一个报告来自由驱动器报告构建的解——这些报告是 `Vector{SolverReport}`（抽象元素类型；将其改为具体类型会改变 ImplicitSolvers 的接口，因此未做）。

运行时间（Q13 的基准，`benchmark/compare.jl --base HEAD --packages VariationalDiffusion --interleave`，2026-11-29，一台机器，取两次运行中较快的结果）：`relation/implicit_infer` 611 → 579 µs、11 483 → 11 255 次分配，
`relation/implicit_infer_many` 654 → 619 µs，`relation/zygote_gradient`
1 259 → 1 216 µs；提升约 5%，来自需要几十次迭代的查询。

## LP-114 模型状态

残差与效益求值即便在试验点也推进关系状态。Jacobian 与无矩阵导数求值把状态保持在求解器所给的值。求解返回最后更新的状态。

伴随缓冲使用解与种子的提升类型，包括所有坐标都被硬钳时。

ChainRules 拉回计算解对目标、有限精度和模型参数的导数。关系、模型状态和求解器选项保持固定。

伴随缓冲使用求解所得余切、解、目标、精度和输入种子的提升类型。更宽的精度算术和 ForwardDiff 精度切量因此能够穿过求解和写回。
