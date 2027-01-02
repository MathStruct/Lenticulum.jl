#implementation

> `DEQFactor`：把不动点条件 $z = g_\theta(z,x)$ 保留为**残差**，于是极性决定求解哪个通道。

> 来源：原创残差/伴随推导；代码：`deq.jl`、`../test/solver_numerics.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 图自由能中边的方向

`DEQFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能在传入点处求值残差，即使某个点缺失时也返回零。图自由能求值会以 `ArgumentError` 拒绝附接的 `Emitting()` 边；若该通道也必须发送消息，请使用 `Bidirectional()`。在允许的边上，消息缺失时仍保留原有的局部行为。见 [[free_energy]] 与 [[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. SciML 给你什么，又封装什么

`DeepEquilibriumNetworks.jl` 构造一个 Lux 层。你交给它一个 cell 和一个 `NonlinearSolve.jl` 求解器，得到 `x ↦ z★(x)`——关系只在一个方向上求解，求解过程封在函数里，诊断信息则收在 `st` 的 `DeepEquilibriumSolution` 中。

那句话里的一切都是好的工程实现，但其中没有一个仍然是关系。*是*关系的对象是残差：

$$r(x,z) = z - g_\theta(z,x), \qquad R_\theta = \{(x,z) : r(x,z) = 0\}$$

这与 [[README]] 对隐式学习器的定义逐字一致。`DEQFactor` 保留它，因此从一个求解器得到两个方向：

| 极性 | 求解 | 谁能做到 |
|---|---|---|
| `x` 观测，`z` 未观测 | $z = g(z,x)$，求解 $z$ | SciML 的 DEQ，以及本包 |
| `z` 观测，`x` 未观测 | $z = g(z,x)$，求解 $x$ | **只有本包** |

残差和 `BroydenSolver` 都相同，只是固定的变量不同。测试套件用线性 cell 的闭式检查两个方向，并检查它们确实互为逆运算。

## 2. 能量是恰当的向量能量

`pointwise_energyspace` 是 `EuclideanEnergySpace(dim z)`，`pointwise_scalarisation` 是 `SquaredNorm`——残差以 $\mathbb{R}^n$ 值对象的形式返回，不会塌缩成一个数。

这是 [[Scalar and Multivariate Energy]] 对每个隐式因子的要求，也是 `VariationalDiffusion.jl` 的因子无法做到的（其 `predictor.md` §4.3 记录了该不一致）。这里无需额外代价即可做到，也正是 IFT 所需要的——那篇笔记的 §6.3 讲的就是需要*向量*残差的 Jacobian。

博弈能量则使用 `ScalarEnergySpace()` 和 `IdentityScalarisation()`：其中包含平方残差，而不是残差向量。

## 3. 反方向要求方程数与未知量数相同

对 `x` 求解 $z = g(z,x)$ 会得到 $\dim z$ 个方程、$\dim x$ 个未知量。除非 $\dim x = \dim z$，否则方程超定或欠定，求根问题便不是适定问题。

维度不同时，`supports_polarity` 拒绝该极性，`supported_polarities` 返回一个元素而非两个——因此这种非方情形下的 DEQ 正确地报告 `isunidirectional == true`，即*它真的只是一个 Lux 层*。测试中有相关断言。

> 诚实的解读：DEQ 因子的双向性取决于输入和状态的维度是否恰好相同。输入与状态宽度不同的 DEQ 在实践中很常见，因为输入通常是嵌入；这种 DEQ 是单向的，相比 `LuxFactor`，从本包得不到任何额外好处。有帮助的做法是超定情形的最小二乘求解和欠定情形的正则化求解；两者都未实现。

## 4. 实现困难

### 4.1 每条消息都是 `DiracBelief`

根查找返回一个点。传播*分布*需要 `deq_sensitivity` 已经算出的线性化——通过 $\partial z^\ast/\partial x$ 变换协方差——以及存放结果的地方，即 `GaussianBelief`。

**`GaussianBelief` 过去位于顶层 `Lenticulum` 包**，所有 `lib/` 包都无法访问。它已移到 `LenticulumCore`（2026 年 10 月，[[The Equilibrium Family]] §5），`VariationalDiffusion` 已经返回 Laplace Gaussian。本因子也可以这样做：由 `deq_sensitivity` 可得 $\Sigma_y = (\partial z^\ast/\partial x)\,\Sigma_x\,(\partial z^\ast/\partial x)^\top$，但尚未实现。

### 4.2 先验热启动求解

`prior` 参数提供求解器的初始猜测。返回的 Dirac 位点并不以该先验为条件；`likelihood_message` 因此使用默认的点透镜路径。冲突的硬先验无法与该位点合并。下面的透镜博弈将这种不兼容记录为无穷大的锚代价；这不会把求解变成贝叶斯条件化。不提供分布后验。

### 4.3 点信念熵约定

`local_free_energy` 返回 $\tfrac12\|r\|^2$，没有熵项。博弈采用与 Mycelium 的计数修正相同的点信念熵为零的约定；这不是 Dirac 相对 Lebesgue 测度的微分熵。图方法也可以读取 Gaussian 的均值，但不提供联合分布因子熵。因此，把这些残差诊断与 Gaussian 因子混用，不能据此认为得到的 Bethe 目标具有归一化边际似然的解释。

### 4.4 初始猜测是零

除非热启动，`solve_state` 从 $z_0 = 0$ 出发。`SkipDeepEquilibriumNetwork` 的存在恰是因为*学习得到的*初始猜测 $z_0 = h_\phi(x)$ 收敛快得多，并能正则化训练。那是求逆上的第二个参数树——[[Inversions and Bayesian Lenses]] 的 `AmortisedInversion` 情形——实现它会让本因子成为项目里第一个真正具有两个参数化部分的因子。尚未实现。

### 4.5 灵敏度与训练

`deq_sensitivity(f, x, zstar, ps, st; wrt=:x, ad=nothing)` 默认使用中心差分；`wrt=:ps` 选择展平参数。提供 ADTypes 后端则使用 DI 残差导数。`solve_state(...; ad)` 还有可选的 ChainRulesCore、ForwardDiff、EnzymeCore 和 Mooncake 扩展，通过解出状态实现 IFT；见 [[solve]]。`DEQFactor(...; ift=DenseIFT())` 保留稠密 LU 为默认值。`DenseIFT(state_ad=AutoForwardDiff())` 的状态 Jacobian 使用前向模式，而参数由 Zygote 求导（Q57；数字在 `bench/path_profiles.md`）。`ift=KrylovIFT(; rtol, atol, itmax, memory, precond)` 通过 ImplicitSolvers 在所有解出状态 AD 规则中选择无矩阵 GMRES。加载 DifferentiationInterface 以准备残差乘积。不收敛时抛出异常。无论是否使用该选项，`deq_sensitivity` 仍是稠密参考。算子乘积、存储、后端选择和 200 维 oracle 见 [[solve]]。其输入状态在迭代过程中固定，并在根处向前更新一次。

对 $z^*=(I-W)^{-1}(Ux+b)$，扰动满足

$$
\delta z^*=(I-W)^{-1}(\delta W z^*+\delta Ux+\delta b).
$$

`test/parameter_ad.jl` 将该参数 Jacobian 与 ForwardDiff、Zygote、Enzyme、Mooncake 和中心差分的结果比较，并检查解出状态上的标量损失。`energy_gradient` 和 `free_energy_gradient` 则对固定的传入端点计分，因此其 DEQ 参数导数不需要根求解。图 `parameter_step` 使用后一种目标和固定消息；它不会通过消息调度反向传播。

相关：[[solve]]、[[luxfactor]]、[[neuralode]]、[[DEQ as a Relation]]、[[The Equilibrium Family]]、[[Scalar and Multivariate Energy]]、[[Implicit Learners]]

## 传入因子博弈与解出点透镜博弈（LP-009）

`free_energy(f, π, y, ps, st)` 沿用 `GaussianFactor` 的固定通道顺序：`π` 是第一通道（`x`）上的传入点，`y` 是第二通道（`z`）上的点。这对应反向拆分，即 `x` 未观测而 `z` 观测；因子方法不取极性，也不为前向求解重释参数。两者都必须是 `DiracBelief`。方法把它们传给 `local_free_energy`；熵是标量零。其他信念会抛出异常，因为尚未定义分布意义下的残差期望。

`lens = first(assemble(f, p, ps, st))` 把关系限制到极性 `p`。`free_energy(lens, π, inputs, ps, st)` 运行该求逆并在其返回点处求值残差，加上未观测通道上的先验代价。这里 `inputs` 是命名的 Dirac 观测（或直接是该 Dirac）。平凡先验代价为零；Dirac 先验只在同一点代价为零，其余处为无穷大；可归一化的 Gaussian 收取其相对于均值的二次惩罚。不收取归一化常数。这里正是定义 20 中在求逆下取期望的部分，点信念熵为零。有限的通道精度不会软化 Dirac 先验；软观测和奇异 Gaussian 锚的情形都会抛出异常。求解器仍只把先验用作热启动。

对未知量 `u` 仿射的残差，根为 `u*`，

$$
\tfrac12\|r(x,u_0)\|^2 = \tfrac12\|J_u(u_0-u^*)\|^2.
$$

于是传入因子能量等于解出残差能量（根处为零）加一个精度为 `J_u'J_u` 的锚。`energy_jacobian` 提供该度量；调用方选择它，透镜博弈不会自行引入先验。对 `g(z,x)=z/2+x`，在 `x=1,z₀=3` 时，根是 `z*=2`、`Jz=1/2`，两侧都是 `½(1/2)²=1/8`。反向在 `z=3,x₀=1` 时，根是 `x*=3/2`、`Jx=-1`，再次给出 `½(1/2)²=1/8`。

`test/conformance.jl` 检查两个完整因子博弈（无 `game_gap`）、解出点透镜博弈、硬先验的无穷代价与精确线性恒等式。其非线性 cell 有 `r= z+z²/4-x`，`x=3` 处根为 `z*=2`，`Jz=2`。在 `z₀=2+h` 处，传入能量为 `2h²+h³/2+h⁴/32`；Gaussian 锚代价为 `2h²`。间隙为 `h³/2+h⁴/32`，在四个不断减半的步长处检查。残差采用一阶（Gauss–Newton）近似，绝对能量误差为三阶；在根附近，一般情形下相对能量误差为一阶。

给任意点计分用 `energy`/`scalar_energy`，即 [[L-ADR-0003 Pointwise energy and free energy are separate levels]] 的逐点层，不是 `free_energy` 上的关键字。共享的实现与限制：[[point_game]]。

解出状态 IFT AD 接受 `AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 和 `AutoMooncake()`。普通的 `AutoEnzyme()` 无需运行时活跃性模式即可适用于这些 DEQ 规则；内置的 ODE 阶段折叠则要求显式启用运行时活跃性模式（见 [[neuralode]]）。加载 DI、后端和（Enzyme/Mooncake 的）ForwardDiff；缺失扩展与其他求解后端会在求解前被拒绝。把后端传给 `solve_state` 和外层导数。捕获数组的 Enzyme 外层闭包需要 DI 常数上下文或 `function_annotation=Enzyme.Const`；限制与复现见 [[solve]]。尚未测试硬件 GPU 执行；JLArrays 子集见下文。二阶导数使用下面专用的稠密 `deq_hvp` API。

## 求解器数值与另一个极性（2026-10-27）

`LimitedBroydenSolver(; memory=20, maxiters=100, tol=Tolerance(), init_scale=1)` 是需显式选用的原问题求解器，存储复杂度为 $O(mn)$。默认仍是稠密 `BroydenSolver()`。不淘汰修正时，可在舍入误差范围内复现其迭代；有限内存会丢弃最旧的秩一修正。第一步在单位 `init_scale` 下采用 Picard 迭代，否则采用阻尼 Picard 迭代。紧凑更新及其限制见 [[solve]]。

LP-002 的“reverse-input”项指 `solve_input(...; ad)`：固定 $z$，对 $x$ 求解，然后就观测的 $z$ 和参数对该解求导。`solve_state` 的输入导数已被覆盖。对线性 cell：

$$
x^*=U^{-1}((I-W)z-b),\qquad
\delta x^*=U^{-1}((I-W)\delta z-\delta Wz-\delta Ux^*-\delta b).
$$

ForwardDiff、ChainRules/Zygote、Enzyme 前向/反向和 Mooncake 现在通过共享的求解原语实现该一阶 IFT，包括稠密和预条件 Krylov 求解。内部问题适配器决定哪个残差坐标作为未知量。热启动、报告和返回的 Lux 状态没有切向量。AD 方程固定传入状态，在根处将其推进一次。既有的无 AD 反向求解保留旧的状态传递方式，所以有状态的 AD 求解与无 AD 求解不必一致。分支选择仍由求解器决定；导数只局部适用于其收敛、非奇异的分支。非方系统、不收敛和奇异残差 Jacobian 在 AD 中仍会报错。

`KrylovIFT` 接受左算子，或返回算子或 `(; left, right)` 的工厂。`ldiv=false` 时用 `mul!` 施加逆预条件子，`ldiv=true` 时用 `ldiv!`。工厂会收到 `transposed` 标志，必须遵守它。内置的 `JacobiIFT()` 通过 $n$ 次算子乘积探测当前算子的对角线，并存储 $n$ 个元素。`on_solve` 记录每个右端项的迭代次数和实际残差。完整契约、设置代价和最终残差策略见 [[solve]]。

对只依赖前向不动点的标量损失，用 `deq_hvp(loss, f, x, ps, st, v; wrt=:ps, ad=AutoForwardDiff())`。`:x` 选择输入 Hessian 块，`:joint` 按先输入后参数的次序包含输入/参数混合块。结果是在所选坐标下的展平向量。专用的二阶伴随在一个根处对残差和损失求二阶导数；不对求解器轨迹求导。仅支持稠密 CPU 实数情形下残差和损失的 ForwardDiff 导数。导数仅沿给定方向计算，且只涉及所选坐标（L19，[[solve]]）；仍保留稠密状态 Jacobian。反向极性使用下面的 `solve_input_hvp`。Krylov HVP 和任意 AD 嵌套仍不支持。不支持的后端选择与检测到的嵌套原语导数会抛出 `ArgumentError`；请使用专用 API。

`test/solver_numerics.jl` 检查反向导数：与上述闭式和参考差分比较，并覆盖一个非线性选定分支。HVP 测试则与解析线性解（含混合块）、解析标量二阶导数以及一阶 IFT 梯度的有限差分比较。运行测量见 LP-002。

## 批次 A：反向输入二阶（2026-10-27）

`solve_input_hvp(loss, f, z, ps, st, v; wrt=:ps, ad=AutoForwardDiff(), x₀=...)` 经输入问题适配器使用同一个稠密二阶伴随。`:z` 选择观测状态；`:joint` 把观测状态排在展平参数之前。损失只是解出输入的函数。传入状态固定；分支选择使用 `x₀`。要求输入与未知量维度相同，根已收敛，且输入残差 Jacobian 非奇异。后端、稠密存储和嵌套限制与 `deq_hvp` 相同。

在 [[solve]] 的推导中把未知量换成 x，观测坐标换成 z；方程与符号不变。`test/lp002_batch_a.jl` 将线性混合 Hessian 块与闭式逆及一阶 IFT 梯度的有限差分比较。对 `x=sqrt(z-a*z²-b-bias)` 检查解析二阶状态导数和完整联合 Hessian–向量乘积。不对根迭代求导。

## 设备一阶规则（2026-10-27）

`test/device_arrays.jl` 用禁用标量索引的 JLArrays 覆盖两个极性下 Picard、稠密 Broyden 和有限内存 Broyden 的根。设备上的默认热启动与观测数组使用相同的存储和精度；显式猜测仍选择自己的存储。CPU 默认不变。选用 KrylovIFT 时，观测通道和参数的 IFT 梯度均与线性闭式一致，包括保留的 Broyden 和 Jacobi 预条件情形。活跃热启动的导数为零。DenseIFT 在 JLArrays 上没有可用的 LU，会明确报错，也不提供主机回退。Enzyme/Mooncake 设备规则、设备 HVP 和复数规则不支持。存储、容差和 ForwardDiff 方向代价见 [[solve]]。

耦合的 Mycelium 重放通过 DI 扩展的私有梯度消息钩子，将所选 AD 后端传给 DEQ 消息求解。两个消息方向现在都使用 IFT 规则，并在 JLArrays 上以非零的下游线性损失检查。直接进行 ChainRules/Zygote 推断会重放同一原语。使用 ForwardDiff 时，请通过带显式 `ad` 的图梯度入口；直接调用隐式 `infer!` 不会自动选择后端。非空 Lux 状态下的反向输入消息重放会抛出异常，因为旧的原问题状态传递方式与固定状态 IFT 定义的是不同方程。普通推断和默认对角训练不变。

直接使用 ForwardDiff 的 DEQ 消息现在会拒绝含对偶数、未加注解的求解，并抛出指向显式图梯度驱动的 `ArgumentError`，避免意外对根迭代求导。普通的原问题消息不变。

## 以其残差训练且状态被观测（2026-11-05，LP-022）

$\tfrac12\lVert z - g(z, x)\rVert^2$ 不是 $z$ 的密度：观测 $z$ 时，一个在 $z$ 上为恒等映射的 cell 会使每一对的残差都为零。`test/lp022.jl`（50 对 $z = 2x + 0.3 + 0.1\varepsilon$，线性 cell）：生成关系处 $F = 0.237$，恒等 cell 处为 0，两点连线上损失是 $(1-t)^2F$。只对 $W$ 求梯度时，其值为 0.62（等于闭式和有限差分），所以该坐标先离开 1。`Mycelium.learns_unnormalised(f::DEQFactor, observed)` 在状态通道被观测时为真，所以 `free_energy_gradient` 发出警告；仅观测输入通道时则不会发出上述警告。选项：把残差写成 $z - h(x)$，其中 $h$ 不以 $z$ 为输入；对解出状态取损失；或加入能使因子成为 $z$ 的密度的对数行列式 $\log\lvert\det(I - \partial_z g)\rvert$（未实现）。见 [[Why Learned Relations Do Not Collapse]]。

自 2026-12-27（L13）起，还增加了残差能量本身的损失：只扰动状态的 [[energy_discrepancy]]。线性 cell 因而能学出回归关系，并通过 $1-W$ 学出噪声精度；恒等 cell 的损失为 $\log\frac{1+M}{M}$，高于拟合的 cell 的损失（`lib/ImplicitLayers.jl/test/energy_discrepancy.jl`）。只对该 cell 测试。

## LP-113 回归检查

原问题求解、DI 求解和 ForwardDiff HVP 在使用观测输入前验证其长度。这可以防止错误的输入长度在 IFT 规则中改变输入与参数的分界，包括使用 ChainRules 和 ForwardDiff 时。同一检查也用于反向极性。参数为空时，联合向量是转换为浮点向量的输入（数组写作 `vec(float.(x))`，元组或标量写作 `float(eltype(x))`），于是保留输入的元素类型和数组后端；矩阵输入仍得到向量。这些检查位于 `test/lp113.jl`（IL-H1 和 IL-H7，含 Q33 评审的各情形）。

每个准备好的 Krylov 系统都有一把锁，保护使用其可变 DI 准备的求解。这会重用准备残差乘积的工作，同时防止并发拉回同时共享其缓冲。求解观察器在释放锁之后运行。`test/lp113.jl`（IL-H2）比较同一个保存的拉回的并发调用与串行调用。

## 对照 DeepEquilibriumNetworks.jl（Q17）

`bench/ecosystem_layers/layers.jl` 的第 1 和第 3 部分（2026-12-28；DeepEquilibriumNetworks 2.8.3，Julia 1.12，仅 CPU，单 BLAS 线程；完整输出在旁边的 `results.txt`）。cell 是 $z=\tanh(Wz+Ux+b)$，$\lVert W\rVert_2=0.9$，损失为 $\tfrac12\lVert z^*\rVert^2$，用 Zygote 求 $W$、$U$、$b$ 的梯度。两者都在残差 2-范数达到 $10^{-10}$ 时停止。误差相对于闭式；时间取编译后重复调用的最小值，单位为 ms；字节数取梯度的分配量。他们的求解器取 `alpha = -1`：其残差是 $g(u)-u$；若把负恒等换成恒等，其有限内存 Broyden 不收敛。

| $n$, inputs | | solve | gradient | allocated | error of the gradient |
|---|---|---|---|---|---|
| 10, 1 | ours, ForwardDiff state Jacobian | 0.014 | 0.061 | 0.07 MB | 7e-11 |
| | theirs, Broyden | 0.014 | 0.59 | 0.18 MB | 6e-11 |
| 100, 1 | ours, ForwardDiff state Jacobian | 0.66 (dense adjoint: 0.40) | 2.1 | 3 MB | 1e-11 |
| | theirs, limited-memory Broyden | **0.11** | 3.5 | 4 MB | 1e-08 |
| | theirs, Broyden with GMRES adjoint | 0.53 | 4.0 | 5 MB | 6e-11 |
| 100, 32 | ours, limited Broyden, ForwardDiff Jacobian | 7.4 | 51 | 98 MB | 2e-11 |
| | theirs, limited-memory Broyden | **4.2** | **14** | 13 MB | 2e-08 |
| | theirs, Broyden | 1343 | 1418 | 586 MB | 2e-08 |
| | theirs, limited Broyden, one input at a time | 4.0 | 86 | 112 MB | 2e-08 |
| 300, 1 | ours, limited Broyden, ForwardDiff Jacobian | 1.9 | 26 | 26 MB | 2e-11 |
| | theirs, limited-memory Broyden | **0.74** | **11** | 26 MB | 1e-08 |

**我们更差之处。**在单系统上，从 $n=100$ 起，他们的有限内存 Broyden 求解速度约为我们的 2 到 4 倍（$n=10$ 的批量情形也是如此）；批量为 32 或 $n=300$ 时，其梯度计算耗时约为我们最优结果的 2 到 4 分之一，但精度较低（其默认伴随停在误差 $10^{-8}$；紧容差的 GMRES 伴随给出 $10^{-10}$ 到 $10^{-11}$，且只测了稠密 Broyden）。`DEQFactor` 每次只解批量中的一列；他们则把整个批量当作一个系统求解，有限内存下较快，稠密 Broyden 或 Newton 下则不然（在 $n=100$ 且有 32 个输入时，耗时以秒计）。我们的默认 `DenseIFT()` 通过 Zygote 计算状态 Jacobian，并在此过程中分配 640 MB；`DenseIFT(; state_ad = AutoForwardDiff())` 只需 100 MB，适合小状态。尚未查明我们的 GMRES 伴随为何分配 600 MB。

**我们更好之处。**小状态、单输入时，我们的梯度计算耗时最低可降至他们的 10 分之一。后端与数组（$n=4$，第 3 部分）：

| | 我们 | 他们 |
|---|---|---|
| Zygote、ForwardDiff | 支持 | 支持 |
| Enzyme 反向、Mooncake | 支持 | 不支持（这些版本中按脚本调用会报错） |
| JLArrays、求解和梯度 | 支持 `KrylovIFT()`；不支持 `DenseIFT()` | 用 Broyden 可求解；梯度仅支持 GMRES 伴随；不支持 Newton |

JLArrays 拒绝 BLAS 和 LAPACK，所以稠密分解一栏的“不支持”不代表在 CUDA 上也一定不支持。未使用 GPU。

**为何保留自己的实现。**除小状态外，不是为了速度。`DeepEquilibriumNetwork` 只向一个方向求解；因子保留残差并可对任一通道求解（§1、§3），两者使用同一套规则。Enzyme 和 Mooncake 能对它求导。我们提供二阶伴随（`deq_hvp`）；他们的实现没有尝试二阶求导。求解器与伴随分别见 [[roots]] 和 [[adjoint]]，可供其他包共享。写成 `(z, x)` Lux 层的 cell 在两者中都能运行，脚本中的 cell 正是这样。

仍待处理：把整个批量当作一个系统求解并求导（他们的有限内存数据说明了这样做的收益）。尚未测量：GPU、Float32、含状态保持层的 cell，以及收缩常数接近或超过 1 的情形。
