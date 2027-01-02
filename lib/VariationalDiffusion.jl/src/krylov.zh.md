#implementation

> 隐式求解器的无矩阵线性代数：Newton 步与伴随使用 GMRES 或 MINRES，稳定性测试使用 Lanczos，Laplace 近似使用共轭梯度和随机 Lanczos 求积。因此，一次查询的代价随 Krylov 步数增长，而不随自由坐标数增长；这正是生成图像（数百个自由坐标）所需要的。

> 来源：代码：`krylov.jl`、`implicit.jl`（`_newton_system`、`_adjoint_solve`）、`answers.jl`（`_laplace_marginal`）；Saad & Schultz, *GMRES*, SIAM J. Sci. Stat. Comput. 1986；Knoll & Keyes, *Jacobian-free Newton–Krylov methods*, J. Comput. Phys. 2004；Ubaru, Chen & Saad, *Fast estimation of tr(f(A)) via stochastic Lanczos quadrature*, SIAM J. Matrix Anal. Appl. 2017
>
> 文献：[[Bibliography#^saad1986gmres|Saad & Schultz 1986]] · [[Bibliography#^knoll2004jfnk|Knoll & Keyes 2004]] · [[Bibliography#^ubaru2017slq|Ubaru et al. 2017]]
>
> 理论：[[Implicit Diffusion Learners]] · [[Backpropagation through Implicit Inference]] · [[Open Problems in Implicit Diffusion Learning]]

## 1. 求解器在哪里碰上 $J_{FF}$

| 用途 | 稠密（`DenseSolve`） | 无矩阵（`KrylovSolve`） |
|---|---|---|
| Newton 步 $J_{FF}d = -r_F$ | 块的 LU | $J_{FF}v$ 上的 GMRES（`prior_jvp`）或 $J_{FF}^\top v$ 上的 MINRES（`prior_vjp`） |
| 伴随 $J_{FF}^\top\lambda = -\bar z_F$ | 转置块上的共享稠密求解 | $J_{FF}^\top w$ 上的 GMRES 或 MINRES（`prior_vjp`） |
| 稳定性，$\operatorname{sym}J_{FF}\succ0$ | Cholesky 测试 | 对称部分上 Lanczos 的最小 Ritz 值 |
| 坐标 $I$ 上的 Laplace 协方差 | 整块的逆 | $I$ 中每个坐标一次共轭梯度求解 |
| $\log\det\Sigma_{FF}$（混合权重） | 从逆得出 | 随机 Lanczos 求积 |

每个乘积内部都会加上精度对角 $\operatorname{diag}(\rho_F^2)$。对于能量网络或闭式混合，场是梯度，因此 $J_{FF}$ 对称，对称部分只需一次乘积，而不是两次；否则取 JVP 和 VJP 的平均。这在任何块时间下都成立：时间不一致会使预测器的 Jacobian 各行具有不同的尺度 $\operatorname{diag}(\sigma)H\operatorname{diag}(\alpha)$（LP-018），但场会按 $c\,\alpha_i/\sigma_i$ 加权坐标 $i$，因此每个节点会加上 $c\operatorname{diag}(\alpha)H\operatorname{diag}(\alpha)$（[[energy_network]] §3；`test/p37_minres.jl` 在不同水平上对能量和混合环检查这一点）。

## 2. 设计决策

- **一个选项，贯穿全库。**`linsolve` 是 `implicit_infer`、`implicit_pullback`、`laplace_belief`、`implicit_mixture`（因此也是 `implicit_roots`）的关键字，也是 `ImplicitProx` 的字段。默认值仍为 `DenseSolve()`：精确，并且在自由坐标较少时更快。
- **共享线性求解器。**`method = :auto` 在模型为 `ImplicitDiffusion`，且其预测器为 `EnergyNetwork` 或 `GaussianMixtureEps` 时（`_symmetric_block`），无论块水平如何都选择 MINRES，否则选择 GMRES。`method = :minres` 也要求上述条件，`method = :gmres` 始终选择 GMRES。P37 的设计最初把 MINRES 限制在自由坐标具有共同噪声时间的情形；Codex 的测试表明场在不同水平下也对称，因此取消了该限制。MINRES 在两次求解中都使用 VJP，并使用精确的伴随作用，避免有限差分 JVP 在仅反向后端上可能造成的对称性损失。两个求解器都接受 `maxiters`，并使用真实残差界 $\text{rtol}\,\lVert b\rVert$。只有 GMRES 使用 `restart`。ImplicitSolvers 在 VariationalDiffusion 提供的 Hessian 作用上运行信赖域迭代及其 Steihaug CG 步；VariationalDiffusion 负责 CG、Lanczos 和对数行列式估计。见 [[Shared Solver Layer]]。
- **确定性。**Lanczos 起点和 Hutchinson 探针来自 `Xoshiro(seed)`，因此同一查询得到相同答案，隐函数定理依赖这一点。
- **小尺寸下精确。**自由坐标至多 `lanczos` 个时，Lanczos 空间就是全空间，稳定性测试精确；自由坐标至多 `probes` 个时，对数行列式使用单位向量和完整 Lanczos 深度（`n` 步），会覆盖较小的 `lanczos` 设置，也同样精确。仅使用单位探针只能消除迹采样误差，不能消除截断误差。测试将这两项都与稠密分解对照检查。
- **无前向模式的 JVP。**Zygote 没有前向模式，而通过反向模式计算 JVP 需要每个坐标一次拉回。因此，仅支持反向模式的后端沿方向计算一次中心差分（两次批量前向传播，相对误差约 $10^{-8}$），ForwardDiff 和 Enzyme 则使用 `DI.pushforward`。伴随只使用 VJP，因此两种方式下梯度都保持精确。

## 3. 什么的是近似的

- 最小 Ritz 值从**上方**逼近 $\lambda_{\min}$：如果对称 Jacobian 有一个接近零的负特征值，而自由坐标数多于 Lanczos 步数，该点可能被报告为稳定。随后仍会在这些点尝试 Newton；稠密求解本会沿下降方向前进，而残差线搜索使这种尝试保持安全，但 `stable` 标志只是估计。
- Rademacher 探针的对数行列式具有约 $\sqrt{2/\text{probes}}\,\lVert\log S\rVert_F$ 的标准误差；混合权重继承该误差。
- 线性求解器使用 `rtol`（默认 $10^{-8}$）和 `maxiters` 步预算。求解器提前停止时，伴随会发出警告。MINRES 假设算子对称，因此在非对称算子上，只有真实残差能发现错误的迭代。

## 4. 实测

### 能量上的 MINRES 对照 GMRES（P37，2026-11-23）

`bench/minres_energy.jl`：未训练的 `EnergyNetwork` MLP $(n+4)\to w\to w\to1$（swish、Float64）、`noisefree_nodes(n)`、批处理、Zygote、单 BLAS 线程；系统 $J_{FF}^\top x = b$ 的算子作用由 VJP 完成，`rtol` 为 $10^{-8}$，`atol` 为 0，至多 2000 步。$\rho = 0$ 时块不定（$n = 64$ 时 64 个特征值中有 29 个为负，条件数 61；$n = 128$ 时 128 个中有 59 个为负，条件数 621；`~/.cache/lenticulum/p37/measure.jl`）。

| $n$ ($w$) | $\rho$ | GMRES(40): reason, products, true rel. residual, time | MINRES: reason, products, true rel. residual, time |
|---|---|---|---|
| 64 (256) | 0 | converged, 1023, $9.9\cdot10^{-9}$, 7.8 s | converged, 92, $6.1\cdot10^{-9}$, 0.73 s |
| 128 (256) | 0 | maxiters, 2051, 0.17, 19.0 s | converged, 323, $6.9\cdot10^{-9}$, 2.9 s |
| 128 (256) | 1 | converged, 5, $3.9\cdot10^{-11}$ | converged, 5, $3.9\cdot10^{-11}$ |
| 256 (512) | 0 | maxiters, 2051, 0.099, 78.3 s | converged, 956, $9.6\cdot10^{-9}$, 35.6 s |

重启的 GMRES 每 40 步丢失一次基，并在这些不定块上停滞；MINRES 保留三个向量并收敛。正定块上两者相同。端到端测试（从随机起点开始运行 `implicit_infer`，共 8 个外层步）中，未训练网络在 $\rho = 0$ 时起点附近没有根，两种方法都如此；在 $\rho = 1$ 时，两种方法都只需一步 Newton 或信赖域迭代就收敛，因此端到端时间无法区分两种方法（基准输出中有同一张表）；鞍点处的已训练模型未测量。

### 更早的测量

[[MNIST in Both Directions]] 中的 MNIST 形状：MLP $802\to256\to256\to794$，64 个节点按噪声水平批处理，使用 Zygote 和 CPU；10 个标签坐标被钳制，784 个图像坐标自由（带单位锚，因为网络未训练）：

| | time |
|---|---|
| one dense $784\times784$ block of $J_{FF}$ | 33 s |
| `implicit_infer` with `KrylovSolve()` (2 Newton iterations, converged, stable) | 1.1 s |
| `implicit_pullback` with `KrylovSolve()` | 0.24 s |
| `laplace_belief` on 10 coordinates | 0.78 s |
| one `prior_jvp` / one `prior_vjp` | 3.2 ms / 5.7 ms |

Krylov 答案与稠密答案在相对意义下一致到 $2\cdot10^{-15}$。

相关：[[implicit]]、[[backends]]、[[implicit_factor]]

## LP-018 精确分支深度（2026-10-29）

单位向量探针能消除采样误差，但不能消除 Lanczos 截断。精确分支（`n <= probes`）现在即使 `lanczos` 更小，也取完整深度 `n`；随机分支保持请求的深度。证据：`test/lp018.jl`，"LP-018.12 exact unit-vector logdet uses full depth"，其中 `S = [2 1; 1 2]`、`lanczos = 1`、`probes = 2`：参考值 `log(3)` 来自独立行列式，而不是 `2log(2)`。

## LP-114 元素类型

自由块算子嵌入方向，并在点、精度和方向类型提升得到的类型中求值场。对偶方向受支持，因为块乘积关于方向是线性的。Lanczos 探针使用算子的原始算术类型，其失效阈值使用该原始类型的 epsilon。

`KrylovSolve` 在 Lanczos 步数非正时抛出 `ArgumentError`。

当精度向量的元素类型是抽象类型时，自由坐标算子根据精度值确定其算术类型。

稠密伴随把由其显式矩阵和右端提升得到的类型传给共享求解器。使用普通向量种子时，工作空间返回该类型的向量，从而保持因子通道的余切投影类型稳定。

## 为什么不用 Krylov.jl 或 KrylovKit.jl（Q17）

GMRES 和 MINRES 见 [[Shared Solver Layer]] 的 "Why not Krylov.jl"。这里讨论的是 `_cg`、`_lanczos` 和 `_logdet`；前两者已在 2026-12-27 用 `bench/ecosystem/krylov.jl` 测量（Krylov 0.10、KrylovKit 0.10、单线程）。

**共轭梯度。**每个尺寸使用一个随机矩阵，条件数为 $10^2$，类型为 `Float64`：`_cg` 和 `Krylov.cg` 的乘积次数相同（$n=100$ 时为 74 次，$n=1000$ 时为 94 次），KrylovKit 多 2 到 3 次；在 $n=1000$ 时，三者时间差小于 4%，且都分配约 0.8 MB，几乎全用于乘积。条件数为 $10^6$ 时，三者在 1000 步内都不收敛。差别如下：
- *不定矩阵*必须被拒绝，因为解是协方差。`_cg` 在负曲率方向报告不收敛。按默认参数调用时，`Krylov.cg` 和 KrylovKit 在所试的一个矩阵上报告成功；脚本不检查它们的解。`Krylov.cg` 具有用于负曲率的 `linesearch` 选项，但未测试。
- *对偶。*`Krylov.cg` 拒绝 ForwardDiff 对偶；`_cg` 和 KrylovKit 在右端也带对偶时能够处理；仅矩阵带对偶时，`_cg` 会抛出异常，因为其类型取自右端。
- *设备。*`_cg` 在主机上分配迭代，并在 JLArray 上失败；另外两者可以运行。`_free_operators` 也在主机上分配，因此仅这一项不足以把 Laplace 近似移到设备上。

**最小特征值。**30 步 Lanczos 得到的值与 `KrylovKit.eigsolve` 一个循环的结果在所示位数上相同（在 $n=40$ 的 20 个矩阵上，最大误差为谱宽的 0.15%；在 $n=1000$ 的 4 个矩阵上为 0.12%）。在 $n=40$ 时，Lanczos 的耗时是该循环的一半；在 $n=1000$ 时两者相同。KrylovKit 还能重启直至收敛：$n=40$ 时需 54 到 90 次乘积，$n=1000$ 时约需 1000 到 1200 次。这正是可认证的 `stable` 标志需要付出的代价（§3），也正是应将其作为选项的理由。

对数行列式需要每个探针的三对角矩阵，而 `_lanczos` 会返回它；两个包都没有随机 Lanczos 求积。这两个函数约五十行，因此保留。
