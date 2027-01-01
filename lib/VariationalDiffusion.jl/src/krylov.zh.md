#implementation

> 隐式求解器的无矩阵线性代数：Newton 步与伴随用 GMRES 或 MINRES、稳定性测
> 试用 Lanczos、Laplace 近似用共轭梯度与随机 Lanczos 求积。有了它，一次查
> 询的代价随 Krylov 步数增长，而非随自由坐标数——这正是生成图像（数百个
> 自由坐标）所需要的。

> 来源：代码：`krylov.jl`、`implicit.jl`（`_newton_system`、`_adjoint_solve`）、`answers.jl`（`_laplace_marginal`）；Saad & Schultz, *GMRES*, SIAM J. Sci. Stat. Comput. 1986；Knoll & Keyes, *Jacobian-free Newton–Krylov methods*, J. Comput. Phys. 2004；Ubaru, Chen & Saad, *Fast estimation of tr(f(A)) via stochastic Lanczos quadrature*, SIAM J. Matrix Anal. Appl. 2017
>
> 文献：[[Bibliography#^saad1986gmres|Saad & Schultz 1986]] · [[Bibliography#^knoll2004jfnk|Knoll & Keyes 2004]] · [[Bibliography#^ubaru2017slq|Ubaru et al. 2017]]
>
> 理论：[[Implicit Diffusion Learners]] · [[Backpropagation through Implicit Inference]] · [[Open Problems in Implicit Diffusion Learning]]

## 1. 求解器在哪里碰上 $J_{FF}$

| use | dense (`DenseSolve`) | matrix-free (`KrylovSolve`) |
|---|---|---|
| Newton 步 $J_{FF}d = -r_F$ | 块的 LU | $J_{FF}v$ 上的 GMRES（`prior_jvp`）或 $J_{FF}^\top v$ 上的 MINRES（`prior_vjp`） |
| 伴随 $J_{FF}^\top\lambda = -\bar z_F$ | 转置块上的共享稠密求解 | $J_{FF}^\top w$ 上的 GMRES 或 MINRES（`prior_vjp`） |
| 稳定性，$\operatorname{sym}J_{FF}\succ0$ | Cholesky 测试 | 对称部分上 Lanczos 的最小 Ritz 值 |
| 坐标 $I$ 上的 Laplace 协方差 | 整块的逆 | $I$ 中每个坐标一次共轭梯度求解 |
| $\log\det\Sigma_{FF}$（混合权重） | 从逆得出 | 随机 Lanczos 求积 |

精度对角 $\operatorname{diag}(\rho_F^2)$ 加进每个乘积内部。对能量网络或
闭式混合，场是梯度，所以 $J_{FF}$ 对称、对称部分花一次乘积而非两次；否则它
平均 JVP 与 VJP。这在任何块时间都成立：不等时间给预测器 Jacobian 不等的行
尺度 $\operatorname{diag}(\sigma)H\operatorname{diag}(\alpha)$（LP-018），
但场按 $c\,\alpha_i/\sigma_i$ 加权坐标 $i$，所以每个节点加
$c\operatorname{diag}(\alpha)H\operatorname{diag}(\alpha)$（[[energy_network]]
§3；`test/p37_minres.jl` 在不等水平上对能量与混合环检查它）。

## 2. 设计决策

- **一个选项、穿透全库。**`linsolve` 是 `implicit_infer`、`implicit_pullback`、
  `laplace_belief`、`implicit_mixture`（因而 `implicit_roots`）的关键字，也是
  `ImplicitProx` 的字段。默认仍是 `DenseSolve()`：精确，且自由坐标少时更
  快。
- **共享线性求解器。**`method = :auto` 在模型是预测器为 `EnergyNetwork` 或
  `GaussianMixtureEps` 的 `ImplicitDiffusion`（`_symmetric_block`）时——任
  何块水平——选 MINRES，否则 GMRES。`method = :minres` 要求同样的条件、
  `method = :gmres` 永远选 GMRES。P37 的设计先把 MINRES 限制在自由坐标上
  的公共噪声时间；Codex 的测试表明场在不等水平也对称，限制被取消。MINRES
  在两个求解中都用 VJP。它用精确的伴随作用，避免有限差分 JVP 在仅反向后
  端上可能引入的对称性损失。两个求解器都接受 `maxiters` 并用真残差界
  $\text{rtol}\,\lVert b\rVert$。只有 GMRES 用 `restart`。ImplicitSolvers 跑
  信赖域迭代及其 Steihaug CG 步，用 VariationalDiffusion 提供的 Hessian 作
  用。VariationalDiffusion 拥有 CG、Lanczos 与对数行列式估计。见
  [[Shared Solver Layer]]。
- **确定性。**Lanczos 起点与 Hutchinson 探针来自 `Xoshiro(seed)`，所以同一查
  询给同一答案，隐函数定理依赖这一点。
- **小尺寸下精确。**至多 `lanczos` 个自由坐标时 Lanczos 空间是全空间、稳定
  性测试精确；至多 `probes` 时对数行列式用单位向量与完整 Lanczos 深度
  （`n` 步），覆盖更小的 `lanczos` 设置，也精确。仅单位探针消除迹采样误差、
  不消除截断误差。测试把两者都对照稠密分解检查。
- **无前向模式的 JVP。**Zygote 没有前向模式，经反向模式做 JVP 每坐标花一
  次拉回。所以仅反向的后端沿方向取一次中心差分（两次批前向，相对误差约
  $10^{-8}$），而 ForwardDiff 与 Enzyme 用 `DI.pushforward`。伴随只用
  VJP，所以梯度两边都精确。

## 3. 什么的是近似的

- 最小 Ritz 值从**上方**逼近 $\lambda_{\min}$：对称 Jacobian 有小负特征值的
  点在自由坐标多于 Lanczos 步数时可能被报告为稳定。Newton 于是在稠密求解
  本会下降的地方被尝试；残差线搜索保安全，但 `stable` 标志是估计。
- Rademacher 探针的对数行列式有约
  $\sqrt{2/\text{probes}}\,\lVert\log S\rVert_F$ 的标准误；混合权重继承它。
- 线性求解器用 `rtol`（默认 $10^{-8}$）与 `maxiters` 步预算。伴随在求解器
  提前停下时警告。MINRES 假设对称，所以在非对称算子上只有真残差能抓住错
  误的迭代。

## 4. 实测

### 能量上的 MINRES 对照 GMRES（P37，2026-11-23）

`bench/minres_energy.jl`：未训练的 `EnergyNetwork` MLP
$(n+4)\to w\to w\to1$（swish，Float64）、`noisefree_nodes(n)`、批式、
Zygote、单 BLAS 线程；系统 $J_{FF}^\top x = b$ 由 VJP施加，`rtol` $10^{-8}$、
`atol` 0、至多 2000 步。$\rho = 0$ 处块不定（$n = 64$：64 个特征值中 29 个负
的，条件数 61；$n = 128$：128 个中 59 个，条件数 621；
`~/.cache/lenticulum/p37/measure.jl`）。

| $n$ ($w$) | $\rho$ | GMRES(40): reason, products, true rel. residual, time | MINRES: reason, products, true rel. residual, time |
|---|---|---|---|
| 64 (256) | 0 | converged, 1023, $9.9\cdot10^{-9}$, 7.8 s | converged, 92, $6.1\cdot10^{-9}$, 0.73 s |
| 128 (256) | 0 | maxiters, 2051, 0.17, 19.0 s | converged, 323, $6.9\cdot10^{-9}$, 2.9 s |
| 128 (256) | 1 | converged, 5, $3.9\cdot10^{-11}$ | converged, 5, $3.9\cdot10^{-11}$ |
| 256 (512) | 0 | maxiters, 2051, 0.099, 78.3 s | converged, 956, $9.6\cdot10^{-9}$, 35.6 s |

重启的 GMRES 每 40 步丢掉基、在这些不定块上停滞；MINRES 保留三个向量并收
敛。正定块上两者相同。端到端（`implicit_infer` 从随机起点、8 个外层步）未训
练网络在 $\rho = 0$ 下任一方法都没有起点附近的根，$\rho = 1$ 时一个 Newton
或信赖域步两边都收敛，所以端到端时间分不出方法（基准输出里有同一张表）；
鞍点处的已训练模型未测。

### 更早的测量

[[MNIST in Both Directions]] 的 MNIST 形状：MLP
$802\to256\to256\to794$，64 个节点按噪声水平批、Zygote、CPU，10 个标签坐标
被钳、784 个图像坐标自由（带单位锚，因为网络未训练）：

| | time |
|---|---|
| $J_{FF}$ 的一个稠密 $784\times784$ 块 | 33 s |
| `implicit_infer` 配 `KrylovSolve()`（2 次 Newton 迭代，converged, stable） | 1.1 s |
| `implicit_pullback` 配 `KrylovSolve()` | 0.24 s |
| 10 个坐标上的 `laplace_belief` | 0.78 s |
| 一次 `prior_jvp` / 一次 `prior_vjp` | 3.2 ms / 5.7 ms |

Krylov 答案与稠密的相对一致到 $2\cdot10^{-15}$。

相关：[[implicit]]、[[backends]]、[[implicit_factor]]

## LP-018 精确分支深度（2026-10-29）

单位向量探针消除采样误差但不能消除 Lanczos 截断。精确分支（
`n <= probes`）现在取完整深度 `n`，即便 `lanczos` 更小；随机分支保持请求的
深度。证据：`test/lp018.jl`，"LP-018.12 exact unit-vector logdet uses full
depth"，用 `S = [2 1; 1 2]`、`lanczos = 1`、`probes = 2`：参考值是来自独立
行列式的 `log(3)`，而非 `2log(2)`。

## LP-114 元素类型

自由块算子用点、精度与方向类型的提升嵌入方向并求值场。对偶方向受支持，因为
块乘积对其方向线性。Lanczos 探针用算子的原始算术类型，其崩溃阈值用该原始类
型的 epsilon。

`KrylovSolve` 对非正的 Lanczos 步数抛 `ArgumentError`。

精度向量是抽象元素类型时，自由坐标算子用精度值决定其算术类型。

稠密伴随传给共享求解器的是从其显式矩阵与右端提升的类型。用普通向量种子时工
作空间返回该类型的向量，保持因子通道余切投影的类型稳定。

## 为什么不用 Krylov.jl 或 KrylovKit.jl（Q17）

GMRES 与 MINRES 在 [[Shared Solver Layer]] 的 "Why not Krylov.jl"。这里关于
的是 `_cg`、`_lanczos` 与 `_logdet`；前两者在 2026-12-27 用
`bench/ecosystem/krylov.jl` 测过（Krylov 0.10、KrylovKit 0.10、单线程）。

**共轭梯度。**每个尺寸一个随机矩阵，条件数 $10^2$，`Float64`：`_cg` 与
`Krylov.cg` 的乘积数相同（$n=100$ 时 74、$n=1000$ 时 94），KrylovKit 多 2
到 3 次；$n=1000$ 处时间差小于 4%，三者都在那里分配约 0.8 MB，几乎全在乘积
上。条件数 $10^6$ 时 1000 步内都不收敛。差别在：
- *不定矩阵*必须被拒绝，因为解是协方差。`_cg` 在负曲率方向报告不收敛。带默
  认参数调用的 `Krylov.cg` 与 KrylovKit 在试过的那个矩阵上报告成功；脚本不
  检查它们的解。`Krylov.cg` 有针对负曲率的 `linesearch` 选项，未试。
- *对偶。*`Krylov.cg` 拒绝 ForwardDiff 对偶；`_cg` 与 KrylovKit 在右端也带
  对偶时通过；只矩阵带对偶时 `_cg` 抛出，因为它的类型取自右端。
- *设备。*`_cg` 在宿主上分配迭代并在 JLArray 上失败，另两者通过。
  `_free_operators` 也在宿主上分配，所以仅此一项不会把 Laplace 近似带到设
  备上。

**最小特征值。**30 步 Lanczos 给出的值与 `KrylovKit.eigsolve` 的一个循环在
所示位数上相同（$n=40$ 上 20 个矩阵、谱宽的最大误差 0.15%；$n=1000$ 上 4 个、
0.12%），$n=40$ 处时间减半、$n=1000$ 处相同。KrylovKit 还能重启直到收敛：
$n=40$ 时 54 到 90 次乘积、$n=1000$ 时约 1000 到 1200。那是一个有证书的
`stable` 标志的代价（§3），也是把它做成选项的理由。

对数行列式需要每个探针的三对角矩阵，`_lanczos` 返回它；两个包都没有随机
Lanczos 求积。这两个函数约五十行，所以留下。
