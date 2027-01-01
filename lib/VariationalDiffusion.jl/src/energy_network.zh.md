#implementation

> 能量参数化的扩散模型：网络输出**标量能量**，噪声预测是其梯度，
> ``\varepsilon_\theta = \sigma_t\nabla_x E_\theta``。于是得分由构造保守、
> 隐式学习器的场是一个标量的精确梯度、学得的关系有真实的能量。代价是二阶
> 导数，由 AD 扩展提供。

> 来源：Salimans & Ho, *Should EBMs model the energy or the score?*, ICLR 2021 EBM workshop；Du et al., *Reduce, Reuse, Recycle: Compositional Generation with Energy-Based Diffusion Models and MCMC*, ICML 2023；Bigi, Langer & Ceriotti, ICML 2025, [arXiv:2412.11569](https://arxiv.org/abs/2412.11569)（力场的同一区分）；代码：`energy_network.jl`、`ext/VariationalDiffusionDifferentiationInterfaceExt.jl`
>
> 文献：[[Bibliography#^salimans2021ebm|Salimans & Ho 2021]] · [[Bibliography#^du2023reduce|Du et al. 2023]] · [[Bibliography#^bigi2025dark|Bigi et al. 2025]]
>
> 理论：[[Geometric Deep Learning and Physical Laws]] · [[Implicit Diffusion Learners]] · [[The Implicit Diffusion Factor as a Statistical Game]] · [[backends]]

**记号。**与 vault 其余处相同：$z \in Z$ 是联合状态；当网络参数是被噪点
$x = \alpha_t z + \sigma_t\varepsilon$ 时写作 $x$。

## 1. 为什么：直接的得分模型就是直接的力模型

噪声预测器 ``\varepsilon_\theta(x, t)`` 是学得的向量场，没有东西使它成为什么
的梯度。其 Jacobian 不对称（训练过的圆模型约偏 5%，[[backends]] §6），所以
隐式学习器的场 ``g`` 不是标量的梯度、学得的关系没有能量、[[The Implicit
Diffusion Factor as a Statistical Game]] §2 只能把"学得网络的标量损失"列为
缺失。

这正是 [[Geometric Deep Learning and Physical Laws]] §4 的力场情形：直接
预测力的模型与预测能量再求导的模型。教程 *Symmetry is not a law* 在那里测
了直接版的代价（环流、能量漂移、假驻点）。`EnergyNetwork` 是扩散的能量
版。

## 2. 参数化

```julia
pred = NoisePredictor(EnergyNetwork(net), VPSDE(); input, ad = AutoZygote())
```

`net` 对 `input(x, t)` 的每列返回一个值。于是

$$
\varepsilon_\theta(x, t) = \sigma_t\,\nabla_x E_\theta(x, t),\qquad
s_\theta(x, t) = -\nabla_x E_\theta(x, t),\qquad
\partial_x\varepsilon_\theta = \sigma_t\,\nabla_x^2 E_\theta\ \text{(对称)}.
$$

不同的块时间下，预测器的噪声 Jacobian 是
$\operatorname{diag}(\sigma)\nabla_x^2 E$，可以不对称。隐式场有自己的节点
权，它们抵消这些行尺度（§3）。

`EnergyNetwork` 是包在 `NoisePredictor` *里面*的标记，与
`NoisePredictor{<:GaussianMixtureEps}` 同一模式：`epsilon`、
`epsilon_jacobian` 与 `epsilon_vjp_params` 对它特化，所以
`ImplicitDiffusion`、`DiffusionFactor`、RED-Diff 及其他一切都原样接受能量模
型。

## 3. 隐式学习器得到什么：一个能量

取 ``x_k = \alpha_k z + \sigma_k\varepsilon_k`` 与
``\nabla_z E(x_k) = \alpha_k\nabla_x E(x_k)``，

$$
g(z) = \sum_k w_k\lambda_k\bigl(\varepsilon_\theta(x_k, t_k) - \varepsilon_k\bigr) = \nabla_z U(z),\qquad
U(z) = \sum_k w_k\lambda_k\Bigl[\tfrac{\sigma_k}{\alpha_k}E_\theta(x_k, t_k) - \varepsilon_k^\top z\Bigr].
$$

显式块水平下，节点输入用逐坐标的 $\alpha_i$ 与 $\sigma_i$。节点时间 $t$
处的场权是 $\lambda(\sigma_t^2/\alpha_t^2)\alpha_i/\sigma_i$。它在导数中
抵消预测器的 $\sigma_i$，给出对称项
$\lambda(\sigma_t^2/\alpha_t^2)\operatorname{diag}(\alpha)\nabla_x^2 E\operatorname{diag}(\alpha)$。
`test/p37_minres.jl` 在不等块水平上对二次夹具与混合环检查它。所以 Krylov
求解器在任何块时间把能量的自由块当对称的（MINRES、单乘积的对称部分；
[[krylov]]）。

`implicit_energy(m, z, ps, st)` 返回 ``U``。后果：

- **查询有损失**
  ``U(z) + \tfrac12\lVert P(z - z_0)\rVert^2``。同一查询的两个答案（圆的两个
  分支）可以按它比较；求解器可以在它上线搜索。
- **`stable` 恰好意味着"局部最小"**：场 Jacobian 是 Hessian，其正定性是二
  阶条件，不是启发式。
- **伴随用 ``J^\top = J``**，所以反向传播解与前向 Newton 步同一个线性系
  统。
- **统计博弈的读法对学得网络完整**：先验博弈的能量是 ``U``、不只是其梯度
  （[[The Implicit Diffusion Factor as a Statistical Game]] §2）。

## 4. 导数：一个 Hessian-向量乘积做掉难的部分

| quantity | needed for | computed as |
|---|---|---|
| ``\nabla_x E`` | ``\varepsilon`` 本身 | 一阶后端的 `DI.gradient` |
| 自由坐标噪声 Jacobian | Newton 步、伴随求解、Laplace | 每个自由坐标一次批式 Hessian-向量乘积，加权求和前按每列的行噪声系数缩放（[[implicit]] §6） |
| ``\nabla_x^2 E\, w`` | 被钳输入的余切 | `DI.hvp` |
| ``\partial_\theta\langle\nabla_x E, w\rangle`` | 反向传播、训练 | ``u = (x, \theta)``、方向 ``(w, 0)`` 的 `DI.hvp` 的 θ 块 |

混合导数是看起来难的那个：对输入导数的参数导数。把输入与参数拼成一个向量
就把它变成普通的 Hessian-向量乘积，DifferentiationInterface 用
forward-over-reverse 计算。

**训练循环里不需要嵌套 AD。**去噪损失
``\lVert\sigma_t\nabla_x E - \varepsilon\rVert^2`` 含导数，朴素地对其求导
是 AD 套 AD。但其梯度是
``\partial_\theta\langle\nabla_x E, 2\sigma_t r\rangle``，``r`` 是残差，即同
一个混合导数。`denoising_gradient(pred, x₀, t, ε, ps, st)` 对批返回损失与该
梯度；用任意优化器施加它。

后端，在两层 tanh 网络上对照其闭式 Hessian 检查（2026-10-12；Julia
1.12.6、Lux 1.31.4、LuxLib 1.15.9、Enzyme 0.13.216、Mooncake 0.5.63）：

| second-order backend | result |
|---|---|
| `AutoZygote()`、`SecondOrder(AutoForwardDiff(), AutoZygote())` | 精确到 1e-16；在测试套件里 |
| `SecondOrder(AutoMooncakeForward(), AutoMooncake())` | 精确到 3e-16；首次调用慢（约 70 s 编译）；不在测试套件里 |
| `SecondOrder(AutoForwardDiff(), AutoMooncake())` | 失败：Mooncake 的梯度拒绝对偶数返回值 |
| `SecondOrder(AutoMooncake(), AutoMooncake())` | 失败：Mooncake 没有 reverse-over-reverse |
| `Reactant.@compile` 内的 Enzyme forward-over-reverse（`ad = AutoReactant()`） | 精确到 1e-16；在 Reactant 套件里（§7） |
| CPU 上的 Enzyme forward-over-reverse（`AutoEnzyme`） | 失败，下面两个上游原因 |

CPU 上的 Enzyme 两次失败。LuxLib 为 `fused_dense!` 定义了
`augmented_primal` 与 `reverse` 的 Enzyme 规则但没有 `forward` 规则，所以穿
过任何 `Dense` 层的外层前向是 `MethodError`。没有 Lux 时，Julia 1.12 上的
`sum(tanh.(W * x))` 遇到 Enzyme.jl issue #3368（runtime activity 下的
`cannot handle unknown binary operator`，而 forward-over-reverse 需要它）；
该回归之前的 Enzyme 0.13.181 能跑但返回错误的 Hessian。两者都不影响
Reactant，它对被追踪的 MLIR 程序求导，而非 Julia 代码。

## 5. 验证

- **精确。**返回 Gaussian 混合的 $-\log p_t$ 的 Lux 层包成 `EnergyNetwork`，
  复现 `GaussianMixtureEps`（其 ``\varepsilon`` 闭式为
  ``-\sigma_t\nabla\log p_t``）：``\varepsilon``、其 Jacobian 与参数 VJP 在
  两个后端下一致到 1e-16。
- **保守。**未训练的 Lux 能量网络 Jacobian 对称到 1e-17；``\nabla U`` 与
  `prior_field` 一致到 2e-13。
- **反向传播。**穿过推断的 `implicit_pullback` 与有限差分一致（权重的相对
  1e-8），每列不同 ``t`` 的批上的 `denoising_gradient` 与损失的有限差分一
  致。
- **训练**（§6）。

## 6. 在圆上训练，对照 ε 网络

文档教程 *A conservative score* 现场跑该比较。同一数据（单位圆上的带噪点，
``t\in[0.001, 0.2]``）、同一宽度（两个 64 的隐层）、批 256 下 6000 步
Adam。ε 网络用 Lux 的 `Training` API 训练；能量网络用
`denoising_gradient` 与 Optimisers。

| | ε 网络 | 能量网络 |
|---|---|---|
| 去噪损失每坐标，最后 500 步 | ≈ 0.54 | 0.547 |
| "y given x" 的稳定答案，38 个查询 | 37 | 38 |
| 稳定答案的半径 | 0.983 ± 0.009 | 0.978 ± 0.008 |
| 场 Jacobian 在圆上的不对称 | 2.6% | 5·10⁻¹⁷ |
| 笔记本 CPU 上的训练时间 | 15 s | 41 s（`SecondOrder(ForwardDiff, Zygote)`）、52 s（`AutoZygote`） |

两者拟合得一样好；能量网络每步约三倍代价，二阶导数的价格。作为回报，场到
机器精度是梯度、关系的能量有意义：沿 ``x = 0.6``，

| ``y`` | ``+0.78``（上分支） | ``0`` | ``-0.78``（下分支） |
|---|---|---|---|
| ``U(0.6, y)`` | −0.1850 | −0.1468 | −0.1839 |

两分支几乎同一能量（数据对称），中间有屏障。点方法返回一个分支；能量说另
一个同样好。

## 7. 实现困难

- **混合代码对 AD 不友好。**`_mixture_parts` 原地归一化响应度
  （`γ ./= sum(γ)`），Zygote 不能对其求导，所以精确测试用自己不改状态的混
  合能量。
- **Float32 参数污染有限差分检查。**Lux 以 Float32 初始化；步
  ``10^{-5}`` 的有限差分对 Float32 参数在 1e-3 处不一致。测试先把参数转成
  Float64。GPU 上 AD 导数本身在 Float32 下没问题（§8）：与 Float64 一致到
  约 1e-7。
- **无联合向量的混合导数。**参数 VJP 曾是 $u = [x; \theta]$ 上一次
  Hessian-向量乘积的 θ 块，它把参数展平在输入旁。前向外层后端
  （`SecondOrder(AutoForwardDiff(), …)`）下它现在是参数梯度在
  $x + hw$ 处对 $h$ 的导数：
  $\partial_h\nabla_\theta E(x + hw) =
  \nabla_\theta\langle\nabla_xE, w\rangle$。只有输入带对偶数，所以参数可以
  留在 GPU 上。其他后端保持联合形式。
- **`input` 必须接受批。**训练时 `input(x, t)` 以 ``x`` 为矩阵、``t`` 为标
  量或 ``1\times B`` 行被调用；推断时是向量。
- **Reactant** 有自己的五个 `_energy_*` 钩子，因为
  DifferentiationInterface 没有 Reactant 后端。每个是反向梯度上的 Enzyme 前
  向模式、每形状编译一次：Hessian-向量乘积对输入梯度求导、混合导数对参数
  梯度求导，都在输入方向。一个程序——按列加权的能量
  $\sum_b w_b E(x_b)$——给出梯度（$w = 1$）与自由坐标块（$w$ 为场的权
  重，每自由坐标一次乘积）。Reactant 套件把它们对照朴素前向能量的有限差
  分，以及穿过它们的推断、`implicit_energy` 与伴随。

## 8. 在 GPU 上

`examples/gpu_energy.jl`：MNIST 尺寸的能量网络，$E$ 定义在
$x\in\mathbb R^{794}$ 上，802 → 512 → 512 → 1。它用
`ad = SecondOrder(AutoForwardDiff(), AutoZygote())` 与
`device = (to = gpu_device(), back = cpu_device())`，所以网络在 RTX 3080 上
以 Float32 跑、求解器状态留在 CPU 的 Float64。参考是同一网络在 CPU 上的
Float64。

| | GPU | CPU（8 线程） | agreement |
|---|---|---|---|
| 训练步，128 点（损失与参数梯度） | 6.4 ms | 299 ms | 梯度 3e-8 |
| 4000 列的 ε | 10 ms | | 4e-7 |
| Hessian-向量乘积，4000 列 | 21 ms | | 9e-7 |
| 400 列的 $10\times10$ Hessian 块 | | | 6e-8 |
| 分类形状求解（784 钳、10 自由、16 节点），每查询每迭代 | 1000 查询 1.8 ms、100 查询 2.6 ms、单独 24 ms | 324 ms（100 查询） | 迭代 2e-12 |

所以在 MNIST 上训练能量网络是每批几毫秒的普通 GPU 训练。从全部十个类别码
分类 10,000 张测试图（各约六次迭代）约 20 分钟。批式查询（[[implicit]]
§7）是使它可行的东西：单个查询把时间花在传输与启动上。没有 GPU 时，Lux
的嵌套 AD（`StatefulLuxLayer`、Zygote 套 Zygote）在该网络上失败，CPU 与
GPU 都一样。本包不需要它，因为混合导数取 forward over reverse（§7）。

## 9. Gaussian 参考能量

`EnergyNetwork(net; reference = GaussianReference(X))` 加上对角 Gaussian 拟
合数据 $X$（均值 $\mu$、下限 $10^{-4}$ 的方差 $v$）的精确能量：

$$
E(x, t) = E_\theta(x, t) + \sum_i \frac{(x_i - \alpha_i\mu_i)^2}{2D_i}, \qquad
D_i = \alpha_i^2 v_i + \sigma_i^2,
$$

$\alpha_i, \sigma_i$ 取坐标噪声块的。网络学残差。其导数以闭式加在 AD 后端
之外：梯度加 $(x - \alpha\mu)/D$、Hessian 加 $\mathrm{diag}(1/D)$、
Hessian-向量乘积加 $V/D$、自由坐标噪声 Jacobian 块的对角加
$\sum_b w_b\sigma_{\cdot b}/D_{\cdot b}$。它没有参数，所以训练的混合导数不
变。

为什么有帮助（MNIST，[[MNIST in Both Directions]] §9）：高噪声下去噪器
$\hat x_0 = (x - \sigma\hat\varepsilon)/\alpha$ 把网络的 ε 误差乘
$\sigma/\alpha$、$t = 1$ 处到 150，而每幅图里都是背景的像素需要网络学得很
差的得分。参考在数据相关性之内给出高噪声处正确的得分、以曲率 $1/\sigma^2$
把从不变动的像素拉向其均值。有了它，卷积能量采样出干净的数字（从 $t = 1$
的边框斑点 1.7%，没有时 18.6%）。

测试把每个钩子对照写进网络并由 AD 求导的同一参考检查，带与不带噪声块、
CPU 与设备、Float64 与 Float32。在 MNIST 模型上，闭式版把 AD 版的去噪误差
与采样统计复现到打印的位数。参考的导数不再在 AD 图中后，卷积能量的分类查
询在 10 GB GPU 上从 50 一块变为 100 一块。

相关：[[predictor]]、[[implicit]]、[[backends]]、[[analytic]]、
[[Geometric Deep Learning and Physical Laws]]、[[The Implicit Diffusion Factor as a Statistical Game]]

## LP-018 逐列 Jacobian 尺度（2026-10-29）

自由坐标 Jacobian 是 $\sum_b w_b\operatorname{diag}(\sigma_b)H_b$，含参考
的对角 Hessian。每个基方向现在用一次批式 Hessian-向量乘积，求和前缩放每
列、并限制到所请求的行。提出第一列的尺度只对公共时间有效。单点 Jacobian、
输入 JVP/VJP 与混合特有的方法也被检查；混合方法本就用每列的时间。行尺度不
同时，噪声 Jacobian 即便是能量也可以不对称。证据：`test/lp018.jl`，
"LP-018.3 energy block Jacobians weight each column"，对照显式二次
Hessian，含交叉项、参考能量与重排/子集坐标。

## LP-113 评审修复

点 Jacobian 现在把 Hessian 与其行尺度都传到宿主再乘。之前宿主 Hessian 到达
设备广播。`LP-113 VD-H6` 用严格 JLArrays、禁用标量索引对照二次能量检查
Jacobian。

去噪梯度现在在残差的元素类型中算其批因子，使 Float32 数据与参数的参数梯度
保持 Float32。`LP-113 VD-H8` 对照二次能量检查类型与值。

无参数的能量层现在在进入 AD 之前返回其空参数余切，避免混合导数试图对
`nothing` 求导。`LP-113 VD-H9` 检查直接 VJP 与批训练步。

"无参数"指无非空数组或数字叶的树（`implicit.jl` 的 `_hasparams`），所以无
参层的 Lux 容器 `(layer_1 = NamedTuple(),)` 走同一早退（Q32 的评审发现；
`LP-113 Q32 review`）。之前只有裸 `NamedTuple()` 这样，嵌套树到达 DI 并像
VD-H9 那样失败。

`block_times` 以调度的元素类型抽独立与共享的训练时间。

拟合 Gaussian 参考要求至少两个样本列做无偏方差。默认方差下限取数据的元素类
型。

能量自由块 Jacobian 用 Hessian-向量乘积。两个后端扩展共享经包的块组装的这
条路线。
